from __future__ import annotations
from dataclasses import dataclass
import functools, math
from tinygrad import Tensor, dtypes
from slopkernels.specs.ops import finalize_logits, linear, rmsnorm

@dataclass(frozen=True)
class Inkling2Config:
  n_blk: int
  dim: int
  n_heads: int
  n_kv_heads: int
  head_dim: int
  vocab_size: int
  max_context: int
  sw: int
  swa_layers: tuple[bool, ...]
  norm_eps: float
  logit_scale: float
  logit_softcap: float
  n_experts: int
  n_experts_per_tok: int
  routed_scale: float
  situ_beta: float
  situ_linear_beta: float
  attn_res_block_size: int
  rel_length: int
  qk_clip: float
  rel_clip: float
  log_scale_floor: int
  log_scale_alpha: float
  conv_kernel: int
  loop_start: int
  loop_end: int
  loop_count: int

  @staticmethod
  def from_kv(kv:dict, weights:dict[str, Tensor], max_context:int|None=None) -> Inkling2Config:
    a = kv.get("general.architecture", "inkling2_loop")
    n_blk = kv[f"{a}.block_count"] - kv.get(f"{a}.nextn_predict_layers", 0)
    hc, hk = kv[f"{a}.attention.head_count"], kv[f"{a}.attention.head_count_kv"]
    if isinstance(hc, list):
      assert len(set(hc)) == 1, "head counts that change per layer are not supported"
      hc = hc[0]
    if isinstance(hk, list):
      assert len(set(hk)) == 1, "kv head counts that change per layer are not supported"
      hk = hk[0]
    dim = kv[f"{a}.embedding_length"]
    head_dim = kv.get(f"{a}.attention.key_length", dim // hc)
    sw, pat = kv.get(f"{a}.attention.sliding_window", 0), kv.get(f"{a}.attention.sliding_window_pattern", ())
    swa_layers = tuple(bool(x) for x in pat[:n_blk]) if isinstance(pat, list) else (bool(sw),) * n_blk
    ctx = kv[f"{a}.context_length"]
    vocab = (len(kv.get("tokenizer.ggml.tokens", ())) or kv.get(f"{a}.vocab_size_unpadded")
             or kv.get(f"{a}.vocab_size", int(weights["token_embd.weight"].shape[0])))
    return Inkling2Config(
      n_blk=n_blk, dim=dim, n_heads=hc, n_kv_heads=hk, head_dim=head_dim, vocab_size=vocab,
      max_context=min(max_context, ctx) if max_context is not None else ctx, sw=sw, swa_layers=swa_layers,
      norm_eps=kv.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-6),
      logit_scale=kv.get(f"{a}.logit_scale", 1.0), logit_softcap=kv.get(f"{a}.final_logit_softcapping", 0.0),
      n_experts=kv[f"{a}.expert_count"], n_experts_per_tok=kv[f"{a}.expert_used_count"],
      routed_scale=kv.get(f"{a}.expert_weights_scale", 1.0),
      situ_beta=kv[f"{a}.activation.situ_beta"], situ_linear_beta=kv[f"{a}.activation.situ_linear_beta"],
      attn_res_block_size=kv.get(f"{a}.attn_res.block_size", 0),
      rel_length=kv[f"{a}.attention.relative_length"],
      qk_clip=kv[f"{a}.attention.qk_clip"], rel_clip=kv[f"{a}.attention.relative_clip"],
      log_scale_floor=kv[f"{a}.attention.log_scale_floor"], log_scale_alpha=kv[f"{a}.attention.log_scale_alpha"],
      conv_kernel=kv[f"{a}.shortconv.l_cache"],
      loop_start=kv.get(f"{a}.loop.start", 0), loop_end=kv.get(f"{a}.loop.end", 0), loop_count=kv.get(f"{a}.loop.count", 1),
    )

def _attn_res_mix(xs:Tensor, qw:Tensor|None, eps:float, n_q:int=1) -> Tensor:
  xn = rmsnorm(xs, None, eps)
  if qw is None: return xn.squeeze(2) if n_q == 1 else xn.expand(xs.shape[0], xs.shape[1], n_q, xs.shape[3])
  scores = (xn.unsqueeze(-2) * qw.float().reshape(-1, xs.shape[-1])).sum(-1) * (int(xs.shape[-1]) ** -0.5)
  out = (scores.softmax(2).unsqueeze(-1) * xn.unsqueeze(3)).sum(2)
  return out if qw.ndim > 1 else out.squeeze(2)

def _loop_ctrl(msgs:Tensor, h:Tensor, w:dict[str, Tensor], p:str, n:str) -> Tensor:
  i = ("q", "k", "v", "ffn").index(n)
  m, hi = msgs[:, :, i], h if h.ndim == 3 else h[:, :, i]
  z = linear(rmsnorm(hi, None, 1e-6).cat(rmsnorm(m, None, 1e-6), dim=-1), w[f"{p}loop_{n}_ctrl_down.weight"])
  return hi * (1.0 - linear(z, w[f"{p}loop_{n}_ctrl_forget.weight"]).tanh()) + m * linear(z, w[f"{p}loop_{n}_ctrl_gain.weight"]).tanh()

def _clip_norm(x:Tensor, limit:float) -> Tensor:
  return x * (limit / x.square().sum(-1, keepdim=True).sqrt().maximum(limit))

def _short_conv(x:Tensor, w_conv:Tensor, n_kv:int, taps:Tensor|None=None) -> Tensor:
  (B, T, C), K = x.shape, int(w_conv.shape[-1])
  w = w_conv.float()
  if taps is not None: w = w + taps.float().reshape(B, T, n_kv, K).flip(-1).repeat_interleave(int(C) // n_kv, dim=2)
  xp = x.float().pad((None, (K - 1, 0), None))
  out = functools.reduce(lambda a, b: a + b, (xp[:, j:j + T] * w[..., j] for j in range(K)))
  return (x.float() + out) / math.sqrt((1 if taps is None else 2) * K + 1)

def _rel_sink_sdpa(q:Tensor, k:Tensor, v:Tensor, rel:Tensor, sink:Tensor, window:int) -> Tensor:
  B, H, T, hd = q.shape
  k_rep, v_rep = k.repeat_interleave(int(H) // int(k.shape[1]), dim=1), v.repeat_interleave(int(H) // int(k.shape[1]), dim=1)
  q_pos, k_pos = Tensor.arange(T).to(q.device).reshape(T, 1), Tensor.arange(T).to(q.device).reshape(1, T)
  dist = (q_pos - k_pos).clamp(0, rel.shape[-1])
  bias = rel.pad((0, 1)).gather(-1, dist.expand(B, H, T, T).cast(dtypes.int32))
  valid = (k_pos <= q_pos) & (k_pos > q_pos - window) if window else (k_pos <= q_pos)
  qk = (q.float() @ k_rep.float().transpose(-2, -1)) / math.sqrt(hd) + bias + valid.where(0.0, -math.inf)
  m = qk.max(-1, keepdim=True).maximum(sink.float())
  p = (qk - m).exp()
  return (p / (p.sum(-1, keepdim=True) + (sink.float() - m).exp())) @ v_rep.float()

def _run_block(i:int, x:Tensor, prev_pass:Tensor|None, w:dict[str, Tensor], c:Inkling2Config) -> Tensor:
  p, is_swa, B, T = f"blk.{i}.", c.swa_layers[i], int(x.shape[0]), int(x.shape[1])
  window, new_blk = (c.sw if is_swa else 0), (c.attn_res_block_size > 0 and i % c.attn_res_block_size == 0)
  msgs = None if prev_pass is None else _attn_res_mix(prev_pass, w[p + "loop_msg_query.weight"], c.norm_eps)
  h = _attn_res_mix(x, w.get(p + "attn_res_query.weight"), c.norm_eps, n_q=1 if is_swa else 3)
  if msgs is not None: h = Tensor.stack(*(_loop_ctrl(msgs, h, w, p, n) for n in ("q", "k", "v")), dim=2)
  if is_swa:
    hn = rmsnorm(h, w[p + "attn_norm.weight"], c.norm_eps)
    xq, xk, xv = (hn, hn, hn) if hn.ndim == 3 else (hn[:, :, 0], hn[:, :, 1], hn[:, :, 2])
  else:
    xq = rmsnorm(h[:, :, 0], w[p + "attn_q_inp_norm.weight"], c.norm_eps)
    xk = rmsnorm(h[:, :, 1], w[p + "attn_k_inp_norm.weight"], c.norm_eps)
    xv = rmsnorm(h[:, :, 2], w[p + "attn_v_inp_norm.weight"], c.norm_eps)
  pos = Tensor.arange(T).to(x.device)
  log_scale = 1.0 if is_swa else (1.0 + c.log_scale_alpha * ((pos + 1).float() / c.log_scale_floor).maximum(1.0).log()).reshape(1, T, 1, 1)
  q = _clip_norm(linear(xq, w[p + "attn_q.weight"]).reshape(B, T, c.n_heads, c.head_dim).float() * w[p + "attn_q_clip.weight"].float(),
                 c.qk_clip) * log_scale
  k = _clip_norm(_short_conv(linear(xk, w[p + "attn_k.weight"]), w[p + "attn_k_conv.weight"], c.n_kv_heads,
                             None if is_swa else linear(xk, w[p + "attn_k_conv_proj.weight"])).reshape(B, T, c.n_kv_heads, c.head_dim), c.qk_clip)
  v = rmsnorm(_short_conv(linear(xv, w[p + "attn_v.weight"]), w[p + "attn_v_conv.weight"], c.n_kv_heads,
                          None if is_swa else linear(xv, w[p + "attn_v_conv_proj.weight"])).reshape(B, T, c.n_kv_heads, c.head_dim), None, c.norm_eps)
  rel_q = _clip_norm(linear(xq, w[p + "attn_rel.weight"]).reshape(B, T, c.n_heads, c.rel_length).float() * w[p + "attn_rel_clip.weight"].float(),
                     c.rel_clip) * log_scale
  rel = (rel_q @ w[p + "attn_rel_bias.weight"].float().T).transpose(1, 2)
  sink = linear(xq, w[p + "attn_sink_proj.weight"]).transpose(1, 2).unsqueeze(-1).float()
  attn = _rel_sink_sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), rel, sink, window).transpose(1, 2).reshape(B, T, -1)
  attn_out = _short_conv(linear(attn * linear(xq, w[p + "attn_gate.weight"]).float().sigmoid(), w[p + "attn_output.weight"]),
                         w[p + "attn_post_conv.weight"], c.n_kv_heads)
  x = x.cat(attn_out.unsqueeze(2), dim=2) if new_blk else x[:, :, :-1].cat(x[:, :, -1:] + attn_out.unsqueeze(2), dim=2)

  hf = _attn_res_mix(x, w[p + "ffn_res_query.weight"], c.norm_eps)
  if msgs is not None: hf = _loop_ctrl(msgs, hf, w, p, "ffn")
  hf = rmsnorm(hf, w[p + "ffn_norm.weight"], c.norm_eps)
  scores = linear(hf, w[p + "ffn_gate_inp.weight"]).float().sigmoid()
  route = scores + w[p + "exp_probs_b.bias"].float() if (p + "exp_probs_b.bias") in w else scores
  sel = route.topk(c.n_experts_per_tok, dim=-1)[1]
  probs = scores.gather(-1, sel)
  probs = (probs / probs.sum(-1, keepdim=True)) * c.routed_scale
  gu = (hf.float().unsqueeze(2).unsqueeze(-2) @ w[p + "ffn_gate_up_exps.weight"][sel].float().transpose(-1, -2)).squeeze(-2)
  if (s := w.get(p + "ffn_gate_up_exps.scale")) is not None: gu = gu * s[sel].float().unsqueeze(-1)
  gate, up = gu.chunk(2, -1)
  act = (gate / c.situ_beta).tanh() * c.situ_beta * gate.sigmoid() * (up / c.situ_linear_beta).tanh() * c.situ_linear_beta
  dn = (act.unsqueeze(-2) @ w[p + "ffn_down_exps.weight"][sel].float().transpose(-1, -2)).squeeze(-2)
  if (s := w.get(p + "ffn_down_exps.scale")) is not None: dn = dn * s[sel].float().unsqueeze(-1)
  ffn_out = _short_conv((dn * probs.unsqueeze(-1)).sum(-2), w[p + "ffn_post_conv.weight"], c.n_kv_heads)
  return x[:, :, :-1].cat(x[:, :, -1:] + ffn_out.unsqueeze(2), dim=2)

def inkling2_spec(tokens:Tensor, w:dict[str, Tensor], c:Inkling2Config) -> Tensor:
  x = rmsnorm(w["token_embd.weight"][tokens.to(w["token_embd.weight"].device)], w["token_embd_norm.weight"], c.norm_eps).unsqueeze(2)
  has_loop = c.loop_count > 1 and c.loop_end > c.loop_start
  for i in range(c.loop_start if has_loop else c.n_blk):
    x = _run_block(i, x, None, w, c)
  if has_loop:
    prelude, h, prev_pass = x, x, None
    for p_idx in range(c.loop_count):
      if p_idx > 0: prev_pass, h = h[:, :, prelude.shape[2]:], prelude
      for i in range(c.loop_start, c.loop_end): h = _run_block(i, h, prev_pass, w, c)
    x = h
    for i in range(c.loop_end, c.n_blk): x = _run_block(i, x, None, w, c)
  x = rmsnorm(_attn_res_mix(x, w["output_res_query.weight"], c.norm_eps), w["output_norm.weight"], c.norm_eps)
  return finalize_logits(linear(x, w["output.weight"]), c.vocab_size, c.logit_scale, c.logit_softcap)
