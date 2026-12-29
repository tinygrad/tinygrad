from __future__ import annotations
from dataclasses import dataclass
import functools, itertools, math
from tinygrad import Tensor, dtypes
from slopkernels.specs.ops import apply_rope, causal_sdpa, finalize_logits, linear, rmsnorm, rope_freqs

@dataclass(frozen=True)
class Qwen4Config:
  n_blk: int
  dim: int
  num_experts_per_tok: int
  n_heads: int
  n_kv_heads: int
  head_dim: int
  rope_dim: int
  rope_theta: float
  vocab_size: int
  max_context: int
  norm_eps: float
  ssm_layers: tuple[bool, ...]
  conv_kernel: int
  n_k_heads: int
  head_k_dim: int
  n_v_heads: int
  head_v_dim: int
  hc_count: int
  hc_low_rank: int
  indexer_n_heads: int
  indexer_head_dim: int
  indexer_top_k: int
  indexer_kpool: int
  ple_layers: tuple[int, ...]
  ple_multipliers: tuple[int, ...]
  ple_vocab_sizes: tuple[int, ...]
  ple_pad: int
  ple_conv_kernel: int

  @staticmethod
  def from_kv(kv:dict, weights:dict[str, Tensor], max_context:int|None=None) -> Qwen4Config:
    a, n_blk = "qwen4exp", kv["qwen4exp.block_count"] - kv.get("qwen4exp.nextn_predict_layers", 0)
    dim, n_heads = kv[f"{a}.embedding_length"], kv[f"{a}.attention.head_count"]
    head_dim = kv.get(f"{a}.attention.key_length", dim // n_heads)
    ctx, n_v = kv[f"{a}.context_length"], kv[f"{a}.ssm.time_step_rank"]
    ssm_layers = (tuple(bool(x) for x in kv[f"{a}.attention.recurrent_layers"][:n_blk]) if f"{a}.attention.recurrent_layers" in kv
                  else tuple((i + 1) % kv[f"{a}.full_attention_interval"] != 0 for i in range(n_blk)))
    return Qwen4Config(
      n_blk=n_blk, dim=dim, num_experts_per_tok=kv[f"{a}.expert_used_count"],
      n_heads=n_heads, n_kv_heads=kv[f"{a}.attention.head_count_kv"], head_dim=head_dim,
      rope_dim=kv.get(f"{a}.rope.dimension_count", head_dim), rope_theta=kv.get(f"{a}.rope.freq_base", 10000000.0),
      vocab_size=len(kv.get("tokenizer.ggml.tokens", ())) or kv.get(f"{a}.vocab_size", int(weights["token_embd.weight"].shape[0])),
      max_context=min(max_context, ctx) if max_context is not None else ctx,
      norm_eps=kv.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-6), ssm_layers=ssm_layers,
      conv_kernel=kv[f"{a}.ssm.conv_kernel"], n_k_heads=kv[f"{a}.ssm.group_count"], head_k_dim=kv[f"{a}.ssm.state_size"],
      n_v_heads=n_v, head_v_dim=kv[f"{a}.ssm.inner_size"] // n_v,
      hc_count=kv[f"{a}.hyper_connection.count"], hc_low_rank=kv[f"{a}.hyper_connection.low_rank"],
      indexer_n_heads=kv[f"{a}.attention.indexer.head_count"], indexer_head_dim=kv[f"{a}.attention.indexer.key_length"],
      indexer_top_k=kv[f"{a}.attention.indexer.top_k"] * kv.get(f"{a}.attention.indexer.block_size", 1),
      indexer_kpool=max(kv[f"{a}.attention.compress_ratios"]),
      ple_layers=tuple(kv.get(f"{a}.ple.layers", ())),
      ple_multipliers=tuple(kv.get(f"{a}.ple.layer_multipliers", ())),
      ple_vocab_sizes=tuple(kv.get(f"{a}.ple.head_vocab_sizes", ())),
      ple_pad=kv.get(f"{a}.ple.eos_token_id", 0), ple_conv_kernel=kv.get(f"{a}.ple.conv_kernel", 0),
    )

def ple_hash_ids(tokens:list[int], start_pos:int, n_toks:int, c:Qwen4Config, layer_idx:int=0) -> list[list[int]]:
  n_l = len(c.ple_layers)
  m_per, h_per = len(c.ple_multipliers) // n_l, len(c.ple_vocab_sizes) // n_l
  mults = c.ple_multipliers[layer_idx * m_per:(layer_idx + 1) * m_per]
  vs = c.ple_vocab_sizes[layer_idx * h_per:(layer_idx + 1) * h_per]
  offsets = list(itertools.accumulate(vs, initial=sum(c.ple_vocab_sizes[:layer_idx * h_per])))
  n, ids = len(mults), []
  for p in range(start_pos, start_pos + n_toks):
    ctx = [c.ple_pad if p < i or c.ple_pad in tokens[p - i:p] else tokens[p - i] for i in range(n)]
    hashes = list(itertools.accumulate((t * m for t, m in zip(ctx, mults)), lambda a, b: a ^ b))[1:]
    ids.append([hashes[j * (n - 1) // len(vs)] % v + o for j, (v, o) in enumerate(zip(vs, offsets))])
  return ids

def _grouped_rmsnorm(x:Tensor, w:Tensor, eps:float) -> Tensor:
  return rmsnorm(x, None, eps) * w.float().reshape(x.shape[-2:])

def _qsa_mask(h:Tensor, w:dict[str, Tensor], p:str, c:Qwen4Config, freqs:Tensor) -> Tensor:
  B, T, _ = h.shape
  kp, top_p = c.indexer_kpool, c.indexer_top_k // c.indexer_kpool
  n_pad = ((T + kp - 1) // kp) * kp
  k_raw = linear(h, w[p+"indexer.k_proj.weight"]).float()
  if n_pad > T: k_raw = k_raw.pad(((0, 0), (0, n_pad - T), (0, 0)))
  k_p = rmsnorm(k_raw.reshape(B, -1, kp, c.indexer_head_dim).mean(2), w[p+"indexer.k_norm.weight"], c.norm_eps)
  k_p = apply_rope(k_p.unsqueeze(1), freqs[:n_pad:kp], interleaved=False).squeeze(1)
  iq = rmsnorm(linear(h, w[p+"indexer.q_proj.weight"]).reshape(B, T, c.indexer_n_heads, c.indexer_head_dim),
               w[p+"indexer.q_norm.weight"], c.norm_eps)
  iq = apply_rope(iq.transpose(1, 2), freqs[:T], interleaved=False).transpose(1, 2)
  scores = ((iq @ k_p.transpose(-1, -2).unsqueeze(1)).relu() * (c.indexer_head_dim ** -0.5)).sum(2).unsqueeze(1)
  q_pos = Tensor.arange(T).to(h.device).reshape(1, 1, T, 1)
  k_pos = Tensor.arange(T).to(h.device)
  scores = ((Tensor.arange(scores.shape[-1]).to(h.device) + 1) * kp <= q_pos + 1).where(scores, -math.inf)
  if int(scores.shape[-1]) > top_p: picked = scores.zeros_like(dtype=dtypes.bool).scatter(-1, scores.topk(top_p)[1], True)
  else: picked = scores.ones_like(dtype=dtypes.bool)
  picked = picked.repeat_interleave(kp, dim=-1)[..., :T]
  return ((picked | (k_pos >= (q_pos + 1) // kp * kp)) & (k_pos <= q_pos)).where(0.0, -math.inf).cast(h.dtype)

def qwen4_spec(tokens:Tensor, w:dict[str, Tensor], c:Qwen4Config, ple_table:Tensor|None=None) -> Tensor:
  B, T = int(tokens.shape[0]), int(tokens.shape[1])
  dev = w["token_embd.weight"].device
  tok_list = [int(v) for v in tokens.flatten().numpy()] if ple_table is not None else []
  x = w["token_embd.weight"][tokens.to(dev)].float().unsqueeze(2).expand(B, T, c.hc_count, c.dim).contiguous()
  freqs = rope_freqs(c.rope_dim, max(T, c.max_context), c.rope_theta, dev)
  qd, vd = c.n_k_heads * c.head_k_dim, c.n_v_heads * c.head_v_dim
  conv_ch = 2 * qd + vd
  for i in range(c.n_blk):
    p = f"blk.{i}."
    if ple_table is not None and i in c.ple_layers:
      assert B == 1
      ids = ple_hash_ids(tok_list, 0, T, c, c.ple_layers.index(i))
      emb = ple_table[Tensor(ids, dtype=dtypes.int32).to(ple_table.device)].to(dev).reshape(1, T, -1).float()
      pk, pv = linear(emb, w[p+"ple_key.weight"]).reshape(1, T, c.hc_count, c.dim), linear(emb, w[p+"ple_value.weight"])
      kq = _grouped_rmsnorm(pk, w[p+"ple_norm_key.weight"], c.norm_eps) * _grouped_rmsnorm(x, w[p+"ple_norm_query.weight"], c.norm_eps)
      s = kq.sum(-1, keepdim=True) * (c.dim ** -0.5)
      gated = pv.unsqueeze(2) * (s.sign() * s.abs().clamp(min_=1e-6).sqrt()).sigmoid()
      nc = _grouped_rmsnorm(gated, w[p+"ple_norm_conv.weight"], c.norm_eps).flatten(2)
      dil = len(c.ple_multipliers) // len(c.ple_layers)
      win = nc.pad((None, ((c.ple_conv_kernel - 1) * dil, 0), None))
      cw = w[p+"ple_conv1d.weight"].float()
      conv = functools.reduce(lambda a, b: a + b, (win[:, d * dil:d * dil + T] * cw[..., d] for d in range(c.ple_conv_kernel))).silu()
      x = x + gated + conv.reshape(1, T, c.hc_count, c.dim)

    xn = _grouped_rmsnorm(x, w[p+"hc_attn_norm.weight"], c.norm_eps).flatten(2)
    down, inject = (linear(xn, w[p+"hc_attn_down_inject.weight"]) / c.hc_count).split([c.hc_low_rank, c.hc_count], dim=-1)
    h = (linear(down.silu(), w[p+"hc_attn_up.weight"]).sigmoid() * xn).reshape(B, T, c.hc_count, c.dim).mean(2)

    if c.ssm_layers[i]:
      qkv, out_gate = linear(h, w[p+"attn_qkv_gate.weight"]).split([conv_ch, vd], dim=-1)
      out_gate = out_gate.reshape(B, T, c.n_v_heads, c.head_v_dim)
      beta, alpha = linear(h, w[p+"ssm_beta_alpha.weight"]).chunk(2, dim=-1)
      beta = beta.sigmoid().reshape(B, T, c.n_v_heads).transpose(1, 2).float()
      alpha = ((alpha.float() + w[p+"ssm_dt.bias"].float()).softplus() * w[p+"ssm_a"].float()).exp()
      alpha = alpha.reshape(B, T, c.n_v_heads, 1).transpose(1, 2)
      win = qkv.pad((None, (c.conv_kernel - 1, 0), None))
      cw = w[p+"ssm_conv1d.weight"].flatten(1).float()
      conv = functools.reduce(lambda a, b: a + b, (win[:, d:d + T] * cw[..., d] for d in range(c.conv_kernel))).silu()
      q, k, v = conv.split([qd, qd, vd], dim=-1)
      q, k = (((zr := z.reshape(B, T, c.n_k_heads, c.head_k_dim)) * (zr.square().sum(-1, keepdim=True) + 1e-6).rsqrt())
              .repeat(1, 1, c.n_v_heads // c.n_k_heads, 1).transpose(1, 2) for z in (q, k))
      q, v = q * c.head_k_dim**-0.5, v.reshape(B, T, c.n_v_heads, c.head_v_dim).transpose(1, 2).float()
      state, outs = Tensor.zeros(B, c.n_v_heads, c.head_v_dim, c.head_k_dim, device=dev), []
      for t in range(T):
        s1 = state * alpha[:, :, t:t + 1, :]
        kt, qt, vt, bt = k[:, :, t:t + 1, :], q[:, :, t:t + 1, :], v[:, :, t, :, None], beta[:, :, t, None, None]
        state = s1 + ((vt - (s1 * kt).sum(-1, keepdim=True)) * bt) * kt
        outs.append((state * qt).sum(-1))
      core = Tensor.stack(*outs, dim=1)
      z = rmsnorm(core, w[p+"ssm_norm.weight"], c.norm_eps) * out_gate.sigmoid()
      sub = linear(z.reshape(B, T, vd), w[p+"ssm_out.weight"])
    else:
      qg = linear(h, w[p+"attn_q.weight"]).reshape(B, T, c.n_heads, 2, c.head_dim)
      q, gate = qg[:, :, :, 0, :].transpose(1, 2), qg[:, :, :, 1, :].reshape(B, T, c.n_heads * c.head_dim)
      k = linear(h, w[p+"attn_k.weight"]).reshape(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
      v = linear(h, w[p+"attn_v.weight"]).reshape(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
      q, k = rmsnorm(q, w[p+"attn_q_norm.weight"], c.norm_eps), rmsnorm(k, w[p+"attn_k_norm.weight"], c.norm_eps)
      q, k = apply_rope(q, freqs[:T], interleaved=False), apply_rope(k, freqs[:T], interleaved=False)
      attn = (q.scaled_dot_product_attention(k, v, attn_mask=_qsa_mask(h, w, p, c, freqs), enable_gqa=True)
              if c.max_context > c.indexer_top_k else causal_sdpa(q, k, v))
      sub = linear(attn.transpose(1, 2).reshape(B, T, -1) * gate.sigmoid(), w[p+"attn_output.weight"])
    x = x + sub.unsqueeze(2) * inject.sigmoid().unsqueeze(-1) * 2

    xn = _grouped_rmsnorm(x, w[p+"hc_ffn_norm.weight"], c.norm_eps).flatten(2)
    down, inject = (linear(xn, w[p+"hc_ffn_down_inject.weight"]) / c.hc_count).split([c.hc_low_rank, c.hc_count], dim=-1)
    h = (linear(down.silu(), w[p+"hc_ffn_up.weight"]).sigmoid() * xn).reshape(B, T, c.hc_count, c.dim).mean(2)

    r_logits = linear(h, w[p+"ffn_gate_inp.weight"]).float()
    top_v, sel = r_logits.topk(c.num_experts_per_tok)
    probs = top_v.softmax(-1)
    he = h.unsqueeze(2).unsqueeze(-2)
    eg = (he @ w[p+"ffn_gate_exps.weight"][sel].transpose(-1, -2)).squeeze(-2)
    eu = (he @ w[p+"ffn_up_exps.weight"][sel].transpose(-1, -2)).squeeze(-2)
    x_down = ((eg.silu() * eu).unsqueeze(-2) @ w[p+"ffn_down_exps.weight"][sel].transpose(-1, -2)).squeeze(-2)
    routed = (x_down * probs.unsqueeze(-1)).sum(-2)
    shexp = linear(linear(h, w[p+"ffn_gate_shexp.weight"]).silu() * linear(h, w[p+"ffn_up_shexp.weight"]), w[p+"ffn_down_shexp.weight"])
    shexp = shexp * (h * w[p+"ffn_gate_inp_shexp.weight"].float()).sum(-1, keepdim=True).sigmoid()
    x = x + (routed + shexp).unsqueeze(2) * inject.sigmoid().unsqueeze(-1) * 2

  xn = _grouped_rmsnorm(x, w["output_hc_norm.weight"], c.norm_eps).flatten(2)
  down = linear(xn, w["output_hc_down.weight"]) / c.hc_count
  h_out = (linear(down.silu(), w["output_hc_up.weight"]).sigmoid() * xn).reshape(B, T, c.hc_count, c.dim).mean(2)
  return finalize_logits(linear(h_out, w["output.weight"]), c.vocab_size)
