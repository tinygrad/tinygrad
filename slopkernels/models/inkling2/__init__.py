from __future__ import annotations
import functools, math
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.helpers import round_up, unwrap
from tinygrad.llm import ops
from tinygrad.llm.gguf import find_packed
from tinygrad.llm.runner import LLMRunner
from tinygrad.uop.ops import Ops
from slopkernels.models.helpers import embed, kv_update, make_lin, packed_weights, prefill_sizes, sample
from slopkernels.specs.inkling2 import Inkling2Config
from slopkernels.specs.ops import rmsnorm

def _clip_norm(x:Tensor, limit:float) -> Tensor:
  return x * (limit / x.square().sum(-1, keepdim=True).sqrt().maximum(limit))

def _topk_idx(x:Tensor, k:int) -> Tensor:
  if (idx := ops.topk_indices(x, k)) is not None: return idx
  n = int(x.shape[-1])
  idx = Tensor.arange(n).to(x.device)
  cmp = (x.unsqueeze(-1) > x.unsqueeze(-2)) | ((x.unsqueeze(-1) == x.unsqueeze(-2)) & (idx.reshape(1, 1, n, 1) < idx.reshape(1, 1, 1, n)))
  vals = idx.reshape(1, 1, n).cast(x.dtype).expand(x.shape)
  return x.const_like(0).scatter(-1, cmp.sum(-1).cast(dtypes.int32), vals)[:, :, n - k:].cast(dtypes.int32)

def build(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None) -> LLMRunner:
  c, dev = Inkling2Config.from_kv(kv, weights, max_context), weights["token_embd.weight"].device
  if isinstance(dev, tuple): raise NotImplementedError("tensor parallel is not supported for relative attention")
  weights = {k: v for k, v in weights.items() if not k.startswith("blk.") or int(k.split(".")[1]) < c.n_blk}

  packed = packed_weights(weights)
  exp_packed = {k: fp for k, w in weights.items() if w.ndim == 3 and (fp := find_packed(w, int(w.shape[-1]))) is not None}
  dense_ws = [k for k, w in weights.items() if k not in packed and w.uop.op is Ops.CAST
              and k.endswith(("ffn_gate_inp.weight", "attn_sink_proj.weight", "attn_k_conv_proj.weight", "attn_v_conv_proj.weight"))]
  for k in dense_ws: weights[k] = weights[k].contiguous()
  _lin = make_lin(weights, packed)

  cs_list, _, max_phys = prefill_sizes(c.max_context, chunk_sizes)
  ring_n = round_up(max(c.sw * 2, c.sw + max(cs_list, default=1)), 64) if c.sw > 0 else max_phys
  ring = ring_n if any(c.swa_layers) and ring_n < c.max_context else 0
  conv_ring = (c.conv_kernel - 1) + max(32, max(cs_list, default=1))

  caches: list[Tensor] = []
  def _make_slot(i:int) -> tuple[int, Tensor, Tensor, Tensor, Tensor, Tensor]:
    kv_c = Tensor.zeros(2, 1, c.n_kv_heads, ring if ring and c.swa_layers[i] else max_phys, c.head_dim, dtype=dtypes.half, device=dev)
    k_st = Tensor.zeros(1, conv_ring, c.n_kv_heads * c.head_dim, device=dev)
    v_st = Tensor.zeros(1, conv_ring, c.n_kv_heads * c.head_dim, device=dev)
    ap_st = Tensor.zeros(1, conv_ring, c.dim, device=dev)
    fp_st = Tensor.zeros(1, conv_ring, c.dim, device=dev)
    caches.extend((kv_c, k_st, v_st, ap_st, fp_st))
    return (i, kv_c, k_st, v_st, ap_st, fp_st)

  has_loop = c.loop_count > 1 and c.loop_end > c.loop_start
  prelude_slots = [_make_slot(i) for i in range(c.loop_start if has_loop else c.n_blk)]
  loop_passes = [[_make_slot(i) for i in range(c.loop_start, c.loop_end)] for _ in range(c.loop_count)] if has_loop else []
  epilogue_slots = [_make_slot(i) for i in range(c.loop_end, c.n_blk)] if has_loop else []
  Tensor.realize(*caches, *(weights[k] for k in dense_ws))

  def _res_mix(xs:Tensor, qw:Tensor|None, n_q:int=1) -> Tensor:
    if qw is None:
      xn = rmsnorm(xs, None, c.norm_eps)
      return xn.squeeze(2) if n_q == 1 else xn.expand(xs.shape[0], xs.shape[1], n_q, xs.shape[3])
    return unwrap(ops.attn_res_mix(xs, qw, normed=True, norm_eps=c.norm_eps))

  def _loop_ctrl(msgs:Tensor, h:Tensor, p:str, n:str) -> Tensor:
    i = ("q", "k", "v", "ffn").index(n)
    wd, wf, wg = weights[f"{p}loop_{n}_ctrl_down.weight"], weights[f"{p}loop_{n}_ctrl_forget.weight"], weights[f"{p}loop_{n}_ctrl_gain.weight"]
    return unwrap(ops.loop_ctrl(msgs, h, wd, wf, wg, i))

  def _conv(state:Tensor, x:Tensor, w_conv:Tensor, sp:int|UOp, taps:Tensor|None=None) -> Tensor:
    (B, T, C), T_pad, K, R = x.shape, int(x.max_shape[1]), int(w_conv.shape[-1]), int(state.shape[1])
    hist, p = K - 1, sp % R
    w = w_conv.float()
    if taps is not None:
      w = w + taps.float().pad_to((B, T_pad, int(taps.shape[-1]))).reshape(B, T_pad, c.n_kv_heads, K).flip(-1).repeat_interleave(
        int(C) // c.n_kv_heads, dim=2)
    if T_pad == 1:
      ring_buf = Tensor(state.uop.after(state[:, p:p + 1].uop.store(x.cast(state.dtype).uop)))
    else:
      in_range = ((Tensor.arange(R).to(dev) + Tensor(R - p)) % R < Tensor(T)).reshape(1, R, 1)
      xc = x.cast(state.dtype).pad_to((B, R, C))
      ring_buf = Tensor(state.uop.after(state.uop.store(in_range.where(xc.cat(xc, dim=1)[:, R - p:2 * R - p], state).uop)))
    t = Tensor(sp) + Tensor.arange(T_pad).to(dev) - hist
    out = functools.reduce(lambda a, b: a + b, (((s := t + j) >= 0).reshape(1, T_pad, 1).where(ring_buf[:, (s + R) % R], 0) * w[..., j]
                                                for j in range(K)))
    return (x.float() + out[:, :T]) / math.sqrt((1 if taps is None else 2) * K + 1)

  def _exp_lin(prefix_name:str, sel:Tensor, x:Tensor) -> Tensor:
    w_key, s_key = prefix_name + ".weight", prefix_name + ".scale"
    w = weights[w_key]
    if (ep := exp_packed.get(w_key)) is not None and (o := ops.expert_moe(ep[1], w, sel, x, ep[0])) is not None: out = o
    else: out = (x.float().unsqueeze(-2) @ w[sel].float().transpose(-1, -2)).contiguous().squeeze(-2)
    return out * weights[s_key][sel].unsqueeze(-1) if s_key in weights else out

  def _run_slot(slot:tuple[int, Tensor, Tensor, Tensor, Tensor, Tensor], x:Tensor, prev_pass:Tensor|None, sp:int|UOp) -> Tensor:
    i, kv_c, k_st, v_st, ap_st, fp_st = slot
    p, is_swa, T = f"blk.{i}.", c.swa_layers[i], x.shape[1]
    window, ring_i = (c.sw, ring) if is_swa else (0, 0)
    new_blk = c.attn_res_block_size > 0 and i % c.attn_res_block_size == 0

    msgs = None if prev_pass is None else _res_mix(prev_pass, weights[p + "loop_msg_query.weight"])
    h = _res_mix(x, weights.get(p + "attn_res_query.weight"), n_q=1 if is_swa else 3)
    if msgs is not None: h = Tensor.stack(*(_loop_ctrl(msgs, h, p, n) for n in ("q", "k", "v")), dim=2)
    if is_swa:
      hn = rmsnorm(h, weights[p + "attn_norm.weight"], c.norm_eps)
      xq, xk, xv = (hn, hn, hn) if hn.ndim == 3 else (hn[:, :, 0], hn[:, :, 1], hn[:, :, 2])
    else:
      xq = rmsnorm(h[:, :, 0], weights[p + "attn_q_inp_norm.weight"], c.norm_eps)
      xk = rmsnorm(h[:, :, 1], weights[p + "attn_k_inp_norm.weight"], c.norm_eps)
      xv = rmsnorm(h[:, :, 2], weights[p + "attn_v_inp_norm.weight"], c.norm_eps)

    pos = Tensor(sp) + Tensor.arange(T).to(dev)
    log_scale = 1.0 if is_swa else (1.0 + c.log_scale_alpha * ((pos + 1).float() / c.log_scale_floor).maximum(1.0).log()).reshape(1, T, 1, 1)
    q = _clip_norm(_lin(p + "attn_q.weight", xq).reshape(1, T, c.n_heads, c.head_dim).float() * weights[p + "attn_q_clip.weight"],
                   c.qk_clip) * log_scale
    k = _clip_norm(_conv(k_st, _lin(p + "attn_k.weight", xk), weights[p + "attn_k_conv.weight"], sp,
                         None if is_swa else _lin(p + "attn_k_conv_proj.weight", xk)).reshape(1, T, c.n_kv_heads, c.head_dim), c.qk_clip)
    v = rmsnorm(_conv(v_st, _lin(p + "attn_v.weight", xv), weights[p + "attn_v_conv.weight"], sp,
                      None if is_swa else _lin(p + "attn_v_conv_proj.weight", xv)).reshape(1, T, c.n_kv_heads, c.head_dim), None, c.norm_eps)
    rel_q = _clip_norm(_lin(p + "attn_rel.weight", xq).reshape(1, T, c.n_heads, c.rel_length).float() * weights[p + "attn_rel_clip.weight"],
                       c.rel_clip) * log_scale
    rel = (rel_q @ weights[p + "attn_rel_bias.weight"].T).transpose(1, 2)
    sink = _lin(p + "attn_sink_proj.weight", xq).transpose(1, 2).float().contiguous()
    ckv = kv_update(kv_c, Tensor.stack(k, v).transpose(2, 3), sp, ring_i).transpose(0, 1)
    attn = unwrap(ops.rel_flash_attn(q, ckv, rel, sink, sp, T, window=window, ring=ring_i)).transpose(1, 2).reshape(1, T, -1)
    attn_out = _conv(ap_st, _lin(p + "attn_output.weight", attn * _lin(p + "attn_gate.weight", xq).float().sigmoid()),
                     weights[p + "attn_post_conv.weight"], sp)
    x = x.cat(attn_out.unsqueeze(2), dim=2) if new_blk else x[:, :, :-1].cat(x[:, :, -1:] + attn_out.unsqueeze(2), dim=2)

    hf = _res_mix(x, weights[p + "ffn_res_query.weight"])
    if msgs is not None: hf = _loop_ctrl(msgs, hf, p, "ffn")
    hf = rmsnorm(hf, weights[p + "ffn_norm.weight"], c.norm_eps)
    scores = _lin(p + "ffn_gate_inp.weight", hf).float().sigmoid()
    route = scores + weights[p + "exp_probs_b.bias"] if (p + "exp_probs_b.bias") in weights else scores
    sel = _topk_idx(route, c.n_experts_per_tok)
    probs = scores.gather(-1, sel)
    probs = (probs / probs.sum(-1, keepdim=True)) * c.routed_scale
    gate, up = _exp_lin(p + "ffn_gate_up_exps", sel, hf.unsqueeze(2)).chunk(2, -1)
    act = ((gate / c.situ_beta).tanh() * c.situ_beta * gate.sigmoid()
           * (up / c.situ_linear_beta).tanh() * c.situ_linear_beta).contiguous()
    dn = _exp_lin(p + "ffn_down_exps", sel, act)
    ffn_out = _conv(fp_st, (dn * probs.unsqueeze(-1)).sum(-2), weights[p + "ffn_post_conv.weight"], sp)
    return x[:, :, :-1].cat(x[:, :, -1:] + ffn_out.unsqueeze(2), dim=2)

  def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
    t_in = tokens.to(dev)
    x = rmsnorm(embed(weights["token_embd.weight"], t_in).float(), weights["token_embd_norm.weight"], c.norm_eps).unsqueeze(2)
    for slot in prelude_slots: x = _run_slot(slot, x, None, start_pos)
    if loop_passes:
      prelude, h, prev_pass = x, x, None
      for p_idx, pass_slots in enumerate(loop_passes):
        if p_idx > 0: prev_pass, h = h[:, :, prelude.shape[2]:], prelude
        for slot in pass_slots: h = _run_slot(slot, h, prev_pass, start_pos)
      x = h
      for slot in epilogue_slots: x = _run_slot(slot, x, None, start_pos)
    h_out = rmsnorm(_res_mix(x[:, -1:], weights["output_res_query.weight"]), weights["output_norm.weight"], c.norm_eps)
    lg = _lin("output.weight", h_out).float()[:, 0]
    return sample(lg, temperature, c.vocab_size, c.logit_scale, c.logit_softcap).to(tokens.device)

  return LLMRunner({cs: TinyJit(_step) for cs in (1, *cs_list)}, weights, c.max_context, c.sw, ring, recurrent=True, caches=caches)
