from __future__ import annotations
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.helpers import prod, round_up, unwrap
from tinygrad.llm import ops
from tinygrad.llm.runner import LLMRunner
from slopkernels.models.helpers import embed, make_lin, packed_weights, prefill_sizes, run_uop, sample as _sample_fallback
from slopkernels.models.muse import kernels as K
from slopkernels.specs.muse import MuseConfig
from slopkernels.specs.ops import rmsnorm, rope_freqs

def sample(lg:Tensor, temperature:Tensor, vocab_size:int, scale:float=1.0, softcap:float=0.0) -> Tensor:
  if isinstance(lg.device, str) and lg.dtype == dtypes.float32 and lg.ndim == 2 and int(lg.shape[0]) == 1:
    chunks = 128 if vocab_size >= 4096 else 32
    seed, cnt = Tensor._next_counter(lg.device, 1)
    k = K.logits_head(int(lg.shape[1]), vocab_size, scale=scale, softcap=softcap, chunks=chunks)
    return run_uop(k, (UOp.alloc((1, 1), dtypes.int32, device=lg.device),),
                   lg.contiguous(), temperature.to(lg.device).float().reshape(1), seed, cnt)[0]
  return _sample_fallback(lg, temperature, vocab_size, scale, softcap)

def build(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None) -> LLMRunner:
  c, dev = MuseConfig.from_kv(kv, weights, max_context), weights["token_embd.weight"].device
  weights = {k: v for k, v in weights.items() if not k.startswith("blk.") or int(k.split(".")[1]) < c.n_blk}
  ndev, sharded = (len(dev), True) if isinstance(dev, tuple) else (1, False)
  dim = int(weights["token_embd.weight"].shape[-1])
  # may exceed c.n_kv_heads when from_gguf repeats K/V weights for shard > n_kv_heads
  n_kv, h_ffn = int(weights["blk.0.attn_k.weight"].shape[0]) // c.head_dim, int(weights["blk.0.ffn_gate.weight"].shape[0])
  h_loc, kv_loc, ffn_loc = c.n_heads // ndev, n_kv // ndev, h_ffn // ndev

  cs_list, flen, max_phys = prefill_sizes(c.max_context, chunk_sizes)
  ring_n = round_up(max(c.sw * 2, c.sw + max(cs_list, default=1)), 64) if c.sw > 0 else max_phys
  ring = ring_n if any(c.swa_layers) and ring_n < c.max_context else 0

  packed = packed_weights(weights)
  _lin = make_lin(weights, packed)
  luts = {qt: Tensor(ops._iq_lut(qt, dev)) for qt in sorted({p[0] for p in packed.values()})}
  kvs = [Tensor.zeros(2, 1, n_kv, ring if ring and c.swa_layers[i] else max_phys, c.head_dim,
                      dtype=dtypes.half, device=None if sharded else dev) for i in range(c.n_blk)]
  if isinstance(dev, tuple): kvs = [kv.shard(dev, 2) for kv in kvs]
  frq_t = rope_freqs(c.head_dim, flen, c.rope_theta, dev)
  Tensor.realize(*kvs, *luts.values(), frq_t)

  def _dual_dec(k0:str, k1:str, h:Tensor, out_loc:int, do_swiglu:bool) -> tuple[Tensor, ...]|None:
    if (p0 := packed.get(k0)) is None or (p1 := packed.get(k1)) is None or h.dtype != dtypes.float32: return None
    if p0[4] != (0 if sharded else None) or p1[4] != p0[4]: return None
    rb0, rb1 = int(prod(int(d) for d in p0[1].uop.max_shard_shape)), int(prod(int(d) for d in p1[1].uop.max_shard_shape))
    kd = K.dual_quant_gemv(out_loc, dim, p0[0], rb0, p1[0], rb1, do_swiglu=do_swiglu)
    ax = 2 if sharded else None
    outs = ((UOp.alloc((1, 1, out_loc), dtypes.float32, device=dev, axis=ax),) if do_swiglu else
            (UOp.alloc((1, 1, out_loc), dtypes.float32, device=dev, axis=ax), UOp.alloc((1, 1, out_loc), dtypes.float32, device=dev, axis=ax)))
    return run_uop(kd, outs, p0[1], p1[1], h, luts[p0[0]], luts[p1[0]])

  def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
    T, T_pad = tokens.shape[1], int(tokens.max_shape[1])
    symbolic = isinstance(T, UOp)
    h_dt = dtypes.half if T_pad >= 16 and T_pad % 16 == 0 else dtypes.float32
    t_in = (tokens.pad_to((1, T_pad)) if symbolic else tokens).to(dev)
    w_a0 = weights["blk.0.attn_norm.weight"]
    if (pe := packed.get("token_embd.weight")) is not None and pe[4] is None:
      k_emb = K.embd_norm(dim, T_pad, pe[0], int(pe[1].numel()), eps=c.norm_eps, w_dt=w_a0.dtype, h_dt=h_dt)
      x, h = run_uop(k_emb, (UOp.alloc((1, T_pad, dim), dtypes.float32, device=dev), UOp.alloc((1, T_pad, dim), h_dt, device=dev)),
                     pe[1], luts[pe[0]], t_in.contiguous(), w_a0, T)
    else:
      x = rmsnorm(embed(weights["token_embd.weight"], t_in), None, c.norm_eps).contiguous()
      h = rmsnorm(x, w_a0, c.norm_eps).cast(h_dt).contiguous()
    for i in range(c.n_blk):
      p, is_swa, last = f"blk.{i}.", c.swa_layers[i], (i == c.n_blk - 1)
      ring_i, sw_i = (ring if is_swa else 0), (c.sw if is_swa else 0)
      n_phys = int(kvs[i].shape[3])
      if T_pad == 1 and (qg := _dual_dec(p+"attn_q.weight", p+"attn_gate.weight", h, h_loc * c.head_dim, False)) is not None: q, gate = qg
      else: q, gate = _lin(p+"attn_q.weight", h), _lin(p+"attn_gate.weight", h)
      if T_pad == 1 and (kv := _dual_dec(p+"attn_k.weight", p+"attn_v.weight", h, kv_loc * c.head_dim, False)) is not None: k, v = kv
      else: k, v = _lin(p+"attn_k.weight", h), _lin(p+"attn_v.weight", h)
      w_q, w_k = weights[p+"attn_q_norm.weight"], weights[p+"attn_k_norm.weight"]
      k_qk = K.qk_norm_rope_kv(h_loc, kv_loc, c.head_dim, T_pad, n_phys, flen,
                               use_rope=c.rope_layers[i], ring=bool(ring_i), eps=c.norm_eps, in_dt=q.dtype, w_dt=w_q.dtype)
      q_f16, assigned_kv = run_uop(k_qk, (UOp.alloc((1, h_loc, T_pad, c.head_dim), dtypes.half, device=dev, axis=1 if sharded else None),
                                          kvs[i]), q, k, v, w_q, w_k, frq_t, start_pos, T)
      q_fa = q_f16[:, :, :T] if symbolic else q_f16
      attn = unwrap(ops.flash_attn(q_fa, assigned_kv.transpose(0, 1), (start_pos,), sw=sw_i, causal=True, ring=ring_i))
      if symbolic: attn = attn.pad_to((1, c.n_heads, T_pad, c.head_dim))
      k_ag = K.attn_gate(h_loc, c.head_dim, T_pad, attn_dt=attn.dtype, gate_dt=gate.dtype, out_dt=h_dt)
      (ag,) = run_uop(k_ag, (UOp.alloc((1, T_pad, h_loc * c.head_dim), h_dt, device=dev, axis=2 if sharded else None),), attn, gate, T)
      sub = _lin(p+"attn_output.weight", ag)
      w_pa, w_fn = weights[p+"post_attention_norm.weight"], weights[p+"ffn_norm.weight"]
      k_pr1 = K.post_res_norm(dim, T_pad, post_eps=c.post_norm_eps, next_eps=c.norm_eps, last_only=False,
                              sub_dt=sub.dtype, w_dt=w_pa.dtype, h_dt=h_dt)
      x, h = run_uop(k_pr1, (UOp.alloc((1, T_pad, dim), dtypes.float32, device=dev), UOp.alloc((1, T_pad, dim), h_dt, device=dev)),
                     x, sub, w_pa, w_fn, T)
      if T_pad == 1 and (sw_out := _dual_dec(p+"ffn_gate.weight", p+"ffn_up.weight", h, ffn_loc, True)) is not None: (act,) = sw_out
      else:
        fg, fu = _lin(p+"ffn_gate.weight", h), _lin(p+"ffn_up.weight", h)
        k_sw = K.swiglu(ffn_loc, T_pad, in_dt=fg.dtype, out_dt=h_dt)
        (act,) = run_uop(k_sw, (UOp.alloc((1, T_pad, ffn_loc), h_dt, device=dev, axis=2 if sharded else None),), fg, fu, T)
      ff = _lin(p+"ffn_down.weight", act)
      w_pf, w_nx = weights[p+"post_ffw_norm.weight"], weights["output_norm.weight" if last else f"blk.{i+1}.attn_norm.weight"]
      h_out_dt = dtypes.float32 if last else h_dt
      k_pr2 = K.post_res_norm(dim, T_pad, post_eps=c.post_norm_eps, next_eps=c.norm_eps, last_only=last,
                              sub_dt=ff.dtype, w_dt=w_pf.dtype, h_dt=h_out_dt)
      if last: (h,) = run_uop(k_pr2, (UOp.alloc((1, 1, dim), h_out_dt, device=dev),), x, ff, w_pf, w_nx, T)
      else: x, h = run_uop(k_pr2, (UOp.alloc((1, T_pad, dim), dtypes.float32, device=dev), UOp.alloc((1, T_pad, dim), h_dt, device=dev)),
                           x, ff, w_pf, w_nx, T)

    lg = _lin("output.weight", h)[:, 0].to(tokens.device)
    return sample(lg, temperature, c.vocab_size, c.logit_scale, c.logit_softcap)

  return LLMRunner({cs: TinyJit(_step) for cs in (1, *cs_list)}, weights, c.max_context, c.sw, ring)
