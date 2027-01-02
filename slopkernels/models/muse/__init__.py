from __future__ import annotations
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.helpers import prod, round_up, unwrap
from tinygrad.llm import ops
from tinygrad.llm.runner import LLMRunner
from slopkernels.models import kernels as K
from slopkernels.models.dflash import DFlashDrafter
from slopkernels.models.helpers import embed, make_lin, packed_weights, prefill_sizes, sample
from slopkernels.models.muse import kernels as MK
from slopkernels.specs.muse import MuseConfig
from slopkernels.specs.ops import rmsnorm, rope_freqs
from slopkernels.src.amd_gguf import Q4_K

def build(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None, n_draft:int=3) -> LLMRunner:
  c, dev = MuseConfig.from_kv(kv, weights, max_context), weights["token_embd.weight"].device
  weights = {k: v for k, v in weights.items() if not k.startswith("blk.") or int(k.split(".")[1]) < c.n_blk}
  ndev, sharded = (len(dev), True) if isinstance(dev, tuple) else (1, False)
  dim = int(weights["token_embd.weight"].shape[-1])
  # may exceed c.n_kv_heads when from_gguf repeats K/V weights for shard > n_kv_heads
  n_kv, h_ffn = int(weights["blk.0.attn_k.weight"].shape[0]) // c.head_dim, int(weights["blk.0.ffn_gate.weight"].shape[0])
  h_loc, kv_loc, ffn_loc = c.n_heads // ndev, n_kv // ndev, h_ffn // ndev

  cs_list, flen, max_phys = prefill_sizes(c.max_context, chunk_sizes)
  flen = max(flen, c.max_context + n_draft)
  ring_n = round_up(max(c.sw * 2, c.sw + max((*cs_list, n_draft + 1), default=1)), 64) if c.sw > 0 else max_phys
  ring = ring_n if any(c.swa_layers) and ring_n < c.max_context else 0

  packed = packed_weights(weights)
  norms = {k: w.contiguous() for k, w in weights.items() if k not in packed and w.ndim == 1}
  weights.update(norms)
  _lin = make_lin(weights, packed)
  luts = {qt: Tensor(ops._iq_lut(qt, dev)) for qt in sorted({p[0] for p in packed.values()})}
  dflash = DFlashDrafter.maybe_build(kv, weights, vocab_size=c.vocab_size, max_context=c.max_context, cs_list=cs_list,
                                     flen=flen, max_phys=max_phys, n_draft=n_draft, logit_scale=c.logit_scale,
                                     logit_softcap=c.logit_softcap, packed=packed, lin=_lin, luts=luts)
  taps = set(dflash.target_layers) if dflash is not None else set()
  kvs = [Tensor.zeros(2, 1, n_kv, ring if ring and c.swa_layers[i] else max_phys, c.head_dim,
                      dtype=dtypes.half, device=dev, axis=2 if sharded else None) for i in range(c.n_blk)]
  frq_t = rope_freqs(c.head_dim, flen, c.rope_theta, dev)
  Tensor.realize(*kvs, *luts.values(), *norms.values(), frq_t, *(dflash.init_tensors if dflash is not None else ()))

  is_rdna3 = (tgt := ops.amd_target(dev)) is not None and tgt[0] == 11

  def _alloc(shape:tuple[int, ...], dt=dtypes.float32, ax:int|None=None) -> UOp:
    return UOp.alloc(shape, dt, device=dev, axis=ax if sharded else None)

  def _dual_dec(k0:str, k1:str, h:Tensor, out_loc:int, do_swiglu:bool) -> tuple[Tensor, ...]|None:
    if (p0 := packed.get(k0)) is None or (p1 := packed.get(k1)) is None or h.dtype != dtypes.float32: return None
    if p0[4] != (0 if sharded else None) or p1[4] != p0[4]: return None
    rb0, rb1 = int(prod(int(d) for d in p0[1].uop.max_shard_shape)), int(prod(int(d) for d in p1[1].uop.max_shard_shape))
    kd = K.dual_quant_gemv(out_loc, dim, p0[0], rb0, p1[0], rb1, do_swiglu=do_swiglu)
    outs = (_alloc((1, 1, out_loc), ax=2),) if do_swiglu else (_alloc((1, 1, out_loc), ax=2), _alloc((1, 1, out_loc), ax=2))
    return ops.run_uop(kd, outs, p0[1], p1[1], h, luts[p0[0]], luts[p1[0]])

  def _dual_t16(k0:str, k1:str, h:Tensor, out_loc:int, out_dt=dtypes.half) -> tuple[Tensor, ...]|None:
    if not is_rdna3 or h.dtype != dtypes.half or out_loc < 16 or out_loc % 16 != 0 or dim % 256 != 0: return None
    if (p0 := packed.get(k0)) is None or (p1 := packed.get(k1)) is None or p0[0] != Q4_K or p1[0] != Q4_K: return None
    if p0[4] != (0 if sharded else None) or p1[4] != p0[4]: return None
    rb0, rb1 = int(prod(int(d) for d in p0[1].uop.max_shard_shape)), int(prod(int(d) for d in p1[1].uop.max_shard_shape))
    kd = K.dual_quant_swiglu_t16(out_loc, dim, p0[0], rb0, p1[0], rb1, out_dt=out_dt)
    return ops.run_uop(kd, (_alloc((1, 16, out_loc), out_dt, ax=2),), p0[1], p1[1], h, luts[p0[0]], luts[p1[0]])

  def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp, draft_probs:Tensor|None=None) -> Tensor:
    T, T_pad = tokens.shape[1], int(tokens.max_shape[1])
    symbolic = isinstance(T, UOp)
    h_dt = dtypes.half if T_pad >= 16 and T_pad % 16 == 0 else dtypes.float32
    t_in = (tokens.pad_to((1, T_pad)) if symbolic else tokens).to(dev)
    w_a0 = weights["blk.0.attn_norm.weight"]
    if (pe := packed.get("token_embd.weight")) is not None and pe[4] is None:
      k_emb = K.embd_norm(dim, T_pad, pe[0], int(pe[1].numel()), pe[3], eps=c.norm_eps, w_dt=w_a0.dtype, h_dt=h_dt)
      x, h = ops.run_uop(k_emb, (_alloc((1, T_pad, dim)), _alloc((1, T_pad, dim), h_dt)), pe[1], luts[pe[0]], t_in.contiguous(), w_a0, T)
    else:
      x = rmsnorm(embed(weights["token_embd.weight"], t_in), None, c.norm_eps).contiguous()
      h = rmsnorm(x, w_a0, c.norm_eps).cast(h_dt).contiguous()
    hiddens: dict[int, Tensor] = {}
    pad_fa = T_pad > 1 and T_pad % 32 != 0
    q_fa_t = round_up(T_pad, 32) if pad_fa else T_pad
    for i in range(c.n_blk):
      if i in taps: hiddens[i] = x[:, :T] if symbolic else x
      p, is_swa, last = f"blk.{i}.", c.swa_layers[i], (i == c.n_blk - 1)
      ring_i, sw_i = (ring if is_swa else 0), (c.sw if is_swa else 0)
      if T_pad == 1 and (qg := _dual_dec(p+"attn_q.weight", p+"attn_gate.weight", h, h_loc * c.head_dim, False)) is not None: q, gate = qg
      else: q, gate = _lin(p+"attn_q.weight", h, T), _lin(p+"attn_gate.weight", h, T)
      if T_pad == 1 and (kv := _dual_dec(p+"attn_k.weight", p+"attn_v.weight", h, kv_loc * c.head_dim, False)) is not None: k, v = kv
      else: k, v = _lin(p+"attn_k.weight", h, T), _lin(p+"attn_v.weight", h, T)
      w_q, w_k = weights[p+"attn_q_norm.weight"], weights[p+"attn_k_norm.weight"]
      k_qk = MK.qk_norm_rope_kv(h_loc, kv_loc, c.head_dim, T_pad, int(kvs[i].shape[3]), flen, use_rope=c.rope_layers[i],
                                ring=bool(ring_i), eps=c.norm_eps, q_dt=q.dtype, k_dt=k.dtype, v_dt=v.dtype, wq_dt=w_q.dtype, wk_dt=w_k.dtype,
                                q_pad=q_fa_t if pad_fa else 0)
      q_fa, assigned_kv = ops.run_uop(k_qk, (_alloc((1, h_loc, q_fa_t, c.head_dim), dtypes.half, ax=1), kvs[i]),
                                      q, k, v, w_q, w_k, frq_t, start_pos, T)
      attn = unwrap(ops.flash_attn(q_fa, assigned_kv.transpose(0, 1), (start_pos,), sw=sw_i, causal=True, ring=ring_i, q_len=T))
      k_ag = K.attn_gate(h_loc, c.head_dim, T_pad, attn_dt=attn.dtype, gate_dt=gate.dtype, out_dt=h_dt, attn_t=q_fa_t if pad_fa else 0)
      (ag,) = ops.run_uop(k_ag, (_alloc((1, T_pad, h_loc * c.head_dim), h_dt, ax=2),), attn, gate, T)
      sub = _lin(p+"attn_output.weight", ag, T)
      w_pa, w_fn = weights[p+"post_attention_norm.weight"], weights[p+"ffn_norm.weight"]
      k_pr1 = MK.post_res_norm(dim, T_pad, post_eps=c.post_norm_eps, next_eps=c.norm_eps, last_only=False,
                               sub_dt=sub.dtype, wp_dt=w_pa.dtype, wn_dt=w_fn.dtype, h_dt=h_dt)
      x, h = ops.run_uop(k_pr1, (_alloc((1, T_pad, dim)), _alloc((1, T_pad, dim), h_dt)), x, sub, w_pa, w_fn, T)
      if T_pad == 1 and (sw_out := _dual_dec(p+"ffn_gate.weight", p+"ffn_up.weight", h, ffn_loc, True)) is not None: (act,) = sw_out
      elif T_pad == 16 and not symbolic and (sw_out := _dual_t16(p+"ffn_gate.weight", p+"ffn_up.weight", h, ffn_loc, h_dt)) is not None:
        (act,) = sw_out
      else:
        fg, fu = _lin(p+"ffn_gate.weight", h, T), _lin(p+"ffn_up.weight", h, T)
        (act,) = ops.run_uop(K.swiglu(ffn_loc, T_pad, gate_dt=fg.dtype, up_dt=fu.dtype, out_dt=h_dt),
                             (_alloc((1, T_pad, ffn_loc), h_dt, ax=2),), fg, fu, T)
      ff = _lin(p+"ffn_down.weight", act, T)
      w_pf, w_nx = weights[p+"post_ffw_norm.weight"], weights["output_norm.weight" if last else f"blk.{i+1}.attn_norm.weight"]
      last_only = last and draft_probs is None and c.n_blk not in taps
      k_pr2 = MK.post_res_norm(dim, T_pad, post_eps=c.post_norm_eps, next_eps=c.norm_eps, last_only=last_only,
                               sub_dt=ff.dtype, wp_dt=w_pf.dtype, wn_dt=w_nx.dtype, h_dt=dtypes.float32 if last_only else h_dt)
      if last_only: (h,) = ops.run_uop(k_pr2, (_alloc((1, 1, dim)),), x, ff, w_pf, w_nx, T)
      else: x, h = ops.run_uop(k_pr2, (_alloc((1, T_pad, dim)), _alloc((1, T_pad, dim), h_dt)), x, ff, w_pf, w_nx, T)
    if c.n_blk in taps: hiddens[c.n_blk] = h[:, :T] if symbolic else h

    if draft_probs is None:
      h_lg = (h[:, :T] if symbolic else h)[:, -1:] if not last_only else h
      lg = _lin("output.weight", h_lg)[:, 0]
      if isinstance(dev, tuple): lg = lg.to(dev[0])
      out = sample(lg, temperature, c.vocab_size, c.logit_scale, c.logit_softcap)
    else:
      out = unwrap(dflash).verify(_lin("output.weight", h, T), draft_probs, t_in, temperature)
    if dflash is not None: Tensor.realize(out, *dflash.cache_ctx(hiddens, start_pos, T))
    return out.to(tokens.device)

  return LLMRunner({cs: TinyJit(_step) for cs in (1, *cs_list)}, weights, c.max_context, c.sw, ring, recurrent=dflash is not None,
                   caches=kvs + (dflash.caches if dflash is not None else []),
                   spec_jit=TinyJit(dflash.make_spec_step(_step)) if dflash is not None else None,
                   n_draft=dflash.n_draft if dflash is not None else 0, vocab_size=c.vocab_size)
