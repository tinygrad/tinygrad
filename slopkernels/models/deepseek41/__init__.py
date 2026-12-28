from __future__ import annotations
import functools, math
from typing import Callable
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.helpers import ceildiv, prod, round_up, unwrap
from tinygrad.llm import ops
from tinygrad.llm.gguf import GGUFPackedTable, find_packed
from tinygrad.llm.runner import LLMRunner
from tinygrad.uop.ops import Ops
from slopkernels import get as get_kernel
from slopkernels.models.deepseek41 import kernels as DK
from slopkernels.models.helpers import embed, make_lin, packed_weights, prefill_sizes, sample
from slopkernels.specs.deepseek41 import DeepSeek41Config, apply_rope_last, ple_hash_ids, yarn_rope_freqs
from slopkernels.specs.ops import rmsnorm

def _update_1d(cache:Tensor, val:Tensor, sp:int|UOp, ring:int=0) -> Tensor:
  p = sp % ring if ring else sp
  if not ring or val.max_shape[1] == 1:
    return Tensor(cache.uop.after(cache[:, p:p + val.shape[1]].uop.store(val.cast(cache.dtype).uop)))
  in_range = ((Tensor.arange(ring) + Tensor(ring - p)) % ring < Tensor(val.shape[1])).reshape(1, ring, 1)
  vp = val.cast(cache.dtype).pad_to((val.shape[0], ring, val.shape[2]))
  rolled = vp.cat(vp, dim=1)[:, ring - p:2 * ring - p]
  return Tensor(cache.uop.after(cache.uop.store(in_range.where(rolled, cache).uop)))

def _idx_to_bool_scatter(idx:Tensor, n:int) -> Tensor:
  return Tensor.zeros(*idx.shape[:-1], n + 1, dtype=dtypes.bool, device=idx.device).scatter(-1, (idx >= 0).where(idx, n), True)[..., :n]

def _sink_attn(q:Tensor, k:Tensor, v:Tensor, mask:Tensor, sink:Tensor) -> Tensor:
  if (g := int(q.shape[-3] // k.shape[-3])) > 1: k, v = k.repeat_interleave(g, dim=-3), v.repeat_interleave(g, dim=-3)
  qk = q.matmul(k.transpose(-2, -1), dtype=dtypes.float32) / math.sqrt(int(q.shape[-1])) + mask
  s = sink.float().reshape(1, -1, 1, 1)
  m = qk.max(-1, keepdim=True).maximum(s)
  w = (qk - m).exp()
  return (w / (w.sum(-1, keepdim=True) + (s - m).exp())) @ v

def _swiglu(gate:Tensor, up:Tensor, limit:float|None) -> Tensor:
  if limit is not None and limit > 0: gate, up = gate.clamp(max_=limit), up.clamp(-limit, limit)
  return gate * gate.sigmoid().contiguous() * up

def build(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None,
          ple_entry:tuple[Tensor, tuple[int, ...], int]|None=None) -> LLMRunner:
  c, dev = DeepSeek41Config.from_kv(kv, weights, max_context), weights["token_embd.weight"].device
  arch = unwrap(ops.amd_target(dev))[0]
  is_cdna = arch == 9
  weights = {k: v for k, v in weights.items() if not k.startswith(("nextn.", "dspark.")) and not k.endswith("exp_probs_b_vl.bias")
             and (not k.startswith("blk.") or int(k.split(".")[1]) < c.n_blk)}
  ndev, sharded = (len(dev), True) if isinstance(dev, tuple) else (1, False)
  h_loc = c.n_heads // ndev
  C_hc, D, S = c.hc_count, c.dim, c.sliding_window
  max_r = max(c.compress_ratios, default=1)
  sw_lim = float(c.swiglu_limit or 0.0)

  # CDNA3 uses O(S+K_sel) sparse MFMA attention + fused MFMA indexer scores -> large prefill chunks fit easily at 64k.
  default_cs: tuple[int, ...] = ((64, 256) if c.max_context > 262144 else (64, 256, 1024, 2048) if c.max_context >= 2048
                                 else (64, 256, 1024) if c.max_context >= 1024
                                 else (64, 256) if c.max_context >= 512 else (32,) if c.max_context >= 32 else ()) if is_cdna else (
    (32,) if c.max_context >= 32 else ())
  cs_list, _, _ = prefill_sizes(c.max_context, chunk_sizes if chunk_sizes is not None else default_cs)
  max_cs = max(cs_list, default=1)
  ring_n = min(round_up(max(2 * S, S + max_cs), 64), c.max_context)
  ring = ring_n if ring_n < c.max_context else 0
  flen = round_up(c.max_context, max_r)

  packed = packed_weights(weights)
  moe_packed = {k: fp for k, w in weights.items() if w.ndim == 3 and (fp := find_packed(w, int(w.shape[-1]))) is not None}
  luts = {qt: Tensor(ops._iq_lut(qt, dev)) for qt in sorted({p[0] for p in packed.values()} | {mp[0] for mp in moe_packed.values()})}
  _base_lin = make_lin(weights, packed)

  def _alloc(shape:tuple[int, ...], dt=dtypes.float32, ax:int|None=None) -> UOp:
    return UOp.alloc(shape, dt, device=dev, axis=ax if sharded else None)

  def _unview_w(w:Tensor) -> tuple[Tensor, int]:
    if (w.uop.axis is None and w.uop.op is Ops.CAST and w.dtype == dtypes.half
        and w.uop.src[0].dtype in (dtypes.float32, dtypes.bfloat16) and w.uop.src[0].contiguous_view() is not None):
      return Tensor(w.uop.src[0]).contiguous(), 1
    return w, 0

  def _q8_alloc(rows:int, n_g:int, ax:int|None=None) -> tuple[UOp, UOp]:
    return _alloc((rows, n_g, 8), dtypes.uint32, ax=ax), _alloc((rows, n_g, 2), dtypes.float32, ax=ax)

  def _q8(x:Tensor, rows:int, in_loc:int, ax:int|None=None) -> tuple[Tensor, Tensor]:
    xq, xds = ops.run_uop(DK.cdna_quant_q8_1(rows, in_loc, x.dtype), _q8_alloc(rows, in_loc // 32, ax), x.contiguous())
    return xq, xds

  def _can_sdot4(qt:int, in_loc:int) -> bool: return qt in DK.CDNA_SDOT4_QUANTS and in_loc % 32 == 0 and (qt == 8 or in_loc % 256 == 0)

  def _qdec_single(p:tuple[int, Tensor, int, int, int|None], x:Tensor|None, q8:tuple[Tensor, Tensor]|None=None) -> Tensor|None:
    qt, raw, in_f, out_f, w_ax = p
    if not is_cdna or (x is not None and int(x.max_shape[1]) != 1) or in_f % 32 != 0: return None
    in_loc = in_f // (ndev if w_ax == 1 else 1)
    out_loc = out_f // (ndev if w_ax == 0 else 1)
    if in_loc % 32 != 0: return None
    rb = int(prod(int(d) for d in raw.uop.max_shard_shape))
    if _can_sdot4(qt, in_loc):
      if q8 is not None and (not (w_ax == 1 and sharded) or q8[0].uop.axis is not None): xq, xds = q8
      else:
        assert x is not None
        xq, xds = _q8(x.reshape(1, in_f), 1, in_loc, ax=0 if (w_ax == 1 and sharded) else None)
      if w_ax == 1 and sharded:
        k_q = DK.cdna_sdot4_gemv_dec(out_loc, in_loc, qt, rb, out_half=1)
        (o,) = ops.run_uop(k_q, (_alloc((1, 1, out_loc), dtypes.half, ax=0),), raw, xq, xds, luts[qt])
        return o.sum(0).reshape(1, 1, out_f)
      k_q = DK.cdna_sdot4_gemv_dec(out_loc, in_loc, qt, rb)
      (o,) = ops.run_uop(k_q, (_alloc((1, 1, out_loc), ax=2 if w_ax == 0 else None),), raw, xq, xds, luts[qt])
      return o
    if x is None: return None
    k_q = DK.cdna_quant_gemv_dec(out_loc, in_loc, qt, rb)
    x_in = x.float().reshape(1, in_f).contiguous()
    if w_ax == 1 and sharded:
      (o,) = ops.run_uop(k_q, (_alloc((1, 1, out_loc), ax=0),), raw, x_in, luts[qt])
      return o.sum(0).reshape(1, 1, out_f)
    (o,) = ops.run_uop(k_q, (_alloc((1, 1, out_loc), ax=2 if w_ax == 0 else None),), raw, x_in, luts[qt])
    return o

  def _lin(key:str, x:Tensor, valid_tokens:int|UOp|None=None, q8:tuple[Tensor, Tensor]|None=None) -> Tensor:
    if is_cdna and x.ndim == 3 and int(x.shape[0]) == 1:
      T_pad = int(x.max_shape[1])
      if T_pad == 1:
        if (p := packed.get(key)) is not None and (o := _qdec_single(p, x, q8)) is not None: return o
        if key not in packed and (w := weights[key]).uop.axis is None and x.uop.axis is None and int(w.shape[1]) % 4 == 0:
          ww, rw = _unview_w(w)
          k_g = DK.cdna_gemv_r16(int(w.shape[0]), int(w.shape[1]), ww.dtype, x.dtype, rw)
          return ops.run_uop(k_g, (_alloc((1, 1, int(w.shape[0]))),), ww, x.contiguous())[0]
      elif sharded and (p := packed.get(key)) is not None and p[4] == 1 and T_pad >= 16 and T_pad % 16 == 0 and p[3] % 16 == 0:
        # 2-GPU row-parallel prefill: FP16 allreduce halves XGMI P2P volume vs FP32 linear_quant sum.
        in_loc, rb = p[2] // ndev, int(prod(int(d) for d in p[1].uop.max_shard_shape))
        mt = 8 if T_pad % 128 == 0 and T_pad >= 256 else 4 if T_pad % 64 == 0 else 2 if T_pad % 32 == 0 else 1
        k_mf = unwrap(get_kernel("cdna_gemm_f16")).specialize(
          qtype=p[0], m_blks=T_pad // (mt * 16), m_tiles=mt, out_features=p[3], in_features=in_loc, raw_bytes=rb)
        vt = valid_tokens if valid_tokens is not None else T_pad
        (o,) = ops.run_uop(k_mf, (_alloc((T_pad, p[3]), ax=0),), p[1], x.half().contiguous(), luts[p[0]], vt)
        return o.half().reshape(ndev, 1, T_pad, p[3]).sum(0)
    return _base_lin(key, x, valid_tokens)

  def _lin_g(key:str, x:Tensor, groups:int, T_pad:int, valid_tokens:int|UOp|None=None) -> Tensor:
    if (p := packed.get(key)) is not None:
      if is_cdna and T_pad == 1 and p[2] % 32 == 0 and (p[4] is None or (p[4] == 0 and groups % ndev == 0)):
        g_loc = groups // (ndev if p[4] == 0 else 1)
        out_loc = p[3] // (ndev if p[4] == 0 else 1)
        rb = int(prod(int(d) for d in p[1].uop.max_shard_shape))
        if _can_sdot4(p[0], p[2]):
          xq, xds = _q8(x.reshape(groups, p[2]), g_loc, p[2], ax=0 if (p[4] == 0 and sharded) else None)
          k_g = DK.cdna_sdot4_gemv_dec(out_loc, p[2], p[0], rb, groups=g_loc)
          (o,) = ops.run_uop(k_g, (_alloc((1, 1, g_loc, out_loc // g_loc), ax=2 if p[4] == 0 else None),), p[1], xq, xds, luts[p[0]])
          return o
        k_g = DK.cdna_quant_gemv_dec(out_loc, p[2], p[0], rb, groups=g_loc)
        (o,) = ops.run_uop(k_g, (_alloc((1, 1, g_loc, out_loc // g_loc), ax=2 if p[4] == 0 else None),),
                           p[1], x.float().reshape(groups, p[2]).contiguous(), luts[p[0]])
        return o
      # Prefill fast path (1-GPU & 2-GPU): split grouped packed weight per group to hit cdna_gemm_f16 MFMA.
      if (is_cdna and (p[4] is None or (p[4] == 0 and groups % ndev == 0))
          and T_pad >= 16 and T_pad % 16 == 0 and (p[3] // groups) % 16 == 0):
        g_loc = groups // (ndev if p[4] == 0 else 1)
        rb_sh = int(prod(int(d) for d in p[1].uop.max_shard_shape))
        if rb_sh % g_loc == 0:
          gb, og = rb_sh // g_loc, p[3] // groups
          if p[4] == 0 and sharded:
            mt = 8 if T_pad % 128 == 0 and T_pad >= 256 else 4 if T_pad % 64 == 0 else 2 if T_pad % 32 == 0 else 1
            k_mf = unwrap(get_kernel("cdna_gemm_f16")).specialize(
              qtype=p[0], m_blks=T_pad // (mt * 16), m_tiles=mt, out_features=og, in_features=p[2], raw_bytes=gb)
            w_sh, x_sh = p[1].reshape(ndev, g_loc, gb), x.permute(2, 1, 3, 0).reshape(ndev, g_loc, T_pad, p[2])
            vt = valid_tokens if valid_tokens is not None else T_pad
            outs = [ops.run_uop(k_mf, (_alloc((T_pad, og), ax=0),), w_sh[:, g].reshape(ndev * gb).contiguous(),
                                x_sh[:, g].half().contiguous(), luts[p[0]], vt)[0].reshape(ndev, T_pad, og) for g in range(g_loc)]
            return Tensor.stack(*outs, dim=1).reshape(groups, T_pad, og).permute(1, 0, 2).unsqueeze(0)
          outs = [unwrap(ops.linear_quant(p[1][g * gb:(g + 1) * gb].contiguous(), x[:, :, g], p[0],
                                          in_features=p[2], out_features=og, valid_tokens=valid_tokens)) for g in range(groups)]
          return Tensor.stack(*outs, dim=2)
      if (o2 := ops.linear_quant(p[1], x, p[0], in_features=p[2], out_features=p[3], groups=groups,
                                 shard_axis=p[4], valid_tokens=valid_tokens)) is not None:
        return o2
    w = weights[key]
    return (x.unsqueeze(-2) @ w.reshape(groups, -1, int(w.shape[1])).transpose(-1, -2)).squeeze(-2)

  def _moe_pf(kg:str, ku:str, kd:str, sel:Tensor, probs:Tensor, h:Tensor, T:int|UOp, T_pad:int) -> tuple[Tensor, bool]|None:
    if not is_cdna or T_pad < 16: return None
    mpg, mpu, mpd = moe_packed.get(kg), moe_packed.get(ku), moe_packed.get(kd)
    if mpg is None or mpu is None or mpd is None or mpg[0] != mpu[0]: return None
    if mpg[0] not in DK.CDNA_PF_QUANTS or mpd[0] not in DK.CDNA_PF_QUANTS: return None
    wg, wd = weights[kg], weights[kd]
    if wg.uop.axis not in (None, 0) or wd.uop.axis != wg.uop.axis: return None
    ep = wg.uop.axis == 0 and sharded
    n_e, out_g, in_g = int(wg.shape[0]), int(wg.shape[1]), int(wg.shape[2])
    out_d, in_d = int(wd.shape[1]), int(wd.shape[2])
    loc_e = n_e // (ndev if ep else 1)
    if (loc_e > 512 or in_g % 32 != 0 or out_g % 16 != 0 or (out_g * in_g) % 256 != 0
        or in_d % 32 != 0 or out_d % 16 != 0 or (out_d * in_d) % 256 != 0): return None
    K = int(sel.shape[-1])
    m_tot = T_pad * K
    tm = 2 if (m_tot >= loc_e * 12) else 1
    bm = tm * 16
    mt = m_tot // bm + loc_e
    ax = 0 if ep else None
    k_rt = DK.cdna_moe_route(m_tot, loc_e, mt, ndev if ep else 1, bm)
    t_i, t_e, t_o, t_c, t_t = ops.run_uop(
      k_rt, (_alloc((m_tot,), dtypes.int32, ax=ax), _alloc((mt,), dtypes.int32, ax=ax), _alloc((mt,), dtypes.int32, ax=ax),
             _alloc((mt,), dtypes.int32, ax=ax), _alloc((2,), dtypes.int32, ax=ax)), sel.cast(dtypes.int32).flatten())
    rbg = int(prod(int(d) for d in mpg[1].uop.max_shard_shape))
    rbd = int(prod(int(d) for d in mpd[1].uop.max_shard_shape))
    k_gu = DK.cdna_moe_gate_up_pf(out_g, in_g, m_tot, mt, loc_e, mpg[0], rbg, K, tm, sw_lim, h.dtype, dtypes.half)
    (xm,) = ops.run_uop(k_gu, (_alloc((m_tot, out_g), dtypes.half, ax=ax),),
                        mpg[1], mpu[1], h.reshape(T_pad, in_g).contiguous(), luts[mpg[0]], t_i, t_e, t_o, t_c, t_t)
    k_dn = DK.cdna_moe_down_pf(out_d, in_d, m_tot, mt, loc_e, mpd[0], rbd, tm, dtypes.half, dtypes.float32)
    (xd,) = ops.run_uop(k_dn, (_alloc((m_tot, out_d), dtypes.float32, ax=ax),),
                        mpd[1], xm, luts[mpd[0]], t_i, t_e, t_o, t_c, t_t)
    if ep:
      k_ps = DK.cdna_moe_prob_sum(out_d, K, T_pad, ndev, loc_e, dtypes.float32, probs.dtype, dtypes.half)
      (xs,) = ops.run_uop(k_ps, (_alloc((1, T_pad, 1, out_d), dtypes.half, ax=0),),
                          xd.reshape(ndev, 1, T_pad, K, out_d), sel.cast(dtypes.int32), probs, T)
      return xs.sum(0).reshape(1, T_pad, 1, out_d), True
    return xd.reshape(1, T_pad, K, out_d), False

  def _dual_shexp_dec(k0:str, k1:str, h:Tensor, q8:tuple[Tensor, Tensor]|None=None, emit_q8:bool=False) -> Tensor|tuple[Tensor, Tensor]|None:
    if not is_cdna or int(h.max_shape[1]) != 1: return None
    p0, p1 = packed.get(k0), packed.get(k1)
    if p0 is None or p1 is None or p0[0] != p1[0] or p0[4] is not None or p1[4] is not None or p0[2] != D or D % 32 != 0 or p0[3] != p1[3]:
      return None
    rb = int(prod(int(d) for d in p0[1].uop.max_shard_shape))
    if _can_sdot4(p0[0], D):
      xq, xds = q8 if q8 is not None else _q8(h.reshape(1, D), 1, D)
      if emit_q8 and p0[3] % 32 == 0:
        kd = DK.cdna_sdot4_gemv_dec(p0[3], D, p0[0], rb, dual_swiglu=1, limit=sw_lim, emit_q8=1)
        oxq, oxds = ops.run_uop(kd, _q8_alloc(1, p0[3] // 32), p0[1], p1[1], xq, xds, luts[p0[0]])
        return oxq, oxds
      kd = DK.cdna_sdot4_gemv_dec(p0[3], D, p0[0], rb, dual_swiglu=1, limit=sw_lim)
      return ops.run_uop(kd, (_alloc((1, 1, p0[3])),), p0[1], p1[1], xq, xds, luts[p0[0]])[0]
    kd = DK.cdna_quant_gemv_dec(p0[3], D, p0[0], rb, dual_swiglu=1, limit=sw_lim)
    return ops.run_uop(kd, (_alloc((1, 1, p0[3])),), p0[1], p1[1], h.float().reshape(1, D).contiguous(), luts[p0[0]])[0]

  def _dual_moe_dec(k0:str, k1:str, sel:Tensor, h:Tensor, q8:tuple[Tensor, Tensor]|None=None,
                    emit_q8:bool=False) -> Tensor|tuple[Tensor, Tensor]|None:
    if not is_cdna or int(h.max_shape[1]) != 1: return None
    mp0, mp1 = moe_packed.get(k0), moe_packed.get(k1)
    if mp0 is None or mp1 is None or mp0[0] != mp1[0]: return None
    w0 = weights[k0]
    if w0.uop.axis not in (None, 0): return None
    ep = w0.uop.axis == 0 and sharded
    n_e, out_e, in_e = int(w0.shape[0]), int(w0.shape[1]), int(w0.shape[2])
    if in_e % 32 != 0: return None
    loc_e = n_e // (ndev if ep else 1)
    rb = int(prod(int(d) for d in mp0[1].uop.max_shard_shape))
    K = int(sel.shape[-1])
    if _can_sdot4(mp0[0], in_e):
      xq, xds = q8 if q8 is not None else _q8(h.reshape(1, in_e), 1, in_e)
      if emit_q8 and out_e % 32 == 0:
        kd = DK.cdna_sdot4_gemv_dec(out_e, in_e, mp0[0], rb, k_slots=K, use_sel=1, ndev=ndev if ep else 1,
                                    local_experts=loc_e, x_share=K, dual_swiglu=1, limit=sw_lim, emit_q8=1)
        oxq, oxds = ops.run_uop(kd, _q8_alloc(K, out_e // 32, ax=0 if ep else None),
                                mp0[1], mp1[1], xq, xds, sel.cast(dtypes.int32).flatten(), luts[mp0[0]])
        return oxq, oxds
      kd = DK.cdna_sdot4_gemv_dec(out_e, in_e, mp0[0], rb, k_slots=K, use_sel=1, ndev=ndev if ep else 1,
                                  local_experts=loc_e, x_share=K, dual_swiglu=1, limit=sw_lim)
      (o,) = ops.run_uop(kd, (_alloc((1, 1, K, out_e), ax=0 if ep else None),),
                         mp0[1], mp1[1], xq, xds, sel.cast(dtypes.int32).flatten(), luts[mp0[0]])
      return o.reshape((ndev, 1, 1, K, out_e) if ep else (1, 1, K, out_e))
    kd = DK.cdna_quant_gemv_dec(out_e, in_e, mp0[0], rb, k_slots=K, use_sel=1, ndev=ndev if ep else 1,
                                local_experts=loc_e, x_share=K, dual_swiglu=1, limit=sw_lim)
    (o,) = ops.run_uop(kd, (_alloc((1, 1, K, out_e), ax=0 if ep else None),),
                       mp0[1], mp1[1], h.float().reshape(1, in_e).contiguous(), sel.cast(dtypes.int32).flatten(), luts[mp0[0]])
    return o.reshape((ndev, 1, 1, K, out_e) if ep else (1, 1, K, out_e))

  def _moe_down_dec(key:str, sel:Tensor, x_mid:Tensor|None, x_q8:tuple[Tensor, Tensor]|None=None) -> Tensor|None:
    if not is_cdna or int(sel.max_shape[1]) != 1: return None
    mp = moe_packed.get(key)
    if mp is None: return None
    w = weights[key]
    if w.uop.axis not in (None, 0): return None
    ep = w.uop.axis == 0 and sharded
    n_e, out_e, in_e = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
    if in_e % 32 != 0: return None
    loc_e = n_e // (ndev if ep else 1)
    rb = int(prod(int(d) for d in mp[1].uop.max_shard_shape))
    K = int(sel.shape[-1])
    if _can_sdot4(mp[0], in_e):
      if x_q8 is not None: xq, xds = x_q8
      else:
        assert x_mid is not None
        ax_x = 0 if (ep and x_mid.ndim == 5) else None
        xq, xds = _q8(x_mid.reshape(ndev * K if ax_x == 0 else K, in_e), K, in_e, ax=ax_x)
      kd = DK.cdna_sdot4_gemv_dec(out_e, in_e, mp[0], rb, k_slots=K, use_sel=1, ndev=ndev if ep else 1, local_experts=loc_e, x_share=1)
      (o,) = ops.run_uop(kd, (_alloc((1, 1, K, out_e), ax=0 if ep else None),),
                         mp[1], xq, xds, sel.cast(dtypes.int32).flatten(), luts[mp[0]])
      return o.reshape((ndev, 1, 1, K, out_e) if ep else (1, 1, K, out_e))
    if x_mid is None: return None
    kd = DK.cdna_quant_gemv_dec(out_e, in_e, mp[0], rb, k_slots=K, use_sel=1, ndev=ndev if ep else 1, local_experts=loc_e, x_share=1)
    x_in = x_mid.float().reshape(ndev * K if (ep and x_mid.ndim == 5) else K, in_e).contiguous()
    (o,) = ops.run_uop(kd, (_alloc((1, 1, K, out_e), ax=0 if ep else None),),
                       mp[1], x_in, sel.cast(dtypes.int32).flatten(), luts[mp[0]])
    return o.reshape((ndev, 1, 1, K, out_e) if ep else (1, 1, K, out_e))

  def _moe(key:str, sel:Tensor, x:Tensor) -> Tensor:
    w = weights[key]
    if (mp := moe_packed.get(key)) is not None and (o := ops.expert_moe(mp[1], w, sel, x, mp[0])) is not None: return o
    return (x.unsqueeze(-2) @ w[sel.clamp(0, int(w.shape[0]) - 1)].transpose(-1, -2)).contiguous().squeeze(-2)

  def _comp_attn(q:Tensor, kw:Tensor, kp:Tensor|None, p_idx:Tensor|None, sinks:Tensor, frq:Tensor,
                 pos:int|UOp, T:int|UOp, T_pad:int, ratio:int) -> Tensor|None:
    if (not is_cdna or h_loc < 16 or h_loc % 16 != 0 or c.head_dim % 64 != 0
        or not (64 <= c.head_dim <= 1024) or c.rope_dim % 4 != 0): return None
    if T_pad == 1:
      if not sharded:
        return ops.compressed_attn(q, kw, kp, p_idx, sinks, frq, pos, sw=S, ratio=ratio, rope_dim=c.rope_dim)
      use_idx = ratio > 0 and p_idx is not None
      kp_in = kw if kp is None else kp
      if int(kp_in.shape[1]) > (1 << 20) or int(frq.shape[0]) > (1 << 20): return None
      p_in = p_idx[:, 0, 0].contiguous() if use_idx and p_idx is not None else Tensor.zeros(1, 1, dtype=dtypes.int32, device=dev)
      C_sp = min(4 if ratio == 0 else 16, max(1, (128 if ratio == 0 else 256) // (h_loc // 16)))
      kern = unwrap(get_kernel("cdna_compressed_attn")).specialize(
        B=1, H=h_loc, D=c.head_dim, S=S, S_win=int(kw.shape[1]), P=int(kp_in.shape[1]), K_sel=int(p_in.shape[-1]),
        ratio=ratio, use_idx=int(use_idx), C=C_sp, F_len=int(frq.shape[0]), rope_dim=c.rope_dim)
      (o,) = ops.run_uop(kern, (_alloc((1, h_loc, c.head_dim), ax=1),),
                         q.reshape(1, c.n_heads, c.head_dim).float().contiguous(), kw, kp_in, p_in, sinks, frq.float().contiguous(), pos)
      return o.unsqueeze(1)
    use_idx = ratio > 0 and p_idx is not None
    kp_in = kw if kp is None else kp
    p_in = p_idx.contiguous() if use_idx and p_idx is not None else Tensor.zeros(1, 1, T_pad, 1, dtype=dtypes.int32, device=dev)
    k_pf = DK.cdna_comp_attn_prefill(h_loc, c.head_dim, T_pad, S, int(kw.shape[1]), int(kp_in.shape[1]), int(p_in.shape[-1]),
                                     ratio, int(use_idx), int(frq.shape[0]), c.rope_dim, q.dtype)
    (o,) = ops.run_uop(k_pf, (_alloc((1, T_pad, h_loc, c.head_dim), ax=2),), q.contiguous(), kw, kp_in, p_in, sinks, frq, pos, T)
    return o

  kv_sources = set(c.kv_source_layers)
  idx_set = set(c.indexer_layers)
  kv_caches = {i: Tensor.zeros(1, ring_n, c.head_dim, dtype=dtypes.half, device=dev) for i in range(c.n_blk)}
  pool_kg: dict[int, Tensor] = {}
  pool_caches: dict[int, Tensor] = {}
  idx_k_caches: dict[int, Tensor] = {}
  for i in c.kv_source_layers:
    r = c.compress_ratios[i]
    if r > 1: pool_kg[i] = Tensor.zeros(1, r, 2, c.head_dim, device=dev)
    n_p = round_up(ceildiv(c.max_context, r) + (ceildiv(max_cs, r) + 1 if r > 1 else 0), 64)
    pool_caches[i] = Tensor.zeros(1, n_p, c.head_dim, dtype=dtypes.half, device=dev)
    idx_k_caches[i] = Tensor.zeros(1, n_p, c.indexer_head_dim, dtype=dtypes.half, device=dev)

  sinks_t = {i: (weights[f"blk.{i}.attn_sinks.weight"].to(dev[0]).float().shard(dev, 0) if isinstance(dev, tuple)
                 else weights[f"blk.{i}.attn_sinks.weight"].float()) for i in range(c.n_blk)}
  frq_swa = yarn_rope_freqs(c.rope_dim, flen, c.rope_theta, device=dev)
  frq_comp = yarn_rope_freqs(c.rope_dim, flen, c.compress_rope_theta, c.yarn_factor, c.yarn_orig_ctx, c.yarn_beta_fast, c.yarn_beta_slow, dev)
  dummy_cand = Tensor.zeros(1, dtype=dtypes.bool, device=dev)

  ple_tables: dict[int, GGUFPackedTable] = {}
  if ple_entry is not None and c.ple_layers:
    h_per = len(c.ple_vocab_sizes) // len(c.ple_layers)
    for i in c.ple_layers:
      pt = GGUFPackedTable(ple_entry)
      pt.rows = Tensor.zeros(c.max_context + max_cs, h_per, pt.row_bytes, dtype=dtypes.uint8, device="CPU")
      ple_tables[i] = pt

  use_hc_cdna = is_cdna and C_hc == 4 and D % 4 == 0 and D <= 8192 and c.num_experts_per_tok <= 16
  pre0 = Tensor([1.0, *([0.0] * (C_hc - 1))], device=dev) if (not use_hc_cdna or 0 in ple_tables) else None

  # PLE row buffers MUST be the last len(ple_layers) entries of caches to match cli.py --export / --jit reload.
  caches: list[Tensor] = [*kv_caches.values(), *pool_kg.values(), *pool_caches.values(), *idx_k_caches.values(),
                          *(pt.rows for pt in ple_tables.values())]
  Tensor.realize(*caches, *luts.values(), *sinks_t.values(), frq_swa, frq_comp, *([pre0] if pre0 is not None else ()), dummy_cand)

  def _hc(xs:Tensor, prefix:str, T:int|UOp, T_pad:int) -> tuple[Tensor, Tensor, Tensor]:
    fn_k, b, s = prefix + "fn.weight", weights[prefix + "base.weight"], weights[prefix + "scale.weight"]
    if use_hc_cdna:
      x_flat = xs.reshape(1, T_pad, C_hc * D)
      mix = _lin(fn_k, x_flat, T)
      b_w, rb = _unview_w(b)
      s_w, rs = _unview_w(s)
      k_hc = DK.cdna_hc_coeffs(D, T_pad, c.hc_sinkhorn_iters, c.hc_eps, c.norm_eps, rb, rs, mix.dtype, x_flat.dtype, b_w.dtype, s_w.dtype)
      own, post, comb = ops.run_uop(k_hc, (_alloc((1, T_pad, C_hc)), _alloc((1, T_pad, C_hc)), _alloc((1, T_pad, C_hc, C_hc))),
                                    mix.contiguous(), x_flat, b_w, s_w, T)
      return own, post, comb
    if (hc_c := ops.hc_coeffs(xs, lambda f: _lin(fn_k, f, T), b, s, count=C_hc, iters=c.hc_sinkhorn_iters,
                              eps=c.hc_eps, norm_eps=c.norm_eps)) is not None:
      return hc_c
    mix = _lin(fn_k, rmsnorm(xs.flatten(2), None, c.norm_eps), T).float()
    bf, sf = b.float(), s.float()
    own = (mix[..., :C_hc] * sf[0] + bf[:C_hc]).sigmoid() + c.hc_eps
    post = (mix[..., C_hc:2 * C_hc] * sf[1] + bf[C_hc:2 * C_hc]).sigmoid() * 2.0
    comb = (mix[..., 2 * C_hc:] * sf[2] + bf[2 * C_hc:]).reshape(*mix.shape[:-1], C_hc, C_hc).softmax(-1) + c.hc_eps
    for it in range(2 * c.hc_sinkhorn_iters - 1): comb = comb / (comb.sum(-1 if it % 2 else -2, keepdim=True) + c.hc_eps)
    return own, post, comb

  def _norm(x_in:Tensor, w:Tensor, T:int|UOp, T_pad:int, out_dt=dtypes.float32) -> Tensor:
    if is_cdna and int(x_in.shape[-1]) % 4 == 0:
      D_n = int(x_in.shape[-1])
      ww, rw = _unview_w(w)
      k_n = DK.rmsnorm_1d(D_n, T_pad, c.norm_eps, x_in.dtype, ww.dtype, out_dt, round_w=rw)
      return ops.run_uop(k_n, (_alloc((1, T_pad, D_n), out_dt),), x_in.contiguous(), ww, T)[0]
    return rmsnorm(x_in, w, c.norm_eps).cast(out_dt)

  def _norm_q8(x_in:Tensor, w:Tensor, T:int|UOp, T_pad:int, need_q8:bool) -> tuple[Tensor, tuple[Tensor, Tensor]|None]:
    D_n = int(x_in.shape[-1])
    if need_q8 and is_cdna and T_pad == 1 and D_n % 32 == 0 and D_n <= 8192:
      ww, rw = _unview_w(w)
      k_n = DK.rmsnorm_1d(D_n, 1, c.norm_eps, x_in.dtype, ww.dtype, dtypes.float32, round_w=rw, emit_q8=1)
      o, xq, xds = ops.run_uop(k_n, (_alloc((1, 1, D_n)), *_q8_alloc(1, D_n // 32)), x_in.contiguous(), ww, T)
      return o, (xq, xds)
    return _norm(x_in, w, T, T_pad), None

  def _uses_q8_lin(key:str) -> bool:
    return (p := packed.get(key)) is not None and (p[4] != 1 or not sharded) and _can_sdot4(p[0], p[2])
  def _uses_q8_attn(bi:int) -> bool:
    return _uses_q8_lin(f"blk.{bi}.attn_q_a.weight") or _uses_q8_lin(f"blk.{bi}.attn_kv.weight")
  def _uses_q8_ffn(bi:int) -> bool:
    bp = f"blk.{bi}."
    mp0, mp1 = moe_packed.get(bp + "ffn_gate_exps.weight"), moe_packed.get(bp + "ffn_up_exps.weight")
    if (mp0 is not None and mp1 is not None and mp0[0] == mp1[0]
        and weights[bp + "ffn_gate_exps.weight"].uop.axis in (None, 0) and _can_sdot4(mp0[0], D)):
      return True
    p0, p1 = packed.get(bp + "ffn_gate_shexp.weight"), packed.get(bp + "ffn_up_shexp.weight")
    return (p0 is not None and p1 is not None and p0[0] == p1[0] and p0[4] is None and p1[4] is None
            and p0[2] == D and p0[3] == p1[3] and _can_sdot4(p0[0], D))

  def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
    T, T_pad = tokens.shape[1], int(tokens.max_shape[1])
    symbolic = isinstance(T, UOp)
    t_in = (tokens.pad_to((1, T_pad)) if symbolic else tokens).to(dev)
    x0 = embed(weights["token_embd.weight"], t_in).float()
    pos = start_pos
    initial = Tensor(pos).eq(0)
    eq8 = int(use_hc_cdna and T_pad == 1 and D % 32 == 0)
    h_q8: tuple[Tensor, Tensor]|None = None

    if use_hc_cdna:
      eq0 = int(eq8 and 0 not in ple_tables and _uses_q8_attn(0))
      w0, rw0 = _unview_w(weights["blk.0.attn_norm.weight"])
      k0 = DK.hc_res_mix_norm(C_hc, D, T_pad, 0, c.norm_eps, x0.dtype, None, w0.dtype, dtypes.float32, round_w=rw0, emit_q8=eq0)
      r0 = ops.run_uop(k0, (_alloc((1, T_pad, C_hc, D)), _alloc((1, T_pad, D)), *(_q8_alloc(1, D // 32) if eq0 else ())),
                       x0.contiguous(), w0, T)
      x, h, h_q8 = r0[0], r0[1], ((r0[2], r0[3]) if eq0 else None)
      pre: Tensor|None = pre0
    else:
      assert pre0 is not None
      x = x0.unsqueeze(2).expand(1, T_pad, C_hc, D).contiguous()
      h = Tensor.zeros(1, T_pad, D, device=dev)
      pre = pre0

    pools: Tensor|None = None
    index_k: Tensor|None = None
    picked_idx: Tensor|None = None
    picked_mask: Tensor|None = None
    cand: Tensor|None = None
    q_pos = Tensor(pos).reshape(1, 1, 1, 1) + Tensor.arange(T_pad).to(dev).reshape(1, 1, T_pad, 1)

    for i in range(c.n_blk):
      p, r, last = f"blk.{i}.", c.compress_ratios[i], (i == c.n_blk - 1)
      if (pt := ple_tables.get(i)) is not None:
        emb = pt.read(pos, T_pad, dev).reshape(1, T_pad, -1).float()
        ekv = _lin(p + "engram_kv.weight", emb, T)
        if use_hc_cdna:
          gw, rgw = _unview_w(weights[p + "engram_gate.weight"])
          k_eg = DK.cdna_engram_gate(C_hc, D, T_pad, c.norm_eps, x.dtype, ekv.dtype, gw.dtype, rgw)
          (x,) = ops.run_uop(k_eg, (_alloc((1, T_pad, C_hc, D)),), x, ekv.contiguous(), gw, T)
          assert pre is not None
          eq_eg = int(eq8 and _uses_q8_attn(i))
          w_an, rwa = _unview_w(weights[p + "attn_norm.weight"])
          km = DK.hc_res_mix_norm(C_hc, D, T_pad, 3, c.norm_eps, x.dtype, None, w_an.dtype, dtypes.float32, round_w=rwa, emit_q8=eq_eg)
          rm = ops.run_uop(km, (_alloc((1, T_pad, D)), *(_q8_alloc(1, D // 32) if eq_eg else ())), x, pre, w_an, T)
          h, h_q8 = rm[0], ((rm[1], rm[2]) if eq_eg else None)
        else:
          ek, ev = ekv.float().split([C_hc * D, D], dim=-1)
          ek = ek.reshape(1, T_pad, C_hc, D)
          kq = rmsnorm(ek, None, c.norm_eps) * weights[p + "engram_gate.weight"].float() * rmsnorm(x, None, c.norm_eps)
          s = kq.sum(-1, keepdim=True) * (D ** -0.5)
          x = (x + ev.unsqueeze(2) * (s.sign() * s.abs().clamp(min_=1e-6).sqrt()).sigmoid()).contiguous()

      own, post, comb = _hc(x, p + "hc_attn_", T, T_pad)
      if not use_hc_cdna:
        assert pre is not None
        h = rmsnorm((x * pre.unsqueeze(-1)).sum(2), weights[p + "attn_norm.weight"], c.norm_eps)
      pre = own

      frq = frq_comp if r else frq_swa
      freqs_pad = frq[pos:pos + 1] if T_pad == 1 else frq[(Tensor(pos) + Tensor.arange(T_pad).to(dev)).clamp(max_=flen - 1)]
      if r and i in kv_sources:
        if r > 1:
          n_p = ceildiv(T_pad + r - 1, r)
          kv_c = _lin(p + "attn_compressor_kv.weight", h, T).float()
          gt_c = _lin(p + "attn_compressor_gate.weight", h, T).float()
          kg_in = kv_c[:, :T].stack(gt_c[:, :T], dim=2) if symbolic else kv_c.stack(gt_c, dim=2)
          st = pool_kg[i]
          win = initial.where(0, st).cat(kg_in.cast(st.dtype), dim=1).pad_to((1, r + T_pad, 2, c.head_dim)).contiguous()
          st_store = st.uop.store(win[:, T:T + r].uop)
          kg = Tensor(win.uop.after(st_store)).pad_to((1, r + n_p * r, 2, c.head_dim))
          off = r - pos % r
          groups = kg[:, off:off + n_p * r].reshape(1, n_p, r, 2, c.head_dim)
          new_pools = rmsnorm((groups[..., 1, :].softmax(2) * groups[..., 0, :]).sum(2), weights[p + "attn_compressor_norm.weight"], c.norm_eps)
          first_p = pos // r
          frq_r = frq_comp[::r]
          rot_p = (frq_r[first_p:first_p + 1] if T_pad == 1 else
                   frq_r[(Tensor(first_p) + Tensor.arange(n_p).to(dev)).clamp(max_=int(frq_r.shape[0]) - 1)])
          pools = _update_1d(pool_caches[i], apply_rope_last(new_pools.unsqueeze(1), rot_p).squeeze(1), first_p)
          ik_raw = rmsnorm(_lin(p + "indexer.attn_k.weight", new_pools).float(), weights[p + "indexer.k_norm.weight"], c.norm_eps)
          index_k = _update_1d(idx_k_caches[i], apply_rope_last(ik_raw.unsqueeze(1), rot_p).squeeze(1), first_p)
        else:
          new_pools = _norm(_lin(p + "attn_compressor_kv.weight", h, T), weights[p + "attn_compressor_norm.weight"], T, T_pad)
          p_roped = apply_rope_last(new_pools.unsqueeze(1), freqs_pad).squeeze(1)
          pools = _update_1d(pool_caches[i], p_roped[:, :T] if symbolic else p_roped, pos)
          ik_raw = _norm(_lin(p + "indexer.attn_k.weight", new_pools, T), weights[p + "indexer.k_norm.weight"], T, T_pad)
          ik_roped = apply_rope_last(ik_raw.unsqueeze(1), freqs_pad).squeeze(1)
          index_k = _update_1d(idx_k_caches[i], ik_roped[:, :T] if symbolic else ik_roped, pos)
        picked_idx, picked_mask, cand = None, None, None
      elif not r:
        picked_idx, picked_mask, cand = None, None, None

      q_a, qa_q8 = _norm_q8(_lin(p + "attn_q_a.weight", h, T, h_q8), weights[p + "attn_q_a_norm.weight"], T, T_pad,
                            _uses_q8_lin(p + "attn_q_b.weight"))
      if i in idx_set and c.max_context > c.indexer_top_k * r:
        assert index_k is not None
        n_p = int(index_k.shape[1])
        iq_raw = _lin(p + "indexer.attn_q_b.weight", q_a, T).reshape(1, T_pad, c.indexer_n_heads, c.indexer_head_dim)
        wp_raw = _lin(p + "indexer.proj.weight", h, T)
        if is_cdna and c.indexer_n_heads % 16 == 0 and c.indexer_head_dim % 16 == 0 and n_p % 16 == 0 and c.rope_dim % 4 == 0:
          k_sc = DK.cdna_indexer_scores(T_pad, c.indexer_n_heads, c.indexer_head_dim, n_p, r, int(frq.shape[0]),
                                        c.rope_dim, int(cand is not None), iq_raw.dtype, wp_raw.dtype)
          (scores,) = ops.run_uop(k_sc, (_alloc((1, 1, T_pad, n_p)),), iq_raw.contiguous(), index_k,
                                  wp_raw.contiguous(), frq, cand.contiguous() if cand is not None else dummy_cand, pos, T)
        else:
          iq = apply_rope_last(iq_raw.float().transpose(1, 2), freqs_pad).transpose(1, 2)
          sc = (iq @ index_k.float().transpose(-1, -2).unsqueeze(1)).relu()
          wp = (wp_raw.float() * ((c.indexer_n_heads * c.indexer_head_dim) ** -0.5)).unsqueeze(-1)
          scores = (sc * wp).sum(2).unsqueeze(1)
          scores = ((Tensor.arange(n_p).to(dev) + 1) * r <= q_pos + 1).where(scores, -math.inf)
          if cand is not None: scores = cand.where(scores, -math.inf)
        if n_p <= (1 << 20) and (p_i := ops.topk_indices(scores, c.indexer_top_k)) is not None:
          picked_idx = p_i
          picked_mask = None if is_cdna else _idx_to_bool_scatter(p_i, n_p)
        else:
          picked_idx = None
          picked_mask = scores.zeros_like(dtype=dtypes.bool).scatter(-1, scores.topk(min(c.indexer_top_k, n_p))[1], True) & (scores > -math.inf)
        if i == c.cand_source_layer and c.cand_top_k_blocks > 0 and ceildiv(n_p, c.cand_block_size) > c.cand_top_k_blocks:
          bs, tkb = c.cand_block_size, c.cand_top_k_blocks
          blocks = scores.pad((0, -n_p % bs), value=-math.inf).reshape(1, 1, T_pad, -1, bs).max(-1)
          nb = int(blocks.shape[-1])
          blocks = (Tensor.arange(nb).to(dev) == ((q_pos + 1) // r - 1) // bs).where(math.inf, blocks)
          if nb <= (1 << 20) and (cb := ops.topk_indices(blocks, min(tkb, nb))) is not None:
            if is_cdna:
              k_cs = DK.cdna_cand_scatter(T_pad, n_p, bs, min(tkb, nb))
              (cand,) = ops.run_uop(k_cs, (_alloc((1, 1, T_pad, n_p), dtypes.bool),), cb.cast(dtypes.int32).contiguous(), T)
            else:
              cand = _idx_to_bool_scatter(cb, nb).repeat_interleave(bs, dim=-1)[..., :n_p]
          else:
            cand = blocks.zeros_like(dtype=dtypes.bool).scatter(-1, blocks.topk(min(tkb, nb))[1], True).repeat_interleave(bs, dim=-1)[..., :n_p]

      q_raw = _lin(p + "attn_q_b.weight", q_a, T, qa_q8).reshape(1, T_pad, c.n_heads, c.head_dim)
      kv_lin = _lin(p + "attn_kv.weight", h, T, h_q8)
      if is_cdna and c.head_dim <= 1024 and c.head_dim % 4 == 0 and c.rope_dim % 4 == 0:
        w_kvn, rwk = _unview_w(weights[p + "attn_kv_a_norm.weight"])
        k_kv = DK.kv_norm_rope_store(c.head_dim, T_pad, ring_n, ring, int(frq.shape[0]), c.rope_dim, c.norm_eps,
                                     kv_lin.dtype, w_kvn.dtype, round_w=rwk)
        (kw,) = ops.run_uop(k_kv, (kv_caches[i],), kv_lin.contiguous(), w_kvn, frq, pos, T)
      else:
        k_new = apply_rope_last(rmsnorm(kv_lin.float(), weights[p + "attn_kv_a_norm.weight"], c.norm_eps).unsqueeze(1), freqs_pad).squeeze(1)
        kw = _update_1d(kv_caches[i], k_new[:, :T] if symbolic else k_new, pos, ring)
      o = _comp_attn(q_raw, kw, pools if r else None, picked_idx, sinks_t[i], frq, pos, T, T_pad, r)
      if o is None:
        q_r = apply_rope_last(q_raw.float().transpose(1, 2), freqs_pad)
        if ring:
          k_win = kw.unsqueeze(1).float()
          k_pos = (Tensor(pos + T - ring) + (Tensor.arange(ring).to(dev) + Tensor(ring - (pos + T) % ring)) % ring).reshape(1, 1, 1, ring)
          w_valid = (k_pos <= q_pos) & (k_pos > q_pos - S) & (k_pos >= 0)
        else:
          k_win = kw[:, :pos + T].unsqueeze(1).float()
          k_pos = Tensor.arange(pos + T).to(dev).reshape(1, 1, 1, -1)
          w_valid = (k_pos <= q_pos) & (k_pos > q_pos - S)
        mask = w_valid.where(0.0, -math.inf)
        k_all = k_win
        if r:
          assert pools is not None
          k_all = k_all.cat(pools.unsqueeze(1).float(), dim=2)
          pm = picked_mask if picked_mask is not None else ((Tensor.arange(int(pools.shape[1])).to(dev) + 1) * r <= q_pos + 1)
          mask = mask.cat(pm.where(0.0, -math.inf).expand(1, 1, T_pad, int(pools.shape[1])), dim=-1)
        cos, sin = freqs_pad.chunk(2, dim=-1)
        o = apply_rope_last(_sink_attn(q_r, k_all, k_all, mask, sinks_t[i]), cos.cat(-sin, dim=-1)).transpose(1, 2)
      oa = _lin_g(p + "attn_output_a.weight", o.reshape(1, T_pad, c.o_groups, -1), c.o_groups, T_pad, T)
      sub = _lin(p + "attn_output_b.weight", oa.reshape(1, T_pad, -1), T)

      if use_hc_cdna:
        eq_f = int(eq8 and _uses_q8_ffn(i))
        w_fn, rwf = _unview_w(weights[p + "ffn_norm.weight"])
        k_r1 = DK.hc_res_mix_norm(C_hc, D, T_pad, 1, c.norm_eps, x.dtype, sub.dtype, w_fn.dtype, dtypes.float32, round_w=rwf, emit_q8=eq_f)
        rr1 = ops.run_uop(k_r1, (_alloc((1, T_pad, C_hc, D)), _alloc((1, T_pad, D)), *(_q8_alloc(1, D // 32) if eq_f else ())),
                          x, sub.contiguous(), post, comb, pre, w_fn, T)
        x, h, h_q8 = rr1[0], rr1[1], ((rr1[2], rr1[3]) if eq_f else None)
      else:
        x = sub.float().unsqueeze(2) * post.unsqueeze(-1) + (comb.transpose(-1, -2) @ x)
        h = rmsnorm((x * pre.unsqueeze(-1)).sum(2), weights[p + "ffn_norm.weight"], c.norm_eps)

      own, post, comb = _hc(x, p + "hc_ffn_", T, T_pad)
      pre = own

      r_lg = _lin(p + "ffn_gate_inp.weight", h, T)
      b_exp = weights[p + "exp_probs_b.bias"]
      if is_cdna and c.norm_topk_prob and 1 <= c.num_experts_per_tok <= min(16, c.num_experts):
        b_w, rwb = _unview_w(b_exp)
        k_rt = DK.moe_route_topk(c.num_experts, c.num_experts_per_tok, T_pad, c.routed_scaling_factor, r_lg.dtype, b_w.dtype, round_b=rwb)
        sel, probs = ops.run_uop(k_rt, (_alloc((1, T_pad, c.num_experts_per_tok), dtypes.int32),
                                        _alloc((1, T_pad, c.num_experts_per_tok))), r_lg.contiguous(), b_w, T)
      else:
        scores_e = r_lg.float().softplus().sqrt()
        route = scores_e + b_exp.float()
        if (sel_k := ops.topk_indices(route, c.num_experts_per_tok)) is not None: sel = sel_k
        else: sel = route.topk(c.num_experts_per_tok)[1]
        probs = scores_e.gather(-1, sel)
        if c.norm_topk_prob: probs = probs / probs.sum(-1, keepdim=True)
        probs = probs * c.routed_scaling_factor

      if (moe_res := _moe_pf(p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight", p + "ffn_down_exps.weight",
                             sel, probs, h, T, T_pad)) is not None:
        x_down, ep_red = moe_res
      else:
        mp_dn, w_dn = moe_packed.get(p + "ffn_down_exps.weight"), weights[p + "ffn_down_exps.weight"]
        can_m_q8 = T_pad == 1 and mp_dn is not None and w_dn.uop.axis in (None, 0) and _can_sdot4(mp_dn[0], int(w_dn.shape[2]))
        dm_res = _dual_moe_dec(p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight", sel, h, h_q8, emit_q8=can_m_q8)
        if isinstance(dm_res, tuple):
          x_down = unwrap(_moe_down_dec(p + "ffn_down_exps.weight", sel, None, x_q8=dm_res))
        else:
          if dm_res is not None: x_mid = dm_res
          else:
            he = h.unsqueeze(2)
            eg, eu = _moe(p + "ffn_gate_exps.weight", sel, he), _moe(p + "ffn_up_exps.weight", sel, he)
            if eg.ndim != eu.ndim:
              if eg.ndim == 5: eg = eg.sum(0)
              if eu.ndim == 5: eu = eu.sum(0)
            h_e_loc = int(eg.uop.max_shard_shape[-1])
            if is_cdna and h_e_loc % 4 == 0:
              ep_sh = eg.ndim == 5
              ax_sw = 0 if ep_sh else (2 if eg.uop.axis == 3 else None)
              k_sw = DK.clamped_swiglu(h_e_loc, c.num_experts_per_tok, T_pad, sw_lim, eg.dtype, eu.dtype, dtypes.float32)
              ge_f, ue_f = (t.reshape(ndev if ep_sh else 1, T_pad * c.num_experts_per_tok, -1).contiguous() for t in (eg, eu))
              (x_mid_f,) = ops.run_uop(k_sw, (_alloc((1, T_pad * c.num_experts_per_tok, h_e_loc), ax=ax_sw),), ge_f, ue_f, T)
              x_mid = x_mid_f.reshape((ndev, 1, T_pad, c.num_experts_per_tok, -1) if ep_sh else (1, T_pad, c.num_experts_per_tok, -1))
            else:
              x_mid = _swiglu(eg, eu, c.swiglu_limit).contiguous()
          if (xd_d := _moe_down_dec(p + "ffn_down_exps.weight", sel, x_mid)) is not None: x_down = xd_d
          else: x_down = _moe(p + "ffn_down_exps.weight", sel, x_mid)
        ep_red = x_down.ndim == 5
        if ep_red:
          if is_cdna and D % 4 == 0:
            loc_e = c.num_experts // ndev
            k_ps = DK.cdna_moe_prob_sum(D, c.num_experts_per_tok, T_pad, ndev, loc_e, x_down.dtype, probs.dtype, dtypes.half)
            (xs,) = ops.run_uop(k_ps, (_alloc((1, T_pad, 1, D), dtypes.half, ax=0),), x_down, sel.cast(dtypes.int32), probs, T)
            x_down = xs.sum(0).reshape(1, T_pad, 1, D)
          else:
            x_down = (x_down * probs.unsqueeze(-1)).sum(-2, keepdim=True).sum(0)

      p_shd = packed.get(p + "ffn_down_shexp.weight")
      can_sh_q8 = T_pad == 1 and p_shd is not None and p_shd[4] is None and _can_sdot4(p_shd[0], p_shd[2])
      sh_res = _dual_shexp_dec(p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight", h, h_q8, emit_q8=can_sh_q8)
      if isinstance(sh_res, tuple):
        assert p_shd is not None
        shexp = unwrap(_qdec_single(p_shd, None, q8=sh_res))
      else:
        if sh_res is not None: sh_mid = sh_res
        else:
          sg_e, su_e = _lin(p + "ffn_gate_shexp.weight", h, T), _lin(p + "ffn_up_shexp.weight", h, T)
          if is_cdna and c.shared_expert_dim % 4 == 0:
            sh_dt = dtypes.half if (T_pad >= 16 and T_pad % 16 == 0) else dtypes.float32
            k_sh = DK.clamped_swiglu(c.shared_expert_dim, 1, T_pad, sw_lim, sg_e.dtype, su_e.dtype, sh_dt)
            (sh_mid,) = ops.run_uop(k_sh, (_alloc((1, T_pad, c.shared_expert_dim), sh_dt),), sg_e.contiguous(), su_e.contiguous(), T)
          else:
            sh_mid = _swiglu(sg_e.float(), su_e.float(), c.swiglu_limit).contiguous()
        shexp = _lin(p + "ffn_down_shexp.weight", sh_mid, T)

      if use_hc_cdna:
        eq_nx = int(eq8 and (_uses_q8_lin("output.weight") if last else ((i + 1) not in ple_tables and _uses_q8_attn(i + 1))))
        w_nx, rwn = _unview_w(weights["output_norm.weight" if last else f"blk.{i + 1}.attn_norm.weight"])
        k_m = DK.hc_res_mix_norm(C_hc, D, T_pad, 2 if last else 1, c.norm_eps, x.dtype, None, w_nx.dtype, dtypes.float32, round_w=rwn,
                                 k_exp=1 if ep_red else c.num_experts_per_tok, xd_dt=x_down.dtype,
                                 prob_dt=None if ep_red else probs.dtype, sh_dt=shexp.dtype, emit_q8=eq_nx)
        m_in = (x, x_down.contiguous(), *(() if ep_red else (probs,)), shexp.contiguous(), post, comb, pre, w_nx, T)
        q8_out = _q8_alloc(1, D // 32) if eq_nx else ()
        if last:
          rm2 = ops.run_uop(k_m, (_alloc((1, 1, D)), *q8_out), *m_in)
          h_out, h_q8 = rm2[0], ((rm2[1], rm2[2]) if eq_nx else None)
        else:
          rm1 = ops.run_uop(k_m, (_alloc((1, T_pad, C_hc, D)), _alloc((1, T_pad, D)), *q8_out), *m_in)
          x, h, h_q8 = rm1[0], rm1[1], ((rm1[2], rm1[3]) if eq_nx else None)
      else:
        routed = x_down[:, :, 0] if ep_red else (x_down * probs.unsqueeze(-1)).sum(-2)
        x = (routed + shexp.float()).unsqueeze(2) * post.unsqueeze(-1) + (comb.transpose(-1, -2) @ x)

    if not use_hc_cdna:
      x_last = x[:, T - 1:T] if symbolic else x[:, -1:]
      assert pre is not None
      pre_last = pre[:, T - 1:T] if (pre.ndim > 1 and symbolic) else (pre[:, -1:] if pre.ndim > 1 else pre)
      h_out = rmsnorm((x_last * pre_last.unsqueeze(-1)).sum(2), weights["output_norm.weight"], c.norm_eps)
    lg = _lin("output.weight", h_out, q8=h_q8)[:, 0].float()
    if isinstance(dev, tuple): lg = lg.to(dev[0])
    return sample(lg, temperature, c.vocab_size).to(tokens.device)

  def _write_ple(pt:GGUFPackedTable, li:int, tokens:list[int], sp:int, n_toks:int, chunk_size:int):
    pt.write(sp, ple_hash_ids(tokens, sp, n_toks, c, li), c.max_context + chunk_size)

  ple_writes: list[Callable] = [functools.partial(_write_ple, pt, li) for li, pt in enumerate(ple_tables.values())]
  return LLMRunner({cs: TinyJit(_step) for cs in (1, *cs_list)}, weights, c.max_context, recurrent=True, caches=caches, ple_writes=ple_writes)
