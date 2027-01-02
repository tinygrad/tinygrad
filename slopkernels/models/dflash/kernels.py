from __future__ import annotations
import functools, math
from tinygrad import UOp
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, ParamArg
from slopkernels.models.kernels import _p
from slopkernels.src.amd import LOG2E, WARP_SIZE, WMMA_ARG, _amd_load, _fast_exp2, _lane_xor, _nat, _reg, _unbind, warp_reduce

def _sv(slot:int, name:str) -> UOp:
  return UOp.variable(name, -(1 << 20), 1 << 20).replace(
    arg=ParamArg(slot, dtypes.weakint, (-(1 << 20), 1 << 20), name, AddrSpace.ALU, None))

def _vtok(T_pad:int, slot:int) -> UOp:
  return UOp.const(1, dtypes.weakint) if T_pad == 1 else _unbind(_sv(slot, "valid_tokens")).minimum(T_pad).maximum(1)

def _block_sum(val:UOp, wave:UOp, lane:UOp, waves:int, lds:UOp|None, rid:int, dep:UOp) -> tuple[UOp, tuple[UOp, ...]]:
  wsum = warp_reduce(val, Ops.ADD, full_wave=True, dpp=False)
  if lds is None: return wsum, (dep,)
  b = lds[wave.valid(lane.eq(0))].store(wsum).barrier()
  wi = UOp.range(waves, rid)
  return lds.after(b)[wi].load().reduce(wi, arg=(Ops.ADD, 0)), (dep, b)

def _sigmoid(x:UOp) -> UOp:
  return (UOp.const(1.0, dtypes.float32) + _fast_exp2(-x * LOG2E)).reciprocal()

def _tanh(x:UOp) -> UOp:
  z0, o1 = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)
  e = _fast_exp2(-x.abs() * UOp.const(2.0 * LOG2E, dtypes.float32))
  return (x < z0).where(UOp.const(-1.0, dtypes.float32), o1) * (o1 - e) * (o1 + e).reciprocal()

def _finalize_logit(val:UOp, scale:float, softcap:float) -> UOp:
  if scale != 1.0: val = val * UOp.const(scale, dtypes.float32)
  if softcap > 0.0: val = _tanh(val * UOp.const(1.0 / softcap, dtypes.float32)) * UOp.const(softcap, dtypes.float32)
  return val

def _pcg_u01(key:UOp, sd:UOp) -> UOp:
  h = ((key.cast(dtypes.uint32) ^ (sd * UOp.const(0x9e3779b9, dtypes.uint32))) * UOp.const(747796405, dtypes.uint32)
       + UOp.const(2891336453, dtypes.uint32))
  h = ((h >> ((h >> 28) + UOp.const(4, dtypes.uint32))) ^ h) * UOp.const(277803737, dtypes.uint32)
  h = (h >> 22) ^ h
  return ((h >> 8).cast(dtypes.float32) * UOp.const(1.0 / 16777216.0, dtypes.float32)).maximum(UOp.const(1e-12, dtypes.float32))

def _gumbel_from_u(u:UOp) -> UOp:
  ln2, eps_u = UOp.const(1.0 / LOG2E, dtypes.float32), UOp.const(1e-12, dtypes.float32)
  return -((-u.log2() * ln2).maximum(eps_u).log2() * ln2)

def _warp_argmax(val:UOp, idx:UOp) -> tuple[UOp, UOp]:
  bv, bi = val, idx
  for m in (16, 8, 4, 2, 1):
    ov, oi = _lane_xor(bv, m, dpp=False), _lane_xor(bi, m, dpp=False)
    tk = (ov > bv) | (ov.eq(bv) & (oi < bi))
    bv, bi = tk.where(ov, bv), tk.where(oi, bi)
  return bv, bi

@functools.cache
def ctx_mix_norm(D:int, T_pad:int, n_tgt:int, n_blk:int, m_len:int, *, m_ring:bool, eps:float,
                 h_dts:tuple[DType, ...], mix_dts:tuple[DType, ...], norm_dts:tuple[DType, ...]) -> UOp:
  """Fuse target hidden mixing + RMSNorm for all DFlash blocks and ring-buffer write for markov_ctx."""
  assert D % 4 == 0 and 1 <= n_tgt <= 16 and 1 <= n_blk <= 8 and m_len >= 1
  assert len(h_dts) == n_tgt and len(mix_dts) == n_blk + 1 and len(norm_dts) == n_blk + 1
  ctxs = tuple(_p(j, (1, T_pad, D), dtypes.float32) for j in range(n_blk))
  m_cache = _p(n_blk, (1, 1, 1, m_len, D), dtypes.half)
  s = n_blk + 1
  hs = tuple(_p(s + i, (1, T_pad, D), h_dts[i]) for i in range(n_tgt))
  s += n_tgt
  mixs = tuple(_p(s + j, (n_tgt,), mix_dts[j]) for j in range(n_blk + 1))
  s += n_blk + 1
  norms = tuple(_p(s + j, (D,), norm_dts[j]) for j in range(n_blk + 1))
  s += n_blk + 1
  sp, vtok = _unbind(_sv(s, "start_pos")), _vtok(T_pad, s + 1)

  n4 = D // 4
  waves = min(8, max(1, (n4 + 31) // 32))
  threads, steps = waves * 32, (n4 + waves * 32 - 1) // (waves * 32)
  tok, q = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(n_blk + 1, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, is_v, z0 = wave * 32 + lane, tok < vtok, UOp.const(0.0, dtypes.float32)
  lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  buf = UOp.alloc((steps, 4), dtypes.float32, addrspace=AddrSpace.REG)

  # Load mix weights for this output q (0..n_blk-1 -> ctx[q], n_blk -> markov_ctx) into registers.
  mw_r = UOp.alloc((n_tgt,), dtypes.float32, addrspace=AddrSpace.REG)
  mw_ops: list[UOp] = []
  for j in range(n_blk + 1):
    rj = UOp.range(q.eq(j).cast(dtypes.weakint), 20 + j)
    mw_ops.append(UOp.group(*(mw_r.after(rj)[i].store(mixs[j][i + rj].load().float()) for i in range(n_tgt))).end(rj))
  mw_done = UOp.group(*mw_ops)
  mw_v = [mw_r.after(mw_done)[i].load() for i in range(n_tgt)]

  ss, s1 = _reg((1,), 0.0, mw_done), UOp.range(steps, 3)
  ok1, d1 = (i1 := tid + s1 * threads) < n4, i1.minimum(n4 - 1) * 4
  acc = [z0, z0, z0, z0]
  for i in range(n_tgt):
    hv = _amd_load(hs[i][0, tok, d1], 4)
    for k in range(4): acc[k] = acc[k] + is_v.where(hv[k].float() * mw_v[i], z0)
  p1 = UOp.group(
    *(buf[s1, k].store(acc[k]) for k in range(4)),
    ss[0].store(ss.after(s1)[0].load() + ok1.where(acc[0]*acc[0] + acc[1]*acc[1] + acc[2]*acc[2] + acc[3]*acc[3], z0))).end(s1)
  tot, dep1 = _block_sum(ss.after(p1)[0].load(), wave, lane, waves, lds, 4, p1)
  inv = (tot * UOp.const(1.0 / D, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()

  p_t = sp + tok
  m_ok = is_v & (p_t >= 0) & (UOp.const(True, dtypes.bool) if m_ring else (p_t < m_len))
  m_slot = (p_t.maximum(0) % m_len) if m_ring else p_t.maximum(0).minimum(m_len - 1)
  buf_r, s2 = buf.after(*dep1), UOp.range(steps, 5)
  ok2, d2 = (i2 := tid + s2 * threads) < n4, i2.minimum(n4 - 1) * 4
  st_ops: list[UOp] = []
  for j in range(n_blk):
    rj = UOp.range(q.eq(j).cast(dtypes.weakint), 40 + j)
    wv = _amd_load(norms[j][d2 + rj], 4)
    st_ops.append(UOp.group(*(ctxs[j][0, tok, (d2 + rj + k).valid(ok2)].store(
      is_v.where(buf_r[s2, k].load() * inv * wv[k].float(), z0)) for k in range(4))).end(rj))
  rm = UOp.range(q.eq(n_blk).cast(dtypes.weakint), 40 + n_blk)
  wvm = _amd_load(norms[n_blk][d2 + rm], 4)
  st_ops.append(UOp.group(*(m_cache[0, 0, 0, m_slot, (d2 + rm + k).valid(ok2 & m_ok)].store(
    (buf_r[s2, k].load() * inv * wvm[k].float()).cast(dtypes.half)) for k in range(4))).end(rm))
  return UOp.group(*st_ops).end(s2).end(lane, wave, q, tok).sink(arg=KernelInfo(name="dflash_ctx_mix_norm", opts_to_apply=()))

@functools.cache
def k_ctx_rope_kv(H_kv:int, D_h:int, rope_dim:int, T_pad:int, N_phys:int, flen:int, *, ring:bool, eps:float,
                  k_dt:DType, v_dt:DType, wk_dt:DType) -> UOp:
  """Fuse DFlash ctx K RMSNorm + optional RoPE + K/V cache update (linear or ring)."""
  assert D_h % 4 == 0 and rope_dim <= D_h and rope_dim % 2 == 0 and H_kv >= 1
  cache_kv = _p(0, (2, 1, H_kv, N_phys, D_h), dtypes.half)
  k_in, v_in = _p(1, (1, T_pad, H_kv * D_h), k_dt), _p(2, (1, T_pad, H_kv * D_h), v_dt)
  w_k = _p(3, (D_h,), wk_dt)
  has_rope = rope_dim > 0
  freqs = _p(4, (flen, rope_dim), dtypes.float32) if has_rope else None
  s = 5 if has_rope else 4
  sp, vtok = _unbind(_sv(s, "start_pos")), _vtok(T_pad, s + 1)

  half_r = rope_dim // 2
  epl = (D_h + 31) // 32
  tok, h = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(H_kv, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_v, z0 = tok < vtok, UOp.const(0.0, dtypes.float32)
  p_t = sp + tok
  kv_ok = is_v & (p_t >= 0) & (UOp.const(True, dtypes.bool) if ring else (p_t < N_phys))
  kv_slot = (p_t.maximum(0) % N_phys) if ring else p_t.maximum(0).minimum(N_phys - 1)
  f_pos = p_t.maximum(0).minimum(flen - 1)

  k_lds = UOp.alloc((D_h,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  ss, j1 = _reg((1,), 0.0), UOp.range(epl, 2)
  d1_raw = j1 * 32 + lane
  ok1, d1 = d1_raw < D_h, d1_raw.minimum(D_h - 1)
  kv1 = (is_v & ok1).where(k_in[0, tok, h * D_h + d1].load().float(), z0)
  p1 = UOp.group(k_lds[d1.valid(ok1)].store(kv1), ss[0].store(ss.after(j1)[0].load() + kv1 * kv1)).end(j1)
  inv = (warp_reduce(ss.after(p1)[0].load(), Ops.ADD, full_wave=True, dpp=False) * UOp.const(1.0 / D_h, dtypes.float32)
         + UOp.const(eps, dtypes.float32)).rsqrt()
  k_r, j2 = k_lds.after(p1), UOp.range(epl, 3)
  d2_raw = j2 * 32 + lane
  ok2, d2 = d2_raw < D_h, d2_raw.minimum(D_h - 1)
  p2 = k_r[d2.valid(ok2)].store(k_r[d2].load() * inv * w_k[d2].load().float()).end(j2).barrier()
  kn_r, j3 = k_lds.after(p2), UOp.range(epl, 4)
  d3_raw = j3 * 32 + lane
  ok3, d3 = d3_raw < D_h, d3_raw.minimum(D_h - 1)
  kn_v = kn_r[d3].load()
  if has_rope and freqs is not None:
    in_r = d3 < rope_dim
    is_hi = d3 >= half_r
    fi = is_hi.where(d3 - half_r, d3).maximum(0).minimum(half_r - 1)
    partner = is_hi.where(d3 - half_r, d3 + half_r).maximum(0).minimum(D_h - 1)
    cos_v, sin_v = freqs[f_pos, fi].load(), freqs[f_pos, half_r + fi].load()
    kp = kn_r[partner].load()
    rot_k = is_hi.where(kn_v * cos_v + kp * sin_v, kn_v * cos_v - kp * sin_v)
    k_out = in_r.where(rot_k, kn_v)
  else:
    k_out = kn_v
  v_out = (is_v & ok3).where(v_in[0, tok, h * D_h + d3].load().float(), z0)
  st = UOp.group(
    cache_kv[0, 0, h, kv_slot, d3.valid(ok3 & kv_ok)].store(k_out.cast(dtypes.half)),
    cache_kv[1, 0, h, kv_slot, d3.valid(ok3 & kv_ok)].store(v_out.cast(dtypes.half))).end(j3)
  return st.end(lane, h, tok).sink(arg=KernelInfo(name="dflash_k_ctx_rope_kv", opts_to_apply=()))

@functools.cache
def qk_rope_kv(H:int, H_kv:int, D_h:int, rope_dim:int, qk_norm:int, T_pad:int, N_phys:int, flen:int, *,
               ring:bool, eps:float, q_dt:DType, k_dt:DType, v_dt:DType,
               wq_dt:DType|None=None, wk_dt:DType|None=None) -> UOp:
  """Fuse DFlash block Q/K RMSNorm (head_dim or full-dim or none) + RoPE + K/V cache update."""
  assert D_h % 4 == 0 and rope_dim <= D_h and rope_dim % 2 == 0 and H >= 1 and H_kv >= 1
  assert qk_norm in (0, D_h), f"qk_rope_kv expects qk_norm in (0, {D_h}), got {qk_norm}"
  assert qk_norm == 0 or (wq_dt is not None and wk_dt is not None)
  has_norm, has_rope = qk_norm == D_h, rope_dim > 0
  q_out = _p(0, (1, H, T_pad, D_h), dtypes.half)
  cache_kv = _p(1, (2, 1, H_kv, N_phys, D_h), dtypes.half)
  q_in = _p(2, (1, T_pad, H * D_h), q_dt)
  k_in, v_in = _p(3, (1, T_pad, H_kv * D_h), k_dt), _p(4, (1, T_pad, H_kv * D_h), v_dt)
  s = 5
  w_q = _p(s, (D_h,), wq_dt) if has_norm and wq_dt is not None else None
  w_k = _p(s + 1, (D_h,), wk_dt) if has_norm and wk_dt is not None else None
  if has_norm: s += 2
  freqs = _p(s, (flen, rope_dim), dtypes.float32) if has_rope else None
  if has_rope: s += 1
  sp = _unbind(_sv(s, "start_pos"))

  half_r, epl = rope_dim // 2, (D_h + 31) // 32
  tok, g = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(H + H_kv, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_q = g < H
  hq, hkv = g.minimum(H - 1), (g - H).maximum(0).minimum(H_kv - 1)
  z0 = UOp.const(0.0, dtypes.float32)
  p_t = sp + tok
  kv_ok = (p_t >= 0) & (UOp.const(True, dtypes.bool) if ring else (p_t < N_phys))
  kv_slot = (p_t.maximum(0) % N_phys) if ring else p_t.maximum(0).minimum(N_phys - 1)
  f_pos = p_t.maximum(0).minimum(flen - 1)

  buf_lds = UOp.alloc((D_h,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  ss, j1 = _reg((1,), 0.0), UOp.range(epl, 2)
  d1_raw = j1 * 32 + lane
  ok1, d1 = d1_raw < D_h, d1_raw.minimum(D_h - 1)
  xv = ok1.where(is_q.where(q_in[0, tok, hq * D_h + d1].load().float(), k_in[0, tok, hkv * D_h + d1].load().float()), z0)
  p1 = UOp.group(buf_lds[d1.valid(ok1)].store(xv), ss[0].store(ss.after(j1)[0].load() + xv * xv)).end(j1)
  if has_norm and w_q is not None and w_k is not None:
    inv = (warp_reduce(ss.after(p1)[0].load(), Ops.ADD, full_wave=True, dpp=False) * UOp.const(1.0 / D_h, dtypes.float32)
           + UOp.const(eps, dtypes.float32)).rsqrt()
    b_r1, j2 = buf_lds.after(p1), UOp.range(epl, 3)
    d2_raw = j2 * 32 + lane
    ok2, d2 = d2_raw < D_h, d2_raw.minimum(D_h - 1)
    wn = is_q.where(w_q[d2].load().float(), w_k[d2].load().float())
    b_done = b_r1[d2.valid(ok2)].store(b_r1[d2].load() * inv * wn).end(j2).barrier()
  else:
    b_done = p1.barrier()
  b_r, j3 = buf_lds.after(b_done), UOp.range(epl, 4)
  d3_raw = j3 * 32 + lane
  ok3, d3 = d3_raw < D_h, d3_raw.minimum(D_h - 1)
  bv = b_r[d3].load()
  if has_rope and freqs is not None:
    in_r = d3 < rope_dim
    is_hi = d3 >= half_r
    fi = is_hi.where(d3 - half_r, d3).maximum(0).minimum(half_r - 1)
    partner = is_hi.where(d3 - half_r, d3 + half_r).maximum(0).minimum(D_h - 1)
    cos_v, sin_v = freqs[f_pos, fi].load(), freqs[f_pos, half_r + fi].load()
    bp = b_r[partner].load()
    rot = is_hi.where(bv * cos_v + bp * sin_v, bv * cos_v - bp * sin_v)
    out_v = in_r.where(rot, bv)
  else:
    out_v = bv
  vv = (ok3 & is_q.logical_not()).where(v_in[0, tok, hkv * D_h + d3].load().float(), z0)
  st = UOp.group(
    q_out[0, hq, tok, d3.valid(ok3 & is_q)].store(out_v.cast(dtypes.half)),
    cache_kv[0, 0, hkv, kv_slot, d3.valid(ok3 & is_q.logical_not() & kv_ok)].store(out_v.cast(dtypes.half)),
    cache_kv[1, 0, hkv, kv_slot, d3.valid(ok3 & is_q.logical_not() & kv_ok)].store(vv.cast(dtypes.half))).end(j3)
  return st.end(lane, g, tok).sink(arg=KernelInfo(name="dflash_qk_rope_kv", opts_to_apply=()))

@functools.cache
def res_norm(D:int, T_pad:int, *, has_sub:bool, eps:float, x_dt:DType, sub_dt:DType|None, w_dt:DType,
             drop_first:bool=False) -> UOp:
  """Fuse optional residual add (x = x + sub) + RMSNorm(x, w). If drop_first, output only rows [1..T_pad-1]."""
  assert D % 4 == 0 and T_pad >= (2 if drop_first else 1) and (not has_sub or sub_dt is not None)
  T_out = T_pad - 1 if drop_first else T_pad
  h_out = _p(0, (1, T_out, D), dtypes.float32)
  x_out = _p(1, (1, T_pad, D), dtypes.float32) if has_sub else None
  s = 2 if has_sub else 1
  x_in = _p(s, (1, T_pad, D), x_dt)
  sub_in = _p(s + 1, (1, T_pad, D), sub_dt) if has_sub and sub_dt is not None else None
  w_in = _p(s + (2 if has_sub else 1), (D,), w_dt)

  n4 = D // 4
  waves = min(8, max(1, (n4 + 31) // 32))
  threads, steps = waves * 32, (n4 + waves * 32 - 1) // (waves * 32)
  tok = UOp.range(T_pad, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, z0 = wave * 32 + lane, UOp.const(0.0, dtypes.float32)
  lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  buf = UOp.alloc((steps, 4), dtypes.float32, addrspace=AddrSpace.REG)

  ss, s1 = _reg((1,), 0.0), UOp.range(steps, 2)
  ok1, d1 = (i1 := tid + s1 * threads) < n4, i1.minimum(n4 - 1) * 4
  xv = _amd_load(x_in[0, tok, d1], 4)
  if has_sub and sub_in is not None:
    sv = _amd_load(sub_in[0, tok, d1], 4)
    xf = [xv[k].float() + sv[k].float() for k in range(4)]
  else:
    xf = [xv[k].float() for k in range(4)]
  p1_ops: list[UOp] = [*(buf[s1, k].store(xf[k]) for k in range(4)),
                       ss[0].store(ss.after(s1)[0].load() + ok1.where(xf[0]*xf[0] + xf[1]*xf[1] + xf[2]*xf[2] + xf[3]*xf[3], z0))]
  if has_sub and x_out is not None:
    p1_ops.extend(x_out[0, tok, (d1 + k).valid(ok1)].store(xf[k]) for k in range(4))
  p1 = UOp.group(*p1_ops).end(s1)
  tot, dep1 = _block_sum(ss.after(p1)[0].load(), wave, lane, waves, lds, 3, p1)
  inv = (tot * UOp.const(1.0 / D, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()

  buf_r, s2 = buf.after(*dep1), UOp.range(steps, 4)
  ok2, d2 = (i2 := tid + s2 * threads) < n4, i2.minimum(n4 - 1) * 4
  wv = _amd_load(w_in[d2], 4)
  if drop_first:
    ok_h, h_row = ok2 & (tok >= 1), (tok - 1).maximum(0)
  else:
    ok_h, h_row = ok2, tok
  st = UOp.group(*(h_out[0, h_row, (d2 + k).valid(ok_h)].store(buf_r[s2, k].load() * inv * wv[k].float()) for k in range(4))).end(s2)
  return st.end(lane, wave, tok).sink(arg=KernelInfo(name="dflash_res_norm", opts_to_apply=()))

@functools.cache
def init_draft(V:int, R:int) -> UOp:
  """Initialize anchor_buf[0,0]=anchor_id, drafts_out[0,0]=anchor_id, and zero state[0,0..R-1] in 1 wave."""
  assert V >= 2 and R >= 1
  anchor_buf, drafts_out, state = _p(0, (1, 1), dtypes.int32), _p(1, (1, V), dtypes.int32), _p(2, (1, R), dtypes.float32)
  anchor_id = _unbind(_sv(3, "anchor_id")).cast(dtypes.int32)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  it = UOp.range((R + 31) // 32, 0)
  r_raw = it * 32 + lane
  st_z = state[0, r_raw.minimum(R - 1).valid(r_raw < R)].store(UOp.const(0.0, dtypes.float32)).end(it)
  st_a = UOp.group(
    anchor_buf[0, UOp.const(0, dtypes.weakint).valid(lane.eq(0))].store(anchor_id),
    drafts_out[0, UOp.const(0, dtypes.weakint).valid(lane.eq(0))].store(anchor_id))
  return UOp.group(st_z, st_a).end(lane).sink(arg=KernelInfo(name="dflash_init_draft", opts_to_apply=()))

@functools.cache
def markov_gru(R:int, D:int, V:int, m_len:int, n_draft:int, *, k_idx:int,
               w1_dt:DType, jp_dt:DType, jb_dt:DType, h_dt:DType, ctx_dt:DType) -> UOp:
  """Fuse embed(w1, prev_tok) + cat(state, emb, h[k_idx], ctx) + joint_proj GEMV + bias + GRU state & tanh(markov)."""
  assert R % 4 == 0 and D % 4 == 0 and V >= 1 and m_len >= 1 and 0 <= k_idx < n_draft
  state_out, markov_out = _p(0, (1, R), dtypes.float32), _p(1, (1, R), dtypes.float32)
  state_in, prev_tok = _p(2, (1, R), dtypes.float32), _p(3, (1,), dtypes.int32)
  h_in = _p(4, (1, n_draft, D), h_dt)
  m_cache = _p(5, (1, 1, 1, m_len, D), ctx_dt)
  w1 = _p(6, (V, R), w1_dt)
  jp_w, jp_b = _p(7, (3 * R, 2 * R + 2 * D), jp_dt), _p(8, (3 * R,), jb_dt)
  anchor_pos = _unbind(_sv(9, "anchor_pos"))

  in_dim = 2 * R + 2 * D
  n4, r4 = in_dim // 4, R // 4
  waves = 4
  threads, steps = waves * 32, (n4 + waves * 32 - 1) // (waves * 32)
  r = UOp.range(R, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, z0 = wave * 32 + lane, UOp.const(0.0, dtypes.float32)
  tok_raw = prev_tok[0].load().cast(dtypes.weakint)
  tok_ok, tok_id = (tok_raw >= 0) & (tok_raw < V), tok_raw.maximum(0).minimum(V - 1)
  mp = (anchor_pos - 1).maximum(0) % m_len

  # Compute 3 dot products (gate=r, cand=R+r, markov=2R+r) in ONE pass over inp!
  acc = _reg((3,), 0.0)
  s = UOp.range(steps, 2)
  ok, i4 = (i_raw := tid + s * threads) < n4, i_raw.minimum(n4 - 1)
  d0 = i4 * 4
  # Segment select for inp[d0..d0+3]: [0..R) state, [R..2R) w1[tok_id], [2R..2R+D) h[k_idx], [2R+D..2R+2D) markov_ctx[mp]
  in_s = i4 < r4
  in_e = (i4 >= r4) & (i4 < 2 * r4)
  in_h = (i4 >= 2 * r4) & (i4 < 2 * r4 + D // 4)
  d_s = d0.minimum(R - 4)
  d_e = (d0 - R).maximum(0).minimum(R - 4)
  d_h = (d0 - 2 * R).maximum(0).minimum(D - 4)
  d_c = (d0 - 2 * R - D).maximum(0).minimum(D - 4)
  vs, ve, vh, vc = (_amd_load(state_in[0, d_s], 4), _amd_load(w1[tok_id, d_e], 4),
                    _amd_load(h_in[0, k_idx, d_h], 4), _amd_load(m_cache[0, 0, 0, mp, d_c], 4))
  iv = [ok.where(in_s.where(vs[j].float(), in_e.where(tok_ok.where(ve[j].float(), z0),
                 in_h.where(vh[j].float(), vc[j].float()))), z0) for j in range(4)]
  wg = _amd_load(jp_w[r, d0], 4)
  wc = _amd_load(jp_w[R + r, d0], 4)
  wm = _amd_load(jp_w[2 * R + r, d0], 4)
  dg = iv[0]*wg[0].float() + iv[1]*wg[1].float() + iv[2]*wg[2].float() + iv[3]*wg[3].float()
  dc = iv[0]*wc[0].float() + iv[1]*wc[1].float() + iv[2]*wc[2].float() + iv[3]*wc[3].float()
  dm = iv[0]*wm[0].float() + iv[1]*wm[1].float() + iv[2]*wm[2].float() + iv[3]*wm[3].float()
  p1 = UOp.group(acc[0].store(acc.after(s)[0].load() + dg), acc[1].store(acc.after(s)[1].load() + dc),
                 acc[2].store(acc.after(s)[2].load() + dm)).end(s)

  lds = UOp.alloc((3, waves), dtypes.float32, addrspace=AddrSpace.LOCAL)
  b1 = UOp.group(*(lds[k, wave.valid(lane.eq(0))].store(warp_reduce(acc.after(p1)[k].load(), full_wave=True, dpp=False))
                   for k in range(3))).barrier()
  lr = lds.after(b1)
  g_v = lr[0, wk0 := UOp.range(waves, 3)].load().reduce(wk0, arg=(Ops.ADD, 0)) + jp_b[r].load().float()
  c_v = lr[1, wk1 := UOp.range(waves, 4)].load().reduce(wk1, arg=(Ops.ADD, 0)) + jp_b[R + r].load().float()
  m_v = lr[2, wk2 := UOp.range(waves, 5)].load().reduce(wk2, arg=(Ops.ADD, 0)) + jp_b[2 * R + r].load().float()
  cs = _tanh(c_v)
  st_new = cs + _sigmoid(g_v) * (state_in[0, r].load() - cs)
  ok_w = wave.eq(0) & lane.eq(0)
  st = UOp.group(state_out[0, r.valid(ok_w)].store(st_new), markov_out[0, r.valid(ok_w)].store(_tanh(m_v)))
  return st.end(lane, wave, r).sink(arg=KernelInfo(name="dflash_markov_gru", opts_to_apply=()))

@functools.cache
def markov_w2_sample(V:int, PV:int, R:int, n_draft:int, chunks:int, *, k_idx:int, lg_rows:int, lg_off:int,
                     scale:float, softcap:float, lg_dt:DType, w2_dt:DType, b2_dt:DType) -> UOp:
  """Fuse markov_w2 GEMV + bias + logits[lg_off + k_idx] + finalize_logits/t_div + store cols[k_idx] + chunk max & Gumbel sample."""
  assert R % 4 == 0 and 1 <= V <= PV and 0 <= k_idx < n_draft and 0 <= lg_off and lg_off + n_draft <= lg_rows and chunks >= 1
  cols_all = _p(0, (1, n_draft, PV), dtypes.float32)
  ch_max = _p(1, (1, chunks), dtypes.float32)
  ch_sv = _p(2, (1, chunks), dtypes.float32)
  ch_si = _p(3, (1, chunks), dtypes.int32)
  logits = _p(4, (1, lg_rows, PV), lg_dt)
  m_act = _p(5, (1, R), dtypes.float32)
  w2, b2 = _p(6, (V, R), w2_dt), _p(7, (V,), b2_dt)
  temp = _p(8, (1,), dtypes.float32)
  seed, cnt = _p(9, (2,), dtypes.uint32), _p(10, (2,), dtypes.uint32)

  # 8 waves (256 threads), lanes_r lanes/row with m_act cached in LDS for coalesced w2[v, r] reads.
  lanes_r = 8 if R >= 64 else (4 if R >= 16 else 1)
  rpw_wg = 256 // lanes_r  # 32 rows/WG when lanes_r=8
  r_steps = (R // 4 + lanes_r - 1) // lanes_r
  n_iters = (PV + chunks * rpw_wg - 1) // (chunks * rpw_wg)

  c = UOp.range(chunks, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(8, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane
  sub_l, row_in_wg = tid % lanes_r, tid // lanes_r
  z0, fneg, inf_i = UOp.const(0.0, dtypes.float32), UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32)
  tv = temp[0].load()
  use_temp = tv > z0
  inv_t = use_temp.where(tv.maximum(UOp.const(1e-12, dtypes.float32)).reciprocal(), UOp.const(1.0, dtypes.float32))
  sd = (seed[0].load() ^ seed[1].load() ^ cnt[0].load() ^ cnt[1].load()) ^ UOp.const(k_idx * 0x9e3779b9, dtypes.uint32)

  # Cache m_act in LDS once per WG (<= 2 KB for R<=512).
  m_lds = UOp.alloc((R,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  ml_it = (R + 255) // 256
  mi = UOp.range(ml_it, 2)
  mr_raw = tid + mi * 256
  b_m = m_lds[mr_raw.minimum(R - 1).valid(mr_raw < R)].store(m_act[0, mr_raw.minimum(R - 1)].load()).end(mi).barrier()
  m_r = m_lds.after(b_m)

  bm_r, bsv_r = _reg((1,), -math.inf, b_m), _reg((1,), -math.inf, b_m)
  bsi_r = (bi0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG).after(b_m)).after(bi0[0].store(inf_i))
  it = UOp.range(n_iters, 3)
  v_raw = (it * chunks + c) * rpw_wg + row_in_wg
  in_pv, in_v = v_raw < PV, v_raw < V
  v_s = v_raw.minimum(V - 1)

  dot, rs = _reg((1,), 0.0, b_m, it), UOp.range(r_steps, 4)
  r4_raw = rs * lanes_r + sub_l
  ok_r, r0 = in_v & (r4_raw < R // 4), r4_raw.minimum(R // 4 - 1) * 4
  wv = _amd_load(w2[v_s, r0], 4, stream=True)
  d4 = ok_r.where(wv[0].float() * m_r[r0].load() + wv[1].float() * m_r[r0 + 1].load() +
                  wv[2].float() * m_r[r0 + 2].load() + wv[3].float() * m_r[r0 + 3].load(), z0)
  d_done = dot[0].store(dot.after(rs)[0].load() + d4).end(rs)
  dv = dot.after(d_done)[0].load()
  for m in (4, 2, 1):
    if lanes_r > m: dv = dv + _lane_xor(dv, m, dpp=False)

  raw_col = _finalize_logit(logits[0, lg_off + k_idx, v_s].load().float() + dv + b2[v_s].load().float(), scale, softcap) * inv_t
  col_v = in_v.where(raw_col, fneg)
  gumbel = _gumbel_from_u(_pcg_u01(v_raw, sd))
  sv = in_v.where(use_temp.where(col_v + gumbel, col_v), fneg)
  vi = v_raw.cast(dtypes.int32)
  is_row_lead = sub_l.eq(0)

  cm, csv, csi = bm_r.after(it)[0].load(), bsv_r.after(it)[0].load(), bsi_r.after(it)[0].load()
  tk_m = is_row_lead & in_v & (col_v > cm)
  tk_s = is_row_lead & in_v & ((sv > csv) | (sv.eq(csv) & (vi < csi)))
  st_it = UOp.group(
    cols_all[0, k_idx, v_raw.minimum(PV - 1).valid(is_row_lead & in_pv & use_temp)].store(col_v),
    bm_r[0].store(tk_m.where(col_v, cm)),
    bsv_r[0].store(tk_s.where(sv, csv)),
    bsi_r[0].store(tk_s.where(vi, csi))).end(it)

  # Block reduce across 8 waves -> 1 (max, sv, si) per chunk c.
  wm = warp_reduce(bm_r.after(st_it)[0].load(), Ops.MAX, full_wave=True, dpp=False)
  wsv, wsi = _warp_argmax(bsv_r.after(st_it)[0].load(), bsi_r.after(st_it)[0].load())
  r_lds_m = UOp.alloc((8,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  r_lds_v = UOp.alloc((8,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  r_lds_i = UOp.alloc((8,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  b_r = UOp.group(
    r_lds_m[wave.valid(lane.eq(0))].store(wm),
    r_lds_v[wave.valid(lane.eq(0))].store(wsv),
    r_lds_i[wave.valid(lane.eq(0))].store(wsi)).barrier()
  rm_r, rv_r, ri_r = r_lds_m.after(b_r), r_lds_v.after(b_r), r_lds_i.after(b_r)
  ok_w = lane < 8
  fm = warp_reduce(ok_w.where(rm_r[lane.minimum(7)].load(), fneg), Ops.MAX, full_wave=True, dpp=False)
  fsv, fsi = _warp_argmax(ok_w.where(rv_r[lane.minimum(7)].load(), fneg), ok_w.where(ri_r[lane.minimum(7)].load(), inf_i))
  ok_out = wave.eq(0) & lane.eq(0)
  out_st = UOp.group(ch_max[0, c.valid(ok_out)].store(fm), ch_sv[0, c.valid(ok_out)].store(fsv), ch_si[0, c.valid(ok_out)].store(fsi))
  return out_st.end(lane, wave, c).sink(arg=KernelInfo(name="dflash_markov_w2_sample", opts_to_apply=()))

@functools.cache
def sample_reduce(chunks:int, n_draft:int, *, k_idx:int) -> UOp:
  """1-wave reduce of chunk (max, sample_val, sample_idx) -> row_max[k_idx], next_tok, drafts[k_idx+1]."""
  assert chunks >= 1 and 0 <= k_idx < n_draft
  row_max = _p(0, (1, n_draft), dtypes.float32)
  next_tok = _p(1, (1,), dtypes.int32)
  drafts_out = _p(2, (1, n_draft + 1), dtypes.int32)
  ch_max, ch_sv, ch_si = _p(3, (1, chunks), dtypes.float32), _p(4, (1, chunks), dtypes.float32), _p(5, (1, chunks), dtypes.int32)

  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  fneg, inf_i = UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32)
  bm, bsv = _reg((1,), -math.inf), _reg((1,), -math.inf)
  bsi = (bi0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)).after(bi0[0].store(inf_i))
  it = UOp.range((chunks + 31) // 32, 0)
  ci_raw = it * 32 + lane
  ok, ci = ci_raw < chunks, ci_raw.minimum(chunks - 1)
  mv, sv, si = ok.where(ch_max[0, ci].load(), fneg), ok.where(ch_sv[0, ci].load(), fneg), ok.where(ch_si[0, ci].load(), inf_i)
  cm, csv, csi = bm.after(it)[0].load(), bsv.after(it)[0].load(), bsi.after(it)[0].load()
  tk_s = (sv > csv) | (sv.eq(csv) & (si < csi))
  lp = UOp.group(bm[0].store((mv > cm).where(mv, cm)), bsv[0].store(tk_s.where(sv, csv)), bsi[0].store(tk_s.where(si, csi))).end(it)
  fm = warp_reduce(bm.after(lp)[0].load(), Ops.MAX, full_wave=True, dpp=False)
  _, fsi = _warp_argmax(bsv.after(lp)[0].load(), bsi.after(lp)[0].load())
  ok_0 = lane.eq(0)
  st = UOp.group(
    row_max[0, UOp.const(k_idx, dtypes.weakint).valid(ok_0)].store(fm),
    next_tok[UOp.const(0, dtypes.weakint).valid(ok_0)].store(fsi),
    drafts_out[0, UOp.const(k_idx + 1, dtypes.weakint).valid(ok_0)].store(fsi))
  return st.end(lane).sink(arg=KernelInfo(name="dflash_sample_reduce", opts_to_apply=()))

@functools.cache
def softmax_from_max(n_draft:int, V:int, PV:int) -> UOp:
  """Batched fused 2-pass softmax over cols[0..n_draft-1] using precomputed row_max; early-returns on greedy (temp <= 0)."""
  assert 1 <= V <= PV and n_draft >= 1
  probs = _p(0, (1, n_draft, PV), dtypes.float32)
  cols = _p(1, (1, n_draft, PV), dtypes.float32)
  row_max = _p(2, (1, n_draft), dtypes.float32)
  temp = _p(3, (1,), dtypes.float32)

  k = UOp.range(n_draft, 0, AxisType.GLOBAL)
  waves = 8
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, threads = wave * 32 + lane, waves * 32
  early = _nat("({{ if (({0}) <= 0.0f) return; 0; }})", dtypes.int32, temp[0].load(), inline=False)
  probs_g, cols_g, rm_g = probs.after(early), cols.after(early), row_max.after(early)
  z0 = UOp.const(0.0, dtypes.float32)
  rm = rm_g[0, k].load()
  steps = (PV + threads - 1) // threads

  s_acc, it1 = _reg((1,), 0.0, early), UOp.range(steps, 2)
  v1_raw = it1 * threads + tid
  in_v1 = v1_raw < V
  ev1 = in_v1.where(_fast_exp2((cols_g[0, k, v1_raw.minimum(V - 1)].load() - rm) * LOG2E), z0)
  p1 = s_acc[0].store(s_acc.after(it1)[0].load() + ev1).end(it1)
  lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  tot, dep1 = _block_sum(s_acc.after(p1)[0].load(), wave, lane, waves, lds, 3, p1)
  inv_s = (tot > z0).where(tot.reciprocal(), z0)

  it2 = UOp.range(steps, 4)
  v2_raw = it2 * threads + tid
  in_pv2, in_v2 = v2_raw < PV, v2_raw < V
  ev2 = in_v2.where(_fast_exp2((cols_g.after(*dep1)[0, k, v2_raw.minimum(V - 1)].load() - rm) * LOG2E) * inv_s, z0)
  st = probs_g[0, k, v2_raw.minimum(PV - 1).valid(in_pv2)].store(ev2).end(it2)
  return st.end(lane, wave, k).sink(arg=KernelInfo(name="dflash_softmax_from_max", opts_to_apply=()))

@functools.cache
def verify_stage1(V_tok:int, vocab_size:int, PV:int, chunks:int, *, scale:float, softcap:float, lg_dt:DType) -> UOp:
  """Stage 1 of fused DFlash verify: per-(t, chunk) finalize_logits/t_div, online softmax (max, sum) + greedy argmax."""
  assert V_tok >= 2 and 1 <= vocab_size <= PV and chunks >= 1
  ch_max = _p(0, (V_tok, chunks), dtypes.float32)
  ch_sum = _p(1, (V_tok, chunks), dtypes.float32)
  ch_gi = _p(2, (V_tok, chunks), dtypes.int32)
  logits = _p(3, (1, V_tok, PV), lg_dt)
  temp = _p(4, (1,), dtypes.float32)

  waves = 8
  nt = waves * 32
  t, c = UOp.range(V_tok, 0, AxisType.GLOBAL), UOp.range(chunks, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane
  z0, fneg, inf_i = UOp.const(0.0, dtypes.float32), UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32)
  tv = temp[0].load()
  use_temp = tv > z0
  inv_t = use_temp.where(tv.maximum(UOp.const(1e-12, dtypes.float32)).reciprocal(), UOp.const(1.0, dtypes.float32))
  n_it = (vocab_size + chunks * nt - 1) // (chunks * nt)

  bm, bl = _reg((1,), -math.inf), _reg((1,), 0.0)
  bi = (bi0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)).after(bi0[0].store(inf_i))
  it = UOp.range(n_it, 3)
  v_raw = (it * chunks + c) * nt + tid
  ok, vs = v_raw < vocab_size, v_raw.minimum(vocab_size - 1)
  val = ok.where(_finalize_logit(logits[0, t, vs].load().float(), scale, softcap) * inv_t, fneg)
  cm, cl, ci = bm.after(it)[0].load(), bl.after(it)[0].load(), bi.after(it)[0].load()
  vi = v_raw.cast(dtypes.int32)
  tk = ok & ((val > cm) | (val.eq(cm) & (vi < ci)))
  nm = ok.where((val > cm).where(val, cm), cm)
  # Online softmax sum update (only needed when use_temp, zeroed safely when cm==-inf or val==-inf).
  nl = (ok & use_temp & (val > fneg)).where(
    (cm > fneg).where(cl * _fast_exp2((cm - nm) * LOG2E), z0) + _fast_exp2((val - nm) * LOG2E), cl)
  lp = UOp.group(bm[0].store(nm), bl[0].store(nl), bi[0].store(tk.where(vi, ci))).end(it)

  lm, ll, li = bm.after(lp)[0].load(), bl.after(lp)[0].load(), bi.after(lp)[0].load()
  wm, wi = _warp_argmax(lm, li)
  wl = warp_reduce((lm > fneg).where(ll * _fast_exp2((lm - wm) * LOG2E), z0), Ops.ADD, full_wave=True, dpp=False)
  lds_m = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  lds_l = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  lds_i = UOp.alloc((waves,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  b = UOp.group(lds_m[wave.valid(lane.eq(0))].store(wm), lds_l[wave.valid(lane.eq(0))].store(wl),
                lds_i[wave.valid(lane.eq(0))].store(wi)).barrier()
  mr, lr, ir = lds_m.after(b), lds_l.after(b), lds_i.after(b)
  ok_w = lane < waves
  dm = ok_w.where(mr[lane.minimum(waves - 1)].load(), fneg)
  dl = ok_w.where(lr[lane.minimum(waves - 1)].load(), z0)
  di = ok_w.where(ir[lane.minimum(waves - 1)].load(), inf_i)
  fm, fi = _warp_argmax(dm, di)
  fl = warp_reduce((dm > fneg).where(dl * _fast_exp2((dm - fm) * LOG2E), z0), Ops.ADD, full_wave=True, dpp=False)
  ok_o = wave.eq(0) & lane.eq(0)
  st = UOp.group(ch_max[t, c.valid(ok_o)].store(fm), ch_sum[t, c.valid(ok_o)].store(fl), ch_gi[t, c.valid(ok_o)].store(fi))
  return st.end(lane, wave, c, t).sink(arg=KernelInfo(name="dflash_verify_stage1", opts_to_apply=()))

@functools.cache
def verify_stage2(V_tok:int, chunks:int) -> UOp:
  """Reduce per-chunk (max, sum, greedy_idx) -> per-row (row_max, row_sum, greedy_tok)."""
  assert V_tok >= 2 and chunks >= 1
  row_max, row_sum, greedy_tok = _p(0, (V_tok,), dtypes.float32), _p(1, (V_tok,), dtypes.float32), _p(2, (V_tok,), dtypes.int32)
  ch_max, ch_sum, ch_gi = _p(3, (V_tok, chunks), dtypes.float32), _p(4, (V_tok, chunks), dtypes.float32), _p(5, (V_tok, chunks), dtypes.int32)

  t, lane = UOp.range(V_tok, 0, AxisType.GLOBAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  z0, fneg, inf_i = UOp.const(0.0, dtypes.float32), UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32)
  bm, bl = _reg((1,), -math.inf), _reg((1,), 0.0)
  bi = (bi0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)).after(bi0[0].store(inf_i))
  it = UOp.range((chunks + 31) // 32, 1)
  ci_raw = it * 32 + lane
  ok, ci = ci_raw < chunks, ci_raw.minimum(chunks - 1)
  mv, lv, iv = ok.where(ch_max[t, ci].load(), fneg), ok.where(ch_sum[t, ci].load(), z0), ok.where(ch_gi[t, ci].load(), inf_i)
  cm, cl, ci_cur = bm.after(it)[0].load(), bl.after(it)[0].load(), bi.after(it)[0].load()
  tk = ok & ((mv > cm) | (mv.eq(cm) & (iv < ci_cur)))
  nm = ok.where((mv > cm).where(mv, cm), cm)
  nl = ok.where((cm > fneg).where(cl * _fast_exp2((cm - nm) * LOG2E), z0) +
                (mv > fneg).where(lv * _fast_exp2((mv - nm) * LOG2E), z0), cl)
  lp = UOp.group(bm[0].store(nm), bl[0].store(nl), bi[0].store(tk.where(iv, ci_cur))).end(it)
  lm, ll, li = bm.after(lp)[0].load(), bl.after(lp)[0].load(), bi.after(lp)[0].load()
  fm, fi = _warp_argmax(lm, li)
  fl = warp_reduce((lm > fneg).where(ll * _fast_exp2((lm - fm) * LOG2E), z0), Ops.ADD, full_wave=True, dpp=False)
  ok_0 = lane.eq(0)
  st = UOp.group(row_max[t.valid(ok_0)].store(fm), row_sum[t.valid(ok_0)].store(fl), greedy_tok[t.valid(ok_0)].store(fi))
  return st.end(lane, t).sink(arg=KernelInfo(name="dflash_verify_stage2", opts_to_apply=()))

@functools.cache
def verify_sample_part(V_tok:int, vocab_size:int, lg_pv:int, dp_pv:int, chunks:int, *, scale:float, softcap:float,
                       lg_dt:DType, dp_dt:DType) -> UOp:
  """Stochastic residual Gumbel-max sampling stage; early-returns immediately when temp <= 0."""
  assert V_tok >= 2 and 1 <= vocab_size <= min(lg_pv, dp_pv) and chunks >= 1
  n_draft = V_tok - 1
  ch_sv, ch_si = _p(0, (V_tok, chunks), dtypes.float32), _p(1, (V_tok, chunks), dtypes.int32)
  logits = _p(2, (1, V_tok, lg_pv), lg_dt)
  draft_probs = _p(3, (1, n_draft, dp_pv), dp_dt)
  row_max, row_sum = _p(4, (V_tok,), dtypes.float32), _p(5, (V_tok,), dtypes.float32)
  temp, seed, cnt = _p(6, (1,), dtypes.float32), _p(7, (2,), dtypes.uint32), _p(8, (2,), dtypes.uint32)

  waves = 8
  nt = waves * 32
  t, c = UOp.range(V_tok, 0, AxisType.GLOBAL), UOp.range(chunks, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane
  tv = temp[0].load()
  early = _nat("({{ if (({0}) <= 0.0f) return; 0; }})", dtypes.int32, tv, inline=False)
  ch_sv_g, ch_si_g = ch_sv.after(early), ch_si.after(early)
  lg_g, dp_g, rm_g, rs_g = logits.after(early), draft_probs.after(early), row_max.after(early), row_sum.after(early)

  z0, fneg, inf_i = UOp.const(0.0, dtypes.float32), UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32)
  ln2, eps20 = UOp.const(1.0 / LOG2E, dtypes.float32), UOp.const(1e-20, dtypes.float32)
  inv_t = tv.maximum(UOp.const(1e-12, dtypes.float32)).reciprocal()
  rm = rm_g[t].load()
  rs = rs_g[t].load()
  inv_s = (rs > z0).where(rs.reciprocal(), z0)
  sd = (seed[0].load() ^ seed[1].load() ^ cnt[0].load() ^ cnt[1].load()) ^ (t.cast(dtypes.uint32) * UOp.const(0x9e3779b9, dtypes.uint32))
  has_dp = t < n_draft
  t_dp = t.minimum(n_draft - 1)
  n_it = (vocab_size + chunks * nt - 1) // (chunks * nt)

  bsv = _reg((1,), -math.inf, early)
  bsi = (bi0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG).after(early)).after(bi0[0].store(inf_i))
  it = UOp.range(n_it, 3)
  v_raw = (it * chunks + c) * nt + tid
  ok, vs = v_raw < vocab_size, v_raw.minimum(vocab_size - 1)
  val = ok.where(_finalize_logit(lg_g[0, t, vs].load().float(), scale, softcap) * inv_t, fneg)
  tp = (ok & (val > fneg)).where(_fast_exp2((val - rm) * LOG2E) * inv_s, z0)
  dp = has_dp.where(dp_g[0, t_dp, vs].load().float(), z0)
  res = (tp - dp).maximum(z0) + tp * eps20
  sc = ok.where(res.maximum(UOp.const(1e-38, dtypes.float32)).log2() * ln2 + _gumbel_from_u(_pcg_u01(v_raw, sd)), fneg)
  vi = v_raw.cast(dtypes.int32)
  csv, csi = bsv.after(it)[0].load(), bsi.after(it)[0].load()
  tk = ok & ((sc > csv) | (sc.eq(csv) & (vi < csi)))
  lp = UOp.group(bsv[0].store(tk.where(sc, csv)), bsi[0].store(tk.where(vi, csi))).end(it)

  wsv, wsi = _warp_argmax(bsv.after(lp)[0].load(), bsi.after(lp)[0].load())
  lds_v = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  lds_i = UOp.alloc((waves,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  b = UOp.group(lds_v[wave.valid(lane.eq(0))].store(wsv), lds_i[wave.valid(lane.eq(0))].store(wsi)).barrier()
  vr, ir = lds_v.after(b), lds_i.after(b)
  ok_w = lane < waves
  fsv, fsi = _warp_argmax(ok_w.where(vr[lane.minimum(waves - 1)].load(), fneg), ok_w.where(ir[lane.minimum(waves - 1)].load(), inf_i))
  ok_o = wave.eq(0) & lane.eq(0)
  st = UOp.group(ch_sv_g[t, c.valid(ok_o)].store(fsv), ch_si_g[t, c.valid(ok_o)].store(fsi))
  return st.end(lane, wave, c, t).sink(arg=KernelInfo(name="dflash_verify_sample_part", opts_to_apply=()))

@functools.cache
def verify_finalize(V_tok:int, vocab_size:int, lg_pv:int, dp_pv:int, chunks:int, *, scale:float, softcap:float,
                    lg_dt:DType, dp_dt:DType) -> UOp:
  """1-WG finalize of DFlash verify: produces (1, V_tok + 1) int32 = [*output_tokens, n_accepted]."""
  assert 2 <= V_tok <= 32 and 1 <= vocab_size <= min(lg_pv, dp_pv) and chunks >= 1
  n_draft = V_tok - 1
  out = _p(0, (1, V_tok + 1), dtypes.int32)
  tokens = _p(1, (1, V_tok), dtypes.int32)
  logits = _p(2, (1, V_tok, lg_pv), lg_dt)
  draft_probs = _p(3, (1, n_draft, dp_pv), dp_dt)
  row_max, row_sum, greedy_tok = _p(4, (V_tok,), dtypes.float32), _p(5, (V_tok,), dtypes.float32), _p(6, (V_tok,), dtypes.int32)
  ch_sv, ch_si = _p(7, (V_tok, chunks), dtypes.float32), _p(8, (V_tok, chunks), dtypes.int32)
  temp, seed, cnt = _p(9, (1,), dtypes.float32), _p(10, (2,), dtypes.uint32), _p(11, (2,), dtypes.uint32)

  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  z0, fneg, inf_i = UOp.const(0.0, dtypes.float32), UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32)
  tv = temp[0].load()
  use_temp = tv > z0
  inv_t = use_temp.where(tv.maximum(UOp.const(1e-12, dtypes.float32)).reciprocal(), UOp.const(1.0, dtypes.float32))
  sd = (seed[0].load() ^ seed[1].load() ^ cnt[0].load() ^ cnt[1].load()) ^ UOp.const(0x7f4a7c15, dtypes.uint32)

  # Reduce ch_sv/ch_si for each t in 0..V_tok-1 -> sampled_lds[t] (use greedy_tok when !use_temp).
  samp_lds = UOp.alloc((V_tok,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  t_r = UOp.range(V_tok, 0)
  bsv, bsi = _reg((1,), -math.inf, t_r), (bi0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG).after(t_r)).after(bi0[0].store(inf_i))
  it = UOp.range((chunks + 31) // 32, 1)
  ci_raw = it * 32 + lane
  ok, ci = ci_raw < chunks, ci_raw.minimum(chunks - 1)
  sv, si = ok.where(ch_sv[t_r, ci].load(), fneg), ok.where(ch_si[t_r, ci].load(), inf_i)
  csv, csi = bsv.after(it)[0].load(), bsi.after(it)[0].load()
  tk = ok & ((sv > csv) | (sv.eq(csv) & (si < csi)))
  lp = UOp.group(bsv[0].store(tk.where(sv, csv)), bsi[0].store(tk.where(si, csi))).end(it)
  _, fsi = _warp_argmax(bsv.after(lp)[0].load(), bsi.after(lp)[0].load())
  tok_t = use_temp.where(fsi, greedy_tok[t_r].load())
  b_s = samp_lds[t_r.valid(lane.eq(0))].store(tok_t).end(t_r).barrier()
  sr = samp_lds.after(b_s)

  # Lane 0 computes acceptance decisions & prefix count (n_draft <= 31 -> tiny scalar loop).
  acc_lds = UOp.alloc((n_draft,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  in_d = lane < n_draft
  d_i = lane.minimum(n_draft - 1)
  dtok_raw = tokens[0, d_i + 1].load().cast(dtypes.weakint)
  dtok_ok, dtok = (dtok_raw >= 0) & (dtok_raw < vocab_size), dtok_raw.maximum(0).minimum(vocab_size - 1)
  st_i = sr[d_i].load()
  g_acc = st_i.eq(dtok_raw.cast(dtypes.int32))
  lv_d = _finalize_logit(logits[0, d_i, dtok].load().float(), scale, softcap) * inv_t
  rs_d = row_sum[d_i].load()
  tp_d = (dtok_ok & (rs_d > z0)).where(_fast_exp2((lv_d - row_max[d_i].load()) * LOG2E) * rs_d.reciprocal(), z0)
  dp_d = dtok_ok.where(draft_probs[0, d_i, dtok].load().float(), z0)
  u_d = _pcg_u01(d_i, sd)
  s_acc = u_d * dp_d < tp_d
  is_acc = use_temp.where(s_acc, g_acc)
  b_a = acc_lds[d_i.valid(in_d)].store(is_acc.cast(dtypes.int32)).barrier()
  ar = acc_lds.after(b_a)

  # Compute leading accepted count n on lane 0, write outputs.
  cnt_r = (c0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG).after(b_a)).after(c0[0].store(UOp.const(0, dtypes.int32)))
  run_r = (r0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG).after(b_a)).after(r0[0].store(UOp.const(1, dtypes.int32)))
  ki = UOp.range(n_draft, 2)
  ok_k = run_r.after(ki)[0].load() & ar[ki].load()
  c_done = UOp.group(run_r[0].store(ok_k), cnt_r[0].store(cnt_r.after(ki)[0].load() + ok_k)).end(ki)
  n_acc = cnt_r.after(c_done)[0].load()

  out_tok = is_acc.where(dtok_raw.cast(dtypes.int32), st_i)
  st = UOp.group(
    out[0, d_i.valid(in_d)].store(out_tok),
    out[0, UOp.const(n_draft, dtypes.weakint).valid(lane.eq(0))].store(sr[n_draft].load()),
    out[0, UOp.const(V_tok, dtypes.weakint).valid(lane.eq(0))].store(n_acc))
  return st.end(lane).sink(arg=KernelInfo(name="dflash_verify_finalize", opts_to_apply=()))

@functools.cache
def bf16_t16_wmma(N:int, K:int, *, x_dt:DType) -> UOp:
  """RDNA3 zero-LDS BF16 WMMA for T=16 dense projections (conv_proj / selector_hidden)."""
  assert N >= 16 and N % 16 == 0 and K >= 64 and K % 64 == 0
  out, w, x = _p(0, (1, 16, N), dtypes.float32), _p(1, (N, K), dtypes.bfloat16), _p(2, (1, 16, K), x_dt)
  w_u32 = w.flatten().bitcast(dtypes.uint32)
  x_u32 = x.flatten().bitcast(dtypes.uint32) if x_dt == dtypes.bfloat16 else None
  wk = 4
  steps = K // (16 * wk)
  gid = UOp.range(N // 16, 0, AxisType.GLOBAL)
  lane, wave = UOp.range(WARP_SIZE, -1, AxisType.WARP), UOp.range(wk, 2, AxisType.LOCAL)
  col, lg = lane % 16, lane // 16
  acc = UOp.alloc((8,), dtypes.float32, addrspace=AddrSpace.REG)
  acc = acc.after(acc.store(acc.const_like(0.0)))

  s = UOp.range(steps, 10)
  kk = wave + s * wk
  if x_u32 is not None:
    a_off = col * (K // 2) + kk * 8
    a_f = _amd_load(x_u32[a_off], 4).cat(_amd_load(x_u32[a_off + 4], 4)).bitcast(dtypes.bfloat16)
  else:
    a_vs = [_amd_load(x[0, col, kk * 16 + j * 4], 4) for j in range(4)]
    a_f = UOp.stack(*(v[m].cast(dtypes.bfloat16) for v in a_vs for m in range(4)))
  b_off = (gid * 16 + col) * (K // 2) + kk * 8
  b_f = _amd_load(w_u32[b_off], 4).cat(_amd_load(w_u32[b_off + 4], 4)).bitcast(dtypes.bfloat16)
  upd = acc.store(UOp.wmma(a_f, b_f, acc.after(s), *WMMA_ARG)).end(s)

  red = UOp.alloc((wk, 32, 8), dtypes.float32, addrspace=AddrSpace.LOCAL)
  e_s = UOp.range(8, 39, AxisType.UPCAST)
  r_st = red[wave, lane, e_s].store(acc.after(upd)[e_s].load()).end(e_s).barrier()
  red_r = red.after(r_st)
  e_o, k_w = UOp.range(8, 40, AxisType.UPCAST), UOp.range(wk, 41)
  tot = red_r[k_w, lane, e_o].load().reduce(k_w, arg=(Ops.ADD, 0))
  st = out[0, (e_o * 2 + lg).valid(wave.eq(0)), gid * 16 + col].store(tot).end(e_o)
  return st.end(lane, wave, gid).sink(arg=KernelInfo(name="dflash_bf16_t16_wmma", opts_to_apply=()))

@functools.cache
def dyn_conv(D:int, T:int, conv_k:int, conv_g:int, *, side:int, x_dt:DType, dyn_dt:DType, base_dt:DType, out_dt:DType) -> UOp:
  """Fused causal grouped dynamic 1D conv for DFlash2 (side=0 pre-proj, side=1 post-proj)."""
  assert D >= 4 and D % 4 == 0 and conv_g >= 4 and conv_g % 4 == 0 and D % conv_g == 0 and conv_k >= 1 and side in (0, 1) and T >= 1
  ng, n4 = D // conv_g, D // 4
  out = _p(0, (1, T, D), out_dt)
  x = _p(1, (1, T, D), x_dt)
  dyn = _p(2, (1, T, 2 * conv_k * ng), dyn_dt)
  base = _p(3, (2, conv_k, D), base_dt)

  tok, blk = UOp.range(T, 0, AxisType.GLOBAL), UOp.range((n4 + 255) // 256, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(8, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  i4 = blk * 256 + wave * 32 + lane
  ok, d0 = i4 < n4, i4.minimum(n4 - 1) * 4
  g = d0 // conv_g
  z0 = UOp.const(0.0, dtypes.float32)
  acc = [z0, z0, z0, z0]
  for t_i in range(min(conv_k, T)):
    has_src = tok >= t_i
    src_t = (tok - t_i).maximum(0)
    c_v = dyn[0, tok, (side * conv_k + t_i) * ng + g].load().float()
    bv = _amd_load(base[side, t_i, d0], 4)
    xv = _amd_load(x[0, src_t, d0], 4)
    for j in range(4): acc[j] = acc[j] + has_src.where((c_v + bv[j].float()) * xv[j].float(), z0)
  st = UOp.group(*(out[0, tok, (d0 + j).valid(ok)].store(acc[j].cast(out_dt)) for j in range(4)))
  return st.end(lane, wave, blk, tok).sink(arg=KernelInfo(name="dflash_dyn_conv", opts_to_apply=()))

def _block_topk(vals:UOp, idxs:UOp, ld_done:UOp, epl:int, K_sel:int, waves:int, wave:UOp, lane:UOp, rid:int,
                store_fn) -> UOp:
  fneg, inf_i = UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32)
  lds_v = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  lds_i = UOp.alloc((waves,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  k = UOp.range(K_sel, rid)
  bv = _reg((1,), -math.inf, ld_done, k)
  bi = (bi0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG).after(ld_done, k)).after(bi0[0].store(inf_i))
  j1 = UOp.range(epl, rid + 1)
  vj, ij = vals.after(ld_done, k)[j1].load(), idxs.after(ld_done, k)[j1].load()
  cv, ci = bv.after(j1)[0].load(), bi.after(j1)[0].load()
  tk = (vj > cv) | (vj.eq(cv) & (ij < ci))
  p1 = UOp.group(bv[0].store(tk.where(vj, cv)), bi[0].store(tk.where(ij, ci))).end(j1)
  wv, wi = _warp_argmax(bv.after(p1)[0].load(), bi.after(p1)[0].load())
  b1 = UOp.group(lds_v.after(k)[wave.valid(lane.eq(0))].store(wv), lds_i.after(k)[wave.valid(lane.eq(0))].store(wi)).barrier()
  vr, ir = lds_v.after(b1), lds_i.after(b1)
  ok_w = lane < waves
  fv, fi = _warp_argmax(ok_w.where(vr[lane.minimum(waves - 1)].load(), fneg), ok_w.where(ir[lane.minimum(waves - 1)].load(), inf_i))
  j2 = UOp.range(epl, rid + 2)
  ij2 = idxs.after(ld_done, k)[j2].load()
  hit = ij2.eq(fi)
  mask_op = UOp.group(
    vals.after(b1)[j2].store(hit.where(fneg, vals.after(ld_done, k)[j2].load())),
    idxs.after(b1)[j2].store(hit.where(inf_i, ij2))).end(j2)
  return UOp.group(*store_fn(k, fv, fi, wave.eq(0) & lane.eq(0)), mask_op).barrier().end(k)

@functools.cache
def topk_small_s1(V_tok:int, V:int, PV:int, K_sel:int, chunks:int, *, lg_rows:int, lg_off:int, lg_dt:DType) -> UOp:
  """Stage 1 exact top-K (K_sel<=32): 1-pass load into registers, K_sel block-argmax rounds."""
  assert V_tok >= 1 and 1 <= V <= PV and 1 <= K_sel <= 32 and chunks >= 1 and 0 <= lg_off and lg_off + V_tok <= lg_rows
  waves, nt = 8, 256
  epl = (V + chunks * nt - 1) // (chunks * nt)
  assert 1 <= epl <= 16, f"topk_small_s1 epl={epl} > 16 for V={V}, chunks={chunks}"
  out_v, out_i = _p(0, (V_tok, chunks, K_sel), dtypes.float32), _p(1, (V_tok, chunks, K_sel), dtypes.int32)
  logits = _p(2, (1, lg_rows, PV), lg_dt)

  t, c = UOp.range(V_tok, 0, AxisType.GLOBAL), UOp.range(chunks, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane
  fneg, inf_i = UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32)

  vals, idxs = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG), UOp.alloc((epl,), dtypes.int32, addrspace=AddrSpace.REG)
  it_ld = UOp.range(epl, 3)
  v_raw = (it_ld * chunks + c) * nt + tid
  ok = v_raw < V
  lv = logits[0, lg_off + t, v_raw.minimum(V - 1)].load().float()
  valid_lv = ok & (lv > fneg)
  ld_done = UOp.group(vals[it_ld].store(valid_lv.where(lv, fneg)), idxs[it_ld].store(valid_lv.where(v_raw.cast(dtypes.int32), inf_i))).end(it_ld)
  st_k = _block_topk(vals, idxs, ld_done, epl, K_sel, waves, wave, lane, 4,
                     lambda k, fv, fi, ok_o: (out_v[t, c, k.valid(ok_o)].store(fv), out_i[t, c, k.valid(ok_o)].store(fi)))
  return st_k.end(lane, wave, c, t).sink(arg=KernelInfo(name="dflash_topk_small_s1", opts_to_apply=()))

@functools.cache
def topk_small_s2(V_tok:int, K_sel:int, chunks:int) -> UOp:
  """Stage 2 exact top-K reduce: (V_tok, chunks, K_sel) -> cand (1, V_tok, K_sel) i32 + unary (1, V_tok, K_sel) f32."""
  assert V_tok >= 1 and 1 <= K_sel <= 32 and chunks >= 1
  waves, nt, n_in = 8, 256, chunks * K_sel
  epl = (n_in + nt - 1) // nt
  assert 1 <= epl <= 16
  cand, unary = _p(0, (1, V_tok, K_sel), dtypes.int32), _p(1, (1, V_tok, K_sel), dtypes.float32)
  in_v, in_i = _p(2, (V_tok, chunks, K_sel), dtypes.float32), _p(3, (V_tok, chunks, K_sel), dtypes.int32)

  t = UOp.range(V_tok, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane
  fneg, inf_i = UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32)

  vals, idxs = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG), UOp.alloc((epl,), dtypes.int32, addrspace=AddrSpace.REG)
  it_ld = UOp.range(epl, 2)
  pos = it_ld * nt + tid
  ok, ps = pos < n_in, pos.minimum(n_in - 1)
  ci_p, ki_p = ps // K_sel, ps % K_sel
  ld_done = UOp.group(vals[it_ld].store(ok.where(in_v[t, ci_p, ki_p].load(), fneg)),
                      idxs[it_ld].store(ok.where(in_i[t, ci_p, ki_p].load(), inf_i))).end(it_ld)
  st_k = _block_topk(vals, idxs, ld_done, epl, K_sel, waves, wave, lane, 3,
                     lambda k, fv, fi, ok_o: (cand[0, t, k.valid(ok_o)].store(fi), unary[0, t, k.valid(ok_o)].store(fv)))
  return st_k.end(lane, wave, t).sink(arg=KernelInfo(name="dflash_topk_small_s2", opts_to_apply=()))

@functools.cache
def dflash2_selector(n_draft:int, V:int, K_sel:int, R:int, *, gate_rows:int, gate_off:int,
                     gate_dt:DType, pred_dt:DType, succ_dt:DType) -> UOp:
  """1-WG fused autoregressive DFlash2 selector loop for all n_draft positions."""
  assert n_draft >= 1 and V >= 1 and 1 <= K_sel <= 32 and R >= 4 and R % 4 == 0 and R <= 2048
  assert 0 <= gate_off and gate_off + n_draft <= gate_rows
  drafts_out = _p(0, (1, n_draft + 1), dtypes.int32)
  sel_probs = _p(1, (1, n_draft, K_sel), dtypes.float32)
  unary = _p(2, (1, n_draft, K_sel), dtypes.float32)
  cand = _p(3, (1, n_draft, K_sel), dtypes.int32)
  gate = _p(4, (1, gate_rows, R), gate_dt)
  pred = _p(5, (V, R), pred_dt)
  succ = _p(6, (V, R), succ_dt)
  temp = _p(7, (1,), dtypes.float32)
  seed, cnt = _p(8, (2,), dtypes.uint32), _p(9, (2,), dtypes.uint32)
  anchor_id = _unbind(_sv(10, "anchor_id")).cast(dtypes.int32)

  waves = 8
  nt = waves * 32
  wave, lane = UOp.range(waves, 0, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane
  sub_c, sub_l = tid // 16, tid % 16
  z0, fneg = UOp.const(0.0, dtypes.float32), UOp.const(-math.inf, dtypes.float32)
  tv = temp[0].load()
  use_temp = tv > z0
  inv_t = use_temp.where(tv.maximum(UOp.const(1e-12, dtypes.float32)).reciprocal(), UOp.const(1.0, dtypes.float32))
  sd_base = seed[0].load() ^ seed[1].load() ^ cnt[0].load() ^ cnt[1].load()

  cur_tok = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  cond_lds = UOp.alloc((R,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  score_lds = UOp.alloc((K_sel,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  cand_lds = UOp.alloc((K_sel,), dtypes.int32, addrspace=AddrSpace.LOCAL)

  b0 = UOp.group(
    cur_tok[UOp.const(0, dtypes.weakint).valid(tid.eq(0))].store(anchor_id),
    drafts_out[0, UOp.const(0, dtypes.weakint).valid(tid.eq(0))].store(anchor_id)).barrier()

  i = UOp.range(n_draft, 1)
  pt_raw = cur_tok.after(b0, i)[0].load().cast(dtypes.weakint)
  pt_ok, pt = (pt_raw >= 0) & (pt_raw < V), pt_raw.maximum(0).minimum(V - 1)
  r_it = UOp.range((R + nt - 1) // nt, 2)
  r_raw = r_it * nt + tid
  r_ok, rs = r_raw < R, r_raw.minimum(R - 1)
  c_val = pt_ok.where(pred[pt, rs].load().float(), z0) * gate[0, gate_off + i, rs].load().float()
  st_cond = cond_lds.after(b0, i)[rs.valid(r_ok)].store(c_val).end(r_it)
  st_cand = cand_lds.after(b0, i)[tid.minimum(K_sel - 1).valid(tid < K_sel)].store(cand[0, i, tid.minimum(K_sel - 1)].load())
  b1 = UOp.group(st_cond, st_cand).barrier()
  cond_r, cand_r = cond_lds.after(b1), cand_lds.after(b1)

  # 16 lanes per candidate -> up to 16 candidates in parallel!
  c_it = UOp.range((K_sel + 15) // 16, 3)
  c_raw = c_it * 16 + sub_c
  c_ok, cs = c_raw < K_sel, c_raw.minimum(K_sel - 1)
  cid_raw = cand_r[cs].load().cast(dtypes.weakint)
  cid_ok, cid = c_ok & (cid_raw >= 0) & (cid_raw < V), cid_raw.maximum(0).minimum(V - 1)
  dot, dr = _reg((1,), 0.0, b1, c_it), UOp.range((R + 15) // 16, 4)
  rr_raw = dr * 16 + sub_l
  rr_ok, rrs = rr_raw < R, rr_raw.minimum(R - 1)
  dv_step = (cid_ok & rr_ok).where(succ[cid, rrs].load().float() * cond_r[rrs].load(), z0)
  d_done = dot[0].store(dot.after(dr)[0].load() + dv_step).end(dr)
  dv = dot.after(d_done)[0].load()
  for m in (8, 4, 2, 1): dv = dv + _lane_xor(dv, m, dpp=False)
  sc_val = (unary[0, i, cs].load() + dv) * inv_t
  b2 = score_lds.after(b1)[cs.valid(c_ok & sub_l.eq(0))].store(sc_val).end(c_it).barrier()
  sc_r = score_lds.after(b2)

  # Wave 0 computes argmax/Gumbel sample + softmax over K_sel candidates.
  in_k, ks = lane < K_sel, lane.minimum(K_sel - 1)
  sc_k = in_k.where(sc_r[ks].load(), fneg)
  mx = warp_reduce(sc_k, Ops.MAX, full_wave=True, dpp=False)
  ok_k = in_k & (sc_k > fneg)
  sc_s = ok_k.where(sc_k - mx, fneg)
  sd_i = sd_base ^ (i.cast(dtypes.uint32) * UOp.const(0x9e3779b9, dtypes.uint32))
  sv_k = ok_k.where(use_temp.where(sc_s + _gumbel_from_u(_pcg_u01(lane, sd_i)), sc_k), fneg)
  _, best_c = _warp_argmax(sv_k, lane.cast(dtypes.int32))
  ex = ok_k.where(_fast_exp2(sc_s * LOG2E), z0)
  sm = warp_reduce(ex, Ops.ADD, full_wave=True, dpp=False)
  pr = (sm > z0).where(ex * sm.reciprocal(), z0)
  picked = cand_r[best_c.cast(dtypes.weakint).maximum(0).minimum(K_sel - 1)].load()
  ok_w0 = wave.eq(0)
  ok_l0 = ok_w0 & lane.eq(0)
  st_i = UOp.group(
    sel_probs[0, i, ks.valid(ok_w0 & in_k)].store(pr),
    drafts_out[0, (i + 1).valid(ok_l0)].store(picked),
    cur_tok[UOp.const(0, dtypes.weakint).valid(ok_l0)].store(picked)).barrier().end(i)
  return st_i.end(lane, wave).sink(arg=KernelInfo(name="dflash2_selector", opts_to_apply=()))

@functools.cache
def dflash2_scatter_probs(n_draft:int, PV:int, K_sel:int) -> UOp:
  """Scatter sparse top-K selector probs into dense (1, n_draft, PV); early-returns on greedy (temp <= 0)."""
  assert n_draft >= 1 and PV >= 1 and 1 <= K_sel <= 32
  probs = _p(0, (1, n_draft, PV), dtypes.float32)
  cand = _p(1, (1, n_draft, K_sel), dtypes.int32)
  sel_probs = _p(2, (1, n_draft, K_sel), dtypes.float32)
  temp = _p(3, (1,), dtypes.float32)

  k = UOp.range(n_draft, 0, AxisType.GLOBAL)
  waves = 8
  nt = waves * 32
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane
  early = _nat("({{ if (({0}) <= 0.0f) return; 0; }})", dtypes.int32, temp[0].load(), inline=False)
  probs_g, cand_g, sp_g = probs.after(early), cand.after(early), sel_probs.after(early)
  z0 = UOp.const(0.0, dtypes.float32)

  it = UOp.range((PV + nt - 1) // nt, 2)
  v_raw = it * nt + tid
  z_done = probs_g[0, k, v_raw.minimum(PV - 1).valid(v_raw < PV)].store(z0).end(it).barrier()
  c_ok_t = tid < K_sel
  ts = tid.minimum(K_sel - 1)
  c_raw = cand_g[0, k, ts].load().cast(dtypes.weakint)
  c_ok = c_ok_t & (c_raw >= 0) & (c_raw < PV)
  st = probs_g.after(z_done)[0, k, c_raw.maximum(0).minimum(PV - 1).valid(c_ok)].store(sp_g[0, k, ts].load())
  return st.end(lane, wave, k).sink(arg=KernelInfo(name="dflash2_scatter_probs", opts_to_apply=()))
