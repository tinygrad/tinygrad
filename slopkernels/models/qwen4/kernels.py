from __future__ import annotations
import functools, math
from tinygrad import UOp
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, ParamArg
from slopkernels.models.kernels import _GRID_LEN, _block_sum, _dequant_group, _p, _v, _vtok
from slopkernels.src.amd import (LOG2E, WARP_SIZE, WMMA_ARG, _H2T, _amd_byte_perm, _amd_load, _cvt_pk_f16, _ds_bpermute,
                                 _fast_exp2, _fast_fmax, _fast_log2, _lane_xor, _nat, _r3_unpack_p, _reg, _tree_fmax, _unbind,
                                 warp_reduce)
from slopkernels.src.amd_gguf import IQ3_XXS, _half, _ld_ua, _load_grid_lds

def _vs(slot:int, name:str) -> UOp:
  return UOp.variable(name, -(1 << 20), 1 << 20).replace(arg=ParamArg(slot, dtypes.weakint, (-(1 << 20), 1 << 20), name, AddrSpace.ALU, None))

def _warp_sum_safe(v:UOp) -> UOp:
  v = warp_reduce(v, masks=(8, 4, 2, 1), dpp=True)
  return v + _lane_xor(v, 16, dpp=False)

def _fdot2(a:UOp, b:UOp, c:UOp) -> UOp:
  # Cast operands to rvalue unsigned int so Clang never miscompiles __builtin_bit_cast on vectorized ext_vector_type elements (.y/.z/.w).
  code = f"__builtin_amdgcn_fdot2(__builtin_bit_cast({_H2T}, (unsigned int)({{0}})), __builtin_bit_cast({_H2T}, (unsigned int)({{1}})), {{2}}, false)"
  return _nat(code, dtypes.float32, a, b, c)

@functools.cache
def embd_shard(dim:int, T_pad:int, qt:int, raw_bytes:int, v_loc:int, ndev:int, vocab_size:int) -> UOp:
  assert dim % 32 == 0, f"embd_shard requires dim % 32 == 0, got {dim}"
  x_out = _p(0, (1, T_pad, dim), dtypes.float32)
  raw, grid, tokens = _p(1, (raw_bytes,), dtypes.uint8), _p(2, (_GRID_LEN.get(qt, 1),), dtypes.uint32), _p(3, (1, T_pad), dtypes.int32)
  vtok, groups = _vtok(T_pad, 4), dim // 32
  waves = min(8, max(1, (groups + 31) // 32))
  threads, steps = waves * 32, (groups + waves * 32 - 1) // (waves * 32)
  tok = UOp.range(T_pad, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane
  tok_raw = tokens[0, tok].load().cast(dtypes.weakint)
  loc = tok_raw - UOp.range(ndev, 10, AxisType.DEVICE) * v_loc if ndev > 1 else tok_raw
  in_sh, loc_s = (tok < vtok) & (tok_raw >= 0) & (tok_raw < vocab_size) & (loc >= 0) & (loc < v_loc), loc.maximum(0).minimum(v_loc - 1)
  grid_use = _load_grid_lds(grid, qt, tid, threads) if qt == IQ3_XXS else grid
  z = UOp.const(0.0, dtypes.float32)

  s1 = UOp.range(steps, 5)
  grp_raw = tid + s1 * threads
  ok_g, grp = grp_raw < groups, grp_raw.minimum(groups - 1)
  r_ok = UOp.range(ok_g.cast(dtypes.weakint), 6)
  p1 = _dequant_group(
    raw, grid_use, qt, loc_s, grp, dim, lane, (s1, r_ok),
    lambda jd, stride, vs: UOp.group(
      *(x_out[0, tok, grp * 32 + jd * stride + k].store(in_sh.where(vs[k], z)) for k in range(stride))))
  return p1.end(lane, wave, tok).sink(arg=KernelInfo(name="qwen4_embd_shard", opts_to_apply=()))

@functools.cache
def hc_res_norm(C:int, D:int, T_pad:int, R:int=0, di_w:int=0, *, mode:int, eps:float,
                x_dt:DType, w_dt:DType, xn_dt:DType, sub_dt:DType=dtypes.float32, di_dt:DType=dtypes.float32) -> UOp:
  assert D % 4 == 0, f"hc_res_norm requires D % 4 == 0, got {D}"
  write_xs, inj_off = mode != 0, 0 if di_w == C else R
  s0 = 2 if write_xs else 1
  xs_out = _p(0, (1, T_pad, C, D), dtypes.float32) if write_xs else None
  xn_out = _p(1 if write_xs else 0, (1, T_pad, C * D), xn_dt)
  x_in = _p(s0, (1, T_pad, D) if mode == 2 else (1, T_pad, C, D), x_dt)
  sub_out: UOp|None = _p(s0 + 1, (1, T_pad, D), sub_dt) if mode == 1 else None
  di: UOp|None = _p(s0 + 2, (1, T_pad, di_w), di_dt) if mode == 1 else None
  w_norm = _p(s0 + (3 if mode == 1 else 1), (C * D,), w_dt)
  vtok = _vtok(T_pad, s0 + (4 if mode == 1 else 2))
  n4 = D // 4
  waves = min(8, max(1, (n4 + 31) // 32))
  threads, steps = waves * 32, (n4 + waves * 32 - 1) // (waves * 32)
  tok, c = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(C, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, is_v, z, one = wave * 32 + lane, tok < vtok, UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)
  lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  buf = UOp.alloc((steps, 4), dtypes.float32, addrspace=AddrSpace.REG)
  inj = ((one + _fast_exp2(-(di[0, tok, inj_off + c].load().float() * UOp.const(1.0 / C, dtypes.float32)) * LOG2E)).reciprocal() * 2.0
         if di is not None else z)

  ss, s1 = _reg((1,), 0.0), UOp.range(steps, 3)
  ok1, d1 = (i1 := tid + s1 * threads) < n4, i1.minimum(n4 - 1) * 4
  xv1 = _amd_load(x_in[0, tok, d1] if mode == 2 else x_in[0, tok, c, d1], 4)
  if sub_out is not None:
    sv1 = _amd_load(sub_out[0, tok, d1], 4)
    xn = [is_v.where(xv1[j].float() + sv1[j].float() * inj, z) for j in range(4)]
  else:
    xn = [is_v.where(xv1[j].float(), z) for j in range(4)]
  p1_ops = [*(buf[s1, j].store(xn[j]) for j in range(4)),
            ss[0].store(ss.after(s1)[0].load() + ok1.where(xn[0]*xn[0] + xn[1]*xn[1] + xn[2]*xn[2] + xn[3]*xn[3], z))]
  if xs_out is not None: p1_ops = [*(xs_out[0, tok, c, (d1 + j).valid(ok1)].store(xn[j]) for j in range(4)), *p1_ops]
  p1 = UOp.group(*p1_ops).end(s1)
  tot, dep1 = _block_sum(ss.after(p1)[0].load(), wave, lane, waves, lds, 4, p1)
  inv = (tot * UOp.const(1.0 / D, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()

  buf1, s2 = buf.after(*dep1), UOp.range(steps, 5)
  ok2, d2 = (i2 := tid + s2 * threads) < n4, i2.minimum(n4 - 1) * 4
  wn2 = _amd_load(w_norm[c * D + d2], 4)
  p2 = UOp.group(*(xn_out[0, tok, (c * D + d2 + j).valid(ok2)].store(
    is_v.where(buf1[s2, j].load() * inv * wn2[j].float(), z).cast(xn_dt)) for j in range(4))).end(s2)
  return (UOp.group(p1, p2) if write_xs else p2).end(lane, wave, c, tok).sink(arg=KernelInfo(name="qwen4_hc_res_norm", opts_to_apply=()))

@functools.cache
def hc_down_silu(R:int, C:int, T_pad:int, di_w:int, *, di_dt:DType, out_dt:DType) -> UOp:
  assert R % 4 == 0, f"hc_down_silu requires R % 4 == 0, got {R}"
  out, di = _p(0, (1, T_pad, R), out_dt), _p(1, (1, T_pad, di_w), di_dt)
  vtok, n4 = _vtok(T_pad, 2), R // 4
  waves = min(2, max(1, (n4 + 31) // 32))
  threads = waves * 32
  tok, blk = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range((n4 + threads - 1) // threads, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  i4, is_v = blk * threads + wave * 32 + lane, tok < vtok
  ok, d0 = i4 < n4, i4.minimum(n4 - 1) * 4
  dv = _amd_load(di[0, tok, d0], 4)
  inv_c, one, z = UOp.const(1.0 / C, dtypes.float32), UOp.const(1.0, dtypes.float32), UOp.const(0.0, dtypes.float32)
  st = UOp.group(*(out[0, tok, (d0 + j).valid(ok)].store(
    is_v.where((v := dv[j].float() * inv_c) * (one + _fast_exp2(-v * LOG2E)).reciprocal(), z).cast(out_dt)) for j in range(4)))
  return st.end(lane, wave, blk, tok).sink(arg=KernelInfo(name="qwen4_hc_down_silu", opts_to_apply=()))

@functools.cache
def hc_up_mix(C:int, D:int, T_pad:int, *, up_dt:DType, xn_dt:DType, out_dt:DType) -> UOp:
  assert D % 4 == 0, f"hc_up_mix requires D % 4 == 0, got {D}"
  out = _p(0, (1, T_pad, D), out_dt)
  up, xn = _p(1, (1, T_pad, C * D), up_dt), _p(2, (1, T_pad, C * D), xn_dt)
  vtok, n4 = _vtok(T_pad, 3), D // 4
  waves = min(4, max(1, (n4 + 31) // 32))
  threads = waves * 32
  tok, blk = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range((n4 + threads - 1) // threads, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  i4, is_v = blk * threads + wave * 32 + lane, tok < vtok
  ok, d0 = i4 < n4, i4.minimum(n4 - 1) * 4
  inv_c, one, z = UOp.const(1.0 / C, dtypes.float32), UOp.const(1.0, dtypes.float32), UOp.const(0.0, dtypes.float32)
  acc, ci = _reg((4,), 0.0), UOp.range(C, 3)
  uv, xv = _amd_load(up[0, tok, ci * D + d0], 4), _amd_load(xn[0, tok, ci * D + d0], 4)
  upd = UOp.group(*(acc[j].store(acc.after(ci)[j].load() + is_v.where(
    xv[j].float() * (one + _fast_exp2(-uv[j].float() * LOG2E)).reciprocal(), z)) for j in range(4))).end(ci)
  ar = acc.after(upd)
  st = UOp.group(*(out[0, tok, (d0 + j).valid(ok)].store(is_v.where(ar[j].load() * inv_c, z).cast(out_dt)) for j in range(4)))
  return st.end(lane, wave, blk, tok).sink(arg=KernelInfo(name="qwen4_hc_up_mix", opts_to_apply=()))

@functools.cache
def hc_up_mix_q8(C:int, D:int, R:int, di_w:int, raw_bytes:int, *, di_dt:DType, xn_dt:DType) -> UOp:
  assert R >= 32 and R % 32 == 0 and D % 4 == 0, f"hc_up_mix_q8 requires R%32==0 and D%4==0, got R={R} D={D}"
  out, raw = _p(0, (1, 1, D), dtypes.float32), _p(1, (raw_bytes,), dtypes.uint8)
  di, xn = _p(2, (1, 1, di_w), di_dt), _p(3, (1, 1, C * D), xn_dt)
  n_grp = R // 32
  waves, k_lanes = (8 if D >= 512 else 4), 1 << min(5, n_grp.bit_length() - 1)
  c_slots = 32 // k_lanes
  wg = UOp.range((D + waves - 1) // waves, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  z0, one, inv_c = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32), UOp.const(1.0 / C, dtypes.float32)
  ds_h2 = UOp.alloc((n_grp, 17), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  ds_sum = UOp.alloc((max(n_grp, 2),), dtypes.float32, addrspace=AddrSpace.LOCAL)
  gs = UOp.range((n_grp + waves - 1) // waves, 2)
  g_ld = gs * waves + wave
  g_ok_ld, g_s = g_ld < n_grp, g_ld.minimum(n_grp - 1)
  v_di = di[0, 0, g_s * 32 + lane].load().float() * inv_c
  ds_v = v_di * (one + _fast_exp2(-v_di * LOG2E)).reciprocal()
  ds_p = _cvt_pk_f16(ds_v, _lane_xor(ds_v, 1, dpp=True), inline=False)
  ds_h = ds_p.reshape((1,)).bitcast(dtypes.half)
  ds_s = warp_reduce((lane & 1).eq(0).where(ds_h[0].float() + ds_h[1].float(), z0), full_wave=True, dpp=True)
  b_ds = UOp.group(
    ds_h2[g_s, (lane // 2).valid(g_ok_ld & (lane & 1).eq(0))].store(ds_p),
    ds_sum[g_s.valid(g_ok_ld & lane.eq(0))].store(ds_s)).end(gs).barrier()

  ds_h2_r, ds_sum_r, raw16 = ds_h2.after(b_ds), ds_sum.after(b_ds), raw.bitcast(dtypes.uint16)
  c8080, c6464 = UOp.const(0x80808080, dtypes.uint32), UOp.const(0x64646464, dtypes.uint32)
  sel01, sel23 = UOp.const(0x05010400, dtypes.uint32), UOp.const(0x07030602, dtypes.uint32)
  c_sub, g_sub = lane // k_lanes, lane % k_lanes
  d = wg * waves + wave
  h_acc, ci = _reg((1,), 0.0, b_ds), UOp.range((C + c_slots - 1) // c_slots, 3)
  c_idx = ci * c_slots + c_sub
  c_ok, c_s, d_s = (c_idx < C) & (d < D), c_idx.minimum(C - 1), d.minimum(D - 1)
  up_acc, gi = _reg((1,), 0.0, b_ds, ci), UOp.range((n_grp + k_lanes - 1) // k_lanes, 4)
  g_idx = gi * k_lanes + g_sub
  g_ok, g_i = g_idx < n_grp, g_idx.minimum(n_grp - 1)
  base = ((c_s * D + d_s) * n_grp + g_i) * 17
  ws = _ld_ua(raw16[base + 1], 4, stream=True) + _ld_ua(raw16[base + 9], 4, stream=True)
  sc = _half(raw16[base].load())
  dot_g = z0
  for j in range(8):
    wu = ws[j] ^ c8080
    dot_g = _fdot2(_amd_byte_perm(c6464, wu, sel01), ds_h2_r[g_i, j * 2].load(), dot_g)
    dot_g = _fdot2(_amd_byte_perm(c6464, wu, sel23), ds_h2_r[g_i, j * 2 + 1].load(), dot_g)
  up_d = up_acc[0].store(up_acc.after(gi)[0].load() + g_ok.where((dot_g - UOp.const(1152.0, dtypes.float32) * ds_sum_r[g_i].load()) * sc, z0)).end(gi)
  up_v = up_acc.after(up_d)[0].load()
  for m in (16, 8, 4, 2, 1):
    if k_lanes > m: up_v = up_v + _lane_xor(up_v, m, dpp=True)
  sig_xn = (c_ok & g_sub.eq(0)).where(xn[0, 0, c_s * D + d_s].load().float() * (one + _fast_exp2(-up_v * LOG2E)).reciprocal(), z0)
  h_d = h_acc[0].store(h_acc.after(ci)[0].load() + sig_xn).end(ci)
  hv = h_acc.after(h_d)[0].load()
  for m in (16, 8, 4, 2, 1):
    if k_lanes <= m: hv = hv + _lane_xor(hv, m, dpp=True)
  return out[0, 0, d_s.valid((d < D) & lane.eq(0))].store(hv * inv_c).end(lane, wave, wg).sink(
    arg=KernelInfo(name="qwen4_hc_up_mix_q8", opts_to_apply=()))

@functools.cache
def hc_moe_res_norm(K:int, C:int, D:int, R:int, T_pad:int, di_w:int, *, last_only:bool, eps:float,
                    x_dt:DType, xd_dt:DType, prob_dt:DType|None, sh_dt:DType, h_dt:DType, wsg_dt:DType,
                    di_dt:DType, wn_dt:DType, xn_dt:DType) -> UOp:
  assert D % 4 == 0, f"hc_moe_res_norm requires D % 4 == 0, got {D}"
  s0, inj_off = (1 if last_only else 2), (0 if di_w == C else R)
  xs_out = None if last_only else _p(0, (1, T_pad, C, D), dtypes.float32)
  xn_out = _p(0 if last_only else 1, (1, 1 if last_only else T_pad, C * D), xn_dt)
  x_in, x_down = _p(s0, (1, T_pad, C, D), x_dt), _p(s0 + 1, (1, T_pad, K, D), xd_dt)
  probs = _p(s0 + 2, (1, T_pad, K), prob_dt) if prob_dt is not None else None
  p0 = s0 + (3 if probs is not None else 2)
  shexp, h, w_sg = _p(p0, (1, T_pad, D), sh_dt), _p(p0 + 1, (1, T_pad, D), h_dt), _p(p0 + 2, (D,), wsg_dt)
  di, w_norm = _p(p0 + 3, (1, T_pad, di_w), di_dt), _p(p0 + 4, (C * D,), wn_dt)
  vtok = _vtok(T_pad, p0 + 5)
  n4 = D // 4
  waves = min(8, max(1, (n4 + 31) // 32))
  threads, steps = waves * 32, (n4 + waves * 32 - 1) // (waves * 32)
  par_c = (T_pad <= 8) or last_only
  c_loop = 1 if par_c else C
  if last_only: tok_i, tok, h_row, is_v = UOp.range(1, 0, AxisType.GLOBAL), vtok - 1, UOp.const(0, dtypes.weakint), UOp.const(True, dtypes.bool)
  else:
    tok_i = tok = h_row = UOp.range(T_pad, 0, AxisType.GLOBAL)
    is_v = tok < vtok
  c_wg = UOp.range(C if par_c else 1, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, z, one = wave * 32 + lane, UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)
  # Separate lds0 and lds eliminate any barrier reuse hazard across the two reductions.
  lds0 = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  lds = UOp.alloc((c_loop, waves), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  ff_buf = UOp.alloc((steps, 4), dtypes.float32, addrspace=AddrSpace.REG)
  buf = UOp.alloc((c_loop, steps, 4), dtypes.float32, addrspace=AddrSpace.REG)

  ss0, s0_r = _reg((1,), 0.0), UOp.range(steps, 3)
  ok0, d0 = (i0 := tid + s0_r * threads) < n4, i0.minimum(n4 - 1) * 4
  hv0, wv0 = _amd_load(h[0, tok, d0], 4), _amd_load(w_sg[d0], 4)
  p0 = ss0[0].store(ss0.after(s0_r)[0].load() + (ok0 & is_v).where(
    hv0[0].float()*wv0[0].float() + hv0[1].float()*wv0[1].float() +
    hv0[2].float()*wv0[2].float() + hv0[3].float()*wv0[3].float(), z)).end(s0_r)
  tot0, dep0 = _block_sum(ss0.after(p0)[0].load(), wave, lane, waves, lds0, 4, p0)
  sg = (one + _fast_exp2(-tot0 * LOG2E)).reciprocal()

  sf = UOp.range(steps, 5)
  df = (tid + sf * threads).minimum(n4 - 1) * 4
  shv = _amd_load(shexp[0, tok, df], 4)
  f_init = UOp.group(*(ff_buf.after(*dep0)[sf, j].store(is_v.where(shv[j].float() * sg, z)) for j in range(4)))
  ki = UOp.range(K, 6)
  pk, xd = (probs[0, tok, ki].load().float() if probs is not None else one), _amd_load(x_down[0, tok, ki, df], 4)
  f_done = UOp.group(*(ff_buf[sf, j].store(is_v.where(ff_buf.after(f_init, ki)[sf, j].load() + xd[j].float() * pk, z))
                       for j in range(4))).end(ki, sf)
  ff_r = ff_buf.after(f_done)

  ci1 = UOp.range(c_loop, 7)
  c1 = c_wg if par_c else ci1
  inj = (one + _fast_exp2(-(di[0, tok, inj_off + c1].load().float() * UOp.const(1.0 / C, dtypes.float32)) * LOG2E)).reciprocal() * 2.0
  ss, s1 = _reg((1,), 0.0, f_done, ci1), UOp.range(steps, 8)
  ok1, d1 = (i1 := tid + s1 * threads) < n4, i1.minimum(n4 - 1) * 4
  xv1 = _amd_load(x_in[0, tok, c1, d1], 4)
  xn = [is_v.where(xv1[j].float() + ff_r[s1, j].load() * inj, z) for j in range(4)]
  p1_ops = [*(buf.after(f_done)[ci1, s1, j].store(xn[j]) for j in range(4)),
            ss[0].store(ss.after(s1)[0].load() + ok1.where(xn[0]*xn[0] + xn[1]*xn[1] + xn[2]*xn[2] + xn[3]*xn[3], z))]
  if xs_out is not None: p1_ops = [*(xs_out[0, tok_i, c1, (d1 + j).valid(ok1)].store(xn[j]) for j in range(4)), *p1_ops]
  p1_s = UOp.group(*p1_ops).end(s1)
  wsum1 = warp_reduce(ss.after(p1_s)[0].load(), full_wave=True, dpp=True)
  if lds is not None:
    b1 = lds[ci1, wave.valid(lane.eq(0))].store(wsum1).end(ci1).barrier()
    lds_r, buf_r, ci2 = lds.after(b1), buf.after(b1), UOp.range(c_loop, 9)
    c2, wi = (c_wg if par_c else ci2), UOp.range(waves, 10)
    tot1 = lds_r[ci2, wi].load().reduce(wi, arg=(Ops.ADD, 0))
  else:
    w_reg = UOp.alloc((c_loop,), dtypes.float32, addrspace=AddrSpace.REG)
    b1 = w_reg.after(f_done)[ci1].store(wsum1).end(ci1)
    buf_r, ci2 = buf.after(b1), UOp.range(c_loop, 9)
    c2 = c_wg if par_c else ci2
    tot1 = w_reg.after(b1)[ci2].load()
  inv = (tot1 * UOp.const(1.0 / D, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()
  s2 = UOp.range(steps, 11)
  ok2, d2 = (i2 := tid + s2 * threads) < n4, i2.minimum(n4 - 1) * 4
  wn2 = _amd_load(w_norm[c2 * D + d2], 4)
  p2 = UOp.group(*(xn_out[0, h_row, (c2 * D + d2 + j).valid(ok2)].store(
    is_v.where(buf_r[ci2, s2, j].load() * inv * wn2[j].float(), z).cast(xn_dt)) for j in range(4))).end(s2, ci2)
  return UOp.group(b1, p2).end(lane, wave, c_wg, tok_i).sink(arg=KernelInfo(name="qwen4_hc_moe_res_norm", opts_to_apply=()))

@functools.cache
def gdn_ba_act(H_v:int, T_pad:int, *, ba_dt:DType, dtb_dt:DType, a_dt:DType) -> UOp:
  beta_out, alpha_out = _p(0, (1, H_v, T_pad), dtypes.float32), _p(1, (1, H_v, T_pad, 1), dtypes.float32)
  ba, dt_bias, ssm_a = _p(2, (1, T_pad, 2 * H_v), ba_dt), _p(3, (H_v,), dtb_dt), _p(4, (H_v,), a_dt)
  vtok = _vtok(T_pad, 5)
  tok, hb = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range((H_v + 31) // 32, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  h_raw = hb * 32 + lane
  ok_h, h, is_v = h_raw < H_v, h_raw.minimum(H_v - 1), tok < vtok
  z0, o1, ln2 = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32), UOp.const(1.0 / LOG2E, dtypes.float32)
  bv, av = ba[0, tok, h].load().float(), ba[0, tok, H_v + h].load().float()
  beta_v = is_v.where((o1 + _fast_exp2(-bv * LOG2E)).reciprocal(), z0)
  g = av + dt_bias[h].load().float()
  sp_g = _fast_fmax(g, z0) + _fast_log2(o1 + _fast_exp2(-g.abs() * LOG2E)) * ln2
  alpha_v = is_v.where(_fast_exp2(sp_g * ssm_a[h].load().float() * LOG2E), o1)
  return UOp.group(beta_out[0, h.valid(ok_h), tok].store(beta_v),
                   alpha_out[0, h.valid(ok_h), tok, 0].store(alpha_v)).end(lane, hb, tok).sink(
    arg=KernelInfo(name="qwen4_gdn_ba_act", opts_to_apply=()))

@functools.cache
def gdn_conv_qknorm(H_k:int, H_v:int, D_h:int, K_conv:int, T_pad:int, *, qkv_dt:DType, w_dt:DType, qkv_stride:int=0,
                    update_state:bool=True) -> UOp:
  assert D_h % 32 == 0 and 2 <= K_conv <= 16, f"invalid gdn_conv_qknorm D_h={D_h} K_conv={K_conv}"
  conv_ch, hist, epl = (2 * H_k + H_v) * D_h, K_conv - 1, D_h // 32
  qs = qkv_stride or conv_ch
  q_out, k_out = _p(0, (1, H_k, T_pad, D_h), dtypes.float32), _p(1, (1, H_k, T_pad, D_h), dtypes.float32)
  v_out, conv_state = _p(2, (1, H_v, T_pad, D_h), dtypes.float32), _p(3, (1, hist, conv_ch), dtypes.float32)
  qkv, conv_w = _p(4, (1, T_pad, qs), qkv_dt), _p(5, (conv_ch, K_conv), w_dt)
  sp, vtok, waves = _unbind(_v(6, "start_pos")), _vtok(T_pad, 7), min(T_pad, 8)
  g = UOp.range(2 * H_k + H_v, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  z0, o1 = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)

  st_lds, j_l, e_l = UOp.alloc((hist, D_h), dtypes.float32, addrspace=AddrSpace.LOCAL), UOp.range(hist, 2), UOp.range(epl, 3)
  lc_l = lane * epl + e_l
  b_st = st_lds[j_l, lc_l.valid(wave.eq(0))].store(sp.eq(0).where(z0, conv_state[0, j_l, g * D_h + lc_l].load())).end(e_l, j_l).barrier()
  st_r = st_lds.after(b_st)
  def _win(idx:UOp, lc:UOp) -> UOp:
    return (idx < hist).where(st_r[idx.minimum(hist - 1), lc].load(),
                              qkv[0, (idx - hist).maximum(0).minimum(T_pad - 1), g * D_h + lc].load().float())

  if update_state:
    j_u, e_u = UOp.range(hist, 4), UOp.range(epl, 5)
    lc_u = lane * epl + e_u
    st_upd: UOp|None = conv_state.after(b_st)[0, j_u, (g * D_h + lc_u).valid(wave.eq(0))].store(_win(vtok + j_u, lc_u)).end(e_u, j_u)
  else: st_upd = None

  w_reg, e_w, d_w = UOp.alloc((epl, K_conv), dtypes.float32, addrspace=AddrSpace.REG), UOp.range(epl, 6), UOp.range(K_conv, 7)
  w_r = w_reg.after(w_reg[e_w, d_w].store(conv_w[g * D_h + lane * epl + e_w, d_w].load().float()).end(d_w, e_w))

  is_q, is_qk = g < H_k, g < 2 * H_k
  hk, hv = is_q.where(g, (g - H_k).maximum(0)).minimum(H_k - 1), (g - 2 * H_k).maximum(0).minimum(H_v - 1)

  it = UOp.range((T_pad + waves - 1) // waves, 8)
  t_raw = wave + it * waves
  ok_t, t = t_raw < T_pad, t_raw.minimum(T_pad - 1)
  val_reg, ss, e_c = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0, it), UOp.range(epl, 9)
  acc, d_c = _reg((1,), 0.0, it, e_c), UOp.range(K_conv, 10)
  acc_d = acc[0].store(acc.after(d_c)[0].load() + _win(t + d_c, lane * epl + e_c) * w_r[e_c, d_c].load()).end(d_c)
  av = acc.after(acc_d)[0].load()
  yv = (ok_t & (t < vtok)).where(av * (o1 + _fast_exp2(-av * LOG2E)).reciprocal(), z0)
  c_done = UOp.group(val_reg.after(it)[e_c].store(yv), ss[0].store(ss.after(e_c)[0].load() + yv * yv)).end(e_c)

  inv = (warp_reduce(ss.after(c_done)[0].load(), full_wave=True, dpp=True) + UOp.const(1e-6, dtypes.float32)).rsqrt() * is_q.where(
    UOp.const(D_h ** -0.5, dtypes.float32), o1)
  val_r, e_o = val_reg.after(c_done), UOp.range(epl, 11)
  lc_o, qk_v = lane * epl + e_o, val_r[e_o].load() * inv
  tok_done = UOp.group(q_out[0, hk, t, lc_o.valid(ok_t & is_q)].store(qk_v),
                       k_out[0, hk, t, lc_o.valid(ok_t & is_qk & is_q.logical_not())].store(qk_v),
                       v_out[0, hv, t, lc_o.valid(ok_t & is_qk.logical_not())].store(val_r[e_o].load())).end(e_o, it)
  return (UOp.group(st_upd, tok_done) if st_upd is not None else tok_done).end(lane, wave, g).sink(
    arg=KernelInfo(name="qwen4_gdn_conv_qknorm", opts_to_apply=()))

@functools.cache
def gdn_norm_gate(H_v:int, D_v:int, T_pad:int, *, eps:float, gate_dt:DType, w_dt:DType, out_dt:DType,
                  gate_stride:int=0, gate_off:int=0) -> UOp:
  assert D_v % 32 == 0, f"gdn_norm_gate requires D_v % 32 == 0, got {D_v}"
  gs, epl, one, z0 = gate_stride or (H_v * D_v), D_v // 32, UOp.const(1.0, dtypes.float32), UOp.const(0.0, dtypes.float32)
  z_out = _p(0, (1, T_pad, H_v * D_v), out_dt)
  core, out_gate, w_norm = _p(1, (1, H_v, T_pad, D_v), dtypes.float32), _p(2, (1, T_pad, gs), gate_dt), _p(3, (D_v,), w_dt)
  vtok = _vtok(T_pad, 4)
  tok, h = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(H_v, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_v = tok < vtok
  c_reg, ss, e1 = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0), UOp.range(epl, 2)
  cv = is_v.where(core[0, h, tok, lane * epl + e1].load(), z0)
  ld = UOp.group(c_reg[e1].store(cv), ss[0].store(ss.after(e1)[0].load() + cv * cv)).end(e1)
  inv = (warp_reduce(ss.after(ld)[0].load(), full_wave=True, dpp=True) * UOp.const(1.0 / D_v, dtypes.float32) +
         UOp.const(eps, dtypes.float32)).rsqrt()
  c_r, e2 = c_reg.after(ld), UOp.range(epl, 3)
  d_loc = lane * epl + e2
  gv = out_gate[0, tok, gate_off + h * D_v + d_loc].load().float()
  g_act = (one + _fast_exp2(-gv * LOG2E)).reciprocal()
  st = z_out[0, tok, h * D_v + d_loc].store(is_v.where(c_r[e2].load() * inv * w_norm[d_loc].load().float() * g_act, z0).cast(out_dt)).end(e2)
  return st.end(lane, h, tok).sink(arg=KernelInfo(name="qwen4_gdn_norm_gate", opts_to_apply=()))

@functools.cache
def qk_norm_rope_kv(H:int, H_kv:int, D_h:int, R_d:int, T_pad:int, N_phys:int, F_len:int, *,
                    eps:float, qg_dt:DType, k_dt:DType, v_dt:DType, wq_dt:DType, wk_dt:DType, pos_off:int=0) -> UOp:
  assert D_h % 64 == 0 and R_d % 2 == 0 and R_d <= D_h, f"invalid qk_norm_rope_kv D_h={D_h} R_d={R_d}"
  q_f16, cache_kv = _p(0, (1, H, T_pad, D_h), dtypes.half), _p(1, (2, 1, H_kv, N_phys, D_h), dtypes.half)
  qg_in = _p(2, (1, T_pad, H * 2 * D_h), qg_dt)
  k_in, v_in = _p(3, (1, T_pad, H_kv * D_h), k_dt), _p(4, (1, T_pad, H_kv * D_h), v_dt)
  w_q, w_k, freqs = _p(5, (D_h,), wq_dt), _p(6, (D_h,), wk_dt), _p(7, (F_len, max(R_d, 2)), dtypes.float32)
  sp, vtok, pairs, half_r = _unbind(_v(8, "start_pos")) + pos_off, _vtok(T_pad, 9), D_h // 64, R_d // 2
  tok, ha = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(H + H_kv, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_v, is_q, h_q, kh = tok < vtok, ha < H, ha.minimum(H - 1), (ha - H).maximum(0).minimum(H_kv - 1)
  pos_raw, z0 = sp + tok, UOp.const(0.0, dtypes.float32)
  pos = pos_raw.maximum(0)
  p_reg, ss = UOp.alloc((pairs, 2), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0)
  p1 = UOp.range(pairs, 2)
  pair1 = p1 * 32 + lane
  in_r1 = pair1 < half_r
  d0_1, d1_1 = in_r1.where(pair1, pair1 * 2), in_r1.where(pair1 + half_r, pair1 * 2 + 1)
  ev1 = is_v.where(is_q.where(qg_in[0, tok, (h_q * 2) * D_h + d0_1].load().float(), k_in[0, tok, kh * D_h + d0_1].load().float()), z0)
  od1 = is_v.where(is_q.where(qg_in[0, tok, (h_q * 2) * D_h + d1_1].load().float(), k_in[0, tok, kh * D_h + d1_1].load().float()), z0)
  ld = UOp.group(p_reg[p1, 0].store(ev1), p_reg[p1, 1].store(od1),
                 ss[0].store(ss.after(p1)[0].load() + ev1 * ev1 + od1 * od1)).end(p1)
  inv = (warp_reduce(ss.after(ld)[0].load(), full_wave=True, dpp=True) * UOp.const(1.0 / D_h, dtypes.float32) +
         UOp.const(eps, dtypes.float32)).rsqrt()
  p_r, p2 = p_reg.after(ld), UOp.range(pairs, 3)
  pair2 = p2 * 32 + lane
  in_r2 = pair2 < half_r
  d0_2, d1_2 = in_r2.where(pair2, pair2 * 2), in_r2.where(pair2 + half_r, pair2 * 2 + 1)
  e_n = p_r[p2, 0].load() * inv * is_q.where(w_q[d0_2].load().float(), w_k[d0_2].load().float())
  o_n = p_r[p2, 1].load() * inv * is_q.where(w_q[d1_2].load().float(), w_k[d1_2].load().float())
  if R_d > 0:
    f_row, p_f = pos.minimum(F_len - 1), pair2.minimum(half_r - 1)
    c_v, s_v = freqs[f_row, p_f].load(), freqs[f_row, half_r + p_f].load()
    e_f, o_f = in_r2.where(e_n * c_v - o_n * s_v, e_n), in_r2.where(o_n * c_v + e_n * s_v, o_n)
  else:
    e_f, o_f = e_n, o_n
  kv_slot, is_kv = pos.minimum(N_phys - 1), is_v & is_q.logical_not() & (pos_raw >= 0) & (pos_raw < N_phys)
  st = UOp.group(
    q_f16[0, h_q, tok, d0_2.valid(is_q)].store(is_v.where(e_f, z0).cast(dtypes.half)),
    q_f16[0, h_q, tok, d1_2.valid(is_q)].store(is_v.where(o_f, z0).cast(dtypes.half)),
    cache_kv[0, 0, kh, kv_slot, d0_2.valid(is_kv)].store(e_f.cast(dtypes.half)),
    cache_kv[0, 0, kh, kv_slot, d1_2.valid(is_kv)].store(o_f.cast(dtypes.half)),
    cache_kv[1, 0, kh, kv_slot, d0_2.valid(is_kv)].store(v_in[0, tok, kh * D_h + d0_2].load().cast(dtypes.half)),
    cache_kv[1, 0, kh, kv_slot, d1_2.valid(is_kv)].store(v_in[0, tok, kh * D_h + d1_2].load().cast(dtypes.half))).end(p2)
  return st.end(lane, ha, tok).sink(arg=KernelInfo(name="qwen4_qk_norm_rope_kv", opts_to_apply=()))

@functools.cache
def moe_swiglu(H_ffn:int, K:int, T_pad:int, *, gate_dt:DType, up_dt:DType, out_dt:DType) -> UOp:
  assert H_ffn % 4 == 0, f"moe_swiglu requires hidden_dim % 4 == 0, got {H_ffn}"
  rows, n4 = T_pad * K, H_ffn // 4
  out, gate, up = _p(0, (1, rows, H_ffn), out_dt), _p(1, (1, rows, H_ffn), gate_dt), _p(2, (1, rows, H_ffn), up_dt)
  vtok = _vtok(T_pad, 3)
  waves = min(8, max(1, (n4 + 31) // 32))
  threads = waves * 32
  tok, blk = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range((n4 + threads - 1) // threads, 1, AxisType.GLOBAL)
  g_r = UOp.range(K, 4, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  i4, is_v, row = blk * threads + wave * 32 + lane, tok < vtok, tok * K + g_r
  ok, d0 = i4 < n4, i4.minimum(n4 - 1) * 4
  gv, uv = _amd_load(gate[0, row, d0], 4), _amd_load(up[0, row, d0], 4)
  one, z = UOp.const(1.0, dtypes.float32), UOp.const(0.0, dtypes.float32)
  st = UOp.group(*(out[0, row, (d0 + j).valid(ok)].store(
    is_v.where(gv[j].float() * (one + _fast_exp2(-gv[j].float() * LOG2E)).reciprocal() * uv[j].float(), z).cast(out_dt)) for j in range(4)))
  return st.end(lane, wave, g_r, blk, tok).sink(arg=KernelInfo(name="qwen4_moe_swiglu", opts_to_apply=()))

@functools.cache
def moe_topk_softmax(E:int, K:int, T_pad:int, *, lg_dt:DType) -> UOp:
  sel_out, prob_out, logits = _p(0, (1, T_pad, K), dtypes.int32), _p(1, (1, T_pad, K), dtypes.float32), _p(2, (1, T_pad, E), lg_dt)
  vtok, epl = _vtok(T_pad, 3), (E + 31) // 32
  tok, lane = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_v, neg_inf, inf_i = tok < vtok, UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32)
  vals = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG)
  j0 = UOp.range(epl, 1)
  e0 = j0 * 32 + lane
  v_init = vals[j0].store((is_v & (e0 < E)).where(logits[0, tok, e0.minimum(E - 1)].load().float(), neg_inf)).end(j0)
  top_v, top_i = UOp.alloc((K,), dtypes.float32, addrspace=AddrSpace.REG), UOp.alloc((K,), dtypes.int32, addrspace=AddrSpace.REG)
  ki = UOp.range(K, 2)
  bv, bi = _reg((1,), -math.inf, v_init, ki), UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG).after(v_init, ki)
  bi = bi.after(bi[0].store(inf_i))
  j1 = UOp.range(epl, 3)
  e1 = (j1 * 32 + lane).cast(dtypes.int32)
  v1, cv, ci = vals.after(v_init, ki)[j1].load(), bv.after(j1)[0].load(), bi.after(j1)[0].load()
  tk1 = (v1 > cv) | (v1.eq(cv) & (e1 < ci))
  loc_done = UOp.group(bv[0].store(tk1.where(v1, cv)), bi[0].store(tk1.where(e1, ci))).end(j1)
  wv, wi = bv.after(loc_done)[0].load(), bi.after(loc_done)[0].load()
  for m in (16, 8, 4, 2, 1):
    ov, oi = _lane_xor(wv, m, dpp=True), _lane_xor(wi, m, dpp=True)
    tk = (ov > wv) | (ov.eq(wv) & (oi < wi))
    wv, wi = tk.where(ov, wv), tk.where(oi, wi)
  j2 = UOp.range(epl, 4)
  e2 = (j2 * 32 + lane).cast(dtypes.int32)
  clr = vals.after(loc_done)[j2].store(e2.eq(wi).where(neg_inf, vals.after(loc_done)[j2].load())).end(j2)
  k_done = UOp.group(clr, top_v.after(v_init)[ki].store(wv), top_i.after(v_init)[ki].store(wi)).end(ki)
  tv_r, ti_r = top_v.after(k_done), top_i.after(k_done)
  z0 = UOp.const(0.0, dtypes.float32)
  max_v = _fast_fmax(tv_r[UOp.const(0, dtypes.weakint)].load(), UOp.const(-1e30, dtypes.float32))
  ks = UOp.range(K, 5)
  sum_e = _fast_exp2((tv_r[ks].load() - max_v) * LOG2E).reduce(ks, arg=(Ops.ADD, 0))
  inv_s = (sum_e > z0).where(sum_e.reciprocal(), z0)
  ko = UOp.range(K, 6)
  p_v, ti = _fast_exp2((tv_r[ko].load() - max_v) * LOG2E) * inv_s, ti_r[ko].load()
  st = UOp.group(
    sel_out[0, tok, ko.valid(lane.eq(0))].store((is_v & (ti < E)).where(ti, UOp.const(-1, dtypes.int32))),
    prob_out[0, tok, ko.valid(lane.eq(0))].store(is_v.where(p_v, z0))).end(ko)
  return st.end(lane, tok).sink(arg=KernelInfo(name="qwen4_moe_topk_softmax", opts_to_apply=()))

# ******** QSA indexer & sparse flash attention kernels ********

def _qsa_pdims(p:UOp, lane:UOp, D_i:int, rope_dim:int) -> tuple[UOp, UOp, UOp]:
  r_half, pair = rope_dim // 2, p * 32 + lane
  rem = (pair - r_half).maximum(0)
  return pair, (pair < r_half).where(pair, rope_dim + rem), (pair < r_half).where(pair + r_half, rope_dim + (D_i // 2 - r_half) + rem)

def _qsa_rope(e_n:UOp, o_n:UOp, pair:UOp, f_row:UOp, freqs:UOp, rope_dim:int) -> tuple[UOp, UOp]:
  if rope_dim <= 0: return e_n, o_n
  r_half, f_max = rope_dim // 2, max(rope_dim, 2) - 1
  do_r = pair < r_half
  c_v, s_v = do_r.where(freqs[f_row, pair.minimum(f_max)].load(), 1.0), do_r.where(freqs[f_row, (r_half + pair).minimum(f_max)].load(), 0.0)
  return do_r.where(e_n * c_v - o_n * s_v, e_n), do_r.where(o_n * c_v + e_n * s_v, o_n)

def _qsa_slot(sel_pools:UOp, tok:UOp, j_cur:UOp, n_tot:UOp, n_comp:UOp, sp_cap:int, use_sp:UOp,
              kpool:int, K_pools:int, N_p:int, N_kv:int) -> tuple[UOp, UOp]:
  ok_j, j_s = j_cur < n_tot, j_cur.minimum((n_tot - 1).maximum(0))
  pid_raw = sel_pools[0, tok, (j_s // kpool).minimum(K_pools - 1)].load().cast(dtypes.weakint)
  pid_ok, pid = (pid_raw >= 0) & (pid_raw < N_p), pid_raw.maximum(0).minimum(N_p - 1)
  kv_slot = use_sp.where((j_s < sp_cap).where(pid * kpool + (j_s % kpool), n_comp * kpool + (j_s - sp_cap)), j_s)
  kv_ok = ok_j & (use_sp.logical_not() | (j_s >= sp_cap) | pid_ok) & (kv_slot >= 0) & (kv_slot < N_kv)
  return kv_ok, kv_slot.maximum(0).minimum(N_kv - 1)

@functools.cache
def qsa_q_norm_k_store(H_i:int, D_i:int, rope_dim:int, T_pad:int, N_kg:int, F_len:int, *, eps:float,
                       iq_dt:DType, ik_dt:DType, wq_dt:DType, pos_off:int=0) -> UOp:
  assert D_i % 64 == 0 and rope_dim % 2 == 0, "qsa_q_norm_k_store requires D_i%64==0, rope_dim%2==0"
  iq_out, cache_kg = _p(0, (1, T_pad, H_i, D_i), dtypes.half), _p(1, (1, N_kg, D_i), dtypes.half)
  iq_in, ik_in = _p(2, (1, T_pad, H_i * D_i), iq_dt), _p(3, (1, T_pad, D_i), ik_dt)
  w_q, freqs = _p(4, (D_i,), wq_dt), _p(5, (F_len, max(rope_dim, 2)), dtypes.float32)
  sp, vtok, pairs = _unbind(_v(6, "start_pos")) + pos_off, _vtok(T_pad, 7), D_i // 64
  tok, hi = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(H_i + 1, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_v, is_q, h_q, z0 = tok < vtok, hi < H_i, hi.minimum(H_i - 1), UOp.const(0.0, dtypes.float32)
  pos_raw = sp + tok
  pos = pos_raw.maximum(0)
  f_row, kg_slot = pos.minimum(F_len - 1), pos.minimum(N_kg - 1)
  p_reg, ss = UOp.alloc((pairs, 2), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0)
  p1 = UOp.range(pairs, 2)
  _, d_ev1, d_od1 = _qsa_pdims(p1, lane, D_i, rope_dim)
  ev1 = is_v.where(is_q.where(iq_in[0, tok, h_q * D_i + d_ev1].load().float(), ik_in[0, tok, d_ev1].load().float()), z0)
  od1 = is_v.where(is_q.where(iq_in[0, tok, h_q * D_i + d_od1].load().float(), ik_in[0, tok, d_od1].load().float()), z0)
  ld = UOp.group(p_reg[p1, 0].store(ev1), p_reg[p1, 1].store(od1), ss[0].store(ss.after(p1)[0].load() + ev1 * ev1 + od1 * od1)).end(p1)
  inv = (warp_reduce(ss.after(ld)[0].load(), full_wave=True, dpp=True) * UOp.const(1.0 / D_i, dtypes.float32) +
         UOp.const(eps, dtypes.float32)).rsqrt()
  p_r, p2 = p_reg.after(ld), UOp.range(pairs, 3)
  pair2, d_ev2, d_od2 = _qsa_pdims(p2, lane, D_i, rope_dim)
  e_f, o_f = _qsa_rope(p_r[p2, 0].load() * inv * w_q[d_ev2].load().float(), p_r[p2, 1].load() * inv * w_q[d_od2].load().float(),
                       pair2, f_row, freqs, rope_dim)
  is_k = is_v & is_q.logical_not() & (pos_raw >= 0) & (pos_raw < N_kg)
  st = UOp.group(
    iq_out[0, tok, h_q, d_ev2.valid(is_q)].store(is_v.where(e_f, z0).cast(dtypes.half)),
    iq_out[0, tok, h_q, d_od2.valid(is_q)].store(is_v.where(o_f, z0).cast(dtypes.half)),
    cache_kg[0, kg_slot, d_ev2.valid(is_k)].store(p_r[p2, 0].load().cast(dtypes.half)),
    cache_kg[0, kg_slot, d_od2.valid(is_k)].store(p_r[p2, 1].load().cast(dtypes.half))).end(p2)
  return st.end(lane, hi, tok).sink(arg=KernelInfo(name="qwen4_qsa_q_norm_k_store", opts_to_apply=()))

@functools.cache
def qsa_pool_k(D_i:int, kpool:int, rope_dim:int, T_pad:int, N_p:int, N_kg:int, F_len:int, *, eps:float, wk_dt:DType, pos_off:int=0) -> UOp:
  assert D_i % 64 == 0 and rope_dim % 2 == 0
  cache_kp, cache_kg = _p(0, (1, N_p, D_i), dtypes.half), _p(1, (1, N_kg, D_i), dtypes.half)
  w_k, freqs = _p(2, (D_i,), wk_dt), _p(3, (F_len, max(rope_dim, 2)), dtypes.float32)
  sp, vtok = (_unbind(_v(4, "start_pos")) + pos_off).maximum(0), _vtok(T_pad, 5)
  p0, p1 = sp // kpool, (sp + vtok - 1) // kpool
  n_p_max, pairs, inv_kp = (T_pad + kpool - 1) // kpool + 1, D_i // 64, UOp.const(1.0 / kpool, dtypes.float32)
  pi, lane = UOp.range(n_p_max, 0, AxisType.GLOBAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  p_raw = p0 + pi
  ok_p, p = (p_raw <= p1) & (p_raw < N_p), p_raw.minimum(N_p - 1)
  f_row = (p * kpool).minimum(F_len - 1)
  p_reg, ss = UOp.alloc((pairs, 2), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0)
  pp1 = UOp.range(pairs, 1)
  _, d_ev1, d_od1 = _qsa_pdims(pp1, lane, D_i, rope_dim)
  r_e, r_o = UOp.range(kpool, 2), UOp.range(kpool, 3)
  ev1 = cache_kg[0, (p * kpool + r_e).minimum(N_kg - 1), d_ev1].load().float().reduce(r_e, arg=(Ops.ADD, 0)) * inv_kp
  od1 = cache_kg[0, (p * kpool + r_o).minimum(N_kg - 1), d_od1].load().float().reduce(r_o, arg=(Ops.ADD, 0)) * inv_kp
  ld = UOp.group(p_reg[pp1, 0].store(ev1), p_reg[pp1, 1].store(od1), ss[0].store(ss.after(pp1)[0].load() + ev1 * ev1 + od1 * od1)).end(pp1)
  inv = (warp_reduce(ss.after(ld)[0].load(), full_wave=True, dpp=True) * UOp.const(1.0 / D_i, dtypes.float32) +
         UOp.const(eps, dtypes.float32)).rsqrt()
  p_r, pp2 = p_reg.after(ld), UOp.range(pairs, 4)
  pair2, d_ev2, d_od2 = _qsa_pdims(pp2, lane, D_i, rope_dim)
  e_f, o_f = _qsa_rope(p_r[pp2, 0].load() * inv * w_k[d_ev2].load().float(), p_r[pp2, 1].load() * inv * w_k[d_od2].load().float(),
                       pair2, f_row, freqs, rope_dim)
  st = UOp.group(cache_kp[0, p, d_ev2.valid(ok_p)].store(e_f.cast(dtypes.half)),
                 cache_kp[0, p, d_od2.valid(ok_p)].store(o_f.cast(dtypes.half))).end(pp2)
  return st.end(lane, pi).sink(arg=KernelInfo(name="qwen4_qsa_pool_k", opts_to_apply=()))

@functools.cache
def qsa_scores(T_pad:int, H_i:int, D_i:int, N_p:int, kpool:int, K_pools:int, pos_off:int=0, grid_pad:int=0) -> UOp:
  assert D_i % 64 == 0
  scores, iq, cache_kp = _p(0, (T_pad, N_p), dtypes.float32), _p(1, (1, T_pad, H_i, D_i), dtypes.half), _p(2, (1, N_p, D_i), dtypes.half)
  sp0, vtok = _unbind(_v(3, "start_pos")).maximum(0), _vtok(T_pad, 4)
  sp = sp0 + pos_off
  active_p, active_g = ((sp + vtok) // kpool).minimum(N_p), ((sp0 + vtok + max(grid_pad, pos_off)) // kpool).minimum(N_p)
  need = active_p > K_pools
  tok = UOp.range(T_pad, 0, AxisType.GLOBAL)
  pb = UOp.range((active_g > K_pools).where((active_g + 3) // 4, UOp.const(1, dtypes.weakint)), 1, AxisType.GLOBAL)
  wave, lane = UOp.range(4, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  r_go = UOp.range((need & (tok < vtok)).cast(dtypes.weakint), 3)
  p = pb * 4 + wave
  ok_p, ps, epl = p < active_p, p.minimum(N_p - 1), D_i // 32
  e2 = epl // 2
  kv, ke = UOp.alloc((e2,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.range(e2, 5)
  k_ld = kv[ke].store(_amd_load(cache_kp.after(r_go)[0, ps, lane * epl + ke * 2], 2).bitcast(dtypes.uint32)[0]).end(ke)
  kr = kv.after(k_ld)
  acc, hi = _reg((1,), 0.0, k_ld), UOp.range(H_i, 4)
  dot_r, qe = _reg((1,), 0.0, hi), UOp.range(e2, 6)
  qv = _amd_load(iq.after(r_go)[0, tok, hi, lane * epl + qe * 2], 2).bitcast(dtypes.uint32)[0]
  dot_d = dot_r[0].store(_fdot2(qv, kr[qe].load(), dot_r.after(qe)[0].load())).end(qe)
  dot_h = warp_reduce(dot_r.after(dot_d)[0].load(), full_wave=True, dpp=True)
  h_done = acc[0].store(acc.after(hi)[0].load() + _fast_fmax(dot_h, UOp.const(0.0, dtypes.float32))).end(hi)
  sc = acc.after(h_done)[0].load() * UOp.const(D_i ** -0.5, dtypes.float32)
  val = (((p + 1) * kpool) <= (sp + tok + 1)).where(sc, UOp.const(-math.inf, dtypes.float32))
  return scores[tok, ps.valid(ok_p & lane.eq(0))].store(val).end(r_go, lane, wave, pb, tok).sink(
    arg=KernelInfo(name="qwen4_qsa_scores", opts_to_apply=()))

@functools.cache
def qsa_scores_wmma(T_pad:int, H_i:int, D_i:int, N_p:int, kpool:int, K_pools:int) -> UOp:
  assert D_i % 64 == 0
  scores, iq, cache_kp = _p(0, (T_pad, N_p), dtypes.float32), _p(1, (1, T_pad, H_i, D_i), dtypes.half), _p(2, (1, N_p, D_i), dtypes.half)
  sp, vtok = _unbind(_v(3, "start_pos")).maximum(0), _vtok(T_pad, 4)
  active_p = ((sp + vtok) // kpool).minimum(N_p)
  need = active_p > K_pools
  mb = UOp.range((T_pad + 63) // 64, 0, AxisType.GLOBAL)
  nb = UOp.range(need.where((active_p + 63) // 64, UOp.const(1, dtypes.weakint)), 1, AxisType.GLOBAL)
  wave_tot, lane = UOp.range(4, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  r_go = UOp.range((need & (mb * 64 < vtok)).cast(dtypes.weakint), 3)
  wm, wn, lane_g, lane_c, tid, n_kb, d_u32 = wave_tot // 2, wave_tot % 2, lane // 16, lane % 16, wave_tot * 32 + lane, D_i // 64, D_i // 2
  kp_u32, iq_u32 = cache_kp.flatten().bitcast(dtypes.uint32), iq.flatten().bitcast(dtypes.uint32)
  kp_lds = UOp.alloc((n_kb, 64, 32), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  q_lds = UOp.alloc((64, 32), dtypes.uint32, addrspace=AddrSpace.LOCAL)

  k_kb, k_it = UOp.range(n_kb, 10), UOp.range(4, 11)
  kr_loc, kc_blk = k_it * 16 + tid // 8, tid % 8
  kp_row, kd_u32 = (nb * 64 + kr_loc).minimum(N_p - 1), k_kb * 32 + kc_blk * 4
  kv4 = _amd_load(kp_u32.after(r_go)[kp_row * d_u32 + kd_u32], 4)
  k_swz = (kc_blk ^ (kr_loc & 7)) * 4
  b_kp = UOp.group(*(kp_lds.after(r_go)[k_kb, kr_loc, k_swz + j].store(kv4[j]) for j in range(4))).end(k_it, k_kb).barrier()
  kp_r, tot = kp_lds.after(b_kp), _reg((4, 8), 0.0, b_kp)
  dot_buf = UOp.alloc((4, 8), dtypes.float32, addrspace=AddrSpace.REG)

  hi = UOp.range(H_i, 20)
  dot = dot_buf.after(dot_buf.after(b_kp, hi).store(dot_buf.const_like(0.0)))
  kb, q_it = UOp.range(n_kb, 21), UOp.range(4, 22)
  qr_loc, qc_blk = q_it * 16 + tid // 8, tid % 8
  iq_row, qd_u32 = (mb * 64 + qr_loc).minimum(T_pad - 1), kb * 32 + qc_blk * 4
  qv4 = _amd_load(iq_u32.after(b_kp, hi, kb)[(iq_row * H_i + hi) * d_u32 + qd_u32], 4)
  q_swz = (qc_blk ^ (qr_loc & 7)) * 4
  b_q = UOp.group(*(q_lds.after(b_kp, hi, kb)[qr_loc, q_swz + j].store(qv4[j]) for j in range(4))).end(q_it).barrier()
  q_r, ks = q_lds.after(b_q), UOp.range(4, 25)
  q_fs = [UOp.stack(*(q_r[qr, ((ks * 2 + b2) ^ (qr & 7)) * 4 + j].load() for b2 in range(2) for j in range(4))).bitcast(dtypes.half)
          for mi in range(2) for qr in ((wm * 2 + mi) * 16 + lane_c,)]
  k_fs = [UOp.stack(*(kp_r[kb, kr, ((ks * 2 + b2) ^ (kr & 7)) * 4 + j].load() for b2 in range(2) for j in range(4))).bitcast(dtypes.half)
          for ni in range(2) for kr in ((wn * 2 + ni) * 16 + lane_c,)]
  w_done = UOp.group(*(dot[mi * 2 + ni].store(UOp.wmma(q_fs[mi], k_fs[ni], dot.after(kb, ks)[mi * 2 + ni], *WMMA_ARG))
                       for mi in range(2) for ni in range(2))).end(ks).barrier().end(kb)
  dot_f, e_r = dot.after(w_done), UOp.range(8, 30, AxisType.UPCAST)
  tot_done = UOp.group(*(tot[ti, e_r].store(tot.after(hi)[ti, e_r].load() + dot_f[ti, e_r].load().maximum(UOp.const(0.0, dtypes.float32)))
                         for ti in range(4))).end(e_r).end(hi)

  tot_f, inv_s, e_o = tot.after(tot_done), UOp.const(D_i ** -0.5, dtypes.float32), UOp.range(8, 35)
  sts = []
  for mi in range(2):
    tok_o = mb * 64 + (wm * 2 + mi) * 16 + e_o * 2 + lane_g
    for ni in range(2):
      p_o = nb * 64 + (wn * 2 + ni) * 16 + lane_c
      val = (((p_o + 1) * kpool) <= (sp + tok_o + 1)).where(tot_f[mi * 2 + ni, e_o].load() * inv_s, UOp.const(-math.inf, dtypes.float32))
      sts.append(scores[tok_o.minimum(T_pad - 1).valid((tok_o < vtok) & (p_o < active_p)), p_o.minimum(N_p - 1)].store(val))
  return UOp.group(*sts).end(e_o, r_go, lane, wave_tot, nb, mb).sink(arg=KernelInfo(name="qwen4_qsa_scores_wmma", opts_to_apply=()))

@functools.cache
def qsa_indexer_topk(T_pad:int, N_p:int, kpool:int, K_pools:int, pos_off:int=0) -> UOp:
  assert 1 <= K_pools < 65536, f"qsa_indexer_topk requires 1 <= K_pools < 65536, got {K_pools}"
  # 3-pass 11-bit ILP-4 radix top-K (wave32 RDNA3/4) for fast 64k QSA pool selection.
  out_idx, scores = _p(0, (1, T_pad, K_pools), dtypes.int32), _p(1, (T_pad, N_p), dtypes.float32)
  sp_t, vt_t = (_unbind(_v(2, "start_pos")) + pos_off).maximum(0), _vtok(T_pad, 3)
  active_p = ((sp_t + vt_t) // kpool).minimum(N_p)
  n_cols = (active_p > K_pools).where(active_p, 0)
  row, wave, lane = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(16, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane
  vc, k_u = (row < vt_t).where(n_cols, 0).cast(dtypes.weakint).minimum(N_p).maximum(0), UOp.const(K_pools, dtypes.uint32)
  need_sort, n_steps, n_steps1 = vc > K_pools, (vc + 2047) // 2048, (vc + 511) // 512
  hist, wsum, meta = (UOp.alloc(sh, dtypes.uint32, addrspace=AddrSpace.LOCAL) for sh in ((2048,), (16,), (2,)))
  sink_r, st = (UOp.alloc((n,), dtypes.uint32, addrspace=AddrSpace.REG) for n in (4, 3))
  out_1d, sc_1d = out_idx.base, scores.base
  def u32(v:int) -> UOp: return UOp.const(v, dtypes.uint32)
  def atomic_add(ptr:UOp, val:UOp, en:UOp) -> UOp:
    return _nat("(({2}) ? __atomic_fetch_add(({0}), ({1}), __ATOMIC_RELAXED) : 0u)", dtypes.uint32, ptr, val, en, inline=False)
  def wscan(val:UOp, width:int=32) -> tuple[UOp, UOp]:
    s, d = val, 1
    while d < width:
      peer = _ds_bpermute((lane - d).maximum(0).cast(dtypes.int32) << 2, s, inline=False)
      s, d = (lane >= d).where(s + peer, s), d * 2
    return s - val, _ds_bpermute(UOp.const((width - 1) << 2, dtypes.int32), s, inline=False)
  def to_kv(u:UOp, in_b:UOp) -> tuple[UOp, UOp]:
    u = u.eq(u32(0x80000000)).where(u32(0), u)
    key = (u >> 31).ne(u32(0)).where(u ^ u32(0xffffffff), u | u32(0x80000000))
    return key, in_b & u.ne(u32(0xff800000)) & ((u & u32(0x7fffffff)) <= u32(0x7f800000))
  def load_ilp4(step:UOp) -> list[tuple[UOp, UOp, UOp]]:
    cols = [tid + (step * 4 + j) * 512 for j in range(4)]
    us = [sc_1d[(row * N_p + c).valid(c < vc)].load().bitcast(dtypes.uint32) for c in cols]
    return [(cols[j], *to_kv(us[j], cols[j] < vc)) for j in range(4)]

  prev = UOp.group(st[0].store(need_sort.where(u32(0), u32(0x00800000))), st[1].store(need_sort.where(k_u, u32(0))),
                   st[2].store(u32(0)), meta[tid.minimum(1).valid(tid < 2)].store(u32(0))).barrier()
  p = UOp.range(4, 5)
  shift = p.eq(0).where(u32(21), p.eq(1).where(u32(10), u32(0)))
  bmask = p.eq(2).where(u32(1023), u32(2047))
  pref_mask = p.eq(0).where(u32(0), p.eq(1).where(u32(0xffe00000), u32(0xfffffc00)))
  pref, rem_now = st.after(prev, p)[0].load(), st.after(prev, p)[1].load()
  r_act, hc = UOp.range(((p < 3) & rem_now.ne(u32(0))).cast(dtypes.weakint), 7), UOp.range(4, 30)
  h_clr = UOp.group(hist.after(prev, p, r_act)[tid + hc * 512].store(u32(0)).end(hc),
                    meta.after(prev, p, r_act)[UOp.const(0, dtypes.weakint).valid(tid.eq(0))].store(u32(0))).barrier()
  ci = UOp.range(n_steps, 10)
  h_acc = UOp.group(*(sink_r.after(h_clr, ci)[j].store(atomic_add(
    hist.after(h_clr, ci)[((k >> shift) & bmask).cast(dtypes.weakint)], u32(1), ok & (k & pref_mask).eq(pref)))
    for j, (_, k, ok) in enumerate(load_ilp4(ci)))).end(ci).barrier()
  hr = hist.after(h_acc)
  cs = [hr[2047 - (tid * 4 + j)].load() for j in range(4)]
  my_s = cs[0] + cs[1] + cs[2] + cs[3]
  l_ex, w_tot = wscan(my_s, 32)
  s1 = wsum.after(h_acc)[wave.valid(lane.eq(0))].store(w_tot).barrier()
  w_ex_all, _ = wscan((lane < 16).where(wsum.after(s1)[lane.minimum(15)].load(), u32(0)), 16)
  base = _ds_bpermute(wave.cast(dtypes.int32) << 2, w_ex_all, inline=False) + l_ex
  hit = (base < rem_now) & ((base + my_s) >= rem_now)
  p1, p2, p3 = base + cs[0], base + cs[0] + cs[1], base + cs[0] + cs[1] + cs[2]
  j_win, pre_win, c_win = u32(3), p3, cs[3]
  for j, pj, pjn, cj in ((2, p2, p3, cs[2]), (1, p1, p2, cs[1]), (0, base, p1, cs[0])):
    take = pjn >= rem_now
    j_win, pre_win, c_win = take.where(u32(j), j_win), take.where(pj, pre_win), take.where(cj, c_win)
  rem_h = (pre_win + c_win).eq(rem_now).where(u32(0), rem_now - pre_win)
  win_pack = (((tid * 4).cast(dtypes.uint32) + j_win + u32(1)) << u32(16)) | rem_h
  s2 = meta.after(s1)[UOp.const(0, dtypes.weakint).valid(hit)].store(win_pack).barrier()
  win, rem_out = (res := meta.after(s2)[0].load()) >> u32(16), res & u32(0xffff)
  p_rad = UOp.group(st[0].store(win.ne(u32(0)).where(pref | ((u32(2048) - win) << shift), u32(0x00800000))),
                    st[1].store(rem_out)).end(r_act)

  r_gt, ce = UOp.range(p.eq(3).cast(dtypes.weakint), 13), UOp.range(n_steps, 14)
  egrp = load_ilp4(ce)
  is_gts = [ok & rem_now.eq(u32(0)).where(k >= pref, k > pref) for _, k, ok in egrp]
  gt_ex, gt_wtot = wscan(sum((g.cast(dtypes.uint32) for g in is_gts[1:]), is_gts[0].cast(dtypes.uint32)), 32)
  gt_b0 = atomic_add(meta.after(prev, p, r_gt, ce)[1], gt_wtot, lane.eq(0) & gt_wtot.ne(u32(0)))
  gb_st = sink_r.after(prev, p, r_gt, ce)[0].store(_ds_bpermute(UOp.const(0, dtypes.int32), gt_b0, inline=False) + gt_ex)
  pos, off, gt_sts = sink_r.after(gb_st)[0].load(), u32(0), []
  for j, (col_e, _, _) in enumerate(egrp):
    p_j = pos + off
    gt_sts.append(out_1d[(row * K_pools + p_j.cast(dtypes.weakint)).valid(is_gts[j] & (p_j < k_u))].store(col_e.cast(dtypes.int32)))
    if j < 3: off = off + is_gts[j].cast(dtypes.uint32)
  gt_done = UOp.group(*gt_sts).end(ce).barrier().end(r_gt)

  r_eq, ce_eq = UOp.range((p.eq(3) & rem_now.ne(u32(0))).cast(dtypes.weakint), 15), UOp.range(n_steps1, 17)
  col_q = tid + ce_eq * 512
  key_q, valid_q = to_kv(sc_1d[(row * N_p + col_q).valid(col_q < vc)].load().bitcast(dtypes.uint32), col_q < vc)
  is_eq = valid_q & key_q.eq(pref)
  eq_ex, eq_wtot = wscan(is_eq.cast(dtypes.uint32), 32)
  eq_s1 = wsum.after(gt_done, r_eq, ce_eq)[wave.valid(lane.eq(0))].store(eq_wtot).barrier()
  eq_wex_all, eq_tot = wscan((lane < 16).where(wsum.after(eq_s1)[lane.minimum(15)].load(), u32(0)), 16)
  cur_eq = st.after(gt_done, r_eq, ce_eq)[2].load()
  ep_st = sink_r.after(eq_s1)[0].store(cur_eq + _ds_bpermute(wave.cast(dtypes.int32) << 2, eq_wex_all, inline=False) + eq_ex)
  eq_pos = sink_r.after(ep_st)[0].load()
  eq_done = UOp.group(
    out_1d[(row * K_pools + (k_u - rem_now + eq_pos).cast(dtypes.weakint)).valid(is_eq & (eq_pos < rem_now))].store(col_q.cast(dtypes.int32)),
    st[2].store(cur_eq + eq_tot),
  ).barrier().end(ce_eq, r_eq)

  # All lanes must finish reading meta[0] before the next radix pass clears it.
  em_done = UOp.group(p_rad, gt_done, eq_done).barrier().end(p)
  rem_fin = st.after(em_done)[1].load()
  cnt = (meta.after(em_done)[1].load() + st.after(em_done)[2].load().minimum(rem_fin)).cast(dtypes.weakint)
  ck = UOp.range((K_pools + 511) // 512, 16)
  j = tid + ck * 512
  return out_1d.after(em_done)[(row * K_pools + j).valid((j >= cnt) & (j < K_pools))].store(UOp.const(-1, dtypes.int32)).end(
    ck, lane, wave, row).sink(arg=KernelInfo(name="qwen4_qsa_topk", opts_to_apply=()))

@functools.cache
def qsa_flash_partial(H_kv:int, G:int, D_h:int, T_pad:int, N_kv:int, kpool:int, K_pools:int, N_p:int, C:int, split:bool,
                      pos_off:int=0, sparse:bool=True) -> UOp:
  assert D_h % 128 == 0 and 1 <= G <= 16
  H, epl = H_kv * G, D_h // 32
  g_split = 2 if (((G >= 8) if split else (G > 8)) and G % 2 == 0) else 1
  e4, G_sub = epl // 4, G // g_split
  waves = (8 if G_sub <= 4 else 4) if split else 4
  s0 = 2 if split else 1
  out = _p(0, (1, H, T_pad * C, D_h) if split else (1, H, T_pad, D_h), dtypes.half if split else dtypes.float32)
  stats = _p(1, (1, H, T_pad * C, 2), dtypes.float32) if split else None
  q, cache_kv = _p(s0, (1, H, T_pad, D_h), dtypes.half), _p(s0 + 1, (2, 1, H_kv, N_kv, D_h), dtypes.half)
  sel_pools = _p(s0 + 2, (1, T_pad, K_pools), dtypes.int32) if sparse else None
  sp_s = s0 + (3 if sparse else 2)
  sp, vtok = (_unbind(_v(sp_s, "start_pos")) + pos_off).maximum(0), _vtok(T_pad, sp_s + 1)
  tok, h_gs, c = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(H_kv * g_split, 1, AxisType.GLOBAL), UOp.range(C, 2, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 3, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_v, h_kv, gs = tok < vtok, h_gs // g_split, h_gs % g_split
  h_base = h_kv * G + gs * G_sub
  f0, fneg = UOp.const(0.0, dtypes.float32), UOp.const(-1e30, dtypes.float32)
  scale_l2 = UOp.const(LOG2E * (D_h ** -0.5), dtypes.float32)

  q_reg = UOp.alloc((G_sub, e4, 2), dtypes.uint32, addrspace=AddrSpace.REG)
  gq, eq = UOp.range(G_sub, 4), UOp.range(e4, 41)
  qv_u = _amd_load(q[0, h_base + gq, tok, lane * epl + eq * 4], 4).bitcast(dtypes.uint32)
  q_r = q_reg.after(UOp.group(q_reg[gq, eq, 0].store(qv_u[0]), q_reg[gq, eq, 1].store(qv_u[1])).end(eq, gq))

  m_r, l_r, o_r = (UOp.alloc((G_sub,), dtypes.float32, addrspace=AddrSpace.REG),
                   UOp.alloc((G_sub,), dtypes.float32, addrspace=AddrSpace.REG), _reg((G_sub, e4, 4), 0.0))
  gi0 = UOp.range(G_sub, 5)
  ml_init = UOp.group(m_r[gi0].store(fneg), l_r[gi0].store(f0)).end(gi0)

  q_pos = sp + tok
  if sel_pools is not None:
    n_comp, sp_cap = (q_pos + 1) // kpool, K_pools * kpool
    use_sp = n_comp > K_pools
    n_tot = use_sp.where(sp_cap + (q_pos + 1 - n_comp * kpool), q_pos + 1)
  else: n_tot = q_pos + 1
  per_c = (n_tot + C - 1) // C
  j_start = c * per_c
  j_end = (j_start + per_c).minimum(n_tot)
  n_it = is_v.where(((j_end - j_start).maximum(0) + waves - 1) // waves, UOp.const(0, dtypes.weakint))

  it = UOp.range(n_it, 6)
  j_cur = j_start + it * waves + wave
  if sel_pools is not None: kv_ok, kv_s = _qsa_slot(sel_pools, tok, j_cur, j_end, n_comp, sp_cap, use_sp, kpool, K_pools, N_p, N_kv)
  else: kv_ok, kv_s = (j_cur < j_end) & (j_cur < N_kv), j_cur.minimum(N_kv - 1)
  k_reg, v_reg = UOp.alloc((e4, 2), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((e4, 4), dtypes.float32, addrspace=AddrSpace.REG)
  ek = UOp.range(e4, 61)
  kvu = _amd_load(cache_kv[0, 0, h_kv, kv_s, lane * epl + ek * 4], 4).bitcast(dtypes.uint32)
  vvu = _amd_load(cache_kv[1, 0, h_kv, kv_s, lane * epl + ek * 4], 4)
  kv_ld = UOp.group(k_reg[ek, 0].store(kvu[0]), k_reg[ek, 1].store(kvu[1]),
                    *(v_reg[ek, j].store(vvu[j].float()) for j in range(4))).end(ek)
  kr, vr = k_reg.after(kv_ld), v_reg.after(kv_ld)

  gh = UOp.range(G_sub, 7)
  dot_r, ed = _reg((1,), 0.0, kv_ld, gh), UOp.range(e4, 71)
  dv = _fdot2(q_r[gh, ed, 1].load(), kr[ed, 1].load(), _fdot2(q_r[gh, ed, 0].load(), kr[ed, 0].load(), dot_r.after(ed)[0].load()))
  dot_done = dot_r[0].store(dv).end(ed)
  s_val = kv_ok.where(warp_reduce(dot_r.after(dot_done)[0].load(), full_wave=True, dpp=True) * scale_l2, fneg)
  m_old, l_old = m_r.after(ml_init, it)[gh].load(), l_r.after(ml_init, it)[gh].load()
  m_new = kv_ok.where(_fast_fmax(m_old, s_val), m_old)
  alpha, p_v = _fast_exp2(m_old - m_new), kv_ok.where(_fast_exp2(s_val - m_new), f0)
  o_in, eo = o_r.after(ml_init, it, kv_ld), UOp.range(e4, 72)
  o_upd = UOp.group(*(o_r[gh, eo, j].store(kv_ok.where(o_in[gh, eo, j].load() * alpha + p_v * vr[eo, j].load(),
                                                        o_in[gh, eo, j].load())) for j in range(4))).end(eo)
  loop_done = UOp.group(m_r[gh].store(m_new), l_r[gh].store(kv_ok.where(l_old * alpha + p_v, l_old)), o_upd).end(gh, it)

  ml_lds = UOp.alloc((G_sub, waves, 2), dtypes.float32, addrspace=AddrSpace.LOCAL)
  o_lds = UOp.alloc((G_sub, waves, D_h), dtypes.half, addrspace=AddrSpace.LOCAL)
  mf, lf, of = m_r.after(loop_done), l_r.after(loop_done), o_r.after(loop_done)
  g1, es = UOp.range(G_sub, 8), UOp.range(e4, 91)
  l_w = lf[g1].load()
  l_inv_w = (l_w > f0).where(l_w.reciprocal(), f0)
  b_all = UOp.group(
    ml_lds[g1, wave.valid(lane.eq(0)), 0].store(mf[g1].load()),
    ml_lds[g1, wave.valid(lane.eq(0)), 1].store(l_w),
    UOp.group(*(o_lds[g1, wave, lane * epl + es * 4 + j].store((of[g1, es, j].load() * l_inv_w).cast(dtypes.half))
                for j in range(4))).end(es)).end(g1).barrier()
  ml_r, or_l = ml_lds.after(b_all), o_lds.after(b_all)
  g2 = UOp.range((G_sub + waves - 1) // waves, 9)
  gi = g2 * waves + wave
  g_ok, gi_s = gi < G_sub, gi.minimum(G_sub - 1)
  w_m, w_l = UOp.range(waves, 10), UOp.range(waves, 11)
  gm = ml_r[gi_s, w_m, 0].load().reduce(w_m, arg=(Ops.MAX, 0))
  gl = (ml_r[gi_s, w_l, 1].load() * _fast_exp2(ml_r[gi_s, w_l, 0].load() - gm)).reduce(w_l, arg=(Ops.ADD, 0))
  inv_l, h_out, eo2 = (gl > f0).where(gl.reciprocal(), f0), h_base + gi_s, UOp.range(e4, 92)
  acc_e = [(or_l[gi_s, ww := UOp.range(waves, 93 + j), lane * epl + eo2 * 4 + j].load().float() *
            (ml_r[gi_s, ww, 1].load() * _fast_exp2(ml_r[gi_s, ww, 0].load() - gm))).reduce(ww, arg=(Ops.ADD, 0)) * inv_l for j in range(4)]
  out_row = tok * C + c if split else tok
  out_st = [UOp.group(*(out[0, h_out, out_row,
                            (lane * epl + eo2 * 4 + j).valid(g_ok)].store(is_v.where(acc_e[j], f0).cast(out.dtype)) for j in range(4))).end(eo2)]
  if stats is not None:
    ok_st = g_ok & lane.eq(0)
    out_st += [stats[0, h_out, out_row.valid(ok_st), 0].store(gm), stats[0, h_out, out_row.valid(ok_st), 1].store(gl)]
  return UOp.group(*out_st).end(g2).end(lane, wave, c, h_gs, tok).sink(arg=KernelInfo(name="qwen4_qsa_flash_part", opts_to_apply=()))

@functools.cache
def qsa_flash_combine(H:int, D_h:int, C:int, T_pad:int=1) -> UOp:
  assert 1 <= C <= 64 and D_h % 128 == 0
  out, partial = _p(0, (1, H, T_pad, D_h), dtypes.float32), _p(1, (1, H, T_pad * C, D_h), dtypes.half)
  stats = _p(2, (1, H, T_pad * C, 2), dtypes.float32)
  d_split = 2 if D_h % 256 == 0 else 1
  w_c = 8 if C >= 16 else 1
  d_sub = D_h // d_split
  epl = d_sub // 32
  e4 = epl // 4
  tok, wg = UOp.range(T_pad, 8, AxisType.GLOBAL), UOp.range(H * d_split, 0, AxisType.GLOBAL)
  wc, lane = UOp.range(w_c, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  h, ds, c_off = wg // d_split, wg % d_split, tok * C
  d_base = ds * d_sub + lane * epl
  f0, fneg = UOp.const(0.0, dtypes.float32), UOp.const(-1e30, dtypes.float32)
  c0_ok, c1_ok = lane < C, (lane + 32) < C
  c0_s, c1_s = lane.minimum(C - 1), (lane + 32).minimum(C - 1)
  m0, l0 = stats[0, h, c_off + c0_s, 0].load(), c0_ok.where(stats[0, h, c_off + c0_s, 1].load(), f0)
  m1, l1 = stats[0, h, c_off + c1_s, 0].load(), c1_ok.where(stats[0, h, c_off + c1_s, 1].load(), f0)
  gm = warp_reduce(_fast_fmax((l0 > f0).where(m0, fneg), (l1 > f0).where(m1, fneg)), Ops.MAX, full_wave=True, dpp=True)
  w0, w1 = (l0 > f0).where(l0 * _fast_exp2(m0 - gm), f0), (l1 > f0).where(l1 * _fast_exp2(m1 - gm), f0)
  gl = warp_reduce(w0 + w1, Ops.ADD, full_wave=True, dpp=True)
  inv_gl = (gl > f0).where(gl.reciprocal(), f0)
  wn0, wn1 = w0 * inv_gl, w1 * inv_gl
  c_steps = (C + w_c - 1) // w_c
  acc = _reg((epl,), 0.0)
  cs, ec = UOp.range(c_steps, 3), UOp.range(e4, 2)
  ci = wc + cs * w_c
  ci_ok, ci_s = ci < C, ci.minimum(C - 1)
  w_c_v = ci_ok.where((ci_s < 32).where(_ds_bpermute(ci_s.cast(dtypes.int32) << 2, wn0, inline=False),
                                        _ds_bpermute((ci_s - 32).maximum(0).cast(dtypes.int32) << 2, wn1, inline=False)), f0)
  pv = _amd_load(partial[0, h, c_off + ci_s, d_base + ec * 4], 4)
  cd = UOp.group(*(acc[ec * 4 + j].store(acc.after(cs, ec)[ec * 4 + j].load() + pv[j].float() * w_c_v) for j in range(4))).end(ec, cs)
  ar = acc.after(cd)
  if w_c == 1:
    eo_s = UOp.range(epl, 4)
    st = out[0, h, tok, d_base + eo_s].store(ar[eo_s].load()).end(eo_s)
  else:
    lds = UOp.alloc((w_c, d_sub), dtypes.float32, addrspace=AddrSpace.LOCAL)
    eo1 = UOp.range(epl, 5)
    lr = lds.after(lds[wc, lane * epl + eo1].store(ar[eo1].load()).end(eo1).barrier())
    tid, threads = wc * 32 + lane, w_c * 32
    it, wi = UOp.range((d_sub + threads - 1) // threads, 6), UOp.range(w_c, 7)
    dd = tid + it * threads
    dd_ok, dd_s = dd < d_sub, dd.minimum(d_sub - 1)
    st = out[0, h, tok, (ds * d_sub + dd_s).valid(dd_ok)].store(lr[wi, dd_s].load().reduce(wi, arg=(Ops.ADD, 0))).end(it)
  return st.end(lane, wc, wg, tok).sink(arg=KernelInfo(name="qwen4_qsa_flash_comb", opts_to_apply=()))

@functools.cache
def qsa_flash_wmma(H_kv:int, G:int, D_h:int, T_pad:int, N_kv:int, kpool:int, K_pools:int, N_p:int) -> UOp:
  assert 2 <= G <= 16 and D_h >= 128 and D_h % 128 == 0
  # RDNA3 2<=G<=16 WMMA QSA flash attention (prefill C=1): 4 waves (waves_n=2, waves_d=2), 32 KV tokens/round, <32KB LDS.
  H, d_blks = H_kv * G, D_h // 64
  out, q = _p(0, (1, H, T_pad, D_h), dtypes.float32), _p(1, (1, H, T_pad, D_h), dtypes.half)
  cache_kv, sel_pools = _p(2, (2, 1, H_kv, N_kv, D_h), dtypes.half), _p(3, (1, T_pad, K_pools), dtypes.int32)
  sp, vtok = _unbind(_v(4, "start_pos")).maximum(0), _vtok(T_pad, 5)
  TD_w, D_pad, D_u32_pad = d_blks * 2, D_h + 4, d_blks * 32 + 2
  f0, z32, zw = UOp.const(0.0, dtypes.float32), UOp.const(0, dtypes.uint32), UOp.const(0, dtypes.weakint)
  scale_l2 = UOp.const(LOG2E * (D_h ** -0.5), dtypes.float32)

  tok_raw, h_kv = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(H_kv, 1, AxisType.GLOBAL)
  is_v = tok_raw < vtok
  tok = is_v.where(vtok - 1 - tok_raw, tok_raw)
  wave_tot, lane = UOp.range(4, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  wn, wd, tid, lane_g, lane_c = wave_tot // 2, wave_tot % 2, wave_tot * WARP_SIZE + lane, lane // 16, lane % 16
  is_g0, h_base, td_base = lane_g.eq(0), h_kv * G, wd * TD_w
  q_u32, k_u32 = q.flatten().bitcast(dtypes.uint32), cache_kv.flatten().bitcast(dtypes.uint32)
  v_base_u32 = H_kv * N_kv * (d_blks * 32)

  q_lds = UOp.alloc((16 * D_pad,), dtypes.half, addrspace=AddrSpace.LOCAL)
  q_lds_u32 = q_lds.bitcast(dtypes.uint32).reshape(16, D_u32_pad)
  su_q, q_dstep = UOp.range(4, 10), UOp.range((d_blks + 3) // 4, 13)
  q_row = su_q * 4 + wave_tot
  q_off0 = ((h_base + q_row.minimum(G - 1)) * T_pad + tok) * (d_blks * 32)
  ql_u = q_dstep * 128 + lane * 4
  ok_qd = ql_u < (d_blks * 32)
  qv = _amd_load(q_u32[q_off0 + ql_u.minimum(d_blks * 32 - 4)], 4)
  q_st = UOp.group(*(q_lds_u32[q_row.valid(ok_qd), (ql_u + j).minimum(D_u32_pad - 1)].store(
    _cvt_pk_f16((h := qv[j].reshape((1,)).bitcast(dtypes.half))[0].float() * scale_l2, h[1].float() * scale_l2))
    for j in range(4))).end(q_dstep, su_q)

  q_pos = sp + tok
  n_comp, sp_cap = (q_pos + 1) // kpool, K_pools * kpool
  use_sp = n_comp > K_pools
  n_tot = use_sp.where(sp_cap + (q_pos + 1 - n_comp * kpool), q_pos + 1)
  n_rounds = is_v.where(((q_pos + 1).minimum(sp_cap + kpool - 1) + 31) // 32, zw)

  kv_lds = UOp.alloc((32 * D_pad,), dtypes.half, addrspace=AddrSpace.LOCAL)
  s_lds = UOp.alloc((2, 2, 8, WARP_SIZE), dtypes.float32, addrspace=AddrSpace.LOCAL)
  slot_lds, ok_lds = UOp.alloc((32,), dtypes.weakint, addrspace=AddrSpace.LOCAL), UOp.alloc((32,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  acc, m_i, l_i = _reg((TD_w, 8), 0.0), _reg((1,), -1e30), _reg((1,), 0.0)
  ms_reg, al_reg = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG), UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  S_reg_buf = UOp.alloc((8,), dtypes.float32, addrspace=AddrSpace.REG)
  P_half_buf, P_tmp_buf = UOp.alloc((4,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((16,), dtypes.half, addrspace=AddrSpace.REG)

  def fill_slots(rnd_v:UOp, dep:tuple[UOp, ...]) -> UOp:
    t32 = tid.minimum(31)
    kv_ok, kv_s = _qsa_slot(sel_pools, tok, rnd_v * 32 + t32, n_tot, n_comp, sp_cap, use_sp, kpool, K_pools, N_p, N_kv)
    en = tid < 32
    return UOp.group(slot_lds.after(*dep)[t32.valid(en)].store(kv_s), ok_lds.after(*dep)[t32.valid(en)].store(kv_ok.cast(dtypes.int32)))

  pre_b = UOp.group(q_st, fill_slots(zw, ())).barrier()
  Q_lds_u32 = q_lds.after(pre_b).bitcast(dtypes.uint32).reshape(16, D_u32_pad)

  rnd = UOp.range(n_rounds, 100)
  slot_r, ok_r = slot_lds.after(pre_b, rnd), ok_lds.after(pre_b, rnd)
  k_lds_u32 = kv_lds.after(pre_b, rnd).bitcast(dtypes.uint32).reshape(32, D_u32_pad)
  su_k, k_dstep = UOp.range(8, 101), UOp.range((d_blks + 3) // 4, 103)
  kr = su_k * 4 + wave_tot
  kl_u = k_dstep * 128 + lane * 4
  ok_kd = kl_u < (d_blks * 32)
  kb = (h_kv * N_kv + slot_r[kr].load()) * (d_blks * 32) + kl_u.minimum(d_blks * 32 - 4)
  kv4 = _amd_load(k_u32[kb], 4)
  b1 = UOp.group(*(k_lds_u32[kr.valid(ok_kd), (kl_u + j).minimum(D_u32_pad - 1)].store(kv4[j]) for j in range(4))).end(k_dstep, su_k).barrier()

  K_lds_u32 = kv_lds.after(b1).bitcast(dtypes.uint32).reshape(32, D_u32_pad)
  S_reg = S_reg_buf.after(S_reg_buf.after(b1).store(S_reg_buf.const_like(0.0)))
  k_s, k_row = UOp.range(TD_w, 130), wn * 16 + lane_c
  kk8 = (td_base + k_s) * 8
  k_f = UOp.stack(*(K_lds_u32[k_row, kk8 + j].load() for j in range(8))).bitcast(dtypes.half)
  q_f = UOp.stack(*(Q_lds_u32[lane_c, kk8 + j].load() for j in range(8))).bitcast(dtypes.half)
  qk_done = S_reg.store(UOp.wmma(k_f, q_f, S_reg.after(k_s), *WMMA_ARG)).end(k_s)
  e_s = UOp.range(8, 140, AxisType.UPCAST)
  b2 = s_lds.after(b1)[wn, wd, e_s, lane].store(S_reg.after(qk_done)[e_s].load()).end(e_s).barrier()

  e_m, peer_wd = UOp.range(8, 105, AxisType.UPCAST), wd ^ UOp.const(1, dtypes.weakint)
  s_tot = S_reg.after(b2)[e_m].load() + s_lds.after(b2)[wn, peer_wd, e_m, lane].load()
  s_cur_st = S_reg[e_m].store(ok_r[wn * 16 + e_m * 2 + lane_g].load().ne(0).where(s_tot, UOp.const(-math.inf, dtypes.float32))).end(e_m)
  S_cur = S_reg.after(s_cur_st)
  row_max = warp_reduce(_tree_fmax([S_cur[ei].load() for ei in range(8)]), Ops.MAX, masks=(16,), dpp=True)
  m_prev = m_i.after(rnd, b2)[0].load()
  m_new = _fast_fmax(m_prev, row_max)
  m_new_st = m_i[0].store(m_new)
  m_new_v = m_i.after(m_new_st)[0].load()
  m_safe = _fast_fmax(m_new_v, UOp.const(-1e30, dtypes.float32))
  ms_st = UOp.group(m_new_st, ms_reg.after(b2)[0].store(m_safe), al_reg.after(b2)[0].store(_fast_exp2(m_prev - m_safe)))
  ms_v, al_v = ms_reg.after(ms_st)[0].load(), al_reg.after(ms_st)[0].load()
  acc_p, td_a, e_a = acc.after(rnd, ms_st), UOp.range(TD_w, 120), UOp.range(8, 121, AxisType.UPCAST)
  acc_res = acc[td_a, e_a].store(acc_p[td_a, e_a].load() * al_v).end(e_a, td_a)
  ps_r, j_p = _reg((1,), 0.0, ms_st), UOp.range(4, 122)
  p0, p1 = _fast_exp2(S_cur[2 * j_p].load() - ms_v), _fast_exp2(S_cur[2 * j_p + 1].load() - ms_v)
  p_done = UOp.group(P_half_buf.after(ms_st)[j_p].store(_cvt_pk_f16(p0, p1)),
                     ps_r[0].store(ps_r.after(ms_st, j_p)[0].load() + (p0 + p1))).end(j_p)
  sm_done = UOp.group(
    acc_res, p_done,
    l_i[0].store(al_v * l_i.after(rnd, ms_st)[0].load() + warp_reduce(ps_r.after(p_done)[0].load(), Ops.ADD, masks=(16,), dpp=True)))

  # Order V load + b3_v barrier strictly after s_cur_st so all ok_lds/slot_lds reads complete before fill_slots(rnd + 1).
  # Stage V loads through v_reg, then upcast the store to v_lds_u32.
  v_lds_u32 = kv_lds.after(b2, s_cur_st).bitcast(dtypes.uint32)
  v_reg = UOp.alloc((d_blks, 4, 2), dtypes.uint32, addrspace=AddrSpace.REG)
  g4, c8 = lane // 8, lane % 8
  ra_i, rb_i = wn * 16 + g4 * 4 + wd, wn * 16 + g4 * 4 + 2 + wd
  sa_v, sb_v = slot_r[ra_i].load(), slot_r[rb_i].load()
  ok_a, ok_b = ok_r[ra_i].load().ne(0), ok_r[rb_i].load().ne(0)
  v_col_p, v_col_b = wn * 4 + wd * 2 + g4 // 2, g4 & 1
  k_hi = g4 >= 2
  su_v, q_v = UOp.range(d_blks, 102), UOp.range(4, 104)
  du = su_v * 32 + q_v * 8 + c8
  va_u = ok_a.where(k_u32[v_base_u32 + (h_kv * N_kv + sa_v) * (d_blks * 32) + du].load(), z32)
  vb_u = ok_b.where(k_u32[v_base_u32 + (h_kv * N_kv + sb_v) * (d_blks * 32) + du].load(), z32)
  p0_v = (va_u & UOp.const(0xffff, dtypes.uint32)) | ((vb_u & UOp.const(0xffff, dtypes.uint32)) << UOp.const(16, dtypes.uint32))
  p1_v = (va_u >> UOp.const(16, dtypes.uint32)) | (vb_u & UOp.const(0xffff0000, dtypes.uint32))
  v_ld = UOp.group(v_reg.after(b2, s_cur_st)[su_v, q_v, 0].store(k_hi.where(p1_v, p0_v)),
                   v_reg.after(b2, s_cur_st)[su_v, q_v, 1].store(k_hi.where(p0_v, p1_v))).end(q_v, su_v)
  vr, su_vs, q_vs = v_reg.after(v_ld), UOp.range(d_blks, 106, AxisType.UPCAST), UOp.range(4, 107, AxisType.UPCAST)
  col_s, d_ev = (v_col_p ^ c8) * 2 + v_col_b, (su_vs * 32 + q_vs * 8 + c8) * 2
  b3_v = UOp.group(v_lds_u32[(d_ev + k_hi.where(1, 0)) * 16 + col_s].store(vr[su_vs, q_vs, 0].load()),
                   v_lds_u32[(d_ev + k_hi.where(0, 1)) * 16 + col_s].store(vr[su_vs, q_vs, 1].load())).end(q_vs, su_vs).barrier()
  b3 = UOp.group(sm_done, b3_v)

  v_u32_r = kv_lds.after(b3_v).bitcast(dtypes.uint32)
  p_f = _r3_unpack_p(P_half_buf.after(b3), P_tmp_buf, is_g0, 155, b3)
  td_pv = UOp.range(TD_w, 150)
  d_row = (td_base + td_pv) * 16 + lane_c
  d_swz = (d_row >> 1) & 7
  v_f = UOp.stack(*(v_u32_r[d_row * 16 + ((wn * 4 + p_j) ^ d_swz) * 2 + b_j].load()
                    for p_j in range(4) for b_j in range(2))).bitcast(dtypes.half)
  pv_done = acc[td_pv].store(UOp.wmma(v_f, p_f, acc.after(b3)[td_pv], *WMMA_ARG)).end(td_pv)
  done = fill_slots(rnd + 1, (pv_done,)).barrier().end(rnd)

  acc_f, m_f, l_f = acc.after(done), m_i.after(done)[0].load(), l_i.after(done)[0].load()
  l_inv_w = (l_f > f0).where(l_f.reciprocal(), f0)
  o_lds, ml_lds = kv_lds.after(done), s_lds.after(done).reshape(2, 16, 32)
  ml_ok = wd.eq(0) & is_g0
  st_ml = UOp.group(ml_lds[wn, lane_c.valid(ml_ok), 0].store(m_f), ml_lds[wn, lane_c.valid(ml_ok), 1].store(l_f))
  td_w, e_w = UOp.range(TD_w, 290, AxisType.UPCAST), UOp.range(8, 291, AxisType.UPCAST)
  st_o = o_lds[(wn * 16 + lane_c) * D_h + (td_base + td_w) * 16 + e_w * 2 + lane_g].store(
    (acc_f[td_w, e_w].load() * l_inv_w).cast(dtypes.half)).end(e_w, td_w)
  b_epi = UOp.group(st_ml, st_o).barrier()
  o_r, ml_r = kv_lds.after(b_epi), s_lds.after(b_epi).reshape(2, 16, 32)
  g_o, d_o = UOp.range(4, 310), UOp.range(D_h // 32, 315)
  g_out, d_out = wave_tot * 4 + g_o, d_o * 32 + lane
  m0, l0, m1, l1 = ml_r[0, g_out, 0].load(), ml_r[0, g_out, 1].load(), ml_r[1, g_out, 0].load(), ml_r[1, g_out, 1].load()
  M_safe = _fast_fmax(_fast_fmax(m0, m1), UOp.const(-1e30, dtypes.float32))
  w0, w1 = _fast_exp2(m0 - M_safe) * l0, _fast_exp2(m1 - M_safe) * l1
  w_sum = w0 + w1
  inv_l = (w_sum > f0).where(w_sum.reciprocal(), f0)
  val = (w0 * o_r[g_out * D_h + d_out].load().float() + w1 * o_r[(16 + g_out) * D_h + d_out].load().float()) * inv_l
  return out[0, h_base + g_out.minimum(G - 1), tok, d_out.valid(g_out < G)].store(is_v.where(val, f0).cast(out.dtype)).end(
    d_o, g_o, lane, wave_tot, h_kv, tok_raw).sink(arg=KernelInfo(name="qwen4_qsa_flash_wmma", opts_to_apply=()))


# ******** MTP speculative decoding & recurrent state verify/commit kernels ********

@functools.cache
def gdn_conv_commit(H_k:int, H_v:int, D_h:int, K_conv:int, T_pad:int, *, qkv_dt:DType, qkv_stride:int=0) -> UOp:
  assert D_h % 32 == 0 and 2 <= K_conv <= 16, f"invalid gdn_conv_commit D_h={D_h} K_conv={K_conv}"
  conv_ch, hist, epl = (2 * H_k + H_v) * D_h, K_conv - 1, D_h // 32
  qs = qkv_stride or conv_ch
  conv_state, qkv, res = _p(0, (1, hist, conv_ch), dtypes.float32), _p(1, (1, T_pad, qs), qkv_dt), _p(2, (1, T_pad + 1), dtypes.int32)
  g, lane = UOp.range(2 * H_k + H_v, 0, AxisType.GLOBAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  n_acc = (res[0, T_pad].load().cast(dtypes.weakint) + 1).maximum(1).minimum(T_pad)
  st_reg, j_l, e_l = UOp.alloc((hist, epl), dtypes.float32, addrspace=AddrSpace.REG), UOp.range(hist, 1), UOp.range(epl, 2)
  ld = st_reg[j_l, e_l].store(conv_state[0, j_l, g * D_h + lane * epl + e_l].load()).end(e_l, j_l)
  st_r, j_u, e_u = st_reg.after(ld), UOp.range(hist, 3), UOp.range(epl, 4)
  idx, lc = n_acc + j_u, lane * epl + e_u
  val = (idx < hist).where(st_r[idx.minimum(hist - 1), e_u].load(),
                           qkv[0, (idx - hist).maximum(0).minimum(T_pad - 1), g * D_h + lc].load().float())
  return conv_state.after(ld)[0, j_u, g * D_h + lc].store(val).end(e_u, j_u, lane, g).sink(
    arg=KernelInfo(name="qwen4_gdn_conv_commit", opts_to_apply=()))

@functools.cache
def gdn_verify(H_k:int, H_v:int, D_k:int, D_v:int, T_pad:int) -> UOp:
  assert D_k % 32 == 0 and D_v % 4 == 0 and H_v % H_k == 0, f"invalid gdn_verify H_k={H_k} H_v={H_v} D_k={D_k} D_v={D_v}"
  r_blk, k_blks, v_tiles = 4, D_k // 32, D_v // 4
  core = _p(0, (1, H_v, T_pad, D_v), dtypes.float32)
  q, k, v = _p(1, (1, H_k, T_pad, D_k), dtypes.float32), _p(2, (1, H_k, T_pad, D_k), dtypes.float32), _p(3, (1, H_v, T_pad, D_v), dtypes.float32)
  beta, alpha, state = _p(4, (1, H_v, T_pad), dtypes.float32), _p(5, (1, H_v, T_pad, 1), dtypes.float32), _p(6, (1, H_v, D_v, D_k), dtypes.float32)
  wg, lane = UOp.range(H_v * v_tiles, 0, AxisType.GLOBAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  hv, row_base = wg // v_tiles, (wg % v_tiles) * r_blk
  hk = hv % H_k
  ci_u, r_init, tok_r = UOp.range(k_blks, 1, AxisType.UPCAST), UOp.range(r_blk, 2, AxisType.UPCAST), UOp.range(T_pad, 3)
  col = lane * k_blks + ci_u
  cur = UOp.alloc((r_blk, k_blks), dtypes.float32, addrspace=AddrSpace.REG)
  cur = cur.after(cur[r_init, ci_u].store(state[0, hv, row_base + r_init, col].load()).end(ci_u, r_init))
  kv_s, qv_s = k[0, hk, tok_r, col].load(), q[0, hk, tok_r, col].load()
  bv_s, av_s = beta[0, hv, tok_r].load(), alpha[0, hv, tok_r, 0].load()
  kqv_s = _warp_sum_safe((kv_s * qv_s).reduce(ci_u, arg=(Ops.ADD, 0)))
  stores: list[UOp] = []
  for r_i in range(r_blk):
    dec = cur.after(tok_r)[r_i, ci_u].load() * av_s
    delta = (v[0, hv, tok_r, row_base + r_i].load() - _warp_sum_safe((dec * kv_s).reduce(ci_u, arg=(Ops.ADD, 0)))) * bv_s
    q_red = _warp_sum_safe((dec * qv_s).reduce(ci_u, arg=(Ops.ADD, 0)))
    stores += [core[0, hv, tok_r, (row_base + r_i).valid(lane.eq(0))].store(q_red + delta * kqv_s),
               cur[r_i, ci_u].store(dec + delta * kv_s).end(ci_u)]
  return UOp.group(*stores).end(tok_r, lane, wg).sink(arg=KernelInfo(name="qwen4_gdn_verify", opts_to_apply=()))

@functools.cache
def gdn_commit(H_k:int, H_v:int, D_k:int, D_v:int, T_pad:int) -> UOp:
  assert D_k % 32 == 0 and D_v % 4 == 0 and H_v % H_k == 0, f"invalid gdn_commit H_k={H_k} H_v={H_v} D_k={D_k} D_v={D_v}"
  r_blk, k_blks, v_tiles = 4, D_k // 32, D_v // 4
  state = _p(0, (1, H_v, D_v, D_k), dtypes.float32)
  k, v = _p(1, (1, H_k, T_pad, D_k), dtypes.float32), _p(2, (1, H_v, T_pad, D_v), dtypes.float32)
  beta, alpha, res = _p(3, (1, H_v, T_pad), dtypes.float32), _p(4, (1, H_v, T_pad, 1), dtypes.float32), _p(5, (1, T_pad + 1), dtypes.int32)
  wg, lane = UOp.range(H_v * v_tiles, 0, AxisType.GLOBAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  hv, row_base = wg // v_tiles, (wg % v_tiles) * r_blk
  hk = hv % H_k
  n_acc = (res[0, T_pad].load().cast(dtypes.weakint) + 1).maximum(1).minimum(T_pad)
  ci_u, r_init = UOp.range(k_blks, 1, AxisType.UPCAST), UOp.range(r_blk, 2, AxisType.UPCAST)
  tok_r, r_out = UOp.range(T_pad, 3), UOp.range(r_blk, 4, AxisType.UPCAST)
  col = lane * k_blks + ci_u
  cur = UOp.alloc((r_blk, k_blks), dtypes.float32, addrspace=AddrSpace.REG)
  ld = cur[r_init, ci_u].store(state[0, hv, row_base + r_init, col].load()).end(ci_u, r_init)
  cur = cur.after(ld)
  do_t = tok_r < n_acc
  kv_s, bv_s, av_s = k[0, hk, tok_r, col].load(), beta[0, hv, tok_r].load(), alpha[0, hv, tok_r, 0].load()
  stores: list[UOp] = []
  for r_i in range(r_blk):
    old_c = cur.after(tok_r)[r_i, ci_u].load()
    dec = old_c * av_s
    delta = (v[0, hv, tok_r, row_base + r_i].load() - _warp_sum_safe((dec * kv_s).reduce(ci_u, arg=(Ops.ADD, 0)))) * bv_s
    stores.append(cur[r_i, ci_u].store(do_t.where(dec + delta * kv_s, old_c)).end(ci_u))
  done = UOp.group(*stores).end(tok_r)
  return state.after(ld)[0, hv, row_base + r_out, col].store(cur.after(done)[r_out, ci_u].load()).end(ci_u, r_out, lane, wg).sink(
    arg=KernelInfo(name="qwen4_gdn_commit", opts_to_apply=()))

@functools.cache
def mtp_eh_norm_cat(C:int, D:int, T_pad:int, *, eps:float, e_dt:DType, h_dt:DType, we_dt:DType, wh_dt:DType, out_dt:DType) -> UOp:
  assert D % 4 == 0, f"mtp_eh_norm_cat requires D % 4 == 0, got {D}"
  out = _p(0, (1, T_pad * C, 2 * D), out_dt)
  e_in, h_in = _p(1, (1, T_pad, D), e_dt), _p(2, (1, T_pad, C, D), h_dt)
  w_e, w_h = _p(3, (D,), we_dt), _p(4, (C * D,), wh_dt)
  vtok, n4 = _vtok(T_pad, 5), D // 4
  waves = min(8, max(1, (n4 + 31) // 32))
  threads, steps = waves * 32, (n4 + waves * 32 - 1) // (waves * 32)
  tok = UOp.range(T_pad, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, is_v, z = wave * 32 + lane, tok < vtok, UOp.const(0.0, dtypes.float32)
  lds_e = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  lds_h = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  buf_e = UOp.alloc((steps, 4), dtypes.float32, addrspace=AddrSpace.REG)
  buf_h = UOp.alloc((C, steps, 4), dtypes.float32, addrspace=AddrSpace.REG)
  sse, ssh, s1 = _reg((1,), 0.0), _reg((1,), 0.0), UOp.range(steps, 3)
  ok1, d1 = (i1 := tid + s1 * threads) < n4, i1.minimum(n4 - 1) * 4
  ev = _amd_load(e_in[0, tok, d1], 4)
  en = [is_v.where(ev[j].float(), z) for j in range(4)]
  h_ops: list[UOp] = []
  h_sq = z
  for ci in range(C):
    hv = _amd_load(h_in[0, tok, ci, d1], 4)
    hn = [is_v.where(hv[j].float(), z) for j in range(4)]
    h_ops.extend(buf_h[ci, s1, j].store(hn[j]) for j in range(4))
    h_sq = h_sq + (hn[0]*hn[0] + hn[1]*hn[1] + hn[2]*hn[2] + hn[3]*hn[3])
  p1 = UOp.group(
    *(buf_e[s1, j].store(en[j]) for j in range(4)), *h_ops,
    sse[0].store(sse.after(s1)[0].load() + ok1.where(en[0]*en[0] + en[1]*en[1] + en[2]*en[2] + en[3]*en[3], z)),
    ssh[0].store(ssh.after(s1)[0].load() + ok1.where(h_sq, z))).end(s1)
  tote, dep_e = _block_sum(sse.after(p1)[0].load(), wave, lane, waves, lds_e, 4, p1)
  toth, dep_h = _block_sum(ssh.after(p1)[0].load(), wave, lane, waves, lds_h, 5, p1)
  inv_e = (tote * UOp.const(1.0 / D, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()
  inv_h = (toth * UOp.const(1.0 / (C * D), dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()
  be, bh, s2 = buf_e.after(*dep_e, *dep_h), buf_h.after(*dep_e, *dep_h), UOp.range(steps, 6)
  ok2, d2 = (i2 := tid + s2 * threads) < n4, i2.minimum(n4 - 1) * 4
  we2 = _amd_load(w_e[d2], 4)
  out_ops: list[UOp] = []
  for ci in range(C):
    wh2, row = _amd_load(w_h[ci * D + d2], 4), tok * C + ci
    out_ops.extend(out[0, row, (d2 + j).valid(ok2)].store(is_v.where(be[s2, j].load() * inv_e * we2[j].float(), z).cast(out_dt)) for j in range(4))
    out_ops.extend(out[0, row, (D + d2 + j).valid(ok2)].store(
      is_v.where(bh[ci, s2, j].load() * inv_h * wh2[j].float(), z).cast(out_dt)) for j in range(4))
  return UOp.group(*out_ops).end(s2, lane, wave, tok).sink(arg=KernelInfo(name="qwen4_mtp_eh_norm_cat", opts_to_apply=()))

@functools.cache
def kv_norm_rope_store(H_kv:int, D_h:int, R_d:int, T_pad:int, N_phys:int, F_len:int, *,
                       eps:float, k_dt:DType, v_dt:DType, wk_dt:DType, pos_off:int=0) -> UOp:
  assert D_h % 64 == 0 and R_d % 2 == 0 and R_d <= D_h, f"invalid kv_norm_rope_store D_h={D_h} R_d={R_d}"
  cache_kv = _p(0, (2, 1, H_kv, N_phys, D_h), dtypes.half)
  k_in, v_in = _p(1, (1, T_pad, H_kv * D_h), k_dt), _p(2, (1, T_pad, H_kv * D_h), v_dt)
  w_k, freqs = _p(3, (D_h,), wk_dt), _p(4, (F_len, max(R_d, 2)), dtypes.float32)
  sp, vtok, pairs, half_r = _unbind(_vs(5, "start_pos")) + pos_off, _vtok(T_pad, 6), D_h // 64, R_d // 2
  tok, kh = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(H_kv, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_v, pos_raw, z0 = tok < vtok, sp + tok, UOp.const(0.0, dtypes.float32)
  pos = pos_raw.maximum(0)
  p_reg, ss = UOp.alloc((pairs, 2), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0)
  p1 = UOp.range(pairs, 2)
  pair1 = p1 * 32 + lane
  in_r1 = pair1 < half_r
  d0_1, d1_1 = in_r1.where(pair1, pair1 * 2), in_r1.where(pair1 + half_r, pair1 * 2 + 1)
  ev1 = is_v.where(k_in[0, tok, kh * D_h + d0_1].load().float(), z0)
  od1 = is_v.where(k_in[0, tok, kh * D_h + d1_1].load().float(), z0)
  ld = UOp.group(p_reg[p1, 0].store(ev1), p_reg[p1, 1].store(od1),
                 ss[0].store(ss.after(p1)[0].load() + ev1 * ev1 + od1 * od1)).end(p1)
  inv = (warp_reduce(ss.after(ld)[0].load(), full_wave=True, dpp=True) * UOp.const(1.0 / D_h, dtypes.float32) +
         UOp.const(eps, dtypes.float32)).rsqrt()
  p_r, p2 = p_reg.after(ld), UOp.range(pairs, 3)
  pair2 = p2 * 32 + lane
  in_r2 = pair2 < half_r
  d0_2, d1_2 = in_r2.where(pair2, pair2 * 2), in_r2.where(pair2 + half_r, pair2 * 2 + 1)
  e_n, o_n = p_r[p2, 0].load() * inv * w_k[d0_2].load().float(), p_r[p2, 1].load() * inv * w_k[d1_2].load().float()
  if R_d > 0:
    f_row, p_f = pos.minimum(F_len - 1), pair2.minimum(half_r - 1)
    c_v, s_v = freqs[f_row, p_f].load(), freqs[f_row, half_r + p_f].load()
    e_f, o_f = in_r2.where(e_n * c_v - o_n * s_v, e_n), in_r2.where(o_n * c_v + e_n * s_v, o_n)
  else: e_f, o_f = e_n, o_n
  kv_slot, is_kv = pos.minimum(N_phys - 1), is_v & (pos_raw >= 0) & (pos_raw < N_phys)
  st = UOp.group(
    cache_kv[0, 0, kh, kv_slot, d0_2.valid(is_kv)].store(e_f.cast(dtypes.half)),
    cache_kv[0, 0, kh, kv_slot, d1_2.valid(is_kv)].store(o_f.cast(dtypes.half)),
    cache_kv[1, 0, kh, kv_slot, d0_2.valid(is_kv)].store(v_in[0, tok, kh * D_h + d0_2].load().cast(dtypes.half)),
    cache_kv[1, 0, kh, kv_slot, d1_2.valid(is_kv)].store(v_in[0, tok, kh * D_h + d1_2].load().cast(dtypes.half))).end(p2)
  return st.end(lane, kh, tok).sink(arg=KernelInfo(name="qwen4_kv_norm_rope_store", opts_to_apply=()))

@functools.cache
def qsa_k_store(D_i:int, T_pad:int, N_kg:int, *, ik_dt:DType, pos_off:int=0) -> UOp:
  assert D_i % 32 == 0, f"qsa_k_store requires D_i % 32 == 0, got {D_i}"
  cache_kg, ik_in = _p(0, (1, N_kg, D_i), dtypes.half), _p(1, (1, T_pad, D_i), ik_dt)
  sp, vtok, epl = _unbind(_vs(2, "start_pos")) + pos_off, _vtok(T_pad, 3), D_i // 32
  tok, lane = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  pos_raw = sp + tok
  is_k, kg_slot = (tok < vtok) & (pos_raw >= 0) & (pos_raw < N_kg), pos_raw.maximum(0).minimum(N_kg - 1)
  ek = UOp.range(epl, 1)
  d = lane * epl + ek
  return cache_kg[0, kg_slot, d.valid(is_k)].store(ik_in[0, tok, d].load().cast(dtypes.half)).end(ek, lane, tok).sink(
    arg=KernelInfo(name="qwen4_qsa_k_store", opts_to_apply=()))
