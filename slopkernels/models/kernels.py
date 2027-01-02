from __future__ import annotations
import functools, math
from typing import Callable
from tinygrad import UOp
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, ParamArg
from slopkernels.src.amd import (LOG2E, WARP_SIZE, WMMA_ARG, _amd_byte_perm, _amd_fdot2, _amd_load, _argmax_kernel, _fast_exp2,
                                 _lane_xor, _nat, _reg, _unbind, warp_reduce)
from slopkernels.src.amd_gguf import (_DOT_U8_QUANTS, _R3_B_STRIDES, _R3_FAST_B_QUANTS, _WMMA_TBL_QUANTS, IQ3_XXS, IQ4_XS, Q4_K, Q5_K, Q8_0,
                                      _direct_group_dot_fn, _gemv_base, _load_grid_lds, _load_x_32, _qraw, _r3_dequant_b_q, _r3_load_b_q)

_GRID_LEN = {16: 512, 17: 1024, 18: 256, 19: 4096, 21: 512, 22: 2048}

def _p(slot:int, shape:tuple[int, ...], dt:DType) -> UOp: return UOp.param(slot, dt, shape)
def _v(slot:int, name:str) -> UOp:
  return UOp.variable(name, 0, 1 << 20).replace(arg=ParamArg(slot, dtypes.weakint, (0, 1 << 20), name, AddrSpace.ALU, None))
def _vtok(T_pad:int, slot:int) -> UOp:
  return UOp.const(1, dtypes.weakint) if T_pad == 1 else _unbind(_v(slot, "valid_tokens")).minimum(T_pad).maximum(1)

def _block_sum(val:UOp, wave:UOp, lane:UOp, waves:int, lds:UOp|None, rid:int, dep:UOp) -> tuple[UOp, tuple[UOp, ...]]:
  wsum = warp_reduce(val, full_wave=True, dpp=True)
  if lds is None: return wsum, (dep,)
  b = lds[wave.valid(lane.eq(0))].store(wsum).barrier()
  wi = UOp.range(waves, rid)
  return lds.after(b)[wi].load().reduce(wi, arg=(Ops.ADD, 0)), (dep, b)

def _dequant_group(raw:UOp, grid_use:UOp, qt:int, row_id:UOp, grp:UOp, dim:int, lane:UOp, deps:tuple[UOp, ...],
                   out_fn:Callable[[UOp, int, list[UOp]], UOp]) -> UOp:
  wr, sc_r = UOp.alloc((16,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG)
  rq = _qraw(raw, qt)
  base = _gemv_base(qt, rq.dtype.itemsize, row_id, grp, UOp.const(1, dtypes.weakint), UOp.const(dim, dtypes.weakint),
                    UOp.const(0, dtypes.weakint), None)
  fill_done = _direct_group_dot_fn(rq, base, grp % 8, qt, grid_use, wr, sc_r, stream_w=False, lane=lane, deps=deps, dpp=False)
  wr_r, sc_v = wr.after(fill_done), sc_r.after(fill_done)
  if qt in _DOT_U8_QUANTS:
    jd, c1024 = UOp.range(8, 31), UOp.const(1024.0, dtypes.float32)
    w_u = wr_r[jd].load()
    a_u, b_u = (jd < 4).where(sc_v[0].load(), sc_v[1].load()), (jd < 4).where(sc_v[2].load(), sc_v[3].load())
    vs = [(c1024 + ((w_u >> (8 * k)) & 255).float()) * a_u + b_u for k in range(4)]
    return out_fn(jd, 4, vs).end(jd, *reversed(deps))
  jd = UOp.range(16, 36)
  h2 = wr_r[jd].load().reshape((1,)).bitcast(dtypes.half)
  a_h = (jd < 8).where(sc_v[0].load(), sc_v[1].load())
  return out_fn(jd, 2, [h2[0].float() * a_h, h2[1].float() * a_h]).end(jd, *reversed(deps))

@functools.cache
def embd_norm(dim:int, T_pad:int, qt:int, raw_bytes:int, vocab_size:int, *, eps:float, w_dt:DType, h_dt:DType, norm_x:bool=True) -> UOp:
  assert dim % 32 == 0, f"embd_norm requires dim % 32 == 0, got {dim}"
  x_out, h_out = _p(0, (1, T_pad, dim), dtypes.float32), _p(1, (1, T_pad, dim), h_dt)
  raw, grid = _p(2, (raw_bytes,), dtypes.uint8), _p(3, (_GRID_LEN.get(qt, 1),), dtypes.uint32)
  tokens, w_attn = _p(4, (1, T_pad), dtypes.int32), _p(5, (dim,), w_dt)
  groups = dim // 32
  waves = min(8, max(1, (groups + 31) // 32))
  threads, steps = waves * 32, (groups + waves * 32 - 1) // (waves * 32)
  tok = UOp.range(_vtok(T_pad, 6), 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, tok_raw = wave * 32 + lane, tokens[0, tok].load().cast(dtypes.weakint)
  tok_ok, tok_id = (tok_raw >= 0) & (tok_raw < vocab_size), tok_raw.maximum(0).minimum(vocab_size - 1)
  grid_use = _load_grid_lds(grid, qt, tid, threads) if qt == IQ3_XXS else grid
  ss1, z = _reg((1,), 0.0), UOp.const(0.0, dtypes.float32)

  s1 = UOp.range(steps, 5)
  grp_raw = tid + s1 * threads
  ok_g, grp = grp_raw < groups, grp_raw.minimum(groups - 1)
  r_ok = UOp.range(ok_g.cast(dtypes.weakint), 6)
  def _embd_store(jd:UOp, stride:int, vs:list[UOp]) -> UOp:
    vs0 = [tok_ok.where(v, z) for v in vs]
    return UOp.group(
      *(x_out[0, tok, grp * 32 + jd * stride + k].store(vs0[k]) for k in range(stride)),
      ss1[0].store(functools.reduce(lambda a, b: a + b, (v * v for v in vs0), ss1.after(s1, r_ok, jd)[0].load())))
  p1 = _dequant_group(raw, grid_use, qt, tok_id, grp, dim, lane, (s1, r_ok), _embd_store)
  lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  tot1, dep1 = _block_sum(ss1.after(p1)[0].load(), wave, lane, waves, lds, 40, p1)
  mean1 = tot1 * UOp.const(1.0 / dim, dtypes.float32)
  inv1 = (mean1 + UOp.const(eps, dtypes.float32)).rsqrt()

  x_r1, s2, k2 = x_out.after(*dep1), UOp.range(steps, 41), UOp.range(8, 42)
  g2_raw = tid + s2 * threads
  ok2, g2 = g2_raw < groups, g2_raw.minimum(groups - 1)
  d2 = g2 * 32 + k2 * 4
  xv2, wa2 = _amd_load(x_r1[0, tok, d2], 4), _amd_load(w_attn[d2], 4)
  xn = [tok_ok.where(xv2[j] * inv1, z) for j in range(4)]
  if norm_x:
    inv2 = (mean1 * inv1 * inv1 + UOp.const(eps, dtypes.float32)).rsqrt()
    p2 = UOp.group(*(x_r1[0, tok, (d2 + j).valid(ok2)].store(xn[j]) for j in range(4)),
                   *(h_out[0, tok, (d2 + j).valid(ok2)].store((xn[j] * inv2 * wa2[j].float()).cast(h_dt)) for j in range(4))).end(k2, s2)
    return p2.end(lane, wave, tok).sink(arg=KernelInfo(name="embd_norm", opts_to_apply=()))
  p2 = UOp.group(*(h_out[0, tok, (d2 + j).valid(ok2)].store((xn[j] * wa2[j].float()).cast(h_dt)) for j in range(4))).end(k2, s2)
  return UOp.group(p1, p2).end(lane, wave, tok).sink(arg=KernelInfo(name="embd_norm", opts_to_apply=()))

@functools.cache
def dual_quant_gemv(out_features:int, in_features:int, qt0:int, raw_bytes0:int, qt1:int, raw_bytes1:int, *,
                    do_swiglu:bool, stream_w:bool=False) -> UOp:
  assert in_features % 32 == 0, f"dual_quant_gemv requires in_features % 32 == 0, got {in_features}"
  s0 = 1 if do_swiglu else 2
  out0, out1 = _p(0, (1, 1, out_features), dtypes.float32), None if do_swiglu else _p(1, (1, 1, out_features), dtypes.float32)
  raw0, raw1, x = _p(s0, (raw_bytes0,), dtypes.uint8), _p(s0 + 1, (raw_bytes1,), dtypes.uint8), _p(s0 + 2, (1, 1, in_features), dtypes.float32)
  grid0, grid1 = _p(s0 + 3, (_GRID_LEN.get(qt0, 1),), dtypes.uint32), _p(s0 + 4, (_GRID_LEN.get(qt1, 1),), dtypes.uint32)
  group_count = in_features // 32
  rpw = 2 if in_features > 1024 and out_features >= 1024 and out_features % 2 == 0 else 1
  k_waves = (group_count + 31) // 32
  k_steps = (k_waves + 7) // 8
  waves_k = 1 if in_features <= 1024 else (k_waves + k_steps - 1) // k_steps
  lanes_k = (8 if waves_k == 1 and group_count <= 8 and out_features % (4 * rpw) == 0 else
             16 if waves_k == 1 and group_count <= 16 and out_features % (2 * rpw) == 0 else 32)
  opw, threads = 32 // lanes_k, waves_k * 32
  wg_rows = opw * rpw
  assert out_features % wg_rows == 0, f"out_features={out_features} must be divisible by wg_rows={wg_rows}"
  row_blks, steps = out_features // wg_rows, (group_count + waves_k * lanes_k - 1) // (waves_k * lanes_k)
  rb = UOp.range(row_blks, 0, AxisType.GLOBAL)
  lane, wave_k = UOp.range(WARP_SIZE, -1, AxisType.WARP), UOp.range(waves_k, 1, AxisType.LOCAL)
  tid, sub_l, which = wave_k * 32 + lane, lane % lanes_k, lane // lanes_k
  row_base = (rb * opw + which) * rpw
  g0_use = _load_grid_lds(grid0, qt0, tid, threads) if qt0 == IQ3_XXS else grid0
  g1_use = g0_use if qt1 == qt0 else (_load_grid_lds(grid1, qt1, tid, threads) if qt1 == IQ3_XXS else grid1)
  ones_h2, z, log2e = UOp.const(0x3c003c00, dtypes.uint32), UOp.const(0.0, dtypes.float32), UOp.const(LOG2E, dtypes.float32)
  c6400, sel_lo, sel_hi = UOp.const(0x64006400, dtypes.uint32), UOp.const(0x05010500, dtypes.uint32), UOp.const(0x05030502, dtypes.uint32)
  acc = UOp.alloc((rpw, 2), dtypes.float32, addrspace=AddrSpace.REG)
  acc = acc.after(acc.store(acc.const_like(0.0)))

  s = UOp.range(steps, 5)
  grp_raw = sub_l + (wave_k + s * waves_k) * lanes_k
  valid_g, grp = grp_raw < group_count, grp_raw.minimum(group_count - 1)
  need_xs = (qt0 in _DOT_U8_QUANTS) or (qt1 in _DOT_U8_QUANTS)
  xh_v, xs0_v, xs1_v = _load_x_32(x.reshape((1, in_features)), UOp.const(0, dtypes.weakint), grp, ones_h2, z, need_xs, deps=(s,))
  r_i = UOp.range(rpw, 26)
  wr, sc_r = UOp.alloc((16,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG)
  d0r, d1r = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG), UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)

  def _dot_side(raw_p:UOp, qt:int, g_use:UOp, idx:int, rid:int, fill_rid:int, dep:tuple[UOp, ...]) -> UOp:
    rq = _qraw(raw_p, qt)
    base = _gemv_base(qt, rq.dtype.itemsize, row_base + r_i, grp, UOp.const(out_features, dtypes.weakint),
                      UOp.const(in_features, dtypes.weakint), UOp.const(0, dtypes.weakint), None)
    fill_done = _direct_group_dot_fn(rq, base, grp % 8, qt, g_use, wr, sc_r, stream_w=stream_w and qt in (Q4_K, Q5_K, Q8_0, IQ4_XS),
                                     lane=lane, deps=dep, dpp=True, fill_rid=fill_rid)
    wr_r, sc_v = wr.after(fill_done), sc_r.after(fill_done)
    d0i, d1i = d0r.after(d0r.after(*dep, fill_done)[0].store(z)), d1r.after(d1r.after(*dep, fill_done)[0].store(z))
    if qt in _DOT_U8_QUANTS:
      jd = UOp.range(4, rid + 1)
      w0, w1 = wr_r[jd].load(), wr_r[jd + 4].load()
      d0 = _amd_fdot2(_amd_byte_perm(c6400, w0, sel_hi), xh_v[jd * 2 + 1].load(),
                      _amd_fdot2(_amd_byte_perm(c6400, w0, sel_lo), xh_v[jd * 2].load(), d0i.after(jd)[0].load()))
      d1 = _amd_fdot2(_amd_byte_perm(c6400, w1, sel_hi), xh_v[jd * 2 + 9].load(),
                      _amd_fdot2(_amd_byte_perm(c6400, w1, sel_lo), xh_v[jd * 2 + 8].load(), d1i.after(jd)[0].load()))
      dot_done = UOp.group(d0i[0].store(d0), d1i[0].store(d1)).end(jd)
    else:
      jd = UOp.range(8, rid + 3)
      dot_done = UOp.group(d0i[0].store(_amd_fdot2(wr_r[jd].load(), xh_v[jd].load(), d0i.after(jd)[0].load())),
                           d1i[0].store(_amd_fdot2(wr_r[jd + 8].load(), xh_v[jd + 8].load(), d1i.after(jd)[0].load()))).end(jd)
    dot_val = (d0i.after(dot_done)[0].load() * sc_v[0].load() + d1i.after(dot_done)[0].load() * sc_v[1].load() +
               sc_v[2].load() * xs0_v + sc_v[3].load() * xs1_v)
    return acc[r_i, idx].store(acc.after(*dep)[r_i, idx].load() + valid_g.where(dot_val, z))

  ug = _dot_side(raw0, qt0, g0_use, 0, 34, 33, (s, r_i))
  sb = _nat("({{ __builtin_amdgcn_sched_barrier(0); (int)({0}); }})", dtypes.int32, UOp.const(0, dtypes.int32), inline=False).after(ug)
  uu = _dot_side(raw1, qt1, g1_use, 1, 40, 45, (s, r_i, sb))
  acc_done = acc.after(UOp.group(ug, uu).end(r_i, s))

  def _red_sub(v:UOp) -> UOp:
    if lanes_k > 16: v = v + _lane_xor(v, 16, dpp=True)
    if lanes_k > 8: v = v + _lane_xor(v, 8, dpp=True)
    return warp_reduce(v, masks=(4, 2, 1), dpp=True)

  def _store_pair(row_u:UOp, ok:UOp, g:UOp, u:UOp) -> UOp:
    if do_swiglu: return out0[0, 0, row_u.valid(ok)].store(g * (UOp.const(1.0, dtypes.float32) + _fast_exp2(-g * log2e)).reciprocal() * u)
    assert out1 is not None
    return UOp.group(out0[0, 0, row_u.valid(ok)].store(g), out1[0, 0, row_u.valid(ok)].store(u))

  if waves_k == 1:
    r_o = UOp.range(rpw, 27)
    st = _store_pair(row_base + r_o, sub_l.eq(0), _red_sub(acc_done[r_o, 0].load()), _red_sub(acc_done[r_o, 1].load())).end(r_o)
  else:
    r_s, r_o = UOp.range(rpw, 28), UOp.range(rpw, 32)
    w_lds = UOp.alloc((rpw, 2, waves_k), dtypes.float32, addrspace=AddrSpace.LOCAL)
    w_lds_r = w_lds.after(UOp.group(
      w_lds[r_s, 0, wave_k.valid(sub_l.eq(0))].store(_red_sub(acc_done[r_s, 0].load())),
      w_lds[r_s, 1, wave_k.valid(sub_l.eq(0))].store(_red_sub(acc_done[r_s, 1].load()))).end(r_s).barrier())
    wk_g, wk_u = UOp.range(waves_k, 12), UOp.range(waves_k, 13)
    g_tot = w_lds_r[r_o, 0, wk_g].load().reduce(wk_g, arg=(Ops.ADD, 0))
    u_tot = w_lds_r[r_o, 1, wk_u].load().reduce(wk_u, arg=(Ops.ADD, 0))
    st = _store_pair(row_base + r_o, wave_k.eq(0) & sub_l.eq(0), g_tot, u_tot).end(r_o)
  return st.end(lane, wave_k, rb).sink(arg=KernelInfo(name="dual_quant_gemv", opts_to_apply=()))

@functools.cache
def dual_quant_swiglu_t16(out_features:int, in_features:int, qt0:int, raw_bytes0:int, qt1:int, raw_bytes1:int, *, out_dt:DType) -> UOp:
  """RDNA3 fused dual quantized T=16 FP16 WMMA + SwiGLU (waves 0..3 load W0, waves 4..7 load W1)."""
  assert out_features >= 16 and out_features % 16 == 0 and in_features >= 256 and in_features % 256 == 0
  assert qt0 in _R3_FAST_B_QUANTS and qt1 in _R3_FAST_B_QUANTS
  out0 = _p(0, (1, 16, out_features), out_dt)
  raw0, raw1 = _p(1, (raw_bytes0,), dtypes.uint8), _p(2, (raw_bytes1,), dtypes.uint8)
  x = _p(3, (1, 16, in_features), dtypes.half)
  grid0, grid1 = _p(4, (_GRID_LEN.get(qt0, 1),), dtypes.uint32), _p(5, (_GRID_LEN.get(qt1, 1),), dtypes.uint32)

  x_u32 = x.flatten().bitcast(dtypes.uint32)
  n_blks, total_kt = out_features // 16, in_features // 256
  gid = UOp.range(n_blks, 0, AxisType.GLOBAL)
  lane, wave = UOp.range(WARP_SIZE, -1, AxisType.WARP), UOp.range(8, 2, AxisType.LOCAL)
  tid, col, lg = wave * 32 + lane, lane % 16, lane // 16

  g0_lds = _load_grid_lds(grid0, qt0, tid, 256, expand_iq3s=True) if qt0 in _WMMA_TBL_QUANTS else None
  g1_lds = g0_lds if qt1 == qt0 else (_load_grid_lds(grid1, qt1, tid, 256, expand_iq3s=True) if qt1 in _WMMA_TBL_QUANTS else None)

  B_raw = UOp.alloc((8192,), dtypes.half, addrspace=AddrSpace.LOCAL)
  B_h2, B_h = B_raw.reshape(2, 16, 32, 4, 2), B_raw.reshape(2, 16, 32, 8)
  acc0, acc1 = UOp.alloc((8,), dtypes.float32, addrspace=AddrSpace.REG), UOp.alloc((8,), dtypes.float32, addrspace=AddrSpace.REG)
  acc0, acc1 = acc0.after(acc0.store(acc0.const_like(0.0))), acc1.after(acc1.store(acc1.const_like(0.0)))

  which, loc_tid = tid // 128, tid % 128
  bn_i, sub = loc_tid // 8, loc_tid % 8
  in_f_u, gn = UOp.const(in_features, dtypes.weakint), gid * 16 + bn_i
  st0, st1 = _R3_B_STRIDES[qt0], _R3_B_STRIDES[qt1]
  reg0 = UOp.alloc((1, st0), dtypes.uint32, addrspace=AddrSpace.REG)
  reg1 = reg0 if qt0 == qt1 else UOp.alloc((1, st1), dtypes.uint32, addrspace=AddrSpace.REG)
  rq0, rq1 = _qraw(raw0, qt0), _qraw(raw1, qt1)
  z_bi, exact_q = UOp.const(0, dtypes.weakint), UOp.const(False, dtypes.bool)

  def _ld_b(kt_v:UOp, dep:tuple[UOp, ...], rid:int) -> UOp:
    gbg, ops_w = kt_v * 8 + sub, []
    for wi, q, rq, rg, st_n in ((0, qt0, rq0, reg0, st0), (1, qt1, rq1, reg1, st1)):
      rw = UOp.range(which.eq(wi).cast(dtypes.weakint), rid + wi)
      vs = _r3_load_b_q(q, rq, gn, gbg, in_f_u)
      ops_w.append(UOp.group(*(rg.after(*dep, rw)[z_bi, j].store(vs[j]) for j in range(st_n))).end(rw))
    return UOp.group(*ops_w)

  def _deq_b(kt_v:UOp, dep:tuple[UOp, ...], rid:int) -> UOp:
    gbg, ops_w = kt_v * 8 + sub, []
    for wi, q, rq, rg, g_lds in ((0, qt0, rq0, reg0, g0_lds), (1, qt1, rq1, reg1, g1_lds)):
      rw = UOp.range(which.eq(wi).cast(dtypes.weakint), rid + wi * 10)
      tmp_h2 = UOp.alloc((2, 4, 2, 2), dtypes.half, addrspace=AddrSpace.REG)
      td = tmp_h2.after(*dep, rw)
      t_r = tmp_h2.after(_r3_dequant_b_q(q, rq, rg.after(*dep, rw), z_bi, gn, gbg, in_f_u, td, rid + wi * 10 + 1,
                                         grid=g_lds, exact_q=exact_q, fast_h2=True))
      ki_r, ji_r = UOp.range(2, rid + wi * 10 + 6), UOp.range(4, rid + wi * 10 + 7)
      bk_v = ((sub // 2) * 4 + ki_r * 2 + (sub % 2)) if q in (Q4_K, Q5_K) else (sub * 2 + ki_r)
      dst = B_h2.after(*dep, rw)[wi]
      ops_w.append(UOp.group(*(dst[bn_i, (bk_v * 2 + (ji_r // 2)) ^ (bn_i & 7), (ji_r % 2) * 2 + p].store(t_r[ki_r, ji_r, p])
                               for p in (0, 1))).end(ji_r, ki_r, rw))
    return UOp.group(*ops_w)

  sink_b = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  s0 = sink_b[0].store(UOp.const(0, dtypes.int32))
  def _bar(*deps:UOp, bid:int=0) -> UOp:
    v = sink_b.after(*deps)[0].load()
    return sink_b.after(*deps)[0].store(_nat(
      f'({{{{ int _x = ({{0}}); __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); __builtin_amdgcn_s_barrier(); _x ^ {bid}; }}}})',
      dtypes.int32, v, inline=False))

  g_deps = tuple(g for g in (g0_lds, g1_lds) if g is not None)
  pre = _ld_b(UOp.const(0, dtypes.weakint), (s0, *g_deps), 20)
  kt = UOp.range(total_kt, 10)
  b1 = _bar(_deq_b(kt, (pre, kt), 50), bid=1)

  r_ld = UOp.range((kt + 1 < total_kt).cast(dtypes.weakint), 11)
  ld_nxt = _ld_b((kt + 1).minimum(total_kt - 1), (b1, kt, r_ld), 25).end(r_ld)

  B_r, kk_r = B_h.after(b1, kt), UOp.range(2, 34)
  kk = wave * 2 + kk_r
  a_off = col * (in_features // 2) + kt * 128 + kk * 8
  a_f = _amd_load(x_u32[a_off], 4).cat(_amd_load(x_u32[a_off + 4], 4)).bitcast(dtypes.half)
  b0_f = B_r[0, col, (kk * 2) ^ (col & 7)].cat(B_r[0, col, (kk * 2 + 1) ^ (col & 7)])
  w0 = acc0.store(UOp.wmma(a_f, b0_f, acc0.after(b1, kt, kk_r), *WMMA_ARG))
  b1_f = B_r.after(w0)[1, col, (kk * 2) ^ (col & 7)].cat(B_r.after(w0)[1, col, (kk * 2 + 1) ^ (col & 7)])
  wm = acc1.store(UOp.wmma(a_f, b1_f, acc1.after(b1, kt, kk_r, w0), *WMMA_ARG)).end(kk_r)
  done = _bar(wm, ld_nxt, bid=2).end(kt)

  red = B_raw.after(done).bitcast(dtypes.float32)
  e_s = UOp.range(8, 40, AxisType.UPCAST)
  r_st = UOp.group(
    red[(wave * 32 + lane) * 8 + e_s].store(acc0.after(done)[e_s].load()),
    red[2048 + (wave * 32 + lane) * 8 + e_s].store(acc1.after(done)[e_s].load())).end(e_s).barrier()
  red_r, e_o = red.after(r_st), UOp.range(8, 41)
  k0, k1 = UOp.range(8, 42), UOp.range(8, 43)
  v0 = red_r[(k0 * 32 + lane) * 8 + e_o].load().reduce(k0, arg=(Ops.ADD, 0))
  v1 = red_r[2048 + (k1 * 32 + lane) * 8 + e_o].load().reduce(k1, arg=(Ops.ADD, 0))
  sv = (v0 * (UOp.const(1.0, dtypes.float32) + _fast_exp2(-v0 * LOG2E)).reciprocal() * v1).cast(out_dt)
  st_o = out0[0, (e_o * 2 + lg).valid(wave.eq(0)), gid * 16 + col].store(sv).end(e_o)
  return st_o.end(lane, wave, gid).sink(arg=KernelInfo(name="dual_quant_swiglu_t16", opts_to_apply=()))

@functools.cache
def attn_gate(H:int, D_h:int, T_pad:int, *, attn_dt:DType, gate_dt:DType, out_dt:DType, interleaved_qg:bool=False, attn_t:int=0) -> UOp:
  assert D_h % 4 == 0, f"attn_gate requires head_dim % 4 == 0, got {D_h}"
  out = _p(0, (1, T_pad, H * D_h), out_dt)
  attn, gate = _p(1, (1, H, attn_t or T_pad, D_h), attn_dt), _p(2, (1, T_pad, H * (2 if interleaved_qg else 1) * D_h), gate_dt)
  total4 = (H * D_h) // 4
  waves = min(8, max(1, (total4 + 31) // 32))
  threads = waves * 32
  tok, blk = UOp.range(_vtok(T_pad, 3), 0, AxisType.GLOBAL), UOp.range((total4 + threads - 1) // threads, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  i4 = blk * threads + wave * 32 + lane
  ok, d0 = i4 < total4, i4.minimum(total4 - 1) * 4
  h, dh = d0 // D_h, d0 % D_h
  av, gv = _amd_load(attn[0, h, tok, dh], 4), _amd_load(gate[0, tok, (h * 2 + 1) * D_h + dh if interleaved_qg else d0], 4)
  one = UOp.const(1.0, dtypes.float32)
  st = UOp.group(*(out[0, tok, (d0 + j).valid(ok)].store(
    (av[j].float() * (one + _fast_exp2(-gv[j].float() * LOG2E)).reciprocal()).cast(out_dt)) for j in range(4)))
  return st.end(lane, wave, blk, tok).sink(arg=KernelInfo(name="attn_gate", opts_to_apply=()))

@functools.cache
def swiglu(H_ffn:int, T_pad:int, *, gate_dt:DType, up_dt:DType, out_dt:DType) -> UOp:
  assert H_ffn % 4 == 0, f"swiglu requires hidden_dim % 4 == 0, got {H_ffn}"
  out, gate, up = _p(0, (1, T_pad, H_ffn), out_dt), _p(1, (1, T_pad, H_ffn), gate_dt), _p(2, (1, T_pad, H_ffn), up_dt)
  n4 = H_ffn // 4
  waves = min(8, max(1, (n4 + 31) // 32))
  threads = waves * 32
  tok, blk = UOp.range(_vtok(T_pad, 3), 0, AxisType.GLOBAL), UOp.range((n4 + threads - 1) // threads, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  i4 = blk * threads + wave * 32 + lane
  ok, d0 = i4 < n4, i4.minimum(n4 - 1) * 4
  gv, uv = _amd_load(gate[0, tok, d0], 4), _amd_load(up[0, tok, d0], 4)
  one = UOp.const(1.0, dtypes.float32)
  st = UOp.group(*(out[0, tok, (d0 + j).valid(ok)].store(
    (gv[j].float() * (one + _fast_exp2(-gv[j].float() * LOG2E)).reciprocal() * uv[j].float()).cast(out_dt)) for j in range(4)))
  return st.end(lane, wave, blk, tok).sink(arg=KernelInfo(name="swiglu", opts_to_apply=()))

def _logits_head_partial(padded_vocab:int, vocab_size:int, *, scale:float=1.0, softcap:float=0.0, chunks:int=128, waves:int=8) -> UOp:
  out_i, out_v = _p(0, (1, chunks), dtypes.int32), _p(1, (1, chunks), dtypes.float32)
  logits, temp = _p(2, (1, padded_vocab), dtypes.float32), _p(3, (1,), dtypes.float32)
  seed, cnt = _p(4, (2,), dtypes.uint32), _p(5, (2,), dtypes.uint32)
  nt, inf_i, masks = waves * 32, UOp.const(0x7fffffff, dtypes.int32), (16, 8, 4, 2, 1)
  ln2, eps_u, inv24 = UOp.const(1.0 / LOG2E, dtypes.float32), UOp.const(1e-12, dtypes.float32), UOp.const(1.0 / 16777216.0, dtypes.float32)
  c = UOp.range(chunks, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, it = wave * 32 + lane, UOp.range((vocab_size + chunks * nt - 1) // (chunks * nt), 2)
  bv, bi = _reg((1,), -math.inf), (bi0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)).after(bi0[0].store(inf_i))
  tv, sd = temp[0].load(), seed[0].load() ^ seed[1].load() ^ cnt[0].load() ^ cnt[1].load()
  use_temp = tv > UOp.const(0.0, dtypes.float32)
  ok, cv, ci = (idx := (it * chunks + c) * nt + tid) < vocab_size, bv.after(it)[0].load(), bi.after(it)[0].load()
  s0 = logits[0, idx.minimum(vocab_size - 1)].load()
  if scale != 1.0: s0 = s0 * UOp.const(scale, dtypes.float32)
  if softcap > 0.0:
    x_c = s0 * UOp.const(1.0 / softcap, dtypes.float32)
    e_c = _fast_exp2(x_c.abs() * UOp.const(-2.0 * LOG2E, dtypes.float32))
    s1 = (x_c < 0.0).where(-1.0, 1.0) * (1.0 - e_c) * (1.0 + e_c).reciprocal() * UOp.const(softcap, dtypes.float32)
  else:
    s1 = s0
  h = ((idx.cast(dtypes.uint32) ^ (sd * UOp.const(0x9e3779b9, dtypes.uint32))) * UOp.const(747796405, dtypes.uint32)
       + UOp.const(2891336453, dtypes.uint32))
  h = ((h >> ((h >> 28) + UOp.const(4, dtypes.uint32))) ^ h) * UOp.const(277803737, dtypes.uint32)
  h = (h >> 22) ^ h
  u_rand = ((h >> 8).cast(dtypes.float32) * inv24).maximum(eps_u)
  gumbel = -((-u_rand.log2() * ln2).maximum(eps_u).log2() * ln2)
  xv = use_temp.where(s1 * tv.maximum(eps_u).reciprocal() + gumbel, s1)
  xi = idx.cast(dtypes.int32)
  t = ok & ((xv > cv) | (xv.eq(cv) & (xi < ci)))
  upd = UOp.group(bv[0].store(t.where(xv, cv)), bi[0].store(t.where(xi, ci))).end(it)
  def _red(v:UOp, i:UOp, ms:tuple[int, ...]) -> tuple[UOp, UOp]:
    for m in ms:
      ov, oi = _lane_xor(v, m, dpp=True), _lane_xor(i, m, dpp=True)
      v, i = (tk := (ov > v) | (ov.eq(v) & (oi < i))).where(ov, v), tk.where(oi, i)
    return v, i
  wv, wi = _red(bv.after(upd)[0].load(), bi.after(upd)[0].load(), masks)
  lds_v, lds_i = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL), UOp.alloc((waves,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  b1 = UOp.group(lds_v[wave.valid(lane.eq(0))].store(wv), lds_i[wave.valid(lane.eq(0))].store(wi)).barrier()
  ok_w, lw, w0 = lane < waves, lane.minimum(waves - 1), wave.eq(0) & lane.eq(0)
  fv, fi = _red(ok_w.where(lds_v.after(b1)[lw].load(), -math.inf), ok_w.where(lds_i.after(b1)[lw].load(), inf_i),
                tuple(m for m in masks if m < waves))
  return UOp.group(out_i[UOp.const(0, dtypes.weakint).valid(w0), c].store(fi),
                   out_v[UOp.const(0, dtypes.weakint).valid(w0), c].store(fv)).end(lane, wave, c).sink(
    arg=KernelInfo(name="logits_head_part", opts_to_apply=()))

@functools.cache
def logits_head(padded_vocab:int, vocab_size:int, *, scale:float=1.0, softcap:float=0.0, chunks:int=128) -> UOp:
  po, pl = _p(0, (1, 1), dtypes.int32), _p(1, (1, padded_vocab), dtypes.float32)
  pt, psd, pcnt = _p(2, (1,), dtypes.float32), _p(3, (2,), dtypes.uint32), _p(4, (2,), dtypes.uint32)
  pv, pi = UOp.alloc((1, chunks), dtypes.float32, slot=0), UOp.alloc((1, chunks), dtypes.int32, slot=1)
  kp = _logits_head_partial(padded_vocab, vocab_size, scale=scale, softcap=softcap, chunks=chunks)
  kc = _argmax_kernel(po, None, _p(1, (1, chunks), dtypes.float32), _p(2, (1, chunks), dtypes.int32),
                      UOp.const(chunks, dtypes.weakint), 1, chunks // 32)
  cp = kp.call(pi, pv, pl, pt, psd, pcnt)
  return UOp.sink(kc.call(po, pv.after(cp), pi.after(cp)))
