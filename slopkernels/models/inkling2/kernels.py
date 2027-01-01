from __future__ import annotations
import functools, math
from tinygrad import UOp
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, ParamArg
from slopkernels.models.kernels import _p
from slopkernels.src.amd import (LOG2E, WARP_SIZE, WMMA_ARG, _amd_load, _ds_bpermute, _fast_exp2, _fast_fmax,
                                 _fast_log2, _lane_xor, _reg, _unbind, warp_reduce)

def _sv(slot:int, name:str) -> UOp:
  return UOp.variable(name, -(1 << 20), 1 << 20).replace(
    arg=ParamArg(slot, dtypes.weakint, (-(1 << 20), 1 << 20), name, AddrSpace.ALU, None))

def _vtok(T_pad:int, slot:int) -> UOp:
  return UOp.const(1, dtypes.weakint) if T_pad == 1 else _unbind(_sv(slot, "valid_tokens")).minimum(T_pad).maximum(1)

def _block_sum(val:UOp, wave:UOp, lane:UOp, waves:int, lds:UOp|None, rid:int, dep:UOp) -> tuple[UOp, tuple[UOp, ...]]:
  wsum = warp_reduce(val, Ops.ADD, full_wave=True)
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

def _log_scale(pos:UOp, floor:int, alpha:float) -> UOp:
  o1 = UOp.const(1.0, dtypes.float32)
  ratio = _fast_fmax((pos + 1).cast(dtypes.float32) * UOp.const(1.0 / floor, dtypes.float32), o1)
  return o1 + UOp.const(alpha / LOG2E, dtypes.float32) * _fast_log2(ratio)

def _load_h_frag(buf2d:UOp, row:UOp, k0:UOp, dt:DType, n_elems:int, mask:UOp|None=None) -> UOp:
  if dt == dtypes.half and mask is None:
    if n_elems == 8: return _amd_load(buf2d[row, k0], 8)
    return _amd_load(buf2d[row, k0], 8).cat(_amd_load(buf2d[row, k0 + 8], 8))
  z0, vs = UOp.const(0.0, dtypes.float32), []
  for c in range(n_elems // 4):
    v4 = _amd_load(buf2d[row, k0 + c * 4], 4)
    for j in range(4):
      fv = v4[j].float()
      vs.append((mask.where(fv, z0) if mask is not None else fv).cast(dtypes.half))
  return UOp.stack(*vs)

def _load_f32_split(buf2d:UOp, row:UOp, k0:UOp, n_elems:int, mask:UOp|None=None) -> tuple[UOp, UOp]:
  z0, hi_s, lo_s = UOp.const(0.0, dtypes.float32), [], []
  for c in range(n_elems // 4):
    v4 = _amd_load(buf2d[row, k0 + c * 4], 4)
    for j in range(4):
      fv = mask.where(v4[j].float(), z0) if mask is not None else v4[j].float()
      hi = fv.cast(dtypes.half)
      hi_s.append(hi)
      lo_s.append((fv - hi.float()).cast(dtypes.half))
  return UOp.stack(*hi_s), UOp.stack(*lo_s)

def _wmma_dot(a_hi:UOp, a_lo:UOp|None, b_hi:UOp, b_lo:UOp|None, acc:UOp) -> UOp:
  c = UOp.wmma(a_hi, b_hi, acc, *WMMA_ARG)
  if a_lo is not None: c = UOp.wmma(a_lo, b_hi, c, *WMMA_ARG)
  if b_lo is not None: c = UOp.wmma(a_hi, b_lo, c, *WMMA_ARG)
  return c

@functools.cache
def dense_gemm_wmma(M:int, N:int, K:int, *, arch:int, x_dt:DType, w_dt:DType,
                    out_dt:DType=dtypes.float32, transpose_out:bool=False) -> UOp:
  assert arch in (11, 12) and M >= 16 and M % 16 == 0 and K >= 16 and K % 16 == 0 and N >= 1, \
    f"invalid dense_gemm_wmma arch={arch} M={M} N={N} K={K}"
  out = _p(0, (1, N, M) if transpose_out else (1, M, N), out_dt)
  x, w = _p(1, (1, M, K), x_dt), _p(2, (N, K), w_dt)
  vtok = _vtok(M, 3)
  m_tiles, n_tiles, n_k16 = M // 16, (N + 15) // 16, K // 16
  tm = 2 if (m_tiles >= 8 and m_tiles % 2 == 0 and N > 32) else 1
  tn = 2 if n_tiles >= 2 else 1
  wk = 8 if (N <= 32 and n_k16 >= 16) else (4 if n_k16 >= 8 else (2 if n_k16 >= 4 else 1))
  m_blks, n_blks, k_steps = m_tiles // tm, (n_tiles + tn - 1) // tn, (n_k16 + wk - 1) // wk
  is_r4 = arch == 12
  frag_n = 8 if is_r4 else 16

  gid = UOp.range(m_blks * n_blks, 0, AxisType.GLOBAL)
  wave_k = UOp.range(wk, 1, AxisType.LOCAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  block_m, block_n, col, lg = gid // n_blks, gid % n_blks, lane % 16, lane // 16
  x2d = x.reshape(M, K)
  acc = _reg((tm, tn, 8), 0.0)

  ks = UOp.range(k_steps, 2)
  k_idx = wave_k + ks * wk
  ok_k = k_idx < n_k16
  k0 = k_idx.minimum(n_k16 - 1) * 16 + (lg * 8 if is_r4 else UOp.const(0, dtypes.weakint))
  ti, tj = UOp.range(tm, 3), UOp.range(tn, 4)
  mr_raw = (block_m * tm + ti) * 16 + col
  nr_raw = (block_n * tn + tj) * 16 + col
  ok_m, mr = (mr_raw < vtok), mr_raw.minimum(M - 1)
  ok_n, nr = (nr_raw < N), nr_raw.minimum(N - 1)
  w_mask, x_mask = None if (N % 16 == 0) else ok_n, ok_k & ok_m
  b_hi, b_lo = _load_f32_split(w, nr, k0, frag_n, mask=w_mask) if w_dt != dtypes.half else (_load_h_frag(w, nr, k0, w_dt, frag_n, mask=w_mask), None)
  a_hi, a_lo = (_load_f32_split(x2d, mr, k0, frag_n, mask=x_mask) if x_dt != dtypes.half
                else (_load_h_frag(x2d, mr, k0, x_dt, frag_n, mask=x_mask), None))
  wm_done = acc[ti, tj].store(_wmma_dot(a_hi, a_lo, b_hi, b_lo, acc.after(ks, ti, tj)[ti, tj])).end(tj, ti, ks)
  acc_f = acc.after(wm_done)

  if wk == 1:
    ti_o, tj_o, eo = UOp.range(tm, 10), UOp.range(tn, 11), UOp.range(8, 12, AxisType.UPCAST)
    om_raw = (block_m * tm + ti_o) * 16 + (lg * 8 + eo if is_r4 else eo * 2 + lg)
    on_raw = (block_n * tn + tj_o) * 16 + col
    ok_o = (om_raw < M) & (on_raw < N)
    val = (om_raw < vtok).where(acc_f[ti_o, tj_o, eo].load(), UOp.const(0.0, dtypes.float32)).cast(out_dt)
    if transpose_out: st = out[0, on_raw.minimum(N - 1).valid(ok_o), om_raw.minimum(M - 1)].store(val).end(eo, tj_o, ti_o)
    else: st = out[0, om_raw.minimum(M - 1), on_raw.minimum(N - 1).valid(ok_o)].store(val).end(eo, tj_o, ti_o)
  else:
    # Reduce 1 (tm, tn) tile at a time in 4-8 KB LDS to stay well below 16 KB occupancy cliff.
    red_lds = UOp.alloc((wk, 32, 8), dtypes.float32, addrspace=AddrSpace.LOCAL)
    ti_o, tj_o = UOp.range(tm, 10), UOp.range(tn, 11)
    es, eo, wk_r = UOp.range(8, 12, AxisType.UPCAST), UOp.range(8, 13, AxisType.UPCAST), UOp.range(wk, 14)
    b_r = red_lds.after(ti_o, tj_o)[wave_k, lane, es].store(acc_f[ti_o, tj_o, es].load()).end(es).barrier()
    tot = red_lds.after(b_r)[wk_r, lane, eo].load().reduce(wk_r, arg=(Ops.ADD, 0))
    om_raw = (block_m * tm + ti_o) * 16 + (lg * 8 + eo if is_r4 else eo * 2 + lg)
    on_raw = (block_n * tn + tj_o) * 16 + col
    ok_o = wave_k.eq(0) & (om_raw < M) & (on_raw < N)
    val = (om_raw < vtok).where(tot, UOp.const(0.0, dtypes.float32)).cast(out_dt)
    if transpose_out: st_t = out[0, on_raw.minimum(N - 1).valid(ok_o), om_raw.minimum(M - 1)].store(val).end(eo)
    else: st_t = out[0, om_raw.minimum(M - 1), on_raw.minimum(N - 1).valid(ok_o)].store(val).end(eo)
    st = st_t.barrier().end(tj_o, ti_o)
  return st.end(lane, wave_k, gid).sink(arg=KernelInfo(name="inkling2_dense_gemm_wmma", opts_to_apply=()))

@functools.cache
def res_mix_norm(D:int, T_pad:int, N:int, Q:int, *, has_qw:bool, has_norm:bool, last_only:bool, eps:float,
                 x_dts:tuple[DType, ...], qw_dt:DType|None, wn_dts:tuple[DType, ...], out_dt:DType) -> UOp:
  assert D % 4 == 0 and 1 <= N <= 32 and 1 <= Q <= 16 and len(x_dts) == N, f"invalid res_mix_norm D={D} N={N} Q={Q}"
  assert has_qw or N == 1, f"res_mix_norm qw=None requires N==1, got N={N}"
  assert (not has_qw) or (qw_dt is not None), "res_mix_norm has_qw requires qw_dt"
  assert (not last_only) or (Q == 1 and has_norm), "last_only requires Q==1 and has_norm"
  assert (len(wn_dts) == Q) if has_norm else (len(wn_dts) == 0), f"wn_dts len mismatch: {wn_dts} vs Q={Q}"
  n_outs = Q if has_norm else 1
  if has_norm: outs = tuple(_p(i, (1, 1 if last_only else T_pad, D), out_dt) for i in range(Q))
  else: outs = (_p(0, (1, T_pad, D) if Q == 1 else (1, T_pad, Q, D), out_dt),)
  s = n_outs
  xs = tuple(_p(s + i, (1, T_pad, D), x_dts[i]) for i in range(N))
  s += N
  qw = _p(s, (D,) if Q == 1 else (Q, D), qw_dt) if has_qw and qw_dt is not None else None
  if qw is not None: s += 1
  wns = tuple(_p(s + i, (D,), wn_dts[i]) for i in range(Q)) if has_norm else ()
  s += len(wns)
  vtok = _vtok(T_pad, s)

  n4 = D // 4
  waves = min(8, max(1, (n4 + 31) // 32))
  threads, steps = waves * 32, (n4 + waves * 32 - 1) // (waves * 32)
  if last_only:
    tok_i, tok, row_o, is_v = UOp.range(1, 0, AxisType.GLOBAL), vtok - 1, UOp.const(0, dtypes.weakint), UOp.const(True, dtypes.bool)
  else:
    tok_i = tok = row_o = UOp.range(T_pad, 0, AxisType.GLOBAL)
    is_v = tok < vtok
  q = UOp.range(Q, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, z0, inv_d = wave * 32 + lane, UOp.const(0.0, dtypes.float32), UOp.const(1.0 / D, dtypes.float32)
  eps_u, inv_sq_d = UOp.const(eps, dtypes.float32), UOp.const(D ** -0.5, dtypes.float32)
  # Distinct LDS buffers (lds_mix vs lds_norm) prevent any multi-wave LDS reuse hazard (Redline #3).
  lds_mix = UOp.alloc((N, 2, waves), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  lds_norm = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if (waves > 1 and has_norm) else None

  ss_acc = _reg((N,), 0.0)
  dot_acc = _reg((N,), 0.0) if qw is not None else None
  s1 = UOp.range(steps, 3)
  ok1, d1 = (i1 := tid + s1 * threads) < n4, i1.minimum(n4 - 1) * 4
  qw_v = (_amd_load(qw[d1] if Q == 1 else qw[q, d1], 4) if qw is not None else None)
  p1_ops: list[UOp] = []
  for ni in range(N):
    xv = _amd_load(xs[ni][0, tok, d1], 4)
    xf = [(ok1 & is_v).where(xv[j].float(), z0) for j in range(4)]
    p1_ops.append(ss_acc[ni].store(ss_acc.after(s1)[ni].load() + (xf[0]*xf[0] + xf[1]*xf[1] + xf[2]*xf[2] + xf[3]*xf[3])))
    if dot_acc is not None and qw_v is not None:
      qf = [qw_v[j].float() for j in range(4)]
      p1_ops.append(dot_acc[ni].store(dot_acc.after(s1)[ni].load() + (xf[0]*qf[0] + xf[1]*qf[1] + xf[2]*qf[2] + xf[3]*qf[3])))
  p1 = UOp.group(*p1_ops).end(s1)

  if lds_mix is not None:
    st_lds: list[UOp] = []
    for ni in range(N):
      st_lds.append(lds_mix[ni, 0, wave.valid(lane.eq(0))].store(warp_reduce(ss_acc.after(p1)[ni].load(), full_wave=True)))
      if dot_acc is not None:
        st_lds.append(lds_mix[ni, 1, wave.valid(lane.eq(0))].store(warp_reduce(dot_acc.after(p1)[ni].load(), full_wave=True)))
    b1 = UOp.group(*st_lds).barrier()
    lm_r = lds_mix.after(b1)
    if qw is not None and dot_acc is not None:
      ok_n, n_l = lane < N, lane.minimum(N - 1)
      wi1, wi2 = UOp.range(waves, 4), UOp.range(waves, 5)
      tot_ss = lm_r[n_l, 0, wi1].load().reduce(wi1, arg=(Ops.ADD, 0))
      tot_dot = lm_r[n_l, 1, wi2].load().reduce(wi2, arg=(Ops.ADD, 0))
      rms_n = (tot_ss * inv_d + eps_u).rsqrt()
      sc = ok_n.where(tot_dot * rms_n * inv_sq_d, UOp.const(-math.inf, dtypes.float32))
      mx = warp_reduce(sc, Ops.MAX, full_wave=True)
      e_n = ok_n.where(_fast_exp2((sc - mx) * LOG2E), z0)
      c_lane = e_n * warp_reduce(e_n, Ops.ADD, full_wave=True).reciprocal() * rms_n
      cs = [_ds_bpermute(UOp.const(ni * 4, dtypes.int32), c_lane, inline=False) for ni in range(N)]
    else:
      wi1 = UOp.range(waves, 4)
      tot_ss0 = lm_r[0, 0, wi1].load().reduce(wi1, arg=(Ops.ADD, 0))
      cs = [(tot_ss0 * inv_d + eps_u).rsqrt()]
    dep1: tuple[UOp, ...] = (p1, b1)
  else:
    if qw is not None and dot_acc is not None:
      w_ss = [warp_reduce(ss_acc.after(p1)[ni].load(), full_wave=True) for ni in range(N)]
      w_dt = [warp_reduce(dot_acc.after(p1)[ni].load(), full_wave=True) for ni in range(N)]
      rms_vs = [(w_ss[ni] * inv_d + eps_u).rsqrt() for ni in range(N)]
      scs = [w_dt[ni] * rms_vs[ni] * inv_sq_d for ni in range(N)]
      mx = functools.reduce(_fast_fmax, scs)
      es = [_fast_exp2((scs[ni] - mx) * LOG2E) for ni in range(N)]
      inv_es = functools.reduce(lambda a, b: a + b, es).reciprocal()
      cs = [es[ni] * inv_es * rms_vs[ni] for ni in range(N)]
    else:
      cs = [(warp_reduce(ss_acc.after(p1)[0].load(), full_wave=True) * inv_d + eps_u).rsqrt()]
    dep1 = (p1,)

  if not has_norm:
    s2 = UOp.range(steps, 6)
    ok2, d2 = (i2 := tid + s2 * threads) < n4, i2.minimum(n4 - 1) * 4
    acc_v = [z0, z0, z0, z0]
    for ni in range(N):
      xv = _amd_load(xs[ni][0, tok, d2], 4)
      for j in range(4): acc_v[j] = acc_v[j] + cs[ni] * xv[j].float()
    if Q == 1:
      st = UOp.group(*(outs[0][0, row_o, (d2 + j).valid(ok2)].store(is_v.where(acc_v[j], z0).cast(out_dt)) for j in range(4))).end(s2)
    else:
      st = UOp.group(*(outs[0][0, row_o, q, (d2 + j).valid(ok2)].store(is_v.where(acc_v[j], z0).cast(out_dt)) for j in range(4))).end(s2)
    return st.end(lane, wave, q, tok_i).sink(arg=KernelInfo(name="inkling2_res_mix_norm", opts_to_apply=()))

  h_buf = UOp.alloc((steps, 4), dtypes.float32, addrspace=AddrSpace.REG)
  ss_h, s2 = _reg((1,), 0.0, *dep1), UOp.range(steps, 6)
  ok2, d2 = (i2 := tid + s2 * threads) < n4, i2.minimum(n4 - 1) * 4
  acc_v = [z0, z0, z0, z0]
  for ni in range(N):
    xv = _amd_load(xs[ni][0, tok, d2], 4)
    for j in range(4): acc_v[j] = acc_v[j] + cs[ni] * xv[j].float()
  hv = [is_v.where(acc_v[j], z0) for j in range(4)]
  p2 = UOp.group(
    *(h_buf.after(*dep1)[s2, j].store(hv[j]) for j in range(4)),
    ss_h[0].store(ss_h.after(s2)[0].load() + ok2.where(hv[0]*hv[0] + hv[1]*hv[1] + hv[2]*hv[2] + hv[3]*hv[3], z0))).end(s2)
  tot_h, dep2 = _block_sum(ss_h.after(p2)[0].load(), wave, lane, waves, lds_norm, 7, p2)
  inv_h = (tot_h * inv_d + eps_u).rsqrt()

  hb_r, s3 = h_buf.after(*dep2), UOp.range(steps, 8)
  ok3, d3 = (i3 := tid + s3 * threads) < n4, i3.minimum(n4 - 1) * 4
  if Q == 1:
    wv0 = _amd_load(wns[0][d3], 4)
    st3 = UOp.group(*(outs[0][0, row_o, (d3 + j).valid(ok3)].store(
      is_v.where(hb_r[s3, j].load() * inv_h * wv0[j].float(), z0).cast(out_dt)) for j in range(4)))
  else:
    st_ops: list[UOp] = []
    for qi in range(Q):
      rq = UOp.range(q.eq(qi).cast(dtypes.weakint), 20 + qi)
      wv = _amd_load(wns[qi][d3 + rq], 4)
      st_ops.append(UOp.group(*(outs[qi][0, row_o, (d3 + rq + j).valid(ok3)].store(
        is_v.where(hb_r[s3, j].load() * inv_h * wv[j].float(), z0).cast(out_dt)) for j in range(4))).end(rq))
    st3 = UOp.group(*st_ops)
  return st3.end(s3).end(lane, wave, q, tok_i).sink(arg=KernelInfo(name="inkling2_res_mix_norm", opts_to_apply=()))

@functools.cache
def rms_norm_multi(D:int, T_pad:int, Q:int, *, eps:float, shared_w:bool,
                   x_dts:tuple[DType, ...], w_dts:tuple[DType, ...], out_dt:DType) -> UOp:
  assert D % 4 == 0 and 1 <= Q <= 4 and len(x_dts) == Q, f"invalid rms_norm_multi D={D} Q={Q}"
  assert len(w_dts) == (1 if shared_w else Q), f"w_dts len mismatch: {w_dts}"
  outs = tuple(_p(i, (1, T_pad, D), out_dt) for i in range(Q))
  xs = tuple(_p(Q + i, (1, T_pad, D), x_dts[i]) for i in range(Q))
  n_w = 1 if shared_w else Q
  ws = tuple(_p(2 * Q + i, (D,), w_dts[i]) for i in range(n_w))
  vtok = _vtok(T_pad, 2 * Q + n_w)

  n4 = D // 4
  waves = min(8, max(1, (n4 + 31) // 32))
  threads, steps = waves * 32, (n4 + waves * 32 - 1) // (waves * 32)
  tok, q = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(Q, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, is_v, z0 = wave * 32 + lane, tok < vtok, UOp.const(0.0, dtypes.float32)
  lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  buf = UOp.alloc((steps, 4), dtypes.float32, addrspace=AddrSpace.REG)

  ss, s1 = _reg((1,), 0.0), UOp.range(steps, 3)
  ok1, d1 = (i1 := tid + s1 * threads) < n4, i1.minimum(n4 - 1) * 4
  if Q == 1:
    xv0 = _amd_load(xs[0][0, tok, d1], 4)
    xf = [is_v.where(xv0[j].float(), z0) for j in range(4)]
  else:
    x_tmp = _reg((4,), 0.0, s1)
    x_ops: list[UOp] = []
    for qi in range(Q):
      rq = UOp.range(q.eq(qi).cast(dtypes.weakint), 20 + qi)
      xv = _amd_load(xs[qi][0, tok, d1 + rq], 4)
      x_ops.append(UOp.group(*(x_tmp.after(rq)[j].store(is_v.where(xv[j].float(), z0)) for j in range(4))).end(rq))
    x_ld = UOp.group(*x_ops)
    xf = [x_tmp.after(x_ld)[j].load() for j in range(4)]
  p1 = UOp.group(
    *(buf[s1, j].store(xf[j]) for j in range(4)),
    ss[0].store(ss.after(s1)[0].load() + ok1.where(xf[0]*xf[0] + xf[1]*xf[1] + xf[2]*xf[2] + xf[3]*xf[3], z0))).end(s1)
  tot, dep1 = _block_sum(ss.after(p1)[0].load(), wave, lane, waves, lds, 4, p1)
  inv = (tot * UOp.const(1.0 / D, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()

  buf_r, s2 = buf.after(*dep1), UOp.range(steps, 5)
  ok2, d2 = (i2 := tid + s2 * threads) < n4, i2.minimum(n4 - 1) * 4
  if shared_w or Q == 1:
    wv = _amd_load(ws[0][d2], 4)
    st_ops: list[UOp] = []
    for qi in range(Q):
      ok_q = ok2 if Q == 1 else (ok2 & q.eq(qi))
      for j in range(4):
        st_ops.append(outs[qi][0, tok, (d2 + j).valid(ok_q)].store(
          is_v.where(buf_r[s2, j].load() * inv * wv[j].float(), z0).cast(out_dt)))
    st2 = UOp.group(*st_ops)
  else:
    st_ops = []
    for qi in range(Q):
      rq = UOp.range(q.eq(qi).cast(dtypes.weakint), 30 + qi)
      wv = _amd_load(ws[qi][d2 + rq], 4)
      st_ops.append(UOp.group(*(outs[qi][0, tok, (d2 + rq + j).valid(ok2)].store(
        is_v.where(buf_r[s2, j].load() * inv * wv[j].float(), z0).cast(out_dt)) for j in range(4))).end(rq))
    st2 = UOp.group(*st_ops)
  return st2.end(s2).end(lane, wave, q, tok).sink(arg=KernelInfo(name="inkling2_rms_norm_multi", opts_to_apply=()))

@functools.cache
def qkv_conv_clip_kv(H:int, H_kv:int, D_h:int, K_conv:int, T_pad:int, N_phys:int, R_conv:int, *,
                     ring:bool, is_swa:bool, has_taps:bool, qk_clip:float, eps:float,
                     log_floor:int, log_alpha:float,
                     q_dt:DType, k_dt:DType, v_dt:DType, qc_dt:DType,
                     wk_dt:DType, wv_dt:DType, tk_dt:DType|None=None, tv_dt:DType|None=None) -> UOp:
  assert D_h % 32 == 0 and 1 <= K_conv <= 8 and (D_h // 32) * K_conv <= 32 and R_conv >= T_pad + K_conv - 1, \
    f"invalid qkv_conv_clip_kv D_h={D_h} K_conv={K_conv} R_conv={R_conv} T_pad={T_pad}"
  assert (not has_taps) or (tk_dt is not None and tv_dt is not None), "has_taps requires tk_dt and tv_dt"
  kv_ch, hist, epl = H_kv * D_h, K_conv - 1, D_h // 32
  q_out = _p(0, (1, H, T_pad, D_h), dtypes.half)
  cache_kv = _p(1, (2, 1, H_kv, N_phys, D_h), dtypes.half)
  k_st, v_st = _p(2, (1, R_conv, kv_ch), dtypes.float32), _p(3, (1, R_conv, kv_ch), dtypes.float32)
  q_in = _p(4, (1, T_pad, H * D_h), q_dt)
  k_in, v_in = _p(5, (1, T_pad, kv_ch), k_dt), _p(6, (1, T_pad, kv_ch), v_dt)
  q_clip = _p(7, (H, D_h), qc_dt)
  w_kc, w_vc = _p(8, (kv_ch, K_conv), wk_dt), _p(9, (kv_ch, K_conv), wv_dt)
  s = 10
  taps_k = _p(s, (1, T_pad, H_kv * K_conv), tk_dt) if has_taps and tk_dt is not None else None
  taps_v = _p(s + 1, (1, T_pad, H_kv * K_conv), tv_dt) if has_taps and tv_dt is not None else None
  if has_taps: s += 2
  sp, vtok = _unbind(_sv(s, "start_pos")), _vtok(T_pad, s + 1)

  waves = min(T_pad, 8)
  g = UOp.range(H + 2 * H_kv, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_q, is_k = g < H, (g >= H) & (g < H + H_kv)
  is_vh = g >= H + H_kv
  hq = g.minimum(H - 1)
  kh = (g - H).maximum(0).minimum(H_kv - 1)
  vh = (g - H - H_kv).maximum(0).minimum(H_kv - 1)
  kv_h = is_k.where(kh, vh)
  z0, o1 = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)
  lim_u, lim2_u = UOp.const(qk_clip, dtypes.float32), UOp.const(qk_clip * qk_clip, dtypes.float32)
  inv_s = UOp.const(1.0 / math.sqrt((2 if has_taps else 1) * K_conv + 1), dtypes.float32)
  inv_d, eps_u = UOp.const(1.0 / D_h, dtypes.float32), UOp.const(eps, dtypes.float32)

  # Stage pre-chunk conv history in LDS before any in-place ring write (explicit WAR barrier, Redline #8).
  st_lds = UOp.alloc((max(hist, 1), D_h), dtypes.float32, addrspace=AddrSpace.LOCAL)
  if hist > 0:
    j_h, e_h = UOp.range(hist, 2), UOp.range(epl, 3)
    lc_h = lane * epl + e_h
    ch_h = kv_h * D_h + lc_h
    s_pos = sp - hist + j_h
    ok_h = (s_pos >= 0) & is_q.logical_not()
    r_idx = (s_pos.maximum(0)) % R_conv
    val_h = ok_h.where(is_k.where(k_st[0, r_idx, ch_h].load(), v_st[0, r_idx, ch_h].load()), z0)
    b_st = st_lds[j_h, lc_h.valid(wave.eq(0))].store(val_h).end(e_h, j_h).barrier()
  else:
    b_st = st_lds[0, lane.valid(wave.eq(0))].store(z0).barrier()
  st_r, k_st_w, v_st_w = st_lds.after(b_st), k_st.after(b_st), v_st.after(b_st)

  # Preload static conv weights per channel into registers once per head.
  w_reg = UOp.alloc((epl, K_conv), dtypes.float32, addrspace=AddrSpace.REG)
  e_w, j_w = UOp.range(epl, 4), UOp.range(K_conv, 5)
  ch_w = kv_h * D_h + lane * epl + e_w
  w_init = w_reg[e_w, j_w].store(is_q.logical_not().where(
    is_k.where(w_kc[ch_w, j_w].load().float(), w_vc[ch_w, j_w].load().float()), z0)).end(j_w, e_w)
  w_r = w_reg.after(w_init)

  it = UOp.range((T_pad + waves - 1) // waves, 6)
  t_raw = wave + it * waves
  ok_t, t = t_raw < T_pad, t_raw.minimum(T_pad - 1)
  is_v = ok_t & (t < vtok)
  p_t = sp + t
  pos_ok = p_t >= 0
  kv_slot = (p_t.maximum(0) % N_phys) if ring else p_t.maximum(0).minimum(N_phys - 1)
  kv_ok = is_v & pos_ok & (UOp.const(True, dtypes.bool) if ring else (p_t < N_phys))
  st_slot = p_t.maximum(0) % R_conv
  ls = o1 if is_swa else _log_scale(p_t, log_floor, log_alpha)

  # Optional dynamic conv taps for token t (flipped in last dim to match specs/inkling2.py .flip(-1)).
  tap_reg = UOp.alloc((K_conv,), dtypes.float32, addrspace=AddrSpace.REG) if has_taps else None
  if tap_reg is not None and taps_k is not None and taps_v is not None:
    jt = UOp.range(K_conv, 7)
    t_off = kv_h * K_conv + (K_conv - 1 - jt)
    tv_ld = is_v.where(is_k.where(taps_k[0, t, t_off].load().float(), taps_v[0, t, t_off].load().float()), z0)
    tap_done = tap_reg.after(it)[jt].store(tv_ld).end(jt)
    tap_r = tap_reg.after(tap_done)
  else:
    tap_done, tap_r = None, None

  val_reg = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG)
  ss = _reg((1,), 0.0, it, *(() if tap_done is None else (tap_done,)))
  ec = UOp.range(epl, 8)
  lc = lane * epl + ec
  ch_c = kv_h * D_h + lc

  # Q value: q_in * q_clip
  qv = is_v.where(q_in[0, t, hq * D_h + lc].load().float() * q_clip[hq, lc].load().float(), z0)
  # K/V shortconv value: (cur + sum_j x_hist[t-hist+j] * w_eff[j]) * inv_s
  cur_kv = is_v.where(is_k.where(k_in[0, t, ch_c].load().float(), v_in[0, t, ch_c].load().float()), z0)
  acc_c, jc = _reg((1,), 0.0, it, ec, *(() if tap_done is None else (tap_done,))), UOp.range(K_conv, 9)
  rel_t = t - hist + jc
  in_hist = rel_t < 0
  xh = in_hist.where(
    st_r[(rel_t + hist).maximum(0).minimum(max(hist - 1, 0)), lc].load(),
    (is_v & ((sp + rel_t) >= 0)).where(is_k.where(k_in[0, rel_t.maximum(0).minimum(T_pad - 1), ch_c].load().float(),
                                                  v_in[0, rel_t.maximum(0).minimum(T_pad - 1), ch_c].load().float()), z0))
  w_eff = w_r[ec, jc].load() + (tap_r[jc].load() if tap_r is not None else z0)
  acc_d = acc_c[0].store(acc_c.after(jc)[0].load() + xh * w_eff).end(jc)
  kv_v = is_v.where((cur_kv + acc_c.after(acc_d)[0].load()) * inv_s, z0)

  yv = is_q.where(qv, kv_v)
  # Write K/V pre-conv inputs into ring states (O(T_pad) scatter, explicitly after WAR barrier b_st).
  c_done = UOp.group(
    val_reg.after(it)[ec].store(yv),
    ss[0].store(ss.after(ec)[0].load() + yv * yv),
    k_st_w[0, st_slot, ch_c.valid(is_k & is_v & pos_ok)].store(cur_kv),
    v_st_w[0, st_slot, ch_c.valid(is_vh & is_v & pos_ok)].store(cur_kv)).end(ec)

  tot_ss = warp_reduce(ss.after(c_done)[0].load(), Ops.ADD, full_wave=True)
  clip_sc = (tot_ss > lim2_u).where(lim_u * tot_ss.rsqrt(), o1)
  rms_sc = (tot_ss * inv_d + eps_u).rsqrt()
  sc_final = is_q.where(clip_sc * ls, is_k.where(clip_sc, rms_sc))

  val_r, eo = val_reg.after(c_done), UOp.range(epl, 10)
  lc_o = lane * epl + eo
  out_h = is_v.where(val_r[eo].load() * sc_final, z0).cast(dtypes.half)
  st_tok = UOp.group(
    q_out[0, hq, t, lc_o.valid(ok_t & is_q)].store(out_h),
    cache_kv[0, 0, kh, kv_slot, lc_o.valid(is_k & kv_ok)].store(out_h),
    cache_kv[1, 0, vh, kv_slot, lc_o.valid(is_vh & kv_ok)].store(out_h)).end(eo, it)
  return st_tok.end(lane, wave, g).sink(arg=KernelInfo(name="inkling2_qkv_conv_clip_kv", opts_to_apply=()))

@functools.cache
def moe_down_conv_res(D:int, K_conv:int, T_pad:int, R_conv:int, *, K_exp:int, E:int,
                      add_res:bool, has_scale:bool,
                      in_dt:DType, w_dt:DType, x_dt:DType|None=None,
                      prob_dt:DType|None=None, sc_dt:DType|None=None) -> UOp:
  assert D >= 1 and 1 <= K_conv <= 16 and R_conv >= T_pad + K_conv - 1, \
    f"invalid moe_down_conv_res D={D} K_conv={K_conv} R_conv={R_conv} T_pad={T_pad}"
  assert (not add_res) or (x_dt is not None), "add_res requires x_dt"
  assert (K_exp == 0) or (E >= 1 and prob_dt is not None), "K_exp>0 requires E>=1 and prob_dt"
  assert (not has_scale) or (K_exp > 0 and sc_dt is not None), "has_scale requires K_exp>0 and sc_dt"
  hist = K_conv - 1
  x_out = _p(0, (1, T_pad, D), dtypes.float32)
  state = _p(1, (1, R_conv, D), dtypes.float32)
  inp = _p(2, (1, T_pad, K_exp, D) if K_exp > 0 else (1, T_pad, D), in_dt)
  w_conv = _p(3, (D, K_conv), w_dt)
  s = 4
  x_cur = _p(s, (1, T_pad, D), x_dt) if add_res and x_dt is not None else None
  if x_cur is not None: s += 1
  sel = _p(s, (1, T_pad, K_exp), dtypes.int32) if K_exp > 0 else None
  probs = _p(s + 1, (1, T_pad, K_exp), prob_dt) if K_exp > 0 and prob_dt is not None else None
  if K_exp > 0: s += 2
  scale = _p(s, (E,), sc_dt) if has_scale and sc_dt is not None else None
  if scale is not None: s += 1
  sp, vtok = _unbind(_sv(s, "start_pos")), _vtok(T_pad, s + 1)

  # Zero-LDS VGPR shift-register sweep over t_blk tokens per WG; parallelized across T_pad & D.
  t_blk = 32 if (K_exp > 0 and T_pad >= 32) else (16 if (K_exp == 0 and T_pad >= 16) else T_pad)
  n_tb = (T_pad + t_blk - 1) // t_blk
  blk, tb = UOp.range((D + 31) // 32, 0, AxisType.GLOBAL), UOp.range(n_tb, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  d_raw = blk * 32 + lane
  ok_d, d = d_raw < D, d_raw.minimum(D - 1)
  t_start = tb * t_blk
  z0 = UOp.const(0.0, dtypes.float32)
  inv_s = UOp.const(1.0 / math.sqrt(K_conv + 1), dtypes.float32)

  def _eval_cur(t_i:UOp, is_vt:UOp, rid:int, *deps:UOp) -> UOp:
    if K_exp > 0 and sel is not None and probs is not None:
      acc_e, ki = _reg((1,), 0.0, *deps), UOp.range(K_exp, rid)
      eid = sel[0, t_i, ki].load().cast(dtypes.weakint)
      e_ok = (eid >= 0) & (eid < E)
      pk = probs[0, t_i, ki].load().float()
      sc = (e_ok.where(scale[eid.maximum(0).minimum(E - 1)].load().float(), z0) if scale is not None
            else e_ok.where(UOp.const(1.0, dtypes.float32), z0))
      ev = (is_vt & e_ok).where(inp[0, t_i, ki, d].load().float() * pk * sc, z0)
      e_done = acc_e[0].store(acc_e.after(ki)[0].load() + ev).end(ki)
      return acc_e.after(e_done)[0].load()
    return is_vt.where(inp[0, t_i, d].load().float(), z0)

  w_vs = [w_conv[d, j].load().float() for j in range(K_conv)]
  h_regs = [UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG) for _ in range(hist)]
  h_init_ops: list[UOp] = []
  for j in range(hist):
    t_h = t_start - hist + j
    s_pos = sp + t_h
    from_st = (s_pos >= 0).where(state[0, s_pos.maximum(0) % R_conv, d].load(), z0)
    if n_tb > 1:
      t_hs = t_h.maximum(0).minimum(T_pad - 1)
      from_in = _eval_cur(t_hs, (t_h >= 0) & (t_h < vtok) & (s_pos >= 0), 20 + j)
      h_val0 = (t_h < 0).where(from_st, from_in)
    else:
      h_val0 = from_st
    h_init_ops.append(h_regs[j][0].store(h_val0))
  hist_done = UOp.group(*h_init_ops) if h_init_ops else UOp.group()
  state_w = state.after(hist_done) if h_init_ops else state

  lt = UOp.range(t_blk, 2)
  t_raw = t_start + lt
  ok_t, t = t_raw < T_pad, t_raw.minimum(T_pad - 1)
  is_v = ok_t & (t < vtok)
  p_t = sp + t
  pos_ok = p_t >= 0
  cur = _eval_cur(t, is_v, 3, lt)

  h_vals = [h_regs[j].after(hist_done, lt)[0].load() for j in range(hist)]
  conv_acc = cur * w_vs[hist]
  for j in range(hist): conv_acc = conv_acc + h_vals[j] * w_vs[j]
  conv_out = (cur + conv_acc) * inv_s
  res_v = (x_cur[0, t, d].load().float() + conv_out) if x_cur is not None else conv_out

  st_out = UOp.group(
    x_out[0, t, d.valid(ok_d & ok_t)].store(is_v.where(res_v, z0)),
    state_w[0, p_t.maximum(0) % R_conv, d.valid(ok_d & is_v & pos_ok)].store(cur))
  if hist > 0:
    sh = h_regs[0].after(st_out)[0].store(h_vals[1] if hist > 1 else cur)
    for j in range(1, hist): sh = h_regs[j].after(sh)[0].store(h_vals[j + 1] if j + 1 < hist else cur)
    t_done = UOp.group(st_out, sh).end(lt)
  else:
    t_done = st_out.end(lt)
  return t_done.end(lane, tb, blk).sink(arg=KernelInfo(name="inkling2_moe_down_conv_res", opts_to_apply=()))

@functools.cache
def moe_sigmoid_topk(E:int, K:int, T_pad:int, *, has_bias:bool, routed_scale:float,
                     lg_dt:DType, bias_dt:DType|None=None) -> UOp:
  assert E >= K >= 1 and (not has_bias or bias_dt is not None), f"invalid moe_sigmoid_topk E={E} K={K}"
  sel_out, prob_out = _p(0, (1, T_pad, K), dtypes.int32), _p(1, (1, T_pad, K), dtypes.float32)
  logits = _p(2, (1, T_pad, E), lg_dt)
  bias = _p(3, (E,), bias_dt) if has_bias and bias_dt is not None else None
  vtok = _vtok(T_pad, 4 if bias is not None else 3)

  epl = (E + 31) // 32
  tok, lane = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_v = tok < vtok
  z0 = UOp.const(0.0, dtypes.float32)
  fneg, inf_i, neg_one = UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32), UOp.const(-1, dtypes.int32)

  sc_r = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG)
  rt_r = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG)
  j0 = UOp.range(epl, 1)
  e0 = j0 * 32 + lane
  ok_e, e0_s = is_v & (e0 < E), e0.minimum(E - 1)
  x = logits[0, tok, e0_s].load().float()
  x_fin = ok_e & (x - x).eq(z0)
  sc = x_fin.where(_sigmoid(x.maximum(-80.0).minimum(80.0)), z0)
  if bias is not None:
    b = bias[e0_s].load().float()
    rt = sc + b
    rt_fin = x_fin & (b - b).eq(z0) & (rt - rt).eq(z0)
  else:
    rt, rt_fin = sc, x_fin
  v_init = UOp.group(sc_r[j0].store(rt_fin.where(sc, z0)), rt_r[j0].store(rt_fin.where(rt, fneg))).end(j0)

  win_i = UOp.alloc((K,), dtypes.int32, addrspace=AddrSpace.REG)
  win_s = UOp.alloc((K,), dtypes.float32, addrspace=AddrSpace.REG)
  p_sum = _reg((1,), 0.0, v_init)
  ki = UOp.range(K, 2)
  bv, bs = _reg((1,), -math.inf, v_init, ki), _reg((1,), 0.0, v_init, ki)
  bi = (bi0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG).after(v_init, ki)).after(bi0[0].store(inf_i))
  j1 = UOp.range(epl, 3)
  e1 = (j1 * 32 + lane).cast(dtypes.int32)
  v1, s1 = rt_r.after(v_init, ki)[j1].load(), sc_r.after(v_init)[j1].load()
  cv, ci, cs = bv.after(j1)[0].load(), bi.after(j1)[0].load(), bs.after(j1)[0].load()
  tk1 = (v1 > cv) | (v1.eq(cv) & (e1 < ci))
  loc_done = UOp.group(bv[0].store(tk1.where(v1, cv)), bi[0].store(tk1.where(e1, ci)), bs[0].store(tk1.where(s1, cs))).end(j1)
  wv, wi, ws = bv.after(loc_done)[0].load(), bi.after(loc_done)[0].load(), bs.after(loc_done)[0].load()
  for m in (16, 8, 4, 2, 1):
    ov, oi, os_ = _lane_xor(wv, m, dpp=False), _lane_xor(wi, m, dpp=False), _lane_xor(ws, m, dpp=False)
    tk = (ov > wv) | (ov.eq(wv) & (oi < wi))
    wv, wi, ws = tk.where(ov, wv), tk.where(oi, wi), tk.where(os_, ws)
  win_ok = wv > fneg
  j2 = UOp.range(epl, 4)
  e2 = (j2 * 32 + lane).cast(dtypes.int32)
  clr = rt_r.after(loc_done)[j2].store((win_ok & e2.eq(wi)).where(fneg, rt_r.after(loc_done)[j2].load())).end(j2)
  k_done = UOp.group(
    clr,
    win_i.after(v_init)[ki].store(win_ok.where(wi, neg_one)),
    win_s.after(v_init)[ki].store(win_ok.where(ws, z0)),
    p_sum[0].store(p_sum.after(ki)[0].load() + win_ok.where(ws, z0))).end(ki)

  ps = p_sum.after(k_done)[0].load()
  inv_s = (ps > z0).where(ps.reciprocal() * UOp.const(routed_scale, dtypes.float32), z0)
  wi_r, ws_r, ko = win_i.after(k_done), win_s.after(k_done), UOp.range(K, 5)
  st = UOp.group(
    sel_out[0, tok, ko.valid(lane.eq(0))].store(is_v.where(wi_r[ko].load(), neg_one)),
    prob_out[0, tok, ko.valid(lane.eq(0))].store(is_v.where(ws_r[ko].load() * inv_s, z0))).end(ko)
  return st.end(lane, tok).sink(arg=KernelInfo(name="inkling2_moe_sigmoid_topk", opts_to_apply=()))

@functools.cache
def moe_situ_scale(H_ffn:int, K:int, E:int, T_pad:int, *, has_scale:bool,
                   situ_beta:float, situ_lin_beta:float,
                   gu_dt:DType, sc_dt:DType|None=None, out_dt:DType=dtypes.float32) -> UOp:
  assert H_ffn % 4 == 0 and K >= 1 and E >= 1 and (not has_scale or sc_dt is not None), \
    f"invalid moe_situ_scale H_ffn={H_ffn} K={K} E={E}"
  out = _p(0, (1, T_pad, K, H_ffn), out_dt)
  gu = _p(1, (1, T_pad, K, 2 * H_ffn), gu_dt)
  sel = _p(2, (1, T_pad, K), dtypes.int32)
  scale = _p(3, (E,), sc_dt) if has_scale and sc_dt is not None else None
  vtok = _vtok(T_pad, 4 if scale is not None else 3)

  n4 = H_ffn // 4
  waves = min(4, max(1, (n4 + 31) // 32))
  threads = waves * 32
  tok, ki = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(K, 1, AxisType.GLOBAL)
  blk = UOp.range((n4 + threads - 1) // threads, 2, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 3, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  i4, is_v = blk * threads + wave * 32 + lane, tok < vtok
  ok, d0 = i4 < n4, i4.minimum(n4 - 1) * 4
  eid = sel[0, tok, ki].load().cast(dtypes.weakint)
  e_ok = is_v & (eid >= 0) & (eid < E)
  z0, o1 = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)
  sc = (e_ok.where(scale[eid.maximum(0).minimum(E - 1)].load().float(), z0) if scale is not None else e_ok.where(o1, z0))
  gv, uv = _amd_load(gu[0, tok, ki, d0], 4), _amd_load(gu[0, tok, ki, H_ffn + d0], 4)
  b_u, inv_b = UOp.const(situ_beta, dtypes.float32), UOp.const(1.0 / situ_beta, dtypes.float32)
  lb_u, inv_lb = UOp.const(situ_lin_beta, dtypes.float32), UOp.const(1.0 / situ_lin_beta, dtypes.float32)
  sts: list[UOp] = []
  for j in range(4):
    g = e_ok.where(gv[j].float() * sc, z0)
    u = e_ok.where(uv[j].float() * sc, z0)
    act = e_ok.where(_tanh(g * inv_b) * b_u * _sigmoid(g) * _tanh(u * inv_lb) * lb_u, z0)
    sts.append(out[0, tok, ki, (d0 + j).valid(ok)].store(act.cast(out_dt)))
  return UOp.group(*sts).end(lane, wave, blk, ki, tok).sink(arg=KernelInfo(name="inkling2_moe_situ_scale", opts_to_apply=()))

@functools.cache
def rel_clip_bias(H:int, R:int, E:int, T_pad:int, *, arch:int, is_swa:bool,
                  rel_clip:float, log_floor:int, log_alpha:float,
                  rel_dt:DType, clip_dt:DType, bias_dt:DType) -> UOp:
  assert arch in (11, 12) and R >= 4 and R % 4 == 0 and E >= 1 and H >= 1, f"invalid rel_clip_bias H={H} R={R} E={E}"
  out = _p(0, (1, H, T_pad, E), dtypes.float32)
  rel_in = _p(1, (1, T_pad, H * R), rel_dt)
  w_clip = _p(2, (H, R), clip_dt)
  w_bias = _p(3, (E, R), bias_dt)
  sp, vtok = _unbind(_sv(4, "start_pos")), _vtok(T_pad, 5)
  z0, o1 = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)
  lim_u, lim2_u = UOp.const(rel_clip, dtypes.float32), UOp.const(rel_clip * rel_clip, dtypes.float32)

  if T_pad >= 16 and T_pad % 16 == 0 and R % 16 == 0 and R <= 32:
    # WMMA path: 1 WG per (h, mb=16 tokens), 4 waves split E tiles, R=16 is 1 WMMA K-step!
    is_r4 = arch == 12
    frag_n = 8 if is_r4 else 16
    waves = 4
    n_k16, e_tiles = R // 16, (E + 15) // 16
    e_steps = (e_tiles + waves - 1) // waves
    mb, h = UOp.range(T_pad // 16, 0, AxisType.GLOBAL), UOp.range(H, 1, AxisType.GLOBAL)
    wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
    col, lg = lane % 16, lane // 16

    q_lds = UOp.alloc((2, 16, R), dtypes.half, addrspace=AddrSpace.LOCAL)
    # Wave 0 lanes 0..15 compute q_norm (split hi+lo for FP32-exact WMMA) for the 16 tokens in this M-tile.
    t_row = mb * 16 + col
    is_vt = t_row < vtok
    ls_t = o1 if is_swa else _log_scale(sp + t_row, log_floor, log_alpha)
    qr_reg = UOp.alloc((R,), dtypes.float32, addrspace=AddrSpace.REG)
    ss_t, ri1 = _reg((1,), 0.0), UOp.range(R, 3)
    qv = is_vt.where(rel_in[0, t_row, h * R + ri1].load().float() * w_clip[h, ri1].load().float(), z0)
    q1_done = UOp.group(qr_reg[ri1].store(qv), ss_t[0].store(ss_t.after(ri1)[0].load() + qv * qv)).end(ri1)
    ss_v = ss_t.after(q1_done)[0].load()
    q_sc = (ss_v > lim2_u).where(lim_u * ss_v.rsqrt(), o1) * ls_t
    ri2 = UOp.range(R, 4)
    qf = is_vt.where(qr_reg.after(q1_done)[ri2].load() * q_sc, z0)
    qh = qf.cast(dtypes.half)
    ql = (qf - qh.float()).cast(dtypes.half)
    b_q = UOp.group(
      q_lds[0, col.valid(wave.eq(0) & lg.eq(0)), ri2].store(qh),
      q_lds[1, col.valid(wave.eq(0) & lg.eq(0)), ri2].store(ql)).end(ri2).barrier()
    q_r = q_lds.after(b_q)

    es = UOp.range(e_steps, 5)
    et = wave + es * waves
    ok_et = et < e_tiles
    nr_raw = et.minimum(e_tiles - 1) * 16 + col
    ok_n, nr = ok_et & (nr_raw < E), nr_raw.minimum(E - 1)
    acc, ks = _reg((8,), 0.0, b_q, es), UOp.range(n_k16, 6)
    k0 = ks * 16 + (lg * 8 if is_r4 else UOp.const(0, dtypes.weakint))
    a_hi = UOp.stack(*(q_r[0, col, k0 + j].load() for j in range(frag_n)))
    a_lo = UOp.stack(*(q_r[1, col, k0 + j].load() for j in range(frag_n)))
    b_mask = None if (E % 16 == 0) else ok_n
    b_hi, b_lo = (_load_f32_split(w_bias, nr, k0, frag_n, mask=b_mask) if bias_dt != dtypes.half
                  else (_load_h_frag(w_bias, nr, k0, bias_dt, frag_n, mask=b_mask), None))
    wm_done = acc.store(_wmma_dot(a_hi, a_lo, b_hi, b_lo, acc.after(ks))).end(ks)
    eo = UOp.range(8, 7, AxisType.UPCAST)
    om = mb * 16 + (lg * 8 + eo if is_r4 else eo * 2 + lg)
    st = out[0, h, om, nr.valid(ok_n)].store((om < vtok).where(acc.after(wm_done)[eo].load(), z0)).end(eo, es)
    return st.end(lane, wave, h, mb).sink(arg=KernelInfo(name="inkling2_rel_clip_bias", opts_to_apply=()))

  # Small-T_pad path (decode T_pad=1, DFlash verify T_pad=4): waves split E, q_norm cached in tiny R-float LDS.
  waves = min(4, max(1, (E + 31) // 32))
  threads = waves * 32
  tok, h = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(H, 1, AxisType.GLOBAL)
  eb = UOp.range((E + threads - 1) // threads, 2, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 3, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, is_v = wave * 32 + lane, tok < vtok
  ls = o1 if is_swa else _log_scale(sp + tok, log_floor, log_alpha)

  q_lds = UOp.alloc((R,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  r_it = (R + 31) // 32
  qr = UOp.alloc((r_it,), dtypes.float32, addrspace=AddrSpace.REG)
  ss, ri1 = _reg((1,), 0.0), UOp.range(r_it, 4)
  r_raw = ri1 * 32 + lane
  ok_r, r_s = r_raw < R, r_raw.minimum(R - 1)
  qv = (is_v & ok_r).where(rel_in[0, tok, h * R + r_s].load().float() * w_clip[h, r_s].load().float(), z0)
  q1 = UOp.group(qr[ri1].store(qv), ss[0].store(ss.after(ri1)[0].load() + qv * qv)).end(ri1)
  tot_ss = warp_reduce(ss.after(q1)[0].load(), Ops.ADD, full_wave=True)
  q_sc = (tot_ss > lim2_u).where(lim_u * tot_ss.rsqrt(), o1) * ls
  ri2 = UOp.range(r_it, 5)
  r2_raw = ri2 * 32 + lane
  b_q = q_lds[r2_raw.minimum(R - 1).valid(wave.eq(0) & (r2_raw < R))].store(
    is_v.where(qr.after(q1)[ri2].load() * q_sc, z0)).end(ri2).barrier()
  q_r = q_lds.after(b_q)

  e_raw = eb * threads + tid
  ok_e, e_s = e_raw < E, e_raw.minimum(E - 1)
  acc, k4 = _reg((1,), 0.0, b_q), UOp.range(R // 4, 6)
  bv = _amd_load(w_bias[e_s, k4 * 4], 4)
  dot4 = (q_r[k4 * 4].load() * bv[0].float() + q_r[k4 * 4 + 1].load() * bv[1].float() +
          q_r[k4 * 4 + 2].load() * bv[2].float() + q_r[k4 * 4 + 3].load() * bv[3].float())
  d_done = acc[0].store(acc.after(k4)[0].load() + dot4).end(k4)
  return out[0, h, tok, e_s.valid(ok_e)].store(is_v.where(acc.after(d_done)[0].load(), z0)).end(
    lane, wave, eb, h, tok).sink(arg=KernelInfo(name="inkling2_rel_clip_bias", opts_to_apply=()))

@functools.cache
def attn_gate_static(H:int, D_h:int, T_pad:int, *, attn_dt:DType, gate_dt:DType, out_dt:DType) -> UOp:
  assert D_h % 4 == 0, f"attn_gate_static requires head_dim % 4 == 0, got {D_h}"
  out = _p(0, (1, T_pad, H * D_h), out_dt)
  attn, gate = _p(1, (1, H, T_pad, D_h), attn_dt), _p(2, (1, T_pad, H * D_h), gate_dt)
  vtok, total4 = _vtok(T_pad, 3), (H * D_h) // 4
  waves = min(8, max(1, (total4 + 31) // 32))
  threads = waves * 32
  tok, blk = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range((total4 + threads - 1) // threads, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  i4, is_v, z0 = blk * threads + wave * 32 + lane, tok < vtok, UOp.const(0.0, dtypes.float32)
  ok, d0 = i4 < total4, i4.minimum(total4 - 1) * 4
  h, dh = d0 // D_h, d0 % D_h
  av, gv = _amd_load(attn[0, h, tok, dh], 4), _amd_load(gate[0, tok, d0], 4)
  st = UOp.group(*(out[0, tok, (d0 + j).valid(ok)].store(
    is_v.where(av[j].float() * _sigmoid(gv[j].float()), z0).cast(out_dt)) for j in range(4)))
  return st.end(lane, wave, blk, tok).sink(arg=KernelInfo(name="inkling2_attn_gate", opts_to_apply=()))

@functools.cache
def loop_ctrl_down(D:int, R:int, T_pad:int, *, arch:int, h_stride:int, h_off:int, m_stride:int, m_off:int,
                   eps:float, h_dt:DType, m_dt:DType, w_dt:DType) -> UOp:
  assert arch in (11, 12) and D >= 16 and D % 16 == 0 and R >= 4 and R % 4 == 0, f"invalid loop_ctrl_down D={D} R={R}"
  z_out = _p(0, (1, T_pad, R), dtypes.float32)
  h_in = _p(1, (1, T_pad, D) if h_stride == 1 else (1, T_pad, h_stride, D), h_dt)
  m_in = _p(2, (1, T_pad, D) if m_stride == 1 else (1, T_pad, m_stride, D), m_dt)
  w_down = _p(3, (R, 2 * D), w_dt)
  vtok = _vtok(T_pad, 4)
  z0, inv_d, eps_u = UOp.const(0.0, dtypes.float32), UOp.const(1.0 / D, dtypes.float32), UOp.const(eps, dtypes.float32)

  def _h_ptr(t_i:UOp, d_i:UOp) -> UOp: return h_in[0, t_i, d_i] if h_stride == 1 else h_in[0, t_i, h_off, d_i]
  def _m_ptr(t_i:UOp, d_i:UOp) -> UOp: return m_in[0, t_i, d_i] if m_stride == 1 else m_in[0, t_i, m_off, d_i]

  if T_pad >= 16 and T_pad % 16 == 0 and R % 16 == 0:
    is_r4 = arch == 12
    frag_n = 8 if is_r4 else 16
    n_k16, r_tiles = D // 16, R // 16
    tn = 2 if r_tiles >= 2 else 1
    n_blks = (r_tiles + tn - 1) // tn
    wk = 4 if n_k16 >= 8 else (2 if n_k16 >= 4 else 1)
    k_steps = (n_k16 + wk - 1) // wk
    mb, nb = UOp.range(T_pad // 16, 0, AxisType.GLOBAL), UOp.range(n_blks, 1, AxisType.GLOBAL)
    wave_k, lane = UOp.range(wk, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
    col, lg = lane % 16, lane // 16
    mr = mb * 16 + col
    ok_m = mr < vtok

    acc_h, acc_m = _reg((tn, 8), 0.0), _reg((tn, 8), 0.0)
    ss_h, ss_m = _reg((1,), 0.0), _reg((1,), 0.0)
    ks = UOp.range(k_steps, 3)
    k_idx = wave_k + ks * wk
    ok_k = k_idx < n_k16
    k0 = k_idx.minimum(n_k16 - 1) * 16 + (lg * 8 if is_r4 else UOp.const(0, dtypes.weakint))
    mask_k = ok_k & ok_m
    hv_hi, hv_lo, mv_hi, mv_lo, sh_k, sm_k = [], [], [], [], z0, z0
    for c in range(frag_n // 4):
      h4, m4 = _amd_load(_h_ptr(mr, k0 + c * 4), 4), _amd_load(_m_ptr(mr, k0 + c * 4), 4)
      for j in range(4):
        hf, mf = mask_k.where(h4[j].float(), z0), mask_k.where(m4[j].float(), z0)
        sh_k, sm_k = sh_k + hf * hf, sm_k + mf * mf
        hh, mh = hf.cast(dtypes.half), mf.cast(dtypes.half)
        hv_hi.append(hh)
        hv_lo.append((hf - hh.float()).cast(dtypes.half))
        mv_hi.append(mh)
        mv_lo.append((mf - mh.float()).cast(dtypes.half))
    ah_hi, ah_lo = UOp.stack(*hv_hi), UOp.stack(*hv_lo)
    am_hi, am_lo = UOp.stack(*mv_hi), UOp.stack(*mv_lo)
    ss_st = UOp.group(ss_h[0].store(ss_h.after(ks)[0].load() + sh_k), ss_m[0].store(ss_m.after(ks)[0].load() + sm_k))
    tj = UOp.range(tn, 4)
    nr = ((nb * tn + tj) * 16 + col).minimum(R - 1)
    bh_hi, bh_lo = _load_f32_split(w_down, nr, k0, frag_n) if w_dt != dtypes.half else (_load_h_frag(w_down, nr, k0, w_dt, frag_n), None)
    bm_hi, bm_lo = _load_f32_split(w_down, nr, D + k0, frag_n) if w_dt != dtypes.half else (_load_h_frag(w_down, nr, D + k0, w_dt, frag_n), None)
    wm_st = UOp.group(
      acc_h[tj].store(_wmma_dot(ah_hi, ah_lo, bh_hi, bh_lo, acc_h.after(ks, tj)[tj])),
      acc_m[tj].store(_wmma_dot(am_hi, am_lo, bm_hi, bm_lo, acc_m.after(ks, tj)[tj]))).end(tj)
    k_done = UOp.group(ss_st, wm_st).end(ks)

    sh_v, sm_v = ss_h.after(k_done)[0].load(), ss_m.after(k_done)[0].load()
    if is_r4:
      sh_v, sm_v = sh_v + _lane_xor(sh_v, 16, dpp=False), sm_v + _lane_xor(sm_v, 16, dpp=False)
    # Distinct LDS buffers for rms sums (ss_lds) and split-K WMMA accumulators (acc_lds) (Redline #3).
    ss_lds = UOp.alloc((wk, 2, 16), dtypes.float32, addrspace=AddrSpace.LOCAL)
    b_ss = UOp.group(
      ss_lds[wave_k, 0, col.valid(lg.eq(0))].store(sh_v),
      ss_lds[wave_k, 1, col.valid(lg.eq(0))].store(sm_v)).barrier()
    ss_r = ss_lds.after(b_ss)
    ah_f_r, am_f_r = acc_h.after(k_done), acc_m.after(k_done)

    if wk == 1:
      tj_o, eo = UOp.range(tn, 10), UOp.range(8, 11, AxisType.UPCAST)
      m_loc = lg * 8 + eo if is_r4 else eo * 2 + lg
      om = mb * 16 + m_loc
      on_raw = (nb * tn + tj_o) * 16 + col
      inv_h = (ss_r[0, 0, m_loc].load() * inv_d + eps_u).rsqrt()
      inv_m = (ss_r[0, 1, m_loc].load() * inv_d + eps_u).rsqrt()
      val = (om < vtok).where(ah_f_r[tj_o, eo].load() * inv_h + am_f_r[tj_o, eo].load() * inv_m, z0)
      st = z_out[0, om, on_raw.minimum(R - 1).valid(on_raw < R)].store(val).end(eo, tj_o)
    else:
      acc_lds = UOp.alloc((wk, 2, 32, 8), dtypes.float32, addrspace=AddrSpace.LOCAL)
      tj_o = UOp.range(tn, 10)
      es, eo = UOp.range(8, 11, AxisType.UPCAST), UOp.range(8, 12, AxisType.UPCAST)
      wk1, wk2, wk3, wk4 = UOp.range(wk, 13), UOp.range(wk, 14), UOp.range(wk, 15), UOp.range(wk, 16)
      b_a = UOp.group(
        acc_lds.after(tj_o)[wave_k, 0, lane, es].store(ah_f_r[tj_o, es].load()),
        acc_lds.after(tj_o)[wave_k, 1, lane, es].store(am_f_r[tj_o, es].load())).end(es).barrier()
      ar = acc_lds.after(b_a)
      m_loc = lg * 8 + eo if is_r4 else eo * 2 + lg
      om, on_raw = mb * 16 + m_loc, (nb * tn + tj_o) * 16 + col
      tot_h = ar[wk1, 0, lane, eo].load().reduce(wk1, arg=(Ops.ADD, 0))
      tot_m = ar[wk2, 1, lane, eo].load().reduce(wk2, arg=(Ops.ADD, 0))
      inv_h = (ss_r[wk3, 0, m_loc].load().reduce(wk3, arg=(Ops.ADD, 0)) * inv_d + eps_u).rsqrt()
      inv_m = (ss_r[wk4, 1, m_loc].load().reduce(wk4, arg=(Ops.ADD, 0)) * inv_d + eps_u).rsqrt()
      val = (om < vtok).where(tot_h * inv_h + tot_m * inv_m, z0)
      st = z_out[0, om, on_raw.minimum(R - 1).valid(wave_k.eq(0) & (on_raw < R))].store(val).end(eo).barrier().end(tj_o)
    return st.end(lane, wave_k, nb, mb).sink(arg=KernelInfo(name="inkling2_loop_ctrl_down", opts_to_apply=()))

  # Small-T_pad / decode path: native f16 weight loads, 4 waves across D.
  n4 = D // 4
  waves = min(4, max(1, (n4 + 31) // 32))
  threads, steps = waves * 32, (n4 + waves * 32 - 1) // (waves * 32)
  tok, r = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(R, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, is_v = wave * 32 + lane, tok < vtok
  acc, s = _reg((4,), 0.0), UOp.range(steps, 3)
  ok_d, d0 = (i4 := tid + s * threads) < n4, i4.minimum(n4 - 1) * 4
  h4, m4 = _amd_load(_h_ptr(tok, d0), 4), _amd_load(_m_ptr(tok, d0), 4)
  wh4, wm4 = _amd_load(w_down[r, d0], 4), _amd_load(w_down[r, D + d0], 4)
  hf = [(ok_d & is_v).where(h4[j].float(), z0) for j in range(4)]
  mf = [(ok_d & is_v).where(m4[j].float(), z0) for j in range(4)]
  sh_s = hf[0]*hf[0] + hf[1]*hf[1] + hf[2]*hf[2] + hf[3]*hf[3]
  sm_s = mf[0]*mf[0] + mf[1]*mf[1] + mf[2]*mf[2] + mf[3]*mf[3]
  dh_s = hf[0]*wh4[0].float() + hf[1]*wh4[1].float() + hf[2]*wh4[2].float() + hf[3]*wh4[3].float()
  dm_s = mf[0]*wm4[0].float() + mf[1]*wm4[1].float() + mf[2]*wm4[2].float() + mf[3]*wm4[3].float()
  p1 = UOp.group(*(acc[k].store(acc.after(s)[k].load() + v) for k, v in enumerate((sh_s, sm_s, dh_s, dm_s)))).end(s)
  if waves > 1:
    lds = UOp.alloc((4, waves), dtypes.float32, addrspace=AddrSpace.LOCAL)
    b1 = UOp.group(*(lds[k, wave.valid(lane.eq(0))].store(warp_reduce(acc.after(p1)[k].load(), full_wave=True)) for k in range(4))).barrier()
    lr = lds.after(b1)
    sh2, sm2, dh, dm = (lr[k, wk_r := UOp.range(waves, 4 + k)].load().reduce(wk_r, arg=(Ops.ADD, 0)) for k in range(4))
  else:
    sh2, sm2, dh, dm = (warp_reduce(acc.after(p1)[k].load(), full_wave=True) for k in range(4))
  zv = is_v.where(dh * (sh2 * inv_d + eps_u).rsqrt() + dm * (sm2 * inv_d + eps_u).rsqrt(), z0)
  return z_out[0, tok, r.valid(wave.eq(0) & lane.eq(0))].store(zv).end(lane, wave, r, tok).sink(
    arg=KernelInfo(name="inkling2_loop_ctrl_down", opts_to_apply=()))

@functools.cache
def loop_ctrl_update(D:int, R:int, T_pad:int, *, arch:int, h_stride:int, h_off:int, m_stride:int, m_off:int,
                     h_dt:DType, m_dt:DType, z_dt:DType, wf_dt:DType, wg_dt:DType) -> UOp:
  assert arch in (11, 12) and D >= 4 and D % 4 == 0 and R >= 4 and R % 4 == 0, f"invalid loop_ctrl_update D={D} R={R}"
  out = _p(0, (1, T_pad, D), dtypes.float32)
  h_in = _p(1, (1, T_pad, D) if h_stride == 1 else (1, T_pad, h_stride, D), h_dt)
  m_in = _p(2, (1, T_pad, D) if m_stride == 1 else (1, T_pad, m_stride, D), m_dt)
  z_in = _p(3, (1, T_pad, R), z_dt)
  w_f, w_g = _p(4, (D, R), wf_dt), _p(5, (D, R), wg_dt)
  vtok = _vtok(T_pad, 6)
  z0, o1 = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)

  def _h_val(t_i:UOp, d_i:UOp) -> UOp: return (h_in[0, t_i, d_i] if h_stride == 1 else h_in[0, t_i, h_off, d_i]).load().float()
  def _m_val(t_i:UOp, d_i:UOp) -> UOp: return (m_in[0, t_i, d_i] if m_stride == 1 else m_in[0, t_i, m_off, d_i]).load().float()

  if T_pad >= 16 and T_pad % 16 == 0 and R % 16 == 0 and D % 16 == 0:
    is_r4 = arch == 12
    frag_n = 8 if is_r4 else 16
    n_k16, d_tiles = R // 16, D // 16
    tn = 2 if d_tiles >= 2 else 1
    n_blks = (d_tiles + tn - 1) // tn
    mb, nb = UOp.range(T_pad // 16, 0, AxisType.GLOBAL), UOp.range(n_blks, 1, AxisType.GLOBAL)
    lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
    col, lg = lane % 16, lane // 16
    mr = mb * 16 + col
    ok_m = mr < vtok
    z2d = z_in.reshape(T_pad, R)

    acc_f, acc_g = _reg((tn, 8), 0.0), _reg((tn, 8), 0.0)
    ks = UOp.range(n_k16, 2)
    k0 = ks * 16 + (lg * 8 if is_r4 else UOp.const(0, dtypes.weakint))
    a_hi, a_lo = _load_f32_split(z2d, mr, k0, frag_n, mask=ok_m)
    tj = UOp.range(tn, 3)
    nr = ((nb * tn + tj) * 16 + col).minimum(D - 1)
    bf_hi, bf_lo = _load_f32_split(w_f, nr, k0, frag_n) if wf_dt != dtypes.half else (_load_h_frag(w_f, nr, k0, wf_dt, frag_n), None)
    bg_hi, bg_lo = _load_f32_split(w_g, nr, k0, frag_n) if wg_dt != dtypes.half else (_load_h_frag(w_g, nr, k0, wg_dt, frag_n), None)
    wm_done = UOp.group(
      acc_f[tj].store(_wmma_dot(a_hi, a_lo, bf_hi, bf_lo, acc_f.after(ks, tj)[tj])),
      acc_g[tj].store(_wmma_dot(a_hi, a_lo, bg_hi, bg_lo, acc_g.after(ks, tj)[tj]))).end(tj, ks)
    af_r, ag_r = acc_f.after(wm_done), acc_g.after(wm_done)
    tj_o, eo = UOp.range(tn, 4), UOp.range(8, 5)
    om = mb * 16 + (lg * 8 + eo if is_r4 else eo * 2 + lg)
    on_raw = (nb * tn + tj_o) * 16 + col
    on_s = on_raw.minimum(D - 1)
    is_vo = om < vtok
    val = is_vo.where(_h_val(om, on_s) * (o1 - _tanh(af_r[tj_o, eo].load())) + _m_val(om, on_s) * _tanh(ag_r[tj_o, eo].load()), z0)
    return out[0, om, on_s.valid(on_raw < D)].store(val).end(eo, tj_o, lane, nb, mb).sink(
      arg=KernelInfo(name="inkling2_loop_ctrl_update", opts_to_apply=()))

  # Small-T_pad / decode path: native f16 weight loads, 16 lanes per output dim.
  dg, tok = UOp.range((D + 7) // 8, 0, AxisType.GLOBAL), UOp.range(T_pad, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(4, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  slane, d_raw = lane % 16, dg * 8 + wave * 2 + lane // 16
  ok_d, d_s, is_v = d_raw < D, d_raw.minimum(D - 1), tok < vtok
  acc_f, acc_g, rk = _reg((1,), 0.0), _reg((1,), 0.0), UOp.range((R + 63) // 64, 3)
  r0 = rk * 64 + slane * 4
  ok_r, r_s = r0 < R, r0.minimum(R - 4)
  z4, wf4, wg4 = _amd_load(z_in[0, tok, r_s], 4), _amd_load(w_f[d_s, r_s], 4), _amd_load(w_g[d_s, r_s], 4)
  df = sum(((ok_r & is_v).where(z4[j].float() * wf4[j].float(), z0) for j in range(4)), z0)
  dg_v = sum(((ok_r & is_v).where(z4[j].float() * wg4[j].float(), z0) for j in range(4)), z0)
  p1 = UOp.group(acc_f[0].store(acc_f.after(rk)[0].load() + df), acc_g[0].store(acc_g.after(rk)[0].load() + dg_v)).end(rk)
  fv = _tanh(warp_reduce(acc_f.after(p1)[0].load()))
  gv = _tanh(warp_reduce(acc_g.after(p1)[0].load()))
  val = is_v.where(_h_val(tok, d_s) * (o1 - fv) + _m_val(tok, d_s) * gv, z0)
  return out[0, tok, d_s.valid(slane.eq(0) & ok_d)].store(val).end(lane, wave, tok, dg).sink(
    arg=KernelInfo(name="inkling2_loop_ctrl_update", opts_to_apply=()))
