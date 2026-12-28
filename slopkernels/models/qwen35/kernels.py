from __future__ import annotations
import functools
from tinygrad import UOp
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.uop.ops import AxisType, KernelInfo, Ops
from slopkernels.models.kernels import _GRID_LEN, _block_sum, _dequant_group, _p, _v, _vtok
from slopkernels.src.amd import (LOG2E, WARP_SIZE, _amd_fdot2, _amd_load, _cvt_pk_f16, _fast_exp2, _fast_fmax,
                                 _fast_log2, _reg, _unbind, warp_reduce)
from slopkernels.src.amd_gguf import IQ3_XXS, _load_grid_lds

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
  tid, dev_i = wave * 32 + lane, UOp.range(ndev, 10, AxisType.DEVICE)
  tok_raw = tokens[0, tok].load().cast(dtypes.weakint)
  loc = tok_raw - dev_i * v_loc
  in_sh, loc_s = (tok < vtok) & (tok_raw < vocab_size) & (loc >= 0) & (loc < v_loc), loc.maximum(0).minimum(v_loc - 1)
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
  return p1.end(lane, wave, tok).sink(arg=KernelInfo(name="qwen35_embd_shard", opts_to_apply=(), implicit_barriers=False))

@functools.cache
def res_norm(dim:int, T_pad:int, *, eps:float, last_only:bool, has_sub:bool, sub_dt:DType, w_dt:DType, h_dt:DType) -> UOp:
  assert dim % 4 == 0, f"res_norm requires dim % 4 == 0, got {dim}"
  write_x = has_sub and not last_only
  s0 = 2 if write_x else 1
  x_out = _p(0, (1, T_pad, dim), dtypes.float32) if write_x else None
  h_out = _p(1 if write_x else 0, (1, 1 if last_only else T_pad, dim), h_dt)
  x_in = _p(s0, (1, T_pad, dim), dtypes.float32)
  sub_out = _p(s0 + 1, (1, T_pad, dim), sub_dt) if has_sub else None
  w_next = _p(s0 + (2 if has_sub else 1), (dim,), w_dt)
  vtok = _vtok(T_pad, s0 + (3 if has_sub else 2))
  if last_only: tok_r, tok, h_row = UOp.range(1, 0, AxisType.GLOBAL), vtok - 1, UOp.const(0, dtypes.weakint)
  else: tok_r = tok = h_row = UOp.range(vtok, 0, AxisType.GLOBAL)
  n4 = dim // 4
  waves = min(16 if (last_only or T_pad < 32) else 4, max(1, (n4 + 31) // 32))
  threads, steps = waves * 32, (n4 + waves * 32 - 1) // (waves * 32)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, z = wave * 32 + lane, UOp.const(0.0, dtypes.float32)
  buf = UOp.alloc((steps, 4), dtypes.float32, addrspace=AddrSpace.REG)
  lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None

  ss, s1 = _reg((1,), 0.0), UOp.range(steps, 2)
  i1 = tid + s1 * threads
  ok1, d1 = i1 < n4, i1.minimum(n4 - 1) * 4
  xv1 = _amd_load(x_in[0, tok, d1], 4)
  if sub_out is not None:
    sv1 = _amd_load(sub_out[0, tok, d1], 4)
    xn = [xv1[j] + sv1[j].float() for j in range(4)]
  else:
    xn = [xv1[j] for j in range(4)]
  p1_ops = [*(buf[s1, j].store(xn[j]) for j in range(4)),
            ss[0].store(ss.after(s1)[0].load() + ok1.where(xn[0]*xn[0] + xn[1]*xn[1] + xn[2]*xn[2] + xn[3]*xn[3], z))]
  if x_out is not None: p1_ops = [*(x_out[0, tok, (d1 + j).valid(ok1)].store(xn[j]) for j in range(4)), *p1_ops]
  p1 = UOp.group(*p1_ops).end(s1)
  tot, dep = _block_sum(ss.after(p1)[0].load(), wave, lane, waves, lds, 3, p1)
  inv = (tot * UOp.const(1.0 / dim, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()

  buf1, s2 = buf.after(*dep), UOp.range(steps, 4)
  i2 = tid + s2 * threads
  ok2, d2 = i2 < n4, i2.minimum(n4 - 1) * 4
  wn2 = _amd_load(w_next[d2], 4)
  p2 = UOp.group(*(h_out[0, h_row, (d2 + j).valid(ok2)].store(
    (buf1[s2, j].load() * inv * wn2[j].float()).cast(h_dt)) for j in range(4))).end(s2)
  return (UOp.group(p1, p2) if x_out is not None else p2).end(lane, wave, tok_r).sink(
    arg=KernelInfo(name="qwen35_res_norm", opts_to_apply=(), implicit_barriers=False))

@functools.cache
def gdn_ab(H_v:int, D:int, T_pad:int, *, x_dt:DType, wa_dt:DType, wb_dt:DType, dt_dt:DType, a_dt:DType) -> UOp:
  assert D % 8 == 0, f"gdn_ab requires D % 8 == 0, got {D}"
  beta_out, alpha_out = _p(0, (1, H_v, T_pad), dtypes.float32), _p(1, (1, H_v, T_pad, 1), dtypes.float32)
  x = _p(2, (1, T_pad, D), x_dt)
  w_alpha, w_beta = _p(3, (H_v, D), wa_dt), _p(4, (H_v, D), wb_dt)
  dt_bias, ssm_a = _p(5, (H_v,), dt_dt), _p(6, (H_v,), a_dt)
  vtok, bt, n_k = _vtok(T_pad, 7), min(T_pad, 8), (D + 255) // 256
  t_blks, waves = (T_pad + bt - 1) // bt, min(4, n_k)
  steps = (n_k + waves - 1) // waves
  wg = UOp.range(t_blks * H_v, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  t_base, h = (wg // H_v) * bt, wg % H_v
  z0, o1, ln2 = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32), UOp.const(1.0 / LOG2E, dtypes.float32)
  acc_a, acc_b = _reg((bt,), 0.0), _reg((bt,), 0.0)
  r_act, s = UOp.range((t_base < vtok).cast(dtypes.weakint), 2), UOp.range(steps, 3)
  base_k = (wave + s * waves) * 256 + lane * 8
  ok_k, bk_s = base_k < D, base_k.minimum(D - 8)
  def _ld_pk8(buf:UOp, idx:tuple[UOp, ...], dt:DType) -> list[UOp]:
    if dt == dtypes.half:
      u = _amd_load(buf[idx], 8).bitcast(dtypes.uint32)
      return [u[j] for j in range(4)]
    a, b = _amd_load(buf[idx], 4), _amd_load(buf[(*idx[:-1], idx[-1] + 4)], 4)
    return [_cvt_pk_f16(a[0].float(), a[1].float()), _cvt_pk_f16(a[2].float(), a[3].float()),
            _cvt_pk_f16(b[0].float(), b[1].float()), _cvt_pk_f16(b[2].float(), b[3].float())]
  wa_v, wb_v = _ld_pk8(w_alpha, (h, bk_s), wa_dt), _ld_pk8(w_beta, (h, bk_s), wb_dt)
  ti = UOp.range(bt, 4)
  t_s = (t_base + ti).minimum(T_pad - 1)
  x_pk = _ld_pk8(x, (UOp.const(0, dtypes.weakint), t_s, bk_s), x_dt)
  va, vb = (va0 := acc_a.after(r_act, s)[ti].load()), (vb0 := acc_b.after(r_act, s)[ti].load())
  for j in range(4): va, vb = _amd_fdot2(wa_v[j], x_pk[j], va), _amd_fdot2(wb_v[j], x_pk[j], vb)
  k_done = UOp.group(acc_a[ti].store(ok_k.where(va, va0)), acc_b[ti].store(ok_k.where(vb, vb0))).end(ti, s, r_act)
  if waves > 1:
    lds, t_s2 = UOp.alloc((2, bt, waves), dtypes.float32, addrspace=AddrSpace.LOCAL), UOp.range(bt, 5)
    b1 = UOp.group(
      lds[0, t_s2, wave.valid(lane.eq(0))].store(warp_reduce(acc_a.after(k_done)[t_s2].load(), full_wave=True, dpp=True)),
      lds[1, t_s2, wave.valid(lane.eq(0))].store(warp_reduce(acc_b.after(k_done)[t_s2].load(), full_wave=True, dpp=True))).end(t_s2).barrier()
    lds_r, t_o, wk1, wk2 = lds.after(b1), UOp.range(bt, 6), UOp.range(waves, 7), UOp.range(waves, 8)
    a_tot = lds_r[0, t_o, wk1].load().reduce(wk1, arg=(Ops.ADD, 0))
    b_tot = lds_r[1, t_o, wk2].load().reduce(wk2, arg=(Ops.ADD, 0))
  else:
    t_o = UOp.range(bt, 6)
    a_tot = warp_reduce(acc_a.after(k_done)[t_o].load(), full_wave=True, dpp=True)
    b_tot = warp_reduce(acc_b.after(k_done)[t_o].load(), full_wave=True, dpp=True)
  tg = t_base + t_o
  ok_o, is_v = (tg < T_pad) & wave.eq(0) & lane.eq(0), tg < vtok
  beta_v = is_v.where((o1 + _fast_exp2(-b_tot * LOG2E)).reciprocal(), z0)
  g = a_tot + dt_bias[h].load().float()
  sp_g = _fast_fmax(g, z0) + _fast_log2(o1 + _fast_exp2(-g.abs() * LOG2E)) * ln2
  alpha_v = is_v.where(_fast_exp2(sp_g * ssm_a[h].load().float() * LOG2E), o1)
  st = UOp.group(beta_out[0, h, tg.minimum(T_pad - 1).valid(ok_o)].store(beta_v),
                 alpha_out[0, h, tg.minimum(T_pad - 1).valid(ok_o), 0].store(alpha_v)).end(t_o)
  return st.end(lane, wave, wg).sink(arg=KernelInfo(name="qwen35_gdn_ab", opts_to_apply=(), implicit_barriers=False))

@functools.cache
def gdn_conv_qknorm(H_k:int, H_v:int, D_h:int, K_conv:int, T_pad:int, *, qkv_dt:DType, w_dt:DType) -> UOp:
  assert D_h % 32 == 0 and 2 <= K_conv <= 16, f"invalid gdn_conv_qknorm D_h={D_h} K_conv={K_conv}"
  conv_ch, hist, epl = (2 * H_k + H_v) * D_h, K_conv - 1, D_h // 32
  q_out, k_out = _p(0, (1, H_k, T_pad, D_h), dtypes.float32), _p(1, (1, H_k, T_pad, D_h), dtypes.float32)
  v_out, conv_state = _p(2, (1, H_v, T_pad, D_h), dtypes.float32), _p(3, (1, hist, conv_ch), dtypes.float32)
  qkv, conv_w = _p(4, (1, T_pad, conv_ch), qkv_dt), _p(5, (conv_ch, K_conv), w_dt)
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

  j_u, e_u = UOp.range(hist, 4), UOp.range(epl, 5)
  lc_u = lane * epl + e_u
  st_upd = conv_state.after(b_st)[0, j_u, (g * D_h + lc_u).valid(wave.eq(0))].store(_win(vtok + j_u, lc_u)).end(e_u, j_u)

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
  tok_done = UOp.group(q_out[0, hk.valid(ok_t & is_q), t, lc_o].store(qk_v),
                       k_out[0, hk.valid(ok_t & is_qk & is_q.logical_not()), t, lc_o].store(qk_v),
                       v_out[0, hv.valid(ok_t & is_qk.logical_not()), t, lc_o].store(val_r[e_o].load())).end(e_o, it)
  return UOp.group(st_upd, tok_done).end(lane, wave, g).sink(arg=KernelInfo(name="qwen35_gdn_conv_qknorm", opts_to_apply=(), implicit_barriers=False))

@functools.cache
def gdn_norm_gate(H_v:int, D_v:int, T_pad:int, *, eps:float, gate_dt:DType, w_dt:DType, out_dt:DType) -> UOp:
  assert D_v % 32 == 0, f"gdn_norm_gate requires D_v % 32 == 0, got {D_v}"
  z_out = _p(0, (1, T_pad, H_v * D_v), out_dt)
  core, out_gate, w_norm = _p(1, (1, H_v, T_pad, D_v), dtypes.float32), _p(2, (1, T_pad, H_v * D_v), gate_dt), _p(3, (D_v,), w_dt)
  epl = D_v // 32
  tok, h = UOp.range(_vtok(T_pad, 4), 0, AxisType.GLOBAL), UOp.range(H_v, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  c_reg, ss, e1 = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0), UOp.range(epl, 2)
  cv = core[0, h, tok, lane * epl + e1].load()
  ld = UOp.group(c_reg[e1].store(cv), ss[0].store(ss.after(e1)[0].load() + cv * cv)).end(e1)
  inv = (warp_reduce(ss.after(ld)[0].load(), full_wave=True, dpp=True) * UOp.const(1.0 / D_v, dtypes.float32) +
         UOp.const(eps, dtypes.float32)).rsqrt()
  c_r, e2 = c_reg.after(ld), UOp.range(epl, 3)
  d_loc = lane * epl + e2
  gv = out_gate[0, tok, h * D_v + d_loc].load().float()
  g_act = gv * (UOp.const(1.0, dtypes.float32) + _fast_exp2(-gv * LOG2E)).reciprocal()
  st = z_out[0, tok, h * D_v + d_loc].store((c_r[e2].load() * inv * w_norm[d_loc].load().float() * g_act).cast(out_dt)).end(e2)
  return st.end(lane, h, tok).sink(arg=KernelInfo(name="qwen35_gdn_norm_gate", opts_to_apply=(), implicit_barriers=False))

@functools.cache
def qk_norm_rope_kv(H:int, H_kv:int, D_h:int, R_d:int, T_pad:int, N_phys:int, F_len:int, *,
                    eps:float, qg_dt:DType, k_dt:DType, v_dt:DType, wq_dt:DType, wk_dt:DType) -> UOp:
  assert D_h % 64 == 0 and R_d % 2 == 0 and R_d <= D_h, f"invalid qk_norm_rope_kv D_h={D_h} R_d={R_d}"
  q_f16, cache_kv = _p(0, (1, H, T_pad, D_h), dtypes.half), _p(1, (2, 1, H_kv, N_phys, D_h), dtypes.half)
  qg_in = _p(2, (1, T_pad, H * 2 * D_h), qg_dt)
  k_in, v_in = _p(3, (1, T_pad, H_kv * D_h), k_dt), _p(4, (1, T_pad, H_kv * D_h), v_dt)
  w_q, w_k, freqs = _p(5, (D_h,), wq_dt), _p(6, (D_h,), wk_dt), _p(7, (F_len, R_d), dtypes.float32)
  sp, pairs, half_r = _unbind(_v(8, "start_pos")), D_h // 64, R_d // 2
  tok, ha = UOp.range(_vtok(T_pad, 9), 0, AxisType.GLOBAL), UOp.range(H + H_kv, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_q, h_q, kh = ha < H, ha.minimum(H - 1), (ha - H).maximum(0).minimum(H_kv - 1)
  pos = sp + tok
  p_reg, ss = UOp.alloc((pairs, 2), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0)
  p1 = UOp.range(pairs, 2)
  pair1 = p1 * 32 + lane
  in_r1 = pair1 < half_r
  d0_1, d1_1 = in_r1.where(pair1, pair1 * 2), in_r1.where(pair1 + half_r, pair1 * 2 + 1)
  ev1 = is_q.where(qg_in[0, tok, (h_q * 2) * D_h + d0_1].load().float(), k_in[0, tok, kh * D_h + d0_1].load().float())
  od1 = is_q.where(qg_in[0, tok, (h_q * 2) * D_h + d1_1].load().float(), k_in[0, tok, kh * D_h + d1_1].load().float())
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
  kv_slot, is_kv = pos.minimum(N_phys - 1), is_q.logical_not()
  st = UOp.group(
    q_f16[0, h_q.valid(is_q), tok, d0_2].store(e_f.cast(dtypes.half)),
    q_f16[0, h_q.valid(is_q), tok, d1_2].store(o_f.cast(dtypes.half)),
    cache_kv[0, 0, kh.valid(is_kv), kv_slot, d0_2].store(e_f.cast(dtypes.half)),
    cache_kv[0, 0, kh.valid(is_kv), kv_slot, d1_2].store(o_f.cast(dtypes.half)),
    cache_kv[1, 0, kh.valid(is_kv), kv_slot, d0_2].store(v_in[0, tok, kh * D_h + d0_2].load().cast(dtypes.half)),
    cache_kv[1, 0, kh.valid(is_kv), kv_slot, d1_2].store(v_in[0, tok, kh * D_h + d1_2].load().cast(dtypes.half))).end(p2)
  return st.end(lane, ha, tok).sink(arg=KernelInfo(name="qwen35_qk_norm_rope_kv", opts_to_apply=(), implicit_barriers=False))
