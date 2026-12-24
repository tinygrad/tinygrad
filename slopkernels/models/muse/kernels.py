from __future__ import annotations
import functools, math
from tinygrad import UOp
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, ParamArg
from slopkernels.src.amd import (LOG2E, WARP_SIZE, _amd_byte_perm, _amd_fdot2, _amd_load, _argmax_kernel, _lane_xor,
                                 _nat, _reg, _unbind, warp_reduce)
from slopkernels.src.amd_gguf import (_DOT_U8_QUANTS, IQ3_XXS, _direct_group_dot_fn, _gemv_base, _load_grid_lds,
                                      _load_x_32, _qraw)

_GRID_LEN = {16: 512, 17: 1024, 18: 256, 19: 4096, 21: 512, 22: 2048}

def _p(slot:int, shape:tuple[int, ...], dt:DType) -> UOp: return UOp.param(slot, dt, shape)
def _v(slot:int, name:str) -> UOp:
  return UOp.variable(name, 0, 1 << 20).replace(arg=ParamArg(slot, dtypes.weakint, (0, 1 << 20), name, AddrSpace.ALU, None))

@functools.cache
def embd_norm(dim:int, T_pad:int, qt:int, raw_bytes:int, *, eps:float, w_dt:DType, h_dt:DType, dpp:bool=True) -> UOp:
  assert dim % 32 == 0, f"embd_norm requires dim % 32 == 0, got {dim}"
  x_out, h_out = _p(0, (1, T_pad, dim), dtypes.float32), _p(1, (1, T_pad, dim), h_dt)
  raw, grid = _p(2, (raw_bytes,), dtypes.uint8), _p(3, (_GRID_LEN.get(qt, 1),), dtypes.uint32)
  tokens, w_attn = _p(4, (1, T_pad), dtypes.int32), _p(5, (dim,), w_dt)
  vtok = UOp.const(1, dtypes.weakint) if T_pad == 1 else _unbind(_v(6, "valid_tokens")).minimum(T_pad).maximum(1)
  groups = dim // 32
  waves = min(8, max(1, (groups + 31) // 32))
  threads, steps = waves * 32, (groups + waves * 32 - 1) // (waves * 32)
  tok = UOp.range(vtok, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, tok_id = wave * 32 + lane, tokens[0, tok].load().cast(dtypes.weakint)
  grid_use = _load_grid_lds(grid, qt, tid, threads) if qt == IQ3_XXS else grid
  ss1, c1024 = _reg((1,), 0.0), UOp.const(1024.0, dtypes.float32)

  s1 = UOp.range(steps, 5)
  grp_raw = tid + s1 * threads
  ok_g, grp = grp_raw < groups, grp_raw.minimum(groups - 1)
  r_ok = UOp.range(ok_g.cast(dtypes.weakint), 6)
  wr, sc_r = UOp.alloc((16,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG)
  rq = _qraw(raw, qt)
  base = _gemv_base(qt, rq.dtype.itemsize, tok_id, grp, UOp.const(1, dtypes.weakint), UOp.const(dim, dtypes.weakint),
                    UOp.const(0, dtypes.weakint), None)
  fill_done = _direct_group_dot_fn(rq, base, grp % 8, qt, grid_use, wr, sc_r, stream_w=False, lane=lane, deps=(s1, r_ok), dpp=False)
  wr_r, sc_v = wr.after(fill_done), sc_r.after(fill_done)
  if qt in _DOT_U8_QUANTS:
    jd = UOp.range(8, 31)
    w_u = wr_r[jd].load()
    a_u, b_u = (jd < 4).where(sc_v[0].load(), sc_v[1].load()), (jd < 4).where(sc_v[2].load(), sc_v[3].load())
    vs = [(c1024 + ((w_u >> (8 * k)) & 255).float()) * a_u + b_u for k in range(4)]
    p1 = UOp.group(*(x_out[0, tok, grp * 32 + jd * 4 + k].store(vs[k]) for k in range(4)),
                   ss1[0].store(ss1.after(s1, r_ok, jd)[0].load() +
                                vs[0] * vs[0] + vs[1] * vs[1] + vs[2] * vs[2] + vs[3] * vs[3])).end(jd, r_ok, s1)
  else:
    jd = UOp.range(16, 36)
    h2 = wr_r[jd].load().reshape((1,)).bitcast(dtypes.half)
    a_h = (jd < 8).where(sc_v[0].load(), sc_v[1].load())
    v0, v1 = h2[0].float() * a_h, h2[1].float() * a_h
    p1 = UOp.group(x_out[0, tok, grp * 32 + jd * 2].store(v0), x_out[0, tok, grp * 32 + jd * 2 + 1].store(v1),
                   ss1[0].store(ss1.after(s1, r_ok, jd)[0].load() + v0 * v0 + v1 * v1)).end(jd, r_ok, s1)
  wsum = warp_reduce(ss1.after(p1)[0].load(), full_wave=True, dpp=dpp)
  dep1: tuple[UOp, ...]
  if waves > 1:
    lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
    b1 = lds[wave.valid(lane.eq(0))].store(wsum).barrier()
    wi1 = UOp.range(waves, 40)
    tot1, dep1 = lds.after(b1)[wi1].load().reduce(wi1, arg=(Ops.ADD, 0)), (p1, b1)
  else:
    tot1, dep1 = wsum, (p1,)
  mean1 = tot1 * UOp.const(1.0 / dim, dtypes.float32)
  inv1 = (mean1 + UOp.const(eps, dtypes.float32)).rsqrt()
  inv2 = (mean1 * inv1 * inv1 + UOp.const(eps, dtypes.float32)).rsqrt()

  # Pass 2: write x_out = rmsnorm(embd) and h_out = rmsnorm(x_out) * w_attn in a single pass
  x_r1, s2, k2 = x_out.after(*dep1), UOp.range(steps, 41), UOp.range(8, 42)
  g2_raw = tid + s2 * threads
  ok2, g2 = g2_raw < groups, g2_raw.minimum(groups - 1)
  d2 = g2 * 32 + k2 * 4
  xv2, wa2 = _amd_load(x_r1[0, tok, d2], 4), _amd_load(w_attn[d2], 4)
  xn = [xv2[j] * inv1 for j in range(4)]
  p2 = UOp.group(*(x_out.after(*dep1)[0, tok, (d2 + j).valid(ok2)].store(xn[j]) for j in range(4)),
                 *(h_out[0, tok, (d2 + j).valid(ok2)].store((xn[j] * inv2 * wa2[j].float()).cast(h_dt)) for j in range(4))).end(k2, s2)
  return p2.end(lane, wave, tok).sink(arg=KernelInfo(name="muse_embd_norm", opts_to_apply=()))

@functools.cache
def dual_quant_gemv(out_features:int, in_features:int, qt0:int, raw_bytes0:int, qt1:int, raw_bytes1:int, *,
                    do_swiglu:bool, dpp:bool=True) -> UOp:
  assert in_features % 32 == 0, f"dual_quant_gemv requires in_features % 32 == 0, got {in_features}"
  if do_swiglu:
    out0, out1 = _p(0, (1, 1, out_features), dtypes.float32), None
    raw0, raw1, x = _p(1, (raw_bytes0,), dtypes.uint8), _p(2, (raw_bytes1,), dtypes.uint8), _p(3, (1, 1, in_features), dtypes.float32)
    grid0, grid1 = _p(4, (_GRID_LEN.get(qt0, 1),), dtypes.uint32), _p(5, (_GRID_LEN.get(qt1, 1),), dtypes.uint32)
  else:
    out0, out1 = _p(0, (1, 1, out_features), dtypes.float32), _p(1, (1, 1, out_features), dtypes.float32)
    raw0, raw1, x = _p(2, (raw_bytes0,), dtypes.uint8), _p(3, (raw_bytes1,), dtypes.uint8), _p(4, (1, 1, in_features), dtypes.float32)
    grid0, grid1 = _p(5, (_GRID_LEN.get(qt0, 1),), dtypes.uint32), _p(6, (_GRID_LEN.get(qt1, 1),), dtypes.uint32)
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
    fill_done = _direct_group_dot_fn(rq, base, grp % 8, qt, g_use, wr, sc_r, stream_w=False, lane=lane, deps=dep, dpp=dpp, fill_rid=fill_rid)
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
    if lanes_k > 16: v = v + _lane_xor(v, 16, dpp=dpp)
    if lanes_k > 8: v = v + _lane_xor(v, 8, dpp=dpp)
    return warp_reduce(v, masks=(4, 2, 1), dpp=dpp)

  def _store_pair(row_u:UOp, ok:UOp, g:UOp, u:UOp) -> UOp:
    if do_swiglu:
      sw_v = g * (UOp.const(1.0, dtypes.float32) + (-g * log2e).exp2()).reciprocal() * u
      return out0[0, 0, row_u.valid(ok)].store(sw_v)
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
  return st.end(lane, wave_k, rb).sink(arg=KernelInfo(name="muse_dual_quant_gemv", opts_to_apply=()))

@functools.cache
def qk_norm_rope_kv(H:int, H_kv:int, D_h:int, T_pad:int, N_phys:int, F_len:int, *,
                    use_rope:bool, ring:bool, eps:float, in_dt:DType, w_dt:DType, dpp:bool=True) -> UOp:
  assert D_h % 64 == 0, f"qk_norm_rope_kv requires head_dim % 64 == 0, got {D_h}"
  q_f16, cache_kv = _p(0, (1, H, T_pad, D_h), dtypes.half), _p(1, (2, 1, H_kv, N_phys, D_h), dtypes.half)
  q_in, k_in, v_in = _p(2, (1, T_pad, H * D_h), in_dt), _p(3, (1, T_pad, H_kv * D_h), in_dt), _p(4, (1, T_pad, H_kv * D_h), in_dt)
  w_q, w_k, freqs = _p(5, (D_h,), w_dt), _p(6, (D_h,), w_dt), _p(7, (F_len, D_h), dtypes.float32)
  sp = _unbind(_v(8, "start_pos"))
  vtok = UOp.const(1, dtypes.weakint) if T_pad == 1 else _unbind(_v(9, "valid_tokens")).minimum(T_pad).maximum(1)
  pairs, half_d = D_h // 64, D_h // 2
  tok, ha = UOp.range(vtok, 0, AxisType.GLOBAL), UOp.range(H + H_kv, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_q, h_q, kh = ha < H, ha.minimum(H - 1), (ha - H).maximum(0).minimum(H_kv - 1)
  pos = sp + tok
  p_reg, ss = UOp.alloc((pairs, 2), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0)
  p1 = UOp.range(pairs, 2)
  pair1 = p1 * 32 + lane
  d_ev1, d_od1 = pair1 * 2, pair1 * 2 + 1
  ev1 = is_q.where(q_in[0, tok, h_q * D_h + d_ev1].load().float(), k_in[0, tok, kh * D_h + d_ev1].load().float())
  od1 = is_q.where(q_in[0, tok, h_q * D_h + d_od1].load().float(), k_in[0, tok, kh * D_h + d_od1].load().float())
  ld = UOp.group(p_reg[p1, 0].store(ev1), p_reg[p1, 1].store(od1),
                 ss[0].store(ss.after(p1)[0].load() + ev1 * ev1 + od1 * od1)).end(p1)
  inv = (warp_reduce(ss.after(ld)[0].load(), full_wave=True, dpp=dpp) * UOp.const(1.0 / D_h, dtypes.float32) +
         UOp.const(eps, dtypes.float32)).rsqrt()
  p_r, p2 = p_reg.after(ld), UOp.range(pairs, 3)
  pair2 = p2 * 32 + lane
  d_ev2, d_od2 = pair2 * 2, pair2 * 2 + 1
  e_n = p_r[p2, 0].load() * inv * is_q.where(w_q[d_ev2].load().float(), w_k[d_ev2].load().float())
  o_n = p_r[p2, 1].load() * inv * is_q.where(w_q[d_od2].load().float(), w_k[d_od2].load().float())
  if use_rope:
    f_row = pos.minimum(F_len - 1)
    c_v, s_v = freqs[f_row, pair2].load(), freqs[f_row, half_d + pair2].load()
    e_f, o_f = e_n * c_v - o_n * s_v, o_n * c_v + e_n * s_v
  else:
    e_f, o_f = e_n, o_n
  kv_slot = (pos % N_phys) if ring else pos.minimum(N_phys - 1)
  is_kv = is_q.logical_not()
  st = UOp.group(
    q_f16[0, h_q.valid(is_q), tok, d_ev2].store(e_f.cast(dtypes.half)),
    q_f16[0, h_q.valid(is_q), tok, d_od2].store(o_f.cast(dtypes.half)),
    cache_kv[0, 0, kh.valid(is_kv), kv_slot, d_ev2].store(e_f.cast(dtypes.half)),
    cache_kv[0, 0, kh.valid(is_kv), kv_slot, d_od2].store(o_f.cast(dtypes.half)),
    cache_kv[1, 0, kh.valid(is_kv), kv_slot, d_ev2].store(v_in[0, tok, kh * D_h + d_ev2].load().cast(dtypes.half)),
    cache_kv[1, 0, kh.valid(is_kv), kv_slot, d_od2].store(v_in[0, tok, kh * D_h + d_od2].load().cast(dtypes.half))).end(p2)
  return st.end(lane, ha, tok).sink(arg=KernelInfo(name="muse_qk_norm_rope_kv", opts_to_apply=()))

@functools.cache
def attn_gate(H:int, D_h:int, T_pad:int, *, attn_dt:DType, gate_dt:DType, out_dt:DType) -> UOp:
  assert D_h % 4 == 0, f"attn_gate requires head_dim % 4 == 0, got {D_h}"
  out = _p(0, (1, T_pad, H * D_h), out_dt)
  attn, gate = _p(1, (1, H, T_pad, D_h), attn_dt), _p(2, (1, T_pad, H * D_h), gate_dt)
  vtok = UOp.const(1, dtypes.weakint) if T_pad == 1 else _unbind(_v(3, "valid_tokens")).minimum(T_pad).maximum(1)
  total4 = (H * D_h) // 4
  waves = min(8, max(1, (total4 + 31) // 32))
  threads = waves * 32
  tok, blk = UOp.range(vtok, 0, AxisType.GLOBAL), UOp.range((total4 + threads - 1) // threads, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  i4 = blk * threads + wave * 32 + lane
  ok, d0 = i4 < total4, i4.minimum(total4 - 1) * 4
  h, dh = d0 // D_h, d0 % D_h
  av, gv = _amd_load(attn[0, h, tok, dh], 4), _amd_load(gate[0, tok, d0], 4)
  one = UOp.const(1.0, dtypes.float32)
  st = UOp.group(*(out[0, tok, (d0 + j).valid(ok)].store(
    (av[j].float() * (one + (-gv[j].float() * LOG2E).exp2()).reciprocal()).cast(out_dt)) for j in range(4)))
  return st.end(lane, wave, blk, tok).sink(arg=KernelInfo(name="muse_attn_gate", opts_to_apply=()))

@functools.cache
def post_res_norm(dim:int, T_pad:int, *, post_eps:float, next_eps:float, last_only:bool,
                  sub_dt:DType, w_dt:DType, h_dt:DType, dpp:bool=True) -> UOp:
  assert dim % 4 == 0, f"post_res_norm requires dim % 4 == 0, got {dim}"
  if last_only:
    h_out = _p(0, (1, 1, dim), h_dt)
    x_in, sub_out, w_post, w_next = _p(1, (1, T_pad, dim), dtypes.float32), _p(2, (1, T_pad, dim), sub_dt), _p(3, (dim,), w_dt), _p(4, (dim,), w_dt)
    vtok = UOp.const(1, dtypes.weakint) if T_pad == 1 else _unbind(_v(5, "valid_tokens")).minimum(T_pad).maximum(1)
    tok_r, tok, h_row = UOp.range(1, 0, AxisType.GLOBAL), vtok - 1, UOp.const(0, dtypes.weakint)
  else:
    x_out, h_out = _p(0, (1, T_pad, dim), dtypes.float32), _p(1, (1, T_pad, dim), h_dt)
    x_in, sub_out, w_post, w_next = _p(2, (1, T_pad, dim), dtypes.float32), _p(3, (1, T_pad, dim), sub_dt), _p(4, (dim,), w_dt), _p(5, (dim,), w_dt)
    vtok = UOp.const(1, dtypes.weakint) if T_pad == 1 else _unbind(_v(6, "valid_tokens")).minimum(T_pad).maximum(1)
    tok_r = tok = h_row = UOp.range(vtok, 0, AxisType.GLOBAL)
  n4 = dim // 4
  waves = min(16, max(1, (n4 + 31) // 32))
  threads, steps = waves * 32, (n4 + waves * 32 - 1) // (waves * 32)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, z, inv_dim = wave * 32 + lane, UOp.const(0.0, dtypes.float32), UOp.const(1.0 / dim, dtypes.float32)
  buf = UOp.alloc((steps, 4), dtypes.float32, addrspace=AddrSpace.REG)
  lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None

  # Pass 1: load sub_out once into registers & compute post-norm inv_rms
  ss1, s1 = _reg((1,), 0.0), UOp.range(steps, 2)
  i1 = tid + s1 * threads
  ok1, d1 = i1 < n4, i1.minimum(n4 - 1) * 4
  sv1 = _amd_load(sub_out[0, tok, d1], 4)
  svf = [sv1[j].float() for j in range(4)]
  p1 = UOp.group(*(buf[s1, j].store(svf[j]) for j in range(4)),
                 ss1[0].store(ss1.after(s1)[0].load() + ok1.where(
                   svf[0]*svf[0] + svf[1]*svf[1] + svf[2]*svf[2] + svf[3]*svf[3], z))).end(s1)
  wsum1 = warp_reduce(ss1.after(p1)[0].load(), full_wave=True, dpp=dpp)
  dep1: tuple[UOp, ...]
  if lds is not None:
    b1 = lds[wave.valid(lane.eq(0))].store(wsum1).barrier()
    wi1 = UOp.range(waves, 3)
    tot1, dep1 = lds.after(b1)[wi1].load().reduce(wi1, arg=(Ops.ADD, 0)), (p1, b1)
  else:
    tot1, dep1 = wsum1, (p1,)
  inv_post = (tot1 * inv_dim + UOp.const(post_eps, dtypes.float32)).rsqrt()

  # Pass 2: residual + post_norm in registers, write x_out (when not last_only), accumulate next-norm inv_rms
  buf1, ss2, s2 = buf.after(*dep1), _reg((1,), 0.0, *dep1), UOp.range(steps, 4)
  i2 = tid + s2 * threads
  ok2, d2 = i2 < n4, i2.minimum(n4 - 1) * 4
  xv2, wp2 = _amd_load(x_in[0, tok, d2], 4), _amd_load(w_post[d2], 4)
  xn = [xv2[j].float() + buf1[s2, j].load() * inv_post * wp2[j].float() for j in range(4)]
  p2_ops = [*(buf[s2, j].store(xn[j]) for j in range(4)),
            ss2[0].store(ss2.after(s2)[0].load() + ok2.where(
              xn[0]*xn[0] + xn[1]*xn[1] + xn[2]*xn[2] + xn[3]*xn[3], z))]
  if not last_only: p2_ops = [*(x_out[0, tok, (d2 + j).valid(ok2)].store(xn[j]) for j in range(4)), *p2_ops]
  p2 = UOp.group(*p2_ops).end(s2)
  wsum2 = warp_reduce(ss2.after(p2)[0].load(), full_wave=True, dpp=dpp)
  dep2: tuple[UOp, ...]
  if lds is not None:
    b2 = lds.after(b1)[wave.valid(lane.eq(0))].store(wsum2).barrier()
    wi2 = UOp.range(waves, 5)
    tot2, dep2 = lds.after(b2)[wi2].load().reduce(wi2, arg=(Ops.ADD, 0)), (p2, b2)
  else:
    tot2, dep2 = wsum2, (p2,)
  inv_next = (tot2 * inv_dim + UOp.const(next_eps, dtypes.float32)).rsqrt()

  # Pass 3: write h_out directly from registers + w_next
  buf2, s3 = buf.after(*dep2), UOp.range(steps, 6)
  i3 = tid + s3 * threads
  ok3, d3 = i3 < n4, i3.minimum(n4 - 1) * 4
  wn3 = _amd_load(w_next[d3], 4)
  p3 = UOp.group(*(h_out[0, h_row, (d3 + j).valid(ok3)].store(
    (buf2[s3, j].load() * inv_next * wn3[j].float()).cast(h_dt)) for j in range(4))).end(s3)
  return (p3 if last_only else UOp.group(p2, p3)).end(lane, wave, tok_r).sink(arg=KernelInfo(name="muse_post_res_norm", opts_to_apply=()))

@functools.cache
def swiglu(H_ffn:int, T_pad:int, *, in_dt:DType, out_dt:DType) -> UOp:
  assert H_ffn % 4 == 0, f"swiglu requires hidden_dim % 4 == 0, got {H_ffn}"
  out, gate, up = _p(0, (1, T_pad, H_ffn), out_dt), _p(1, (1, T_pad, H_ffn), in_dt), _p(2, (1, T_pad, H_ffn), in_dt)
  vtok = UOp.const(1, dtypes.weakint) if T_pad == 1 else _unbind(_v(3, "valid_tokens")).minimum(T_pad).maximum(1)
  n4 = H_ffn // 4
  waves = min(8, max(1, (n4 + 31) // 32))
  threads = waves * 32
  tok, blk = UOp.range(vtok, 0, AxisType.GLOBAL), UOp.range((n4 + threads - 1) // threads, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  i4 = blk * threads + wave * 32 + lane
  ok, d0 = i4 < n4, i4.minimum(n4 - 1) * 4
  gv, uv = _amd_load(gate[0, tok, d0], 4), _amd_load(up[0, tok, d0], 4)
  one = UOp.const(1.0, dtypes.float32)
  st = UOp.group(*(out[0, tok, (d0 + j).valid(ok)].store(
    (gv[j].float() * (one + (-gv[j].float() * LOG2E).exp2()).reciprocal() * uv[j].float()).cast(out_dt)) for j in range(4)))
  return st.end(lane, wave, blk, tok).sink(arg=KernelInfo(name="muse_swiglu", opts_to_apply=()))

def _logits_head_partial(padded_vocab:int, vocab_size:int, *, scale:float, softcap:float, chunks:int, waves:int=8) -> UOp:
  out_i, out_v = _p(0, (1, chunks), dtypes.int32), _p(1, (1, chunks), dtypes.float32)
  logits, temp = _p(2, (1, padded_vocab), dtypes.float32), _p(3, (1,), dtypes.float32)
  seed, cnt = _p(4, (2,), dtypes.uint32), _p(5, (2,), dtypes.uint32)
  nt, inf_i, masks = waves * 32, UOp.const(0x7fffffff, dtypes.int32), (16, 8, 4, 2, 1)
  ln2, eps_u, inv24 = UOp.const(1.0 / LOG2E, dtypes.float32), UOp.const(1e-12, dtypes.float32), UOp.const(1.0 / 16777216.0, dtypes.float32)
  c = UOp.range(chunks, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, it = wave * 32 + lane, UOp.range((vocab_size + chunks * nt - 1) // (chunks * nt), 2)
  bv, bi = _reg((1,), -math.inf), (bi0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)).after(bi0[0].store(inf_i))
  tv, sd = temp[0].load(), seed[0].load() ^ seed[1].load() ^ cnt[0].load()
  use_temp = tv > UOp.const(0.0, dtypes.float32)
  ok, cv, ci = (idx := (it * chunks + c) * nt + tid) < vocab_size, bv.after(it)[0].load(), bi.after(it)[0].load()
  s0 = logits[0, idx.minimum(vocab_size - 1)].load() * UOp.const(scale, dtypes.float32)
  if softcap > 0.0:
    x_c = s0 * UOp.const(1.0 / softcap, dtypes.float32)
    e_c = (x_c.abs() * UOp.const(-2.0 * LOG2E, dtypes.float32)).exp2()
    s1 = (x_c < 0.0).where(-1.0, 1.0) * (1.0 - e_c) * (1.0 + e_c).reciprocal() * UOp.const(softcap, dtypes.float32)
  else:
    s1 = s0
  h = ((idx.cast(dtypes.uint32) ^ (sd * UOp.const(0x9e3779b9, dtypes.uint32))) * UOp.const(747796405, dtypes.uint32)
       + UOp.const(2891336453, dtypes.uint32))
  h = ((h >> ((h >> 28) + UOp.const(4, dtypes.uint32))) ^ h) * UOp.const(277803737, dtypes.uint32)
  h = (h >> 22) ^ h
  u_rand = (((h >> 8).cast(dtypes.float32) + UOp.const(0.5, dtypes.float32)) * inv24).maximum(eps_u)
  gumbel = -((-u_rand.log2() * ln2).maximum(eps_u).log2() * ln2)
  xv = use_temp.where(s1 * tv.maximum(eps_u).reciprocal() + gumbel, s1)
  xi = idx.cast(dtypes.int32)
  t = ok & ((xv > cv) | (xv.eq(cv) & (xi < ci)))
  upd = UOp.group(bv[0].store(t.where(xv, cv)), bi[0].store(t.where(xi, ci))).end(it)
  def _red(v:UOp, i:UOp, ms:tuple[int, ...]) -> tuple[UOp, UOp]:
    for m in ms:
      ov, oi = _lane_xor(v, m), _lane_xor(i, m)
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
    arg=KernelInfo(name="muse_logits_head_part", opts_to_apply=()))

@functools.cache
def logits_head(padded_vocab:int, vocab_size:int, *, scale:float, softcap:float, chunks:int=128) -> UOp:
  po, pl = _p(0, (1, 1), dtypes.int32), _p(1, (1, padded_vocab), dtypes.float32)
  pt, psd, pcnt = _p(2, (1,), dtypes.float32), _p(3, (2,), dtypes.uint32), _p(4, (2,), dtypes.uint32)
  pv, pi = UOp.alloc((1, chunks), dtypes.float32, slot=0), UOp.alloc((1, chunks), dtypes.int32, slot=1)
  kp = _logits_head_partial(padded_vocab, vocab_size, scale=scale, softcap=softcap, chunks=chunks)
  kc = _argmax_kernel(po, None, _p(1, (1, chunks), dtypes.float32), _p(2, (1, chunks), dtypes.int32),
                      UOp.const(chunks, dtypes.weakint), 1, chunks // 32)
  cp = kp.call(pi, pv, pl, pt, psd, pcnt)
  return UOp.sink(kc.call(po, pv.after(cp), pi.after(cp)))
