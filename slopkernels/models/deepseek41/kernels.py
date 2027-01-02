from __future__ import annotations
import functools, itertools, math
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.renderer import Estimates
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, ParamArg, UOp

from slopkernels.src.amd import (LOG2E, MFMA_ARG, _amd_byte_perm, _amd_fdot2, _amd_load, _ds_bpermute as _amd_bpermute, _fast_exp2,
                                 _fast_fmax, _fast_log2, _lane_xor as _amd_lane_xor, _nat, _reg)
from slopkernels.src.amd_gguf import (_CDNA_MOE_QUANTS, _DOT_U8_QUANTS, IQ1_S, IQ2_XXS, Q5_K, Q6_K, Q8_0, QUANT_SIZES, _amd_moe_route_kernel,
                                      _cdna_dequant_sub32, _direct_group_dot_fn, _fabs, _fast_rcp, _gemv_base, _half, _iq_even_signs,
                                      _iq_signed_word, _ld_ua, _load_x_32, _pack4_s8, _qraw, _sh)

CDNA_PF_QUANTS = frozenset(_CDNA_MOE_QUANTS)
CDNA_SDOT4_QUANTS = frozenset((Q8_0, Q5_K, Q6_K, IQ1_S, IQ2_XXS))

LN2 = math.log(2.0)
_GRID_LEN = {16: 512, 17: 1024, 18: 256, 19: 4096, 21: 512, 22: 2048}

def _p(slot:int, shape:tuple[int, ...], dt:DType) -> UOp: return UOp.param(slot, dt, shape)

def _v(slot:int, name:str) -> UOp:
  # Redline #8: signed bounds prevent simplifier from folding away >= 0 guards.
  return UOp.variable(name, -(1 << 20), 1 << 20).replace(
    arg=ParamArg(slot, dtypes.weakint, (-(1 << 20), 1 << 20), name, AddrSpace.ALU, None)).unbind_all()[0]

def _lane_xor(v:UOp, m:int) -> UOp: return _amd_lane_xor(v, m, inline=False, dpp=False)
def _ds_bpermute(a:UOp, v:UOp) -> UOp: return _amd_bpermute(a, v, inline=False)

def _w64_reduce(v:UOp, lane:UOp, op=Ops.ADD) -> UOp:
  comb = (lambda a, b: _fast_fmax(a, b)) if op is Ops.MAX else (lambda a, b: a + b)
  for m in (16, 8, 4, 2, 1): v = comb(v, _lane_xor(v, m))
  return comb(v, _ds_bpermute((lane ^ 32).cast(dtypes.int32) << 2, v))

def _w16_reduce(v:UOp, op=Ops.ADD) -> UOp:
  comb = (lambda a, b: _fast_fmax(a, b)) if op is Ops.MAX else (lambda a, b: a + b)
  for m in (8, 4, 2, 1): v = comb(v, _lane_xor(v, m))
  return v

def _rope4_last(vs:list[UOp], freqs:UOp, f_row:UOp, d0:UOp, D:int, rope_dim:int) -> tuple[UOp, ...]:
  r_half = rope_dim // 2
  in_r = (rope_dim > 0) & (d0 >= (D - rope_dim))
  ri0 = (d0 - (D - rope_dim)).maximum(0) // 2
  r_max = max(r_half - 1, 0)
  ri1 = (ri0 + 1).minimum(r_max)
  c0, s0 = freqs[f_row, ri0.minimum(r_max)].load(), freqs[f_row, (r_half + ri0).minimum(freqs.shape[1] - 1)].load()
  c1, s1 = freqs[f_row, ri1].load(), freqs[f_row, (r_half + ri1).minimum(freqs.shape[1] - 1)].load()
  rot = (vs[0] * c0 - vs[1] * s0, vs[1] * c0 + vs[0] * s0, vs[2] * c1 - vs[3] * s1, vs[3] * c1 + vs[2] * s1)
  return tuple(in_r.where(rot[j], vs[j]) for j in range(4))

@functools.cache
def cdna_comp_attn_prefill(H:int, D:int, T_pad:int, S:int, S_win:int, P:int, K_sel:int, ratio:int, use_idx:int,
                           F_len:int, rope_dim:int, q_dt:DType) -> UOp:
  assert H % 16 == 0 and D % 64 == 0 and rope_dim % 4 == 0
  frq_w = max(rope_dim, 2)
  out = _p(0, (1, T_pad, H, D), dtypes.float32)
  q = _p(1, (1, T_pad, H, D), q_dt)
  k_win = _p(2, (1, S_win, D), dtypes.half)
  k_pools = _p(3, (1, P, D), dtypes.half)
  pool_idx = _p(4, (1, 1, T_pad, K_sel), dtypes.int32)
  sink = _p(5, (H,), dtypes.float32)
  freqs = _p(6, (F_len, frq_w), dtypes.float32)
  start_pos, vtok = _v(7, "start_pos"), _v(8, "vtok")

  d_tiles, d4_len, h_blks = D // 64, D // 4, H // 16
  gid = UOp.range(T_pad * h_blks, 0, AxisType.GLOBAL)
  wave = UOp.range(4, 1, AxisType.LOCAL)
  lane = UOp.range(64, -1, AxisType.WARP)
  tid, col, lg = wave * 64 + lane, lane % 16, lane // 16
  hb, tok = gid % h_blks, gid // h_blks
  h0, d_off = hb * 16, wave * (d_tiles * 16)
  pos_s = start_pos.maximum(0)
  pos_t = pos_s + tok
  ok_tok = (tok < vtok) & (start_pos >= 0)
  f_row = pos_t.minimum(F_len - 1)

  # Load Q[tok, h0..h0+15] into registers with fused trailing interleaved RoPE
  q_reg = UOp.alloc((d_tiles, 4), dtypes.half, addrspace=AddrSpace.REG)
  dq = UOp.range(d_tiles, 2)
  d_q0 = d_off + dq * 16 + lg * 4
  qv = [q[0, tok, h0 + col, d_q0 + j].load().float() for j in range(4)]
  qr = _rope4_last(qv, freqs, f_row, d_q0, D, rope_dim)
  q_reg = q_reg.after(UOp.group(*(q_reg[dq, j].store(qr[j].cast(dtypes.half)) for j in range(4))).end(dq))

  f0, fneg = UOp.const(0.0, dtypes.float32), UOp.const(-1e30, dtypes.float32)
  m_r = UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG)
  l_r = UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG)
  o_acc = _reg((d_tiles, 4), 0.0)
  m_r = m_r.after(UOp.group(*(m_r[r].store(sink[h0 + lg * 4 + r].load() * LOG2E) for r in range(4))))
  l_r = l_r.after(UOp.group(*(l_r[r].store(UOp.const(1.0, dtypes.float32)) for r in range(4))))

  w_lo = (pos_t + 1 - S).maximum(0)
  w_len = pos_t - w_lo + 1
  live_p = (pos_t + 1) // ratio if ratio > 0 else UOp.const(0, dtypes.int32)
  n_kv = w_len + ((live_p.minimum(K_sel) if use_idx else live_p.minimum(P)) if ratio > 0 else UOp.const(0, dtypes.int32))
  n_tiles = (n_kv + 15) // 16

  kv_lds = UOp.alloc((16, d4_len + 1, 4), dtypes.half, addrspace=AddrSpace.LOCAL)
  val_lds = UOp.alloc((16,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  s_lds = UOp.alloc((4, 16, 16), dtypes.float32, addrspace=AddrSpace.LOCAL)
  p_lds = UOp.alloc((16, 16), dtypes.half, addrspace=AddrSpace.LOCAL)
  scale_l2 = UOp.const(LOG2E / math.sqrt(D), dtypes.float32)

  ti = UOp.range(n_tiles, 10)
  ld_r = UOp.range(d_tiles, 11)
  tile_base, lidx = ti * 16, tid + ld_r * 256
  kr, d4 = lidx // d4_len, lidx % d4_len
  kv_i = tile_base + kr

  def _slot(idx:UOp, en:UOp|bool=True) -> tuple[UOp, UOp, UOp]:
    iw = idx < w_len
    ip = (idx >= w_len) & (idx < n_kv)
    if ratio == 0: return iw, UOp.const(False, dtypes.bool), UOp.const(0, dtypes.int32)
    if use_idx:
      g_idx = ip if en is True else (ip & en)
      p = g_idx.where(pool_idx[0, 0, tok, (idx - w_len).maximum(0).minimum(K_sel - 1).valid(g_idx)].load(), UOp.const(-1, dtypes.int32))
    else:
      p = (idx - w_len).maximum(0)
    return iw, ip & (p >= 0) & (p < P), p

  in_w, p_ok, pid = _slot(kv_i)
  w_slot = ((w_lo + kv_i) % S_win).maximum(0).minimum(S_win - 1)
  p_slot = pid.maximum(0).minimum(P - 1)
  kv_w = [k_win[0, w_slot.valid(in_w), d4 * 4 + j].load() for j in range(4)]
  kv_p = [k_pools[0, p_slot.valid(p_ok), d4 * 4 + j].load() for j in range(4)]
  st_kv = UOp.group(*(kv_lds.after(ti)[kr, d4, j].store(in_w.where(kv_w[j], kv_p[j])) for j in range(4))).end(ld_r)
  v_inw, v_pok, _ = _slot(tile_base + tid.minimum(15), tid < 16)
  kv_ready = UOp.group(st_kv, val_lds.after(ti)[tid.valid(tid < 16)].store((v_inw | v_pok).cast(dtypes.int32))).barrier()
  kv_r, val_r = kv_lds.after(kv_ready), val_lds.after(kv_ready)

  s_acc, dk = _reg((4,), 0.0, kv_ready), UOp.range(d_tiles, 12)
  k_frag = UOp.stack(*(kv_r[col, wave * (d_tiles * 4) + dk * 4 + lg, j].load() for j in range(4)))
  q_frag = UOp.stack(*(q_reg[dk, j].load() for j in range(4)))
  s_fin = s_acc.after(s_acc.store(UOp.wmma(q_frag, k_frag, s_acc.after(dk), *MFMA_ARG)).end(dk))
  s_ready = UOp.group(*(s_lds.after(kv_ready)[wave, lg * 4 + r, col].store(s_fin[r].load()) for r in range(4))).barrier()
  sr, kv_v, sm_ops, o_in = s_lds.after(s_ready), val_r[col].load().ne(0), [], o_acc.after(ti, s_ready)
  for r in range(4):
    s_tot = sr[0, lg * 4 + r, col].load() + sr[1, lg * 4 + r, col].load() + sr[2, lg * 4 + r, col].load() + sr[3, lg * 4 + r, col].load()
    s_m = kv_v.where(s_tot * scale_l2, fneg)
    m_old, l_old = m_r.after(ti, s_ready)[r].load(), l_r.after(ti, s_ready)[r].load()
    m_new = _fast_fmax(m_old, _w16_reduce(s_m, Ops.MAX))
    alpha, p_v = _fast_exp2(m_old - m_new), kv_v.where(_fast_exp2(s_m - m_new), f0)
    sm_ops += [m_r[r].store(m_new), l_r[r].store(l_old * alpha + _w16_reduce(p_v, Ops.ADD)),
               p_lds.after(s_ready)[(lg * 4 + r).valid(wave.eq(0)), col].store(p_v.cast(dtypes.half)),
               o_acc[dr := UOp.range(d_tiles, 20 + r), r].store(o_in[dr, r].load() * alpha).end(dr)]
  p_ready = UOp.group(*sm_ops).barrier()
  pr = p_lds.after(p_ready)
  p_frag, dp = UOp.stack(*(pr[col, lg * 4 + j].load() for j in range(4))), UOp.range(d_tiles, 13)
  d_c = d_off + dp * 16 + col
  v_frag = UOp.stack(*(kv_r[lg * 4 + j, d_c // 4, d_c % 4].load() for j in range(4)))
  pv_done = o_acc[dp].store(UOp.wmma(p_frag, v_frag, o_acc.after(p_ready)[dp], *MFMA_ARG)).end(dp).barrier().end(ti)

  # Normalize and apply fused trailing inverse RoPE via lane^1 swap
  o_fin, l_fin, do = o_acc.after(pv_done), l_r.after(pv_done), UOp.range(d_tiles, 14)
  d_o = d_off + do * 16 + col
  r_half = rope_dim // 2
  in_r = (rope_dim > 0) & (d_o >= (D - rope_dim))
  ri = ((d_o - (D - rope_dim)).maximum(0) // 2).minimum(max(r_half - 1, 0))
  c_r, s_r = freqs[f_row, ri].load(), freqs[f_row, (r_half + ri).minimum(frq_w - 1)].load()
  is_odd = (col & 1).ne(0)
  out_st = []
  for r in range(4):
    lv = l_fin[r].load()
    v = o_fin[do, r].load() * (lv > 0.0).where(lv.reciprocal(), f0)
    vp = _lane_xor(v, 1)
    vr = in_r.where(is_odd.where(v * c_r - vp * s_r, v * c_r + vp * s_r), v)
    out_st.append(out[0, tok.valid(ok_tok), h0 + lg * 4 + r, d_o].store(vr))
  max_kv = S + ((K_sel if use_idx else P) if ratio > 0 else 0)
  est = Estimates(ops=4 * T_pad * H * D * max_kv, mem=T_pad * H * D * (4 + q_dt.itemsize) + (S_win + (P if ratio > 0 else 0)) * D * 2)
  return UOp.group(*out_st).end(do, lane, wave, gid).sink(arg=KernelInfo(name="cdna_comp_attn_prefill", estimates=est, optimized=True))

@functools.cache
def cdna_indexer_scores(T_pad:int, H_i:int, D_i:int, N_p:int, ratio:int, F_len:int, rope_dim:int,
                        has_cand:int, iq_dt:DType, wp_dt:DType) -> UOp:
  assert H_i % 16 == 0 and D_i % 16 == 0 and N_p % 16 == 0 and rope_dim % 4 == 0
  frq_w, h_blks, d_tiles = max(rope_dim, 2), H_i // 16, D_i // 16
  # Each wave64 processes p_step tiles of 16 pools; 4 waves/WG = 64 * p_step pools/WG.
  n_ptiles = N_p // 16
  p_step = 4 if n_ptiles >= 256 else 1
  n_pg = (n_ptiles + 4 * p_step - 1) // (4 * p_step)

  out = _p(0, (1, 1, T_pad, N_p), dtypes.float32)
  iq = _p(1, (1, T_pad, H_i, D_i), iq_dt)
  k_p = _p(2, (1, N_p, D_i), dtypes.half)
  wp = _p(3, (1, T_pad, H_i), wp_dt)
  freqs = _p(4, (F_len, frq_w), dtypes.float32)
  cand = _p(5, (1, 1, T_pad, N_p), dtypes.bool) if has_cand else _p(5, (1,), dtypes.bool)
  start_pos, vtok = _v(6, "start_pos"), _v(7, "vtok")

  gid = UOp.range(T_pad * n_pg, 0, AxisType.GLOBAL)
  wave = UOp.range(4, 1, AxisType.LOCAL)
  lane = UOp.range(64, -1, AxisType.WARP)
  col, lg = lane % 16, lane // 16
  pg, tok = gid % n_pg, gid // n_pg
  pos_s = start_pos.maximum(0)
  pos_t = pos_s + tok
  ok_tok = (tok < vtok) & (start_pos >= 0)
  f_row = pos_t.minimum(F_len - 1)
  live_p = (pos_t + 1) // ratio

  # Load iq[tok] with fused trailing interleaved RoPE into registers (h_blks x d_tiles x 4 f16)
  iq_reg = UOp.alloc((h_blks, d_tiles, 4), dtypes.half, addrspace=AddrSpace.REG)
  wp_reg = UOp.alloc((h_blks, 4), dtypes.float32, addrspace=AddrSpace.REG)
  wp_scale = UOp.const((H_i * D_i) ** -0.5, dtypes.float32)
  load_ops = []
  for hb in range(h_blks):
    for r in range(4):
      load_ops.append(wp_reg[hb, r].store(wp[0, tok, hb * 16 + lg * 4 + r].load().float() * wp_scale))
    dk_l = UOp.range(d_tiles, 20 + hb)
    d0 = dk_l * 16 + lg * 4
    qv = [iq[0, tok, hb * 16 + col, d0 + j].load().float() for j in range(4)]
    qr = _rope4_last(qv, freqs, f_row, d0, D_i, rope_dim)
    load_ops.append(UOp.group(*(iq_reg[hb, dk_l, j].store(qr[j].cast(dtypes.half)) for j in range(4))).end(dk_l))
  reg_r = UOp.group(*load_ops)
  iq_r, wp_r = iq_reg.after(reg_r), wp_reg.after(reg_r)

  f0, fninf = UOp.const(0.0, dtypes.float32), UOp.const(-math.inf, dtypes.float32)
  ps = UOp.range(p_step, 10)
  pt = (pg * 4 + wave) * p_step + ps
  p0 = pt * 16
  p_idx = p0 + col
  in_n = p_idx < N_p
  in_live = in_n & (p_idx < live_p)
  p_valid = (in_live & cand[0, 0, tok, p_idx.minimum(N_p - 1).valid(in_live)].load()) if has_cand else in_live
  # Skip all MFMAs for tiles past live_p (pure symbolic bound -> Redline #2 & #6 safe)
  any_live = p0 < live_p

  acc_s = UOp.const(0.0, dtypes.float32)
  for hb in range(h_blks):
    c_acc = _reg((4,), 0.0, ps)
    dk = UOp.range(any_live.where(d_tiles, 0), 30 + hb)
    k_frag = UOp.stack(*(k_p[0, p_idx.minimum(N_p - 1).valid(p_valid), dk * 16 + lg * 4 + j].load() for j in range(4)))
    q_frag = UOp.stack(*(iq_r[hb, dk, j].load() for j in range(4)))
    c_fin = c_acc.after(c_acc.store(UOp.wmma(q_frag, k_frag, c_acc.after(dk), *MFMA_ARG)).end(dk))
    for r in range(4):
      acc_s = acc_s + c_fin[r].load().maximum(f0) * wp_r[hb, r].load()
  # Reduce across the 4 lg groups (lanes col, col+16, col+32, col+48)
  s1 = acc_s + _lane_xor(acc_s, 16)
  s_tot = s1 + _ds_bpermute((lane ^ 32).cast(dtypes.int32) << 2, s1)
  st = out[0, 0, tok, p_idx.minimum(N_p - 1).valid(lg.eq(0) & in_n)].store((ok_tok & p_valid).where(s_tot, fninf))
  est = Estimates(ops=2 * T_pad * H_i * D_i * N_p, mem=T_pad * N_p * 4 + T_pad * H_i * D_i * iq_dt.itemsize + N_p * D_i * 2)
  return st.end(ps, lane, wave, gid).sink(arg=KernelInfo(name="cdna_indexer_scores", estimates=est, optimized=True))

def _load_w(p:UOp, idx:UOp, round_w:int) -> UOp:
  v = p[idx].load()
  return v.cast(dtypes.half).float() if round_w else v.float()

@functools.cache
def cdna_hc_coeffs(D:int, T_pad:int, iters:int, eps:float, norm_eps:float, round_b:int, round_s:int,
                   mix_dt:DType, x_dt:DType, base_dt:DType, scale_dt:DType) -> UOp:
  assert D % 4 == 0
  feat = 4 * D
  n_v4, waves = feat // 4, 4
  th = waves * 64
  n_it = (n_v4 + th - 1) // th

  out_own = _p(0, (1, T_pad, 4), dtypes.float32)
  out_post = _p(1, (1, T_pad, 4), dtypes.float32)
  out_comb = _p(2, (1, T_pad, 4, 4), dtypes.float32)
  mix = _p(3, (1, T_pad, 24), mix_dt)
  x = _p(4, (1, T_pad, feat), x_dt)
  base = _p(5, (24,), base_dt)
  scale = _p(6, (3,), scale_dt)
  vtok = _v(7, "vtok")

  tok = UOp.range(T_pad, 0, AxisType.GLOBAL)
  wave = UOp.range(waves, 1, AxisType.LOCAL)
  lane = UOp.range(64, -1, AxisType.WARP)
  tid, ok_tok = wave * 64 + lane, tok < vtok

  ss_acc = _reg((1,), 0.0)
  it = UOp.range(n_it, 3)
  i4 = tid + it * th
  ok_d, d0 = i4 < n_v4, i4.minimum(n_v4 - 1) * 4
  vs = [x[0, tok, d0 + j].load().float() for j in range(4)]
  sq = ok_d.where(vs[0] * vs[0] + vs[1] * vs[1] + vs[2] * vs[2] + vs[3] * vs[3], 0.0)
  p1 = ss_acc[0].store(ss_acc.after(it)[0].load() + sq).end(it)
  lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  w_sum = _w64_reduce(ss_acc.after(p1)[0].load(), lane, Ops.ADD)
  lr = lds.after(lds[wave.valid(lane.eq(0))].store(w_sum).barrier())
  rms = ((lr[0].load() + lr[1].load() + lr[2].load() + lr[3].load()) * (1.0 / float(feat)) + norm_eps).rsqrt()

  is_comb = lane < 16
  idx = is_comb.where(lane + 8, (lane - 16).minimum(7).maximum(0))
  which = is_comb.where(2, (lane < 20).where(0, 1))
  b_v = _load_w(base, idx, round_b)
  s_v = _load_w(scale, which, round_s)
  v = mix[0, tok, idx].load().float() * rms * s_v + b_v
  sig = (1.0 + _fast_exp2(v * -LOG2E)).reciprocal()
  prepost = which.eq(0).where(sig + eps, sig * 2.0)

  def _rsum(u:UOp, op=lambda a, b: a + b) -> UOp: return op(y := op(u, _lane_xor(u, 1)), _lane_xor(y, 2))
  def _csum(u:UOp) -> UOp: return (y := u + _lane_xor(u, 4)) + _lane_xor(y, 8)
  e = _fast_exp2((v - _rsum(v, _fast_fmax)) * LOG2E)
  reg = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  reg = reg.after(reg[0].store(e * _rsum(e).reciprocal() + eps))
  sit = UOp.range(2 * iters - 1, 4)
  cv = reg.after(sit)[0].load()
  c = reg.after(reg[0].store(cv * ((sit % 2).eq(0).where(_csum(cv), _rsum(cv)) + eps).reciprocal()).end(sit))[0].load()

  w0 = ok_tok & wave.eq(0)
  st = UOp.group(
    out_own[0, tok, (lane - 16).minimum(3).maximum(0).valid(w0 & (lane >= 16) & (lane < 20))].store(prepost),
    out_post[0, tok, (lane - 20).minimum(3).maximum(0).valid(w0 & (lane >= 20) & (lane < 24))].store(prepost),
    out_comb[0, tok, (lane // 4).minimum(3), (lane % 4).valid(w0 & (lane < 16))].store(c),
  )
  return st.end(lane, wave, tok).sink(arg=KernelInfo(name="cdna_hc_coeffs", opts_to_apply=()))

def _sdot4(a:UOp, b:UOp, c:UOp) -> UOp:
  return _nat("__builtin_amdgcn_sdot4((int)({0}), (int)({1}), {2}, false)", dtypes.int32, a, b, c)

def _emit_q8_1_stores(vs:list[UOp], out_xq:UOp, out_xds:UOp, r_i:UOp|int, g_i:UOp, sub:UOp, ok_q:UOp) -> list[UOp]:
  am = _fast_fmax(_fast_fmax(_fabs(vs[0]), _fabs(vs[1])), _fast_fmax(_fabs(vs[2]), _fabs(vs[3])))
  sm = (vs[0] + vs[1]) + (vs[2] + vs[3])
  for msk in (4, 2, 1):
    am = _fast_fmax(am, _lane_xor(am, msk))
    sm = sm + _lane_xor(sm, msk)
  d = am * UOp.const(1.0 / 127.0, dtypes.float32)
  inv = (am > UOp.const(1e-30, dtypes.float32)).where(UOp.const(127.0, dtypes.float32) * _fast_rcp(am), UOp.const(0.0, dtypes.float32))
  ok_d = ok_q & sub.eq(0)
  return [
    out_xq[r_i, g_i, sub.valid(ok_q)].store(_pack4_s8(vs[0], vs[1], vs[2], vs[3], inv)),
    out_xds[r_i, g_i.valid(ok_d), 0].store(d),
    out_xds[r_i, g_i.valid(ok_d), 1].store(sm),
  ]

@functools.cache
def hc_res_mix_norm(C_hc:int, D:int, T_pad:int, mode:int, eps:float,
                    x_dt:DType, sub_dt:DType|None, w_dt:DType, out_dt:DType, round_w:int=0,
                    k_exp:int=0, xd_dt:DType|None=None, prob_dt:DType|None=None, sh_dt:DType|None=None,
                    emit_q8:int=0) -> UOp:
  # mode 0: init x (expand x0 -> 4 streams) + rmsnorm(x0, w)
  # mode 1: x_new = sub*post + comb.T@x; h = rmsnorm(sum_c x_new*pre_next, w)
  # mode 2: final blk.39 last token only (vtok-1): x_new = sub*post + comb.T@x; h_out = rmsnorm(sum_c x_new*pre_next, w)
  # mode 3: mix+norm only on existing x (after Engram at blk.1/14): h = rmsnorm(sum_c x*pre, w)
  # When k_exp > 0 (mode 1 or 2), sub is fused as sum_k(x_down[k] * probs[k]) + shexp (or x_down[0] + shexp if prob_dt is None).
  assert C_hc == 4 and D % 4 == 0 and D <= 8192 and k_exp <= 16 and (not emit_q8 or (T_pad == 1 and D % 32 == 0))
  n_v4, waves = D // 4, 4
  th = waves * 64
  n_it = (n_v4 + th - 1) // th

  slot = [0]
  def _np(shape:tuple[int, ...], dt:DType) -> UOp:
    s = slot[0]
    slot[0] = s + 1
    return _p(s, shape, dt)

  out_x = _np((1, T_pad, C_hc, D), dtypes.float32) if mode in (0, 1) else None
  out_h = _np((1, 1 if mode == 2 else T_pad, D), out_dt)
  out_xq = _np((1, D // 32, 8), dtypes.uint32) if emit_q8 else None
  out_xds = _np((1, D // 32, 2), dtypes.float32) if emit_q8 else None
  p_x = _np((1, T_pad, D) if mode == 0 else (1, T_pad, C_hc, D), x_dt)
  p_sub = p_xd = p_pr = p_sh = p_post = p_comb = p_pre = None
  if mode in (1, 2):
    if k_exp > 0:
      assert xd_dt is not None and sh_dt is not None
      p_xd = _np((1, T_pad, k_exp, D), xd_dt)
      if prob_dt is not None: p_pr = _np((1, T_pad, k_exp), prob_dt)
      p_sh = _np((1, T_pad, D), sh_dt)
    else:
      assert sub_dt is not None
      p_sub = _np((1, T_pad, D), sub_dt)
    p_post = _np((1, T_pad, C_hc), dtypes.float32)
    p_comb = _np((1, T_pad, C_hc, C_hc), dtypes.float32)
    p_pre = _np((1, T_pad, C_hc), dtypes.float32)
  elif mode == 3:
    p_pre = _np((1, T_pad, C_hc), dtypes.float32)
  p_w = _np((D,), w_dt)
  vtok = _v(slot[0], "vtok")

  tok_g = UOp.range(1 if mode == 2 else T_pad, 0, AxisType.GLOBAL)
  wave = UOp.range(waves, 1, AxisType.LOCAL)
  lane = UOp.range(64, -1, AxisType.WARP)
  tid = wave * 64 + lane
  tok = (vtok - 1).maximum(0).minimum(T_pad - 1) if mode == 2 else tok_g
  ok_tok = (vtok > 0) if mode == 2 else (tok_g < vtok)

  m_reg = UOp.alloc((n_it, 4), dtypes.float32, addrspace=AddrSpace.REG)
  ss_acc = _reg((1,), 0.0)
  it = UOp.range(n_it, 3)
  i4 = tid + it * th
  ok_d = i4 < n_v4
  d0 = i4.minimum(n_v4 - 1) * 4

  st_x_ops = []
  m_vals = []
  if mode == 0:
    for j in range(4):
      v = p_x[0, tok, d0 + j].load().float()
      m_vals.append(v)
      assert out_x is not None
      for c_i in range(C_hc):
        st_x_ops.append(out_x[0, tok, c_i, (d0 + j).valid(ok_tok & ok_d)].store(v))
  elif mode == 3:
    assert p_pre is not None
    pv = [p_pre[0, tok, c_i].load() for c_i in range(C_hc)]
    for j in range(4):
      mv = UOp.const(0.0, dtypes.float32)
      for c_i in range(C_hc): mv = mv + p_x[0, tok, c_i, d0 + j].load().float() * pv[c_i]
      m_vals.append(mv)
  else:
    assert p_post is not None and p_comb is not None and p_pre is not None
    post_v = [p_post[0, tok, c_i].load() for c_i in range(C_hc)]
    pre_v = [p_pre[0, tok, c_i].load() for c_i in range(C_hc)]
    comb_v = [[p_comb[0, tok, j_i, c_i].load() for c_i in range(C_hc)] for j_i in range(C_hc)]
    pr_v = [p_pr[0, tok, k_i].load().float() for k_i in range(k_exp)] if (k_exp > 0 and p_pr is not None) else None
    for j in range(4):
      if k_exp > 0:
        assert p_xd is not None and p_sh is not None
        sv = p_sh[0, tok, d0 + j].load().float()
        for k_i in range(k_exp):
          xv_k = p_xd[0, tok, k_i, d0 + j].load().float()
          sv = sv + (pr_v[k_i].ne(0.0).where(xv_k * pr_v[k_i], 0.0) if pr_v is not None else xv_k)
      else:
        assert p_sub is not None
        sv = p_sub[0, tok, d0 + j].load().float()
      x_old = [p_x[0, tok, j_i, d0 + j].load().float() for j_i in range(C_hc)]
      mv = UOp.const(0.0, dtypes.float32)
      for c_i in range(C_hc):
        xn = sv * post_v[c_i]
        for j_i in range(C_hc): xn = xn + comb_v[j_i][c_i] * x_old[j_i]
        if out_x is not None: st_x_ops.append(out_x[0, tok, c_i, (d0 + j).valid(ok_tok & ok_d)].store(xn))
        mv = mv + xn * pre_v[c_i]
      m_vals.append(mv)

  sq = ok_d.where(m_vals[0] * m_vals[0] + m_vals[1] * m_vals[1] + m_vals[2] * m_vals[2] + m_vals[3] * m_vals[3], 0.0)
  p1 = UOp.group(*st_x_ops, *(m_reg[it, j].store(m_vals[j]) for j in range(4)),
                 ss_acc[0].store(ss_acc.after(it)[0].load() + sq)).end(it)
  lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  w_sum = _w64_reduce(ss_acc.after(p1)[0].load(), lane, Ops.ADD)
  lds_r = lds.after(lds[wave.valid(lane.eq(0))].store(w_sum).barrier())
  tot_ss = lds_r[0].load() + lds_r[1].load() + lds_r[2].load() + lds_r[3].load()
  inv_rms = (tot_ss * (1.0 / float(D)) + eps).rsqrt()

  it2 = UOp.range(n_it, 4)
  i4_2 = tid + it2 * th
  ok_d2, d0_2 = i4_2 < n_v4, i4_2.minimum(n_v4 - 1) * 4
  mr = m_reg.after(p1)
  out_tok = UOp.const(0, dtypes.int32) if mode == 2 else tok_g
  hv = [mr[it2, j].load() * inv_rms * _load_w(p_w, d0_2 + j, round_w) for j in range(4)]
  h_ops = [out_h[0, out_tok, (d0_2 + j).valid(ok_tok & ok_d2)].store(hv[j].cast(out_dt)) for j in range(4)]
  if emit_q8:
    assert out_xq is not None and out_xds is not None
    h_ops += _emit_q8_1_stores(hv, out_xq, out_xds, 0, (i4_2 // 8).minimum(D // 32 - 1), lane % 8, ok_tok & ok_d2)
  st_h = UOp.group(*h_ops).end(it2)
  return st_h.end(lane, wave, tok_g).sink(arg=KernelInfo(name=f"hc_res_mix_norm_m{mode}", opts_to_apply=()))

@functools.cache
def moe_route_topk(E:int, K:int, T_pad:int, scale:float, lg_dt:DType, b_dt:DType, round_b:int=0) -> UOp:
  assert E >= K and 1 <= K <= 16
  out_sel = _p(0, (1, T_pad, K), dtypes.int32)
  out_prob = _p(1, (1, T_pad, K), dtypes.float32)
  logits = _p(2, (1, T_pad, E), lg_dt)
  bias = _p(3, (E,), b_dt)
  vtok = _v(4, "vtok")

  n_it = (E + 63) // 64
  tok = UOp.range(T_pad, 0, AxisType.GLOBAL)
  lane = UOp.range(64, -1, AxisType.WARP)
  ok_tok = tok < vtok

  sc_r = UOp.alloc((n_it,), dtypes.float32, addrspace=AddrSpace.REG)
  rt_r = UOp.alloc((n_it,), dtypes.float32, addrspace=AddrSpace.REG)
  fneg = UOp.const(-math.inf, dtypes.float32)
  init_ops = []
  for it in range(n_it):
    e = lane + it * 64
    ok_e = e < E
    e_s = e.minimum(E - 1)
    x = logits[0, tok, e_s].load().float()
    x = x.eq(x).where(x.minimum(1e18), -30.0)
    # Overflow-safe softplus: x > 20 ? x : log(1 + exp(x))
    sp = (x > 20.0).where(x, _fast_log2(1.0 + _fast_exp2(x.maximum(-30.0).minimum(20.0) * LOG2E)) * LN2)
    sc = sp.maximum(0.0).sqrt()
    rt = sc + _load_w(bias, e_s, round_b)
    rt_ok = ok_e & rt.eq(rt)
    rt_s = ok_e.where(rt_ok.where(rt.maximum(-1e30).minimum(1e30), -1e30), fneg)
    init_ops += [sc_r[it].store(rt_ok.where(sc, 0.0)), rt_r[it].store(rt_s)]
  st0 = UOp.group(*init_ops)
  sc_v, rt_cur = sc_r.after(st0), rt_r.after(st0)

  win_i = UOp.alloc((K,), dtypes.int32, addrspace=AddrSpace.REG)
  win_s = UOp.alloc((K,), dtypes.float32, addrspace=AddrSpace.REG)
  p_sum = UOp.const(0.0, dtypes.float32)
  prev = st0
  for k in range(K):
    # Per-lane best over n_it chunks
    bv = rt_cur.after(prev)[0].load()
    bi = lane.cast(dtypes.int32)
    bs = sc_v[0].load()
    for it in range(1, n_it):
      cv = rt_cur.after(prev)[it].load()
      ci = (lane + it * 64).cast(dtypes.int32)
      cs = sc_v[it].load()
      tk = (cv > bv) | (cv.eq(bv) & (ci < bi))
      bv, bi, bs = tk.where(cv, bv), tk.where(ci, bi), tk.where(cs, bs)
    # Wave64 max-reduction with tie-breaking on smaller expert index
    for m in (16, 8, 4, 2, 1):
      ov, oi, os_ = _lane_xor(bv, m), _lane_xor(bi, m), _lane_xor(bs, m)
      tk = (ov > bv) | (ov.eq(bv) & (oi < bi))
      bv, bi, bs = tk.where(ov, bv), tk.where(oi, bi), tk.where(os_, bs)
    sh = (lane ^ 32).cast(dtypes.int32) << 2
    ov, oi, os_ = _ds_bpermute(sh, bv), _ds_bpermute(sh, bi), _ds_bpermute(sh, bs)
    tk = (ov > bv) | (ov.eq(bv) & (oi < bi))
    bi, bs = tk.where(oi, bi), tk.where(os_, bs)
    p_sum = p_sum + bs
    mask_ops = [win_i[k].store(bi), win_s[k].store(bs)]
    for it in range(n_it):
      e_i = (lane + it * 64).cast(dtypes.int32)
      mask_ops.append(rt_cur[it].store(e_i.eq(bi).where(fneg, rt_cur.after(prev)[it].load())))
    prev = UOp.group(*mask_ops)

  inv_sum = p_sum.maximum(1e-20).reciprocal() * scale
  wi_r, ws_r = win_i.after(prev), win_s.after(prev)
  st_out = UOp.group(*(UOp.group(out_sel[0, tok.valid(lane.eq(0)), k].store(ok_tok.where(wi_r[k].load(), UOp.const(-1, dtypes.int32))),
                                 out_prob[0, tok.valid(lane.eq(0)), k].store(ok_tok.where(ws_r[k].load() * inv_sum, UOp.const(0.0, dtypes.float32))))
                       for k in range(K)))
  return st_out.end(lane, tok).sink(arg=KernelInfo(name="moe_route_topk", opts_to_apply=()))

@functools.cache
def clamped_swiglu(H_dim:int, mult:int, T_pad:int, limit:float, gate_dt:DType, up_dt:DType, out_dt:DType) -> UOp:
  assert H_dim % 4 == 0
  n_v4 = H_dim // 4
  out = _p(0, (1, T_pad * mult, H_dim), out_dt)
  gate = _p(1, (1, T_pad * mult, H_dim), gate_dt)
  up = _p(2, (1, T_pad * mult, H_dim), up_dt)
  vtok = _v(3, "vtok")

  n_g = (n_v4 + 63) // 64
  row = UOp.range(T_pad * mult, 0, AxisType.GLOBAL)
  bg = UOp.range(n_g, 1, AxisType.GLOBAL)
  lane = UOp.range(64, -1, AxisType.WARP)
  i4 = bg * 64 + lane
  ok_r, ok_d = row < vtok * mult, i4 < n_v4
  d0 = i4.minimum(n_v4 - 1) * 4
  lim = UOp.const(limit, dtypes.float32)
  sts = []
  for j in range(4):
    g = gate[0, row, d0 + j].load().float()
    u = up[0, row, d0 + j].load().float()
    if limit > 0.0: g, u = g.minimum(lim), u.maximum(-lim).minimum(lim)
    val = ok_r.where(g * (1.0 + _fast_exp2(g * -LOG2E)).reciprocal() * u, 0.0)
    sts.append(out[0, row, (d0 + j).valid(ok_d)].store(val.cast(out_dt)))
  return UOp.group(*sts).end(lane, bg, row).sink(arg=KernelInfo(name="clamped_swiglu", opts_to_apply=()))

@functools.cache
def kv_norm_rope_store(D:int, T_pad:int, S_win:int, ring:int, F_len:int, rope_dim:int, eps:float,
                       kv_dt:DType, w_dt:DType, round_w:int=0) -> UOp:
  assert D % 4 == 0 and rope_dim % 4 == 0 and D <= 1024
  n_v4 = D // 4
  n_it = (n_v4 + 63) // 64
  frq_w = max(rope_dim, 2)
  cache = _p(0, (1, S_win, D), dtypes.half)
  kv_in = _p(1, (1, T_pad, D), kv_dt)
  w = _p(2, (D,), w_dt)
  freqs = _p(3, (F_len, frq_w), dtypes.float32)
  start_pos, vtok = _v(4, "start_pos"), _v(5, "vtok")

  tok = UOp.range(T_pad, 0, AxisType.GLOBAL)
  lane = UOp.range(64, -1, AxisType.WARP)
  pos_s = start_pos.maximum(0)
  pos_t = pos_s + tok
  ok_tok = (tok < vtok) & (start_pos >= 0)
  if ring == 0: ok_tok = ok_tok & (pos_t < S_win)
  f_row = pos_t.minimum(F_len - 1)
  slot = ((pos_t % ring) if ring > 0 else pos_t).maximum(0).minimum(S_win - 1)

  vals = UOp.alloc((n_it, 4), dtypes.float32, addrspace=AddrSpace.REG)
  ss = UOp.const(0.0, dtypes.float32)
  l_ops = []
  for it in range(n_it):
    i4 = lane + it * 64
    ok_d = i4 < n_v4
    d0 = i4.minimum(n_v4 - 1) * 4
    vs = [kv_in[0, tok, d0 + j].load().float() for j in range(4)]
    ss = ss + ok_d.where(vs[0] * vs[0] + vs[1] * vs[1] + vs[2] * vs[2] + vs[3] * vs[3], 0.0)
    l_ops += [vals[it, j].store(vs[j]) for j in range(4)]
  p1 = UOp.group(*l_ops)
  vr = vals.after(p1)
  inv_rms = (_w64_reduce(ss, lane, Ops.ADD) * (1.0 / float(D)) + eps).rsqrt()
  st_ops = []
  for it in range(n_it):
    i4 = lane + it * 64
    ok_d = i4 < n_v4
    d0 = i4.minimum(n_v4 - 1) * 4
    nv = [vr[it, j].load() * inv_rms * _load_w(w, d0 + j, round_w) for j in range(4)]
    rv = _rope4_last(nv, freqs, f_row, d0, D, rope_dim)
    st_ops += [cache[0, slot, (d0 + j).valid(ok_tok & ok_d)].store(rv[j].cast(dtypes.half)) for j in range(4)]
  return UOp.group(*st_ops).end(lane, tok).sink(arg=KernelInfo(name="kv_norm_rope_store", opts_to_apply=()))

@functools.cache
def rmsnorm_1d(D:int, T_pad:int, eps:float, x_dt:DType, w_dt:DType, out_dt:DType, round_w:int=0, emit_q8:int=0) -> UOp:
  assert D % 4 == 0 and (not emit_q8 or (T_pad == 1 and D % 32 == 0 and D <= 8192))
  n_v4 = D // 4
  waves = 1 if n_v4 <= 256 else 4
  th = waves * 64
  n_it = (n_v4 + th - 1) // th

  s_i = itertools.count()
  out = _p(next(s_i), (1, T_pad, D), out_dt)
  out_xq = _p(next(s_i), (1, D // 32, 8), dtypes.uint32) if emit_q8 else None
  out_xds = _p(next(s_i), (1, D // 32, 2), dtypes.float32) if emit_q8 else None
  x = _p(next(s_i), (1, T_pad, D), x_dt)
  w = _p(next(s_i), (D,), w_dt)
  vtok = _v(next(s_i), "vtok")

  tok = UOp.range(T_pad, 0, AxisType.GLOBAL)
  wave = UOp.range(waves, 1, AxisType.LOCAL)
  lane = UOp.range(64, -1, AxisType.WARP)
  tid, ok_tok = wave * 64 + lane, tok < vtok

  vals = UOp.alloc((n_it, 4), dtypes.float32, addrspace=AddrSpace.REG)
  ss = _reg((1,), 0.0)
  it = UOp.range(n_it, 3)
  i4 = tid + it * th
  ok_d, d0 = i4 < n_v4, i4.minimum(n_v4 - 1) * 4
  vs = [x[0, tok, d0 + j].load().float() for j in range(4)]
  sq = ok_d.where(vs[0] * vs[0] + vs[1] * vs[1] + vs[2] * vs[2] + vs[3] * vs[3], 0.0)
  p1 = UOp.group(*(vals[it, j].store(vs[j]) for j in range(4)), ss[0].store(ss.after(it)[0].load() + sq)).end(it)
  w_sum = _w64_reduce(ss.after(p1)[0].load(), lane, Ops.ADD)
  if waves > 1:
    lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
    lr = lds.after(lds[wave.valid(lane.eq(0))].store(w_sum).barrier())
    tot_ss = lr[0].load() + lr[1].load() + lr[2].load() + lr[3].load()
  else:
    tot_ss = w_sum
  inv_rms = (tot_ss * (1.0 / float(D)) + eps).rsqrt()
  it2 = UOp.range(n_it, 4)
  i4_2 = tid + it2 * th
  ok_d2, d0_2 = i4_2 < n_v4, i4_2.minimum(n_v4 - 1) * 4
  vr = vals.after(p1)
  hv = [vr[it2, j].load() * inv_rms * _load_w(w, d0_2 + j, round_w) for j in range(4)]
  s_ops = [out[0, tok, (d0_2 + j).valid(ok_tok & ok_d2)].store(hv[j].cast(out_dt)) for j in range(4)]
  if emit_q8:
    assert out_xq is not None and out_xds is not None
    s_ops += _emit_q8_1_stores(hv, out_xq, out_xds, 0, (i4_2 // 8).minimum(D // 32 - 1), lane % 8, ok_tok & ok_d2)
  st = UOp.group(*s_ops).end(it2)
  return st.end(lane, wave, tok).sink(arg=KernelInfo(name="rmsnorm_1d", opts_to_apply=()))

@functools.cache
def cdna_gemv_r16(out_f:int, in_f:int, w_dt:DType, x_dt:DType, round_w:int) -> UOp:
  assert in_f % 4 == 0
  n_v4 = in_f // 4
  rpw = 2 if (out_f >= 64 and out_f % 2 == 0) else 1
  waves = 4
  th = waves * 64
  n_it = (n_v4 + th - 1) // th

  out = _p(0, (1, 1, out_f), dtypes.float32)
  w = _p(1, (out_f, in_f), w_dt)
  x = _p(2, (1, 1, in_f), x_dt)

  rb = UOp.range(out_f // rpw, 0, AxisType.GLOBAL)
  wave = UOp.range(waves, 1, AxisType.LOCAL)
  lane = UOp.range(64, -1, AxisType.WARP)
  tid = wave * 64 + lane

  acc = _reg((rpw,), 0.0)
  it = UOp.range(n_it, 3)
  i4 = tid + it * th
  ok_d, d0 = i4 < n_v4, i4.minimum(n_v4 - 1) * 4
  xv = [x[0, 0, d0 + j].load().float() for j in range(4)]
  upds = []
  for r in range(rpw):
    row = rb * rpw + r
    s = UOp.const(0.0, dtypes.float32)
    for j in range(4):
      wv = w[row, d0 + j].load()
      wf = wv.cast(dtypes.half).float() if round_w else wv.float()
      s = s + xv[j] * wf
    upds.append(acc[r].store(acc.after(it)[r].load() + ok_d.where(s, 0.0)))
  p1 = UOp.group(*upds).end(it)
  lds = UOp.alloc((rpw, waves), dtypes.float32, addrspace=AddrSpace.LOCAL)
  w_sums = [_w64_reduce(acc.after(p1)[r].load(), lane, Ops.ADD) for r in range(rpw)]
  lr = lds.after(UOp.group(*(lds[r, wave.valid(lane.eq(0))].store(w_sums[r]) for r in range(rpw))).barrier())
  st = UOp.group(*(out[0, 0, (rb * rpw + r).valid(wave.eq(0) & lane.eq(0))].store(
    lr[r, 0].load() + lr[r, 1].load() + lr[r, 2].load() + lr[r, 3].load()) for r in range(rpw)))
  return st.end(lane, wave, rb).sink(arg=KernelInfo(name="cdna_gemv_r16", opts_to_apply=()))

@functools.cache
def cdna_quant_q8_1(rows:int, in_f:int, x_dt:DType=dtypes.float32) -> UOp:
  # Wave64 CDNA3 Q8_1 activation quantizer (8 lanes per 32-element group -> 8 groups per wave64).
  assert in_f % 32 == 0
  G = in_f // 32
  tot_g = rows * G
  n_wg = (tot_g + 7) // 8
  xq = _p(0, (rows, G, 8), dtypes.uint32)
  xds = _p(1, (rows, G, 2), dtypes.float32)
  x = _p(2, (rows, in_f), x_dt)

  gid = UOp.range(n_wg, 0, AxisType.GLOBAL)
  lane = UOp.range(64, -1, AxisType.WARP)
  g_id, sub = gid * 8 + lane // 8, lane % 8
  ok, g_s = g_id < tot_g, g_id.minimum(tot_g - 1)
  t_i, g_i = g_s // G, g_s % G
  v = _amd_load(x[t_i, g_i * 32 + sub * 4], 4)
  vs = [v[0].float(), v[1].float(), v[2].float(), v[3].float()]
  return UOp.group(*_emit_q8_1_stores(vs, xq, xds, t_i, g_i, sub, ok)).end(lane, gid).sink(
    arg=KernelInfo(name="cdna_quant_q8_1", opts_to_apply=()))

def _sdot4_grid_lds(grid:UOp, qt:int, tid:UOp, threads:int) -> UOp:
  g_len = _GRID_LEN[qt]
  g_lds = UOp.alloc((g_len,), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  n_v4 = g_len // 4
  gi = UOp.range((n_v4 + threads - 1) // threads, 4)
  i4 = tid + gi * threads
  ok = i4 < n_v4
  b = i4.minimum(n_v4 - 1) * 4
  v4 = _amd_load(grid[b], 4)
  return g_lds.after(UOp.group(*(g_lds[(b + j).valid(ok)].store(v4[j]) for j in range(4))).end(gi).barrier())

def _sdot4_sub_reduce(v:UOp, lane:UOp, lk:int) -> UOp:
  if lk >= 64: v = v + _ds_bpermute((lane ^ 32).cast(dtypes.int32) << 2, v)
  if lk >= 32: v = v + _lane_xor(v, 16)
  if lk >= 16: v = v + _lane_xor(v, 8)
  for m in (4, 2, 1): v = v + _lane_xor(v, m)
  return v

def _swiglu_f(g:UOp, u:UOp, limit:float) -> UOp:
  if limit > 0.0:
    lim = UOp.const(limit, dtypes.float32)
    g, u = g.minimum(lim), u.maximum(-lim).minimum(lim)
  return g * (1.0 + _fast_exp2(g * -LOG2E)).reciprocal() * u

def _sdot4_dot_group(rq:UOp, base:UOp, sub:UOp, lane:UOp, qt:int, g_use:UOp,
                     xq:list[UOp], xd:UOp, xst:UOp, dep:tuple[UOp, ...]) -> UOp:
  z32i = UOp.const(0, dtypes.int32)
  b8, b4 = (lane // 8) * 8, (lane // 4) * 4
  rqd = rq.after(*dep)

  if qt == IQ1_S:
    qs_w = _ld_ua(rqd[base + 1 + sub * 2], 1, stream=False)[0]
    qh_u = rqd[base + 17 + sub].load().cast(dtypes.uint32)
    sc = (((qh_u >> 12) & 7) * 2 + 1).float() * _half(rqd[base].load())
    delta = (qh_u >> 15).eq(0).where(UOp.const(0.125, dtypes.float32), UOp.const(-0.125, dtypes.float32))
    s0 = s1 = z32i
    for p in range(4):
      g_idx = (((qs_w >> (p * 8)) & 255) | (((qh_u >> (3 * p)) & 7) << 8)) * 2
      w2 = _amd_load(g_use[g_idx], 2)
      s0, s1 = _sdot4(w2[0], xq[p * 2], s0), _sdot4(w2[1], xq[p * 2 + 1], s1)
    return ((s0 + s1).float() * xd + delta * xst) * sc

  if qt == IQ2_XXS:
    qs_w, sg_w = _ld_ua(rqd[base + 1 + sub * 4], 2, stream=False)
    sc = _half(rqd[base].load()) * ((sg_w >> 28).float() + 0.5) * 0.25
    s0 = s1 = z32i
    for p in range(4):
      s8 = _iq_even_signs((sg_w >> (7 * p)) & 127)
      w2 = _amd_load(g_use[((qs_w >> (p * 8)) & 255) * 2], 2)
      s0 = _sdot4(_iq_signed_word(w2[0], s8), xq[p * 2], s0)
      s1 = _sdot4(_iq_signed_word(w2[1], s8 >> 4), xq[p * 2 + 1], s1)
    return (s0 + s1).float() * xd * sc

  if qt == Q6_K:
    ql_b = base + (sub // 4) * 32 + (sub % 2) * 16
    ql_my = _ld_ua(rqd[ql_b + ((sub >> 1) & 1) * 8], 4, stream=False)
    ql_pr = [_lane_xor(v, 2) for v in ql_my]
    is_lo = (sub & 2).eq(0)
    ql = [is_lo.where(ql_my[j], ql_pr[j]) for j in range(4)] + [is_lo.where(ql_pr[j], ql_my[j]) for j in range(4)]
    qh_my = _ld_ua(rqd[base + 64 + (sub // 4) * 16 + (sub % 4) * 4], 2, stream=False)
    qh = []
    for k in range(4):
      sh_k = (b4 + k).cast(dtypes.int32) << 2
      qh += [_ds_bpermute(sh_k, qh_my[0]), _ds_bpermute(sh_k, qh_my[1])]
    ql_sh, qh_sh = ((sub % 4 // 2) * 4).cast(dtypes.uint32), ((sub % 4) * 2).cast(dtypes.uint32)
    sc_w, d_sc = rqd[base + 96 + sub].load(), _half(rqd[base + 104].load())
    sc0 = (sc_w & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_sc
    sc1 = ((sc_w >> 8) & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_sc
    c60, c80 = UOp.const(0x60606060, dtypes.uint32), UOp.const(0x80808080, dtypes.uint32)
    s0 = s1 = z32i
    for j in range(4):
      w0 = ((((ql[j] >> ql_sh) & 0x0f0f0f0f) | (((qh[j] >> qh_sh) & 0x03030303) << 4)) + c60) ^ c80
      w1 = ((((ql[j + 4] >> ql_sh) & 0x0f0f0f0f) | (((qh[j + 4] >> qh_sh) & 0x03030303) << 4)) + c60) ^ c80
      s0, s1 = _sdot4(w0, xq[j], s0), _sdot4(w1, xq[j + 4], s1)
    return (s0.float() * sc0 + s1.float() * sc1) * xd

  if qt == Q5_K:
    qs_my = _amd_load(rqd[base + 12 + (sub // 2) * 8 + (sub & 1) * 4], 4, stream=False)
    qs_pr = [_lane_xor(qs_my[j], 1) for j in range(4)]
    is_ev = (sub & 1).eq(0)
    qs = [is_ev.where(qs_my[j], qs_pr[j]) for j in range(4)] + [is_ev.where(qs_pr[j], qs_my[j]) for j in range(4)]
    qh_my = rqd[base + 4 + sub].load()
    qh = [_ds_bpermute((b8 + j).cast(dtypes.int32) << 2, qh_my) for j in range(8)]
    h_my = rqd[base + (sub & 3)].load()
    w0, w1, w2, w3 = (_ds_bpermute((b8 + k).cast(dtypes.int32) << 2, h_my) for k in range(4))
    lo, sh_b = sub < 4, _sh((sub & 3) * 8)
    b0, b4v, b8v = (w1 >> sh_b) & 255, (w2 >> sh_b) & 255, (w3 >> sh_b) & 255
    sc_w = lo.where(b0 & 63, (b8v & 15) | ((b0 >> 6) << 4))
    mn_w = lo.where(b4v & 63, (b8v >> 4) | ((b4v >> 6) << 4))
    ds, dm = _half(w0 & 0xffff) * sc_w.float(), _half(w0 >> 16) * mn_w.float()
    sh, sub_u = ((sub & 1) * 4).cast(dtypes.uint32), sub.cast(dtypes.uint32)
    s0 = s1 = z32i
    for j in range(4):
      w_a = ((qs[j] >> sh) & 0x0f0f0f0f) | (((qh[j] >> sub_u) & 0x01010101) << 4)
      w_b = ((qs[j + 4] >> sh) & 0x0f0f0f0f) | (((qh[j + 4] >> sub_u) & 0x01010101) << 4)
      s0, s1 = _sdot4(w_a, xq[j], s0), _sdot4(w_b, xq[j + 4], s1)
    return (s0 + s1).float() * xd * ds - dm * xst

  assert qt == Q8_0
  ws = _ld_ua(rqd[base + 1], 4, stream=False) + _ld_ua(rqd[base + 9], 4, stream=False)
  sc = _half(rqd[base].load())
  s0 = s1 = z32i
  for j in range(4):
    s0, s1 = _sdot4(ws[j], xq[j], s0), _sdot4(ws[j + 4], xq[j + 4], s1)
  return (s0 + s1).float() * xd * sc

@functools.cache
def cdna_sdot4_gemv_dec(out_f:int, in_f:int, qt:int, raw_bytes:int, *, groups:int=1, k_slots:int=1,
                        use_sel:int=0, ndev:int=1, local_experts:int=1, x_share:int=1,
                        dual_swiglu:int=0, limit:float=0.0, emit_q8:int=0) -> UOp:
  # CDNA3 native wave64 v_dot4_i32_i8 (sdot4) decode GEMV with 8-lane cooperative loads, LDS IQ grids, & optional fused Q8_1 output.
  assert qt in CDNA_SDOT4_QUANTS and in_f % 32 == 0 and out_f % groups == 0 and (qt == Q8_0 or in_f % 256 == 0)
  assert (groups == 1 or not use_sel) and (use_sel or k_slots == 1) and k_slots % x_share == 0 and local_experts >= 1
  assert raw_bytes >= (local_experts if use_sel else 1) * out_f * (in_f * QUANT_SIZES[qt] // 256)
  out_g, gc = out_f // groups, in_f // 32
  assert not emit_q8 or (out_g % 32 == 0 and dual_swiglu)
  n_batch = groups if groups > 1 else k_slots
  x_rows = groups if groups > 1 else (k_slots // x_share)
  use_lds_grid = qt in (IQ1_S, IQ2_XXS)

  # MI300X occupancy heuristics (~304 CUs / 8 XCDs): split-K when output WGs < 128 (emit_q8) or row waves < 1536 (target >= 1200).
  if emit_q8:
    # Exact wg_rows = 32 -> 1 Q8_1 group of 32 consecutive output rows per WG (eliminates separate cdna_quant_q8_1 launch!).
    if use_lds_grid:
      if qt == IQ1_S and gc % 32 == 0: lk, rpw, w_rows, waves_k = 16, 2, 4, 2
      elif gc % 32 == 0: lk, rpw, w_rows, waves_k = 32, 2, 8, 1
      elif gc % 16 == 0: lk, rpw, w_rows, waves_k = 16, 1, 8, 1
      else: lk, rpw, w_rows, waves_k = 64, 2, 16, 1
    elif n_batch * (out_g // 32) < 128 and gc % 32 == 0: lk, rpw, w_rows, waves_k = 8, 1, 4, 4
    elif gc % 32 == 0: lk, rpw, w_rows, waves_k = 32, 2, 8, 1
    elif gc % 16 == 0: lk, rpw, w_rows, waves_k = 16, 1, 8, 1
    elif gc % 8 == 0: lk, rpw, w_rows, waves_k = 8, 1, 4, 1
    else: lk, rpw, w_rows, waves_k = 64, 2, 16, 1
    opw = 64 // lk
    assert w_rows * opw * rpw == 32
  else:
    lk = 64
    for cand in (64, 32, 16, 8):
      if gc % cand == 0 and out_g % (64 // cand) == 0:
        lk = cand
        break
    opw = 64 // lk
    k_steps_1 = gc // lk
    want_rpw2 = ((not dual_swiglu) and qt != IQ2_XXS) or qt == IQ1_S
    rpw = 2 if (want_rpw2 and out_g % (opw * 2) == 0 and (n_batch * out_g // (opw * 2)) >= 1024) else 1
    row_waves = n_batch * out_g // (opw * rpw)
    if use_lds_grid:
      w_rows = 4 if out_g % (opw * rpw * 4) == 0 else (2 if out_g % (opw * rpw * 2) == 0 else 1)
      waves_k = 3 if (not dual_swiglu and k_steps_1 >= 9 and k_steps_1 % 3 == 0) else 1
    elif row_waves < 1536 and k_steps_1 > 1:
      wk = 1
      for c_wk in (5, 4, 3, 2):
        if k_steps_1 % c_wk == 0 and row_waves * c_wk >= 1200:
          wk = c_wk
          break
      if wk == 1:
        for c_wk in (4, 3, 2):
          if k_steps_1 % c_wk == 0:
            wk = c_wk
            break
      waves_k = wk
      w_rows = 2 if (waves_k <= 2 and out_g % (opw * rpw * 2) == 0) else 1
    else:
      waves_k = 1
      w_rows = 4 if out_g % (opw * rpw * 4) == 0 else (2 if out_g % (opw * rpw * 2) == 0 else 1)

  wg_rows = w_rows * opw * rpw
  row_blks = out_g // wg_rows
  steps = (gc + waves_k * lk - 1) // (waves_k * lk)
  threads = w_rows * waves_k * 64

  s_i = itertools.count()
  out: UOp|None = None
  out_xq: UOp|None = None
  out_xds: UOp|None = None
  if emit_q8:
    q8_r, q8_g = (k_slots, row_blks) if use_sel else (1, groups * row_blks)
    out_xq = _p(next(s_i), (q8_r, q8_g, 8), dtypes.uint32)
    out_xds = _p(next(s_i), (q8_r, q8_g, 2), dtypes.float32)
  else:
    out_shape = (1, 1, groups, out_g) if groups > 1 else ((1, 1, k_slots, out_g) if use_sel else (1, 1, out_g))
    out = _p(next(s_i), out_shape, dtypes.float32)
  raw0 = _p(next(s_i), (raw_bytes,), dtypes.uint8)
  raw1 = _p(next(s_i), (raw_bytes,), dtypes.uint8) if dual_swiglu else None
  xq_p = _p(next(s_i), (x_rows, gc, 8), dtypes.uint32)
  xds_p = _p(next(s_i), (x_rows, gc, 2), dtypes.float32)
  sel = _p(next(s_i), (k_slots,), dtypes.int32) if use_sel else None
  grid = _p(next(s_i), (_GRID_LEN.get(qt, 1),), dtypes.uint32)

  gid = UOp.range(n_batch * row_blks, 0, AxisType.GLOBAL)
  w_row = UOp.range(w_rows, 1, AxisType.LOCAL)
  wave_k = UOp.range(waves_k, 2, AxisType.LOCAL)
  lane = UOp.range(64, -1, AxisType.WARP)
  tid = (w_row * waves_k + wave_k) * 64 + lane
  b_i, rblk = gid // row_blks, gid % row_blks
  sub_l, which = lane % lk, lane // lk
  row_base = ((rblk * w_rows + w_row) * opw + which) * rpw
  x_tok = b_i if groups > 1 else (b_i // x_share)

  if use_sel:
    assert sel is not None
    e_raw = sel[b_i].load().cast(dtypes.weakint)
    e_loc = (e_raw - UOp.range(ndev, 10, AxisType.DEVICE) * local_experts) if ndev > 1 else e_raw
    in_sh = (e_loc >= 0) & (e_loc < local_experts)
    e_safe = e_loc.maximum(0).minimum(local_experts - 1)
  else:
    in_sh = UOp.const(True, dtypes.bool)
    e_safe = UOp.const(0, dtypes.weakint)

  g_use = _sdot4_grid_lds(grid, qt, tid, threads) if use_lds_grid else grid
  z = UOp.const(0.0, dtypes.float32)
  n_sides = 2 if dual_swiglu else 1
  acc = _reg((rpw, n_sides), 0.0, g_use) if use_lds_grid else _reg((rpw, n_sides), 0.0)
  rq0 = _qraw(raw0, qt)
  rq1 = _qraw(raw1, qt) if raw1 is not None else None
  exp_stride = out_g * in_f * (QUANT_SIZES[qt] // rq0.dtype.itemsize) // 256
  grp_stride = UOp.const(1, dtypes.weakint) if groups > 1 else UOp.const(0, dtypes.weakint)
  wg_g = b_i if groups > 1 else UOp.const(0, dtypes.weakint)
  u_out_g, u_in_f = UOp.const(out_g, dtypes.weakint), UOp.const(in_f, dtypes.weakint)

  s = UOp.range(steps, 5)
  grp_raw = sub_l + (wave_k + s * waves_k) * lk
  valid_g, grp = grp_raw < gc, grp_raw.minimum(gc - 1)
  v0, v1 = _amd_load(xq_p.after(s)[x_tok, grp, 0], 4), _amd_load(xq_p.after(s)[x_tok, grp, 4], 4)
  xq_l = [v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3]]
  xds_v = _amd_load(xds_p.after(s)[x_tok, grp, 0], 2)
  xd, xst = xds_v[0], xds_v[1]

  upds = []
  for r_i in range(rpw):
    base0 = _gemv_base(qt, rq0.dtype.itemsize, row_base + r_i, grp, u_out_g, u_in_f, wg_g, grp_stride)
    if use_sel: base0 = base0 + e_safe * exp_stride
    dv0 = _sdot4_dot_group(rq0, base0, grp % 8, lane, qt, g_use, xq_l, xd, xst, (s,))
    upds.append(acc[r_i, 0].store(acc.after(s)[r_i, 0].load() + (valid_g & in_sh).where(dv0, z)))
    if dual_swiglu:
      assert rq1 is not None
      dv1 = _sdot4_dot_group(rq1, base0, grp % 8, lane, qt, g_use, xq_l, xd, xst, (s,))
      upds.append(acc[r_i, 1].store(acc.after(s)[r_i, 1].load() + (valid_g & in_sh).where(dv1, z)))
  acc_f = acc.after(UOp.group(*upds).end(s))

  if waves_k > 1:
    k_lds = UOp.alloc((w_rows, opw, rpw, n_sides, waves_k), dtypes.float32, addrspace=AddrSpace.LOCAL)
    l_st = [k_lds[w_row, which, r, side, wave_k.valid(sub_l.eq(0))].store(_sdot4_sub_reduce(acc_f[r, side].load(), lane, lk))
            for r in range(rpw) for side in range(n_sides)]
    kr_lds = k_lds.after(UOp.group(*l_st).barrier())
    sums = [[functools.reduce(lambda a, b: a + b, (kr_lds[w_row, which, r, side, wi].load() for wi in range(waves_k)))
             for side in range(n_sides)] for r in range(rpw)]
    ok_wr = wave_k.eq(0) & sub_l.eq(0)
  else:
    sums = [[_sdot4_sub_reduce(acc_f[r, side].load(), lane, lk) for side in range(n_sides)] for r in range(rpw)]
    ok_wr = sub_l.eq(0)
  vals_r = [in_sh.where(_swiglu_f(sums[r][0], sums[r][1], limit) if dual_swiglu else sums[r][0], z) for r in range(rpw)]

  if emit_q8:
    assert out_xq is not None and out_xds is not None
    o_lds = UOp.alloc((32,), dtypes.float32, addrspace=AddrSpace.LOCAL)
    loc_base = (w_row * opw + which) * rpw
    ol_r = o_lds.after(UOp.group(*(o_lds[(loc_base + r).valid(ok_wr)].store(vals_r[r]) for r in range(rpw))).barrier())
    s_l = lane.minimum(7)
    vs = [ol_r[s_l * 4 + j].load() for j in range(4)]
    w0_ok = w_row.eq(0) & wave_k.eq(0)
    or_i, og_i = (b_i, rblk) if use_sel else (UOp.const(0, dtypes.weakint), gid)
    st_final = UOp.group(*_emit_q8_1_stores(vs, out_xq, out_xds, or_i, og_i, s_l, w0_ok & (lane < 8)))
    return st_final.end(lane, wave_k, w_row, gid).sink(arg=KernelInfo(name="cdna_dual_sdot4_q8_dec", opts_to_apply=()))

  assert out is not None
  sts = []
  for r in range(rpw):
    row_o = (row_base + r).valid(ok_wr)
    if groups > 1 or use_sel: sts.append(out[0, 0, b_i, row_o].store(vals_r[r]))
    else: sts.append(out[0, 0, row_o].store(vals_r[r]))
  return UOp.group(*sts).end(lane, wave_k, w_row, gid).sink(
    arg=KernelInfo(name="cdna_dual_sdot4_dec" if dual_swiglu else "cdna_sdot4_dec", opts_to_apply=()))

@functools.cache
def cdna_quant_gemv_dec(out_f:int, in_f:int, qt:int, raw_bytes:int, *, groups:int=1, k_slots:int=1,
                        use_sel:int=0, ndev:int=1, local_experts:int=1, x_share:int=1,
                        dual_swiglu:int=0, limit:float=0.0, x_dt:DType=dtypes.float32) -> UOp:
  # CDNA3 native wave64 quantized decode GEMV (single, grouped, MoE EP, or fused dual-SwiGLU).
  assert in_f % 32 == 0 and out_f % groups == 0
  out_g, group_count = out_f // groups, in_f // 32
  rpw = 2 if (out_g >= 256 and out_g % 2 == 0 and not dual_swiglu) else 1
  row_blks = out_g // rpw
  steps = (group_count + 63) // 64
  n_batch = groups if groups > 1 else k_slots
  x_rows = groups if groups > 1 else (k_slots // x_share)

  slot = [0]
  def _np(shape:tuple[int, ...], dt:DType) -> UOp:
    s = slot[0]
    slot[0] = s + 1
    return _p(s, shape, dt)

  out_shape = (1, 1, groups, out_g) if groups > 1 else ((1, 1, k_slots, out_g) if use_sel else (1, 1, out_g))
  out = _np(out_shape, dtypes.float32)
  raw0 = _np((raw_bytes,), dtypes.uint8)
  raw1 = _np((raw_bytes,), dtypes.uint8) if dual_swiglu else None
  x = _np((x_rows, in_f), x_dt)
  sel = _np((k_slots,), dtypes.int32) if use_sel else None
  grid = _np((_GRID_LEN.get(qt, 1),), dtypes.uint32)

  gid = UOp.range(n_batch * row_blks, 0, AxisType.GLOBAL)
  lane = UOp.range(64, -1, AxisType.WARP)
  b_i, rblk = gid // row_blks, gid % row_blks
  row_base = rblk * rpw
  x_tok = b_i if groups > 1 else (b_i // x_share)

  if use_sel:
    assert sel is not None
    e_raw = sel[b_i].load().cast(dtypes.weakint)
    e_loc = (e_raw - UOp.range(ndev, 10, AxisType.DEVICE) * local_experts) if ndev > 1 else e_raw
    in_sh = (e_loc >= 0) & (e_loc < local_experts)
    e_safe = e_loc.maximum(0).minimum(local_experts - 1)
  else:
    in_sh = UOp.const(True, dtypes.bool)
    e_safe = UOp.const(0, dtypes.weakint)

  ones_h2, z = UOp.const(0x3c003c00, dtypes.uint32), UOp.const(0.0, dtypes.float32)
  c6400, sel_lo, sel_hi = UOp.const(0x64006400, dtypes.uint32), UOp.const(0x05010500, dtypes.uint32), UOp.const(0x05030502, dtypes.uint32)
  n_sides = 2 if dual_swiglu else 1
  acc = _reg((rpw, n_sides), 0.0)
  rq0 = _qraw(raw0, qt)
  rq1 = _qraw(raw1, qt) if raw1 is not None else None
  exp_stride = out_g * in_f * (QUANT_SIZES[qt] // rq0.dtype.itemsize) // 256
  grp_stride = UOp.const(1, dtypes.weakint) if groups > 1 else UOp.const(0, dtypes.weakint)
  wg_g = b_i if groups > 1 else UOp.const(0, dtypes.weakint)
  need_xs = qt in _DOT_U8_QUANTS
  u_out_g, u_in_f = UOp.const(out_g, dtypes.weakint), UOp.const(in_f, dtypes.weakint)

  s = UOp.range(steps, 5)
  grp_raw = lane + s * 64
  valid_g, grp = grp_raw < group_count, grp_raw.minimum(group_count - 1)
  xh_v, xs0_v, xs1_v = _load_x_32(x, x_tok, grp, ones_h2, z, need_xs, deps=(s,))

  wr = UOp.alloc((16,), dtypes.uint32, addrspace=AddrSpace.REG)
  sc_r = UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG)
  d0r = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  d1r = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  r_i = UOp.range(rpw, 26)

  def _dot_side(rq:UOp, side:int, rid:int, fill_rid:int, dep:tuple[UOp, ...]) -> UOp:
    base = _gemv_base(qt, rq.dtype.itemsize, row_base + r_i, grp, u_out_g, u_in_f, wg_g, grp_stride)
    if use_sel: base = base + e_safe * exp_stride
    fill_done = _direct_group_dot_fn(rq, base, grp % 8, qt, grid, wr, sc_r, stream_w=False,
                                     lane=lane % 32, deps=dep, dpp=False, fill_rid=fill_rid)
    wr_r, sc_v = wr.after(fill_done), sc_r.after(fill_done)
    d0i = d0r.after(d0r.after(*dep, fill_done)[0].store(z))
    d1i = d1r.after(d1r.after(*dep, fill_done)[0].store(z))
    if need_xs:
      jd = UOp.range(4, rid)
      w0, w1 = wr_r[jd].load(), wr_r[jd + 4].load()
      d0 = _amd_fdot2(_amd_byte_perm(c6400, w0, sel_hi), xh_v[jd * 2 + 1].load(),
                      _amd_fdot2(_amd_byte_perm(c6400, w0, sel_lo), xh_v[jd * 2].load(), d0i.after(jd)[0].load()))
      d1 = _amd_fdot2(_amd_byte_perm(c6400, w1, sel_hi), xh_v[jd * 2 + 9].load(),
                      _amd_fdot2(_amd_byte_perm(c6400, w1, sel_lo), xh_v[jd * 2 + 8].load(), d1i.after(jd)[0].load()))
      dot_done = UOp.group(d0i[0].store(d0), d1i[0].store(d1)).end(jd)
    else:
      jd = UOp.range(8, rid)
      dot_done = UOp.group(d0i[0].store(_amd_fdot2(wr_r[jd].load(), xh_v[jd].load(), d0i.after(jd)[0].load())),
                           d1i[0].store(_amd_fdot2(wr_r[jd + 8].load(), xh_v[jd + 8].load(), d1i.after(jd)[0].load()))).end(jd)
    dv = (d0i.after(dot_done)[0].load() * sc_v[0].load() + d1i.after(dot_done)[0].load() * sc_v[1].load()
          + sc_v[2].load() * xs0_v + sc_v[3].load() * xs1_v)
    return acc[r_i, side].store(acc.after(*dep)[r_i, side].load() + (valid_g & in_sh).where(dv, z))

  u0 = _dot_side(rq0, 0, 34, 33, (s, r_i))
  if dual_swiglu:
    assert rq1 is not None
    u1 = _dot_side(rq1, 1, 44, 43, (s, r_i, u0))
    loop_done = UOp.group(u0, u1).end(r_i, s)
  else:
    loop_done = u0.end(r_i, s)
  acc_f = acc.after(loop_done)
  lim = UOp.const(limit, dtypes.float32)

  sts = []
  for r in range(rpw):
    g_sum = _w64_reduce(acc_f[r, 0].load(), lane, Ops.ADD)
    if dual_swiglu:
      u_sum = _w64_reduce(acc_f[r, 1].load(), lane, Ops.ADD)
      g_c = g_sum.minimum(lim) if limit > 0.0 else g_sum
      u_c = u_sum.maximum(-lim).minimum(lim) if limit > 0.0 else u_sum
      val = in_sh.where(g_c * (1.0 + _fast_exp2(g_c * -LOG2E)).reciprocal() * u_c, z)
    else:
      val = in_sh.where(g_sum, z)
    row_o = (row_base + r).valid(lane.eq(0))
    if groups > 1 or use_sel: sts.append(out[0, 0, b_i, row_o].store(val))
    else: sts.append(out[0, 0, row_o].store(val))
  return UOp.group(*sts).end(lane, gid).sink(arg=KernelInfo(name="cdna_dual_qgemv_dec" if dual_swiglu else "cdna_qgemv_dec", opts_to_apply=()))

@functools.cache
def cdna_engram_gate(C_hc:int, D:int, T_pad:int, eps:float, x_dt:DType, ekv_dt:DType, gw_dt:DType, round_gw:int) -> UOp:
  assert C_hc == 4 and D % 4 == 0
  n_v4, waves = D // 4, 4
  th = waves * 64
  n_it = (n_v4 + th - 1) // th

  out = _p(0, (1, T_pad, C_hc, D), dtypes.float32)
  x = _p(1, (1, T_pad, C_hc, D), x_dt)
  ekv = _p(2, (1, T_pad, (C_hc + 1) * D), ekv_dt)
  gw = _p(3, (C_hc, D), gw_dt)
  vtok = _v(4, "vtok")

  gid = UOp.range(T_pad * C_hc, 0, AxisType.GLOBAL)
  wave = UOp.range(waves, 1, AxisType.LOCAL)
  lane = UOp.range(64, -1, AxisType.WARP)
  tid = wave * 64 + lane
  c_i, tok = gid % C_hc, gid // C_hc
  ok_tok = tok < vtok

  acc = _reg((3,), 0.0)
  it = UOp.range(n_it, 3)
  i4 = tid + it * th
  ok_d, d0 = i4 < n_v4, i4.minimum(n_v4 - 1) * 4
  s_k = s_x = s_d = UOp.const(0.0, dtypes.float32)
  for j in range(4):
    kv = ekv[0, tok, c_i * D + d0 + j].load().float()
    xv = x[0, tok, c_i, d0 + j].load().float()
    gv_r = gw[c_i, d0 + j].load()
    gv = gv_r.cast(dtypes.half).float() if round_gw else gv_r.float()
    s_k = s_k + ok_d.where(kv * kv, 0.0)
    s_x = s_x + ok_d.where(xv * xv, 0.0)
    s_d = s_d + ok_d.where(kv * gv * xv, 0.0)
  p1 = UOp.group(acc[0].store(acc.after(it)[0].load() + s_k), acc[1].store(acc.after(it)[1].load() + s_x),
                 acc[2].store(acc.after(it)[2].load() + s_d)).end(it)
  lds = UOp.alloc((3, waves), dtypes.float32, addrspace=AddrSpace.LOCAL)
  ws = [_w64_reduce(acc.after(p1)[j].load(), lane, Ops.ADD) for j in range(3)]
  lr = lds.after(UOp.group(*(lds[j, wave.valid(lane.eq(0))].store(ws[j]) for j in range(3))).barrier())
  tot = [lr[j, 0].load() + lr[j, 1].load() + lr[j, 2].load() + lr[j, 3].load() for j in range(3)]
  inv_k = (tot[0] * (1.0 / float(D)) + eps).rsqrt()
  inv_x = (tot[1] * (1.0 / float(D)) + eps).rsqrt()
  sc = tot[2] * inv_k * inv_x * (D ** -0.5)
  sgn = (sc > 0.0).where(1.0, (sc < 0.0).where(-1.0, 0.0))
  sg = (1.0 + _fast_exp2((sgn * sc.abs().maximum(1e-6).sqrt()) * -LOG2E)).reciprocal()

  it2 = UOp.range(n_it, 4)
  i4_2 = tid + it2 * th
  ok_d2, d0_2 = i4_2 < n_v4, i4_2.minimum(n_v4 - 1) * 4
  st = UOp.group(*(out[0, tok, c_i, (d0_2 + j).valid(ok_tok & ok_d2)].store(
    x[0, tok, c_i, d0_2 + j].load().float() + ekv[0, tok, C_hc * D + d0_2 + j].load().float() * sg) for j in range(4))).end(it2)
  return st.end(lane, wave, gid).sink(arg=KernelInfo(name="cdna_engram_gate", opts_to_apply=()))

def _cdna_grid_lds(grid:UOp, qt:int, tid:UOp) -> UOp:
  z32 = UOp.const(0, dtypes.uint32)
  if qt == IQ1_S:
    g_lds, gi = UOp.alloc((4096,), dtypes.uint32, addrspace=AddrSpace.LOCAL), UOp.range(16, 4)
    g1_i = tid + gi * 256
    return g_lds.after(g_lds[g1_i].store(
      _amd_byte_perm(z32, UOp.const(0xbc003c00, dtypes.uint32), grid[g1_i].load() & 0x03030303)).end(gi).barrier())
  if qt == IQ2_XXS:
    g_lds, gi = UOp.alloc((1024,), dtypes.uint32, addrspace=AddrSpace.LOCAL), UOp.range(2, 5)
    g2_i = tid + gi * 256
    g2_sel = (grid[g2_i].load() >> 4) & 0x03030303
    g2_hi = _amd_byte_perm(z32, UOp.const(0x00514e48, dtypes.uint32), g2_sel)
    g2_lo = _amd_byte_perm(z32, UOp.const(0x00604000, dtypes.uint32), g2_sel)
    return g_lds.after(UOp.group(
      g_lds[g2_i * 2].store(_amd_byte_perm(g2_hi, g2_lo, UOp.const(0x05010400, dtypes.uint32))),
      g_lds[g2_i * 2 + 1].store(_amd_byte_perm(g2_hi, g2_lo, UOp.const(0x07030602, dtypes.uint32)))).end(gi).barrier())
  return grid

@functools.cache
def cdna_moe_route(m_tot:int, loc_e:int, max_tiles:int, ndev:int, bm:int) -> UOp:
  assert 1 <= loc_e <= 512
  mt_t, mx_t = UOp.template("m_tot", (1, 1 << 20), dtype=dtypes.weakint), UOp.template("max_tiles", (1, 1 << 20), dtype=dtypes.weakint)
  k = _amd_moe_route_kernel(
    UOp.param(0, dtypes.int32, (mt_t,)), UOp.param(1, dtypes.int32, (mx_t,)), UOp.param(2, dtypes.int32, (mx_t,)),
    UOp.param(3, dtypes.int32, (mx_t,)), _p(4, (2,), dtypes.int32), UOp.param(5, dtypes.int32, (mt_t,)),
    num_experts=UOp.const(loc_e, dtypes.weakint), ndev=UOp.const(ndev, dtypes.weakint), bm=bm, wave64=True)
  return k.specialize(m_tot=m_tot, max_tiles=max_tiles)

@functools.cache
def cdna_moe_gate_up_pf(out_f:int, in_f:int, m_tot:int, max_tiles:int, loc_e:int, qt:int, raw_bytes:int,
                        x_share:int, tm:int, limit:float, x_dt:DType, out_dt:DType) -> UOp:
  # Fused CDNA3 wave64 MoE gate+up MFMA + clamped SwiGLU (works for 1-GPU and 2-GPU EP).
  assert qt in _CDNA_MOE_QUANTS and in_f % 32 == 0 and out_f % 16 == 0 and (out_f * in_f) % 256 == 0
  tn = 2 if out_f >= 128 else 1
  bm, bn = tm * 16, 64 * tn
  bk = 128 if (in_f % 128 == 0 and tm <= 2) else (64 if in_f % 64 == 0 else 32)
  n_kb, n_sub, bk4, n_blks = in_f // bk, bk // 32, bk // 4, (out_f + bn - 1) // bn
  n_a4, la_n = bm * bk4, (bm * bk4 + 255) // 256
  x_rows = m_tot // x_share

  out = _p(0, (m_tot, out_f), out_dt)
  raw0 = _p(1, (raw_bytes,), dtypes.uint8)
  raw1 = _p(2, (raw_bytes,), dtypes.uint8)
  x = _p(3, (x_rows, in_f), x_dt)
  grid = _p(4, (_GRID_LEN.get(qt, 1),), dtypes.uint32)
  tok_idx = _p(5, (m_tot,), dtypes.int32)
  tile_exp = _p(6, (max_tiles,), dtypes.int32)
  tile_off = _p(7, (max_tiles,), dtypes.int32)
  tile_cnt = _p(8, (max_tiles,), dtypes.int32)
  total_tiles = _p(9, (2,), dtypes.int32)

  gid, wave, lane = UOp.range(max_tiles * n_blks, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tid, col, lg, tile_id, nb = wave * 64 + lane, lane % 16, lane // 16, gid // n_blks, gid % n_blks
  early = _nat("({{ if (!({0})) return; 0; }})", dtypes.int32, tile_id.cast(dtypes.int32) < total_tiles[0].load(), inline=False)
  raw0, raw1, x, grid, tok_idx, out, tile_exp, tile_off, tile_cnt = (
    u.after(early) for u in (raw0, raw1, x, grid, tok_idx, out, tile_exp, tile_off, tile_cnt))
  exp_i = tile_exp[tile_id].load().cast(dtypes.weakint).maximum(0).minimum(loc_e - 1)
  t_off, t_cnt = tile_off[tile_id].load().cast(dtypes.weakint), tile_cnt[tile_id].load().cast(dtypes.weakint)
  max_t = m_tot - 1
  idx_lds = UOp.alloc((bm,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  tok_in_tile = tok_idx[(t_off + tid).maximum(0).minimum(max_t)].load()
  idx_r = idx_lds.after(idx_lds[tid.valid(tid < bm)].store((tid < t_cnt).where(tok_in_tile, UOp.const(0, dtypes.int32))).barrier())
  g_use = _cdna_grid_lds(grid, qt, tid)

  a_lds = UOp.alloc((bm, bk4 + 1, 4), dtypes.half, addrspace=AddrSpace.LOCAL)
  acc_g, acc_u = _reg((tm, tn, 4), 0.0, idx_r, g_use), _reg((tm, tn, 4), 0.0, idx_r, g_use)
  u_inf = UOp.const(in_f, dtypes.weakint)
  e_stride = out_f * in_f * (QUANT_SIZES[qt] // _qraw(raw0, qt).dtype.itemsize) // 256
  e_off = exp_i.cast(dtypes.int64) * e_stride
  z_h = UOp.const(0.0, dtypes.half)

  kb, la = UOp.range(n_kb, 10), UOp.range(la_n, 11)
  lidx = tid + la * 256
  ok_a = lidx < n_a4
  lidx_s = lidx.minimum(n_a4 - 1)
  ar, ad4 = lidx_s // bk4, lidx_s % bk4
  ti_r = idx_r[ar].load().cast(dtypes.weakint).maximum(0).minimum(max_t)
  xr = (ti_r // x_share).minimum(x_rows - 1)
  xv = [x[xr, kb * bk + ad4 * 4 + j].load() for j in range(4)]
  a_r = a_lds.after(UOp.group(*(a_lds.after(kb)[ar.valid(ok_a), ad4, j].store(
    (ok_a & (ar < t_cnt)).where(xv[j].cast(dtypes.half), z_h)) for j in range(4))).end(la).barrier())

  sub, nj, ti = UOp.range(n_sub, 12), UOp.range(tn, 13), UOp.range(tm, 14)
  gn = (nb * bn + (wave * tn + nj) * 16 + col).minimum(out_f - 1)
  g0, g1 = _cdna_dequant_sub32(qt, raw0, e_off, gn, kb * n_sub + sub, u_inf, lg, g_use)
  u0, u1 = _cdna_dequant_sub32(qt, raw1, e_off, gn, kb * n_sub + sub, u_inf, lg, g_use)
  a0 = UOp.stack(*(a_r[ti * 16 + col, sub * 8 + lg, j].load() for j in range(4)))
  a1 = UOp.stack(*(a_r[ti * 16 + col, sub * 8 + 4 + lg, j].load() for j in range(4)))
  loop_done = UOp.group(
    acc_g[ti, nj].store(UOp.wmma(a1, g1, UOp.wmma(a0, g0, acc_g.after(kb, sub, nj, ti)[ti, nj], *MFMA_ARG), *MFMA_ARG)),
    acc_u[ti, nj].store(UOp.wmma(a1, u1, UOp.wmma(a0, u0, acc_u.after(kb, sub, nj, ti)[ti, nj], *MFMA_ARG), *MFMA_ARG)),
  ).end(ti, nj, sub).barrier().end(kb)
  ag_f, au_f = acc_g.after(loop_done), acc_u.after(loop_done)

  lim = UOp.const(limit, dtypes.float32)
  ti_o, nj_o = UOp.range(tm, 15), UOp.range(tn, 16)
  gn_o = nb * bn + (wave * tn + nj_o) * 16 + col
  sts = []
  for r in range(4):
    gv, uv = ag_f[ti_o, nj_o, r].load(), au_f[ti_o, nj_o, r].load()
    if limit > 0.0: gv, uv = gv.minimum(lim), uv.maximum(-lim).minimum(lim)
    val = (gv * (1.0 + _fast_exp2(gv * -LOG2E)).reciprocal() * uv).cast(out_dt)
    row_i = ti_o * 16 + lg * 4 + r
    t_dst = idx_r[row_i].load().cast(dtypes.weakint).maximum(0).minimum(max_t)
    sts.append(out[t_dst.valid(row_i < t_cnt), gn_o.minimum(out_f - 1).valid(gn_o < out_f)].store(val))
  return UOp.group(*sts).end(nj_o, ti_o, lane, wave, gid).sink(arg=KernelInfo(name="cdna_moe_gate_up_pf", opts_to_apply=()))

@functools.cache
def cdna_moe_down_pf(out_f:int, in_f:int, m_tot:int, max_tiles:int, loc_e:int, qt:int, raw_bytes:int,
                     tm:int, x_dt:DType, out_dt:DType) -> UOp:
  # CDNA3 wave64 MoE down MFMA reading FP16/FP32 x_mid (works for 1-GPU and 2-GPU EP).
  assert qt in _CDNA_MOE_QUANTS and in_f % 32 == 0 and out_f % 16 == 0 and (out_f * in_f) % 256 == 0
  tn = 4 if out_f >= 256 else (2 if out_f >= 128 else 1)
  bm, bn = tm * 16, 64 * tn
  bk = 128 if (in_f % 128 == 0 and tm <= 2) else (64 if in_f % 64 == 0 else 32)
  n_kb, n_sub, bk4, n_blks = in_f // bk, bk // 32, bk // 4, (out_f + bn - 1) // bn
  n_a4, la_n = bm * bk4, (bm * bk4 + 255) // 256

  out = _p(0, (m_tot, out_f), out_dt)
  raw = _p(1, (raw_bytes,), dtypes.uint8)
  x = _p(2, (m_tot, in_f), x_dt)
  grid = _p(3, (_GRID_LEN.get(qt, 1),), dtypes.uint32)
  tok_idx = _p(4, (m_tot,), dtypes.int32)
  tile_exp = _p(5, (max_tiles,), dtypes.int32)
  tile_off = _p(6, (max_tiles,), dtypes.int32)
  tile_cnt = _p(7, (max_tiles,), dtypes.int32)
  total_tiles = _p(8, (2,), dtypes.int32)

  gid, wave, lane = UOp.range(max_tiles * n_blks, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tid, col, lg, tile_id, nb = wave * 64 + lane, lane % 16, lane // 16, gid // n_blks, gid % n_blks
  early = _nat("({{ if (!({0})) return; 0; }})", dtypes.int32, tile_id.cast(dtypes.int32) < total_tiles[0].load(), inline=False)
  raw, x, grid, tok_idx, out, tile_exp, tile_off, tile_cnt = (
    u.after(early) for u in (raw, x, grid, tok_idx, out, tile_exp, tile_off, tile_cnt))
  exp_i = tile_exp[tile_id].load().cast(dtypes.weakint).maximum(0).minimum(loc_e - 1)
  t_off, t_cnt = tile_off[tile_id].load().cast(dtypes.weakint), tile_cnt[tile_id].load().cast(dtypes.weakint)
  max_t = m_tot - 1
  idx_lds = UOp.alloc((bm,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  tok_in_tile = tok_idx[(t_off + tid).maximum(0).minimum(max_t)].load()
  idx_r = idx_lds.after(idx_lds[tid.valid(tid < bm)].store((tid < t_cnt).where(tok_in_tile, UOp.const(0, dtypes.int32))).barrier())
  g_use = _cdna_grid_lds(grid, qt, tid)

  a_lds = UOp.alloc((bm, bk4 + 1, 4), dtypes.half, addrspace=AddrSpace.LOCAL)
  acc = _reg((tm, tn, 4), 0.0, idx_r, g_use)
  u_inf = UOp.const(in_f, dtypes.weakint)
  e_stride = out_f * in_f * (QUANT_SIZES[qt] // _qraw(raw, qt).dtype.itemsize) // 256
  e_off = exp_i.cast(dtypes.int64) * e_stride
  z_h = UOp.const(0.0, dtypes.half)

  kb, la = UOp.range(n_kb, 10), UOp.range(la_n, 11)
  lidx = tid + la * 256
  ok_a = lidx < n_a4
  lidx_s = lidx.minimum(n_a4 - 1)
  ar, ad4 = lidx_s // bk4, lidx_s % bk4
  ti_r = idx_r[ar].load().cast(dtypes.weakint).maximum(0).minimum(max_t)
  xv = _amd_load(x[ti_r, kb * bk + ad4 * 4], 4)
  a_r = a_lds.after(UOp.group(*(a_lds.after(kb)[ar.valid(ok_a), ad4, j].store(
    (ok_a & (ar < t_cnt)).where(xv[j].cast(dtypes.half), z_h)) for j in range(4))).end(la).barrier())

  sub, nj, ti = UOp.range(n_sub, 12), UOp.range(tn, 13), UOp.range(tm, 14)
  gn = (nb * bn + (wave * tn + nj) * 16 + col).minimum(out_f - 1)
  b0, b1 = _cdna_dequant_sub32(qt, raw, e_off, gn, kb * n_sub + sub, u_inf, lg, g_use)
  a0 = UOp.stack(*(a_r[ti * 16 + col, sub * 8 + lg, j].load() for j in range(4)))
  a1 = UOp.stack(*(a_r[ti * 16 + col, sub * 8 + 4 + lg, j].load() for j in range(4)))
  af = acc.after(acc[ti, nj].store(
    UOp.wmma(a1, b1, UOp.wmma(a0, b0, acc.after(kb, sub, nj, ti)[ti, nj], *MFMA_ARG), *MFMA_ARG)).end(ti, nj, sub).barrier().end(kb))

  ti_o, nj_o = UOp.range(tm, 15), UOp.range(tn, 16)
  gn_o = nb * bn + (wave * tn + nj_o) * 16 + col
  sts = []
  for r in range(4):
    row_i = ti_o * 16 + lg * 4 + r
    t_dst = idx_r[row_i].load().cast(dtypes.weakint).maximum(0).minimum(max_t)
    sts.append(out[t_dst.valid(row_i < t_cnt), gn_o.minimum(out_f - 1).valid(gn_o < out_f)].store(af[ti_o, nj_o, r].load().cast(out_dt)))
  return UOp.group(*sts).end(nj_o, ti_o, lane, wave, gid).sink(arg=KernelInfo(name="cdna_moe_down_pf", opts_to_apply=()))

@functools.cache
def cdna_moe_prob_sum(D:int, K:int, T_pad:int, ndev:int, loc_e:int, xd_dt:DType, prob_dt:DType, out_dt:DType) -> UOp:
  # Local EP weighted sum over K experts before 2-GPU allreduce (masks non-local experts to 0.0 -> immune to uninit/NaN).
  assert D % 4 == 0
  n_v4 = D // 4
  n_g = (n_v4 + 63) // 64
  out = _p(0, (1, T_pad, 1, D), out_dt)
  xd = _p(1, (1, T_pad, K, D), xd_dt)
  sel = _p(2, (1, T_pad, K), dtypes.int32)
  probs = _p(3, (1, T_pad, K), prob_dt)
  vtok = _v(4, "vtok")

  tok = UOp.range(T_pad, 0, AxisType.GLOBAL)
  bg = UOp.range(n_g, 1, AxisType.GLOBAL)
  lane = UOp.range(64, -1, AxisType.WARP)
  dev_off = UOp.range(ndev, 10, AxisType.DEVICE) * loc_e
  i4 = bg * 64 + lane
  ok_tok, ok_d = tok < vtok, i4 < n_v4
  d0 = i4.minimum(n_v4 - 1) * 4

  z = UOp.const(0.0, dtypes.float32)
  in_sh, pr_v = [], []
  for k in range(K):
    e_loc = sel[0, tok, k].load().cast(dtypes.weakint) - dev_off
    in_sh.append((e_loc >= 0) & (e_loc < loc_e))
    pr_v.append(probs[0, tok, k].load().float())
  sts = []
  for j in range(4):
    s = z
    for k in range(K):
      use = ok_tok & in_sh[k] & pr_v[k].ne(0.0)
      s = s + use.where(xd[0, tok, k, d0 + j].load().float() * pr_v[k], z)
    sts.append(out[0, tok, 0, (d0 + j).valid(ok_d)].store(s.cast(out_dt)))
  return UOp.group(*sts).end(lane, bg, tok).sink(arg=KernelInfo(name="cdna_moe_prob_sum", opts_to_apply=()))

@functools.cache
def cdna_cand_scatter(T_pad:int, N_p:int, bs:int, tkb:int) -> UOp:
  # Wave64 tiled LDS block-to-pool bool scatter for DeepSeek-V4.1 candidate masks (0 atomics, any nb incl. 1M ctx).
  nb = (N_p + bs - 1) // bs
  TB = min(nb, 32768)
  n_bt = (nb + TB - 1) // TB
  tile_p = min(N_p, TB * bs)
  out = _p(0, (1, 1, T_pad, N_p), dtypes.bool)
  cb = _p(1, (1, 1, T_pad, tkb), dtypes.int32)
  vtok = _v(2, "vtok")

  tok = UOp.range(T_pad, 0, AxisType.GLOBAL)
  wave = UOp.range(4, 1, AxisType.LOCAL)
  lane = UOp.range(64, -1, AxisType.WARP)
  tid, ok_tok = wave * 64 + lane, tok < vtok
  b_lds = UOp.alloc((TB,), dtypes.uint8, addrspace=AddrSpace.LOCAL)

  bt = UOp.range(n_bt, 6)
  b0, p0 = bt * TB, bt * (TB * bs)

  c_it = UOp.range((TB + 255) // 256, 3)
  ci = tid + c_it * 256
  c_done = b_lds.after(bt)[ci.minimum(TB - 1).valid(ci < TB)].store(UOp.const(0, dtypes.uint8)).end(c_it).barrier()

  s_it = UOp.range((tkb + 255) // 256, 4)
  si = tid + s_it * 256
  ok_s = ok_tok & (si < tkb)
  bi_raw = cb[0, 0, tok, si.minimum(tkb - 1)].load().cast(dtypes.weakint)
  bi = bi_raw - b0
  ok_b = ok_s & (bi_raw >= b0) & (bi_raw < nb) & (bi < TB)
  s_done = b_lds.after(c_done)[bi.maximum(0).minimum(TB - 1).valid(ok_b)].store(UOp.const(1, dtypes.uint8)).end(s_it).barrier()

  br = b_lds.after(s_done)
  p_it = UOp.range((tile_p + 255) // 256, 5)
  pi = tid + p_it * 256
  gp = p0 + pi
  ok_p = (pi < tile_p) & (gp < N_p)
  val = ok_tok & br[(pi // bs).minimum(TB - 1)].load().ne(0)
  st = out[0, 0, tok, gp.minimum(N_p - 1).valid(ok_p)].store(val).end(p_it)
  if n_bt > 1: st = st.barrier()
  return st.end(bt, lane, wave, tok).sink(arg=KernelInfo(name="cdna_cand_scatter", opts_to_apply=()))
