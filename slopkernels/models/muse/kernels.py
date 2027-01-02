from __future__ import annotations
import functools
from tinygrad import UOp
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.uop.ops import AxisType, KernelInfo
from slopkernels.models.kernels import _block_sum, _p, _v, _vtok
from slopkernels.src.amd import WARP_SIZE, _amd_load, _reg, _unbind, warp_reduce

@functools.cache
def qk_norm_rope_kv(H:int, H_kv:int, D_h:int, T_pad:int, N_phys:int, F_len:int, *,
                    use_rope:bool, ring:bool, eps:float, q_dt:DType, k_dt:DType, v_dt:DType, wq_dt:DType, wk_dt:DType,
                    q_pad:int=0) -> UOp:
  assert D_h % 64 == 0, f"qk_norm_rope_kv requires head_dim % 64 == 0, got {D_h}"
  q_out_t = q_pad or T_pad
  assert q_out_t >= T_pad
  q_f16, cache_kv = _p(0, (1, H, q_out_t, D_h), dtypes.half), _p(1, (2, 1, H_kv, N_phys, D_h), dtypes.half)
  q_in, k_in, v_in = _p(2, (1, T_pad, H * D_h), q_dt), _p(3, (1, T_pad, H_kv * D_h), k_dt), _p(4, (1, T_pad, H_kv * D_h), v_dt)
  w_q, w_k, freqs = _p(5, (D_h,), wq_dt), _p(6, (D_h,), wk_dt), _p(7, (F_len, D_h), dtypes.float32)
  sp, pairs, half_d = _unbind(_v(8, "start_pos")), D_h // 64, D_h // 2
  vtok = _vtok(T_pad, 9)
  tok, ha = UOp.range(q_out_t if q_pad > T_pad else vtok, 0, AxisType.GLOBAL), UOp.range(H + H_kv, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_v, tok_s = (tok < vtok) if q_pad > T_pad else UOp.const(True, dtypes.bool), tok.minimum(T_pad - 1) if q_pad > T_pad else tok
  is_q, h_q, kh = ha < H, ha.minimum(H - 1), (ha - H).maximum(0).minimum(H_kv - 1)
  pos = sp + tok_s
  p_reg, ss = UOp.alloc((pairs, 2), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0)
  p1 = UOp.range(pairs, 2)
  pair1 = p1 * 32 + lane
  d_ev1, d_od1 = pair1 * 2, pair1 * 2 + 1
  z0 = UOp.const(0.0, dtypes.float32)
  ev1 = is_v.where(is_q.where(q_in[0, tok_s, h_q * D_h + d_ev1].load().float(), k_in[0, tok_s, kh * D_h + d_ev1].load().float()), z0)
  od1 = is_v.where(is_q.where(q_in[0, tok_s, h_q * D_h + d_od1].load().float(), k_in[0, tok_s, kh * D_h + d_od1].load().float()), z0)
  ld = UOp.group(p_reg[p1, 0].store(ev1), p_reg[p1, 1].store(od1),
                 ss[0].store(ss.after(p1)[0].load() + ev1 * ev1 + od1 * od1)).end(p1)
  inv = (warp_reduce(ss.after(ld)[0].load(), full_wave=True, dpp=True) * UOp.const(1.0 / D_h, dtypes.float32) +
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
  kv_slot, is_kv = (pos % N_phys) if ring else pos.minimum(N_phys - 1), is_q.logical_not() & is_v
  st = UOp.group(
    q_f16[0, h_q.valid(is_q), tok, d_ev2].store(is_v.where(e_f, z0).cast(dtypes.half)),
    q_f16[0, h_q.valid(is_q), tok, d_od2].store(is_v.where(o_f, z0).cast(dtypes.half)),
    cache_kv[0, 0, kh.valid(is_kv), kv_slot, d_ev2].store(e_f.cast(dtypes.half)),
    cache_kv[0, 0, kh.valid(is_kv), kv_slot, d_od2].store(o_f.cast(dtypes.half)),
    cache_kv[1, 0, kh.valid(is_kv), kv_slot, d_ev2].store(v_in[0, tok_s, kh * D_h + d_ev2].load().cast(dtypes.half)),
    cache_kv[1, 0, kh.valid(is_kv), kv_slot, d_od2].store(v_in[0, tok_s, kh * D_h + d_od2].load().cast(dtypes.half))).end(p2)
  return st.end(lane, ha, tok).sink(arg=KernelInfo(name="muse_qk_norm_rope_kv", opts_to_apply=()))

@functools.cache
def post_res_norm(dim:int, T_pad:int, *, post_eps:float, next_eps:float, last_only:bool, sub_dt:DType, wp_dt:DType, wn_dt:DType, h_dt:DType) -> UOp:
  assert dim % 4 == 0, f"post_res_norm requires dim % 4 == 0, got {dim}"
  s0 = 1 if last_only else 2
  x_out = None if last_only else _p(0, (1, T_pad, dim), dtypes.float32)
  h_out = _p(0 if last_only else 1, (1, 1 if last_only else T_pad, dim), h_dt)
  x_in, sub_out = _p(s0, (1, T_pad, dim), dtypes.float32), _p(s0 + 1, (1, T_pad, dim), sub_dt)
  w_post, w_next = _p(s0 + 2, (dim,), wp_dt), _p(s0 + 3, (dim,), wn_dt)
  vtok = _vtok(T_pad, s0 + 4)
  if last_only: tok_r, tok, h_row = UOp.range(1, 0, AxisType.GLOBAL), vtok - 1, UOp.const(0, dtypes.weakint)
  else: tok_r = tok = h_row = UOp.range(vtok, 0, AxisType.GLOBAL)
  n4 = dim // 4
  waves = min(16, max(1, (n4 + 31) // 32))
  threads, steps = waves * 32, (n4 + waves * 32 - 1) // (waves * 32)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, z, inv_dim = wave * 32 + lane, UOp.const(0.0, dtypes.float32), UOp.const(1.0 / dim, dtypes.float32)
  buf = UOp.alloc((steps, 4), dtypes.float32, addrspace=AddrSpace.REG)
  lds1, lds2 = (UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) for _ in range(2)) if waves > 1 else (None, None)

  ss1, s1 = _reg((1,), 0.0), UOp.range(steps, 2)
  i1 = tid + s1 * threads
  ok1, d1 = i1 < n4, i1.minimum(n4 - 1) * 4
  sv1 = _amd_load(sub_out[0, tok, d1], 4)
  svf = [sv1[j].float() for j in range(4)]
  p1 = UOp.group(*(buf[s1, j].store(svf[j]) for j in range(4)),
                 ss1[0].store(ss1.after(s1)[0].load() + ok1.where(
                   svf[0]*svf[0] + svf[1]*svf[1] + svf[2]*svf[2] + svf[3]*svf[3], z))).end(s1)
  tot1, dep1 = _block_sum(ss1.after(p1)[0].load(), wave, lane, waves, lds1, 3, p1)
  inv_post = (tot1 * inv_dim + UOp.const(post_eps, dtypes.float32)).rsqrt()

  buf1, ss2, s2 = buf.after(*dep1), _reg((1,), 0.0, *dep1), UOp.range(steps, 4)
  i2 = tid + s2 * threads
  ok2, d2 = i2 < n4, i2.minimum(n4 - 1) * 4
  xv2, wp2 = _amd_load(x_in[0, tok, d2], 4), _amd_load(w_post[d2], 4)
  xn = [xv2[j].float() + buf1[s2, j].load() * inv_post * wp2[j].float() for j in range(4)]
  p2_ops = [*(buf[s2, j].store(xn[j]) for j in range(4)),
            ss2[0].store(ss2.after(s2)[0].load() + ok2.where(
              xn[0]*xn[0] + xn[1]*xn[1] + xn[2]*xn[2] + xn[3]*xn[3], z))]
  if x_out is not None: p2_ops = [*(x_out[0, tok, (d2 + j).valid(ok2)].store(xn[j]) for j in range(4)), *p2_ops]
  p2 = UOp.group(*p2_ops).end(s2)
  tot2, dep2 = _block_sum(ss2.after(p2)[0].load(), wave, lane, waves, lds2, 5, p2)
  inv_next = (tot2 * inv_dim + UOp.const(next_eps, dtypes.float32)).rsqrt()

  buf2, s3 = buf.after(*dep2), UOp.range(steps, 6)
  i3 = tid + s3 * threads
  ok3, d3 = i3 < n4, i3.minimum(n4 - 1) * 4
  wn3 = _amd_load(w_next[d3], 4)
  p3 = UOp.group(*(h_out[0, h_row, (d3 + j).valid(ok3)].store(
    (buf2[s3, j].load() * inv_next * wn3[j].float()).cast(h_dt)) for j in range(4))).end(s3)
  return (p3 if last_only else UOp.group(p2, p3)).end(lane, wave, tok_r).sink(arg=KernelInfo(name="muse_post_res_norm", opts_to_apply=()))
