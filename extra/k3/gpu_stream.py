# GPU-driven MoE routing, LFU cache management, and direct NVMe P2P DMA submission.
# Replaces host.py's per-layer CPU round-trip + host_wait during decode:
#   1. 1-wave GPU kernel `gpu_plan` routes replicated scores, picks exact LFU victims,
#      writes NVMe SQEs directly into ops_nvme.py's GPU-mapped queues, rings sq_db directly, and fills part1/part2.
#   2. part1 GEMV + shared expert run overlapped with NVMe P2P DMA.
#   3. GPU polls CQ + rings cq_db directly (early-exits when 0 misses), memory_barrier invalidates GL2,
#      and part2 GEMV merges misses into y1 (early-exits when umap2[0] == 0). Zero MEC COND_EXEC or COPY_DATA!
from __future__ import annotations
import functools
from dataclasses import replace
from typing import cast
import numpy as np
from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.device import Buffer, MultiBuffer
from tinygrad.dtype import AddrSpace, DType
from tinygrad.helpers import ceildiv
from tinygrad.runtime.ops_nvme import NVMEDevice
from tinygrad.uop.ops import AxisType, KernelInfo, Ops
from extra.k3.store import STRIPE, part_off

ROUTE_CAP = 64
PF_INFLIGHT_CAP = 32
NV_STRIDE = 6  # per-drive state words: [tail, phase, wait_slot, wait_phase, has_miss, n_sqes]

def _mb_uop(bufs:list[Buffer], dtype:DType, devs:tuple[str, ...]) -> UOp:
  if len(devs) == 1: return UOp.from_buffer(bufs[0].ensure_allocated(), dtype, devs[0])
  mb = MultiBuffer.__new__(MultiBuffer)
  mb.bufs = [b.ensure_allocated() for b in bufs]
  return UOp.from_buffer(mb, dtype, devs)

def _copyin(b:Buffer, arr:np.ndarray):
  raw = np.ascontiguousarray(arr).view(np.uint8)
  b.ensure_allocated().copy_from(Buffer("NPY", raw.nbytes, opaque=memoryview(raw)))

def _replicated_tensor(arr:np.ndarray, devs:tuple[str, ...], dtype:DType) -> Tensor:
  nbytes = arr.size * dtype.itemsize
  buf:Buffer|MultiBuffer = MultiBuffer(devs, nbytes) if len(devs) > 1 else Buffer(devs[0], nbytes)
  for b in (buf.bufs if isinstance(buf, MultiBuffer) else [buf]): _copyin(b, arr)
  return Tensor(UOp.from_buffer(buf, dtype))

def _upload(t:Tensor, arr:np.ndarray):
  buf = t.uop.base.buffer
  for b in (buf.bufs if isinstance(buf, MultiBuffer) else [buf]): _copyin(b, arr)

def _download(t:Tensor, arr:np.ndarray):
  buf = t.uop.base.buffer
  b0 = buf.bufs[0] if isinstance(buf, MultiBuffer) else buf
  arr[:] = np.frombuffer(b0.ensure_allocated().as_memoryview(), dtype=arr.dtype)

def _fmt_c(code:str) -> str:
  # Escape all C braces for cstyle.py's .format(), then unescape @N@ placeholders -> {N}.
  import re
  return re.sub(r"@(\w+)@", r"{\1}", code.replace("{", "{{").replace("}", "}}"))

def _plan_nw(E:int, T:int, is_amd:bool) -> int:
  return min(T, 8) if (is_amd and E <= 1024) else 1

def _lds_layout(E:int, K:int, T:int, SLOTS:int, nw:int, is_amd:bool=True, ND:int=0, max_sqes:int=256) -> tuple[int, str]:
  N, E4, N4, pin_w = K * T, ceildiv(E, 4), ceildiv(K * T, 4), ceildiv(max(SLOTS, 1), 32)
  use_reg_route = is_amd and E <= 1024
  offs, cur = {}, 0
  items = [("key", 1 if use_reg_route else E), ("bias", E if use_reg_route else 1), ("slot_pb", E), ("pos", E), ("pin_bits", pin_w),
           ("red_v", 8), ("red_i", 8), ("tj", N), ("tw", N), ("tneed", N4), ("tc", T), ("need", E4),
           ("skip", N), ("sc", T), ("eu", E), ("rmin", E), ("upos", N * T), ("unch", N), ("plive", N4 * 2),
           ("sel", nw * K), ("sv", nw * K), ("cand", nw * 3 * ROUTE_CAP), ("usel", N), ("urank", N), ("ucode", N), ("usl", N), ("hit", N4),
           ("miss_u", N), ("miss_codes", N), ("miss_slots", N), ("meta", 8), ("bal", 8), ("nvl", max(ND, 1) * NV_STRIDE)]
  if ND > 0: items += [("sq_meta", max_sqes * 7)]
  for name, sz in items:
    offs[name], cur = cur, cur + sz
  sq_decls = f"unsigned int *sh_sq_meta = (unsigned int *)(lds + {offs['sq_meta']});" if ND > 0 else ""
  decls = f"""
    float *sh_key = (float *)(lds + {offs['key']});
    float *sh_bias = (float *)(lds + {offs['bias']});
    int *sh_slot_pb = (int *)(lds + {offs['slot_pb']});
    int *sh_pos = (int *)(lds + {offs['pos']});
    unsigned int *sh_pin_bits = (unsigned int *)(lds + {offs['pin_bits']});
    float *sh_red_v = (float *)(lds + {offs['red_v']});
    int *sh_red_i = (int *)(lds + {offs['red_i']});
    int *sh_tj = (int *)(lds + {offs['tj']});
    float *sh_tw = (float *)(lds + {offs['tw']});
    unsigned char *sh_tneed = (unsigned char *)(lds + {offs['tneed']});
    int *sh_tc = (int *)(lds + {offs['tc']});
    unsigned char *sh_need = (unsigned char *)(lds + {offs['need']});
    int *sh_skip = (int *)(lds + {offs['skip']});
    int *sh_sc = (int *)(lds + {offs['sc']});
    int *sh_eu = (int *)(lds + {offs['eu']});
    int *sh_rmin = (int *)(lds + {offs['rmin']});
    int *sh_upos = (int *)(lds + {offs['upos']});
    int *sh_unch = (int *)(lds + {offs['unch']});
    unsigned char *sh_plive1 = (unsigned char *)(lds + {offs['plive']});
    unsigned char *sh_plive2 = (unsigned char *)(lds + {offs['plive'] + N4});
    int *sel = (int *)(lds + {offs['sel']});
    float *sv = (float *)(lds + {offs['sv']});
    float *sh_cand = (float *)(lds + {offs['cand']});
    int *usel = (int *)(lds + {offs['usel']});
    int *urank = (int *)(lds + {offs['urank']});
    int *ucode = (int *)(lds + {offs['ucode']});
    int *sh_usl = (int *)(lds + {offs['usl']});
    unsigned char *hit = (unsigned char *)(lds + {offs['hit']});
    int *miss_u = (int *)(lds + {offs['miss_u']});
    int *sh_miss_codes = (int *)(lds + {offs['miss_codes']});
    int *sh_miss_slots = (int *)(lds + {offs['miss_slots']});
    int *sh_m = (int *)(lds + {offs['meta']});
    unsigned int *sh_bal = (unsigned int *)(lds + {offs['bal']});
    unsigned int *sh_nvl = (unsigned int *)(lds + {offs['nvl']});
    {sq_decls}
  """
  return cur, decls

def _lds_atomic(op:str, ptr:str, v:str, is_amd:bool) -> str:
  if is_amd: return f"__hip_atomic_fetch_{op}({ptr}, {v}, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);"
  return {"min": f"if ({v} < *({ptr})) *({ptr}) = {v};", "or": f"*({ptr}) |= {v};", "add": f"*({ptr}) += {v};"}[op]

def _compact(n:str, cond:str, emit:str, total:str, is_amd:bool) -> str:
  if not is_amd: return f"{{ int _base = 0; for (int i = 0; i < {n}; i++) {{ if ({cond}) {{ int rk = _base++; {emit} }} }} {total} = _base; }}"
  return f"""{{
      int _base = 0;
      for (int _i0 = 0; _i0 < {n}; _i0 += 256) {{
        int i = _i0 + tid;
        int _f = (i < {n}) && ({cond});
        unsigned int _m = __builtin_amdgcn_ballot_w32(_f);
        if (lane == 0) sh_bal[wid] = _m;
        __builtin_amdgcn_s_barrier();
        int rk = _base, _tot = 0;
        for (int _w = 0; _w < 8; _w++) {{ int _c = __builtin_popcount(sh_bal[_w]); if (_w < wid) rk += _c; _tot += _c; }}
        rk += __builtin_popcount(_m & ((1u << lane) - 1u));
        if (_f) {{ {emit} }}
        __builtin_amdgcn_s_barrier();
        _base += _tot;
      }}
      {total} = _base;
    }}"""

def _wave_argmax(v:str, i:str) -> str:
  return "".join(f"""{{
    float _ov = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {v}), {0x1f | (off << 10)}));
    int _oi = __builtin_amdgcn_ds_swizzle({i}, {0x1f | (off << 10)});
    if (_ov > {v} || (_ov == {v} && _oi < {i})) {{ {v} = _ov; {i} = _oi; }}
  }}""" for off in (16, 8, 4, 2, 1))

def _wave_argmax_s(v:str, i:str, s:str) -> str:
  return "".join(f"""{{
    float _ov = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {v}), {0x1f | (off << 10)}));
    int _oi = __builtin_amdgcn_ds_swizzle({i}, {0x1f | (off << 10)});
    float _os = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {s}), {0x1f | (off << 10)}));
    if (_ov > {v} || (_ov == {v} && _oi < {i})) {{ {v} = _ov; {i} = _oi; {s} = _os; }}
  }}""" for off in (16, 8, 4, 2, 1))

def _route_wave_topk(E:int, K:int, lg_ptr:str, b_ptr:str, spb_ptr:str) -> str:
  NK = ceildiv(E, 32)
  return f"""
          {{
          float *wcv = sh_cand + wid * {3 * ROUTE_CAP}, *wcs = wcv + {ROUTE_CAP};
          int *wce = (int *)(wcs + {ROUTE_CAP});
          float vx[{NK}], sx[{NK}], m = -1e38f;
          #pragma unroll
          for (int k = 0; k < {NK}; k++) {{
            int e = lane + 32 * k;
            sx[k] = 0.0f; vx[k] = -1e38f;
            if (e < {E}) {{
              sx[k] = 1.0f / (1.0f + __builtin_expf(-{lg_ptr}[t * {E} + e]));
              vx[k] = sx[k] + {b_ptr}[e] + ({spb_ptr}[e] >= 0 ? beta : 0.0f);
            }}
            m = vx[k] > m ? vx[k] : m;
          }}
          wcv[lane] = m;
          __builtin_amdgcn_wave_barrier();
          int mrk = 0;
          for (int j = 0; j < 32; j++) {{ float o = wcv[j]; mrk += (o > m || (o == m && j < lane)) ? 1 : 0; }}
          float vcut = wcv[__builtin_ctz(__builtin_amdgcn_ballot_w32(mrk == {K - 1}))];
          __builtin_amdgcn_wave_barrier();
          unsigned int below = (1u << lane) - 1u;
          int nc = 0;
          #pragma unroll
          for (int k = 0; k < {NK}; k++) {{
            int c = vx[k] >= vcut && lane + 32 * k < {E};
            unsigned int b = __builtin_amdgcn_ballot_w32(c);
            int p = nc + __builtin_popcount(b & below);
            if (c && p < {ROUTE_CAP}) {{ wcv[p] = vx[k]; wcs[p] = sx[k]; wce[p] = lane + 32 * k; }}
            nc += __builtin_popcount(b);
          }}
          __builtin_amdgcn_wave_barrier();
          if (nc <= {ROUTE_CAP} && vcut > -1e38f) {{
            for (int i = lane; i < nc; i += 32) {{
              float mv = wcv[i];
              int r = 0;
              for (int j = 0; j < nc; j++) {{ float o = wcv[j]; r += (o > mv || (o == mv && j < i)) ? 1 : 0; }}
              if (r < {K}) {{ wsel[r] = wce[i]; wsv[r] = wcs[i]; }}
            }}
          }} else {{
          float v0 = -1e38f, v1 = -1e38f, v2 = -1e38f, v3 = -1e38f;
          float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
          int i0 = {E}, i1 = {E}, i2 = {E}, i3 = {E};
          #pragma unroll 1
          for (int e = lane; e < {E}; e += 32) {{
            float s = 1.0f / (1.0f + __builtin_expf(-{lg_ptr}[t * {E} + e]));
            float v = s + {b_ptr}[e] + ({spb_ptr}[e] >= 0 ? beta : 0.0f);
            if (v > v3 || (v == v3 && e < i3)) {{
              if (v > v2 || (v == v2 && e < i2)) {{
                v3 = v2; s3 = s2; i3 = i2;
                if (v > v1 || (v == v1 && e < i1)) {{
                  v2 = v1; s2 = s1; i2 = i1;
                  if (v > v0 || (v == v0 && e < i0)) {{
                    v1 = v0; s1 = s0; i1 = i0;
                    v0 = v; s0 = s; i0 = e;
                  }} else {{ v1 = v; s1 = s; i1 = e; }}
                }} else {{ v2 = v; s2 = s; i2 = e; }}
              }} else {{ v3 = v; s3 = s; i3 = e; }}
            }}
          }}
          unsigned int used = 0u;
          int popped = 0;
          for (int r = 0; r < {K}; r++) {{
            float bv = v0, bs = s0; int bi = i0;
            {_wave_argmax_s("bv", "bi", "bs")}
            if ((bi & 31) == lane) {{
              used |= (1u << (bi >> 5));
              popped++;
              if (popped < 4) {{
                v0 = v1; s0 = s1; i0 = i1;
                v1 = v2; s1 = s2; i1 = i2;
                v2 = v3; s2 = s3; i2 = i3;
                v3 = -1e38f; s3 = 0.0f; i3 = {E};
              }} else {{
                v0 = -1e38f; v1 = -1e38f; v2 = -1e38f; v3 = -1e38f;
                s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
                i0 = {E}; i1 = {E}; i2 = {E}; i3 = {E};
                for (int k = 0, e = lane; e < {E}; k++, e += 32) {{
                  if (!((used >> k) & 1u)) {{
                    float s = 1.0f / (1.0f + __builtin_expf(-{lg_ptr}[t * {E} + e]));
                    float v = s + {b_ptr}[e] + ({spb_ptr}[e] >= 0 ? beta : 0.0f);
                    if (v > v3 || (v == v3 && e < i3)) {{
                      if (v > v2 || (v == v2 && e < i2)) {{
                        v3 = v2; s3 = s2; i3 = i2;
                        if (v > v1 || (v == v1 && e < i1)) {{
                          v2 = v1; s2 = s1; i2 = i1;
                          if (v > v0 || (v == v0 && e < i0)) {{ v1 = v0; s1 = s0; i1 = i0; v0 = v; s0 = s; i0 = e; }}
                          else {{ v1 = v; s1 = s; i1 = e; }}
                        }} else {{ v2 = v; s2 = s; i2 = e; }}
                      }} else {{ v3 = v; s3 = s; i3 = e; }}
                    }}
                  }}
                }}
                popped = 0;
              }}
            }}
            if (lane == 0) {{ wsel[r] = (bi < {E}) ? bi : r; wsv[r] = (bi < {E}) ? bs : 0.0f; }}
          }}
          }}
          __builtin_amdgcn_wave_barrier();
          }}
  """

def _wave_argmin(v:str, i:str) -> str:
  return "".join(f"""{{
    float _ov = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {v}), {0x1f | (off << 10)}));
    int _oi = __builtin_amdgcn_ds_swizzle({i}, {0x1f | (off << 10)});
    if (_oi >= 0 && ({i} < 0 || _ov < {v} || (_ov == {v} && _oi < {i}))) {{ {v} = _ov; {i} = _oi; }}
  }}""" for off in (16, 8, 4, 2, 1))

def _lfu_evict_code(L:int, E:int, SLOTS:int, is_amd:bool, n_var:str, fallback_zero:bool) -> str:
  nt, n_waves, is_amd_i = (256, 8, 1) if is_amd else (1, 1, 0)
  sync = "__builtin_amdgcn_s_barrier();" if is_amd else ""
  wave_red_min = (_wave_argmin("best_s", "best_b") + " if (lane == 0) { sh_red_v[wid] = best_s; sh_red_i[wid] = best_b; }"
                  if is_amd else "sh_red_v[0] = best_s; sh_red_i[0] = best_b;")
  def commit(idx_expr:str) -> str:
    body = f"""
          int sl = gb * w;
          for (int k = 0; k < w; k++) {{
            int old = expert_in[sl + k];
            if (old >= 0) {{
              int oc = old / ({L} * {E});
              int oli = (old % ({L} * {E})) / {E};
              int ow = (int)(meta_cl[(oc * {L} + oli) * 4 + 3] & 0xffffLL);
              int osl = slot_of[old];
              for (int q = 0; q < ow; q++) {{ expert_in[osl + q] = -1; slot_freq[osl + q] = -1.0f; }}
              slot_of[old] = -1;
            }}
          }}
          int code = sh_miss_codes[{idx_expr}];
          float cf = freq[code];
          for (int k = 0; k < w; k++) {{
            expert_in[sl + k] = code;
            slot_freq[sl + k] = cf;
            sh_pin_bits[(sl + k) >> 5] |= (1u << ((sl + k) & 31));
          }}
          slot_of[code] = sl;
          sh_miss_slots[{idx_expr}] = sl;
    """
    return (f"if (gb < 0) gb = 0;\n{body}" if fallback_zero else f"if (gb >= 0) {{\n{body}\n}} else {{ sh_miss_slots[{idx_expr}] = -1; }}")
  return f"""
    int ev_full = 0;
    for (int m0 = 0; m0 < {n_var}; ) {{
      if (tid == 0) {{
        int c0 = sh_miss_codes[m0] / ({L} * {E});
        int l0 = (sh_miss_codes[m0] % ({L} * {E})) / {E};
        int w0 = (int)(meta_cl[(c0 * {L} + l0) * 4 + 3] & 0xffffLL);
        int bsz = 1;
        while (bsz < 16 && m0 + bsz < {n_var}) {{
          int cm = sh_miss_codes[m0 + bsz] / ({L} * {E});
          int lm = (sh_miss_codes[m0 + bsz] % ({L} * {E})) / {E};
          if ((int)(meta_cl[(cm * {L} + lm) * 4 + 3] & 0xffffLL) != w0) break;
          bsz++;
        }}
        sh_m[3] = w0; sh_m[5] = bsz;
      }}
      {sync}
      int w = sh_m[3], bsz = sh_m[5], nb = {SLOTS} / w;
      int w_cap = (bsz <= 4) ? 256 : ((bsz <= 12) ? 512 : 1024);
      int win = (!ev_full && {SLOTS} > 1024 && {is_amd_i}) ? (w_cap < nb ? w_cap : nb) : nb;
      int start_b = (win < nb) ? (int)(stats[6] % (unsigned long long)nb) : 0;
      if (bsz == 1) {{
        float best_s = 1e38f; int best_b = -1;
        if (w == 1) {{
          for (int k = tid; k < win; k += {nt}) {{
            int b = start_b + k; if (b >= {SLOTS}) b -= {SLOTS};
            if (!mask[b] && !((sh_pin_bits[b >> 5] >> (b & 31)) & 1u)) {{
              float sc = slot_freq[b];
              if (sc < best_s || (sc == best_s && (best_b < 0 || b < best_b))) {{ best_s = sc; best_b = b; }}
            }}
          }}
        }} else {{
          for (int k = tid; k < win; k += {nt}) {{
            int b = start_b + k; if (b >= nb) b -= nb;
            int sl0 = b * w, ok = 1; float sc = 0.0f;
            for (int q = 0; q < w; q++) {{
              int u = sl0 + q;
              if (mask[u] || ((sh_pin_bits[u >> 5] >> (u & 31)) & 1u)) {{ ok = 0; break; }}
              sc += slot_freq[u];
            }}
            if (ok && (sc < best_s || (sc == best_s && (best_b < 0 || b < best_b)))) {{ best_s = sc; best_b = b; }}
          }}
        }}
        {wave_red_min}
        {sync}
        if (tid == 0) {{
          sh_m[6] = 0;
          if (win < nb) stats[6] += (unsigned long long)win;
          float gs = 1e38f; int gb = -1;
          for (int l = 0; l < {n_waves}; l++) {{
            if (sh_red_i[l] >= 0 && (sh_red_v[l] < gs || (sh_red_v[l] == gs && (gb < 0 || sh_red_i[l] < gb)))) {{
              gs = sh_red_v[l]; gb = sh_red_i[l];
            }}
          }}
          if (gb < 0 && win < nb) {{ sh_m[6] = 1; }}
          else {{
            {commit("m0")}
          }}
        }}
        {sync}
        if (sh_m[6]) {{ ev_full = 1; continue; }}
        ev_full = 0;
        m0 += 1;
      }} else {{
        float tv0 = 1e38f, tv1 = 1e38f, tv2 = 1e38f, tv3 = 1e38f;
        int tb0 = -1, tb1 = -1, tb2 = -1, tb3 = -1;
        if (w == 1) {{
          for (int k = tid; k < win; k += {nt}) {{
            int b = start_b + k; if (b >= {SLOTS}) b -= {SLOTS};
            if (!mask[b] && !((sh_pin_bits[b >> 5] >> (b & 31)) & 1u)) {{
              float sc = slot_freq[b];
              if (tb3 < 0 || sc < tv3 || (sc == tv3 && b < tb3)) {{
                if (tb2 < 0 || sc < tv2 || (sc == tv2 && b < tb2)) {{
                  tv3 = tv2; tb3 = tb2;
                  if (tb1 < 0 || sc < tv1 || (sc == tv1 && b < tb1)) {{
                    tv2 = tv1; tb2 = tb1;
                    if (tb0 < 0 || sc < tv0 || (sc == tv0 && b < tb0)) {{
                      tv1 = tv0; tb1 = tb0; tv0 = sc; tb0 = b;
                    }} else {{ tv1 = sc; tb1 = b; }}
                  }} else {{ tv2 = sc; tb2 = b; }}
                }} else {{ tv3 = sc; tb3 = b; }}
              }}
            }}
          }}
        }} else {{
          for (int k = tid; k < win; k += {nt}) {{
            int b = start_b + k; if (b >= nb) b -= nb;
            int sl0 = b * w, ok = 1; float sc = 0.0f;
            for (int q = 0; q < w; q++) {{
              int u = sl0 + q;
              if (mask[u] || ((sh_pin_bits[u >> 5] >> (u & 31)) & 1u)) {{ ok = 0; break; }}
              sc += slot_freq[u];
            }}
            if (ok && (tb3 < 0 || sc < tv3 || (sc == tv3 && b < tb3))) {{
              if (tb2 < 0 || sc < tv2 || (sc == tv2 && b < tb2)) {{
                tv3 = tv2; tb3 = tb2;
                if (tb1 < 0 || sc < tv1 || (sc == tv1 && b < tb1)) {{
                  tv2 = tv1; tb2 = tb1;
                  if (tb0 < 0 || sc < tv0 || (sc == tv0 && b < tb0)) {{
                    tv1 = tv0; tb1 = tb0; tv0 = sc; tb0 = b;
                  }} else {{ tv1 = sc; tb1 = b; }}
                }} else {{ tv2 = sc; tb2 = b; }}
              }} else {{ tv3 = sc; tb3 = b; }}
            }}
          }}
        }}
        if (tid == 0 && win < nb) stats[6] += (unsigned long long)win;
        int done_j = 0;
        for (int j = 0; j < bsz; j++) {{
          if (tid == 0) sh_m[6] = 0;
          {sync}
          float best_s = 1e38f; int best_b = -1;
          if (tb0 >= 0 && !((sh_pin_bits[(tb0 * w) >> 5] >> ((tb0 * w) & 31)) & 1u)) {{ best_s = tv0; best_b = tb0; }}
          else if (tb1 >= 0 && !((sh_pin_bits[(tb1 * w) >> 5] >> ((tb1 * w) & 31)) & 1u)) {{ best_s = tv1; best_b = tb1; }}
          else if (tb2 >= 0 && !((sh_pin_bits[(tb2 * w) >> 5] >> ((tb2 * w) & 31)) & 1u)) {{ best_s = tv2; best_b = tb2; }}
          else if (tb3 >= 0 && !((sh_pin_bits[(tb3 * w) >> 5] >> ((tb3 * w) & 31)) & 1u)) {{ best_s = tv3; best_b = tb3; }}
          else if (tb3 >= 0) sh_m[6] = 1;
          {wave_red_min}
          {sync}
          if (sh_m[6]) break;
          if (tid == 0) {{
            float gs = 1e38f; int gb = -1;
            for (int l = 0; l < {n_waves}; l++) {{
              if (sh_red_i[l] >= 0 && (sh_red_v[l] < gs || (sh_red_v[l] == gs && (gb < 0 || sh_red_i[l] < gb)))) {{
                gs = sh_red_v[l]; gb = sh_red_i[l];
              }}
            }}
            if (gb < 0 && win < nb) {{ sh_m[6] = 2; }}
            else {{
              {commit("m0 + j")}
            }}
          }}
          {sync}
          if (sh_m[6] == 2) break;
          done_j = j + 1;
        }}
        ev_full = (sh_m[6] == 2) ? 1 : 0;
        m0 += done_j;
      }}
    }}
  """

def _plan_code(L:int, E:int, K:int, T:int, C:int, SLOTS:int, ND:int, PART_PAGES:int, LBA_SHIFT:int, is_amd:bool, max_wave_sqes:int) -> str:
  # Demand-only routing, LFU eviction, and NVMe SQE submission (prefetch runs in its own kernel after demand_wait!).
  N, nw, pin_w = K * T, _plan_nw(E, T, is_amd), ceildiv(max(SLOTS, 1), 32)
  max_sqes = max(256, ND * max_wave_sqes)
  lds_words, lds_decls = _lds_layout(E, K, T, SLOTS, nw, is_amd, ND, max_sqes)
  sync = "__builtin_amdgcn_s_barrier();" if is_amd else ""
  tid_decl = ("int tid = @tid@; int wid = tid >> 5; int lane = tid & 31; unsigned int *lds = (unsigned int *)(@lds@);" if is_amd
              else f"int tid = 0; int wid = 0; int lane = 0; unsigned int lds_arr[{lds_words}]; unsigned int *lds = lds_arr;")
  nt, n_waves = (256, 8) if is_amd else (1, 1)
  sq_init = ("".join(f"volatile unsigned int *sq_{d} = (volatile unsigned int *)(@{14 + d}@); " for d in range(ND)) +
             "".join(f"volatile unsigned int *sq_db_{d} = (volatile unsigned int *)(@{14 + ND + d}@); " for d in range(ND)))
  sq_sel = f"sq_{ND - 1}" if ND > 0 else "0"
  sq_db_sel = f"sq_db_{ND - 1}" if ND > 0 else "0"
  for d in range(ND - 2, -1, -1):
    sq_sel = f"(d == {d}u ? sq_{d} : {sq_sel})"
    sq_db_sel = f"(d == {d}u ? sq_db_{d} : {sq_db_sel})"
  nv_plan = f"""
    if (n_miss == 0) {{
      sh_m[6] = 0;
      miss_q[{2 * N}] = 0;
      any_miss[0] = 0u;
      any_miss[1] = 0u;
      any_miss[2] = (sh_m[2] > 0) ? 1u : 0u;
      pf_any_miss[1] = (pf_inflight[0] > 0 && (sh_m[2] > 0 || pf_inflight[0] >= 16 || li == {L - 1})) ? 1u : 0u;
    }} else {{
    for (int i = 0; i < {ND * NV_STRIDE}; i++) sh_nvl[i] = nv[i];
    for (int d = 0; d < {ND}; d++) sh_nvl[d * {NV_STRIDE} + 4] = 0u, sh_nvl[d * {NV_STRIDE} + 5] = 0u;
    int w2_cnt = 0, sq_cnt = 0;
    unsigned long long sq_bytes = 0ULL;
    for (int m = 0; m < n_miss; m++) {{
      int code = ucode[miss_u[m]];
      int sl = slot_of[code];
      int c = code / ({L} * {E});
      int e = code % {E};
      int cl = c * {L} + li;
      long long off = meta_cl[cl * 4 + 0] + (long long)e * meta_cl[cl * 4 + 1];
      long long rem = meta_cl[cl * 4 + 2];
      int fits = 1;
      {{
        int add_d[{max(ND, 1)}], add_tot = 0;
        for (int d = 0; d < {ND}; d++) add_d[d] = 0;
        long long o2 = off, r2 = rem;
        while (r2 > 0) {{
          long long s = o2 >> 20;
          long long nb = (1LL << 20) - (o2 & ((1LL << 20) - 1));
          if (nb > r2) nb = r2;
          int d = drv_map[c * {ND} + (int)(s % {ND})];
          add_d[d]++; add_tot++;
          if ((int)sh_nvl[d * {NV_STRIDE} + 5] + add_d[d] > {max_wave_sqes} || sq_cnt + add_tot > {max_sqes}) {{ fits = 0; break; }}
          o2 += nb; r2 -= nb;
        }}
      }}
      if (!fits) {{
        miss_q[2 * w2_cnt + 0] = code;
        miss_q[2 * w2_cnt + 1] = sl;
        w2_cnt++;
        continue;
      }}
      long long done = 0;
      while (rem > 0) {{
        long long s = off >> 20;
        long long in_s = off & ((1LL << 20) - 1);
        long long nb = (1LL << 20) - in_s;
        if (nb > rem) nb = rem;
        int d = drv_map[c * {ND} + (int)(s % {ND})];
        long long drv_off = (s / {ND}) * (1LL << 20) + in_s;
        unsigned int qslot = sh_nvl[d * {NV_STRIDE} + 0];
        unsigned int qph   = sh_nvl[d * {NV_STRIDE} + 1];
        unsigned int pidx = (unsigned int)((long long)sl * {PART_PAGES} + (done >> 12));
        unsigned int npages = (unsigned int)((nb + 4095LL) >> 12);
        unsigned long long lba = (unsigned long long)drv_off >> {LBA_SHIFT};
        unsigned int *sm = sh_sq_meta + sq_cnt * 7;
        sm[0] = (unsigned int)d; sm[1] = qslot; sm[2] = pidx; sm[3] = npages;
        sm[4] = (unsigned int)lba; sm[5] = (unsigned int)(lba >> 32); sm[6] = (unsigned int)((nb >> {LBA_SHIFT}) - 1);
        sq_cnt++;
        sh_nvl[d * {NV_STRIDE} + 2] = qslot;
        sh_nvl[d * {NV_STRIDE} + 3] = qph;
        sh_nvl[d * {NV_STRIDE} + 4] = 1u;
        sh_nvl[d * {NV_STRIDE} + 5] += 1u;
        unsigned int nt_slot = (qslot + 1u) & 63u;
        sh_nvl[d * {NV_STRIDE} + 0] = nt_slot;
        sh_nvl[d * {NV_STRIDE} + 1] = qph ^ (nt_slot == 0u ? 1u : 0u);
        sq_bytes += (unsigned long long)nb;
        off += nb; rem -= nb; done += nb;
      }}
    }}
    for (int i = 0; i < {ND * NV_STRIDE}; i++) nv[i] = sh_nvl[i];
    stats[3] += sq_bytes;
    sh_m[6] = sq_cnt;
    miss_q[{2 * N}] = w2_cnt;
    any_miss[0] = (n_miss > 0) ? 1u : 0u;
    any_miss[1] = (w2_cnt > 0) ? 1u : 0u;
    any_miss[2] = (n_miss > 0 || sh_m[2] > 0) ? 1u : 0u;
    pf_any_miss[1] = (pf_inflight[0] > 0 && (sh_m[2] > 0 || pf_inflight[0] >= 16 || li == {L - 1})) ? 1u : 0u;
    }}
  """ if ND > 0 else """
    any_miss[0] = 0u;
    any_miss[1] = 0u;
    any_miss[2] = 0u;
  """
  sys_fence = '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "");' if is_amd else ""
  def _sys_rb(ptr_expr:str) -> str:
    if not is_amd: return f'((volatile unsigned int *)({ptr_expr}))[15]'
    return f'__hip_atomic_load((unsigned int *)((unsigned long long)({ptr_expr}) + 60ULL), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)'
  nv_write = f"""
      int nv_sq_cnt = sh_m[6];
      if (nv_sq_cnt > 0) {{
        typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
        for (int i = tid; i < nv_sq_cnt; i += {nt}) {{
          unsigned int *sm = sh_sq_meta + i * 7;
          unsigned int d = sm[0], qslot = sm[1], npages = sm[3];
          long long pidx = (long long)sm[2];
          unsigned long long p1 = prp[2 * pidx];
          unsigned long long p2 = (npages == 1u) ? 0ULL : (npages == 2u ? prp[2 * (pidx + 1)] : prp[2 * pidx + 1]);
          volatile _u4 *sqe4 = (volatile _u4 *)(({sq_sel}) + qslot * 16);
          sqe4[0] = (_u4){{ ((qslot + 1u) << 16) | 2u, 1u, 0u, 0u }};
          sqe4[1] = (_u4){{ 0u, 0u, (unsigned int)p1, (unsigned int)(p1 >> 32) }};
          sqe4[2] = (_u4){{ (unsigned int)p2, (unsigned int)(p2 >> 32), sm[4], sm[5] }};
          sqe4[3] = (_u4){{ sm[6], 0u, 0u, 0u }};
        }}
        {sys_fence}
        {sync}
        if (tid < {ND} && sh_nvl[tid * {NV_STRIDE} + 4] != 0u) {{
          unsigned int d = (unsigned int)tid, qslot = sh_nvl[tid * {NV_STRIDE} + 2];
          volatile _u4 *sqe4 = (volatile _u4 *)(({sq_sel}) + qslot * 16);
          if ({_sys_rb("sqe4")} != 0u) stats[7] += 1ULL;
          *({sq_db_sel}) = sh_nvl[tid * {NV_STRIDE} + 0];
          {sys_fence}
        }}
      }}
  """ if ND > 0 else ""
  if is_amd and E <= 1024:
    route_code = f"""
      if (wid < {nw}) {{
        int *wsel = sel + wid * {K};
        float *wsv = sv + wid * {K};
        for (int t = wid; t < {T}; t += {nw}) {{
          {_route_wave_topk(E, K, "logits", "sh_bias", "sh_slot_pb")}
          float sum = 0.0f;
          for (int j = 0; j < {K}; j++) sum += wsv[j];
          float myv = lane < {K} ? wsv[lane] : 0.0f;
          int mye = lane < {K} ? wsel[lane] : 0, rnk = 0;
          for (int k = 0; k < {K}; k++) {{ float o = wsv[k]; rnk += (o > myv || (o == myv && k < lane)) ? 1 : 0; }}
          __builtin_amdgcn_wave_barrier();
          if (lane < {K}) {{ wsv[rnk] = myv; wsel[rnk] = mye; }}
          __builtin_amdgcn_wave_barrier();
          float wj = lane < {K} ? wsv[lane] / (sum + 1e-20f) : 0.0f;
          int e = lane < {K} ? wsel[lane] : 0;
          int in_pb = lane < {K} && sh_slot_pb[e] >= 0;
          int keep = lane < {K} && (lane < kmin || (wj >= tauc && (wj >= tau || in_pb)));
          int skp = lane < {K} && !keep && !in_pb;
          unsigned int km = __builtin_amdgcn_ballot_w32(keep), skm = __builtin_amdgcn_ballot_w32(skp), lt = (1u << lane) - 1u;
          int c = __builtin_popcount(km & lt);
          if (keep) {{
            sh_tj[t * {K} + c] = e;
            sh_tw[t * {K} + c] = wj;
            sh_tneed[t * {K} + c] = (t < full || c < kmin || in_pb) ? 1 : 0;
          }}
          if (skp) sh_skip[t * {K} + __builtin_popcount(skm & lt)] = e;
          if (lane == 0) {{ sh_tc[t] = __builtin_popcount(km); sh_sc[t] = __builtin_popcount(skm); }}
        }}
      }}
      {sync}
    """
  else:
    wave_red_max = (_wave_argmax("bv", "bi") + " if (lane == 0) { sh_red_v[wid] = bv; sh_red_i[wid] = bi; }"
                    if is_amd else "sh_red_v[0] = bv; sh_red_i[0] = bi;")
    route_code = f"""
      for (int t = 0; t < {T}; t++) {{
        for (int e = tid; e < {E}; e += {nt}) {{
          float s = 1.0f / (1.0f + __builtin_expf(-logits[t * {E} + e]));
          sh_key[e] = s + bias[e] + (sh_slot_pb[e] >= 0 ? beta : 0.0f);
        }}
        {sync}
        for (int r = 0; r < {K}; r++) {{
          float bv = -1e38f; int bi = {E};
          for (int e = tid; e < {E}; e += {nt}) {{
            float v = sh_key[e];
            if (v > bv || (v == bv && e < bi)) {{ bv = v; bi = e; }}
          }}
          {wave_red_max}
          {sync}
          if (tid == 0) {{
            float gv = sh_red_v[0]; int gi = sh_red_i[0];
            for (int l = 1; l < {n_waves}; l++) {{
              if (sh_red_v[l] > gv || (sh_red_v[l] == gv && sh_red_i[l] < gi)) {{ gv = sh_red_v[l]; gi = sh_red_i[l]; }}
            }}
            if (gi >= {E}) gi = r;
            sel[r] = gi; sv[r] = 1.0f / (1.0f + __builtin_expf(-logits[t * {E} + gi])); sh_key[gi] = -1e38f;
          }}
          {sync}
        }}
        if (tid == 0) {{
          float sum = 0.0f;
          for (int j = 0; j < {K}; j++) sum += sv[j];
          for (int a = 1; a < {K}; a++) {{
            for (int j = a; j > 0 && sv[j - 1] < sv[j]; j--) {{
              float tf = sv[j]; sv[j] = sv[j - 1]; sv[j - 1] = tf;
              int ti = sel[j]; sel[j] = sel[j - 1]; sel[j - 1] = ti;
            }}
          }}
          int c = 0, sc = 0;
          for (int j = 0; j < {K}; j++) {{
            float wj = sv[j] / (sum + 1e-20f);
            int e = sel[j];
            if (j < kmin || (wj >= tauc && (wj >= tau || sh_slot_pb[e] >= 0))) {{
              sh_tj[t * {K} + c] = e;
              sh_tw[t * {K} + c] = wj;
              sh_tneed[t * {K} + c] = (t < full || c < kmin || sh_slot_pb[e] >= 0) ? 1 : 0;
              c++;
            }} else if (sh_slot_pb[e] < 0) {{
              sh_skip[t * {K} + sc++] = e;
            }}
          }}
          sh_tc[t] = c;
          sh_sc[t] = sc;
        }}
        {sync}
      }}
    """
  prp_decl = (f"const unsigned long long *prp = (const unsigned long long *)(@12@); int *miss_q = (int *)(@13@); "
              f"unsigned int *pf_any_miss = (unsigned int *)(@{14 + 2 * ND}@); "
              f"const int *pf_inflight = (const int *)(@{15 + 2 * ND}@); int *skip_buf = (int *)(@{16 + 2 * ND}@);"
              if ND > 0 else "")
  pin_pf_code = f"""
      int _pfc = pf_inflight[0];
      for (int k = tid; k < _pfc; k += {nt}) {{
        int psl = pf_inflight[1 + k * 3 + 1], pw = pf_inflight[1 + k * 3 + 2];
        for (int q = 0; q < pw; q++) {{ {_lds_atomic("or", "&sh_pin_bits[(psl + q) >> 5]", "(1u << ((psl + q) & 31))", is_amd)} }}
      }}
  """ if ND > 0 else ""
  pf_hit_check = """
          int is_pf = 0;
          int pfc = pf_inflight[0];
          for (int k = 0; k < pfc; k++) if (pf_inflight[1 + k * 3] == ucode[u]) { is_pf = 1; break; }
  """ if ND > 0 else "int is_pf = 0;"
  save_skip_code = f"""
        if (fill > 0) {{
          int ns = 0;
          for (int t = 0; t < {T}; t++) {{
            for (int j = 0; j < sh_sc[t]; j++) skip_buf[1 + ns++] = sh_skip[t * {K} + j];
          }}
          skip_buf[0] = ns;
        }} else {{
          skip_buf[0] = 0;
        }}
  """ if ND > 0 else ""
  skip_zero = "skip_buf[0] = 0; pf_any_miss[1] = 0u;" if ND > 0 else ""
  bias_load = "sh_bias[e] = bias[e];" if (is_amd and E <= 1024) else ""
  p_off = 17 + 2 * ND if ND > 0 else 12
  return _fmt_c(f"""({{
    {tid_decl}
    const float *logits = (const float *)(@0@);
    const float *bias = (const float *)(@1@);
    int *slot_of = (int *)(@2@);
    int *expert_in = (int *)(@3@);
    float *freq = (float *)(@4@);
    const unsigned char *mask = (const unsigned char *)(@5@);
    const float *params = (const float *)(@6@);
    unsigned long long *stats = (unsigned long long *)(@7@);
    const long long *meta_cl = (const long long *)(@8@);
    const int *drv_map = (const int *)(@9@);
    unsigned int *nv = (unsigned int *)(@10@);
    unsigned int *any_miss = (unsigned int *)(@11@);
    {prp_decl}
    {sq_init}
    unsigned int *part1 = (unsigned int *)(@{p_off}@);
    unsigned int *part2 = (unsigned int *)(@{p_off + 1}@);
    int *eids = (int *)(@{p_off + 2}@);
    float *w_all = (float *)(@{p_off + 3}@);
    int *umap1 = (int *)(@{p_off + 4}@);
    int *umap2 = (int *)(@{p_off + 5}@);
    float *slot_freq = (float *)(@{p_off + 6}@);
    int li = ((const int *)(@li@))[0];
    int enabled = (params[7] > 0.5f);
    for (int i = tid; i < {2 * C * N}; i += {nt}) {{ part1[i] = 0u; part2[i] = 0u; }}
    for (int i = tid; i < {N}; i += {nt}) {{ eids[i] = 0; w_all[i] = 0.0f; }}
    if (!enabled) {{
      if (tid == 0) {{
        umap1[0] = 0; umap1[1] = 0; umap2[0] = 0; umap2[1] = 0;
        any_miss[0] = 0u; any_miss[1] = 0u; any_miss[2] = 0u;
        for (int d = 0; d < {ND}; d++) nv[d * {NV_STRIDE} + 4] = 0u, nv[d * {NV_STRIDE} + 5] = 0u;
        {skip_zero}
      }}
    }} else {{
      float tau = params[0], tauc = params[1], beta = params[2], decay = params[3];
      int kmin = (int)params[4], big = (int)params[5], tail = (int)params[6];
      int fill = (int)params[10], renorm = (params[11] > 0.5f);
      int full = (tau > 0.0f && tail > 0) ? tail : {T};
      {lds_decls}
      for (int e = tid; e < {E}; e += {nt}) {{
        {bias_load}
        int code0 = li * {E} + e;
        int code = code0;
        if (!(big >= 0 && slot_of[code0] >= 0)) {{
          for (int c = 1; c < {C}; c++) {{
            int other = c * {L} * {E} + code0;
            if (meta_cl[(c * {L} + li) * 4 + 2] > 0 && {K} >= big) {{ code = other; break; }}
          }}
        }}
        sh_slot_pb[e] = slot_of[code];
        sh_need[e] = 0;
        sh_pos[e] = {N};
        sh_rmin[e] = {K};
      }}
      for (int i = tid; i < {pin_w}; i += {nt}) sh_pin_bits[i] = 0u;
      {sync}
      {pin_pf_code}
      {sync}
      {route_code}
      for (int idx = tid; idx < {N}; idx += {nt}) {{
        if (idx % {K} < sh_tc[idx / {K}] && sh_tneed[idx]) sh_need[sh_tj[idx]] = 1;
      }}
      {sync}
      for (int idx = tid; idx < {N}; idx += {nt}) {{
        if (idx % {K} < sh_tc[idx / {K}] && sh_need[sh_tj[idx]]) {{
          {_lds_atomic("min", "&sh_pos[sh_tj[idx]]", "idx", is_amd)}
          {_lds_atomic("min", "&sh_rmin[sh_tj[idx]]", f"idx % {K}", is_amd)}
        }}
      }}
      {sync}
      int nu;
      {_compact(str(N), f"i % {K} < sh_tc[i / {K}] && sh_need[sh_tj[i]] && sh_pos[sh_tj[i]] == i",
                "int e = sh_tj[i]; usel[rk] = e; urank[rk] = sh_rmin[e]; sh_eu[e] = rk;", "nu", is_amd)}
      for (int t = tid; t < {T}; t += {nt}) {{
        int c = 0;
        float ksum = 0.0f;
        for (int j = 0; j < sh_tc[t]; j++) {{
          int e = sh_tj[t * {K} + j];
          if (!sh_need[e]) continue;
          float wt = sh_tw[t * {K} + j];
          sh_tw[t * {K} + c] = wt;
          ksum += wt;
          sh_tj[t * {K} + c] = sh_eu[e];
          c++;
        }}
        if (renorm && ksum > 0.0f) {{
          float inv = 1.0f / ksum;
          for (int j = 0; j < c; j++) sh_tw[t * {K} + j] *= inv;
        }}
        sh_tc[t] = c;
      }}
      if (tid == 0) {{
        sh_m[0] = nu;
        sh_m[2] = 0;
        {save_skip_code}
      }}
      {sync}
      int nu_all = sh_m[0];
      for (int u = tid; u < nu_all; u += {nt}) {{
        int e = usel[u], r = urank[u];
        int code0 = li * {E} + e, code = code0;
        if (!(big >= 0 && slot_of[code0] >= 0)) {{
          for (int c = 1; c < {C}; c++) {{
            int other = c * {L} * {E} + code0;
            if (meta_cl[(c * {L} + li) * 4 + 2] > 0 && r >= big) {{ code = other; break; }}
          }}
        }}
        ucode[u] = code;
        sh_usl[u] = slot_of[code];
      }}
      {sync}
      for (int u = tid; u < nu_all; u += {nt}) {{
        int sl = sh_usl[u];
        {pf_hit_check}
        hit[u] = (sl >= 0 && !is_pf) ? 1 : 0;
        if (sl >= 0 && !is_pf) {{
          int code = ucode[u];
          int pw = (int)(meta_cl[(code / ({L} * {E}) * {L} + li) * 4 + 3] & 0xffffLL);
          for (int q = 0; q < pw; q++) {{ {_lds_atomic("or", "&sh_pin_bits[(sl + q) >> 5]", "(1u << ((sl + q) & 31))", is_amd)} }}
        }} else if (sl >= 0) {{
          sh_usl[u] = -2;
          {_lds_atomic("add", "&sh_m[2]", "1", is_amd)}
        }}
      }}
      {sync}
      int nm;
      {_compact("nu_all", "!hit[i] && sh_usl[i] != -2", "miss_u[rk] = i; sh_miss_codes[rk] = ucode[i];", "nm", is_amd)}
      if (tid == 0) {{
        for (int a = 1; a < nm; a++) {{
          int key = sh_miss_codes[a], kc = key / ({L} * {E}), j = a - 1;
          while (j >= 0 && sh_miss_codes[j] / ({L} * {E}) > kc) {{ sh_miss_codes[j + 1] = sh_miss_codes[j]; j--; }}
          sh_miss_codes[j + 1] = key;
        }}
        sh_m[1] = nm;
      }}
      {sync}
      int n_miss = sh_m[1];
      {_lfu_evict_code(L, E, SLOTS, is_amd, "n_miss", True)}
      for (int c = 0; c < {C}; c++) {{
        int w_cl = (int)(meta_cl[(c * {L} + li) * 4 + 3] & 0xffffLL);
        for (int e = tid; e < {E}; e += {nt}) {{
          int code = (c * {L} + li) * {E} + e;
          float of = freq[code];
          if (of != 0.0f) {{
            float nf = of * decay;
            if (nf < 1e-30f) nf = 0.0f;
            freq[code] = nf;
            int sl = slot_of[code];
            if (sl >= 0) {{ for (int q = 0; q < w_cl; q++) slot_freq[sl + q] = nf; }}
          }}
        }}
      }}
      {sync}
      for (int u = tid; u < nu_all; u += {nt}) {{
        int code = ucode[u];
        float nf = freq[code] + 1.0f;
        freq[code] = nf;
        int sl = slot_of[code];
        if (sl >= 0) {{
          int c = code / ({L} * {E});
          int w_cl = (int)(meta_cl[(c * {L} + li) * 4 + 3] & 0xffffLL);
          for (int q = 0; q < w_cl; q++) slot_freq[sl + q] = nf;
        }}
      }}
      for (int idx = tid; idx < {N}; idx += {nt}) {{
        int t = idx / {K}, j = idx % {K};
        if (j < sh_tc[t]) {{
          int u = sh_tj[t * {K} + j];
          int code = ucode[u];
          int c = code / ({L} * {E});
          int w = (int)(meta_cl[(c * {L} + li) * 4 + 3] & 0xffffLL);
          int p = j * {T} + t;
          int sl_div = slot_of[code] / w;
          float wt = sh_tw[t * {K} + j];
          eids[p] = usel[u];
          w_all[p] = wt;
          unsigned int *dst_p = hit[u] ? part1 : part2;
          ((int *)dst_p)[2 * {N} * c + p] = sl_div;
          ((float *)dst_p)[2 * {N} * c + {N} + p] = wt;
        }}
      }}
      for (int i = tid; i < {N * T}; i += {nt}) sh_upos[i] = -1;
      for (int p = tid; p < {N}; p += {nt}) {{ sh_plive1[p] = 0; sh_plive2[p] = 0; }}
      {sync}
      for (int idx = tid; idx < {N}; idx += {nt}) {{
        int t = idx / {K}, j = idx % {K};
        if (j < sh_tc[t]) {{
          int u = sh_tj[idx], p = j * {T} + t;
          sh_upos[u * {T} + t] = p;
          if (hit[u]) sh_plive1[p] = 1; else sh_plive2[p] = 1;
        }}
      }}
      for (int u = tid; u < nu_all; u += {nt}) {{
        int code = ucode[u];
        int c = code / ({L} * {E});
        int w = (int)(meta_cl[(c * {L} + li) * 4 + 3] & 0xffffLL);
        sh_usl[u] = (c << 24) | (slot_of[code] / w);
      }}
      {sync}
      for (int u = tid; u < nu_all; u += {nt}) {{
        int cnt = 0;
        for (int t = 0; t < {T}; t++) cnt += (sh_upos[u * {T} + t] >= 0) ? 1 : 0;
        sh_unch[u] = (cnt + 3) / 4;
      }}
      {sync}
      for (int u = tid; u < nu_all; u += {nt}) {{
        int h = hit[u], ch = 0;
        for (int v = 0; v < u; v++) if (hit[v] == h) ch += sh_unch[v];
        int *dst = h ? umap1 : umap2;
        int cnt = 0, base = 2 + ch * 6;
        for (int t = 0; t < {T}; t++) {{
          int p = sh_upos[u * {T} + t];
          if (p < 0) continue;
          if (cnt == 4) {{ dst[base + 1] = 4; ch++; base = 2 + ch * 6; cnt = 0; }}
          if (cnt == 0) dst[base] = sh_usl[u];
          dst[base + 2 + cnt++] = p;
        }}
        dst[base + 1] = cnt;
      }}
      int nz1, nz2;
      {_compact(str(N), "!sh_plive1[i]", f"umap1[2 + {N * 6} + rk] = i;", "nz1", is_amd)}
      {_compact(str(N), "!sh_plive2[i]", f"umap2[2 + {N * 6} + rk] = i;", "nz2", is_amd)}
      if (tid == 0) {{
        int nu1 = 0, nu2 = 0;
        for (int u = 0; u < nu_all; u++) {{ if (hit[u]) nu1 += sh_unch[u]; else nu2 += sh_unch[u]; }}
        umap1[0] = nu1; umap1[1] = nz1;
        umap2[0] = nu2; umap2[1] = nz2;
        stats[0] += (unsigned long long)nu_all;
        stats[1] += (unsigned long long)(nu_all - n_miss);
        stats[2] += (unsigned long long)n_miss;
        {nv_plan}
      }}
      {sync}
      {nv_write}
    }}
    0;
  }})""")

def _pf_plan_code(L:int, E:int, K:int, T:int, C:int, SLOTS:int, ND:int, PART_PAGES:int, LBA_SHIFT:int, max_wave_sqes:int) -> str:
  # Background next-layer prefetch + fill on qid=2, run AFTER part2 so qid=2 never contends with demand reads or part2,
  # and overlapped with allreduce + next-layer attention + next-layer scorer + next-layer gpu_plan + next-layer part1!
  N, nw, pin_w = K * T, _plan_nw(E, T, True), ceildiv(max(SLOTS, 1), 32)
  max_sqes = max(256, ND * max_wave_sqes)
  _, lds_decls = _lds_layout(E, K, T, SLOTS, nw, True, ND, max_sqes)
  pf_sq_init = ("".join(f"volatile unsigned int *pf_sq_{d} = (volatile unsigned int *)(@{16 + d}@); " for d in range(ND)) +
                "".join(f"volatile unsigned int *pf_sq_db_{d} = (volatile unsigned int *)(@{16 + ND + d}@); " for d in range(ND)))
  pf_sq_sel, pf_sq_db_sel = f"pf_sq_{ND - 1}", f"pf_sq_db_{ND - 1}"
  for d in range(ND - 2, -1, -1):
    pf_sq_sel = f"(d == {d}u ? pf_sq_{d} : {pf_sq_sel})"
    pf_sq_db_sel = f"(d == {d}u ? pf_sq_db_{d} : {pf_sq_db_sel})"
  sys_fence = '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "");'
  sys_rb = '__hip_atomic_load((unsigned int *)((unsigned long long)(sqe4) + 60ULL), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)'
  return _fmt_c(f"""({{
    int tid = @tid@; int wid = tid >> 5; int lane = tid & 31; unsigned int *lds = (unsigned int *)(@lds@);
    const float *guess_logits = (const float *)(@0@) + {T * E};
    const float *next_bias = (const float *)(@1@);
    int *slot_of = (int *)(@2@);
    int *expert_in = (int *)(@3@);
    const float *freq = (const float *)(@4@);
    const unsigned char *mask = (const unsigned char *)(@5@);
    const float *params = (const float *)(@6@);
    unsigned long long *stats = (unsigned long long *)(@7@);
    const long long *meta_cl = (const long long *)(@8@);
    const int *drv_map = (const int *)(@9@);
    const unsigned long long *prp = (const unsigned long long *)(@10@);
    unsigned int *pf_nv = (unsigned int *)(@11@);
    unsigned int *pf_any_miss = (unsigned int *)(@12@);
    int *pf_inflight = (int *)(@13@);
    const int *skip_buf = (const int *)(@14@);
    float *slot_freq = (float *)(@15@);
    {pf_sq_init}
    int li = ((const int *)(@li@))[0];
    int enabled = (params[7] > 0.5f);
    int pf = (int)params[8], pf_tail = (int)params[9], fill = (int)params[10];
    int drained = (pf_any_miss[1] != 0u);
    if (!enabled || li + 1 >= {L} || (pf <= 0 && fill <= 0)) {{
      if (tid == 0) {{
        pf_any_miss[0] = 0u;
        if (!enabled || li + 1 >= {L} || drained) {{
          pf_inflight[0] = 0;
          for (int d = 0; d < {ND}; d++) pf_nv[d * {NV_STRIDE} + 4] = 0u, pf_nv[d * {NV_STRIDE} + 5] = 0u;
        }}
      }}
    }} else {{
      float tau = params[0], tauc = params[1], beta = params[2];
      int kmin = (int)params[4], big = (int)params[5], tail = (int)params[6];
      int full = (tau > 0.0f && tail > 0) ? tail : {T};
      {lds_decls}
      for (int i = tid; i < {pin_w}; i += 256) sh_pin_bits[i] = 0u;
      int lj = li + 1;
      if (pf > 0) {{
        for (int e = tid; e < {E}; e += 256) {{
          sh_pos[e] = 0;
          sh_bias[e] = next_bias[e];
          int code0 = lj * {E} + e, code = code0;
          if (!(big >= 0 && slot_of[code0] >= 0)) {{
            for (int c = 1; c < {C}; c++) {{
              int other = c * {L} * {E} + code0;
              if (meta_cl[(c * {L} + lj) * 4 + 2] > 0 && {K} >= big) {{ code = other; break; }}
            }}
          }}
          sh_slot_pb[e] = slot_of[code];
        }}
      }}
      __builtin_amdgcn_s_barrier();
      if (!drained) {{
        int _pfc = pf_inflight[0];
        for (int k = tid; k < _pfc; k += 256) {{
          int psl = pf_inflight[1 + k * 3 + 1], pw = pf_inflight[1 + k * 3 + 2];
          for (int q = 0; q < pw; q++) {{ {_lds_atomic("or", "&sh_pin_bits[(psl + q) >> 5]", "(1u << ((psl + q) & 31))", True)} }}
        }}
      }}
      if (li + 1 < {L} && pf > 0 && wid < {nw}) {{
        int *wsel = sel + wid * {K};
        float *wsv = sv + wid * {K};
        int pt = (pf_tail > 0 && pf_tail < pf) ? pf_tail : pf;
        for (int t = wid; t < {T}; t += {nw}) {{
          {_route_wave_topk(E, K, "guess_logits", "sh_bias", "sh_slot_pb")}
          float sum = 0.0f;
          for (int j = 0; j < {K}; j++) sum += wsv[j];
          float myv = lane < {K} ? wsv[lane] : 0.0f;
          int mye = lane < {K} ? wsel[lane] : 0, rnk = 0;
          for (int k = 0; k < {K}; k++) {{ float o = wsv[k]; rnk += (o > myv || (o == myv && k < lane)) ? 1 : 0; }}
          __builtin_amdgcn_wave_barrier();
          if (lane < {K}) {{ wsv[rnk] = myv; wsel[rnk] = mye; }}
          __builtin_amdgcn_wave_barrier();
          int p_lim = (t < 2) ? pf : ((t < full) ? pt : (kmin < pt ? kmin : pt));
          if (p_lim > {K}) p_lim = {K};
          float wj = lane < {K} ? wsv[lane] / (sum + 1e-20f) : 0.0f;
          int keep = lane < {K} && (lane < kmin || (t < full && wj >= tauc && wj >= tau));
          unsigned int km = __builtin_amdgcn_ballot_w32(keep), lt = (1u << lane) - 1u;
          int c = __builtin_popcount(km & lt);
          if (keep && c < p_lim) sh_tj[t * {K} + c] = wsel[lane];
          if (lane == 0) {{ int tot = __builtin_popcount(km); sh_tc[t] = tot < p_lim ? tot : p_lim; }}
        }}
      }}
      __builtin_amdgcn_s_barrier();
      if (tid == 0) {{
        int n_pf = 0, n_fill = 0;
        if (li + 1 < {L} && pf > 0) {{
          int pf_cap = pf > 4 ? pf : 4;
          if (pf_cap > {N}) pf_cap = {N};
          for (int t = 0; t < {T} && n_pf < pf_cap; t++) {{
            for (int j = 0; j < sh_tc[t] && n_pf < pf_cap; j++) {{
              int e = sh_tj[t * {K} + j];
              if (sh_pos[e]) continue;
              sh_pos[e] = 1;
              int code0 = lj * {E} + e, code = code0;
              if (!(big >= 0 && slot_of[code0] >= 0)) {{
                for (int c = 1; c < {C}; c++) {{
                  int other = c * {L} * {E} + code0;
                  if (meta_cl[(c * {L} + lj) * 4 + 2] > 0 && j >= big) {{ code = other; break; }}
                }}
              }}
              if (slot_of[code] < 0) sh_miss_codes[n_pf++] = code;
            }}
          }}
        }}
        if (fill > 0) {{
          int f_cap = fill;
          if (n_pf + f_cap > {N}) f_cap = {N} - n_pf;
          int ns = skip_buf[0];
          for (int i = 0; i < ns && n_fill < f_cap; i++) {{
            int e = skip_buf[1 + i];
            int code0 = li * {E} + e, code = code0;
            if (!(big >= 0 && slot_of[code0] >= 0)) {{
              for (int c = 1; c < {C}; c++) {{
                int other = c * {L} * {E} + code0;
                if (meta_cl[(c * {L} + li) * 4 + 2] > 0 && {K} >= big) {{ code = other; break; }}
              }}
            }}
            if (slot_of[code] < 0) {{
              int dup = 0;
              for (int q = n_pf; q < n_pf + n_fill; q++) if (sh_miss_codes[q] == code) {{ dup = 1; break; }}
              if (!dup) {{ sh_miss_codes[n_pf + n_fill] = code; n_fill++; }}
            }}
          }}
        }}
        int n_bg_tot = n_pf + n_fill;
        for (int a = 1; a < n_bg_tot; a++) {{
          int key = sh_miss_codes[a], kc = key / ({L} * {E}), j = a - 1;
          while (j >= 0 && sh_miss_codes[j] / ({L} * {E}) > kc) {{ sh_miss_codes[j + 1] = sh_miss_codes[j]; j--; }}
          sh_miss_codes[j + 1] = key;
        }}
        sh_m[4] = n_bg_tot;
        sh_m[7] = n_fill;
      }}
      __builtin_amdgcn_s_barrier();
      int n_bg = sh_m[4];
      if (n_bg == 0) {{
        if (tid == 0) {{
          if (drained) {{
            pf_inflight[0] = 0;
            for (int d = 0; d < {ND}; d++) pf_nv[d * {NV_STRIDE} + 4] = 0u, pf_nv[d * {NV_STRIDE} + 5] = 0u;
          }}
          pf_any_miss[0] = 0u;
        }}
      }} else {{
      {_lfu_evict_code(L, E, SLOTS, True, "n_bg", False)}
      if (tid == 0) {{
        for (int i = 0; i < {ND * NV_STRIDE}; i++) sh_nvl[i] = pf_nv[i];
        if (drained) {{
          for (int d = 0; d < {ND}; d++) sh_nvl[d * {NV_STRIDE} + 4] = 0u, sh_nvl[d * {NV_STRIDE} + 5] = 0u;
        }}
        int base_sent = drained ? 0 : pf_inflight[0];
        int pf_sent = 0, pf_sq_cnt = 0;
        unsigned long long pf_sq_bytes = 0ULL;
        unsigned int new_d[{max(ND, 1)}];
        for (int d = 0; d < {ND}; d++) new_d[d] = 0u;
        for (int m = 0; m < n_bg; m++) {{
          int sl = sh_miss_slots[m];
          if (sl < 0) continue;
          int code = sh_miss_codes[m];
          int c = code / ({L} * {E});
          int ml = (code % ({L} * {E})) / {E};
          int e = code % {E};
          int cl = c * {L} + ml;
          int pw = (int)(meta_cl[cl * 4 + 3] & 0xffffLL);
          long long off = meta_cl[cl * 4 + 0] + (long long)e * meta_cl[cl * 4 + 1];
          long long rem = meta_cl[cl * 4 + 2];
          int fits = (base_sent + pf_sent < {PF_INFLIGHT_CAP}) ? 1 : 0;
          if (fits) {{
            int add_d[{max(ND, 1)}], add_tot = 0;
            for (int d = 0; d < {ND}; d++) add_d[d] = 0;
            long long o2 = off, r2 = rem;
            while (r2 > 0) {{
              long long s = o2 >> 20;
              long long nb = (1LL << 20) - (o2 & ((1LL << 20) - 1));
              if (nb > r2) nb = r2;
              int d = drv_map[c * {ND} + (int)(s % {ND})];
              add_d[d]++; add_tot++;
              if ((int)sh_nvl[d * {NV_STRIDE} + 5] + add_d[d] > {max_wave_sqes} || pf_sq_cnt + add_tot > {max_sqes}) {{ fits = 0; break; }}
              o2 += nb; r2 -= nb;
            }}
          }}
          if (!fits) {{
            for (int k = 0; k < pw; k++) {{ expert_in[sl + k] = -1; slot_freq[sl + k] = -1.0f; }}
            slot_of[code] = -1;
            continue;
          }}
          long long done = 0;
          while (rem > 0) {{
            long long s = off >> 20;
            long long in_s = off & ((1LL << 20) - 1);
            long long nb = (1LL << 20) - in_s;
            if (nb > rem) nb = rem;
            int d = drv_map[c * {ND} + (int)(s % {ND})];
            long long drv_off = (s / {ND}) * (1LL << 20) + in_s;
            unsigned int qslot = sh_nvl[d * {NV_STRIDE} + 0];
            unsigned int qph   = sh_nvl[d * {NV_STRIDE} + 1];
            unsigned int pidx = (unsigned int)((long long)sl * {PART_PAGES} + (done >> 12));
            unsigned int npages = (unsigned int)((nb + 4095LL) >> 12);
            unsigned long long lba = (unsigned long long)drv_off >> {LBA_SHIFT};
            unsigned int *sm = sh_sq_meta + pf_sq_cnt * 7;
            sm[0] = (unsigned int)d; sm[1] = qslot; sm[2] = pidx; sm[3] = npages;
            sm[4] = (unsigned int)lba; sm[5] = (unsigned int)(lba >> 32); sm[6] = (unsigned int)((nb >> {LBA_SHIFT}) - 1);
            pf_sq_cnt++;
            new_d[d] = 1u;
            sh_nvl[d * {NV_STRIDE} + 2] = qslot;
            sh_nvl[d * {NV_STRIDE} + 3] = qph;
            sh_nvl[d * {NV_STRIDE} + 4] = 1u;
            sh_nvl[d * {NV_STRIDE} + 5] += 1u;
            unsigned int nt_slot = (qslot + 1u) & 63u;
            sh_nvl[d * {NV_STRIDE} + 0] = nt_slot;
            sh_nvl[d * {NV_STRIDE} + 1] = qph ^ (nt_slot == 0u ? 1u : 0u);
            pf_sq_bytes += (unsigned long long)nb;
            off += nb; rem -= nb; done += nb;
          }}
          int pi = base_sent + pf_sent;
          pf_inflight[1 + pi * 3 + 0] = code;
          pf_inflight[1 + pi * 3 + 1] = sl;
          pf_inflight[1 + pi * 3 + 2] = pw;
          pf_sent++;
        }}
        for (int i = 0; i < {ND * NV_STRIDE}; i++) pf_nv[i] = sh_nvl[i];
        for (int d = 0; d < {ND}; d++) sh_bal[d] = new_d[d];
        stats[3] += pf_sq_bytes;
        pf_inflight[0] = base_sent + pf_sent;
        sh_m[6] = pf_sq_cnt;
        stats[4] += (unsigned long long)(pf_sent > sh_m[7] ? pf_sent - sh_m[7] : 0);
        stats[5] += (unsigned long long)sh_m[7];
        pf_any_miss[0] = (pf_sent > 0) ? 1u : 0u;
      }}
      __builtin_amdgcn_s_barrier();
      int pf_sq_cnt = sh_m[6];
      if (pf_sq_cnt > 0) {{
        typedef unsigned int _u4p __attribute__((ext_vector_type(4)));
        for (int i = tid; i < pf_sq_cnt; i += 256) {{
          unsigned int *sm = sh_sq_meta + i * 7;
          unsigned int d = sm[0], qslot = sm[1], npages = sm[3];
          long long pidx = (long long)sm[2];
          unsigned long long p1 = prp[2 * pidx];
          unsigned long long p2 = (npages == 1u) ? 0ULL : (npages == 2u ? prp[2 * (pidx + 1)] : prp[2 * pidx + 1]);
          volatile _u4p *sqe4 = (volatile _u4p *)(({pf_sq_sel}) + qslot * 16);
          sqe4[0] = (_u4p){{ ((qslot + 1u) << 16) | 2u, 1u, 0u, 0u }};
          sqe4[1] = (_u4p){{ 0u, 0u, (unsigned int)p1, (unsigned int)(p1 >> 32) }};
          sqe4[2] = (_u4p){{ (unsigned int)p2, (unsigned int)(p2 >> 32), sm[4], sm[5] }};
          sqe4[3] = (_u4p){{ sm[6], 0u, 0u, 0u }};
        }}
        {sys_fence}
        __builtin_amdgcn_s_barrier();
        if (tid < {ND} && sh_bal[tid] != 0u) {{
          unsigned int d = (unsigned int)tid, qslot = sh_nvl[tid * {NV_STRIDE} + 2];
          volatile _u4p *sqe4 = (volatile _u4p *)(({pf_sq_sel}) + qslot * 16);
          if ({sys_rb} != 0u) stats[7] += 1ULL;
          *({pf_sq_db_sel}) = sh_nvl[tid * {NV_STRIDE} + 0];
          {sys_fence}
        }}
      }}
      }}
    }}
    0;
  }})""")

def _wave2_code(L:int, E:int, N:int, ND:int, PART_PAGES:int, LBA_SHIFT:int, max_wave_sqes:int=56) -> str:
  sq_init = ("".join(f"volatile unsigned int *sq_{d} = (volatile unsigned int *)(@{5 + d}@); " for d in range(ND)) +
             "".join(f"volatile unsigned int *sq_db_{d} = (volatile unsigned int *)(@{5 + ND + d}@); " for d in range(ND)))
  sq_sel, sq_db_sel = f"sq_{ND - 1}", f"sq_db_{ND - 1}"
  for d in range(ND - 2, -1, -1):
    sq_sel = f"(d == {d} ? sq_{d} : {sq_sel})"
    sq_db_sel = f"(d == {d} ? sq_db_{d} : {sq_db_sel})"
  return _fmt_c(f"""({{
    const long long *meta_cl = (const long long *)(@0@);
    const int *drv_map = (const int *)(@1@);
    unsigned int *nv = (unsigned int *)(@2@);
    const unsigned long long *prp = (const unsigned long long *)(@3@);
    int *miss_q = (int *)(@4@);
    {sq_init}
    unsigned long long *stats = (unsigned long long *)(@{5 + 2 * ND}@);
    unsigned int *any_miss = (unsigned int *)(@{6 + 2 * ND}@);
    int li = ((const int *)(@li@))[0];
    if (any_miss[1] != 0u) {{
    for (int d = 0; d < {ND}; d++) nv[d * {NV_STRIDE} + 4] = 0u, nv[d * {NV_STRIDE} + 5] = 0u;
    int cnt = miss_q[{2 * N}], rem_cnt = 0;
    for (int m = 0; m < cnt; m++) {{
      int code = miss_q[2 * m + 0];
      int sl = miss_q[2 * m + 1];
      int c = code / ({L} * {E});
      int e = code % {E};
      int cl = c * {L} + li;
      long long off = meta_cl[cl * 4 + 0] + (long long)e * meta_cl[cl * 4 + 1];
      long long rem = meta_cl[cl * 4 + 2];
      int fits = 1;
      {{
        int add_d[{max(ND, 1)}];
        for (int d = 0; d < {ND}; d++) add_d[d] = 0;
        long long o2 = off, r2 = rem;
        while (r2 > 0) {{
          long long s = o2 >> 20;
          long long nb = (1LL << 20) - (o2 & ((1LL << 20) - 1));
          if (nb > r2) nb = r2;
          int d = drv_map[c * {ND} + (int)(s % {ND})];
          add_d[d]++;
          if ((int)nv[d * {NV_STRIDE} + 5] + add_d[d] > {max_wave_sqes}) {{ fits = 0; break; }}
          o2 += nb; r2 -= nb;
        }}
      }}
      if (!fits) {{
        miss_q[2 * rem_cnt + 0] = code;
        miss_q[2 * rem_cnt + 1] = sl;
        rem_cnt++;
        continue;
      }}
      long long done = 0;
      while (rem > 0) {{
        long long s = off >> 20;
        long long in_s = off & ((1LL << 20) - 1);
        long long nb = (1LL << 20) - in_s;
        if (nb > rem) nb = rem;
        int d = drv_map[c * {ND} + (int)(s % {ND})];
        long long drv_off = (s / {ND}) * (1LL << 20) + in_s;
        unsigned int qslot = nv[d * {NV_STRIDE} + 0];
        unsigned int qph   = nv[d * {NV_STRIDE} + 1];
        long long pidx = (long long)sl * {PART_PAGES} + (done >> 12);
        long long npages = (nb + 4095LL) >> 12;
        unsigned long long p1 = prp[2 * pidx];
        unsigned long long p2 = (npages == 1) ? 0ULL : (npages == 2 ? prp[2 * (pidx + 1)] : prp[2 * pidx + 1]);
        unsigned long long lba = (unsigned long long)drv_off >> {LBA_SHIFT};
        volatile unsigned int *sqe = ({sq_sel}) + qslot * 16;
        sqe[0] = ((qslot + 1u) << 16) | 2u;
        sqe[1] = 1u;
        sqe[2] = 0u; sqe[3] = 0u; sqe[4] = 0u; sqe[5] = 0u;
        sqe[6] = (unsigned int)p1; sqe[7] = (unsigned int)(p1 >> 32);
        sqe[8] = (unsigned int)p2; sqe[9] = (unsigned int)(p2 >> 32);
        sqe[10] = (unsigned int)lba; sqe[11] = (unsigned int)(lba >> 32);
        sqe[12] = (unsigned int)((nb >> {LBA_SHIFT}) - 1);
        sqe[13] = 0u; sqe[14] = 0u; sqe[15] = 0u;
        nv[d * {NV_STRIDE} + 2] = qslot;
        nv[d * {NV_STRIDE} + 3] = qph;
        nv[d * {NV_STRIDE} + 4] = 1u;
        nv[d * {NV_STRIDE} + 5] += 1u;
        unsigned int nt_slot = (qslot + 1u) & 63u;
        nv[d * {NV_STRIDE} + 0] = nt_slot;
        nv[d * {NV_STRIDE} + 1] = qph ^ (nt_slot == 0u ? 1u : 0u);
        stats[3] += (unsigned long long)nb;
        off += nb; rem -= nb; done += nb;
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    unsigned int w2_rb = 0u;
    for (int d = 0; d < {ND}; d++) {{
      if (nv[d * {NV_STRIDE} + 4] != 0u) {{
        unsigned int qslot = nv[d * {NV_STRIDE} + 2];
        unsigned int *rb_p = (unsigned int *)((unsigned long long)(({sq_sel}) + qslot * 16) + 60ULL);
        w2_rb |= __hip_atomic_load(rb_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
      }}
    }}
    if (w2_rb != 0u) stats[7] += 1ULL;
    for (int d = 0; d < {ND}; d++) {{
      if (nv[d * {NV_STRIDE} + 4] != 0u) *({sq_db_sel}) = nv[d * {NV_STRIDE} + 0];
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    miss_q[{2 * N}] = rem_cnt;
    any_miss[1] = (rem_cnt > 0) ? 1u : 0u;
    }}
    0;
  }})""")

@functools.cache
def _make_plan_fxn(L:int, E:int, K:int, T:int, C:int, SLOTS:int, ND:int, PART_PAGES:int, LBA_SHIFT:int, is_amd:bool, max_wave_sqes:int):
  code = _plan_code(L, E, K, T, C, SLOTS, ND, PART_PAGES, LBA_SHIFT, is_amd, max_wave_sqes)
  lds_words, _ = _lds_layout(E, K, T, SLOTS, _plan_nw(E, T, is_amd), is_amd, ND, max(256, ND * max_wave_sqes))
  def fxn(*args:UOp) -> UOp:
    bufs, li = args[:-1], args[-1]
    tok = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    if is_amd:
      tid = UOp.range(256, 0, AxisType.LOCAL)
      lds = UOp.alloc((lds_words,), dtypes.uint32, addrspace=AddrSpace.LOCAL)
      call_args = [b.index(0) for b in bufs] + [li.index(0), tid, lds.index(0)]
      fmt_code = code.replace("{li}", f"{{{len(bufs)}}}").replace("{tid}", f"{{{len(bufs) + 1}}}").replace("{lds}", f"{{{len(bufs) + 2}}}")
      r = UOp.native(fmt_code, shape=(), dtype=dtypes.int32, fmt=True).call(*call_args, inline=False)
      return UOp.sink(tok.index(0).store(r).end(tid), arg=KernelInfo(name=f"gpu_plan_T{T}_N{ND}", opts_to_apply=()))
    call_args = [b.index(0) for b in bufs] + [li.index(0)]
    fmt_code = code.replace("{li}", f"{{{len(bufs)}}}")
    r = UOp.native(fmt_code, shape=(), dtype=dtypes.int32, fmt=True).call(*call_args, inline=False)
    return UOp.sink(tok.index(0).store(r), arg=KernelInfo(name=f"gpu_plan_cpu_T{T}", opts_to_apply=()))
  return fxn

@functools.cache
def _make_pf_plan_fxn(L:int, E:int, K:int, T:int, C:int, SLOTS:int, ND:int, PART_PAGES:int, LBA_SHIFT:int, max_wave_sqes:int):
  code = _pf_plan_code(L, E, K, T, C, SLOTS, ND, PART_PAGES, LBA_SHIFT, max_wave_sqes)
  lds_words, _ = _lds_layout(E, K, T, SLOTS, _plan_nw(E, T, True), True, ND, max(256, ND * max_wave_sqes))
  def fxn(*args:UOp) -> UOp:
    bufs, li = args[:-1], args[-1]
    tok = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    tid = UOp.range(256, 0, AxisType.LOCAL)
    lds = UOp.alloc((lds_words,), dtypes.uint32, addrspace=AddrSpace.LOCAL)
    call_args = [b.index(0) for b in bufs] + [li.index(0), tid, lds.index(0)]
    fmt_code = code.replace("{li}", f"{{{len(bufs)}}}").replace("{tid}", f"{{{len(bufs) + 1}}}").replace("{lds}", f"{{{len(bufs) + 2}}}")
    r = UOp.native(fmt_code, shape=(), dtype=dtypes.int32, fmt=True).call(*call_args, inline=False)
    return UOp.sink(tok.index(0).store(r).end(tid), arg=KernelInfo(name=f"gpu_pf_T{T}_N{ND}", opts_to_apply=()))
  return fxn

@functools.cache
def _make_wave2_fxn(L:int, E:int, N:int, ND:int, PART_PAGES:int, LBA_SHIFT:int):
  code = _wave2_code(L, E, N, ND, PART_PAGES, LBA_SHIFT)
  def fxn(*args:UOp) -> UOp:
    bufs, li = args[:-1], args[-1]
    tok = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    fmt_code = code.replace("{li}", f"{{{len(bufs)}}}")
    r = UOp.native(fmt_code, shape=(), dtype=dtypes.int32, fmt=True).call(*[b.index(0) for b in bufs], li.index(0), inline=False)
    return UOp.sink(tok.index(0).store(r), arg=KernelInfo(name=f"gpu_wave2_N{ND}", opts_to_apply=()))
  return fxn

@functools.cache
def _make_wait_both_fxn(ND:int):
  def fxn(pf_nv:UOp, pf_miss:UOp, nv:UOp, *cqs_and_dbs:UOp) -> UOp:
    pf_cqs, pf_cq_dbs = cqs_and_dbs[:ND], cqs_and_dbs[ND:2 * ND]
    cqs, cq_dbs = cqs_and_dbs[2 * ND:3 * ND], cqs_and_dbs[3 * ND:4 * ND]
    d_r = UOp.range(ND, 0, AxisType.LOCAL)
    tok = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    decls = ("".join(f"volatile unsigned int *pf_cq_{k} = (volatile unsigned int *)(@{3 + k}@); " for k in range(ND)) +
             "".join(f"volatile unsigned int *pf_cq_db_{k} = (volatile unsigned int *)(@{3 + ND + k}@); " for k in range(ND)) +
             "".join(f"volatile unsigned int *cq_{k} = (volatile unsigned int *)(@{3 + 2 * ND + k}@); " for k in range(ND)) +
             "".join(f"volatile unsigned int *cq_db_{k} = (volatile unsigned int *)(@{3 + 3 * ND + k}@); " for k in range(ND)))
    pf_cq_sel, pf_db_sel, cq_sel, cq_db_sel = f"pf_cq_{ND - 1}", f"pf_cq_db_{ND - 1}", f"cq_{ND - 1}", f"cq_db_{ND - 1}"
    for k in range(ND - 2, -1, -1):
      pf_cq_sel = f"(d == {k} ? pf_cq_{k} : {pf_cq_sel})"
      pf_db_sel = f"(d == {k} ? pf_cq_db_{k} : {pf_db_sel})"
      cq_sel = f"(d == {k} ? cq_{k} : {cq_sel})"
      cq_db_sel = f"(d == {k} ? cq_db_{k} : {cq_db_sel})"
    code = _fmt_c(f"""({{
      unsigned int *pf_nv = (unsigned int *)(@0@);
      const unsigned int *pf_miss = (const unsigned int *)(@1@);
      unsigned int *nv = (unsigned int *)(@2@);
      {decls}
      int d = @d@;
      if (pf_miss[1] != 0u) {{
        if (pf_nv[d * {NV_STRIDE} + 4] != 0u) {{
          unsigned int slot = pf_nv[d * {NV_STRIDE} + 2];
          unsigned int ph = pf_nv[d * {NV_STRIDE} + 3];
          unsigned int *cqp = (unsigned int *)(({pf_cq_sel}) + slot * 4 + 3);
          for (unsigned int it = 0u; it < 50000000u; it++) {{
            unsigned int dw3 = __hip_atomic_load(cqp, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (((dw3 >> 16) & 1u) == ph) break;
            __builtin_amdgcn_s_sleep(2);
          }}
          *({pf_db_sel}) = pf_nv[d * {NV_STRIDE} + 0];
          __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
          pf_nv[d * {NV_STRIDE} + 4] = 0u;
        }}
        pf_nv[d * {NV_STRIDE} + 5] = 0u;
      }}
      if (nv[d * {NV_STRIDE} + 4] != 0u) {{
        unsigned int slot = nv[d * {NV_STRIDE} + 2];
        unsigned int ph = nv[d * {NV_STRIDE} + 3];
        unsigned int *cqp = (unsigned int *)(({cq_sel}) + slot * 4 + 3);
        for (unsigned int it = 0u; it < 50000000u; it++) {{
          unsigned int dw3 = __hip_atomic_load(cqp, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
          if (((dw3 >> 16) & 1u) == ph) break;
          __builtin_amdgcn_s_sleep(2);
        }}
        *({cq_db_sel}) = nv[d * {NV_STRIDE} + 0];
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        nv[d * {NV_STRIDE} + 4] = 0u;
      }}
      nv[d * {NV_STRIDE} + 5] = 0u;
      0;
    }})""").replace("{d}", f"{{{3 + 4 * ND}}}")
    r = UOp.native(code, shape=(), dtype=dtypes.int32, fmt=True).call(
      pf_nv.index(0), pf_miss.index(0), nv.index(0),
      *(c.index(0) for c in pf_cqs), *(db.index(0) for db in pf_cq_dbs),
      *(c.index(0) for c in cqs), *(db.index(0) for db in cq_dbs), d_r, inline=False)
    return UOp.sink(tok.index(0).store(r).end(d_r), arg=KernelInfo(name=f"gpu_nvme_wait_both_N{ND}", opts_to_apply=()))
  return fxn

@functools.cache
def _make_wait_fxn(ND:int, is_amd:bool=True):
  def fxn(nv:UOp, dep:UOp, *cqs_and_dbs:UOp) -> UOp:
    cqs, cq_dbs = cqs_and_dbs[:ND], cqs_and_dbs[ND:]
    if is_amd:
      d_r = UOp.range(ND, 0, AxisType.LOCAL)
      tok = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
      cq_init = ("".join(f"volatile unsigned int *cq_{k} = (volatile unsigned int *)(@{1 + k}@); " for k in range(ND)) +
                 "".join(f"volatile unsigned int *cq_db_{k} = (volatile unsigned int *)(@{1 + ND + k}@); " for k in range(ND)))
      cq_sel, cq_db_sel = f"cq_{ND - 1}", f"cq_db_{ND - 1}"
      for k in range(ND - 2, -1, -1):
        cq_sel = f"(d == {k} ? cq_{k} : {cq_sel})"
        cq_db_sel = f"(d == {k} ? cq_db_{k} : {cq_db_sel})"
      code = _fmt_c(f"""({{
        unsigned int *nv = (unsigned int *)(@0@);
        {cq_init}
        int d = @d@;
        if (nv[d * {NV_STRIDE} + 4] != 0u) {{
          unsigned int slot = nv[d * {NV_STRIDE} + 2];
          unsigned int ph = nv[d * {NV_STRIDE} + 3];
          unsigned int *cqp = (unsigned int *)(({cq_sel}) + slot * 4 + 3);
          for (unsigned int it = 0u; it < 50000000u; it++) {{
            unsigned int dw3 = __hip_atomic_load(cqp, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (((dw3 >> 16) & 1u) == ph) break;
            __builtin_amdgcn_s_sleep(2);
          }}
          *({cq_db_sel}) = nv[d * {NV_STRIDE} + 0];
          __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
          nv[d * {NV_STRIDE} + 4] = 0u;
        }}
        nv[d * {NV_STRIDE} + 5] = 0u;
        0;
      }})""").replace("{d}", f"{{{1 + 2 * ND}}}")
      r = UOp.native(code, shape=(), dtype=dtypes.int32, fmt=True).call(
        nv.after(dep).index(0), *(c.index(0) for c in cqs), *(db.index(0) for db in cq_dbs), d_r, inline=False)
      return UOp.sink(tok.index(0).store(r).end(d_r), arg=KernelInfo(name=f"gpu_nvme_wait_N{ND}", opts_to_apply=()))
    cqs_v = [c.replace(arg=replace(c.arg, volatile=True)) for c in cqs]
    d_r = UOp.range(ND, 0, AxisType.LOCAL)
    it_r = UOp.placeholder((1,), dtypes.uint32, addrspace=AddrSpace.REG)
    init = it_r.index(0).store(UOp.const(0, dtypes.uint32))
    has_m = nv.index(d_r * NV_STRIDE + 4).load()
    slot = nv.index(d_r * NV_STRIDE + 2).load()
    ph = nv.index(d_r * NV_STRIDE + 3).load()
    idx = slot * 4 + 3
    loop = UOp.range(UOp(Ops.NOOP).after(init), 1, dtype=dtypes.void)
    dw3 = cqs_v[0].after(loop).index(idx).load()
    for k in range(1, ND): dw3 = d_r.eq(k).where(cqs_v[k].after(loop).index(idx).load(), dw3)
    got_ph = (dw3 >> 16) & 1
    it = it_r.after(loop).index(0).load() + 1
    upd = it_r.index(0).store(it)
    fin = upd.backedge(loop, has_m.ne(0) & got_ph.ne(ph) & (it < 50000000))
    return UOp.sink(nv.after(fin).index(d_r * NV_STRIDE + 5).store(UOp.const(0, dtypes.uint32)).end(d_r),
                    arg=KernelInfo(name=f"gpu_nvme_wait_N{ND}", opts_to_apply=()))
  return fxn

class GPUStream:
  """GPU-resident MoE router, exact LFU cache, and direct NVMe P2P DMA issuer."""
  def __init__(self, devs:tuple[str, ...], L:int, E:int, K:int, T_max:int, C:int, slots:int, part:int,
               layer_spans:list[list[int]], span_groups:np.ndarray, expert_sizes:list[list[int]], is_amd:bool, lat:int=0):
    self.devs, self.L, self.E, self.K, self.T_max, self.C, self.lat = devs, L, E, K, T_max, C, lat
    self.layer_ids = _replicated_tensor(np.arange(max(L, 1), dtype=np.int32), devs, dtypes.int32)
    self.slots, self.part, self.is_amd = slots, part, is_amd
    self.nd, self.lba_shift = 0, 9
    self.max_expert_bytes = max((sz for sizes in expert_sizes for sz in sizes), default=0)
    codes = C * L * E
    # Persistent replicated per-GPU state (kept bit-exact across GPUs via deterministic routing)
    self.slot_of = _replicated_tensor(np.full(codes, -1, np.int32), devs, dtypes.int32)
    self.expert_in = _replicated_tensor(np.full(slots, -1, np.int32), devs, dtypes.int32)
    self.freq = _replicated_tensor(np.zeros(codes, np.float32), devs, dtypes.float32)
    self.slot_freq = _replicated_tensor(np.full(slots, -1.0, np.float32), devs, dtypes.float32)
    self.mask = _replicated_tensor(np.zeros(slots, np.uint8), devs, dtypes.uint8)
    self.params = _replicated_tensor(np.zeros(12, np.float32), devs, dtypes.float32)
    self._last_params:tuple|None = None
    self.stats = _replicated_tensor(np.zeros(8, np.uint64), devs, dtypes.uint64)
    # Per-(copy, layer) metadata: [disk_off_layer0, part_bytes, expert_bytes, (span_group<<16)|span]
    meta = np.zeros((C * L, 4), np.int64)
    for c in range(C):
      for li in range(L):
        meta[c * L + li, 2] = expert_sizes[c][li]
        meta[c * L + li, 3] = (int(span_groups[c, li]) << 16) | int(layer_spans[c][li])
    self.meta_cl_np = meta
    self.meta_cl = _replicated_tensor(meta.ravel(), devs, dtypes.int64)
    self.drv_map = _replicated_tensor(np.zeros(max(C * 4, 4), np.int32), devs, dtypes.int32)
    # Per-layer scratch tables (reused sequentially across all L layers inside a step graph)
    N = K * T_max
    self.part1 = _replicated_tensor(np.zeros(2 * C * N, np.uint32), devs, dtypes.uint32)
    self.part2 = _replicated_tensor(np.zeros(2 * C * N, np.uint32), devs, dtypes.uint32)
    self.eids = _replicated_tensor(np.zeros(N, np.int32), devs, dtypes.int32)
    self.w_all = _replicated_tensor(np.zeros(N, np.float32), devs, dtypes.float32)
    self.umap1 = _replicated_tensor(np.zeros(2 + 7 * N, np.int32), devs, dtypes.int32)
    self.umap2 = _replicated_tensor(np.zeros(2 + 7 * N, np.int32), devs, dtypes.int32)
    self.any_miss = _replicated_tensor(np.zeros(3, np.uint32), devs, dtypes.uint32)
    self.nv_state = _replicated_tensor(np.zeros(NV_STRIDE, np.uint32), devs, dtypes.uint32)
    # Prefetch (qid=2) state buffers: drained after part1+shared (~540us overlap!), re-issued right after part2
    self.pf_any_miss = _replicated_tensor(np.zeros(2, np.uint32), devs, dtypes.uint32)
    self.pf_inflight = _replicated_tensor(np.zeros(1 + 3 * max(PF_INFLIGHT_CAP, N), np.int32), devs, dtypes.int32)
    self.skip_buf = _replicated_tensor(np.zeros(1 + N, np.int32), devs, dtypes.int32)
    self.pf_nv_state = _replicated_tensor(np.zeros(NV_STRIDE, np.uint32), devs, dtypes.uint32)
    self.miss_q = _replicated_tensor(np.zeros(2 * N + 1, np.int32), devs, dtypes.int32)
    # Persistent per-layer routed-expert output buffer (UOp, not Tensor, so Tensor.assign never mutates the base across @function blocks).
    # Real buffer identity ensures part2's `y_buf += y2` inside COND_EXEC updates y_buf in-place; skipped all-hit layers read y1 directly.
    if lat > 0 and is_amd:
      y_nbytes = N * lat * dtypes.float32.itemsize
      y_b:Buffer|MultiBuffer = MultiBuffer(devs, y_nbytes) if len(devs) > 1 else Buffer(devs[0], y_nbytes)
      for b in (y_b.bufs if isinstance(y_b, MultiBuffer) else [y_b]): b.ensure_allocated()
      self.y_buf_raw:UOp|None = UOp.from_buffer(y_b, dtypes.float32).unshard(0) if len(devs) > 1 else UOp.from_buffer(y_b, dtypes.float32)
      self.y_buf_uop:UOp|None = (self.y_buf_raw.reshape((len(devs), N, lat)) if len(devs) > 1 else self.y_buf_raw.reshape((N, lat)))
    else:
      self.y_buf_raw = None
      self.y_buf_uop = None
    # NVMe GPU-mapped buffers (populated by bind_drives; stored as Tensors so persist.buffers() tracks them automatically)
    self.prp:Tensor|None = None
    self.sqs:list[Tensor] = []
    self.cqs:list[Tensor] = []
    self.sq_dbs:list[Tensor] = []
    self.cq_dbs:list[Tensor] = []
    self.pf_sqs:list[Tensor] = []
    self.pf_cqs:list[Tensor] = []
    self.pf_sq_dbs:list[Tensor] = []
    self.pf_cq_dbs:list[Tensor] = []
    # Active UOp state chain during step graph construction (reset at start of each step capture)
    self._chain:dict[str, UOp] = {}

  def bind_drives(self, copies:list[tuple[dict, list[list[str]], list[tuple[int, int]|None]]], pool_bufs:list[Buffer]):
    disks0 = copies[0][1]
    G, nd = len(self.devs), len(disks0[0])
    assert len(disks0) == G and all(len(d) == nd for d in disks0), "every gpu must own the same number of nvme drives"
    nvs = [[cast(NVMEDevice, Device[d]) for d in disk] for disk in disks0]
    shift = nvs[0][0].nvme.lba_shift
    assert all(nv.nvme.lba_shift == shift and nv.nvme.max_xfer >= STRIPE for row in nvs for nv in row), \
      "drives must support 1 MiB max_xfer and uniform lba_shift"
    self.nd, self.lba_shift = nd, shift
    # Allocate GPU-mapped demand (qid=1) and prefetch (qid=2) queues on each drive for its owning GPU
    qs = [[nvs[g][d].gpu_queue(g, qid=1) for d in range(nd)] for g in range(G)]
    pf_qs = [[nvs[g][d].gpu_queue(g, qid=2) for d in range(nd)] for g in range(G)]
    prp_sys_bufs = [nvs[g][0].prp_table(pool_bufs[g]) for g in range(G)]
    if self.is_amd and prp_sys_bufs[0].nbytes <= (128 << 20):
      prp_vram = [Buffer(self.devs[g], b.nbytes).ensure_allocated() for g, b in enumerate(prp_sys_bufs)]
      for dst_b, src_b in zip(prp_vram, prp_sys_bufs):
        raw = np.frombuffer(src_b.ensure_allocated().as_memoryview(), dtype=np.uint8)
        _copyin(dst_b, raw)
      self.prp = Tensor(_mb_uop(prp_vram, dtypes.uint64, self.devs))
    else:
      self.prp = Tensor(_mb_uop(prp_sys_bufs, dtypes.uint64, self.devs))
    self.sqs = [Tensor(_mb_uop([qs[g][d]["sq"] for g in range(G)], dtypes.uint32, self.devs)) for d in range(nd)]
    self.cqs = [Tensor(_mb_uop([qs[g][d]["cq"] for g in range(G)], dtypes.uint32, self.devs)) for d in range(nd)]
    self.sq_dbs = [Tensor(_mb_uop([qs[g][d]["sq_db"] for g in range(G)], dtypes.uint32, self.devs)) for d in range(nd)]
    self.cq_dbs = [Tensor(_mb_uop([qs[g][d]["cq_db"] for g in range(G)], dtypes.uint32, self.devs)) for d in range(nd)]
    self.pf_sqs = [Tensor(_mb_uop([pf_qs[g][d]["sq"] for g in range(G)], dtypes.uint32, self.devs)) for d in range(nd)]
    self.pf_cqs = [Tensor(_mb_uop([pf_qs[g][d]["cq"] for g in range(G)], dtypes.uint32, self.devs)) for d in range(nd)]
    self.pf_sq_dbs = [Tensor(_mb_uop([pf_qs[g][d]["sq_db"] for g in range(G)], dtypes.uint32, self.devs)) for d in range(nd)]
    self.pf_cq_dbs = [Tensor(_mb_uop([pf_qs[g][d]["cq_db"] for g in range(G)], dtypes.uint32, self.devs)) for d in range(nd)]
    # Initialize per-drive [tail=0, phase=1, wait_slot=0, wait_phase=1, has_miss=0, n_sqes=0]
    nv_init = np.array([0, 1, 0, 1, 0, 0] * nd, dtype=np.uint32)
    self.nv_state = _replicated_tensor(nv_init, self.devs, dtypes.uint32)
    self.pf_nv_state = _replicated_tensor(nv_init, self.devs, dtypes.uint32)
    # Fill disk offsets in meta_cl and per-GPU drive maps across copies
    for c, (m, dks, layers) in enumerate(copies):
      for li, at in enumerate(layers):
        if at is not None:
          self.meta_cl_np[c * self.L + li, 0] = part_off(m, 0, at[0] * self.E)
          self.meta_cl_np[c * self.L + li, 1] = m["part_bytes"][0]
          self.meta_cl_np[c * self.L + li, 2] = at[1]
        else:
          self.meta_cl_np[c * self.L + li, 2] = 0
    _upload(self.meta_cl, self.meta_cl_np.ravel())
    # Per-GPU drive map: copy c's RAID-0 stripe drive index -> disks0[g] index
    dmap_buf = MultiBuffer(self.devs, self.C * nd * 4) if G > 1 else Buffer(self.devs[0], self.C * nd * 4)
    for g, b in enumerate(dmap_buf.bufs if isinstance(dmap_buf, MultiBuffer) else [dmap_buf]):
      dm = np.zeros((self.C, nd), np.int32)
      for c, (_, dks, _) in enumerate(copies):
        for s_idx, dname in enumerate(dks[g]): dm[c, s_idx] = disks0[g].index(dname)
      _copyin(b, dm.ravel())
    self.drv_map = Tensor(UOp.from_buffer(dmap_buf, dtypes.int32))

  def set_params(self, io, enabled:bool=True):
    key = (float(io.tau), float(io.tauc), float(io.beta), float(io.decay), float(io.kmin), float(io.big), float(io.tail),
           bool(enabled), float(getattr(io, "pf", 0)), float(getattr(io, "pf_tail", 0)), float(getattr(io, "fill", 0)),
           float(getattr(io, "renorm", 0)))
    if self._last_params == key: return
    self._last_params = key
    arr = np.array([*key[:7], 1.0 if enabled else 0.0, *key[8:]], np.float32)
    _upload(self.params, arr)

  def sync_from_host(self, state:dict[str, np.ndarray]):
    ex = state["expert_in"].astype(np.int32, copy=False)
    fr = state["freq"].astype(np.float32, copy=False)
    sf = np.full(self.slots, -1.0, np.float32)
    occ = ex >= 0
    if occ.any(): sf[occ] = fr[ex[occ]]
    _upload(self.slot_of, state["slot_of"].astype(np.int32, copy=False))
    _upload(self.expert_in, ex)
    _upload(self.freq, fr)
    _upload(self.slot_freq, sf)
    _upload(self.mask, state["mask"].astype(np.uint8, copy=False))
    _upload(self.pf_any_miss, np.zeros(2, np.uint32))
    _upload(self.pf_inflight, np.zeros(1 + 3 * max(PF_INFLIGHT_CAP, self.K * self.T_max), np.int32))

  def sync_to_host(self, state:dict[str, np.ndarray]):
    _download(self.slot_of, state["slot_of"])
    ex = np.empty(self.slots, np.int32)
    _download(self.expert_in, ex)
    state["expert_in"][:] = ex
    _download(self.freq, state["freq"])

  def read_stats(self, io):
    st = np.empty(8, np.uint64)
    _download(self.stats, st)
    io.refs, io.hits, io.misses, io.bytes, io.guesses, io.fills = int(st[0]), int(st[1]), int(st[2]), int(st[3]), int(st[4]), int(st[5])

  def begin_graph(self, pool_uop:UOp):
    self._pool_uop = pool_uop
    self._chain = {
      "slot_of": self.slot_of.uop, "expert_in": self.expert_in.uop, "freq": self.freq.uop, "slot_freq": self.slot_freq.uop,
      "stats": self.stats.uop, "nv": self.nv_state.uop, "miss": self.any_miss.uop,
      "pf_nv": self.pf_nv_state.uop, "pf_miss": self.pf_any_miss.uop, "pf_inflight": self.pf_inflight.uop, "skip_buf": self.skip_buf.uop,
      "p1": self.part1.uop, "p2": self.part2.uop, "eids": self.eids.uop, "w_all": self.w_all.uop,
      "umap1": self.umap1.uop, "umap2": self.umap2.uop,
      "miss_q": self.miss_q.uop, "pool": pool_uop,
      **{f"sq{d}": self.sqs[d].uop for d in range(self.nd)},
      **{f"sq_db{d}": self.sq_dbs[d].uop for d in range(self.nd)},
      **{f"cq_db{d}": self.cq_dbs[d].uop for d in range(self.nd)},
      **{f"pf_sq{d}": self.pf_sqs[d].uop for d in range(self.nd)},
      **{f"pf_sq_db{d}": self.pf_sq_dbs[d].uop for d in range(self.nd)},
      **{f"pf_cq_db{d}": self.pf_cq_dbs[d].uop for d in range(self.nd)},
    }

  def last_umaps(self, T:int) -> tuple[Tensor, Tensor]:
    sz = 2 + 7 * self.K * T
    return Tensor(self._chain["umap1"])[:sz], Tensor(self._chain["umap2"])[:sz]

  def plan_layer(self, li:int, T:int, logits:Tensor, bias:Tensor, pool_uop:UOp|None=None,
                 next_bias:Tensor|None=None) -> tuple[Tensor, Tensor, Tensor, Tensor, UOp]:
    """Run demand-only 256-thread plan_and_enqueue and immediately ring demand sq_db (qid=1) without stalling on previous layer's prefetch.
    In-flight prefetch hits are routed to part2 so part1 + shared overlap with both demand (qid=1) and previous prefetch (qid=2)."""
    self.begin_graph(pool_uop if pool_uop is not None else self._pool_uop)
    ch, ND = self._chain, self.nd
    N = self.K * T
    max_wave_sqes = 56
    fxn = _make_plan_fxn(self.L, self.E, self.K, T, self.C, self.slots, ND, self.part >> 12, self.lba_shift, self.is_amd, max_wave_sqes)
    li_u = self.layer_ids.uop[li:li + 1]
    lg_u = logits.reshape(-1).uop
    nb_u = (bias if next_bias is None else next_bias).reshape(-1).uop
    self._last_logits, self._last_nb = lg_u, nb_u
    srcs:list[UOp] = [lg_u, bias.reshape(-1).uop, ch["slot_of"], ch["expert_in"], ch["freq"], self.mask.uop,
                      self.params.uop, ch["stats"], self.meta_cl.uop, self.drv_map.uop, ch["nv"], ch["miss"]]
    if ND > 0:
      assert self.prp is not None
      srcs += ([self.prp.uop, ch["miss_q"]] + [ch[f"sq{d}"] for d in range(ND)] + [ch[f"sq_db{d}"] for d in range(ND)]
               + [ch["pf_miss"], ch["pf_inflight"], ch["skip_buf"]])
    srcs += [ch["p1"], ch["p2"], ch["eids"], ch["w_all"], ch["umap1"], ch["umap2"], ch["slot_freq"], li_u]
    outs = UOp.custom_kernel(*srcs, fxn=fxn)
    ch["slot_of"], ch["expert_in"], ch["freq"] = outs[2], outs[3], outs[4]
    ch["stats"], ch["nv"], ch["miss"] = outs[7], outs[10], outs[11]
    off = 17 + 2 * ND if ND > 0 else 12
    if ND > 0:
      ch["miss_q"] = outs[13]
      for d in range(ND): ch[f"sq{d}"], ch[f"sq_db{d}"] = outs[14 + d], outs[14 + ND + d]
      ch["pf_miss"], ch["pf_inflight"], ch["skip_buf"] = outs[14 + 2 * ND], outs[15 + 2 * ND], outs[16 + 2 * ND]
    ch["p1"], ch["p2"], ch["eids"], ch["w_all"], ch["umap1"], ch["umap2"], ch["slot_freq"] = outs[off:off + 7]
    return (Tensor(ch["p1"])[:2 * self.C * N], Tensor(ch["p2"])[:2 * self.C * N],
            Tensor(ch["eids"])[:N], Tensor(ch["w_all"])[:N], ch["miss"])

  def wait_and_run_part2(self, li:int, T:int, y1:Tensor, run_part2, *overlap_deps:Tensor,
                         y1_inplace:bool=False, inplace_part2:bool=False) -> Tensor:
    """After part1 + shared: (1) single merged wait drains prev-layer prefetch (qid=2, when pf_need_wait) + demand misses (qid=1)
    with direct in-kernel CQ doorbells; (2) GL2 invalidate + part2 GEMV (early-exits when umap2[0]==0);
    (3) enqueue next-layer background prefetch (qid=2) with direct in-kernel SQ doorbells."""
    ch, ND = self._chain, self.nd
    if ND == 0 or not self.is_amd: return y1
    assert self.y_buf_uop is not None and self.y_buf_raw is not None
    N = self.K * T
    if y1_inplace:
      y1_w = y1
    else:
      yb = Tensor(self.y_buf_uop)[:, :N] if len(self.devs) > 1 else Tensor(self.y_buf_uop)[:N]
      if y1.shape != yb.shape: yb = yb.reshape(y1.shape)
      y1_w = yb.assign(y1.cast(yb.dtype))
    # 1) Single merged NVMe CQ wait for prev-layer prefetch (qid=2) + demand misses (qid=1), ringing cq_db directly in-kernel
    pf_flag = ch["pf_miss"].after(y1_w.uop, *(d.uop for d in overlap_deps))
    wb_outs = UOp.custom_kernel(ch["pf_nv"], pf_flag, ch["nv"],
                                *(c.uop for c in self.pf_cqs), *(ch[f"pf_cq_db{d}"] for d in range(ND)),
                                *(c.uop for c in self.cqs), *(ch[f"cq_db{d}"] for d in range(ND)),
                                fxn=_make_wait_both_fxn(ND))
    ch["pf_nv"], ch["pf_miss"], ch["nv"] = wb_outs[0], wb_outs[1], wb_outs[2]
    for d in range(ND): ch[f"pf_cq_db{d}"], ch[f"cq_db{d}"] = wb_outs[3 + ND + d], wb_outs[3 + 3 * ND + d]
    u_cur = ch["nv"]
    max_sqes_per_exp = ceildiv(ceildiv(self.max_expert_bytes, STRIPE) + 1, ND)
    n_extra_waves = max(0, ceildiv(N * max_sqes_per_exp, max(1, 56 - max_sqes_per_exp)) - 1) if N * max_sqes_per_exp > 56 else 0
    if n_extra_waves > 0:
      assert self.prp is not None
      w2_fxn = _make_wave2_fxn(self.L, self.E, N, ND, self.part >> 12, self.lba_shift)
      for _ in range(n_extra_waves):
        w2_outs = UOp.custom_kernel(self.meta_cl.uop, self.drv_map.uop, ch["nv"], self.prp.uop, ch["miss_q"],
                                    *[ch[f"sq{d}"] for d in range(ND)], *[ch[f"sq_db{d}"] for d in range(ND)],
                                    ch["stats"], ch["miss"].after(u_cur), self.layer_ids.uop[li:li + 1], fxn=w2_fxn)
        ch["nv"], ch["miss_q"], ch["stats"], ch["miss"] = w2_outs[2], w2_outs[4], w2_outs[5 + 2 * ND], w2_outs[6 + 2 * ND]
        for d in range(ND): ch[f"sq{d}"], ch[f"sq_db{d}"] = w2_outs[5 + d], w2_outs[5 + ND + d]
        w2_wait = UOp.custom_kernel(ch["nv"], ch["miss"], *(c.uop for c in self.cqs),
                                    *(ch[f"cq_db{d}"] for d in range(ND)), fxn=_make_wait_fxn(ND))
        ch["nv"] = w2_wait[0]
        for d in range(ND): ch[f"cq_db{d}"] = w2_wait[2 + ND + d]
        u_cur = ch["nv"]
    # 2) Single GL2 invalidate + part2 GEMV (early-exits immediately on umap2[0] == 0)
    mb = UOp.native("memory_barrier").call(ch["pool"], u_cur, ch["pf_nv"])
    ch["pool"] = ch["pool"].after(mb)
    if inplace_part2:
      y_after = run_part2(mb, Tensor(y1_w.uop.after(mb)))
    else:
      y2 = run_part2(mb)
      y_after = Tensor(y1_w.uop).assign(Tensor(y1_w.uop) + y2.cast(dtypes.float32))

    # 3) Plan & ring next layer's background prefetch (qid=2) AFTER part2 (zero umap2 pinning, direct in-kernel doorbells!)
    if self.E <= 1024:
      assert self.prp is not None
      pf_fxn = _make_pf_plan_fxn(self.L, self.E, self.K, T, self.C, self.slots, ND, self.part >> 12, self.lba_shift, 56)
      pf_srcs:list[UOp] = [self._last_logits, self._last_nb, ch["slot_of"].after(y_after.uop), ch["expert_in"], ch["freq"], self.mask.uop,
                           self.params.uop, ch["stats"], self.meta_cl.uop, self.drv_map.uop, self.prp.uop, ch["pf_nv"], ch["pf_miss"],
                           ch["pf_inflight"], ch["skip_buf"], ch["slot_freq"],
                           *[ch[f"pf_sq{d}"] for d in range(ND)], *[ch[f"pf_sq_db{d}"] for d in range(ND)], self.layer_ids.uop[li:li + 1]]
      pf_outs = UOp.custom_kernel(*pf_srcs, fxn=pf_fxn)
      ch["slot_of"], ch["expert_in"], ch["stats"] = pf_outs[2], pf_outs[3], pf_outs[7]
      ch["pf_nv"], ch["pf_miss"], ch["pf_inflight"], ch["slot_freq"] = pf_outs[11], pf_outs[12], pf_outs[13], pf_outs[15]
      for d in range(ND): ch[f"pf_sq{d}"], ch[f"pf_sq_db{d}"] = pf_outs[16 + d], pf_outs[16 + ND + d]

    if inplace_part2:
      return y_after.reshape((len(self.devs), self.K * self.T_max, self.lat))[:, :N] if len(self.devs) > 1 else \
        y_after.reshape((self.K * self.T_max, self.lat))[:N]
    return y_after.cast(y1.dtype) if y1.dtype != y_after.dtype else y_after

  def anchor_pf(self, t:Tensor) -> Tensor:
    return Tensor(t.uop.after(self._chain["pf_nv"])) if (self.nd > 0 and self.is_amd and self.E <= 1024 and "pf_nv" in self._chain) else t
