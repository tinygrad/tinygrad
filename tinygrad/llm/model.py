from __future__ import annotations
import copy, enum, functools, itertools, json, math, pathlib, re
from dataclasses import dataclass, replace
from typing import Callable, cast
from tinygrad import Tensor, nn, UOp, TinyJit, getenv, function, dtypes, Device, Context
from tinygrad.dtype import AddrSpace, DType, least_upper_dtype
from tinygrad.llm.gguf import gguf_parse, gguf_shard, GGUFPackedTable, _GGML_QUANT, _GGML_NATIVE, find_packed
from tinygrad.llm.hf import hf_load
from tinygrad.renderer.cstyle import HIPRenderer
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, resolve, smax, ssimplify, sint
from tinygrad.helpers import SLOP, unwrap, round_up, ceildiv, get_child, prod, dedup

StartPos = tuple[int|UOp, ...]
Sublayer = Callable[[Tensor], tuple[Tensor, Tensor|None]]

# ***** optional custom AMD UIR kernel speedups (falls back to pure tinygrad when disabled/unsupported) *****

_QUANT_TYPES = frozenset((8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 39, 40))

@functools.cache
def _amd_target_cached(device:str|tuple[str, ...]|None) -> tuple[int, ...]|None:
  dev = device[0] if isinstance(device, tuple) else device
  if dev is None or dev.split(":")[0] != "AMD": return None
  with Context(ALLOW_DEVICE_USAGE=1):
    t = getattr(Device[dev], "target", None)
    return tuple(int(x) for x in t) if t is not None and t[0] in (9, 11, 12) and isinstance(Device[dev].renderer, HIPRenderer) else None

def _amd_target(device:str|tuple[str, ...]|None) -> tuple[int, ...]|None: return _amd_target_cached(device) if SLOP else None
def amd_custom_kernels_supported(device:str|tuple[str, ...]|None) -> bool: return _amd_target(device) is not None
def _is_rdna4(device:str|tuple[str, ...]|None) -> bool: return (t := _amd_target(device)) is not None and t[0] == 12
def ordered_expert_sum_supported(device:str|tuple[str, ...]|None) -> bool: return _is_rdna4(device)

def mxfp4_unique_gemv(pool:Tensor, xq:Tensor, xd:Tensor, slots:Tensor, live:Tensor, out_features:int, in_features:int,
                      stride:int, offset:int, max_per_u:int) -> Tensor|None:
  if (t := _amd_target(pool.device)) is None or t[0] == 9: return None
  ndev = int(pool.shape[0]) // int(pool.uop.shard_shape[0]) if pool.uop.axis == 0 else 1
  n, x_rows, chunks = int(slots.shape[0]), int(xq.uop.max_shard_shape[0]), (in_features // 32 + 31) // 32
  if not (1 < n <= 64 and out_features % 16 == 0 and in_features % 32 == 0): return None
  out_shape = (1, n, out_features, chunks) if ndev > 1 else (n, out_features, chunks)
  raw_bytes = int(prod(int(d) for d in pool.uop.max_shard_shape))
  res = _run_kernel("amd_mxfp4_unique_gemv", (n, out_features, chunks), pool.device, pool, xq, xd, slots, live,
                    axis=0 if ndev > 1 else None, n=n, x_rows=x_rows, out_features=out_features, in_features=in_features,
                    stride=stride, offset=offset, chunks=chunks, raw_bytes=raw_bytes, max_per_u=max_per_u)
  return None if res is None else res.reshape((ndev, n, out_features, chunks) if ndev > 1 else out_shape)

def iq2_xs_unique_gemv(pool:Tensor, xq:Tensor, xd:Tensor, slots:Tensor, live:Tensor, out_features:int, in_features:int,
                       stride:int, offset:int, max_per_u:int) -> Tensor|None:
  if (t := _amd_target(pool.device)) is None or t[0] == 9: return None
  ndev = int(pool.shape[0]) // int(pool.uop.shard_shape[0]) if pool.uop.axis == 0 else 1
  n, x_rows, chunks = int(slots.shape[0]), int(xq.uop.max_shard_shape[0]), (in_features // 32 + 31) // 32
  if not (1 < n <= 64 and out_features % 16 == 0 and in_features % 256 == 0 and stride % 2 == 0 and offset % 2 == 0): return None
  out_shape = (1, n, out_features, chunks) if ndev > 1 else (n, out_features, chunks)
  raw_words = int(prod(int(d) for d in pool.uop.max_shard_shape))
  res = _run_kernel("amd_iq2_xs_unique_gemv", (n, out_features, chunks), pool.device, pool, xq, xd, slots, live, _iq_lut(17, pool.device),
                    axis=0 if ndev > 1 else None, n=n, x_rows=x_rows, out_features=out_features, in_features=in_features,
                    stride=stride, offset=offset, chunks=chunks, raw_words=raw_words, max_per_u=max_per_u)
  return None if res is None else res.reshape((ndev, n, out_features, chunks) if ndev > 1 else out_shape)

def dual_mxfp4_iq2_xs_unique_gemv(pool0:Tensor, pool1:Tensor, xq:Tensor, xd:Tensor, slots0:Tensor, live0:Tensor, slots1:Tensor, live1:Tensor,
                                  out_features:int, in_features:int, stride0:int, offset0:int, stride1:int, offset1:int,
                                  max_per_u:int) -> Tensor|None:
  if (t := _amd_target(pool0.device)) is None or t[0] == 9: return None
  ndev = int(pool0.shape[0]) // int(pool0.uop.shard_shape[0]) if pool0.uop.axis == 0 else 1
  n, x_rows, chunks = int(slots0.shape[0]), int(xq.uop.max_shard_shape[0]), (in_features // 32 + 31) // 32
  if not (1 < n <= 128 and out_features % 16 == 0 and in_features % 256 == 0 and stride1 % 2 == 0 and offset1 % 2 == 0): return None
  out_shape = (1, n, out_features, chunks) if ndev > 1 else (n, out_features, chunks)
  raw_bytes = int(prod(int(d) for d in pool0.uop.max_shard_shape))
  raw_words = int(prod(int(d) for d in pool1.uop.max_shard_shape))
  res = _run_kernel("amd_dual_mxfp4_iq2_xs_unique_gemv", (n, out_features, chunks), pool0.device, pool0, pool1, xq, xd,
                    slots0, live0, slots1, live1, _iq_lut(17, pool0.device), axis=0 if ndev > 1 else None,
                    n=n, x_rows=x_rows, out_features=out_features, in_features=in_features,
                    stride0=stride0, offset0=offset0, stride1=stride1, offset1=offset1,
                    chunks=chunks, raw_bytes=raw_bytes, raw_words=raw_words, max_per_u=max_per_u)
  return None if res is None else res.reshape((ndev, n, out_features, chunks) if ndev > 1 else out_shape)

def expert_mxfp4_fp8(pool:Tensor, x:Tensor, tslot:Tensor, xrow:Tensor, out:Tensor, out_features:int, in_features:int,
                     stride:int, offset:int, use_xrow:bool, act_scale:float=0.0) -> Tensor|None:
  if not _is_rdna4(pool.device) or out_features % 128 != 0 or in_features % 128 != 0 or stride % 4 != 0 or offset % 4 != 0: return None
  ndev = int(pool.shape[0]) // int(pool.uop.shard_shape[0]) if pool.uop.axis == 0 else 1
  n_tiles, x_rows = int(tslot.shape[0]), int(x.uop.max_shard_shape[0])
  raw_bytes = int(prod(int(d) for d in pool.uop.max_shard_shape))
  if (kern := _prep_kernel("rdna4_expert_mxfp4_fp8", pool.device, n_tiles=n_tiles, x_rows=x_rows, out_features=out_features,
                           in_features=in_features, stride=stride, offset=offset, raw_bytes=raw_bytes,
                           use_xrow=int(use_xrow), act_scale=float(act_scale))) is None: return None
  x_in = x.half().contiguous()
  p_u8 = pool if pool.dtype == dtypes.uint8 else pool.bitcast(dtypes.uint8)
  res = _call_kernel(kern, (out.uop,), p_u8, x_in, tslot.cast(dtypes.int32), xrow.cast(dtypes.int32))[0]
  return res.reshape(ndev, n_tiles * 64, out_features) if ndev > 1 else res

def expert_mxfp4_fp8_down(pool:Tensor, x:Tensor, tslot:Tensor, entries:Tensor, out_q4:Tensor, out_qh:Tensor, out_sc:Tensor,
                          out_features:int, in_features:int, stride:int, offset:int, K:int, C:int, W:int) -> tuple[Tensor, Tensor, Tensor]|None:
  if not _is_rdna4(pool.device) or out_features % 128 != 0 or in_features % 128 != 0 or stride % 4 != 0 or offset % 4 != 0: return None
  if W % 4 != 0 or C % 4 != 0: return None
  x_in = x.reshape(-1, in_features).half().contiguous()
  n_tiles, x_rows = int(tslot.shape[0]), int(x_in.uop.max_shard_shape[0])
  raw_bytes = int(prod(int(d) for d in pool.uop.max_shard_shape))
  if (kern := _prep_kernel("rdna4_expert_mxfp4_fp8_down", pool.device, n_tiles=n_tiles, x_rows=x_rows, out_features=out_features,
                           in_features=in_features, stride=stride, offset=offset, raw_bytes=raw_bytes,
                           K=K, C=C, W_q=W // 4)) is None: return None
  p_u8 = pool if pool.dtype == dtypes.uint8 else pool.bitcast(dtypes.uint8)
  rq4, rqh, rsc = _call_kernel(kern, (out_q4.uop, out_qh.uop, out_sc.uop), p_u8, x_in, tslot.cast(dtypes.int32), entries.cast(dtypes.int32))
  return rq4, rqh, rsc

def ergo_gather_mxfp8(down:Tensor, pos:Tensor, out_q4:Tensor, out_qh:Tensor, out_sc:Tensor,
                      K:int, C:int, W:int) -> tuple[Tensor, Tensor, Tensor]|None:
  # down: (G, R, D) f16 sharded on axis 0; pos: (W*K,) i32 replicated -> ((G, W*K, D//2) u8, (G, W*K, D//32) u32, (G, W*K, D//32) f16)
  if not amd_custom_kernels_supported(down.device) or down.dtype != dtypes.half or W % 4 != 0 or C % 4 != 0: return None
  G, R, D = int(down.shape[0]), int(down.shape[1]), int(down.shape[2])
  if D % 256 != 0: return None
  if (kern := _prep_kernel("amd_ergo_gather_mxfp8", down.device, R=R, W=W, K=K, C=C, D=D)) is None: return None
  rq4, rqh, rsc = _call_kernel(kern, (out_q4.uop, out_qh.uop, out_sc.uop),
                               down.reshape(-1, D).contiguous(), pos.cast(dtypes.int32).reshape(W * K).contiguous())
  return rq4.reshape(G, W * K, D // 2), rqh.reshape(G, W * K, D // 32), rsc.reshape(G, W * K, D // 32)

def scatter_peers(p:Tensor, rows:int|None=None) -> list[Tensor]:
  # Direct 3-peer P2P copy of p (G, W, ...), skipping local own copy (ZERO assign/own copy when p is already a sharded buffer!).
  devs, S = cast(tuple[str, ...], p.device), p.shape[1:]
  n, size = len(devs), S[0] // len(devs)
  rest, kept = tuple((0, s) for s in S[1:]), size if rows is None else rows
  u = p.uop
  while u.op is Ops.RESHAPE: u = u.src[0]
  local = _per_device(Tensor(u) if u.op is Ops.UNSHARD else Tensor.empty(*p.shape, dtype=p.dtype, device=devs, axis=0).assign(p))
  def part(j:int, i:int) -> UOp: return local.mselect(j).reshape(S).shrink(((i * size, i * size + kept), *rest))
  return [Tensor(UOp.mstack(*[part((t + k) % n, t).copy_to_device(devs[t]) for t in range(n)]).unshard(0)) for k in range(1, n)]

def ergo_rmsnorm_fp8(bank:Tensor, norm_w:Tensor, s_idx:UOp|int, c0_q:int, rows:int, eps:float) -> tuple[Tensor, Tensor]|None:
  if not amd_custom_kernels_supported(bank.device) or bank.dtype != dtypes.bfloat16: return None
  G, W_q, S, D = int(bank.shape[1]), int(bank.uop.max_shard_shape[2]), int(bank.shape[3]), int(bank.shape[4])
  if D > 8192 or D % 1024 != 0: return None
  if (kern := _prep_kernel("amd_ergo_rmsnorm_fp8", bank.device, rows=rows, c0_q=c0_q, W_q=W_q, S=S, D=D, eps=float(eps))) is None: return None
  out_fp8 = UOp.alloc((rows, D), dtypes.fp8e4m3, device=bank.device, axis=0)
  out_sc = UOp.alloc((rows,), dtypes.half, device=bank.device, axis=0)
  s_u = s_idx if isinstance(s_idx, UOp) else UOp.const(int(s_idx))
  rf, rs = _call_kernel(kern, (out_fp8, out_sc), bank[0].reshape(-1, S, D), norm_w.float().contiguous(), s_u)
  return rf.reshape(1, G * rows, D), rs.reshape(1, G * rows, 1)

def ergo_quant_fp8_row(x:Tensor, C:int, live:UOp|int) -> tuple[Tensor, Tensor]|None:
  # x: (G, 1, live, D) sharded on axis 0 -> ((G, C, D) fp8e4m3, (G, C) half) sharded on axis 0, zero-padded past live!
  if not amd_custom_kernels_supported(x.device): return None
  G, D = int(x.shape[0]), int(x.shape[-1])
  if D > 8192 or D % 1024 != 0: return None
  if (kern := _prep_kernel("amd_ergo_quant_fp8_row", x.device, C=C, D=D)) is None: return None
  x_pad = x[:, 0].pad_to((G, C, D)).half().contiguous()
  out_fp8 = UOp.alloc((C, D), dtypes.fp8e4m3, device=x.device, axis=0)
  out_sc = UOp.alloc((C,), dtypes.half, device=x.device, axis=0)
  lv = live if isinstance(live, UOp) else UOp.const(int(live))
  rf, rs = _call_kernel(kern, (out_fp8, out_sc), x_pad.reshape(-1, D), lv)
  return rf.reshape(G, C, D), rs.reshape(G, C)

def ergo_attn_post_fused(bank:Tensor, a_steps:list[Tensor], sc_steps:list[Tensor], post_nw:Tensor, rg_w:Tensor, ffn_nw:Tensor,
                         s_idx:UOp|int, c0_q:int, eps:float) -> tuple[Tensor, Tensor, Tensor]|None:
  if len(a_steps) != 4 or len(sc_steps) != 4 or not amd_custom_kernels_supported(bank.device) or bank.dtype != dtypes.bfloat16: return None
  G, W_q, S, D = int(bank.shape[1]), int(bank.uop.max_shard_shape[2]), int(bank.shape[3]), int(bank.shape[4])
  rows = int(a_steps[0].uop.max_shard_shape[0])
  if G != 4 or D > 8192 or D % 1024 != 0: return None
  if (kern := _prep_kernel("amd_ergo_attn_post_fused", bank.device, rows=rows, c0_q=c0_q, W_q=W_q, S=S, D=D, eps=float(eps))) is None: return None
  out_fp8 = UOp.alloc((rows, D), dtypes.fp8e4m3, device=bank.device, axis=0)
  out_sc = UOp.alloc((rows,), dtypes.half, device=bank.device, axis=0)
  s_u = s_idx if isinstance(s_idx, UOp) else UOp.const(int(s_idx))
  bk_o, rf, rs = _call_kernel(kern, (bank[0].reshape(-1, S, D).uop, out_fp8, out_sc),
                              *(a.reshape(-1, D).contiguous() for a in a_steps),
                              *(sc.reshape(-1).contiguous() for sc in sc_steps),
                              post_nw.float().contiguous(), rg_w.float().contiguous(), ffn_nw.float().contiguous(), s_u)
  return bk_o.reshape(1, G, W_q, S, D), rf.reshape(1, G * rows, D), rs.reshape(1, G * rows, 1)

def ergo_post_fused(bank:Tensor, s0:Tensor, s_peers:list[Tensor], qh0:Tensor, qh_peers:list[Tensor], sc0:Tensor, sc_peers:list[Tensor],
                    own_sel:Tensor, own_w:Tensor, exp_norm:Tensor, sh0:Tensor, sh_peers:list[Tensor], shexp_nw:Tensor,
                    post_nw:Tensor, rg_w:Tensor, gpu_id:Tensor, s_idx:UOp|int,
                    eps:float, routed_scale:float, inv_s:float) -> Tensor|None:
  # Fused 4-GPU Q5_32 routed + 4-GPU half shared sum + RMSNorms + ResidualGate + in-place bank update at stream s_idx!
  if len(s_peers) != 3 or len(qh_peers) != 3 or len(sc_peers) != 3 or len(sh_peers) != 3 or not amd_custom_kernels_supported(s0.device): return None
  G, rows, K, D_h = (int(x) for x in s_peers[0].shape)
  D = D_h * 2
  W_q, S, E = int(bank.uop.max_shard_shape[2]), int(bank.shape[3]), int(exp_norm.shape[0])
  if G != 4 or D > 8192 or D % 1024 != 0 or bank.dtype != dtypes.bfloat16: return None
  if (kern := _prep_kernel("amd_ergo_post_fused", s0.device, rows=rows, W_q=W_q, S=S, K=K, D=D, E=E,
                           eps=float(eps), routed_scale=float(routed_scale), inv_s=float(inv_s))) is None: return None
  en_bf16 = exp_norm if exp_norm.dtype == dtypes.bfloat16 else exp_norm.cast(dtypes.bfloat16).contiguous()
  s_u = s_idx if isinstance(s_idx, UOp) else UOp.const(int(s_idx))
  res = _call_kernel(kern, (bank[0].reshape(-1, S, D).uop,),
                     s0.reshape(-1, K, D_h), *(s.reshape(-1, K, D_h) for s in s_peers),
                     qh0.reshape(-1, K, D // 32), *(q.reshape(-1, K, D // 32) for q in qh_peers),
                     sc0.reshape(-1, K, D // 32), *(sc.reshape(-1, K, D // 32) for sc in sc_peers),
                     own_sel[0].cast(dtypes.int32).reshape(-1, K).contiguous(), own_w[0].float().reshape(-1, K).contiguous(),
                     en_bf16, sh0.reshape(-1, D).half(), *(sh.reshape(-1, D).half() for sh in sh_peers),
                     shexp_nw.float().contiguous(), post_nw.float().contiguous(), rg_w.float().contiguous(),
                     gpu_id.cast(dtypes.int32).reshape(-1), s_u)[0]
  return res.reshape(1, G, W_q, S, D)

def _shard_shape(shape:tuple[int, ...], axis:int|None, ndev:int) -> tuple[int, ...]:
  return tuple(s // ndev if i == axis else s for i, s in enumerate(shape))

@functools.cache
def _load_kernel(name:str) -> UOp|None:
  try:
    from slopkernels import get
    return get(name)
  except ImportError:
    if not (p := pathlib.Path(__file__).resolve().parent / "kernels" / f"{name}.uir").is_file(): return None
    from tinygrad.uop.uir import parse_uir
    with Context(SPEC=0): return parse_uir(p.read_text(encoding="utf-8"))

@functools.cache
def _get_kernel(name:str, **params:int|float) -> UOp|None:
  return None if (u := _load_kernel(name)) is None else u.specialize(**params)

def _prep_kernel(name:str, device:str|tuple[str, ...]|None, **params:int|float) -> UOp|None:
  if (kern := _get_kernel(name, **params)) is None: return None
  if kern.op is Ops.SINK and kern.arg is None:
    kern = kern.substitute({b: b.replace(src=b.src[:1] + UOp.device_range_src(device), arg=replace(b.arg, device=device))
                            for b in kern.toposort() if b.op is Ops.ALLOC and b.arg.device is None})
  return kern

def _call_kernel(kern:UOp, outs:tuple[UOp, ...], *args:Tensor|UOp) -> tuple[Tensor, ...]:
  params = {p.arg.slot: p for p in kern.toposort() if p.op is Ops.PARAM}
  subs, call_args, extra_args = {}, [], []
  next_slot = max(len(outs) + len(args), max(params, default=-1) + 1)
  for i, a in enumerate(args, len(outs)):
    if i not in params: call_args.append(UOp.const(0))
    elif isinstance(a, Tensor): call_args.append(a.uop)
    else:
      p = params[i]
      if p.addrspace is AddrSpace.ALU and a.op not in (Ops.PARAM, Ops.CONST):
        vs = dedup(u for u in a.toposort() if u.op is Ops.PARAM and u.addrspace is AddrSpace.ALU)
        if vs:
          # an expression of variables (e.g. start_pos + live) folded into the kernel: the first variable in p's slot, the others in new
          # slots after the args (else it's materialized into a buffer the kernel graph can't take as a scalar)
          m = {vs[0]: p.replace(arg=replace(p.arg, vmin_vmax=vs[0].arg.vmin_vmax))}
          for v in vs[1:]:
            m[v] = p.replace(arg=replace(p.arg, slot=next_slot, vmin_vmax=v.arg.vmin_vmax, name=f"{p.arg.name or 'arg'}{next_slot}"))
            extra_args.append(v)
            next_slot += 1
          subs[p], a = a.substitute(m), vs[0]
      call_args.append(a)
  if subs: kern = kern.substitute(subs)
  call = kern.call(*outs, *call_args, *extra_args)
  return tuple(Tensor(o.after(call)) for o in outs)

def _run_kernel(name:str, out_shape:tuple[int, ...], device:str|tuple[str, ...]|None,
                *args:Tensor|UOp, axis:int|None=None, dtype:DType=dtypes.float32, **params:int|float) -> Tensor|None:
  if (kern := _prep_kernel(name, device, **params)) is None: return None
  return _call_kernel(kern, (UOp.alloc(out_shape, dtype, device=device, axis=axis),), *args)[0]

def _unbind(v:int|UOp) -> int|UOp: return v.unbind_all()[0] if isinstance(v, UOp) else v

def _carry(t:Tensor, *vals:int|UOp) -> Tensor:
  return Tensor(t.uop.after(*binds)) if (binds:=dedup(u for v in vals if isinstance(v, UOp) for u in v.toposort() if u.is_bound_var)) else t

DECODE_THREADS = 1024
RES_PER, RES_MAX_STREAMS = 8, 14

def ordered_expert_sum(first:Tensor, second:Tensor, w1:Tensor, w2:Tensor, T:int) -> Tensor:
  peers, features = int(first.shape[0]), int(first.shape[-1])
  assert first.shape[1] == w1.shape[0] and second.shape[1] == w2.shape[0] and second.shape[-1] == features and features % 128 == 0
  assert first.uop.shard_shape[0] == second.uop.shard_shape[0] == 1 and w1.uop.axis is None and w2.uop.axis is None
  assert all(t.dtype == dtypes.float32 for t in (first, second, w1, w2))
  out_shape = (1, T, features) if first.uop.axis == 0 else (peers, T, features)
  return unwrap(_run_kernel("amd_ordered_expert_sum", out_shape, first.device,
                            first.contiguous(), second.contiguous(), w1.contiguous(), w2.contiguous(),
                            axis=first.uop.axis, width=T, features=features, k1=int(w1.shape[0]) // T, k2=int(w2.shape[0]) // T))

def res_mix_norm(xs:Tensor, wm:Tensor, wn:Tensor, eps:float, norm_eps:float, count:UOp|None=None, rows:tuple[int|UOp, int]|None=None) -> Tensor:
  B, T, streams, dim = cast(tuple[int, int, int, int], xs.shape)
  assert 1 <= streams <= RES_MAX_STREAMS and dim % (RES_PER * 32) == 0 and dim <= RES_PER * 32**2 and (rows is None or B == 1)
  split = len(xs.device) if xs.uop.axis == 1 and isinstance(xs.device, tuple) else 1
  start, n = rows or (0, T // split)
  assert split == 1 or isinstance(n, int)
  N = n if isinstance(n, int) else n.vmax
  xs_in = xs if xs.dtype in (dtypes.half, dtypes.float32) else xs.float()
  dt = "f16" if xs_in.dtype == dtypes.half else "f32"
  cnt_u = UOp.const(streams, dtypes.int32) if count is None else count
  start_u = start if isinstance(start, UOp) else UOp.const(int(start))
  y = unwrap(_run_kernel(f"amd_res_mix_norm_{dt}", (B, N, dim), xs.device,
                         wm.float().contiguous(), wn.float().contiguous(), _carry(xs_in.contiguous(), start, n, *([] if count is None else [count])),
                         cnt_u, start_u, axis=1 if split > 1 else None, tokens=B * N, streams=streams, dim=dim,
                         total_rows=B * (T // split), eps=float(eps), norm_eps=float(norm_eps)))
  return y if isinstance(n, int) else y[:, :n]

def indexer_scores(q:Tensor, keys:Tensor, w:Tensor, start:int|UOp, valid:int|UOp) -> Tensor:
  B, T, H, D = cast(tuple[int, int, int, int], q.shape)
  q, w = q.pad((None, None, (0, -H % 16), None)), w.pad((None, None, (0, -H % 16)))
  H, N = H + -H % 16, round_up(cast(int, keys.shape[1]), DECODE_THREADS)
  t = _amd_target(q.device)
  arch = t[0] if t is not None and t[0] in (11, 12) else 12
  keys_in = _carry(keys if keys.dtype == dtypes.half else keys.half().contiguous(), start, valid)
  return unwrap(_run_kernel("amd_indexer_scores", (B * T, N), q.device,
                            q.half().reshape(B * T, H, D).contiguous(), keys_in, w.float().reshape(B * T, H).contiguous(),
                            valid if isinstance(valid, UOp) else UOp.const(int(valid)),
                            start if isinstance(start, UOp) else UOp.const(int(start)),
                            rows=B * T, n_heads=H, head_dim=D, cache_len=int(keys.shape[1]), seq_len=T, arch=arch, out_n=N))

def topk_indices(scores:Tensor, k:int, valid:int|UOp) -> Tensor:
  R, N = cast(tuple[int, int], scores.shape)
  return unwrap(_run_kernel("amd_pool_index", (R, k), scores.device, _carry(scores.float().contiguous(), valid),
                            valid if isinstance(valid, UOp) else UOp.const(int(valid)), dtype=dtypes.int32, rows=R, cols=N, k=k))

def mla_topk_supported(device:str|tuple[str, ...]|None, values:int) -> bool:
  return amd_custom_kernels_supported(device) and values % 32 == 0

def flash_decode_ctx(q:Tensor, cache:Tensor, valid_kv_len:int|UOp, layer_idx:int, window:int=0,
                     valid_kv_offset:int=0) -> tuple[Tensor, Tensor]|None:
  if _amd_target(q.device) is None: return None
  q_in = q.half().contiguous()
  q_shard = tuple(int(d) for d in q_in.uop.max_shard_shape)
  sh_b, sh_h, sh_m, D = q_shard
  n_layers, _, _, sh_hkv, N_phys, _ = (int(d) for d in cache.uop.max_shard_shape)
  if not (1 <= sh_m <= 16 and D % 64 == 0 and 1 <= D <= 512 and 1 <= (group := sh_h // sh_hkv) <= 8 and N_phys % 64 == 0): return None
  eff_n = min(window, N_phys) if window > 0 else N_phys
  c_val = min(max(4, 64 // (sh_b * sh_m * sh_hkv)), 32, ceildiv(eff_n, 64))
  q_axis = q_in.uop.axis
  kern = _prep_kernel("amd_flash_decode_ctx", q_in.device, B=sh_b, H_KV=sh_hkv, G=group, d_blks=D // 64, n_blks=N_phys // 64,
                      C=c_val, q_len=sh_m, window=window, n_layers=n_layers, layer_idx=layer_idx, valid_kv_offset=valid_kv_offset)
  if kern is None: return None
  vkl = valid_kv_len if isinstance(valid_kv_len, UOp) else UOp.const(int(valid_kv_len))
  o_u = UOp.alloc(q_shard, dtypes.float32, device=q_in.device, axis=q_axis)
  lse_u = UOp.alloc((sh_b, sh_h, sh_m, 2), dtypes.float32, device=q_in.device, axis=q_axis)
  out, lse = _call_kernel(kern, (o_u, lse_u), q_in, cache, vkl)
  return out, lse

def mla_wmma_attention(q:Tensor, cache:Tensor, idx:Tensor|None, start:int|UOp, values:int, scale:float) -> Tensor:
  B, H, T, D = q.shape
  N, local_h = (T if isinstance(T, int) else T.vmax), int(q.uop.shard_shape[1]) if q.uop.axis == 1 else int(H)
  out_axis, idx_len = None if q.uop.axis is None else 1, int(idx.shape[2]) if idx is not None else 0
  if isinstance(start, UOp): cache = Tensor(cache.uop.after(start))
  idx_t = (idx.pad_to(idx.max_shape) if not isinstance(T, int) else idx).cast(dtypes.int32).contiguous() if idx is not None else \
    Tensor.empty(1, dtype=dtypes.int32, device=q.device)
  q_t = _carry(q.pad_to(q.max_shape).float().contiguous(), T)
  c_t = cache if cache.dtype == dtypes.half else cache.half().contiguous()
  kern = unwrap(_prep_kernel("amd_mla_wmma", q.device, batch=int(B), heads=local_h, seq_len=int(N), dim=int(D),
                             cache_len=int(cache.shape[2]), v_dim=values, idx_len=idx_len, split=1, scale=float(scale)))
  out_u = UOp.alloc((int(B) * int(N), local_h, values), dtypes.float32, device=q.device, axis=out_axis)
  stats_u = UOp.alloc((int(B) * int(N), local_h, 2), dtypes.float32, device=q.device, axis=out_axis)
  out = _call_kernel(kern, (out_u,), stats_u, q_t, c_t, idx_t,
                     start if isinstance(start, UOp) else UOp.const(int(start)),
                     B * T if isinstance(T, UOp) else UOp.const(int(B) * int(T)))[0]
  return out.reshape(B, N, H, values)[:, :T].transpose(1, 2)

def mla_topk_attention(q:Tensor, cache:Tensor, idx:Tensor|None, start:int|UOp, values:int, scale:float) -> Tensor:
  B, H, T, D = q.shape
  local_h = int(q.uop.shard_shape[1]) if q.uop.axis == 1 else int(H)
  wmma = _is_rdna4(q.device) and local_h <= 32 and int(D) % 64 == 0 and values % 128 == 0
  if wmma and q.max_shape[2] >= 16: return mla_wmma_attention(q, cache, idx, start, values, scale)
  assert isinstance(T, int)
  parts = 16 if wmma else 4 if int(B) * T > 8 else 32
  out_axis, idx_len = None if q.uop.axis is None else 1, int(idx.shape[2]) if idx is not None else 0
  if isinstance(start, UOp): cache = Tensor(cache.uop.after(start))
  idx_t = idx.cast(dtypes.int32).contiguous() if idx is not None else Tensor.empty(1, dtype=dtypes.int32, device=q.device)
  q_t, c_t = q.float().contiguous(), cache if cache.dtype == dtypes.half else cache.half().contiguous()
  start_u = start if isinstance(start, UOp) else UOp.const(int(start))
  p_u = UOp.alloc((int(B) * T, local_h, parts, values), dtypes.float32, device=q.device, axis=out_axis)
  s_u = UOp.alloc((int(B) * T, local_h, parts, 2), dtypes.float32, device=q.device, axis=out_axis)
  if wmma:
    kern = unwrap(_prep_kernel("amd_mla_wmma", q.device, batch=int(B), heads=local_h, seq_len=T, dim=int(D),
                               cache_len=int(cache.shape[2]), v_dim=values, idx_len=idx_len, split=parts, scale=float(scale)))
    partial, stats = _call_kernel(kern, (p_u, s_u), q_t, c_t, idx_t, start_u, UOp.const(int(B) * T))
  else:
    kern = unwrap(_prep_kernel("amd_mla_topk_partial", q.device, batch=int(B), heads=local_h, seq_len=T, dim=int(D),
                               cache_len=int(cache.shape[2]), parts=parts, v_dim=values, idx_len=idx_len, scale=float(scale)))
    partial, stats = _call_kernel(kern, (p_u, s_u), q_t, c_t, idx_t, start_u)
  out = unwrap(_run_kernel("amd_mla_combine", (int(B) * T, local_h, values), q.device, partial, stats,
                           axis=out_axis, rows=int(B) * T, heads=local_h, parts=parts, v_dim=values))
  return out.reshape(B, T, H, values).transpose(1, 2)

def kda_decode(q:Tensor, k:Tensor, v:Tensor, gate:Tensor, beta:Tensor, alpha:Tensor, conv_w:list[Tensor], dt_bias:Tensor, ssm_a:Tensor,
               norm_w:Tensor, start_pos:UOp, lb:float, eps:float, states:list[Tensor], src:list[Tensor]|None=None, token:int=0,
               z:tuple[Tensor, ...]=(), slot:int=0, src_slot:int=0) -> tuple[tuple[Tensor, ...], list[Tensor]]:
  T, inner, local = int(q.shape[1]), int(gate.shape[-1]), int(gate.uop.shard_shape[-1])
  if not z:
    z = (Tensor.empty(*q.shape[:2], inner, dtype=dtypes.half, device=q.device, axis=None if gate.uop.axis is None else 2),
         Tensor.empty(T, local // 32, 8, dtype=dtypes.uint32, device=q.device), Tensor.empty(T, local // 32, dtype=dtypes.float32, device=q.device),
         Tensor.empty(T, local // 32, 2, dtype=dtypes.float32, device=q.device))
  assert all(s.uop.has_buffer_identity(after_ok=True) for s in states), "KDA destinations must have buffer identities"
  in_place = 1 if src is None else 0
  if src is None: src_slot = slot
  state = states[0]
  if src is not None and state.uop.storage_base is src[0].uop.storage_base: state = src[0]
  hv, conv_r = int(norm_w.shape[0]), int(states[1].shape[1])
  local_h, slots = local // hv, int(state.shape[0]) if state.ndim == 5 else 1
  kern = unwrap(_prep_kernel("amd_kda_decode", q.device, heads=local_h, hv=hv, conv_r=conv_r, tokens=T, in_place=in_place,
                             slots=slots, lb=float(lb), eps=float(eps)))
  outs = (z[0].uop, z[1].uop, z[2].uop, z[3].uop, state.uop.after(start_pos), *(s.uop for s in states[1:]))
  def f32(t:Tensor) -> UOp: return t.uop if t.dtype == dtypes.float32 and t.uop.has_buffer_identity(after_ok=True) else t.float().contiguous().uop
  ins = (q, k, v, gate, beta, *conv_w, alpha, dt_bias, ssm_a, norm_w)
  src_st = states if src is None else src
  res = _call_kernel(kern, outs, *(f32(t) for t in ins), *(s.uop for s in src_st),
                     start_pos, UOp.const(token), UOp.const(slot), UOp.const(src_slot))
  return res[:4], list(res[4:8])

# ***** P2P mailbox collectives *****

AR_GROUPS, AR_WORDS, AR_TIMEOUT_MS, AR_TWO_SHOT = 64, 1024, 1000, 4096
AR_VALUES = {1: (dtypes.float32, dtypes.uint32), 2: (dtypes.half, dtypes.uint16)}
PARTIALS = [False]

@functools.cache
def _mailboxes(devs:tuple[str, ...]) -> tuple[Tensor, ...]:
  from tinygrad.device import Buffer, MultiBuffer
  N, nbytes = len(devs), AR_GROUPS * 2 * (len(devs) + 1) * AR_WORDS * 8
  def multi(bufs:list[Buffer], dtype) -> Tensor:
    (mb:=MultiBuffer.__new__(MultiBuffer)).bufs = bufs
    return Tensor(UOp.from_buffer(mb, dtype, devs))
  with Context(ALLOW_DEVICE_USAGE=1):
    own = [Buffer(d, nbytes, initial_value=bytes(nbytes)) for d in devs]
    counters = [Buffer(d, (AR_GROUPS + 1) * 4, initial_value=bytes(AR_GROUPS * 4) + i.to_bytes(4, "little")) for i, d in enumerate(devs)]
  return multi(counters, dtypes.int32), *(multi([own[(d + k) % N] for d in range(N)], dtypes.uint64) for k in range(N))

def _ar_shape(n:int) -> tuple[int, int]|None:
  for T, EP in (((128, 1),) if n <= 2048 else ()) + ((256, 1), (256, 2), (256, 4)):
    if n % (T * EP) == 0 and n // (T * EP) <= (AR_GROUPS if n <= 2048 else 24): return T, EP
  return next(((T, EP) for T, EP in ((256, 4), (128, 4), (64, 4), (128, 1)) if n % (T * EP) == 0 and n // (T * EP) <= AR_GROUPS), None)

def _mailbox_shape(x:Tensor, n:sint) -> tuple[int, int]|None:
  if not (isinstance(x.device, tuple) and isinstance(n, int) and amd_custom_kernels_supported(x.device) and _is_rdna4(x.device)): return None
  return _ar_shape(n)

def _sys(fmt:str, dtype, *src:UOp) -> UOp: return UOp.native(fmt, dtype=dtype, fmt=True).call(*src)

def _mailbox_words(x:Tensor, n:int, exact:bool) -> tuple[int, int, int]|None:
  return next(((*shape, w) for w in ((1,) if exact else (2, 1)) if n % w == 0 and (shape:=_mailbox_shape(x, n // w))), None)

def _words(epoch:UOp, vals:list[UOp], per_word:int) -> list[UOp]:
  dt, bits = AR_VALUES[per_word]
  return [functools.reduce(lambda w, v: (w << 32 // per_word) | v.cast(dt).bitcast(bits).cast(dtypes.uint64), reversed(vals[i:i + per_word]),
                           epoch.cast(dtypes.uint64)) for i in range(0, len(vals), per_word)]

def _values(epoch:UOp, words:list[UOp], per_word:int) -> list[UOp]:
  dt, bits = AR_VALUES[per_word]
  return [(w >> 32).cast(dtypes.uint32).eq(epoch).where((w >> 32 // per_word * j).cast(bits).bitcast(dt).float(), math.nan)
          for w in words for j in range(per_word)]

@functools.cache
def _allreduce_kernel(out:UOp, x:UOp, counter:UOp, *mb:UOp, n:int, T:int, EP:int, per_word:int) -> UOp:
  N, G, two_shot, dt = len(mb), n // (T * EP * per_word), n // per_word >= AR_TWO_SHOT, AR_VALUES[per_word][0]
  wg, t = UOp.range(G, 0, AxisType.GLOBAL), UOp.range(T, 1, AxisType.LOCAL)
  li = [t * EP + i for i in range(EP)]
  els = [(wg * T * EP + l) * per_word + j for l in li for j in range(per_word)]
  epoch, me = (counter[wg].load() + 1).cast(dtypes.uint32), counter[AR_GROUPS].load().cast(dtypes.weakint)
  deadline = _sys("__builtin_readsteadycounter()", dtypes.uint64, epoch) + AR_TIMEOUT_MS * 100000
  par = (epoch & 1).cast(dtypes.weakint)
  def reg(s:int|UOp, l:UOp) -> UOp: return ((wg * 2 + par) * (N + 1) + s) * AR_WORDS + l
  vals = [x.reshape(-1)[e].load().float().cast(dt).float() for e in els]
  def push(stores:list[UOp], after:UOp|None=None) -> UOp:
    fenced = _sys('__builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");', dtypes.void, UOp.const(0, dtypes.int).after(*stores))
    once = UOp.range((t < 32).where(1, 0).after(UOp.group(fenced, *([] if after is None else [after])).barrier()), next(UOp.unique_num),
                     AxisType.LOOP)
    return _sys('__builtin_amdgcn_fence(__ATOMIC_RELEASE, "");', dtypes.void, once).end(once).barrier()
  def poll(after:UOp, slots:list[UOp], waits:list[UOp]) -> list[UOp]:
    loop = UOp.loop(next(UOp.unique_num)).replace(src=(UOp(Ops.NOOP).after(after),))
    got = [_sys("__hip_atomic_load({0}, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)", dtypes.uint64, mb[0].after(loop).index(s)) for s in slots]
    stale = functools.reduce(lambda a, b: a | b, [w & (g >> 32).cast(dtypes.uint32).ne(epoch) for g, w in zip(got, waits)])
    words = UOp.alloc((len(slots),), dtypes.uint64, addrspace=AddrSpace.REG)
    kept = UOp.group(*[words[i].store(g) for i, g in enumerate(got)])
    words = words.after(kept.backedge(loop, stale & (_sys("__builtin_readsteadycounter()", dtypes.uint64, stale) < deadline)))
    return [words[i].load() for i in range(len(slots))]
  def ordered_sum(parts:list[UOp]) -> UOp: return functools.reduce(lambda a, b: a + b, parts)
  words = _words(epoch, vals, per_word)
  if not two_shot:
    sent = push([mb[k][reg(me, l)].store(w) for k in range(1, N) for l, w in zip(li, words)])
    got = poll(sent, [reg(s, l) for s in range(N) for l in li], [me.ne(s) for s in range(N) for _ in li])
    theirs = [_values(epoch, got[s * EP:(s + 1) * EP], per_word) for s in range(N)]
    stores = [out[e].store(ordered_sum([me.eq(s).where(v, theirs[s][i]) for s in range(N)])) for i, (e, v) in enumerate(zip(els, vals))]
  else:
    owner = (wg % N).cast(dtypes.weakint)
    k_owner, is_owner = (owner - me + N) % N, owner.eq(me)
    sent = push([mb[k][reg(me, l).valid(k_owner.eq(k))].store(w) for k in range(1, N) for l, w in zip(li, words)])
    got = poll(sent, [reg(s, l) for s in range(N) for l in li], [is_owner & me.ne(s) for s in range(N) for _ in li])
    theirs = [_values(epoch, got[s * EP:(s + 1) * EP], per_word) for s in range(N)]
    sums = [ordered_sum([me.eq(s).where(v, theirs[s][i]) for s in range(N)]) for i, v in enumerate(vals)]
    published = push([mb[k][reg(N, l).valid(is_owner)].store(w) for k in range(1, N) for l, w in zip(li, _words(epoch, sums, per_word))], sent)
    got = poll(published, [reg(N, l) for l in li], [is_owner.logical_not() for _ in li])
    stores = [out[e].store(is_owner.where(sm.cast(dt).float(), v)) for e, sm, v in zip(els, sums, _values(epoch, got, per_word))]
  done = counter.after(UOp.group(*stores).barrier())[wg.valid(t.eq(0))].store(epoch.cast(dtypes.int32))
  return UOp.group(*stores, done).end(wg, t).sink(arg=KernelInfo(name="allreduce", opts_to_apply=()))

def _per_device(x:Tensor) -> UOp:
  u = x.uop
  if u.op is Ops.UNSHARD: return u.src[0]
  assert u.op is Ops.AFTER and u.src[0].op is Ops.UNSHARD, f"not a split kernel output: {u.op}"
  return u.src[0].src[0].after(*u.src[1:])

def scatter(p:Tensor, rows:int|None=None) -> list[Tensor]:
  devs, S = cast(tuple[str, ...], p.device), p.shape[1:]
  n, size = len(devs), S[0] // len(devs)
  rest, kept = tuple((0, s) for s in S[1:]), size if rows is None else rows
  p = p.cast(dtypes.half if p.dtype == dtypes.float32 and amd_custom_kernels_supported(p.device) else p.dtype)
  u = p.uop
  while u.op is Ops.RESHAPE: u = u.src[0]
  local = _per_device(Tensor(u) if u.op is Ops.UNSHARD else Tensor.empty(*p.shape, dtype=p.dtype, device=devs, axis=0).assign(p))
  def part(j:int, i:int) -> UOp: return local.mselect(j).reshape(S).shrink(((i * size, i * size + kept), *rest))
  own = Tensor(local.reshape(S)._shard(0, UOp.range(n, 0, AxisType.DEVICE)).shrink(((0, kept), *rest)).unshard(0))
  return [own, *(Tensor(UOp.mstack(*[part((t + k) % n, t).copy_to_device(devs[t]) for t in range(n)]).unshard(0)) for k in range(1, n))]

def ring_sum(steps:list[Tensor]) -> Tensor: return functools.reduce(Tensor.add, [*steps[1:], steps[0]])

def reduce_scatter(p:Tensor) -> Tensor: return ring_sum(scatter(p)).contiguous().cast(p.dtype)

def all_to_all(x:Tensor) -> Tensor:
  devs, S = cast(tuple[str, ...], x.device), x.uop.shard_shape
  n, size, w = len(devs), S[0] // len(devs), S[-1]
  local = _per_device(Tensor.empty(*x.shape, dtype=x.dtype, device=devs, axis=x.ndim - 1).assign(x))
  def part(j:int, i:int) -> UOp:
    p = local.mselect(j).reshape(S).shrink(((i * size, (i + 1) * size), *((0, s) for s in S[1:])))
    return (p if i == j else p.copy_to_device(devs[i])).pad(tuple((0, 0) for _ in S[:-1]) + ((j * w, (n - 1 - j) * w),))
  return Tensor(UOp.mstack(*[functools.reduce(lambda a, b: a + b, [part(j, i) for j in range(n)]).contiguous() for i in range(n)]).unshard(0))

def partial_sum(x:Tensor, exact:bool=False) -> Tensor:
  if not all(isinstance(d, int) for d in x.shape): return partial_sum(x.pad_to(x.max_shape), exact=exact).shrink(tuple((0, d) for d in x.shape[1:]))
  if x.uop.axis != 0 or not (shape:=_mailbox_words(x, n:=int(prod(x.shape[1:])), exact)):
    return x.half().sum(0).cast(x.dtype) if not exact and x.dtype == dtypes.float32 and amd_custom_kernels_supported(x.device) else x.sum(0)
  fxn = functools.partial(_allreduce_kernel, n=n, T=shape[0], EP=shape[1], per_word=shape[2])
  out = Tensor.empty(n, dtype=dtypes.float32, device=x.device)
  return Tensor.custom_kernel(out, x.float().reshape(x.shape[0], n).contiguous(), *_mailboxes(x.device), fxn=fxn)[0].reshape(x.shape[1:])

@functools.cache
def _reduce_scatter_kernel(out:UOp, x:UOp, counter:UOp, *mb:UOp, m:int, T:int, EP:int, per_word:int) -> UOp:
  N, G, dt = len(mb), m // (T * EP * per_word), AR_VALUES[per_word][0]
  wg, t = UOp.range(G, 0, AxisType.GLOBAL), UOp.range(T, 1, AxisType.LOCAL)
  li = [t * EP + i for i in range(EP)]
  els = [(wg * T * EP + l) * per_word + j for l in li for j in range(per_word)]
  epoch, me = (counter[wg].load() + 1).cast(dtypes.uint32), counter[AR_GROUPS].load().cast(dtypes.weakint)
  deadline = _sys("__builtin_readsteadycounter()", dtypes.uint64, epoch) + AR_TIMEOUT_MS * 100000
  par = (epoch & 1).cast(dtypes.weakint)
  def reg(s:int|UOp, l:UOp) -> UOp: return ((wg * 2 + par) * (N + 1) + s) * AR_WORDS + l
  xf = x.reshape(N, m)
  own_vals = [xf[me, e].load().float().cast(dt).float() for e in els]
  sent_stores = [mb[k][reg(me, l)].store(w) for k in range(1, N)
                 for l, w in zip(li, _words(epoch, [xf[(me + k) % N, e].load().float().cast(dt).float() for e in els], per_word))]
  fenced = _sys('__builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");', dtypes.void, UOp.const(0, dtypes.int).after(*sent_stores))
  once = UOp.range((t < 32).where(1, 0).after(UOp.group(fenced).barrier()), next(UOp.unique_num), AxisType.LOOP)
  sent = _sys('__builtin_amdgcn_fence(__ATOMIC_RELEASE, "");', dtypes.void, once).end(once).barrier()
  loop = UOp.loop(next(UOp.unique_num)).replace(src=(UOp(Ops.NOOP).after(sent),))
  got = [_sys("__hip_atomic_load({0}, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)", dtypes.uint64,
              mb[0].after(loop).index(reg(s, l))) for s in range(N) for l in li]
  stale = functools.reduce(lambda a, b: a | b, [me.ne(s) & (g >> 32).cast(dtypes.uint32).ne(epoch)
                                             for s in range(N) for g in got[s * EP:(s + 1) * EP]])
  words = UOp.alloc((N * EP,), dtypes.uint64, addrspace=AddrSpace.REG)
  kept = UOp.group(*[words[i].store(g) for i, g in enumerate(got)])
  words = words.after(kept.backedge(loop, stale & (_sys("__builtin_readsteadycounter()", dtypes.uint64, stale) < deadline)))
  theirs = [_values(epoch, [words[s * EP + i].load() for i in range(EP)], per_word) for s in range(N)]
  stores = [out.reshape(-1)[e].store(functools.reduce(lambda a, b: a + b, [me.eq(s).where(v, theirs[s][i]) for s in range(N)]))
            for i, (e, v) in enumerate(zip(els, own_vals))]
  done = counter.after(UOp.group(*stores).barrier())[wg.valid(t.eq(0))].store(epoch.cast(dtypes.int32))
  return UOp.group(*stores, done).end(wg, t).sink(arg=KernelInfo(name="reduce_scatter", opts_to_apply=()))

def partial_reduce_scatter(x:Tensor, exact:bool=False) -> Tensor:
  """x (N, N, *rest) sharded on axis 0 -> (N, *rest) sharded on axis 0 (each peer's slice summed across peers via 1-shot P2P mailbox)."""
  N, m = int(x.shape[0]), int(prod(x.shape[2:]))
  assert int(x.shape[1]) == N
  if x.uop.axis != 0:
    return Tensor(x.sum(0).uop._shard(0, UOp.range(N, 0, AxisType.DEVICE)).unshard(0))
  if (shape:=_mailbox_words(x, m, exact)) is None:
    lim = AR_GROUPS * AR_WORDS * (1 if exact else 2)
    if amd_custom_kernels_supported(x.device) and _is_rdna4(x.device) and m > lim:
      k = ceildiv(m, lim)
      if m % k == 0:
        chunks = x.reshape(N, N, k, m // k).split(1, dim=2)
        return Tensor.cat(*(partial_reduce_scatter(c.squeeze(2), exact=exact).unsqueeze(1) for c in chunks), dim=1).reshape(N, *x.shape[2:])
    return Tensor(x.sum(0).uop._shard(0, UOp.range(N, 0, AxisType.DEVICE)).unshard(0))
  fxn = functools.partial(_reduce_scatter_kernel, m=m, T=shape[0], EP=shape[1], per_word=shape[2])
  out = Tensor.empty(N, m, dtype=dtypes.float32, device=x.device, axis=0)
  return Tensor.custom_kernel(out, x.float().reshape(N, N * m).contiguous(), *_mailboxes(x.device), fxn=fxn)[0].reshape(N, *x.shape[2:])

def keyed_empty(key:tuple, shape:tuple[sint, ...], dtype, device:str|tuple[str, ...]|None, axis:int|None=None) -> Tensor:
  local = tuple(s // len(device) if i == axis and isinstance(device, tuple) else s for i, s in enumerate(shape))
  return Tensor(UOp.alloc(local, dtype, hash((key, shape, dtype, device, axis)) % (1 << 62), device=device, bind_on_realize=True,
                          axis=axis if isinstance(device, tuple) else None))

def _gather_offset(el:UOp, peer:int, peers:int, widths:tuple[int, ...], rows:int) -> UOp:
  width = sum(widths)
  row, col = el // width, el % width
  if len(widths) == 1: return (row*peers + peer)*width + col
  offsets = list(itertools.accumulate(widths, initial=0))
  addresses = [rows*peers*off + (row*peers + peer)*w + col-off for w,off in zip(widths, offsets)]
  return functools.reduce(lambda addr,i: (col < offsets[i+1]).where(addresses[i], addr), reversed(range(len(widths)-1)), addresses[-1])

@functools.cache
def _allgather_kernel(out:UOp, counter:UOp, *src:UOp, n:int, widths:tuple[int, ...], T:int, EP:int, per_word:int) -> UOp:
  xs, mb, width, offs = src[:len(widths)], src[len(widths):], sum(widths), list(itertools.accumulate(widths, initial=0))
  N, G, dt = len(mb), n // (T * EP * per_word), AR_VALUES[per_word][0]
  wg, t = UOp.range(G, 0, AxisType.GLOBAL), UOp.range(T, 1, AxisType.LOCAL)
  li = [t*EP+i for i in range(EP)]
  els = [(wg*T*EP+l)*per_word+j for l in li for j in range(per_word)]
  epoch, me = (counter[wg].load()+1).cast(dtypes.uint32), counter[AR_GROUPS].load().cast(dtypes.weakint)
  deadline = _sys("__builtin_readsteadycounter()", dtypes.uint64, epoch) + AR_TIMEOUT_MS*100000
  par = (epoch & 1).cast(dtypes.weakint)
  def reg(s:int|UOp, l:UOp) -> UOp: return ((wg*2+par)*(N+1)+s)*AR_WORDS+l
  def load(e:UOp) -> UOp:
    if len(xs) == 1: return xs[0].reshape(-1)[e].load()
    row, col = e // width, e % width
    vals = [x.reshape(-1)[(row*w + col - o).valid((col >= o) & (col < o + w))] for x, w, o in zip(xs, widths, offs)]
    return functools.reduce(lambda acc, i: (col < offs[i + 1]).where(vals[i], acc), reversed(range(len(vals) - 1)), vals[-1])
  vals = [load(e).cast(dt).float() for e in els]
  sent = [mb[k][reg(me, l)].store(w) for k in range(1, N) for l, w in zip(li, _words(epoch, vals, per_word))]
  fenced = _sys('__builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");', dtypes.void, UOp.const(0, dtypes.int).after(*sent))
  once = UOp.range((t < 32).where(1, 0).after(UOp.group(fenced).barrier()), next(UOp.unique_num), AxisType.LOOP)
  pushed = _sys('__builtin_amdgcn_fence(__ATOMIC_RELEASE, "");', dtypes.void, once).end(once).barrier()
  loop = UOp.loop(next(UOp.unique_num)).replace(src=(UOp(Ops.NOOP).after(pushed),))
  got = [_sys("__hip_atomic_load({0}, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)", dtypes.uint64,
              mb[0].after(loop).index(reg(s, l))) for s in range(N) for l in li]
  stale = functools.reduce(lambda a,b: a | b, [me.ne(s) & (g>>32).cast(dtypes.uint32).ne(epoch)
                                             for s in range(N) for g in got[s*EP:(s+1)*EP]])
  kept = UOp.alloc((N*EP,), dtypes.uint64, addrspace=AddrSpace.REG)
  stores = UOp.group(*[kept[i].store(g) for i,g in enumerate(got)])
  kept = kept.after(stores.backedge(loop, stale & (_sys("__builtin_readsteadycounter()", dtypes.uint64, stale) < deadline)))
  theirs = [_values(epoch, [kept[s*EP+i].load() for i in range(EP)], per_word) for s in range(N)]
  outputs = [out.reshape(-1)[_gather_offset(e, s, N, widths, n//width)].store(me.eq(s).where(v, theirs[s][i]))
             for s in range(N) for i,(e,v) in enumerate(zip(els, vals))]
  done = counter.after(UOp.group(*outputs).barrier())[wg.valid(t.eq(0))].store(epoch.cast(dtypes.int32))
  return UOp.group(*outputs, done).end(wg, t).sink(arg=KernelInfo(name="allgather", opts_to_apply=()))

def allgather_last(x:Tensor, *, exact:bool=False) -> Tensor: return allgather_lasts(x, exact=exact)[0]

def allgather_lasts(*xs:Tensor, exact:bool=False) -> list[Tensor]:
  if not xs: return []
  if len(xs) > 1 and not all(x.uop.axis == x.ndim-1 and isinstance(x.device, tuple) and x.device == xs[0].device
                             and x.shape[:-1] == xs[0].shape[:-1] for x in xs):
    return [allgather_last(x, exact=exact) for x in xs]
  if xs[0].uop.axis != xs[0].ndim-1 or not isinstance(xs[0].device, tuple): return list(xs)
  devs = xs[0].device
  widths = tuple(int(x.shape[-1]) // len(devs) for x in xs)
  def whole(x:Tensor, w:int) -> Tensor:
    y = x.half() if not exact and x.dtype == dtypes.float32 and amd_custom_kernels_supported(devs) else x
    return Tensor.cat(*(y[..., i*w:(i+1)*w] for i in range(len(devs))), dim=-1).cast(x.dtype)
  if not all(isinstance(d, int) for x in xs for d in x.shape):
    return [whole(x.pad_to(x.max_shape), w).shrink(tuple((0, d) for d in x.shape)) for x, w in zip(xs, widths)]
  n = sum(prod(x.uop.max_shard_shape) for x in xs)
  shape = _mailbox_words(xs[0], n, exact)
  if shape is None and len(xs) > 1 and amd_custom_kernels_supported(devs) and _is_rdna4(devs):
    shape = next(((n // g, 1, 1) for g in range(1, AR_GROUPS + 1) if n % g == 0 and n // g <= min(256, AR_WORDS)), None)
  if any(x.dtype != dtypes.float32 for x in xs) or shape is None: return [whole(x, w) for x, w in zip(xs, widths)]
  fxn = functools.partial(_allgather_kernel, n=n, widths=widths, T=shape[0], EP=shape[1], per_word=shape[2])
  counter, *mbs = _mailboxes(devs)
  out = keyed_empty(("allgather", *(x.uop.key for x in xs)), (*xs[0].shape[:-1], len(devs) * sum(widths)), dtypes.float32, devs)
  out = Tensor.custom_kernel(out, counter, *(x.contiguous() for x in xs), *mbs, fxn=fxn)[0]
  if len(xs) == 1: return [out]
  rows = int(prod(out.shape[:-1]))
  return [part.reshape(*out.shape[:-1], w*len(devs)) for part,w in zip(out.flatten().split([rows*len(devs)*w for w in widths]), widths)]

@functools.cache
def _iq_lut(t:int, dev:str|tuple[str, ...]) -> UOp:
  if t not in (16, 17, 18, 19, 21, 22): return UOp(Ops.STACK, (UOp.const(0, dtypes.uint32),)).cast(dtypes.uint32).copy_to_device(dev)
  from tinygrad.runtime.autogen import ggml_common as g
  grid, nw = {16:(g.iq2xxs_grid,2), 17:(g.iq2xs_grid,2), 19:(g.iq1s_grid,2), 22:(g.iq2s_grid,2), 18:(g.iq3xxs_grid,1), 21:(g.iq3s_grid,1)}[t]
  words = tuple((v >> (32*i)) & 0xffffffff for v in grid for i in range(nw))
  return UOp(Ops.STACK, tuple(UOp.const(w, dtypes.uint32) for w in words)).cast(dtypes.uint32).copy_to_device(dev)

# ***** linear & MoE layers (pure tinygrad math + optional custom kernel speedup) *****

def fp8_matmul(x:Tensor, weight:Tensor, scale:Tensor, block_size:tuple[int, int]) -> Tensor:
  block_n, block_k = block_size
  n, k = weight.shape[-2:]
  x_blocks = x.float().pad((0, -k % block_k)).unflatten(-1, (-1, block_k)).rearrange("... t g k -> ... g t k")
  w_blocks = weight.pad((0, -k % block_k)).unflatten(-1, (-1, block_k)).rearrange("... n g k -> ... g k n")
  limit = 224.0 if weight.dtype == dtypes.fp8e4m3fnuz else 448.0
  x_scale = x_blocks.abs().max(-1, keepdim=True).clamp(min_=1e-10) / limit
  partials = ((x_blocks / x_scale).clamp(-limit, limit).cast(weight.dtype).contiguous().float() @ w_blocks.float()).contiguous()
  return (partials * x_scale * scale.transpose(-1, -2).repeat_interleave(block_n, -1)[..., None, :n]).sum(-3).cast(x.dtype)

def _unview_float(t:Tensor) -> Tensor:
  # Widening half/bfloat16 to float32 is exact; preserve casts that round or change values.
  uop = t.uop
  while uop.op is Ops.CAST and uop.dtype == dtypes.float32 and uop.src[0].dtype in (dtypes.half, dtypes.bfloat16): uop = uop.src[0]
  return Tensor(uop).reshape(t.shape)

class Linear(nn.Linear):
  ggml_type:int|None = None
  packed:Tensor|None = None
  use_custom_quant = True
  shard_axis:int|None = None
  scale:Tensor|None = None
  weight_scale_inv:Tensor|None = None
  weight_block_size:tuple[int, int] = (128, 128)
  def __init__(self, in_features:int, out_features:int, bias=True, groups:int=1):
    super().__init__(in_features, out_features, bias)
    self.in_features, self.out_features, self.groups = in_features, out_features, groups
  def set_quantized(self, decoded:Tensor):
    self.weight = decoded
    if (found:=find_packed(decoded, self.in_features)) is None: return
    self.ggml_type, self.packed, self.shard_axis = found[0], found[1], decoded.uop.axis
  def _custom_quant(self, x:Tensor, target:tuple[int, ...]) -> Tensor|None:
    assert self.ggml_type is not None and self.packed is not None
    xp = x if isinstance(x.numel(), int) else x.pad_to(x.max_shape)
    dev, x_shape, x_shard = self.packed.device, tuple(int(d) for d in xp.shape), tuple(int(d) for d in xp.uop.max_shard_shape)
    x_axis, w_axis, ndev = xp.uop.axis, self.shard_axis, len(dev) if isinstance(dev, tuple) else 1
    rows, tokens = int(prod(x_shape[:-2])), int(prod(x_shape)) // self.in_features
    out_f, in_f = self.out_features // self.groups, x_shard[-1]
    splits = self.in_features // in_f
    local_out = out_f // (ndev if ndev > 1 and w_axis == 0 and self.groups == 1 else 1)
    if (w_axis == 1) != (splits > 1) or (self.groups > 1 and (w_axis, x_axis) not in ((None, None), (0, len(x_shape) - 2))): return None
    x_in = xp.reshape(rows, self.groups, -1).permute(1, 0, 2).reshape(self.groups * rows, self.in_features) if self.groups > 1 else xp
    out_axis = 0 if self.groups > 1 and x_axis is not None else None if w_axis is None else 1 - w_axis
    raw_bytes = int(prod(int(d) for d in self.packed.uop.max_shard_shape))
    pad16 = self.groups == 1 and target[0] == 12 and isinstance(x.numel(), int) and 8 <= tokens < 16 and in_f % 256 == 0
    if self.groups == 1 and (tokens % 16 == 0 or pad16) and local_out % 16 == 0:
      arch = "cdna" if target[0] == 9 else "rdna4" if target[0] == 12 else "rdna3"
      if pad16: x_in = x_in.reshape(tokens, self.in_features).pad(((0, 16 - tokens), None))
      out_shape = _shard_shape((splits * (16 if pad16 else tokens), out_f), out_axis, ndev)
      x_f16 = x_in.half().contiguous().reshape(out_shape[0], in_f) if x_axis is None else x_in.half().contiguous()
      mt = 8 if out_shape[0] % 128 == 0 and out_shape[0] >= 256 else 4 if out_shape[0] % 64 == 0 else 2 if out_shape[0] % 32 == 0 else 1
      out = _run_kernel(f"{arch}_gemm_f16", out_shape, dev, self.packed, x_f16, _iq_lut(self.ggml_type, dev),
                        axis=out_axis, qtype=self.ggml_type, m_blks=out_shape[0] // (mt * 16), m_tiles=mt, out_features=local_out, in_features=in_f,
                        raw_bytes=raw_bytes)
      if out is not None and pad16:
        out = out.reshape(splits, 16, out_f)[:, :tokens].reshape(splits * tokens, out_f) if splits > 1 else out[:tokens]
    else:
      x_tokens = int(prod(x_shard[:-1]))
      pad4 = self.groups == 1 and target[0] == 12 and isinstance(x.numel(), int) and x_tokens in (2, 3) and in_f % 256 == 0
      n_tok = 4 if pad4 else x_tokens
      if pad4:
        x_flat = x_in.float().reshape(x_tokens, self.in_features).pad(((0, 4 - x_tokens), None)).contiguous()
      else:
        x_flat = x_in.float().contiguous().reshape(x_tokens, in_f) if x_in.uop.axis is None else x_in.float().contiguous()
      out = _run_kernel("amd_gemv_quant_f32", _shard_shape((splits * n_tok, out_f), out_axis, ndev), dev, self.packed, x_flat,
                        (lut := _iq_lut(self.ggml_type, dev)).bitcast(dtypes.int32), lut, axis=out_axis, qtype=self.ggml_type,
                        tokens=n_tok, x_rows=n_tok, out_features=local_out, in_features=in_f, raw_bytes=raw_bytes,
                        group_rows=rows if self.groups > 1 else 0, use_sel=0, x_share=1, ndev=1,
                        arch=target[0] if isinstance(x.numel(), int) else 0, num_experts=0)
      if out is not None and pad4:
        out = out.reshape(splits, 4, out_f)[:, :x_tokens].reshape(splits * x_tokens, out_f) if splits > 1 else out[:x_tokens]
    if out is None: return None
    if splits > 1:
      out = out.reshape(splits, tokens, out_f)
      if PARTIALS[0]:
        out = out.reshape(splits, *x_shape[:-1], out_f)
        if not isinstance(x.numel(), int): out = out.shrink((None, *tuple((0, s) for s in (*x.shape[:-1], out_f))))
        return out if self.bias is None else out + self.bias
      out = partial_sum(out)
    if self.groups > 1: out = out.reshape(self.groups, rows, out_f).permute(1, 0, 2)
    out = out.reshape(*x_shape[:-1], out_f)
    if not isinstance(x.numel(), int): out = out.shrink(tuple((0, s) for s in (*x.shape[:-1], out_f)))
    return out if self.bias is None else out + (self.bias.reshape(self.groups, -1) if self.groups > 1 else self.bias)

  def _custom_dense(self, x:Tensor) -> Tensor|None:
    if self.groups != 1 or not isinstance(x.numel(), int): return None
    if (w := _unview_float(self.weight)).uop.op is Ops.CAST or w.uop.contiguous_view() is None: return None
    w, xi = w.contiguous(), _unview_float(x).contiguous()
    ok, tokens = (dtypes.float16, dtypes.bfloat16, dtypes.float32), int(prod(x.shape[:-1]))
    w_axis, x_axis = w.uop.axis, xi.uop.axis
    ndev = len(w.device) if isinstance(w.device, tuple) else 1
    local_in, local_out = int(xi.uop.max_shard_shape[-1]), int(w.uop.max_shard_shape[0])
    splits = self.in_features // local_in
    if (w_axis == 1) != (splits > 1) or (w_axis == 0 and x_axis is not None) or w_axis not in (None, 0, 1): return None
    if local_in % 32 != 0 or w.dtype not in ok or xi.dtype not in ok or tokens >= 16: return None
    if self.bias is not None and (self.bias.uop.axis is not None or self.bias.dtype not in ok): return None
    out_dt, out_axis = least_upper_dtype(w.dtype, x.dtype), None if w_axis is None else 1 - w_axis
    vc = 4 if local_in % 128 == 0 else 1
    x_in = xi.float().reshape(tokens, self.in_features).contiguous()
    out = _run_kernel(f"amd_gemv_{w.dtype.name}_f32", _shard_shape((splits * tokens, self.out_features), out_axis, ndev),
                      w.device, w, x_in, axis=out_axis, tokens=tokens, out_features=local_out, in_blks=local_in // (32 * vc), val_chunk=vc)
    if out is None: return None
    if splits > 1:
      out = out.reshape(splits, tokens, self.out_features)
      if PARTIALS[0]:
        out = out if self.bias is None else out + _unview_float(self.bias).float()
        return out.cast(out_dt).reshape(splits, *x.shape[:-1], self.out_features)
      out = partial_sum(out)
    return (out if self.bias is None else out + _unview_float(self.bias).float()).cast(out_dt).reshape(*x.shape[:-1], self.out_features)

  def __call__(self, x:Tensor) -> Tensor:
    out = self._forward(x)
    return out if self.scale is None else out * self.scale

  def _forward(self, x:Tensor) -> Tensor:
    if self.weight_scale_inv is not None:
      out = fp8_matmul(x, self.weight, self.weight_scale_inv, self.weight_block_size)
      return out + self.bias if self.bias is not None else out
    if self.use_custom_quant and (target := _amd_target((self.packed if self.packed is not None else self.weight).device)) is not None:
      if self.ggml_type is None: self.set_quantized(self.weight)
      custom = self._custom_quant(x, target) if self.ggml_type in _QUANT_TYPES and self.packed is not None else self._custom_dense(x)
      if custom is not None: return custom
    if self.groups > 1:
      out = (x.unsqueeze(-2) @ self.weight.reshape(self.groups, -1, self.in_features).transpose(-1, -2)).squeeze(-2)
      return out if self.bias is None else out + self.bias.reshape(self.groups, -1)
    xp = x.pad_to(x.max_shape) if not isinstance(x.numel(), int) else x
    if self.weight.dtype == dtypes.bfloat16 or (self.weight.dtype == dtypes.half and x.dtype == dtypes.float and
                                                xp.numel() >= 16 * self.in_features and amd_custom_kernels_supported(self.weight.device)):
      out = xp.cast(self.weight.dtype).matmul(self.weight.T, dtype=dtypes.float32)
      out = out if self.bias is None else out + self.bias
    else: out = super().__call__(xp)
    if isinstance(x.numel(), int): return out
    return out.contiguous().shrink(tuple((0, s) if i < x.ndim - 1 else None for i, s in enumerate(x.shape)))

class ExpertWeights:
  """Like Linear but with num_experts dimension. Weight shape: (num_experts, out_features, in_features)."""
  ggml_type:int|None = None
  use_custom_quant = True
  scale:Tensor|None = None
  weight_scale_inv:Tensor|None = None
  weight_block_size:tuple[int, int] = (128, 128)
  def __init__(self, num_experts:int, in_features:int, out_features:int, bias:bool=False):
    self.in_features, self.weight = in_features, Tensor.zeros(num_experts, out_features, in_features)
    if bias: self.bias = Tensor.zeros(num_experts, out_features)
  def set_quantized(self):
    if (found:=find_packed(self.weight, self.in_features)) is not None: self.ggml_type, self.packed = found
  def _custom_moe(self, sel:Tensor, x:Tensor, target:tuple[int, ...]) -> Tensor|None:
    assert self.ggml_type is not None
    T = sel.shape[1]
    sel_p, x_p = (sel, x) if isinstance(T, int) else (sel.pad_to(sel.max_shape, value=-1), x.pad_to(x.max_shape))
    (B, Tm, slots), dev, w_axis = (int(s) for s in sel_p.shape[-3:]), self.packed.device, self.weight.uop.axis
    local_in, x_slots = int(x_p.uop.max_shard_shape[-1]), int(x_p.shape[-2])
    local_out, global_out = int(self.weight.uop.max_shard_shape[1]), int(self.weight.shape[1])
    ndev, splits = int(self.weight.shape[0]) // int(self.weight.uop.shard_shape[0]), self.in_features // local_in
    if (w_axis == 2) != (splits > 1) or x_slots not in (1, slots): return None
    x_rows, raw_bytes = B * Tm * x_slots, int(prod(int(d) for d in self.packed.uop.max_shard_shape))
    x_flat = x_p.float().contiguous().reshape(x_rows, local_in) if x_p.uop.axis is None else x_p.float().contiguous()
    out_axis = 0 if w_axis == 2 else w_axis
    out_shape = _shard_shape((splits * ndev * B * Tm * slots, global_out), out_axis,
                             ndev if w_axis == 0 else splits if w_axis == 2 else (global_out // local_out))
    out = _run_kernel("amd_gemv_quant_f32", out_shape, dev, self.packed, x_flat, sel_p.cast(dtypes.int32).flatten(),
                      _iq_lut(self.ggml_type, dev), axis=out_axis, qtype=self.ggml_type, tokens=B * Tm * slots, x_rows=x_rows,
                      out_features=local_out, in_features=local_in, raw_bytes=raw_bytes, group_rows=0, use_sel=1, x_share=slots // x_slots,
                      ndev=ndev, arch=target[0], num_experts=int(self.weight.shape[0]))
    if out is None: return None
    out = (out.reshape(splits, B, Tm, slots, global_out).sum(0) if splits > 1 else
           out.reshape((ndev, B, Tm, slots, global_out) if ndev > 1 else (B, Tm, slots, global_out)))
    return out if isinstance(T, int) else out[..., :T, :, :]
  def __call__(self, sel:Tensor, x:Tensor) -> Tensor:
    if self.weight_scale_inv is not None:
      ret = fp8_matmul(x.unsqueeze(-2), self.weight[sel], self.weight_scale_inv[sel], self.weight_block_size).squeeze(-2)
    else:
      target = _amd_target(self.weight.device) if self.use_custom_quant else None
      if self.ggml_type is None and target is not None:
        self.set_quantized()
        if self.ggml_type is None: self.use_custom_quant = False
      out = (self._custom_moe(sel, x, target) if target is not None and self.ggml_type in _QUANT_TYPES
             and not (self.weight.uop.axis == 0 and hasattr(self, 'bias')) else None)
      ret = out if out is not None else (x.unsqueeze(-2) @ self.weight[sel].transpose(-1, -2)).contiguous().squeeze(-2)
    if self.scale is not None: ret = ret * self.scale[sel].unsqueeze(-1)
    return ret if not hasattr(self, 'bias') else ret + self.bias[sel]

class ExpertGating(enum.IntEnum):
  SOFTMAX = 1
  SIGMOID = 2
  SOFTMAX_WEIGHT = 3  # softmax over the top-k selected logits
  SQRT_SOFTPLUS = 4

@dataclass(frozen=True)
class YaRNConfig:
  factor: float
  orig_ctx_len: int
  beta_fast: float
  beta_slow: float
  mscale: float|None = None

@functools.cache
def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0, device:str|tuple[str, ...]|None=None, yarn:YaRNConfig|None=None) -> Tensor:
  freqs = 1.0 / (theta ** (Tensor.arange(0, dim, 2) / dim))
  concentration = 1.0
  if yarn is not None and yarn.factor > 1.0:
    concentration = 0.1 * math.log(yarn.factor) + 1.0 if yarn.mscale is None else 1.0
    d_half = dim // 2
    low = max(0, math.floor(d_half * math.log(yarn.orig_ctx_len / (yarn.beta_fast * 2 * math.pi)) / math.log(theta)))
    high = min(dim-1, math.ceil(d_half * math.log(yarn.orig_ctx_len / (yarn.beta_slow * 2 * math.pi)) / math.log(theta)))
    interp = 1 - ((Tensor.arange(d_half).float() - low) / max(0.001, high-low)).clamp(0, 1)
    freqs = freqs * interp + (freqs / yarn.factor) * (1 - interp)
  freqs = Tensor.arange(end).unsqueeze(dim=1) * freqs.unsqueeze(dim=0)
  return (freqs.cos() * concentration).cat(freqs.sin() * concentration, dim=-1).clone(device)

def gated_activation(gate:Tensor, up:Tensor, config:TransformerConfig) -> Tensor:
  alpha, limit, up_bias, situ = config.swiglu_alpha, config.swiglu_limit, config.swiglu_up_bias, config.situ
  if situ is not None: return (gate / situ[0]).tanh() * situ[0] * gate.sigmoid() * (up / situ[1]).tanh() * situ[1]
  if limit is not None and limit > 0: gate, up = gate.clamp(max_=limit), up.clamp(-limit, limit)
  # TODO: remove the need for this contiguous
  return gate * (gate * alpha).sigmoid().contiguous() * (up + up_bias)

def apply_rope(x:Tensor, freqs_cis:Tensor, interleaved:bool=False, last:bool=False) -> Tensor:
  # rotates freqs_cis.shape[-1] dims of x: the leading dims by default, the trailing dims if last=True
  if (n:=freqs_cis.shape[-1]) < x.shape[-1]:
    if last: return x[..., :-n].cat(apply_rope(x[..., -n:], freqs_cis, interleaved), dim=-1)
    return apply_rope(x[..., :n], freqs_cis, interleaved).cat(x[..., n:], dim=-1)
  assert x.shape[-1] % 2 == 0
  if interleaved: x = x.rearrange("b h t (d two) -> b h t (two d)", two=2)
  cos, sin = freqs_cis.unsqueeze(-3).chunk(2, dim=-1)
  x1, x2 = x.chunk(2, dim=-1)
  x = (x1 * cos - x2 * sin).cat(x2 * cos + x1 * sin, dim=-1)
  return x.rearrange("b h t (two d) -> b h t (d two)", two=2) if interleaved else x

def _update_cache(cache:Tensor, value:Tensor, start_pos:StartPos, dim:int) -> Tensor:
  def store(c:Tensor, v:Tensor, pos:int|UOp) -> UOp:
    return c.shrink(tuple((pos, pos+v.shape[dim]) if i == dim else None for i in range(c.ndim))).uop.store(v.cast(c.dtype).uop)
  stores = ([store(cache, value, start_pos[0])] if len(start_pos) == 1 else [store(cache[b:b+1], value[b:b+1], p) for b, p in enumerate(start_pos)])
  return Tensor(cache.uop.after(*stores))

def _cache_prefix(cache:Tensor, start_pos:StartPos, n_tokens:int|UOp, dim:int) -> Tensor:
  end = ssimplify(smax(start_pos) + n_tokens)
  cache = cache.shrink(tuple((0, end) if i == dim else None for i in range(cache.ndim)))
  if len(start_pos) > 1:
    keys = Tensor.arange(end).reshape(tuple(end if i == dim else 1 for i in range(cache.ndim)))
    ends = (Tensor.stack(*(Tensor(p) for p in start_pos)) + Tensor(n_tokens)).reshape(len(start_pos), *((1,) * (cache.ndim-1)))
    cache = (keys < ends).where(cache, 0)  # future entries can be uninitialized, including NaNs
  return cache

def sink_attention(q:Tensor, k:Tensor, v:Tensor, mask:Tensor|None, sink:Tensor|None) -> Tensor:
  if sink is not None:
    (B, H, T), S = q.shape[:3], k.shape[-2]
    k, v = (z.cat(z[..., :1, :].const_like(0), dim=-2) for z in (k, v))
    mask = (Tensor.zeros(1, 1, T, S, dtype=q.dtype, buffer=False) if mask is None else mask).expand(B, H, T, S).cat(sink.expand(B, H, T, 1), dim=-1)
  return q.scaled_dot_product_attention(k, v, attn_mask=mask, enable_gqa=True)

def _causal_mask(x:Tensor, start_pos:StartPos, window:int=0) -> Tensor|None:
  T = x.shape[1]
  if len(start_pos) == 1 and not resolve(T != 1) and not window: return None
  q_pos = Tensor.stack(*(Tensor(p) for p in start_pos)).reshape(-1, 1, 1, 1) + Tensor.arange(T).reshape(1, 1, T, 1)
  k_pos = Tensor.arange(ssimplify(smax(start_pos) + T)).reshape(1, 1, 1, -1)
  valid = k_pos <= q_pos
  if window: valid = valid & (k_pos > q_pos-window)
  return valid.where(0.0, -math.inf).cast(x.dtype)

def clip_norm(x:Tensor, limit:float) -> Tensor: return x * (limit / x.square().sum(-1, keepdim=True).sqrt().maximum(limit))

def permute_rope(w:Tensor, n_heads:int, rope_dim:int) -> Tensor:
  x = w.reshape(n_heads, w.shape[0]//n_heads, -1)
  prefix = x.shape[1]-rope_dim
  return x[:, :prefix].cat(x[:, prefix:].rearrange("n (h two) d -> n (two h) d", two=2), dim=1).reshape(w.shape)

def topk_mask(x:Tensor, k:int) -> Tensor:
  u = x.float().bitcast(dtypes.uint32)
  key = (u >> 31).eq(1).where(u ^ 0xFFFFFFFF, u | 0x80000000).unsqueeze(-1)
  kth, need, byte = key[..., :1, :].zeros_like(), x[..., :1].full_like(k, dtype=dtypes.int32), Tensor.arange(256, dtype=dtypes.uint32)
  for shift in (24, 16, 8, 0):
    ge = ((key & (0xFFFFFFFF << (shift + 8) & 0xFFFFFFFF)).eq(kth) & ((key >> shift) & 255 >= byte)).sum(-2)
    b = ((ge >= need).sum(-1, keepdim=True) - 1).maximum(0)
    need = need - (byte.cast(b.dtype) == b + 1).where(ge, 0).sum(-1, keepdim=True)
    kth = kth | (b.cast(dtypes.uint32) << shift).unsqueeze(-1)
  return key[..., 0] >= kth[..., 0]

def pairwise_topk(x: Tensor, k: int) -> tuple[Tensor, Tensor]:
  n = x.shape[-1]
  vals = Tensor.arange(n).reshape(1,1,n).cast(x.dtype).expand(x.shape)
  cmp = (x.unsqueeze(-1) > x.unsqueeze(-2)) | ((x.unsqueeze(-1) == x.unsqueeze(-2)) & \
    (Tensor.arange(n).reshape(1,1,n,1) < Tensor.arange(n).reshape(1,1,1,n)))
  sel = x.const_like(0).scatter(-1, cmp.sum(axis=-1).cast('int32'), vals)[:,:,n-k:].cast('int32')
  return x.gather(-1, sel), sel

def rolling_window(state:Tensor, x:Tensor, initial:Tensor, live:UOp|None=None) -> tuple[Tensor, UOp]:
  # assemble the window in a static-size buffer: [state | x rows | zero-pad], state is zeroed when initial
  T, T_pad = x.shape[1], x.max_shape[1]
  window = initial.where(0, state).cat(x.cast(state.dtype), dim=1).pad_to((x.shape[0], state.shape[1] + T_pad, *x.shape[2:])).contiguous()
  # the last state.shape[1] rows before the padding become the next state
  end = T if live is None else live
  return window, state.uop.store(window[:, end:end+state.shape[1]].uop)

def short_conv(state:Tensor, x:Tensor, weight:Tensor, initial:Tensor, dilation:int=1, silu:bool=True, live:UOp|None=None) -> tuple[Tensor, UOp]:
  assert state.shape[1] == (weight.shape[-1]-1)*dilation, f"state has {state.shape[1]} rows, expected {(weight.shape[-1]-1)*dilation}"
  (window, store), T_pad = rolling_window(state, x, initial, live=live), x.max_shape[1]
  out = functools.reduce(lambda a,b: a+b, (window[:, i*dilation:i*dilation+T_pad] * weight[..., i] for i in range(weight.shape[-1])))
  return out.silu() if silu else out, store

@dataclass(frozen=True)
class SSMConfig:
  conv_kernel: int
  state_size: int
  group_count: int
  time_step_rank: int
  inner_size: int
  kda: bool = False
  gate_lower_bound: float|None = None  # kda: bounded decay gate
  full_rank: tuple[bool, bool] = (False, False)  # kda: the output (g) and decay (f) gates are full rank or low rank
  silu_gate: bool = False

@dataclass(frozen=True)
class HCConfig:  # manifold-constrained hyper-connections: count residual streams, mixed by a doubly stochastic matrix
  count: int
  sinkhorn_iters: int
  eps: float
  low_rank: int = 0
  head: bool = False
  pre_delayed: bool = False

@dataclass(frozen=True)
class PLEConfig:
  layers: tuple[int, ...]
  head_dim: int
  multipliers: tuple[int, ...]
  vocab_sizes: tuple[int, ...]
  pad: int
  conv_kernel: int
  token_map: tuple[int, ...] = ()
  offset: int = 0
  cut_at_pad: bool = True

  def layer(self, i:int) -> PLEConfig|None:
    if i not in self.layers: return None
    j, n, v = self.layers.index(i), len(self.layers), self.vocab_sizes
    mults, heads = len(self.multipliers) // n, len(v) // n
    return replace(self, multipliers=self.multipliers[j*mults:][:mults], vocab_sizes=v[j*heads:][:heads], offset=sum(v[:j*heads]))

@dataclass(frozen=True)
class IndexerCandsConfig:  # later indexers search only the top blocks of source_layer
  source_layer: int
  top_k_blocks: int
  block_size: int

@dataclass(frozen=True)
class IndexerConfig:  # select top_k tokens by scoring individual keys or pools of kpool keys
  n_heads: int
  head_dim: int
  top_k: int
  kpool: int = 1
  norm_eps: float = 1e-6
  rope_dim: int = 0
  rope_interleave: bool = True
  msa: bool = False
  qsa: bool = False
  candidates: IndexerCandsConfig|None = None

@dataclass(frozen=True)
class RelAttnConfig:  # relative position attention
  length: int
  extent: int
  qk_clip: float
  rel_clip: float
  log_scale_floor: int
  log_scale_alpha: float
  conv_kernel: int

@dataclass(frozen=True)
class LoopConfig:  # run blocks [start, end) count times
  start: int
  end: int
  count: int
  gate_rank: int

@dataclass(frozen=True)
class TransformerConfig:
  num_blocks: int
  dim: int
  hidden_dim: int
  n_heads: int
  n_kv_heads: int
  norm_eps: float
  vocab_size: int
  head_dim: int
  rope_theta: float
  rope_dim: int
  v_head_dim: int
  yarn: YaRNConfig|None = None
  max_context: int = 0
  qk_norm: int = 0
  num_experts: int = 0
  num_experts_per_tok: int = 0
  norm_topk_prob: bool = False
  expert_gating_func: ExpertGating = ExpertGating.SOFTMAX
  expert_group_count: int = 0
  expert_group_used: int = 0
  q_lora_rank: int = 0
  kv_lora_rank: int = 0
  shared_expert_dim: int = 0
  ssm_layers: tuple[bool, ...] = ()
  attn_output_gate: bool = False
  attn_output_bias: bool = False
  attn_sinks: bool = False
  ssm: SSMConfig|None = None
  shared_expert_gate: bool = True
  leading_dense_blocks: int = 0
  dense_hidden_dim: int = 0
  routed_scaling_factor: float = 1.0
  qkv_bias: bool = False
  expert_bias: bool = False
  expert_proj_bias: bool = False
  swiglu_alpha: float = 1.0
  swiglu_limit: float|None = None
  swiglu_up_bias: float = 0.0
  sliding_window: int = 0
  sliding_window_layers: tuple[bool, ...] = ()
  hc: HCConfig|None = None
  indexer: IndexerConfig|None = None
  ple: PLEConfig|None = None
  indexer_shared: tuple[bool, ...] = ()
  rope_interleave: bool = False
  expert_latent_dim: int = 0
  situ: tuple[float, float]|None = None
  attn_res_block_size: int = 0
  attn_res_new_block: bool = False
  attn_res_normed: bool = False
  attn_head_gate: bool = False
  mla_nope: bool = False  # NoPE (No Positional Embeddings)
  compress_ratios: tuple[int, ...] = ()
  kv_source_layers: tuple[int, ...] = ()
  indexer_candidates: IndexerCandsConfig|None = None
  compress_rope_theta: float = 0.0
  o_groups: int = 0
  o_lora_rank: int = 0
  hash_layers: int = 0
  expert_hash: bool = False
  expert_gate_up: bool = False
  token_embd_norm: bool = False
  padded_vocab_size: int = 0
  logit_softcap: float = 0.0
  rel_attn: RelAttnConfig|None = None
  loop: LoopConfig|None = None
  fused_qkv: bool = False
  streamed_experts: bool = False
  mtp: bool = False
  non_gated_ffn: bool = False
  post_norm: bool = False
  residual_gate: bool = False
  expert_output_norm: bool = False
  shared_expert_output_norm: bool = False
  rope_layers: tuple[bool, ...] = ()
  global_attention_scale: float|None = None

class ResidualGate:
  def __init__(self, dim:int): self.weight = Tensor.zeros(dim)
  def __call__(self, h:Tensor, res:Tensor) -> Tensor:
    w = self.weight.float()
    bg = w.sigmoid()
    return bg * h.float() + (1.0 + bg).sqrt() * (-0.5 * w.softplus()).exp() * res.float()

class AttentionResidual:
  def __init__(self, config:TransformerConfig, new_block:bool=False, queries:int|None=None):
    self.weight = Tensor.zeros(config.dim) if queries is None else Tensor.zeros(queries, config.dim)
    self.norm_eps, self.new_block, self.normed = config.norm_eps, new_block, config.attn_res_normed

  def mix(self, xs:Tensor, norm:Callable[[Tensor], Tensor]|None=None, count:UOp|None=None, rows:tuple[int|UOp, int]|None=None) -> Tensor:
    if not self.normed and self.weight.ndim == 1 and isinstance(norm, nn.RMSNorm) and isinstance(xs.shape[1], int) \
       and xs.shape[2] <= RES_MAX_STREAMS and xs.shape[-1] % 256 == 0 and xs.shape[-1] <= 8192 and amd_custom_kernels_supported(xs.device):
      return res_mix_norm(xs, self.weight, unwrap(norm.weight), self.norm_eps, norm.eps, count, rows)
    if rows is not None and xs.uop.axis == 1 and isinstance(xs.device, tuple):
      xs = xs.reshape(xs.shape[0], len(xs.device), -1, *xs.shape[2:])[:, :, rows[0]:rows[0] + rows[1]].flatten(1, 2)
    elif rows is not None: xs = xs[:, rows[0]:rows[0] + rows[1]]
    xs = xs.float()
    xn = xs.rmsnorm(eps=self.norm_eps)
    scores = (xn.unsqueeze(-2) * self.weight.reshape(-1, xs.shape[-1])).sum(-1) * (int(xs.shape[-1])**-0.5 if self.normed else 1.0)
    if count is not None: scores = (Tensor.arange(xs.shape[2]).to(xs.device).reshape(-1, 1) < Tensor(count)).where(scores, -math.inf)
    out = (scores.softmax(2).unsqueeze(-1) * (xn if self.normed else xs).unsqueeze(3)).sum(2)
    out = out if self.weight.ndim > 1 else out.squeeze(2)
    return out if norm is None else norm(out)

  def __call__(self, xs:Tensor, sublayer:Sublayer, pre:Tensor|None=None,
               norm:Callable[[Tensor], Tensor]|None=None) -> tuple[Tensor, Tensor|None, Tensor|None]:
    out, aux = sublayer(self.mix(xs, norm))
    return (xs.cat(out.unsqueeze(2), dim=2) if self.new_block else xs + out.unsqueeze(2).pad((None, None, (xs.shape[2] - 1, 0), None))), aux, pre

def weighted_sum(xs:Tensor, w:Tensor) -> Tensor: return (xs * w.unsqueeze(-1)).sum(2)

class HyperConnection:
  def __init__(self, config:TransformerConfig, head:bool=False):
    self.count, self.eps, self.iters, self.norm_eps = (hc:=unwrap(config.hc)).count, hc.eps, hc.sinkhorn_iters, config.norm_eps
    self.pre_delayed = hc.pre_delayed
    self.fn = Linear(self.count * config.dim, (n:=self.count * (1 if head else 2 + self.count)), bias=False)
    self.base, self.scale = {"weight": Tensor.zeros(n)}, {"weight": Tensor.zeros(1 if head else 3)}

  def pre(self, xs:Tensor) -> tuple[Tensor, Tensor]:
    base, scale, mix = self.base["weight"], self.scale["weight"], self.fn(xs.flatten(2).rmsnorm(eps=self.norm_eps))
    return (mix[..., :self.count] * scale[0] + base[:self.count]).sigmoid() + self.eps, mix

  def mix(self, xs:Tensor) -> tuple[Tensor, Tensor]:
    pre, mix = self.pre(xs)
    return weighted_sum(xs, pre), mix

  def __call__(self, xs:Tensor, sublayer:Sublayer, pre:Tensor|None=None) -> tuple[Tensor, Tensor|None, Tensor|None]:
    """mHC: the sublayer sees a pre-weighted sum of the (B, T, hc, D) streams, its output is added back by post onto the streams mixed by comb"""
    if self.pre_delayed and pre is None: pre = Tensor([1.0] + [0.0] * (self.count - 1), device=xs.device)
    flat = xs.flatten(2)
    if _amd_target(xs.device) is not None and xs.dtype == dtypes.float32 and xs.uop.axis is None and self.count == 4:
      flat_pad = flat.pad_to(flat.max_shape).reshape(-1, flat.shape[-1])
      tokens, features = int(flat_pad.shape[0]), int(flat_pad.shape[-1])
      mix, base, scale = self.fn(flat_pad), self.base["weight"], self.scale["weight"]
      coeffs = (_run_kernel("amd_hc_coeffs", (tokens, 24), xs.device,
                            mix.float().contiguous(), flat_pad.float().contiguous(), base.float().contiguous(), scale.float().contiguous(),
                            tokens=tokens, features=features, iters=self.iters, eps=float(self.eps), norm_eps=float(self.norm_eps))
                if features % 32 == 0 else None)
      if coeffs is not None:
        coeffs = coeffs.reshape(*flat.max_shape[:-1], -1).shrink_to(*flat.shape[:-1], None)
        c = self.count
        own, post, comb = coeffs[..., :c], coeffs[..., c:2*c], coeffs[..., 2*c:].reshape(*flat.shape[:-1], c, c)
        out, aux = sublayer(weighted_sum(xs, own if pre is None else pre))
        return out.unsqueeze(2) * post.unsqueeze(-1) + (comb.transpose(-1, -2) @ xs), aux, None if pre is None else own
    (own, mix), base, scale = self.pre(xs), self.base["weight"], self.scale["weight"]
    post = (mix[..., self.count:2*self.count] * scale[1] + base[self.count:2*self.count]).sigmoid() * 2
    comb = (mix[..., 2*self.count:] * scale[2] + base[2*self.count:]).reshape(*mix.shape[:-1], self.count, self.count).softmax(-1) + self.eps
    # sinkhorn: normalize the columns then the rows, alternating, to make comb doubly stochastic
    for i in range(2 * self.iters - 1): comb = comb / (comb.sum(-1 if i % 2 else -2, keepdim=True) + self.eps)
    out, aux = sublayer(weighted_sum(xs, own if pre is None else pre))
    return out.unsqueeze(2) * post.unsqueeze(-1) + (comb.transpose(-1, -2) @ xs), aux, None if pre is None else own

class GroupedRMSNorm:  # x: (B, T, count, dim), w: (count*dim,)
  def __init__(self, count:int, dim:int, eps:float): self.weight, self.eps = Tensor.zeros(count*dim), eps
  def __call__(self, x:Tensor) -> Tensor: return x.rmsnorm(eps=self.eps) * self.weight.reshape(x.shape[-2:])

class GatedResidual(HyperConnection):
  def __init__(self, config:TransformerConfig, inject:bool=True):
    self.count, self.dim, low_rank = (hc:=unwrap(config.hc)).count, config.dim, hc.low_rank
    self.norm = GroupedRMSNorm(self.count, self.dim, config.norm_eps)
    self.down, self.up = Linear(self.count*self.dim, low_rank, bias=False), Linear(low_rank, self.count*self.dim, bias=False)
    if inject: self.inject = Linear(self.count*self.dim, self.count, bias=False)

  def mix(self, xs:Tensor) -> tuple[Tensor, Tensor]:
    xn = self.norm(xs).flatten(2)
    return (self.up((self.down(xn) / self.count).silu()).sigmoid() * xn).reshape(xs.shape).mean(2), xn

  def __call__(self, xs:Tensor, sublayer:Sublayer, pre:Tensor|None=None) -> tuple[Tensor, Tensor|None, Tensor|None]:
    mixed, xn = self.mix(xs)
    out, aux = sublayer(mixed)
    return xs + out.unsqueeze(2) * (self.inject(xn) / self.count).sigmoid().unsqueeze(-1) * 2, aux, pre

class LoopCtrl:
  def __init__(self, config:TransformerConfig):
    D, R, self.msg_query = config.dim, unwrap(config.loop).gate_rank, AttentionResidual(config, queries=4)
    self.down, self.gain, self.forget = ({n: Linear(i, o, bias=False) for n in ("q", "k", "v", "ffn")} for i, o in ((2*D, R), (R, D), (R, D)))
  def __call__(self, prev_pass:Tensor, h:Tensor, n:str) -> Tensor:
    i = ("q", "k", "v", "ffn").index(n)
    m, h = self.msg_query.mix(prev_pass)[:, :, i], h if h.ndim == 3 else h[:, :, i]  # h: (B, T, D), or (B, T, 3, D) for q, k and v
    z = self.down[n](h.rmsnorm(eps=1e-6).cat(m.rmsnorm(eps=1e-6), dim=-1))
    return h * (1 - self.forget[n](z).tanh()) + m * self.gain[n](z).tanh()

def _split_fused_out(y:Tensor, x_shape:tuple, spec:int|tuple[int, ...], nd_override:int|None=None) -> tuple[Tensor, ...]:
  nd = nd_override if nd_override is not None else (len(y.device) if isinstance(y.device, tuple) and y.uop.axis == len(x_shape) - 1 else 1)
  per_gpu = (int(y.shape[-1]) // (spec * nd),) * spec if isinstance(spec, int) else tuple(w // nd for w in spec)
  tot = sum(per_gpu)
  if nd == 1: return y.split(per_gpu, dim=-1)
  if all(isinstance(d, int) for d in x_shape[:-1]):
    return tuple(t.reshape(*x_shape[:-1], nd * w) for t, w in zip(y.reshape(*x_shape[:-1], nd, tot).split(per_gpu, dim=-1), per_gpu))
  yp = y.pad_to(y.max_shape)
  ms = tuple(int(d) for d in yp.shape[:-1])
  parts = tuple(t.reshape(*ms, nd * w) for t, w in zip(yp.reshape(*ms, nd, tot).split(per_gpu, dim=-1), per_gpu))
  return tuple(p.shrink(tuple((0, s) for s in (*x_shape[:-1], nd * w))) for p, w in zip(parts, per_gpu))

@functools.cache
def _make_amd_rmsnorm_fxn(rows:int, D:int, x_dt:DType, w_dt:DType, out_dt:DType, eps:float):
  D4, per_t = D // 4, (D // 4 + 255) // 256
  def _ld4(dt:DType, ptr:str, idx:str, var:str) -> str:
    if dt == dtypes.float32: return f"_f4 {var} = ((const _f4 *)({ptr}))[{idx}];"
    if dt == dtypes.half:
      return (f"_h4 _h_{var} = ((const _h4 *)({ptr}))[{idx}]; "
              f"_f4 {var} = (_f4){{(float)_h_{var}[0], (float)_h_{var}[1], (float)_h_{var}[2], (float)_h_{var}[3]}};")
    return (f"_u16x4 _b_{var} = ((const _u16x4 *)({ptr}))[{idx}]; "
            f"_f4 {var} = (_f4){{__builtin_bit_cast(float, ((unsigned int)_b_{var}[0]) << 16), "
            f"__builtin_bit_cast(float, ((unsigned int)_b_{var}[1]) << 16), "
            f"__builtin_bit_cast(float, ((unsigned int)_b_{var}[2]) << 16), "
            f"__builtin_bit_cast(float, ((unsigned int)_b_{var}[3]) << 16)}};")
  def _cast_x4(var:str) -> str:
    if x_dt == dtypes.float32: return ""
    if x_dt == dtypes.half:
      return f"{var} = (_f4){{(float)((_Float16){var}[0]), (float)((_Float16){var}[1]), (float)((_Float16){var}[2]), (float)((_Float16){var}[3])}};"
    return "".join(f"{{ float _f = {var}[{c}]; unsigned int _u = __builtin_bit_cast(unsigned int, _f); "
                   f"{var}[{c}] = __builtin_bit_cast(float, (_u + 0x7fffu + ((_u >> 16) & 1u)) & 0xffff0000u); }} " for c in range(4))
  def _st4(ptr:str, idx:str, var:str) -> str:
    if out_dt == dtypes.float32: return f"((_f4 *)({ptr}))[{idx}] = {var};"
    if out_dt == dtypes.half:
      return f"((_h4 *)({ptr}))[{idx}] = (_h4){{(_Float16){var}[0], (_Float16){var}[1], (_Float16){var}[2], (_Float16){var}[3]}};"
    return ("{ _u16x4 _o; " + "".join(
      f"{{ float _f = {var}[{c}]; unsigned int _u = __builtin_bit_cast(unsigned int, _f); "
      f"_o[{c}] = (unsigned short)((_u + 0x7fffu + ((_u >> 16) & 1u)) >> 16); }} "
      for c in range(4)) + f"((_u16x4 *)({ptr}))[{idx}] = _o; }}")
  sw = "".join(f"ss += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, ss), {0x1f | (off << 10)})); "
               for off in (16, 8, 4, 2, 1))
  raw_code = f"""({{
    typedef float _f4 __attribute__((ext_vector_type(4)));
    typedef _Float16 _h4 __attribute__((ext_vector_type(4)));
    typedef unsigned short _u16x4 __attribute__((ext_vector_type(4)));
    int r = @3@, tid = @4@;
    float *sh = (float *)(@5@);
    _f4 vals[{per_t}];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < {per_t}; k++) {{
      int i = tid + k * 256;
      if (i < {D4}) {{
        {_ld4(x_dt, "@1@", f"r * {D4} + i", "v")}
        vals[k] = v;
        ss += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
      }}
    }}
    {sw}
    if ((tid & 31) == 0) sh[tid >> 5] = ss;
    __builtin_amdgcn_s_barrier();
    if (tid == 0) {{
      float tot = 0.0f;
      for (int w = 0; w < 8; w++) tot += sh[w];
      sh[0] = 1.0f / __builtin_sqrtf(tot * {1.0 / D:.10e}f + {float(eps):.10e}f);
    }}
    __builtin_amdgcn_s_barrier();
    float inv = sh[0];
    #pragma unroll
    for (int k = 0; k < {per_t}; k++) {{
      int i = tid + k * 256;
      if (i < {D4}) {{
        _f4 xn = vals[k] * inv;
        {_cast_x4("xn")}
        {_ld4(w_dt, "@2@", "i", "wv")}
        _f4 ov = xn * wv;
        {_st4("@0@", f"r * {D4} + i", "ov")}
      }}
    }}
    0;
  }})"""
  code = re.sub(r"@(\w+)@", r"{\1}", raw_code.replace("{", "{{").replace("}", "}}"))
  def fxn(out_u:UOp, x_u:UOp, w_u:UOp) -> UOp:
    gid, lid = UOp.range(rows, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
    lds = UOp.alloc((8,), dtypes.float32, addrspace=AddrSpace.LOCAL)
    tok = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    r = UOp.native(code, shape=(), dtype=dtypes.int32, fmt=True).call(
      out_u.index(0), x_u.index(0), w_u.index(0), gid, lid, lds.index(0), inline=False)
    return UOp.sink(tok.index(0).store(r).end(lid).end(gid), arg=KernelInfo(name=f"amd_rmsnorm_{rows}x{D}", opts_to_apply=()))
  return fxn

def _amd_rmsnorm(norm:Callable[[Tensor], Tensor], x:Tensor) -> Tensor:
  if (getenv("AMD_RMSNORM", 1) and isinstance(norm, nn.RMSNorm) and norm.weight is not None
      and (t := _amd_target(x.device)) is not None and t[0] != 9
      and x.uop.axis is None and norm.weight.uop.axis is None and all(isinstance(d, int) for d in x.shape)
      and x.dtype in (dtypes.float32, dtypes.half, dtypes.bfloat16)
      and norm.weight.dtype in (dtypes.float32, dtypes.half, dtypes.bfloat16)):
    D, rows = int(x.shape[-1]), int(prod(x.shape[:-1]))
    if 1 <= rows <= 64 and 64 <= D <= 8192 and D % 16 == 0:
      out_dt = least_upper_dtype(x.dtype, norm.weight.dtype)
      def _raw(t:Tensor) -> Tensor:
        f = t.contiguous().reshape(-1)
        return f.bitcast(dtypes.uint16) if t.dtype != dtypes.float32 else f
      out = Tensor.empty(rows * D, dtype=dtypes.uint16 if out_dt != dtypes.float32 else dtypes.float32, device=x.device)
      fxn = _make_amd_rmsnorm_fxn(rows, D, x.dtype, norm.weight.dtype, out_dt, float(norm.eps))
      ret = Tensor.custom_kernel(out, _raw(x), _raw(norm.weight), fxn=fxn)[0]
      return (ret.bitcast(out_dt) if out_dt != dtypes.float32 else ret).reshape(*x.shape)
  return norm(x)

class FFNBlock:
  def __init__(self, config:TransformerConfig):
    self.config = config

    # --- RMSNorms --------------------------------------------------------
    self.attn_norm: Callable[[Tensor], Tensor] = nn.RMSNorm(config.dim, config.norm_eps)
    self.ffn_norm:  Callable[[Tensor], Tensor] = nn.RMSNorm(config.dim, config.norm_eps)
    if config.post_norm:
      self.post_attn_norm: Callable[[Tensor], Tensor] = nn.RMSNorm(config.dim, config.norm_eps)
      self.post_ffn_norm: Callable[[Tensor], Tensor] = nn.RMSNorm(config.dim, config.norm_eps)
    if config.residual_gate:
      self.attn_res_gate, self.ffn_res_gate = ResidualGate(config.dim), ResidualGate(config.dim)
    if config.hc is not None:
      hc = GatedResidual if config.hc.low_rank else HyperConnection
      self.hc_attn, self.hc_ffn = hc(config), hc(config)
      if config.hc.low_rank: self.attn_norm = self.ffn_norm = lambda x: x
    if config.ple is not None: self.ple = PLELayer(config)
    if config.attn_res_block_size:
      self.attn_res_score, self.ffn_res_score = AttentionResidual(config, config.attn_res_new_block), AttentionResidual(config)
    if config.loop: self.loop_ctrl = LoopCtrl(config)

    # --- feed-forward (MoE or dense) -------------------------------------
    if config.num_experts > 0:
      self.ffn_gate_inp = Linear(config.dim, config.num_experts, bias=config.expert_proj_bias)  # router
      if config.expert_bias: self.exp_probs_b = {"bias": Tensor.zeros(config.num_experts)}
      if config.expert_hash: self.ffn_gate_tid2eid = {"weight": Tensor.zeros(config.vocab_size, config.num_experts_per_tok, dtype=dtypes.int32)}
      expert_dim = config.expert_latent_dim or config.dim
      if not config.streamed_experts:
        if config.non_gated_ffn: self.ffn_up_exps = ExpertWeights(config.num_experts, expert_dim, config.hidden_dim, bias=config.expert_proj_bias)
        elif config.expert_gate_up: self.ffn_gate_up_exps = ExpertWeights(config.num_experts, expert_dim, 2*config.hidden_dim)
        else:
          self.ffn_gate_exps = ExpertWeights(config.num_experts, expert_dim, config.hidden_dim, bias=config.expert_proj_bias)
          self.ffn_up_exps = ExpertWeights(config.num_experts, expert_dim, config.hidden_dim, bias=config.expert_proj_bias)
        self.ffn_down_exps = ExpertWeights(config.num_experts, config.hidden_dim, expert_dim, bias=config.expert_proj_bias)
      if config.expert_output_norm: self.ffn_exp_norm = {"weight": Tensor.ones(config.num_experts, expert_dim)}
      if config.shared_expert_dim > 0:
        if not config.non_gated_ffn: self.ffn_gate_shexp = Linear(config.dim, config.shared_expert_dim, bias=False)
        self.ffn_up_shexp = Linear(config.dim, config.shared_expert_dim, bias=False)
        self.ffn_down_shexp = Linear(config.shared_expert_dim, config.dim, bias=False)
        if config.shared_expert_gate: self.ffn_gate_inp_shexp = {"weight": Tensor.zeros(config.dim)}
        if config.shared_expert_output_norm: self.ffn_shexp_norm = nn.RMSNorm(config.dim, config.norm_eps)
      if config.expert_latent_dim:
        self.ffn_routed_down, self.ffn_routed_up = Linear(config.dim, expert_dim, bias=False), Linear(expert_dim, config.dim, bias=False)
        self.ffn_routed_norm = nn.RMSNorm(expert_dim, config.norm_eps)
    else:
      if not config.non_gated_ffn: self.ffn_gate = Linear(config.dim, config.hidden_dim, bias=False)
      self.ffn_up      = Linear(config.dim, config.hidden_dim, bias=False)
      self.ffn_down    = Linear(config.hidden_dim, config.dim, bias=False)

  def _routed(self, x:Tensor, h:Tensor, tokens:Tensor|None=None) -> Tensor:
    assert not self.config.streamed_experts, "the gguf has no routed experts: an engine streams them in (in place of _routed)"
    h = h.unsqueeze(2)
    logits = self.ffn_gate_inp(x)
    bias = self.exp_probs_b["bias"] if hasattr(self, 'exp_probs_b') else None
    gating, normalize_topk = self.config.expert_gating_func, self.config.norm_topk_prob
    if gating == ExpertGating.SOFTMAX and bias is None and normalize_topk:
      gating, normalize_topk = ExpertGating.SOFTMAX_WEIGHT, False
    if   gating == ExpertGating.SOFTMAX_WEIGHT: scores = logits
    elif gating == ExpertGating.SOFTMAX:        scores = logits.softmax(-1)
    elif gating == ExpertGating.SIGMOID:        scores = logits.sigmoid()
    elif gating == ExpertGating.SQRT_SOFTPLUS:  scores = logits.softplus().sqrt()

    route_scores = scores if bias is None else scores + bias
    if self.config.expert_group_count > 1:
      groups = route_scores.unflatten(-1, (self.config.expert_group_count, -1))
      gscore = groups.topk(1 if bias is None else 2)[0].sum(-1)
      keep = topk_mask(gscore, self.config.expert_group_used)
      route_scores = keep.unsqueeze(-1).where(groups, -math.inf).flatten(-2)
    _, sel = pairwise_topk(route_scores, self.config.num_experts_per_tok)
    if hasattr(self, 'ffn_gate_tid2eid'): sel = self.ffn_gate_tid2eid["weight"][unwrap(tokens)]
    probs = scores.gather(-1, sel)
    if gating == ExpertGating.SOFTMAX_WEIGHT: probs = probs.softmax(-1)
    if normalize_topk: probs = probs / (probs.sum(axis=-1, keepdim=True) + 1e-20)
    probs = probs * self.config.routed_scaling_factor
    if self.config.non_gated_ffn: act = self.ffn_up_exps(sel, h).relu().square().contiguous()
    else:
      gate, up = self.ffn_gate_up_exps(sel, h).chunk(2, -1) if self.config.expert_gate_up else (self.ffn_gate_exps(sel, h), self.ffn_up_exps(sel, h))
      act = gated_activation(gate, up, self.config).contiguous()
    x_down = self.ffn_down_exps(sel, act)
    if hasattr(self, 'ffn_exp_norm'): x_down = x_down.float().rmsnorm(eps=self.config.norm_eps) * self.ffn_exp_norm["weight"][sel]
    out = (x_down * probs.unsqueeze(-1)).sum(axis=-2)
    return out.sum(0) if out.ndim == x.ndim + 1 else out

  def _feed_forward(self, x:Tensor, tokens:Tensor|None=None) -> Tensor:
    if hasattr(self, 'ffn_gate_inp'): return self._expert_output(self._routed(x, self._expert_input(x), tokens), self._shared(x))
    if self.config.non_gated_ffn:
      if hasattr(self, 'post_ffn_norm'):
        y = self.ffn_down((self.ffn_up(x).relu().square() * (1.0 / 256.0)).contiguous())
        return y if PARTIALS[0] else y * 256.0
      return self.ffn_down(self.ffn_up(x).relu().square())
    if hasattr(self, '_fused_ffn_gu'):
      g, u = _split_fused_out(self._fused_ffn_gu(x), x.shape, 2)
      return self.ffn_down(gated_activation(g, u, self.config))
    return self.ffn_down(gated_activation(self.ffn_gate(x), self.ffn_up(x), self.config))

  def _expert_input(self, x:Tensor) -> Tensor: return allgather_last(self.ffn_routed_down(x)) if self.config.expert_latent_dim else x
  def _shared(self, x:Tensor) -> Tensor|None:
    if not hasattr(self, 'ffn_up_shexp') and not hasattr(self, '_fused_shexp_gu'): return None
    if hasattr(self, '_fused_shexp_gu'):
      g, u = _split_fused_out(self._fused_shexp_gu(x), x.shape, 2)
      act = gated_activation(g, u, self.config)
    else:
      act = self.ffn_up_shexp(x).relu().square() if self.config.non_gated_ffn else gated_activation(self.ffn_gate_shexp(x), self.ffn_up_shexp(x),
                                                                                                    self.config)
    scaled = self.config.non_gated_ffn and hasattr(self, 'ffn_shexp_norm')
    if scaled: act = act * (1.0 / 256.0)
    shexp = self.ffn_down_shexp(act.contiguous())
    if hasattr(self, 'ffn_shexp_norm') and not PARTIALS[0]: shexp = self.ffn_shexp_norm(shexp.float() * (256.0 if scaled else 1.0))
    return shexp * (x * self.ffn_gate_inp_shexp["weight"]).sum(axis=-1, keepdim=True).sigmoid() if hasattr(self, 'ffn_gate_inp_shexp') else shexp
  def _expert_output(self, out:Tensor, shexp:Tensor|None) -> Tensor:
    if self.config.expert_latent_dim: out = allgather_last(self.ffn_routed_up(_amd_rmsnorm(self.ffn_routed_norm, out)))
    return out if shexp is None else out + shexp

  # given the token-prefix match, return how much cached state this block can still reuse
  def _reusable_prefix_len(self, prefix_len:int, cached_len:int) -> int: return prefix_len
  def _init_state(self, x:Tensor): raise NotImplementedError
  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None, live:UOp|None=None) -> Tensor: raise NotImplementedError
  def _indexer_mask(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None) -> Tensor|None:
    # a full indexer layer selects the top-k tokens for itself and the shared layers after it (MLATransformerBlock)
    return idx_mask
  def _attend(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None, live:UOp|None=None) -> tuple[Tensor, Tensor|None]:
    mask = self._indexer_mask(x, start_pos, idx_mask)
    return self._attention(x, start_pos, mask, live), mask

  def __call__(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None, tokens:Tensor|None=None, pre:Tensor|None=None,
               prev_pass:Tensor|None=None, live:UOp|None=None):
    self._init_state(x)
    if hasattr(self, 'ple'): self.ple._init_state(x)
    # we pass in the weights implicitly so we unpack the GGUF on the fly
    @function(precompile=True, allow_implicit=True)
    def _run(x:Tensor, start_pos:StartPos, idx_mask:Tensor|None, tokens:Tensor|None, pre:Tensor|None, prev_pass:Tensor|None, live:UOp|None):
      if hasattr(self, 'ple'): x = x + self.ple(x, start_pos)  # (B, T, hc, D)
      def attn_in(h): return h if prev_pass is None else Tensor.stack(*(self.loop_ctrl(prev_pass, h, n) for n in "qkv"), dim=2)
      def ffn_in(h): return h if prev_pass is None else self.loop_ctrl(prev_pass, h, "ffn")
      def default_res(xs, sublayer, pre, post_norm=None, res_gate=None):
        out, aux = sublayer(xs)
        if post_norm is not None: out = post_norm(out.float())
        return (res_gate(out, xs) if res_gate is not None else xs + out), aux, pre
      res_attn: Callable = functools.partial(default_res, post_norm=getattr(self, 'post_attn_norm', None),
                                             res_gate=getattr(self, 'attn_res_gate', None))
      res_ffn: Callable = functools.partial(default_res, post_norm=getattr(self, 'post_ffn_norm', None),
                                            res_gate=getattr(self, 'ffn_res_gate', None))
      attn_norm:Callable[[Tensor], Tensor] = functools.partial(_amd_rmsnorm, self.attn_norm)
      ffn_norm:Callable[[Tensor], Tensor] = functools.partial(_amd_rmsnorm, self.ffn_norm)
      if self.config.hc is not None: res_attn, res_ffn = self.hc_attn, self.hc_ffn
      elif self.config.attn_res_block_size:
        res_attn = functools.partial(self.attn_res_score, norm=attn_norm if prev_pass is None else None)
        res_ffn = functools.partial(self.ffn_res_score, norm=ffn_norm if prev_pass is None else None)
        if prev_pass is None: attn_norm = ffn_norm = lambda h: h
      x, mask, pre = res_attn(x, lambda h: self._attend(attn_norm(attn_in(h)), start_pos, idx_mask, live), pre)
      out, _, pre = res_ffn(x, lambda h: (self._feed_forward(ffn_norm(ffn_in(h)), tokens), None), pre)
      keep_mask = mask is not None and mask is not idx_mask
      return (out.contiguous(), *(t for t in (mask if keep_mask else None, pre) if t is not None))
    out, *rest = _run(x, start_pos, idx_mask, tokens, pre, prev_pass, live)
    if (hc:=self.config.hc) is not None and hc.pre_delayed: pre = rest.pop()
    return out, rest[0] if rest else (idx_mask if not hasattr(self, 'kv_source') or self.kv_source is not None else None), pre

class TransformerBlock(FFNBlock):
  def __init__(self, config:TransformerConfig):
    super().__init__(config)
    assert config.v_head_dim == config.head_dim, "TransformerBlock requires v_head_dim == head_dim"

    # --- attention projections (all linear, bias-free) ------------------
    q_proj_out       = config.head_dim * config.n_heads * (2 if config.attn_output_gate else 1)
    kv_proj_out      = config.head_dim * config.n_kv_heads
    if config.fused_qkv:
      self.attn_qkv  = Linear(config.dim, q_proj_out + 2 * kv_proj_out, bias=config.qkv_bias)
    else:
      self.attn_q    = Linear(config.dim, q_proj_out,  bias=config.qkv_bias)
      self.attn_k    = Linear(config.dim, kv_proj_out, bias=config.qkv_bias)
      self.attn_v    = Linear(config.dim, kv_proj_out, bias=config.qkv_bias)
    self.attn_output = Linear(config.head_dim * config.n_heads, config.dim, bias=config.attn_output_bias)
    if config.qk_norm: self.attn_q_norm, self.attn_k_norm = nn.RMSNorm(config.qk_norm, config.norm_eps), nn.RMSNorm(config.qk_norm, config.norm_eps)
    if config.attn_sinks: self.attn_sinks = {"weight": Tensor.zeros(config.n_heads)}
    self.indexer = Indexer(config) if config.indexer else None

  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None, live:UOp|None=None) -> Tensor:
    B, T, _ = x.shape
    if hasattr(self, 'attn_qkv'):
      qkv = self.attn_qkv(x)
      G = len(qkv.device) if isinstance(qkv.device, tuple) and qkv.uop.axis == 2 else 1
      q_s = (self.config.head_dim * self.config.n_heads * (2 if self.config.attn_output_gate else 1)) // G
      kv_s = (self.config.head_dim * self.config.n_kv_heads) // G
      if G > 1:
        q, k, v = (t.reshape(B, T, -1) for t in qkv.reshape(B, T, G, q_s + 2 * kv_s).split((q_s, kv_s, kv_s), dim=3))
      else:
        q, k, v = qkv.split((q_s, kv_s, kv_s), dim=-1)
    else:
      q, k, v = self.attn_q(x), self.attn_k(x), self.attn_v(x)
    if self.config.qk_norm and self.config.qk_norm != self.config.head_dim: q, k = self.attn_q_norm(q), self.attn_k_norm(k)
    if self.config.attn_output_gate:
      qg = q.reshape(B, T, self.config.n_heads, 2, self.config.head_dim)
      q, gate = qg[:, :, :, 0, :], qg[:, :, :, 1, :].reshape(B, T, self.config.n_heads * self.config.head_dim)
    q = q.reshape(B, T, self.config.n_heads,    self.config.head_dim).transpose(1, 2)  # (B,H,T,Hd)
    k = k.reshape(B, T, self.config.n_kv_heads, self.config.head_dim).transpose(1, 2)  # (B,KvH,T,Hd)
    v = v.reshape(B, T, self.config.n_kv_heads, self.config.head_dim).transpose(1, 2)  # (B,KvH,T,Hd)
    if self.config.qk_norm == self.config.head_dim: q, k = self.attn_q_norm(q), self.attn_k_norm(k)

    if self.config.rope_dim > 0:
      freqs = Tensor.stack(*(self.freqs_cis[p:p+T] for p in start_pos))
      q = apply_rope(q[..., :self.config.rope_dim], freqs, self.config.rope_interleave).cat(q[..., self.config.rope_dim:], dim=-1)
      k = apply_rope(k[..., :self.config.rope_dim], freqs, self.config.rope_interleave).cat(k[..., self.config.rope_dim:], dim=-1)
    if self.config.global_attention_scale is not None and not self.config.sliding_window:
      s = math.sqrt(self.config.global_attention_scale)
      q, k = q * s, k * s

    # NOTE: we don't want to change self.cache_kv, the function API doesn't support this well
    kv_in, cap = Tensor.stack(k, v), int(self.cache_kv.shape[3])
    is_ring = cap < self.config.max_context
    if is_ring:
      assert len(start_pos) == 1 and cap >= self.config.sliding_window - 1 + int(kv_in.max_shape[3])
      sp = start_pos[0]
      if not resolve(T != 1): assigned_kv = _update_cache(self.cache_kv, kv_in, (sp % cap,), 3)
      else:
        j = Tensor.arange(cap).to(x.device)
        off = (j + cap - Tensor(sp, device=x.device) % cap) % cap
        kv_pad = kv_in.pad_to((*kv_in.shape[:3], kv_in.max_shape[3], kv_in.shape[4])).cast(self.cache_kv.dtype).contiguous()
        idx = off.clip(0, kv_in.max_shape[3] - 1)
        updated = (off < Tensor(T, device=x.device)).reshape(1, 1, 1, cap, 1).where(kv_pad[:, :, :, idx], self.cache_kv)
        assigned_kv = Tensor(self.cache_kv.uop.after(self.cache_kv.uop.store(updated.uop)))
    else:
      if len(start_pos) == 1:
        assigned_kv = _update_cache(self.cache_kv, kv_in, start_pos, 3)
      else:
        assigned_kv = _update_cache(self.cache_kv.transpose(0, 1), kv_in.transpose(0, 1), start_pos, 3)
    # optional custom flash attention speedup on the KV cache (full, sliding-window, ring-buffered, and multi-token verify)
    if idx_mask is None and not hasattr(self, 'attn_sinks') and len(start_pos) == 1 and (target := _amd_target(x.device)) is not None:
      kv, T_real, sp, sw = assigned_kv, q.shape[2], start_pos[0], self.config.sliding_window
      q_in = (q if not isinstance(T_real, UOp) else q.pad_to((*q.shape[:2], q.max_shape[2], q.shape[3]))).half()
      q_shard = tuple(int(d) for d in q_in.uop.max_shard_shape)
      sh_b, sh_h, sh_m, D = q_shard
      _, _, sh_hkv, N_phys, _ = (int(d) for d in kv.uop.max_shard_shape)
      q_axis, valid_kv = q_in.uop.axis, sp if isinstance(sp, UOp) else UOp.const(int(sp))
      valid_kv_offset, attn = T_real if isinstance(T_real, int) else 0, None
      if resolve(T_real == 1, False) and sh_m == 1 and not sw and not is_ring and D % 64 == 0 and 1 <= D <= 512 \
          and 1 <= (group := sh_h // sh_hkv) <= 8 and N_phys % 64 == 0:
        attn = _run_kernel("amd_flash_decode", q_shard, q_in.device, q_in, kv, valid_kv, axis=q_axis, B=sh_b, H_KV=sh_hkv, G=group,
                           d_blks=D // 64, n_blks=N_phys // 64, C=min(max(8, 64 // (sh_b * sh_hkv)), 64, ceildiv(N_phys, 64)),
                           valid_kv_offset=valid_kv_offset)
      elif isinstance(T_real, int) and 1 <= sh_m <= 16 and D % 64 == 0 and 1 <= D <= 512 \
          and 1 <= (group := sh_h // sh_hkv) <= 8 and N_phys % 64 == 0:
        eff_n = min(sw, N_phys) if sw > 0 else N_phys
        attn = _run_kernel("amd_flash_decode_mt", q_shard, q_in.device, q_in, kv, valid_kv, axis=q_axis, B=sh_b, H_KV=sh_hkv, G=group,
                           d_blks=D // 64, n_blks=N_phys // 64, C=min(max(4, 64 // (sh_b * sh_m * sh_hkv)), 32, ceildiv(eff_n, 64)),
                           q_len=sh_m, window=sw, ring=int(is_ring), valid_kv_offset=valid_kv_offset)
      elif target[0] != 9 and D % 64 == 0 and 1 <= D <= 512 and N_phys % 32 == 0 and (q_t := int(q_in.shape[2])) % 32 == 0:
        if sw or is_ring:
          if target[0] == 12:
            attn = _run_kernel("rdna4_flash_attn_win", q_shard, q_in.device, q_in, kv, valid_kv,
                               T_real if isinstance(T_real, UOp) else UOp.const(q_t), axis=q_axis, B=sh_b, H=sh_h, H_KV=sh_hkv,
                               m_blks=q_t // 32, d_blks=D // 64, n_blks=N_phys // 32, valid_kv_offset=valid_kv_offset,
                               q_start_from_end=0 if isinstance(T_real, UOp) else 1, window=sw, ring=int(is_ring))
        else:
          attn = _run_kernel(f"{'rdna4' if target[0] == 12 else 'rdna3'}_flash_attn", q_shard, q_in.device, q_in, kv, valid_kv,
                             T_real if isinstance(T_real, UOp) else UOp.const(q_t), axis=q_axis, B=sh_b, H=sh_h, H_KV=sh_hkv, m_blks=q_t // 32,
                             d_blks=D // 64, n_blks=N_phys // 32, valid_kv_offset=valid_kv_offset,
                             q_start_from_end=0 if isinstance(T_real, UOp) else 1)
      if attn is not None:
        attn = (attn if not isinstance(T_real, UOp) else attn[:, :, :T_real]).transpose(1, 2).reshape(B, T, -1)
        return self.attn_output(attn if not self.config.attn_output_gate else (attn * gate.sigmoid()))
    if is_ring:
      k, v = assigned_kv[0], assigned_kv[1]
      end = Tensor(sp, device=x.device) + Tensor(T, device=x.device)
      pad_q = isinstance(T, UOp) and int(q.max_shape[2]) >= 16
      q_len = int(q.max_shape[2]) if pad_q else T
      t_idx = Tensor.arange(q_len).to(x.device)
      if pad_q: t_idx = t_idx.minimum(Tensor(T, device=x.device) - 1)
      q_pos = Tensor(sp, device=x.device) + t_idx.reshape(1, 1, q_len, 1)
      k_pos = (end - 1 - (end - 1 + cap - Tensor.arange(cap).to(x.device)) % cap).reshape(1, 1, 1, cap)
      mask: Tensor|None = ((k_pos >= 0) & (k_pos <= q_pos) & (k_pos > q_pos - self.config.sliding_window)).where(0.0, -math.inf).cast(
        k.dtype if pad_q else x.dtype)
      if pad_q: q = q.pad_to(q.max_shape).cast(k.dtype)
    else:
      assigned_kv = _cache_prefix(assigned_kv, start_pos, T, 3)
      if len(start_pos) > 1: assigned_kv = assigned_kv.transpose(0, 1)
      k, v = assigned_kv[0], assigned_kv[1]
      mask = (idx_mask.repeat_interleave(self.config.n_heads // int(idx_mask.shape[1]), dim=1) if idx_mask is not None else
              _causal_mask(x, start_pos, self.config.sliding_window))
    attn = sink_attention(q, k, v, mask, self.attn_sinks["weight"].reshape(1, -1, 1, 1) if hasattr(self, 'attn_sinks') else None)  # (B,H,T,Hd)
    if isinstance(q.shape[2], int) and isinstance(T, UOp): attn = attn.contiguous()[:, :, :T]
    attn = attn.transpose(1, 2).reshape(B, T, -1)                                    # back to (B,T,D)
    return self.attn_output(attn if not self.config.attn_output_gate else (attn * gate.sigmoid()))

  def _indexer_mask(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None) -> Tensor|None:
    if self.indexer is None or self.config.max_context <= self.indexer.idx.top_k: return idx_mask
    return self.indexer(x, x, start_pos, self.freqs_cis)

  def _kv_cache_len(self, x:Tensor) -> int:
    if not self.config.sliding_window or self.indexer is not None or x.shape[0] != 1: return self.config.max_context
    sw = self.config.sliding_window
    return min(self.config.max_context, 1 << (sw + max(int(x.max_shape[1]), min(1024, sw * 2)) - 1).bit_length())

  def _reusable_prefix_len(self, prefix_len:int, cached_len:int) -> int:
    if hasattr(self, "cache_kv") and (cap:=int(self.cache_kv.shape[3])) < self.config.max_context:
      return prefix_len if cached_len <= cap or cached_len - prefix_len <= cap - self.config.sliding_window + 1 else 0
    return prefix_len

  def _init_state(self, x:Tensor):
    if not hasattr(self, "cache_kv"):
      # zeroed so the flash kernels can safely read whole tiles past the valid region (masked lanes multiply by 0)
      self.cache_kv = Tensor.zeros(2, x.shape[0], self.config.n_kv_heads, self._kv_cache_len(x), self.config.head_dim,
                                   dtype=dtypes.half, device=x.device if isinstance(x.device, str) else None)
      if isinstance(x.device, tuple): self.cache_kv = self.cache_kv.shard(x.device, 2).realize()
      if self.config.rope_dim > 0:
        self.freqs_cis = precompute_freqs_cis(self.config.rope_dim, self.config.max_context + x.max_shape[1]-1, self.config.rope_theta,
                                              device=x.device, yarn=self.config.yarn)
    if self.indexer: self.indexer._init_state(x)

class RelAttentionBlock(TransformerBlock):
  def __init__(self, config:TransformerConfig):
    super().__init__(config)
    ra, H, Hkv, hd, D = unwrap(config.rel_attn), config.n_heads, config.n_kv_heads, config.head_dim, config.dim
    self.attn_gate, self.attn_rel, self.attn_sink_proj = (Linear(D, n, bias=False) for n in (H*hd, H*ra.length, H))
    self.attn_q_clip, self.attn_rel_clip = {"weight": Tensor.zeros(H, hd)}, {"weight": Tensor.zeros(H, ra.length)}
    self.attn_rel_bias = {"weight": Tensor.zeros(config.sliding_window or ra.extent, ra.length)}
    self.attn_k_conv, self.attn_v_conv = ({"weight": Tensor.zeros(Hkv*hd, ra.conv_kernel)} for _ in range(2))
    self.attn_post_conv, self.ffn_post_conv = ({"weight": Tensor.zeros(D, ra.conv_kernel)} for _ in range(2))
    if not config.sliding_window:
      self.attn_q_inp_norm, self.attn_k_inp_norm, self.attn_v_inp_norm, self.attn_norm = *(nn.RMSNorm(D, config.norm_eps) for _ in "qkv"), lambda x: x
      self.attn_k_conv_proj, self.attn_v_conv_proj = (Linear(D, Hkv*ra.conv_kernel, bias=False) for _ in range(2))
      if config.attn_res_block_size: self.attn_res_score = AttentionResidual(config, config.attn_res_new_block, 3)

  def _kv_cache_len(self, x:Tensor) -> int: return self.config.max_context
  def _reusable_prefix_len(self, prefix_len:int, cached_len:int) -> int: return prefix_len if prefix_len == cached_len else 0

  def _conv(self, conv:dict[str, Tensor], x:Tensor, taps:Tensor|None=None) -> Tensor:
    (B, T, C), T_pad, H, w = x.shape, x.max_shape[1], self.config.n_kv_heads, conv["weight"]
    if taps is not None: w = w + taps.pad_to((B, T_pad, taps.shape[-1])).reshape(B, T_pad, H, -1).flip(-1).repeat_interleave(int(C)//H, dim=2)
    out, store = short_conv(self.conv_states[conv["weight"]], x, w, self.initial, silu=False)
    return Tensor(((x + out[:, :T]) / math.sqrt((1 if taps is None else 2) * w.shape[-1] + 1)).contiguous().uop.after(store))

  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None, live:UOp|None=None) -> Tensor:
    assert len(start_pos) == 1, "independent positions are not supported for relative attention"
    (B, T), cfg, ra, H, window = x.shape[:2], self.config, unwrap(self.config.rel_attn), self.config.n_heads, self.config.sliding_window
    self.initial, pos = Tensor(start_pos[0]).eq(0), Tensor(start_pos[0]) + Tensor.arange(T)
    log_scale = 1 if window else (1 + ra.log_scale_alpha * ((pos + 1).float() / ra.log_scale_floor).maximum(1).log()).reshape(1, T, 1, 1)
    xq, xk, xv = (x, x, x) if x.ndim == 3 else (x[:, :, 0], x[:, :, 1], x[:, :, 2])
    if not window: xq, xk, xv = self.attn_q_inp_norm(xq), self.attn_k_inp_norm(xk), self.attn_v_inp_norm(xv)
    q = self.attn_q(xq).reshape(B, T, H, -1).float() * self.attn_q_clip["weight"]
    k = self._conv(self.attn_k_conv, self.attn_k(xk), None if window else self.attn_k_conv_proj(xk)).reshape(B, T, cfg.n_kv_heads, -1)
    v = self._conv(self.attn_v_conv, self.attn_v(xv), None if window else self.attn_v_conv_proj(xv)).reshape(B, T, cfg.n_kv_heads, -1)
    q, k, v = clip_norm(q, ra.qk_clip) * log_scale, clip_norm(k, ra.qk_clip), v.rmsnorm(eps=cfg.norm_eps)
    kv = _cache_prefix(ckv:=_update_cache(self.cache_kv.transpose(0, 1), Tensor.stack(k, v, dim=1).transpose(2, 3), start_pos, 3), start_pos, T, 3)
    rel_q = clip_norm(self.attn_rel(xq).reshape(B, T, H, -1).float() * self.attn_rel_clip["weight"], ra.rel_clip) * log_scale
    rel = (rel_q @ self.attn_rel_bias["weight"].T).transpose(1, 2)  # (B, H, T, E)
    dist = (pos.reshape(T, 1) - Tensor.arange(kv.shape[3])).clamp(0, rel.shape[-1])
    bias = rel.pad((0, 1)).contiguous().gather(-1, dist.expand(B, H, T, -1).cast(dtypes.int32))
    if (mask:=_causal_mask(x, start_pos, window)) is not None: bias = bias + mask
    sink = self.attn_sink_proj(xq).transpose(1, 2).unsqueeze(-1).float().contiguous()
    N, Hkv, D, sp, attn = int(self.cache_kv.shape[3]), cfg.n_kv_heads, cfg.head_dim, start_pos[0], None
    if _amd_target(x.device) is not None and isinstance(B, int) and B <= 64 and resolve(T == 1, False) and D % 64 == 0 and D <= 512 \
       and H // Hkv <= 8 and N % 64 == 0 and rel.shape[-1] <= 65536 and all(t.uop.axis is None for t in (q, rel, ckv)):
      attn = _run_kernel("amd_flash_decode_rel", (B, H, 1, D), x.device, q.transpose(1, 2).half(), ckv.transpose(0, 1), rel, sink.reshape(B, H, 1),
                         sp if isinstance(sp, UOp) else UOp.const(sp), B=B, H_KV=Hkv, G=H // Hkv, d_blks=D // 64, n_blks=N // 64,
                         C=min(max(8, 64 // (B * Hkv)), 64, ceildiv(N, 64)), valid_kv_offset=1, window=window, extent=int(rel.shape[-1]))
    attn = (sink_attention(q.transpose(1, 2), kv[:, 0], kv[:, 1], bias, sink) if attn is None else attn).transpose(1, 2).reshape(B, T, -1)
    return self._conv(self.attn_post_conv, self.attn_output(attn * self.attn_gate(xq).sigmoid()))

  def _feed_forward(self, x:Tensor, tokens:Tensor|None=None) -> Tensor: return self._conv(self.ffn_post_conv, super()._feed_forward(x, tokens))

  def _init_state(self, x:Tensor):
    if not hasattr(self, "conv_states"):
      self.conv_states = {w: Tensor.zeros(x.shape[0], w.shape[1]-1, w.shape[0], device=x.device).clone()
                          for w in (c["weight"] for c in (self.attn_k_conv, self.attn_v_conv, self.attn_post_conv, self.ffn_post_conv))}
    super()._init_state(x)

class PLELayer:
  def __init__(self, config:TransformerConfig):
    self.table: GGUFPackedTable
    self.ple, self.count, self.dim = unwrap(config.ple), unwrap(config.hc).count, config.dim
    self.max_context, self.hist, width = config.max_context, (self.ple.conv_kernel - 1) * len(self.ple.multipliers), self.count * config.dim
    rows = len(self.ple.vocab_sizes) * self.ple.head_dim
    if self.ple.conv_kernel:
      self.key, self.value = (Linear(rows, out, bias=False) for out in (width, config.dim))
      self.norm_key, self.norm_query, self.norm_conv = (GroupedRMSNorm(self.count, self.dim, config.norm_eps) for _ in range(3))
      self.conv1d = {"weight": Tensor.zeros(width, self.ple.conv_kernel)}
    else: self.kv, self.gate, self.eps = Linear(rows, width + config.dim, bias=False), {"weight": Tensor.zeros(self.count, self.dim)}, config.norm_eps

  def _init_state(self, x:Tensor):
    if self.ple.conv_kernel and not hasattr(self, "conv_state"):
      self.conv_state = Tensor.zeros(x.shape[0], self.hist, self.count*self.dim, device=x.device).clone()

  def write_rows(self, tokens:list[int], start_pos:int, n_toks:int, chunk_size:int):
    # hash the n-grams ending at each token (t0*m0 ^ t1*m1 ^ ..., pad before the start or a pad)
    ple, n, ids, offsets = self.ple, len(self.ple.multipliers), [], list(itertools.accumulate(self.ple.vocab_sizes, initial=self.ple.offset))
    for p in range(start_pos, start_pos+n_toks):
      ctx = [ple.pad if p < i or ple.cut_at_pad and ple.pad in tokens[p-i:p] else tokens[p-i] for i in range(n)]
      if ple.token_map: ctx = [ple.token_map[c] for c in ctx]
      hashes = list(itertools.accumulate((c*m for c,m in zip(ctx, ple.multipliers)), lambda a,b: a^b))[1:]
      ids.append([hashes[j*(n-1)//len(ple.vocab_sizes)] % v + o for j,(v,o) in enumerate(zip(ple.vocab_sizes, offsets))])
    self.table.write(start_pos, ids, self.max_context+chunk_size)

  def __call__(self, x:Tensor, start_pos:StartPos) -> Tensor:
    assert len(start_pos) == 1, "independent positions are not supported for per-layer embeddings"
    pos = start_pos[0]
    (B, T), T_pad, n = x.shape[:2], x.max_shape[1], len(self.ple.multipliers)
    emb = self.table.read(pos, T_pad, x.device).reshape(B, T_pad, -1)[:, :T].float()
    k, v = (self.key(emb), self.value(emb)) if self.ple.conv_kernel else self.kv(emb).split([self.count*self.dim, self.dim], dim=-1)
    k = k.reshape(x.shape)
    kq = self.norm_key(k) * self.norm_query(x) if self.ple.conv_kernel else k.rmsnorm(eps=self.eps) * self.gate["weight"] * x.rmsnorm(eps=self.eps)
    s = kq.sum(-1, keepdim=True) * self.dim**-0.5
    gated = v.unsqueeze(2) * (s.sign() * s.abs().clamp(min_=1e-6).sqrt()).sigmoid()
    if not self.ple.conv_kernel: return gated
    conv, store = short_conv(self.conv_state, self.norm_conv(gated).flatten(2), self.conv1d["weight"], Tensor(pos).eq(0), n)
    return Tensor((gated + conv[:, :T].reshape(gated.shape)).contiguous().uop.after(store))

class Indexer:
  def __init__(self, config:TransformerConfig, compressor:Compressor|None=None):
    self.idx, self.max_context = (idx:=unwrap(config.indexer)), config.max_context
    self.attn_q_b = Linear(config.q_lora_rank or config.dim, idx.n_heads * idx.head_dim, bias=False)
    if compressor is not None: self.compressor = compressor
    elif not config.compress_ratios:
      self.attn_k = Linear(config.dim, idx.head_dim, bias=False)
      self.k_norm = (nn.RMSNorm if idx.msa or idx.qsa else nn.LayerNorm)(idx.head_dim, eps=idx.norm_eps)
    if idx.msa or idx.qsa: self.q_norm = nn.RMSNorm(idx.head_dim, eps=idx.norm_eps)
    else: self.proj = Linear(config.dim, idx.n_heads, bias=False)
    if idx.kpool > 1 and not (idx.msa or idx.qsa or config.compress_ratios):
      self.compressor_gate, self.compressor_ape = Linear(config.dim, idx.head_dim, bias=False), {"weight": Tensor.zeros(idx.kpool, idx.head_dim)}

  def _init_state(self, x:Tensor):
    if hasattr(self, "compressor"): self.compressor._init_state(x)
    elif hasattr(self, "attn_k") and not hasattr(self, "cache_kg"):
      self.cache_kg = Tensor.zeros(x.shape[0], round_up(self.max_context, self.idx.kpool),
                                  *((2, self.idx.head_dim) if hasattr(self, "compressor_gate") else (self.idx.head_dim,)),
                                  dtype=dtypes.half, device=x.device)

  def store_keys(self, x:Tensor, start_pos:StartPos, rot:Tensor|None) -> Tensor:
    idx = self.idx
    k = self.attn_k(x) if idx.qsa else self.k_norm(self.attn_k(x))
    if rot is not None and not idx.qsa:
      k = apply_rope(k[..., :idx.rope_dim].unsqueeze(1), rot, idx.rope_interleave).squeeze(1).cat(k[..., idx.rope_dim:], dim=-1)
    if hasattr(self, "compressor_gate"): k = k.stack(self.compressor_gate(x), dim=2)
    return _update_cache(self.cache_kg, k, start_pos, 1)

  def __call__(self, x:Tensor, q:Tensor, start_pos:StartPos, freqs:Tensor|None=None, index_k:Tensor|None=None, idx_mask:Tensor|None=None) -> Tensor:
    (B, T, _), idx, S = x.shape, self.idx, ssimplify(smax(start_pos) + x.shape[1])
    P = round_up(S, idx.kpool)
    if index_k is None and hasattr(self, "compressor"): index_k = self.compressor(x, start_pos, unwrap(freqs))
    rot = Tensor.stack(*(unwrap(freqs)[p:p+T] for p in start_pos)) if idx.rope_dim else None
    keys = None if index_k is not None else self.store_keys(x, start_pos, rot)
    iq = self.attn_q_b(q).reshape(B, T, idx.n_heads, idx.head_dim)
    if idx.msa or idx.qsa: iq = self.q_norm(iq)
    if rot is not None:
      iq = apply_rope(iq.transpose(1, 2), rot, idx.rope_interleave, index_k is not None).transpose(1, 2)
    if index_k is None and idx.kpool == 1 and not (idx.msa or idx.qsa) and idx.head_dim % 16 == 0 and len(start_pos) == 1 \
       and amd_custom_kernels_supported(x.device):
      w = self.proj(x) * (idx.n_heads * idx.head_dim)**-0.5
      iq, w = iq.pad_to(iq.max_shape), w.pad_to(w.max_shape)
      return topk_indices(indexer_scores(iq, unwrap(keys), w, start_pos[0], S), idx.top_k, S).reshape(B, iq.shape[1], -1)[:, :T]
    if index_k is not None: k = index_k.float()
    elif hasattr(self, "compressor_gate"):
      kg = unwrap(keys)[:, :P].float().reshape(B, -1, idx.kpool, 2, idx.head_dim)
      k = ((kg[..., 1, :] + self.compressor_ape["weight"]).softmax(2) * kg[..., 0, :]).sum(2)
    else: k = unwrap(keys)[:, :P].float()
    if idx.qsa:
      k, rot = self.k_norm(k.reshape(B, -1, idx.kpool, idx.head_dim).mean(2)), unwrap(freqs)[:self.max_context:idx.kpool][:P // idx.kpool]
      k = apply_rope(k[..., :idx.rope_dim].unsqueeze(1), rot, idx.rope_interleave).squeeze(1).cat(k[..., idx.rope_dim:], dim=-1)
    scores = iq @ k.transpose(-1, -2).unsqueeze(1)
    if idx.msa:   scores = scores.reshape(B, T, idx.n_heads, scores.shape[-1] // idx.kpool, idx.kpool).max(-1).transpose(1, 2)
    elif idx.qsa: scores = (scores.relu() * idx.head_dim**-0.5).sum(2).unsqueeze(1)
    else:         scores = (scores.relu() * (self.proj(x) * (idx.n_heads * idx.head_dim)**-0.5).unsqueeze(-1)).sum(2).unsqueeze(1)
    # the query sees the top_k/kpool best complete pools and the tokens of its own pool while incomplete (the tail)
    q_pos = Tensor.stack(*(Tensor(p) for p in start_pos)).reshape(-1, 1, 1, 1) + Tensor.arange(T).reshape(1, 1, T, 1)
    k_pos = Tensor.arange(S)
    scores = ((Tensor.arange(scores.shape[-1]) + 1) * idx.kpool <= q_pos + 1).where(scores, -math.inf)
    if index_k is not None:
      cand = idx_mask[:, 1:] if idx_mask is not None and idx_mask.shape[1] == 2 else None
      if cand is not None: scores = cand.where(scores, -math.inf)
      picked = topk_mask(scores, idx.top_k // idx.kpool) & (scores > -math.inf)
      if cand is not None: return picked.cat(cand, dim=1)
      if idx.candidates is None: return picked
      top_k_blocks, block_size, n = idx.candidates.top_k_blocks, idx.candidates.block_size, scores.shape[-1]
      blocks = scores.pad((0, -n % block_size), value=-math.inf).reshape(*scores.shape[:-1], -1, block_size).max(-1)
      blocks = (Tensor.arange(blocks.shape[-1]) == ((q_pos + 1) // idx.kpool - 1) // block_size).where(math.inf, blocks)
      return picked.cat(topk_mask(blocks, min(top_k_blocks, int(blocks.shape[-1]))).repeat_interleave(block_size, dim=-1)[..., :n], dim=1)
    if idx.msa: scores = (Tensor.arange(scores.shape[-1]) == q_pos // idx.kpool).where(math.inf, scores)
    # selected incomplete pools add only tail/future tokens, handled by the final tail and causal mask
    picked = topk_mask(scores, idx.top_k // idx.kpool).repeat_interleave(idx.kpool, dim=-1)[..., :S]
    return ((picked | (k_pos >= (q_pos + 1) // idx.kpool * idx.kpool)) & (k_pos <= q_pos)).where(0.0, -math.inf).cast(x.dtype)

class Compressor:
  def __init__(self, config:TransformerConfig, ratio:int, dim:int, stride:int|None=None):
    self.ratio, self.span, self.dim, self.max_context, self.stride = ratio, 1 + (ratio == 4), dim, config.max_context, stride or ratio
    self.kv, self.norm = Linear(config.dim, dim * self.span, bias=False), nn.RMSNorm(dim, config.norm_eps)
    if ratio > 1: self.gate = Linear(config.dim, dim * self.span, bias=False)
    if not config.kv_source_layers: self.ape = {"weight": Tensor.zeros(ratio, dim * self.span)}

  def _init_state(self, x:Tensor):
    if not hasattr(self, "cache_pools"):
      self.cache_kg = Tensor.empty(x.shape[0], self.ratio * self.span, 2, self.dim * self.span, device=x.device)
      # zeroed: a NaN in the masked incomplete pools would still poison the attention
      self.cache_pools = Tensor.zeros(x.shape[0], ceildiv(self.max_context + x.max_shape[1], self.stride) + 2, self.dim,
                                      dtype=dtypes.half, device=x.device).clone()

  def pool(self, x:Tensor, start_pos:StartPos) -> Tensor:
    B, d, r, pos = x.shape[0], self.dim, self.ratio, start_pos[0]
    kv, n_pools = self.kv(x), ceildiv(x.max_shape[1] + r - 1, r)
    kg, store = rolling_window(self.cache_kg, kv.stack(self.gate(x) if r > 1 else kv.zeros_like(), dim=2), Tensor(pos).eq(0))
    kg = Tensor(kg.uop.after(store)).pad_to((B, self.cache_kg.shape[1] + n_pools*r, *kg.shape[2:])) # (B, r*span + n_pools*r, 2, d*span)
    groups = kg[:, r-pos%r:r-pos%r+(n_pools+self.span-1)*r].reshape(B, -1, r, 2, kg.shape[-1])
    ape = self.ape["weight"] if hasattr(self, "ape") else Tensor.zeros(1, dtype=kg.dtype, device=kg.device)
    if self.span > 1:
      empty = Tensor([0.0, -math.inf], device=kg.device).reshape(2, 1)
      prev = ((Tensor.arange(n_pools) == 0) & (Tensor(pos) < r)).reshape(1, n_pools, 1, 1, 1).where(empty, groups[:, :-1, ..., :d])
      groups, ape = prev.cat(groups[:, 1:, ..., d:], dim=2), ape[:, :d].cat(ape[:, d:])
    return self.norm(((groups[..., 1, :] + ape).softmax(2) * groups[..., 0, :]).sum(2))

  def __call__(self, x:Tensor, start_pos:StartPos, freqs:Tensor, pools:Tensor|None=None) -> Tensor:
    first_pool, pools = start_pos[0] // self.ratio, self.pool(x, start_pos) if pools is None else pools
    rot = freqs[::self.ratio][first_pool:first_pool+pools.shape[1]]
    return _update_cache(self.cache_pools, apply_rope(pools.unsqueeze(1), rot, True, True).squeeze(1), (first_pool,), 1)

def _heads(x:Tensor, w:Tensor) -> Tensor:
  B, H, T, I = x.shape
  N = x.max_shape[2]
  if (target := _amd_target(x.device)) is not None and isinstance(I, int) and (found := find_packed(w, I)) is not None and found[0] in _QUANT_TYPES:
    qt, raw = found
    dev, out_f, ndev = raw.device, int(w.shape[1]), len(raw.device) if isinstance(raw.device, tuple) else 1
    x_p = x.pad_to(x.max_shape) if not isinstance(T, int) else x
    x_flat = (x_p.reshape(H * N, I) if B == 1 else x_p.transpose(0, 1).reshape(H * B * N, I)).float().contiguous()
    local_h = int(H) // ndev if w.uop.axis == 0 else int(H)
    raw_bytes = int(prod(int(d) for d in raw.uop.max_shard_shape))
    lut = _iq_lut(qt, dev)
    out = _run_kernel("amd_gemv_quant_f32", (local_h * int(B) * N, out_f), dev, raw, x_flat, lut.bitcast(dtypes.int32), lut,
                      axis=0 if w.uop.axis == 0 else None, qtype=qt, tokens=local_h * int(B) * N, x_rows=local_h * int(B) * N,
                      out_features=out_f, in_features=I, raw_bytes=raw_bytes, group_rows=int(B) * N, use_sel=0, x_share=1, ndev=1,
                      arch=target[0] if isinstance(T, int) else 0, num_experts=0)
    if out is not None:
      return (out.reshape(H, B, N, out_f).transpose(0, 1) if B > 1 else out.reshape(1, H, N, out_f))[:, :, :T]
  return (x.pad_to(x.max_shape) @ w.transpose(-1, -2))[:, :, :T]

class MLATransformerBlock(FFNBlock):
  kv_b_block_size:tuple[int, int] = (128, 128)
  def __init__(self, config:TransformerConfig):
    super().__init__(config)
    qk_nope_head_dim = config.head_dim - config.rope_dim
    if config.q_lora_rank > 0:
      self.attn_q_a = Linear(config.dim, config.q_lora_rank, bias=False)
      self.attn_q_a_norm = nn.RMSNorm(config.q_lora_rank, config.norm_eps)
      self.attn_q_b = Linear(config.q_lora_rank, config.n_heads * config.head_dim, bias=False)
    else:
      self.attn_q = Linear(config.dim, config.n_heads * config.head_dim, bias=False)
    self.attn_kv_a_mqa = Linear(config.dim, config.kv_lora_rank + config.rope_dim, bias=False)
    self.attn_kv_a_norm = nn.RMSNorm(config.kv_lora_rank, config.norm_eps)
    self.attn_k_b = {"weight": Tensor.zeros(config.n_heads, config.kv_lora_rank, qk_nope_head_dim)}
    self.attn_v_b = {"weight": Tensor.zeros(config.n_heads, config.v_head_dim, config.kv_lora_rank)}
    self.attn_output = Linear(config.n_heads * config.v_head_dim, config.dim, bias=False)
    self.indexer = Indexer(config) if config.indexer else None
    if config.attn_output_gate: self.attn_gate = Linear(config.dim, config.n_heads * config.v_head_dim, bias=False)
    if config.attn_head_gate: self.attn_gate = Linear(config.dim, config.n_heads, bias=False)

  def _latents(self, x:Tensor) -> tuple[Tensor|None, Tensor]:
    if self.config.q_lora_rank == 0: return None, allgather_last(self.attn_kv_a_mqa(x), exact=True)
    if hasattr(self, "_fused_qkv_a"):
      y = self._fused_qkv_a(x)
      nd = len(y.device) if isinstance(y.device, tuple) and y.uop.axis == len(x.shape) - 1 else 1
      q_a, kv_a = _split_fused_out(allgather_last(y, exact=True), x.shape, (self.config.q_lora_rank, self.config.kv_lora_rank + self.config.rope_dim),
                                   nd_override=nd)
    else:
      q_a, kv_a = allgather_lasts(self.attn_q_a(x), self.attn_kv_a_mqa(x), exact=True)
    return _amd_rmsnorm(self.attn_q_a_norm, q_a), kv_a

  def store_latents(self, x:Tensor, start_pos:StartPos, freqs:Tensor|None, kv_a:Tensor|None=None) -> Tensor:
    B, T, _ = x.shape
    if kv_a is None: kv_a = allgather_last(self.attn_kv_a_mqa(x), exact=True)
    c_kv = _amd_rmsnorm(self.attn_kv_a_norm, kv_a[..., :self.config.kv_lora_rank])
    k_rope = kv_a[..., self.config.kv_lora_rank:].reshape(B, T, 1, self.config.rope_dim).transpose(1, 2)
    if freqs is not None: k_rope = apply_rope(k_rope, freqs, self.config.rope_interleave)
    k_store = c_kv.reshape(B, 1, T, self.config.kv_lora_rank).cat(k_rope.reshape(B, 1, T, self.config.rope_dim), dim=-1)
    return _update_cache(self.cache_k, k_store, start_pos, 2)

  def _attend(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None, live:UOp|None=None) -> tuple[Tensor, Tensor|None]:
    latents = self._latents(x)
    mask = self._indexer_mask(x, start_pos, idx_mask, latents[0])
    return self._attention(x, start_pos, mask, live, latents), mask

  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None, live:UOp|None=None,
                 latents:tuple[Tensor|None, Tensor]|None=None) -> Tensor:
    B, T, _ = x.shape
    q_nope_head_dim = self.config.head_dim - self.config.rope_dim
    q_a, kv_a = self._latents(x) if latents is None else latents
    q_proj = self.attn_q(x) if q_a is None else self.attn_q_b(q_a)
    q = q_proj.reshape(B, T, self.config.n_heads, self.config.head_dim).transpose(1, 2)
    q_nope, q_rope = q[..., :q_nope_head_dim], q[..., q_nope_head_dim:]
    freqs = Tensor.stack(*(unwrap(self.freqs_cis)[p:p+T] for p in start_pos)) if not self.config.mla_nope else None
    if freqs is not None: q_rope = apply_rope(q_rope, freqs, self.config.rope_interleave)
    if 'weight_scale_inv' in self.attn_k_b:
      q_nope = fp8_matmul(q_nope, self.attn_k_b['weight'], self.attn_k_b['weight_scale_inv'], self.kv_b_block_size[::-1])
    else: q_nope = _heads(q_nope, self.attn_k_b['weight'])
    q = q_nope.cat(q_rope, dim=-1)

    cache = self.store_latents(x, start_pos, freqs, kv_a)
    scale = (self.config.yarn and self.config.yarn.mscale or 1.0) ** 2 / self.config.head_dim ** 0.5
    if (idx_mask is None or dtypes.is_int(idx_mask.dtype)) and len(start_pos) == 1 and mla_topk_supported(x.device, self.config.kv_lora_rank):
      attn = mla_topk_attention(q, cache, idx_mask, start_pos[0], self.config.kv_lora_rank, scale)
    elif idx_mask is not None and dtypes.is_int(idx_mask.dtype):
      S, K = ssimplify(smax(start_pos) + T), idx_mask.shape[-1]
      pos = (Tensor.arange(K) < S).where(idx_mask, 0)
      keys = cache[:, 0].gather(1, pos.reshape(B, -1, 1).expand(B, T*K, cache.shape[-1])).reshape(B, 1, T, K, -1).contiguous()
      q_pos = Tensor.stack(*(Tensor(p) for p in start_pos)).reshape(-1, 1, 1) + Tensor.arange(T).reshape(1, T, 1)
      mask = ((Tensor.arange(K) < S) & (pos <= q_pos)).where(0.0, -math.inf).reshape(B, 1, T, 1, K)
      attn = ((q.unsqueeze(-2) @ keys.transpose(-1, -2) * scale + mask).softmax(-1) @ keys[..., :self.config.kv_lora_rank]).squeeze(-2).contiguous()
    else:
      k = _cache_prefix(cache, start_pos, T, 2)
      attn = q @ k.transpose(-1, -2) * scale
      mask = idx_mask if idx_mask is not None else _causal_mask(x, start_pos)
      if mask is not None: attn = attn + mask
      attn = attn.softmax(-1) @ k[..., :self.config.kv_lora_rank]
    if 'weight_scale_inv' in self.attn_v_b:
      attn = fp8_matmul(attn, self.attn_v_b['weight'], self.attn_v_b['weight_scale_inv'], self.kv_b_block_size)
    else: attn = _heads(attn, self.attn_v_b['weight'])
    attn = attn.transpose(1, 2).reshape(B, T, -1)
    if self.config.attn_head_gate: return self.attn_output(attn * self.attn_gate(x).sigmoid().repeat_interleave(self.config.v_head_dim, -1))
    return self.attn_output(attn * self.attn_gate(x).sigmoid() if self.config.attn_output_gate else attn)

  def _indexer_mask(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None, q_a:Tensor|None=None) -> Tensor|None:
    if self.indexer is not None and self.config.max_context > self.indexer.idx.top_k:
      if q_a is None: q_a = self.attn_q_a_norm(allgather_last(self.attn_q_a(x), exact=True))
      return self.indexer(x, q_a, start_pos, self.freqs_cis)
    return idx_mask

  def _init_state(self, x:Tensor):
    if not hasattr(self, "cache_k"):
      self.cache_k = Tensor.empty(x.shape[0], 1, self.config.max_context, self.config.kv_lora_rank + self.config.rope_dim,
                                  dtype=dtypes.half, device=x.device)
      needs_rope = not self.config.mla_nope or (self.indexer is not None and self.indexer.idx.rope_dim > 0)
      self.freqs_cis = precompute_freqs_cis(self.config.rope_dim, self.config.max_context, self.config.rope_theta,
                                            device=x.device, yarn=self.config.yarn) if needs_rope else None
    if self.indexer: self.indexer._init_state(x)

class MTPBlock(MLATransformerBlock):
  def __init__(self, config:TransformerConfig):
    super().__init__(config)
    self.eh_proj = Linear(2 * config.dim, config.dim, bias=False)
    self.enorm, self.hnorm, self.shared_head_norm = (nn.RMSNorm(config.dim, config.norm_eps) for _ in range(3))

  def project(self, emb:Tensor, hidden:Tensor) -> Tensor: return self.eh_proj(self.enorm(emb).cat(self.hnorm(hidden), dim=-1))

  def fill_cache(self, x:Tensor, pos:int|UOp) -> Tensor:
    rot = self.freqs_cis[pos:pos+x.shape[1]].unsqueeze(0) if self.freqs_cis is not None else None
    cache = self.store_latents(x, (pos,), None if self.config.mla_nope else rot)
    if self.indexer is not None and self.config.max_context > self.indexer.idx.top_k:
      return cache.realize(self.indexer.store_keys(x, (pos,), rot if self.indexer.idx.rope_dim else None))
    return cache

class CompressedAttentionBlock(FFNBlock):
  __slots__ = ("kv_source",)
  def __init__(self, config:TransformerConfig, ratio:int, kv_source:CompressedAttentionBlock|None=None):
    super().__init__(config)
    self.ratio, self.attn_sinks, self.kv_source = ratio, {"weight": Tensor.zeros(config.n_heads)}, kv_source
    self.attn_q_a, self.attn_q_a_norm = Linear(config.dim, config.q_lora_rank, bias=False), nn.RMSNorm(config.q_lora_rank, config.norm_eps)
    self.attn_q_b = Linear(config.q_lora_rank, config.n_heads * config.head_dim, bias=False)
    self.attn_kv, self.attn_kv_a_norm = Linear(config.dim, config.head_dim, bias=False), nn.RMSNorm(config.head_dim, config.norm_eps)
    self.attn_output_a = Linear(config.n_heads*config.head_dim//config.o_groups, config.o_groups*config.o_lora_rank, False, groups=config.o_groups)
    self.attn_output_b = Linear(config.o_groups * config.o_lora_rank, config.dim, bias=False)
    # v4.0: CSA (ratio 4) or HCA (ratio 128); v4.1: CSA (ratio 1 or 2), only kv sources own a compressor
    if ratio and kv_source is None: self.attn_compressor = Compressor(config, ratio, config.head_dim)
    self.indexer = None
    if (idx:=config.indexer) is not None:
      cfg, r = (replace(config, dim=config.head_dim), 1) if config.kv_source_layers else (config, ratio)
      compressor = Compressor(cfg, r, idx.head_dim, ratio) if kv_source is None else None
      self.indexer = Indexer(replace(config, indexer=replace(idx, kpool=ratio, top_k=idx.top_k * ratio)), compressor)

  def _reusable_prefix_len(self, prefix_len:int, cached_len:int) -> int: return prefix_len if prefix_len == cached_len else 0

  def _pools(self, x:Tensor, start_pos:StartPos) -> tuple[Tensor|None, Tensor|None]:  # the pools of the attention and of the indexer
    if not self.ratio: return None, None
    if self.kv_source is not None:  # v4.1 non-source: read the caches of the source
      return self.kv_source.attn_compressor.cache_pools, unwrap(self.kv_source.indexer).compressor.cache_pools if self.indexer is not None else None
    # v4.0: the indexer compresses x on its own
    if self.indexer is None or not self.config.kv_source_layers: return self.attn_compressor(x, start_pos, self.freqs_cis), None
    new_pools = self.attn_compressor.pool(x, start_pos)  # v4.1 source: the index keys come from the new pools
    index_k = self.indexer.compressor(new_pools, (start_pos[0] // self.ratio,), self.freqs_cis[::self.ratio])
    return self.attn_compressor(x, start_pos, self.freqs_cis, new_pools), index_k

  def _attend(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None, live:UOp|None=None) -> tuple[Tensor, Tensor|None]:
    assert len(start_pos) == 1, "independent positions are not supported for compressed attention"
    (pools, index_k), mask = self._pools(x, start_pos), None if self.kv_source is None else idx_mask
    if (ix:=self.indexer) is not None and self.config.max_context > ix.idx.top_k:
      mask = ix(x, self.attn_q_a_norm(self.attn_q_a(x)), start_pos, self.freqs_cis, index_k, idx_mask)
    return self._attention(x, start_pos, None if mask is None else mask[:, :1], pools=pools), mask

  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None, live:UOp|None=None, pools:Tensor|None=None) -> Tensor:
    (B, T, _), cfg, pos, S = x.shape, self.config, start_pos[0], self.config.sliding_window
    freqs = Tensor.stack(*(self.freqs_cis[p:p+T] for p in start_pos))
    q = self.attn_q_b(self.attn_q_a_norm(self.attn_q_a(x))).reshape(B, T, cfg.n_heads, -1).transpose(1, 2)
    if not cfg.kv_source_layers: q = q.rmsnorm(eps=cfg.norm_eps)
    q, kv = apply_rope(q, freqs, True, True), apply_rope(self.attn_kv_a_norm(self.attn_kv(x)).unsqueeze(1), freqs, True, True)
    window, store = rolling_window(self.cache_kv, kv.squeeze(1), Tensor(pos).eq(0))
    k = Tensor(window.uop.after(store))[:, :S+T].unsqueeze(1)
    if self.ratio:
      k = k.cat(pools:=unwrap(pools).unsqueeze(1), dim=2)  # (B, 1, S+T+P, Hd): window tokens then all pools
      if idx_mask is None: idx_mask = (Tensor.arange(pools.shape[-2]) + 1) * self.ratio <= Tensor.arange(T).reshape(T, 1) + Tensor(pos) + 1
    mask = (unwrap(_causal_mask(x, (S,), S)) + Tensor.full((1, 1, 1, S+T), -math.inf, buffer=False).tril(S-pos-1)).expand(B, 1, T, -1)
    if self.ratio: mask = mask.cat(unwrap(idx_mask).where(0.0, -math.inf).expand(B, 1, T, -1), dim=-1)
    cos, sin = freqs.chunk(2, dim=-1)
    o = apply_rope(sink_attention(q, k, k, mask, self.attn_sinks["weight"].reshape(1, -1, 1, 1)), cos.cat(-sin, dim=-1), True, True).transpose(1, 2)
    return self.attn_output_b(self.attn_output_a(o.reshape(B, T, cfg.o_groups, -1)).reshape(B, T, -1))

  def _init_state(self, x:Tensor):
    if not hasattr(self, "cache_kv"):
      R, (theta, yarn) = max((cfg:=self.config).compress_ratios), (cfg.compress_rope_theta, cfg.yarn) if self.ratio else (cfg.rope_theta, None)
      self.cache_kv = Tensor.empty(x.shape[0], cfg.sliding_window, cfg.head_dim, dtype=dtypes.half, device=x.device)
      self.freqs_cis = precompute_freqs_cis(cfg.rope_dim, round_up(cfg.max_context + x.max_shape[1], R) + 2*R, theta, device=x.device, yarn=yarn)
    if hasattr(self, "attn_compressor"): self.attn_compressor._init_state(x)
    if self.indexer: self.indexer._init_state(x)

class GatedDeltaNetBlock(FFNBlock):
  def __init__(self, config:TransformerConfig, ssm:SSMConfig):
    super().__init__(config)
    self.head_k_dim, self.num_k_heads, self.num_v_heads = ssm.state_size, ssm.group_count, ssm.time_step_rank
    assert self.num_v_heads % self.num_k_heads == 0
    self.head_v_dim, self.ssm_conv_kernel = ssm.inner_size // ssm.time_step_rank, ssm.conv_kernel
    self.conv_channels, self.q_dim = ssm.inner_size + 2*ssm.group_count*ssm.state_size, ssm.state_size*ssm.group_count
    if ssm.kda:
      self.qkv_dims = (self.q_dim, self.q_dim, ssm.inner_size)
      self.attn_q, self.attn_k, self.attn_v = (Linear(config.dim, d, bias=False) for d in self.qkv_dims)
      self.ssm_conv1d_q, self.ssm_conv1d_k, self.ssm_conv1d_v = ({"weight": Tensor.zeros(d, 1, ssm.conv_kernel)} for d in self.qkv_dims)
      if ssm.full_rank[0]: self.ssm_g = Linear(config.dim, ssm.inner_size, bias=False)
      else: self.ssm_g_a, self.ssm_g_b = Linear(config.dim, self.head_v_dim, bias=False), Linear(self.head_v_dim, ssm.inner_size, bias=False)
      if ssm.full_rank[1]: self.ssm_f = Linear(config.dim, ssm.inner_size, bias=False)
      else: self.ssm_f_a, self.ssm_f_b = Linear(config.dim, self.head_k_dim, bias=False), Linear(self.head_k_dim, ssm.inner_size, bias=False)
    else:
      self.attn_qkv = Linear(config.dim, self.conv_channels, bias=False)
      self.ssm_conv1d = {"weight": Tensor.zeros(self.conv_channels, self.ssm_conv_kernel)}
      self.attn_gate = Linear(config.dim, ssm.inner_size, bias=False)
      self.ssm_alpha = Linear(config.dim, self.num_v_heads, bias=False)
    self.ssm_beta = Linear(config.dim, self.num_v_heads, bias=False)
    self.ssm_dt = {"bias": Tensor.zeros(ssm.inner_size if ssm.kda else self.num_v_heads)}
    self.ssm_a = Tensor.zeros(self.num_v_heads, 1) if ssm.kda else Tensor.zeros(self.num_v_heads)
    self.ssm_norm, self.ssm_out = nn.RMSNorm(self.head_v_dim, config.norm_eps), Linear(ssm.inner_size, config.dim, bias=False)
    self.kept:list[list[Tensor]] = []
    self.keep = 0

  def _kept(self, T:int|UOp) -> int: return min(self.keep, T-1) if isinstance(T, int) else 0
  def _states(self) -> list[Tensor]: return [*(self.conv_states if unwrap(self.config.ssm).kda else [self.conv_state]), self.recurrent_state]

  def _kda_qkvg(self, x:Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor|None]:
    if hasattr(self, "_fused_qkvgf"):
      p = _split_fused_out(self._fused_qkvgf(x), x.shape, 5)
      return p[0], p[1], p[2], p[3], p[4]
    lin:Linear|None = getattr(self, "_fused_qkvg", None) or getattr(self, "_fused_qkg", None)
    if lin is not None:
      k = 4 if hasattr(self, "_fused_qkvg") else 3
      parts = _split_fused_out(lin(x), x.shape, k)
      return (parts[0], parts[1], parts[2], parts[3], None) if k == 4 else (parts[0], parts[1], self.attn_v(x), parts[2], None)
    return self.attn_q(x), self.attn_k(x), self.attn_v(x), self.ssm_g(x), None

  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None, live:UOp|None=None) -> Tensor:
    B, T, _ = x.shape
    assert len(start_pos) == 1, "independent positions are not supported for recurrent blocks"
    pos = start_pos[0]
    pos = pos if isinstance(pos, UOp) else UOp.variable("start_pos", 0, self.config.max_context-1).bind(pos)
    initial = Tensor(pos).eq(0)
    is_kda = unwrap(self.config.ssm).kda
    symbolic = isinstance(T, UOp)
    T_pad = x.max_shape[1]

    if is_kda and B == 1 and isinstance(T, int) and live is None and self.num_k_heads == self.num_v_heads and \
       (lb:=unwrap(self.config.ssm).gate_lower_bound) is not None and not unwrap(self.config.ssm).silu_gate and \
       hasattr(self, "ssm_g") and self.head_k_dim == self.head_v_dim and self.head_k_dim % 32 == 0 and T - 1 <= len(self.kept) and \
       amd_custom_kernels_supported(x.device):
      xh = x.half()
      q, k, v, g, f_fused = self._kda_qkvg(xh)
      b = self.ssm_beta(xh)
      f = f_fused if f_fused is not None else (self.ssm_f(xh) if hasattr(self, "ssm_f") else self.ssm_f_b(self.ssm_f_a(xh)))
      sts = [[self.recurrent_state, *self.conv_states], *[[self.kept_states, *s[:-1]] for s in self.kept[:T-1]]]
      conv_w = [w["weight"].flatten(1) for w in (self.ssm_conv1d_q, self.ssm_conv1d_k, self.ssm_conv1d_v)]
      zq:tuple[Tensor, ...] = ()
      src = sts[0] if T > 1 else None
      for t in range(T):
        zq, src = kda_decode(q, k, v, g, b, f, conv_w, self.ssm_dt["bias"], self.ssm_a, unwrap(self.ssm_norm.weight), pos + t, lb,
                             self.ssm_norm.eps, sts[(t + 1) % T], src, t, zq, t if t < T - 1 else 0, max(t - 1, 0))
      return self.ssm_out(zq[0])

    # input processing
    fused_kda = is_kda and (hasattr(self, "_fused_qkvgf") or hasattr(self, "_fused_qkvg") or hasattr(self, "_fused_qkg"))
    f_fused = None
    if fused_kda:
      q_in, k_in, v_in, out_gate, f_fused = self._kda_qkvg(x)
      conv_ins:list[Tensor] = [q_in, k_in, v_in]
    else:
      out_gate = (self.ssm_g(x) if hasattr(self, "ssm_g") else self.ssm_g_b(self.ssm_g_a(x))) if is_kda else self.attn_gate(x)
    out_gate = out_gate.reshape(B, T, self.num_v_heads, self.head_v_dim)
    beta = self.ssm_beta(x).float().sigmoid().reshape(B, T, self.num_v_heads)
    alpha = f_fused if f_fused is not None else ((self.ssm_f(x) if hasattr(self, "ssm_f") else self.ssm_f_b(self.ssm_f_a(x)))
                                                 if is_kda else self.ssm_alpha(x))
    g, a = (alpha.float() + self.ssm_dt["bias"]).reshape(B, T, self.num_v_heads, -1), self.ssm_a.reshape(self.num_v_heads, -1)
    log_alpha = g.softplus() * a if (lb:=unwrap(self.config.ssm).gate_lower_bound) is None else (g * a.abs()).sigmoid() * lb

    projs = (self.attn_q, self.attn_k, self.attn_v) if is_kda else (self.attn_qkv,)
    convs = (self.ssm_conv1d_q, self.ssm_conv1d_k, self.ssm_conv1d_v) if is_kda else (self.ssm_conv1d,)
    states, kept = self._states()[:-1], self.kept[:self._kept(T)]
    if not fused_kda: conv_ins = [proj(x) for proj in projs]
    conv_outs, conv_state_stores = zip(*(short_conv(s, p, w["weight"].flatten(1), initial, live=live) for s, p, w in zip(states, conv_ins, convs)))
    kept_stores = [ks.uop.store(initial.where(0, s).cat(p.cast(s.dtype), dim=1)[:, t+1:t+1+s.shape[1]].uop)
                   for t, kt in enumerate(kept) for ks, s, p in zip(kt, states, conv_ins)]
    if symbolic:
      out_gate = out_gate.pad_to((B, T_pad, self.num_v_heads, self.head_v_dim))
      beta, log_alpha = beta.pad_to((B, T_pad, self.num_v_heads)), log_alpha.pad_to((B, T_pad, *log_alpha.shape[2:]))
    q, k, v = conv_outs if is_kda else conv_outs[0].split([self.q_dim, self.q_dim, self.conv_channels - 2*self.q_dim], dim=-1)
    q, k = (z.reshape(B, T_pad, self.num_k_heads, self.head_k_dim) for z in (q, k))
    q, k = ((z.rmsnorm(eps=1e-6/self.head_k_dim) / self.head_k_dim**0.5).repeat(1, 1, self.num_v_heads//self.num_k_heads, 1) for z in (q, k))
    v = v.reshape(B, T_pad, self.num_v_heads, self.head_v_dim)
    q, k, v, beta = (z.transpose(1, 2).float() for z in (q, k, v, beta))
    q = q * self.head_k_dim**-0.5
    alpha = log_alpha.transpose(1, 2).exp()
    if live is not None:
      valid = (Tensor.arange(T_pad).to(x.device) < Tensor(live, device=x.device)).reshape(1, 1, T_pad)
      beta, alpha = valid.where(beta, 0), valid.unsqueeze(-1).where(alpha, 1)

    state_dep = Tensor(self.recurrent_state.uop.after(*conv_state_stores, *kept_stores))
    core_out: Tensor|None = None
    if not kept and q.uop.axis == state_dep.uop.axis and q.uop.axis in (None, 1) and (target := _amd_target(q.device)) is not None \
        and self.head_k_dim % 32 == 0 and 32 <= self.head_k_dim <= 256 and self.head_v_dim % 4 == 0:
      alpha_k = self.head_k_dim if (alpha.ndim == 4 and int(alpha.shape[-1]) == self.head_k_dim) else 1
      local_h = int(q.uop.max_shard_shape[1])
      alpha_in = alpha.contiguous().reshape(int(B), self.num_v_heads, T_pad, alpha_k)
      core_out = _run_kernel("amd_gated_delta", (int(B), local_h, T_pad, self.head_v_dim), q.device,
                             q.contiguous(), k.contiguous(), v.contiguous(), beta.contiguous(), alpha_in, state_dep,
                             pos if isinstance(pos, UOp) else UOp.const(int(pos)), axis=q.uop.axis, batch=int(B), heads=local_h,
                             tokens=T_pad, v_tiles=self.head_v_dim // 4, k_blks=self.head_k_dim // 32, alpha_k=alpha_k, arch=target[0])
    if core_out is not None:
      core = core_out.transpose(1, 2)
    else:
      q, k, v, beta, alpha = q.unsqueeze(-2), k.unsqueeze(-2), v.unsqueeze(-1), beta.unsqueeze(-1).unsqueeze(-1), alpha.unsqueeze(-2)
      state = initial.where(0, self.recurrent_state.float())
      outs = []
      for t in range(T_pad):
        s1 = state * alpha[:, :, t]
        delta = (v[:, :, t] - (s1*k[:, :, t]).sum(-1, keepdim=True)) * beta[:, :, t]
        state = s1 + delta * k[:, :, t]
        outs.append((state * q[:, :, t]).sum(-1))
        if t < len(kept): kept_stores.append(kept[t][-1].uop.store(state.cast(kept[t][-1].dtype).uop))

      state_store = self.recurrent_state.uop.after(self.recurrent_state.uop.store(state.cast(self.recurrent_state.dtype).uop))
      conv_writes = [c.uop.after(st) for c, st in zip(states, conv_state_stores)]
      core = Tensor(outs[0].stack(*outs[1:], dim=1).contiguous().uop.after(state_store, *conv_writes, *kept_stores))

    z = (self.ssm_norm(core) * (out_gate.silu() if unwrap(self.config.ssm).silu_gate else out_gate.sigmoid())).cast(x.dtype).contiguous()
    if symbolic: z = z[:, :T]
    return self.ssm_out(z.reshape(B, T, -1))

  def _init_state(self, x):
    if not hasattr(self, "recurrent_state"):
      if kda:=unwrap(self.config.ssm).kda:
        self.conv_states = [Tensor.zeros(x.shape[0], self.ssm_conv_kernel-1, d, device=x.device, axis=-1).clone() for d in self.qkv_dims]
      else: self.conv_state = Tensor.zeros(x.shape[0], self.ssm_conv_kernel-1, self.conv_channels, device=x.device).clone()
      self.recurrent_state = Tensor.zeros(x.shape[0], self.num_v_heads, self.head_v_dim, self.head_k_dim, device=x.device,
                                          axis=1 if kda else None).clone()
    if self.keep and not self.kept:
      shape, axis = self.recurrent_state.shape, self.recurrent_state.uop.axis
      self.kept_states = Tensor.empty(self.keep, *shape, device=x.device, axis=None if axis is None else axis+1).realize()
      self.kept = [[*(s.empty_like() for s in self._states()[:-1]), self.kept_states[t]] for t in range(self.keep)]

class Transformer:
  def __init__(self, config:TransformerConfig):
    dense_config = replace(config, num_experts=0, num_experts_per_tok=0, shared_expert_dim=0, hidden_dim=config.dense_hidden_dim or config.hidden_dim,
                           expert_output_norm=False, shared_expert_output_norm=False)
    if config.ssm: config = replace(config, qk_norm=config.head_dim)
    self.config = config
    block_cls = RelAttentionBlock if config.rel_attn else MLATransformerBlock if config.kv_lora_rank > 0 else TransformerBlock
    self.blk:list[FFNBlock] = []
    last_kv_source:CompressedAttentionBlock|None = None
    for i in range(config.num_blocks):
      c = dense_config if i < config.leading_dense_blocks else config
      if config.loop and not config.loop.start <= i < config.loop.end: c = replace(c, loop=None)
      if config.sliding_window_layers and not config.sliding_window_layers[i]: c = replace(c, sliding_window=0)
      if config.rope_layers and not config.rope_layers[i]: c = replace(c, rope_dim=0)
      if config.indexer_shared and config.indexer_shared[i]: c = replace(c, indexer=None)
      if config.attn_res_block_size and i % config.attn_res_block_size == 0: c = replace(c, attn_res_new_block=True)
      if config.ple: c = replace(c, ple=config.ple.layer(i))
      if (cand:=config.indexer_candidates) is not None and i == cand.source_layer: c = replace(c, indexer=replace(unwrap(c.indexer), candidates=cand))
      if i < config.hash_layers: c = replace(c, expert_hash=True, expert_bias=False)
      if config.compress_ratios:
        self.blk.append(blk:=CompressedAttentionBlock(c, config.compress_ratios[i], None if i in config.kv_source_layers else last_kv_source))
        if i in config.kv_source_layers: last_kv_source = blk
      else: self.blk.append(GatedDeltaNetBlock(c, config.ssm) if config.ssm and config.ssm_layers[i] else block_cls(c))
    self.token_embd  = nn.Embedding(config.padded_vocab_size or config.vocab_size, config.dim)
    if config.token_embd_norm: self.token_embd_norm = nn.RMSNorm(config.dim, config.norm_eps)
    self.output_norm: Callable[[Tensor], Tensor] = nn.RMSNorm(config.dim, config.norm_eps)
    if config.hc and config.hc.head: self.output_hc = HyperConnection(config, head=True)
    if config.hc and config.hc.low_rank: self.output_hc, self.output_norm = GatedResidual(config, inject=False), lambda x: x
    if config.attn_res_block_size: self.output_res_score = AttentionResidual(config)
    self.output = Linear(config.dim, config.padded_vocab_size or config.vocab_size, bias=False)
    if config.mtp: self.mtp = MTPBlock(config)
    self.max_context = config.max_context
    self.has_recurrent_block = any(isinstance(b, GatedDeltaNetBlock) for b in self.blk)
    self._cached_tokens: list[int] = []
    self._saved: list[tuple[list[int], int]] = []
    self._sets: list[list[Tensor]] = []
    self._position_count: int|None = None
    # we specialize the JIT for prefill and rollout
    self.prefill_jit = TinyJit(self.forward)
    self.rollout_jit = TinyJit(self.forward)
    self._rollbacks: dict[int, Callable] = {}
    self._copies: dict[tuple[int, bool], Callable] = {}

  def forward(self, tokens:Tensor, temperature:Tensor, *start_pos:int|UOp) -> Tensor:
    x = self.token_embd(t:=tokens.to(self.token_embd.weight.device)).float()  # (B, T, D)
    if hasattr(self, 'token_embd_norm'): x = self.token_embd_norm(x)
    if (hc:=self.config.hc) is not None: x = x.unsqueeze(2).expand(*x.shape[:2], hc.count, x.shape[-1]).contiguous()
    elif self.config.attn_res_block_size: x = x.unsqueeze(2)
    idx_mask, pre = None, None
    for block in (self.looped_blk if self.config.loop else self.blk): x, idx_mask, pre = block(x, start_pos, idx_mask, t, pre)
    if pre is not None: x = weighted_sum(x, pre)
    elif hc is not None: x = self.output_hc.mix(x)[0] if hasattr(self, 'output_hc') else x.mean(2)
    elif self.config.attn_res_block_size: x = self.output_res_score.mix(x)
    # only run the output projection on the last token
    logits = self.output(self.output_norm(x[:, -1:]))[:, -1].to(tokens.device)
    if (cap:=self.config.logit_softcap): logits = (logits / cap).tanh() * cap
    # mask instead of slicing so argmax keeps a splittable width
    if (pad:=logits.shape[-1] - self.config.vocab_size): logits = logits[:, :self.config.vocab_size].pad((None, (0, pad)), value=float("-inf"))
    # Gumbel-max trick: argmax(logits/temp - log(-log(uniform))) is equivalent to sampling from softmax(logits/temp)
    return (logits / temperature.maximum(1e-12) - (Tensor.rand_like(logits).maximum(1e-12).log().neg()).log()).argmax(-1, keepdim=True)

  def rollback(self, n:int):
    if not (blocks:=[b for b in self.blk if isinstance(b, GatedDeltaNetBlock)]): return
    assert all(1 <= n <= len(b.kept) for b in blocks), f"rollback({n}) after a step that kept {[len(b.kept) for b in blocks]}"
    def copy(): Tensor.realize(*[s.assign(k) for b in blocks for s, k in zip(b._states(), b.kept[n-1])])
    if n not in self._rollbacks: self._rollbacks[n] = TinyJit(copy, capture_first=True)
    self._rollbacks[n]()

  def _states(self) -> list[Tensor]: return [s for b in self.blk if isinstance(b, GatedDeltaNetBlock) for s in b._states()]
  def save(self, tokens:list[int]):
    if not (states:=self._states()): return
    if not self._sets:
      self._sets = [[s.empty_like() for s in states] for _ in range(2)]
      Tensor.realize(*[s for st in self._sets for s in st])
    keep = [(t, i) for t, i in self._saved if len(t) < len(tokens) and tokens[:len(t)] == t][-1:]
    i = next(j for j in range(2) if all(j != k for _, k in keep))
    self._copy(i, save=True)
    self._saved = keep + [(tokens[:], i)]

  def _copy(self, i:int, save:bool):
    def copy(): Tensor.realize(*[k.assign(s) if save else s.assign(k) for k, s in zip(self._sets[i], self._states())])
    if (i, save) not in self._copies: self._copies[i, save] = TinyJit(copy, capture_first=True)
    self._copies[i, save]()

  def fork(self, tokens:list[int], start:int, step:int) -> int:
    n = sum(1 for _ in itertools.takewhile(lambda ab: ab[0] == ab[1], zip(tokens, self._cached_tokens)))
    return f if self.has_recurrent_block and start < (f:=start + (n - start) // step * step) < len(tokens) else start

  # built on first use: the copies keep their caches and stay out of the state_dict at load
  @functools.cached_property
  def looped_blk(self) -> list[Callable]:
    loop = unwrap(self.config.loop)
    passes = [[copy.copy(b) for b in self.blk[loop.start:loop.end]] for _ in range(loop.count)]
    def run_loop(prelude:Tensor, start_pos:StartPos, idx_mask:Tensor|None, tokens:Tensor|None, pre:Tensor|None):
      h, prev_pass = prelude, None
      for i, blocks in enumerate(passes):
        if i > 0: prev_pass, h = h[:, :, prelude.shape[2]:], prelude
        for block in blocks: h, idx_mask, pre = block(h, start_pos, idx_mask, tokens, pre, prev_pass)
      return h, idx_mask, pre
    return [*self.blk[:loop.start], run_loop, *self.blk[loop.end:]]

  def __call__(self, tokens:Tensor, start_pos:StartPos, temperature:Tensor) -> Tensor:
    assert len(start_pos) in (1, tokens.shape[0]), "expected one shared position or one position per batch row"
    if self._position_count is None: self._position_count = len(start_pos)
    assert len(start_pos) == self._position_count, "position count is fixed for this model"
    positions = tuple(UOp.variable(f"start_pos_{b}", 0, self.max_context-1).bind(p) if isinstance(p, int) else p for b, p in enumerate(start_pos))
    return (self.prefill_jit if resolve(tokens.shape[1] != 1) else self.rollout_jit)(tokens.contiguous(), temperature, *positions)

  @staticmethod
  def from_gguf(gguf:Tensor|str|pathlib.Path, max_context:int|None=None,
                realize=bool(getenv("REALIZE", 0)), shard:int=1) -> tuple[Transformer, dict]:
    # TODO: remove the need for copy to default device
    kv, entries = gguf_parse(gguf.to(None).realize() if isinstance(gguf, Tensor) else gguf)
    arch = kv['general.architecture']
    # kimi-k31 is kimi-k3 plus dsa indexers
    if arch == 'kimi-k31': arch, kv = 'kimi-k3', {k.replace('kimi-k31.', 'kimi-k3.', 1): v for k, v in kv.items()}
    kda, mla_nope = arch in ('kimi-linear', 'glm5-next', 'kimi-k3', 'bailingmoe3'), arch in ('kimi-linear', 'glm5-next', 'kimi-k3')
    ple_entry = entries.pop('per_layer_token_embd.weight', None)
    if arch == 'bailingmoe3': entries = {k.replace('ssm_f_a', 'ssm_f').replace('ssm_g_a', 'ssm_g'):v for k,v in entries.items()}
    n_heads, n_kv_heads = kv[f'{arch}.attention.head_count'], kv[f'{arch}.attention.head_count_kv']
    assert shard >= 1, f"shard must be at least 1, got {shard}"
    if shard > 1 and f'{arch}.attention.relative_length' in kv: raise NotImplementedError("tensor parallel is not supported for relative attention")
    kv_lora_rank = kv.get(f'{arch}.attention.kv_lora_rank', 0)
    head_dim = kv.get(f'{arch}.attention.key_length_mla', kv.get(f'{arch}.attention.key_length', kv[f'{arch}.embedding_length'] //
                                                                 (n_heads[0] if isinstance(n_heads, list) else n_heads)))
    rope_dim, log_mul = kv.get(f'{arch}.rope.dimension_count', head_dim), kv.get(f'{arch}.rope.scaling.yarn_log_multiplier', 0.0)
    rope_interleave = arch == 'bailingmoe3' or (not kda and 'blk.0.attn_q.bias' not in entries and 'blk.0.attn_q_norm.weight' not in entries
                                                and ((arch == 'llama' and rope_dim == head_dim) or kv_lora_rank > 0))
    shard_map, repeats = {}, {}
    if shard > 1:
      if not kv_lora_rank and n_kv_heads < shard and shard % n_kv_heads == 0:
        # too few KV heads to split: repeat each one so every device holds one
        repeats = {k: shard // n_kv_heads for k in entries if k.split('.', 2)[-1] in ('attn_k.weight', 'attn_v.weight', 'attn_k.bias', 'attn_v.bias')}
        n_kv_heads = shard
      heads = n_heads if kv_lora_rank else n_kv_heads
      assert heads % shard == 0, f"tensor parallel needs the attention heads to split over {shard} devices"
      rules = {**{w: 0 for w in ('token_embd.weight', 'output.weight', 'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'ffn_gate.weight',
        'ffn_up.weight', 'attn_q_a.weight', 'attn_q_b.weight', 'attn_k_b.weight', 'attn_v_b.weight', 'attn_output_a.weight',
        'ffn_routed_down.weight', 'ffn_routed_up.weight')}, 'ffn_down_exps.weight':2,
        **{w: 1 for w in ('attn_output.weight', 'ffn_down.weight', 'ffn_gate_exps.weight', 'ffn_up_exps.weight', 'attn_output_b.weight')}}
      if rope_interleave or kda: rules['attn_kv_a_mqa.weight'] = 0
      if kda: rules.update({w: 0 for w in ('ssm_conv1d_q.weight', 'ssm_conv1d_k.weight', 'ssm_f.weight',
        'ssm_conv1d_v.weight', 'ssm_dt.bias', 'ssm_a', 'ssm_beta.weight', 'ssm_f_b.weight', 'ssm_g.weight', 'ssm_g_b.weight', 'attn_gate.weight')})
      if all(shape[-1] % (shard*_GGML_QUANT.get(typ, (1,))[0]) == 0 for k,(_,shape,typ) in entries.items() if 'ffn_down_shexp.' in k):
        rules.update({'ffn_gate_shexp.weight': 0, 'ffn_up_shexp.weight': 0, 'ffn_down_shexp.weight': 1})
      shard_map = {name: rules[k] for name in entries if (k:=re.sub(r"^blk\.\d+\.", "", name)) in rules}
      for name in entries:
        if name.endswith('.nextn.eh_proj.weight'): shard_map.pop(name.removesuffix('nextn.eh_proj.weight') + 'attn_kv_a_mqa.weight', None)
    devices = tuple(Device.canonicalize(f'{Device.DEFAULT}:{i}') for i in range(shard))
    ep = any(shape[-1] % (shard*_GGML_QUANT.get(typ, (1,))[0]) for k,(_,shape,typ) in entries.items() if k.endswith('ffn_down_exps.weight'))
    ep_axis = 0 if _amd_target(devices) is not None else None
    state_dict = gguf_shard(entries, devices, {k: v for k, v in ((k, ep_axis if ep and '_exps.' in k else v) for k, v in shard_map.items())
                                               if v is not None}, repeats)

    # all float state items should be float16, not float32
    state_dict = {k:v.cast('float16') if getenv("HALF", 1) and dtypes.is_float(v.dtype) and not k.endswith('.scale') else v
                  for k,v in state_dict.items()}
    for _, names in itertools.groupby(state_dict, lambda k: k.split(".")[1] if k.startswith("blk.") else k):
      if native:=[state_dict[k] for k in names if k in entries and entries[k][2] in _GGML_NATIVE]: Tensor.realize(*native)

    # some models like Llama 3.2 don't have an output.weight, they just tie to the token_embd.weight
    if 'output.weight' not in state_dict: state_dict['output.weight'] = state_dict['token_embd.weight']

    hc = HCConfig(kv[f'{arch}.hyper_connection.count'], kv.get(f'{arch}.hyper_connection.sinkhorn_iterations', 0),
                  kv.get(f'{arch}.hyper_connection.epsilon', 0.0),
                  kv.get(f'{arch}.hyper_connection.low_rank', 0),
                  'output_hc_fn.weight' in state_dict, arch == 'deepseek41') if f'{arch}.hyper_connection.count' in kv else None
    if hc is not None: state_dict = {re.sub(r'(hc_attn|hc_ffn|output_hc|\.ple)_', r'\1.', k):v for k,v in state_dict.items()}
    state_dict = {k.replace('.engram_', '.ple.'):v for k,v in state_dict.items()}

    kpool = kv.get(f'{arch}.attention.indexer.block_size' if arch == 'minimax-m3' else f'{arch}.attention.indexer.kpool',
                   1 if f'{arch}.attention.indexer.top_k' in kv else None)
    if arch == 'qwen4exp': kpool = max(kv[f'{arch}.attention.compress_ratios'])
    indexer = IndexerConfig(kv[f'{arch}.attention.indexer.head_count'], kv[f'{arch}.attention.indexer.key_length'],
                            kv[f'{arch}.attention.indexer.top_k'], kpool,
                            kv.get(f'{arch}.attention.layer_norm_epsilon') or kv[f'{arch}.attention.layer_norm_rms_epsilon']) if kpool else None
    if indexer is not None: state_dict = {k.replace('.indexer_compressor_', '.indexer.compressor_'):v for k,v in state_dict.items()}
    if arch.startswith('deepseek4'):
      state_dict = {k.replace('compressor_', 'compressor.').replace('.indexer.attn_k.', '.indexer.compressor.kv.')
                     .replace('.indexer.k_norm.', '.indexer.compressor.norm.'):v for k,v in state_dict.items()}
    if arch == 'glm-dsa': indexer = replace(unwrap(indexer), rope_dim=kv[f'{arch}.rope.dimension_count'], norm_eps=1e-6)
    if arch.startswith('deepseek4'): indexer = replace(unwrap(indexer), rope_dim=kv[f'{arch}.rope.dimension_count'])
    if arch in ('minimax-m3', 'qwen4exp'):
      indexer = replace(unwrap(indexer), rope_dim=kv[f'{arch}.rope.dimension_count'], rope_interleave=False, msa=arch == 'minimax-m3',
                        qsa=arch == 'qwen4exp', top_k=kv[f'{arch}.attention.indexer.top_k'] * kv.get(f'{arch}.attention.indexer.block_size', 1))
      state_dict = {k.replace('.indexer.q_proj', '.indexer.attn_q_b').replace('.indexer.k_proj', '.indexer.attn_k'):v for k,v in state_dict.items()}

    max_context = min(max_context, kv[f'{arch}.context_length']) if max_context is not None else kv[f'{arch}.context_length']

    num_blocks = kv[f'{arch}.block_count'] - kv.get(f'{arch}.nextn_predict_layers', 0)
    ssm, candidates = None, None
    ssm_layers: tuple[bool, ...] = ()
    if f'{arch}.attention.indexer.candidate_source_layer' in kv:
      candidates = IndexerCandsConfig(**{k: kv[f'{arch}.attention.indexer.candidate_{k}'] for k in ('source_layer', 'top_k_blocks', 'block_size')})
    if arch in ('qwen35', 'qwen35moe', 'qwen4exp'):
      ssm = SSMConfig(**{k: kv[f'{arch}.ssm.{k}'] for k in ('conv_kernel','state_size','group_count','time_step_rank','inner_size')},
                      silu_gate=arch != 'qwen4exp')
      ssm_layers = tuple((i+1) % kv[f'{arch}.full_attention_interval'] != 0 for i in range(num_blocks))
    elif kda:
      ssm_layers = tuple(x == 0 for x in n_kv_heads)[:num_blocks]
      n_kv_heads = max(n_kv_heads)
      ssm = SSMConfig(kv[f'{arch}.ssm.conv_kernel'], kv[f'{arch}.kda.head_dim'], n_heads, n_heads, n_heads*kv[f'{arch}.kda.head_dim'], kda=True,
                      gate_lower_bound=kv.get(f'{arch}.kda.gate_lower_bound'), full_rank=(arch in ('kimi-k3', 'bailingmoe3'), arch == 'bailingmoe3'))
      for i, is_ssm in enumerate(ssm_layers):
        if not is_ssm: continue
        state_dict[f"blk.{i}.ssm_a"] = state_dict[f"blk.{i}.ssm_a"].reshape(n_heads, 1)
        state_dict[f"blk.{i}.ssm_out.weight"] = state_dict.pop(f"blk.{i}.attn_output.weight")
    if arch in ('qwen35', 'qwen35moe', 'glm4moe', 'gpt-oss'):
      state_dict = {k.replace('post_attention_norm', 'ffn_norm'):v for k,v in state_dict.items()}
    if arch == 'inkling2_loop':
      assert len(set(n_heads)) == len(set(n_kv_heads)) == 1, "head counts that change per layer are not supported"
      n_heads, n_kv_heads = n_heads[0], n_kv_heads[0]
      state_dict = {re.sub(r'loop_(q|k|v|ffn)_ctrl_(\w+)', r'loop_ctrl.\2.\1', k).replace('loop_msg_query', 'loop_ctrl.msg_query')
                    .replace('_res_query', '_res_score'):v for k,v in state_dict.items()}
      # unused: blk.0's attention mixes one stream, the model has no weight for it
      state_dict['blk.0.attn_res_score.weight'] = Tensor.zeros(kv[f'{arch}.embedding_length'])

    swa = kv.get(f'{arch}.attention.sliding_window_pattern', 2 if arch == 'gpt-oss' else 0)
    swa_layers = tuple(swa) if isinstance(swa, list) else tuple((i+1) % swa != 0 for i in range(num_blocks)) if swa else ()
    if (mtp:=kv_lora_rank > 0 and f'blk.{num_blocks}.nextn.eh_proj.weight' in state_dict):
      state_dict = {re.sub(rf'^blk\.{num_blocks}\.(nextn\.)?', 'mtp.', k):v for k,v in state_dict.items()}
    mscale = log_mul * math.log(kv.get(f'{arch}.rope.scaling.factor', 1.0)) + 1.0 if kv_lora_rank or arch.startswith('deepseek') else None
    yarn = YaRNConfig(factor=kv[f'{arch}.rope.scaling.factor'],
                      orig_ctx_len=kv.get(f'{arch}.rope.scaling.original_context_length', kv[f'{arch}.context_length']),
                      beta_fast=kv.get(f'{arch}.rope.scaling.yarn_beta_fast', 32.0), mscale=mscale,
                      beta_slow=kv.get(f'{arch}.rope.scaling.yarn_beta_slow', 1.0)) if kv.get(f'{arch}.rope.scaling.type') == 'yarn' else None

    for name in (() if rope_interleave else state_dict):
      if kda or '.indexer.' in name: continue
      if ('attn_q.weight' in name or 'attn_q_b.weight' in name) and (arch == 'llama' or kv_lora_rank):
        state_dict[name] = permute_rope(state_dict[name], n_heads, rope_dim)
      elif arch == 'llama' and 'attn_k.weight' in name:
        state_dict[name] = permute_rope(state_dict[name], n_kv_heads, state_dict[name].shape[0]//n_kv_heads)
      elif kv_lora_rank and 'attn_kv_a_mqa.weight' in name:
        state_dict[name] = permute_rope(state_dict[name], 1, state_dict[name].shape[0]-kv_lora_rank)
    swiglu_oai = arch in ('gpt-oss', 'minimax-m3')
    config = TransformerConfig(
      num_blocks=num_blocks, dim=kv[f'{arch}.embedding_length'],
      hidden_dim=kv.get(f'{arch}.expert_feed_forward_length', kv.get(f'{arch}.feed_forward_length', 0)),
      n_heads=n_heads, n_kv_heads=n_kv_heads, norm_eps=kv[f'{arch}.attention.layer_norm_rms_epsilon'],
      vocab_size=len(kv['tokenizer.ggml.tokens']),
      head_dim=head_dim,
      rope_theta=kv.get(f'{arch}.rope.freq_base', 10000.0), rope_dim=rope_dim, yarn=yarn,
      v_head_dim=kv.get(f'{arch}.attention.value_length_mla', kv.get(f'{arch}.attention.value_length', head_dim)),
      max_context=max_context,
      qk_norm=int(state_dict['blk.0.attn_q_norm.weight'].shape[0]) if 'blk.0.attn_q_norm.weight' in state_dict else 0,
      num_experts=kv.get(f'{arch}.expert_count', 0), num_experts_per_tok=kv.get(f'{arch}.expert_used_count', 0),
      norm_topk_prob=kv.get(f'{arch}.expert_weights_norm', arch in ('qwen3moe', 'qwen35moe', 'kimi-linear', 'qwen4exp', 'inkling2_loop')),
      expert_gating_func=ExpertGating(kv.get(f'{arch}.expert_gating_func',
        ExpertGating.SOFTMAX_WEIGHT if arch == 'gpt-oss' else ExpertGating.SIGMOID if arch == 'inkling2_loop' else ExpertGating.SOFTMAX)),
      expert_group_count=kv.get(f'{arch}.expert_group_count', 0), expert_group_used=kv.get(f'{arch}.expert_group_used_count', 0),
      kv_lora_rank=kv_lora_rank, q_lora_rank=kv.get(f'{arch}.attention.q_lora_rank', 0),
      leading_dense_blocks=kv.get(f'{arch}.leading_dense_block_count', 0),
      shared_expert_dim=kv.get(
        f'{arch}.expert_shared_feed_forward_length',
        kv.get(f'{arch}.expert_shared_count', 0) * kv.get(f'{arch}.expert_feed_forward_length', 0)),
      shared_expert_gate=f"blk.{kv.get(f'{arch}.leading_dense_block_count', 0)}.ffn_gate_inp_shexp.weight" in state_dict,
      dense_hidden_dim=kv.get(f'{arch}.feed_forward_length', 0) if kv.get(f'{arch}.leading_dense_block_count', 0) else 0,
      routed_scaling_factor=kv.get(f'{arch}.expert_weights_scale', 1.0), attn_output_gate=arch in ('qwen35', 'qwen35moe', 'kimi-k3', 'qwen4exp'),
      ssm=ssm, ssm_layers=ssm_layers, attn_head_gate=arch == 'bailingmoe3', rope_interleave=rope_interleave, mla_nope=mla_nope,
      qkv_bias='blk.0.attn_q.bias' in state_dict,
      expert_bias=f"blk.{kv.get(f'{arch}.leading_dense_block_count', 0) + kv.get(f'{arch}.hash_layer_count', 0)}.exp_probs_b.bias" in state_dict,
      expert_proj_bias='blk.0.ffn_gate_exps.bias' in state_dict, attn_output_bias='blk.0.attn_output.bias' in state_dict,
      swiglu_alpha=1.702 if swiglu_oai else 1.0, swiglu_limit=7.0 if swiglu_oai else kv.get(f'{arch}.swiglu_clamp_exp', [None])[0],
      swiglu_up_bias=1.0 if swiglu_oai else 0.0, attn_sinks='blk.0.attn_sinks.weight' in state_dict,
      sliding_window=kv.get(f'{arch}.attention.sliding_window', 0), sliding_window_layers=swa_layers, hc=hc, indexer=indexer,
      # without indexer.types, GLM-5.2+ (1M context) runs the indexer on blocks 0-2 and every 4th after (6, 10, ..), GLM-5/5.1 on all
      indexer_shared=tuple(not full for full in kv[f'{arch}.attention.indexer.types']) if f'{arch}.attention.indexer.types' in kv else
        tuple(i > 2 and i % 4 != 2 for i in range(num_blocks)) if arch == 'glm-dsa' and kv[f'{arch}.context_length'] >= 1048576 else
        tuple(f'blk.{i}.indexer.attn_q_b.weight' not in state_dict for i in range(num_blocks)) if arch.startswith('deepseek4') else (),
      ple=PLEConfig(tuple(kv[f'{arch}.ple.layers']), ple_entry[1][1], tuple(kv[f'{arch}.ple.layer_multipliers']),
                    tuple(kv[f'{arch}.ple.head_vocab_sizes']), kv.get(f'{arch}.ple.eos_token_id', kv.get(f'{arch}.engram.pad_token_id', 0)),
                    kv.get(f'{arch}.ple.conv_kernel', 0), tuple(kv.get(f'{arch}.engram.token_map', ())),
                    cut_at_pad=f'{arch}.ple.eos_token_id' in kv) if ple_entry else None,
      expert_latent_dim=kv.get(f'{arch}.expert_latent_length', 0), attn_res_block_size=kv.get(f'{arch}.attn_res.block_size', 0),
      situ=(kv[f'{arch}.activation.situ_beta'], kv[f'{arch}.activation.situ_linear_beta']) if f'{arch}.activation.situ_beta' in kv else None,
      compress_ratios=tuple(kv[f'{arch}.attention.compress_ratios'][:num_blocks]) if arch.startswith('deepseek4') else (),
      kv_source_layers=tuple(kv.get(f'{arch}.attention.kv_source_layers', ())), indexer_candidates=candidates,
      compress_rope_theta=kv.get(f'{arch}.attention.compress_rope_freq_base', 0.0), o_groups=kv.get(f'{arch}.attention.output_group_count', 0),
      o_lora_rank=kv.get(f'{arch}.attention.output_lora_rank', 0), hash_layers=kv.get(f'{arch}.hash_layer_count', 0),
      expert_gate_up=f"blk.{kv.get(f'{arch}.leading_dense_block_count', 0)}.ffn_gate_up_exps.weight" in state_dict,
      token_embd_norm='token_embd_norm.weight' in state_dict, padded_vocab_size=int(state_dict['token_embd.weight'].shape[0]),
      logit_softcap=kv.get(f'{arch}.final_logit_softcapping', 0.0),
      rel_attn=RelAttnConfig(*(kv[f'{arch}.{k}'] for k in ('attention.relative_length', 'attention.relative_extent', 'attention.qk_clip',
        'attention.relative_clip', 'attention.log_scale_floor', 'attention.log_scale_alpha', 'shortconv.l_cache')))
        if f'{arch}.attention.relative_length' in kv else None, attn_res_normed=arch == 'inkling2_loop',
      loop=LoopConfig(*(kv[f'{arch}.loop.{k}'] for k in ('start', 'end', 'count', 'gate_rank'))) if f'{arch}.loop.count' in kv else None,
      streamed_experts=bool(kv.get(f'{arch}.expert_count')) and not any(
        k.endswith(('.ffn_gate_exps.weight', '.ffn_gate_up_exps.weight')) for k in state_dict), mtp=mtp)
    model = Transformer(config)
    for p in (nn.state.get_parameters(model) if shard > 1 else []): p.to_(devices)
    scales = {k.removesuffix('.scale'): state_dict.pop(k) for k in list(state_dict) if k.endswith('.scale')}
    nn.state.load_state_dict(model, state_dict, verbose=False, consume=True, realize=False)  # NOTE: rope_freqs.weight (32,) is unused
    for k, v in scales.items(): get_child(model, k).scale = v
    # NOTE: without this contiguous, it unpacks the weights from the model every time. we shouldn't need this, but for now it's faster
    if realize:
      for s in (params:=nn.state.get_parameters(model)): s.replace(s.contiguous())
      Tensor.realize(*params)
    for i in config.ple.layers if config.ple else (): model.blk[i].ple.table = GGUFPackedTable(unwrap(ple_entry))
    return model, kv

  @staticmethod
  def _from_hf_ergo(path:pathlib.Path, cfg:dict, max_context:int|None, realize:bool, shard:int,
                    trunk_reader:Callable[[int, int], Tensor]|None=None) -> tuple[Transformer, dict]:
    n_heads, n_kv_heads = cfg['num_attention_heads'], cfg['num_key_value_heads']
    dim, head_dim = cfg['hidden_size'], cfg.get('head_dim', cfg['hidden_size'] // n_heads)
    assert shard >= 1 and n_heads % shard == 0 and n_kv_heads % shard == 0, "tensor parallel must divide the attention heads"
    devices = tuple(Device.canonicalize(f'{Device.DEFAULT}:{i}') for i in range(shard))
    num_blocks, n_dense, n_exp = cfg['num_hidden_layers'], cfg.get('num_dense_blocks', 0), cfg.get('num_experts', 0)
    q_dim, kv_dim = n_heads * head_dim, n_kv_heads * head_dim
    layer_names = {'attn_norm.weight': 'attention_norm.weight', 'post_attn_norm.weight': 'post_attention_norm.weight',
                   'ffn_norm.weight': 'ffn_norm.weight', 'post_ffn_norm.weight': 'post_ffn_norm.weight',
                   'attn_res_gate.weight': 'post_attention_residual.scale', 'ffn_res_gate.weight': 'post_ffn_residual.scale',
                   'attn_q_norm.weight': 'attention.q_norm.weight', 'attn_k_norm.weight': 'attention.k_norm.weight',
                   'attn_output.weight': 'attention.wo.weight'}
    dense_names = {'ffn_up.weight': 'feed_forward.up.weight', 'ffn_down.weight': 'feed_forward.down.weight'}
    moe_names = {'ffn_gate_inp.weight': 'feed_forward.gate_kernel', 'exp_probs_b.bias': 'feed_forward.router_bias',
                 'ffn_exp_norm.weight': 'feed_forward.expert_output_norm.scale',
                 'ffn_up_shexp.weight': 'feed_forward.shared_up_proj', 'ffn_down_shexp.weight': 'feed_forward.shared_down_proj',
                 'ffn_shexp_norm.weight': 'feed_forward.shared_expert_output_norm.scale',
                 'ffn_up_exps.weight': 'feed_forward.up_proj', 'ffn_down_exps.weight': 'feed_forward.down_proj'}
    shard_axes = {'token_embd.weight': 0, 'output.weight': 0, 'attn_output.weight': 1, 'ffn_up.weight': 0, 'ffn_down.weight': 1,
                  'ffn_up_shexp.weight': 1, 'ffn_down_shexp.weight': 0, 'ffn_up_exps.weight': 2, 'ffn_down_exps.weight': 1}
    def finish_layer(sd:dict[str, Tensor], i:int):
      pfx = f'blk.{i}.'
      if (wqkv:=sd.pop(pfx + 'wqkv', None)) is not None:
        if isinstance(wqkv.device, tuple): wqkv = wqkv.to(devices[0])
        if shard > 1:
          qs = [t.reshape(shard, -1, dim) for t in wqkv.split((q_dim, kv_dim, kv_dim), dim=0)]
          sd[pfx+'attn_qkv.weight'] = Tensor.cat(*qs, dim=1).reshape(-1, dim).shard(devices, 0).clone().realize()
        else:
          sd[pfx+'attn_qkv.weight'] = wqkv.clone().realize()
      to_realize = []
      for k in ('ffn_gate_inp.weight', 'ffn_up_shexp.weight', 'ffn_down_shexp.weight', 'ffn_up_exps.weight', 'ffn_down_exps.weight'):
        if pfx + k in sd:
          sd[pfx + k] = sd[pfx + k].transpose(-1, -2).contiguous()
          to_realize.append(sd[pfx + k])
      if to_realize: Tensor.realize(*to_realize)
    if trunk_reader is not None:
      state_dict = hf_load(path, devices, {'token_embd.weight': 'tok_embeddings.weight', 'output_norm.weight': 'norm.weight',
                                           'output.weight': 'output.weight'}, shard_axes, trunk_reader)
      for i in range(num_blocks):
        wqkv_sd = hf_load(path, (devices[0],), {f'blk.{i}.wqkv': f'layers.{i}.attention.wqkv.weight'}, {}, trunk_reader)
        names_i = {**layer_names, **(dense_names if i < n_dense else moe_names)}
        srcs:dict[str, str|list[str]] = {f'blk.{i}.{k}': f'layers.{i}.{s}' for k, s in names_i.items()}
        smap = {name: shard_axes[key] for name in srcs if (key:=re.sub(r'^blk\.\d+\.', '', name)) in shard_axes}
        lsd = {**wqkv_sd, **hf_load(path, devices, srcs, smap, trunk_reader)}
        finish_layer(lsd, i)
        state_dict.update(lsd)
    else:
      sources:dict[str, str|list[str]] = {'token_embd.weight': 'tok_embeddings.weight', 'output_norm.weight': 'norm.weight',
                                          'output.weight': 'output.weight'}
      for i in range(num_blocks):
        sources[f'blk.{i}.wqkv'] = f'layers.{i}.attention.wqkv.weight'
        for k, s in {**layer_names, **(dense_names if i < n_dense else moe_names)}.items(): sources[f'blk.{i}.{k}'] = f'layers.{i}.{s}'
      smap = {name: shard_axes[key] for name in sources if (key:=re.sub(r'^blk\.\d+\.', '', name)) in shard_axes}
      state_dict = hf_load(path, devices, sources, smap)
      for i in range(num_blocks): finish_layer(state_dict, i)
    if 'output.weight' not in state_dict: state_dict['output.weight'] = state_dict['token_embd.weight']
    g_every = cfg.get('global_attention_every_n_layers', 4)
    local_layers = tuple((i + 1) % g_every != 0 for i in range(num_blocks)) if g_every else ()
    shared_dim = cfg.get('shared_intermediate_size', 0)
    streamed = bool(n_exp) and not any(k.endswith('.ffn_up_exps.weight') for k in state_dict)
    config = TransformerConfig(
      num_blocks=num_blocks, dim=dim, hidden_dim=cfg.get('moe_intermediate_size', cfg['intermediate_size']),
      n_heads=n_heads, n_kv_heads=n_kv_heads, norm_eps=cfg['rms_norm_eps'], vocab_size=cfg['vocab_size'],
      head_dim=head_dim, v_head_dim=head_dim, rope_theta=cfg['rope_theta'], rope_dim=head_dim, rope_interleave=True,
      max_context=min(max_context, cfg['max_position_embeddings']) if max_context is not None else cfg['max_position_embeddings'],
      qk_norm=head_dim, num_experts=n_exp, num_experts_per_tok=cfg.get('num_experts_per_tok', 0), norm_topk_prob=True,
      expert_gating_func=ExpertGating.SIGMOID, expert_bias=True, leading_dense_blocks=n_dense,
      dense_hidden_dim=cfg.get('first_dense_intermediate_size', cfg['intermediate_size']),
      routed_scaling_factor=cfg.get('moe_routed_scaling_factor', 1.0), shared_expert_dim=shared_dim, shared_expert_gate=False,
      sliding_window=cfg.get('local_attention_window', 0), sliding_window_layers=local_layers, rope_layers=local_layers,
      global_attention_scale=cfg.get('global_attention_scale'), non_gated_ffn=True, post_norm=True, residual_gate=True,
      expert_output_norm=cfg.get('moe_expert_output_rms_norm', False), shared_expert_output_norm=shared_dim > 0, streamed_experts=streamed,
      fused_qkv=True)
    model = Transformer(config)
    for p in (nn.state.get_parameters(model) if shard > 1 else []): p.to_(devices)
    nn.state.load_state_dict(model, state_dict, verbose=False, consume=True, realize=False)
    if realize: Tensor.realize(*nn.state.get_parameters(model))
    return model, cfg

  @staticmethod
  def from_hf(path:str|pathlib.Path, max_context:int|None=None,
              realize=bool(getenv("REALIZE", 0)), shard:int=1, trunk_reader:Callable[[int, int], Tensor]|None=None) -> tuple[Transformer, dict]:
    path = pathlib.Path(path)
    cfg = json.loads((path/'config.json').read_text())
    if cfg['architectures'][0] == 'ErgoForCausalLM': return Transformer._from_hf_ergo(path, cfg, max_context, realize, shard, trunk_reader)
    assert cfg['architectures'][0] == 'GlmMoeDsaForCausalLM', "from_hf only supports glm-dsa and ergo checkpoints"
    assert shard >= 1 and cfg['num_attention_heads'] % shard == 0, "tensor parallel must divide the attention heads"
    devices = tuple(Device.canonicalize(f'{Device.DEFAULT}:{i}') for i in range(shard))
    hf_names = {'token_embd.weight': 'model.embed_tokens.weight', 'output_norm.weight': 'model.norm.weight', 'output.weight': 'lm_head.weight',
                'attn_norm.weight': 'input_layernorm.weight', 'ffn_norm.weight': 'post_attention_layernorm.weight',
                'attn_q_a.weight': 'self_attn.q_a_proj.weight', 'attn_q_a_norm.weight': 'self_attn.q_a_layernorm.weight',
                'attn_q_b.weight': 'self_attn.q_b_proj.weight', 'attn_kv_a_mqa.weight': 'self_attn.kv_a_proj_with_mqa.weight',
                'attn_kv_a_norm.weight': 'self_attn.kv_a_layernorm.weight', 'attn_k_b.weight': 'self_attn.kv_b_proj.weight',
                'attn_output.weight': 'self_attn.o_proj.weight', 'indexer.attn_q_b.weight': 'self_attn.indexer.wq_b.weight',
                'indexer.attn_k.weight': 'self_attn.indexer.wk.weight', 'indexer.proj.weight': 'self_attn.indexer.weights_proj.weight',
                'indexer.k_norm.weight': 'self_attn.indexer.k_norm.weight', 'indexer.k_norm.bias': 'self_attn.indexer.k_norm.bias',
                'ffn_gate_inp.weight': 'mlp.gate.weight', 'exp_probs_b.bias': 'mlp.gate.e_score_correction_bias',
                **{f'ffn_{p}.weight': f'mlp.{p}_proj.weight' for p in ('gate', 'up', 'down')},
                **{f'ffn_{p}_shexp.weight': f'mlp.shared_experts.{p}_proj.weight' for p in ('gate', 'up', 'down')},
                **{f'ffn_{p}_exps.weight': f'mlp.experts.{{}}.{p}_proj.weight' for p in ('gate', 'up', 'down')}}
    shard_axes = {**{w: 0 for w in ('token_embd.weight', 'output.weight', 'attn_q_b.weight', 'attn_k_b.weight', 'ffn_gate.weight', 'ffn_up.weight')},
                  **{w: 1 for w in ('attn_output.weight', 'ffn_down.weight', 'ffn_gate_exps.weight', 'ffn_up_exps.weight')},
                  **{w: 2 for w in ('ffn_down_exps.weight',)}}

    global_names = ('token_embd.weight', 'output_norm.weight', 'output.weight')
    sources:dict[str, str|list[str]] = {k: hf_names[k] for k in global_names}
    for layer in range(cfg['num_hidden_layers']):
      for key, source in hf_names.items():
        if key in global_names or (key.startswith('indexer.') and cfg['indexer_types'][layer] != 'full'): continue
        source = f'model.layers.{layer}.' + source
        sources[f'blk.{layer}.{key}'] = [source.format(i) for i in range(cfg['n_routed_experts'])] if '{}' in source else source
    shard_map = {name: shard_axes[key] for name in sources if (key:=re.sub(r'^blk\.\d+\.', '', name)) in shard_axes}
    state_dict = hf_load(path, devices, sources, shard_map)
    block_size = tuple(cfg['quantization_config']['weight_block_size'])
    nope, value = cfg['qk_nope_head_dim'], cfg['v_head_dim']
    step = math.gcd(block_size[0], nope, value)

    config = TransformerConfig(
      num_blocks=cfg['num_hidden_layers'], dim=cfg['hidden_size'], hidden_dim=cfg['moe_intermediate_size'],
      n_heads=cfg['num_attention_heads'], n_kv_heads=1, norm_eps=cfg['rms_norm_eps'], vocab_size=cfg['vocab_size'],
      head_dim=cfg['qk_nope_head_dim'] + cfg['qk_rope_head_dim'], v_head_dim=cfg['v_head_dim'],
      rope_theta=cfg['rope_parameters']['rope_theta'], rope_dim=cfg['qk_rope_head_dim'],
      max_context=min(max_context, cfg['max_position_embeddings']) if max_context is not None else cfg['max_position_embeddings'],
      num_experts=cfg['n_routed_experts'], num_experts_per_tok=cfg['num_experts_per_tok'], norm_topk_prob=cfg['norm_topk_prob'],
      expert_gating_func=ExpertGating.SIGMOID if cfg['scoring_func'] == 'sigmoid' else ExpertGating.SOFTMAX,
      kv_lora_rank=cfg['kv_lora_rank'], q_lora_rank=cfg['q_lora_rank'], leading_dense_blocks=cfg['first_k_dense_replace'],
      shared_expert_dim=cfg['n_shared_experts'] * cfg['moe_intermediate_size'], shared_expert_gate=False, expert_bias=True,
      dense_hidden_dim=cfg['intermediate_size'], routed_scaling_factor=cfg['routed_scaling_factor'],
      indexer=IndexerConfig(cfg['index_n_heads'], cfg['index_head_dim'], cfg['index_topk'], rope_dim=cfg['qk_rope_head_dim'],
                            rope_interleave=cfg['indexer_rope_interleave']),
      indexer_shared=tuple(t != 'full' for t in cfg['indexer_types']), rope_interleave=cfg['rope_interleave'])
    model = Transformer(config)
    for p in (nn.state.get_parameters(model) if shard > 1 else []): p.to_(devices)
    for i, block in enumerate(model.blk):
      assert isinstance(block, MLATransformerBlock)
      prefix = f'blk.{i}.'
      w = state_dict[prefix+'attn_k_b.weight']
      kv = w.reshape(config.n_heads, nope + value, config.kv_lora_rank)
      state_dict[prefix+'attn_k_b.weight'] = kv[:, :nope].transpose(1, 2)
      state_dict[prefix+'attn_v_b.weight'] = kv[:, nope:]
      if (scale:=state_dict.get(prefix+'attn_k_b.weight_scale_inv')) is not None:
        # Repeat scales to align their blocks with each head's K/V slices.
        scales = scale.repeat_interleave(block_size[0] // step, -2)[:w.shape[0] // step].reshape(config.n_heads, -1, scale.shape[-1])
        state_dict[prefix+'attn_k_b.weight_scale_inv'] = scales[:, :nope // step].transpose(-1, -2)
        state_dict[prefix+'attn_v_b.weight_scale_inv'] = scales[:, nope // step:]
        block.kv_b_block_size = (step, block_size[1])
    for name, scale in state_dict.items():
      if not name.endswith('.weight_scale_inv'): continue
      projection = get_child(model, name.removesuffix('.weight_scale_inv'))
      if isinstance(projection, dict): projection['weight_scale_inv'] = scale
      else: projection.weight_scale_inv, projection.weight_block_size = scale, block_size
    nn.state.load_state_dict(model, state_dict, verbose=False, consume=True, realize=False)
    if realize:
      params = nn.state.get_parameters(model)
      packed = [s.bitcast(dtypes.uint8).contiguous() for s in params]
      Tensor.realize(*packed)
      for s, data in zip(params, packed): s.replace(data.bitcast(s.dtype))
    return model, cfg

  def warmup(self):
    for _ in range(2): list(zip(range(2), self.generate([0])))

  def get_start_pos(self, tokens:list[int]) -> int:
    if self.has_recurrent_block:
      def extends(prefix:list[int]) -> bool: return 0 < len(prefix) < len(tokens) and tokens[:len(prefix)] == prefix
      if extends(self._cached_tokens): return len(self._cached_tokens)
      self._saved = [(t, i) for t, i in self._saved if extends(t)]
      if not self._saved: return 0
      prompt, i = self._saved[-1]
      self._copy(i, save=False)
      self._cached_tokens = prompt[:]
      return len(prompt)
    prefix_len = sum(1 for _ in itertools.takewhile(lambda ab: ab[0] == ab[1], zip(tokens[:-1], self._cached_tokens)))
    return min(block._reusable_prefix_len(prefix_len, len(self._cached_tokens)) for block in self.blk)

  def generate(self, tokens:list[int], chunk_size:int=32, temperature:float=0.0):
    if self.has_recurrent_block and not amd_custom_kernels_supported(self.token_embd.weight.device): chunk_size = 1
    v_start_pos = UOp.variable("start_pos", 0, self.max_context-1)
    v_toks = UOp.variable("toks", 1, chunk_size)
    temp = Tensor([temperature])
    t = Tensor(tokens + [0] * (self.max_context - len(tokens)), dtype="int32").reshape(1, self.max_context)
    start_pos = self.get_start_pos(tokens)
    fork, out, prompt_len = self.fork(tokens, start_pos, chunk_size), None, len(tokens)
    while len(tokens) < self.max_context:
      n_toks = min(chunk_size, len(tokens) - start_pos, *([fork - start_pos] if start_pos < fork else []))
      for i in self.config.ple.layers if self.config.ple else (): self.blk[i].ple.write_rows(tokens, start_pos, n_toks, chunk_size)
      sp, nt = v_start_pos.bind(start_pos), v_toks.bind(n_toks)
      out = self(t[:, sp:sp+nt] if start_pos < prompt_len or out is None else out, (sp,), temp).realize()
      start_pos += n_toks
      if start_pos == fork: self.save(tokens[:fork])
      if start_pos < len(tokens): continue
      if start_pos == prompt_len: self.save(tokens)
      tokens.append(int(out.item()))
      self._cached_tokens = tokens[:-1]
      yield tokens[-1]
