from __future__ import annotations
import functools, itertools, math, operator, struct
from typing import Callable, Sequence, cast
from tinygrad import Tensor, UOp
from tinygrad.llm.model import (
  Linear, _amd_target, _is_rdna4, amd_custom_kernels_supported, _sys, _carry, _unbind,
  mxfp4_unique_gemv, iq2_xs_unique_gemv, dual_mxfp4_iq2_xs_unique_gemv, expert_mxfp4_fp8,
)
from tinygrad.dtype import AddrSpace, DType, dtypes, float_to_fp8
from tinygrad.helpers import prod, round_up
from tinygrad.uop.ops import AxisType, KernelInfo, Ops
from tinygrad.renderer import Estimates

GGML_BLOCK_SIZE, Q8_GROUP_SIZE = 256, 32
Q5_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K = 6, 8, 10, 11, 12, 13, 14
IQ2_XS, IQ3_XXS, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, MXFP4 = 17, 18, 20, 21, 22, 23, 39
GRID_QUANTS = (IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S)
QUANT_SIZES = {Q5_0: 176, Q8_0: 272, Q2_K: 84, Q3_K: 110, Q4_K: 144, Q5_K: 176, Q6_K: 210, IQ2_XS: 74,
               IQ3_XXS: 98, IQ4_NL: 144, IQ3_S: 110, IQ2_S: 82, IQ4_XS: 136, MXFP4: 136}
BYTE_QUANTS = (MXFP4,)
HALFWORD_QUANTS = (Q5_0, Q8_0, Q6_K, Q2_K, Q3_K, IQ2_XS, IQ3_XXS, IQ4_NL, IQ3_S, IQ2_S)
SMALL_BLOCK_QUANTS = {Q5_0: 11, Q8_0: 17, IQ4_NL: 9, MXFP4: 17}
QUANT_NAMES = {Q5_0: "q5_0", Q8_0: "q8_0", Q2_K: "q2_k", Q3_K: "q3_k", Q4_K: "q4_k", Q5_K: "q5_k", Q6_K: "q6_k", IQ4_XS: "iq4_xs",
               IQ2_XS: "iq2_xs", IQ3_XXS: "iq3_xxs", IQ4_NL: "iq4_nl", IQ3_S: "iq3_s", IQ2_S: "iq2_s", MXFP4: "mxfp4"}
WMMA_ARG = ((16, 16, 16), 32)

def _is_cdna(device:str|tuple[str, ...]|None) -> bool: return (t := _amd_target(device)) is not None and t[0] == 9

def _reg(shape:tuple[int, ...], value:float, dep:UOp|None=None) -> UOp:
  ret = UOp.alloc(shape, dtypes.float, addrspace=AddrSpace.REG)
  return ret.after((ret if dep is None else ret.after(dep)).store(ret.const_like(value)))

def _amd_load(ptr:UOp, lanes:int|None=None, stream:bool=False) -> UOp:
  if lanes is None: return ptr.load(arg="nontemporal")
  buf, coords = ptr.src[0], ptr.src[1:]
  idx = sum((coord*math.prod(buf.shape[i+1:]) for i,coord in enumerate(coords)), UOp.const(0))
  return UOp(ptr.op.SHRINK, src=(buf.flatten(), idx, UOp.const(lanes))).load(arg="nontemporal" if stream else None)

def warp_reduce(val:UOp, maximum:bool=False, full_wave:bool=False) -> UOp:
  for offset in ((16, 8, 4, 2, 1) if full_wave else (8, 4, 2, 1)):
    if val.op is val.op.INDEX and val.addrspace == AddrSpace.REG: val = val.load()
    other = UOp.native(f"__builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {{0}}), {0x1f | offset<<10}))",
                       shape=val.shape, dtype=dtypes.float, fmt=True).call(val)
    val = val.maximum(other) if maximum else val + other
  return val

def q8_0_linear(w:Tensor, devices:tuple[str, ...]|str, axis:int|None=None) -> Linear:
  out_features, in_features = cast(tuple[int, int], w.shape)
  blocks = w.float().reshape(out_features, in_features // 32, 32)
  d = blocks.abs().max(-1, keepdim=True) / 127
  q = (blocks / (d == 0).where(1, d)).round().cast(dtypes.int8)
  raw = d.half().bitcast(dtypes.uint8).cat(q.bitcast(dtypes.uint8), dim=-1)
  lin = Linear(in_features, out_features, bias=False)
  lin.ggml_type, lin.shard_axis = Q8_0, axis
  words = raw.flatten()
  if not isinstance(devices, tuple): packed = words.to(devices)
  elif axis is None: packed = words.shard(devices)
  else:
    n = len(devices)
    local = raw.reshape(*raw.shape[:axis], n, -1, *raw.shape[axis+1:]).permute(axis, *range(axis), *range(axis+1, raw.ndim+1))
    packed = local.reshape(n, -1).shard(devices, 0).flatten()
  lin.packed = lin.weight = packed
  return lin

def q8_0_quantize_linear(lin:Linear) -> None:
  w = lin.weight
  devs, axis = w.device, w.uop.axis
  out_f, in_f = cast(tuple[int, int], w.shape)
  if lin.ggml_type is not None or int(w.uop.max_shard_shape[1]) % 32 != 0: return
  blocks = w.float().reshape(out_f, in_f // 32, 32)
  d = blocks.abs().max(-1, keepdim=True) / 127
  q = (blocks / (d == 0).where(1, d)).round().cast(dtypes.int8)
  raw = d.half().bitcast(dtypes.uint8).cat(q.bitcast(dtypes.uint8), dim=-1).contiguous().realize()
  if isinstance(devs, tuple) and axis is not None:
    assert raw.uop.op is Ops.UNSHARD
    packed = Tensor(raw.uop.src[0].reshape(-1).unshard(0))
  else: packed = raw.flatten()
  lin.ggml_type, lin.shard_axis = Q8_0, axis
  lin.packed = lin.weight = packed

def mxfp4_quantize_linear(lin:Linear) -> None:
  w = lin.weight
  devs, axis = w.device, w.uop.axis
  out_f, in_f = cast(tuple[int, int], w.shape)
  if lin.ggml_type is not None or int(w.uop.max_shard_shape[1]) % 32 != 0: return
  blocks = w.float().reshape(out_f, in_f // 32, 32)
  amax = blocks.abs().max(-1, keepdim=True)
  exp_i = (amax > 0).where((amax.maximum(1e-30) / 6.0).log2().ceil().cast(dtypes.int32) + 127, 0).clip(2, 254)
  scale = ((exp_i - 1) << 23).bitcast(dtypes.float32)
  s = (amax > 0).where(blocks / scale, 0.0)
  a = s.abs()
  mag = ((a >= 0.5).cast(dtypes.uint8) + (a >= 1.5).cast(dtypes.uint8) + (a >= 2.5).cast(dtypes.uint8) +
         (a >= 3.5).cast(dtypes.uint8) + (a >= 5.0).cast(dtypes.uint8) + (a >= 7.0).cast(dtypes.uint8) + (a >= 10.0).cast(dtypes.uint8))
  idx = mag | (((s < 0) & (mag > 0)).cast(dtypes.uint8) << 3)
  packed_b = idx[..., :16] | (idx[..., 16:] << 4)
  raw = (amax > 0).where(exp_i, 0).cast(dtypes.uint8).cat(packed_b, dim=-1).contiguous().realize()
  if isinstance(devs, tuple) and axis is not None:
    assert raw.uop.op is Ops.UNSHARD
    packed = Tensor(raw.uop.src[0].reshape(-1).unshard(0))
  else: packed = raw.flatten()
  lin.ggml_type, lin.shard_axis = MXFP4, axis
  lin.packed = lin.weight = packed

def iq4_nl_quantize_linear(lin:Linear) -> None:
  w = lin.weight
  devs, axis = w.device, w.uop.axis
  out_f, in_f = cast(tuple[int, int], w.shape)
  if lin.ggml_type is not None or int(w.uop.max_shard_shape[1]) % 32 != 0: return
  blocks = w.float().reshape(out_f, in_f // 32, 32)
  bmax, bmin = blocks.max(-1, keepdim=True), blocks.min(-1, keepdim=True)
  d_f = (bmax > -bmin).where(-bmax / 127.0, -bmin / 127.0)
  d_h = d_f.cast(dtypes.half)
  d_v = d_h.float()
  s = (d_v != 0).where(blocks / (d_v != 0).where(d_v, 1.0), 0.0)
  mids = (-115.5, -93.5, -74.0, -57.0, -42.0, -28.5, -16.0, -4.5, 7.0, 19.0, 31.5, 45.5, 61.0, 79.0, 101.0)
  idx = functools.reduce(operator.add, [(s >= m).cast(dtypes.uint8) for m in mids])
  packed_b = idx[..., :16] | (idx[..., 16:] << 4)
  raw = d_h.bitcast(dtypes.uint8).cat(packed_b, dim=-1).contiguous().realize()
  if isinstance(devs, tuple) and axis is not None:
    assert raw.uop.op is Ops.UNSHARD
    packed = Tensor(raw.uop.src[0].reshape(-1).unshard(0))
  else: packed = raw.flatten()
  lin.ggml_type, lin.shard_axis = IQ4_NL, axis
  lin.packed = lin.weight = packed

def _amd_dp4a(a:UOp, b:UOp, c:UOp, cdna:bool) -> UOp:
  return UOp.native("__builtin_amdgcn_sdot4({}, {}, {}, false)" if cdna else "__builtin_amdgcn_sudot4(true, {}, true, {}, {}, false)",
                    shape=a.shape, dtype=dtypes.int32, fmt=True).call(a, b, c, inline=True)

def _amd_byte_perm(a:UOp, b:UOp, selectors:UOp) -> UOp:
  return UOp.native("__builtin_amdgcn_perm({}, {}, {})", shape=a.shape, dtype=dtypes.uint32,
                    fmt=True).call(*[x.cast(dtypes.uint32) for x in (a, b, selectors)], inline=True)

def _load_byte(raw:UOp, base:UOp, offset:int|UOp) -> UOp:
  size = raw.dtype.itemsize
  return (raw[base + offset//size].cast(dtypes.uint32) >> ((offset%size)*8)) & 255

def _ld_ua(ptr:UOp, n:int, stream:bool=False) -> list[UOp]:
  reg, tok = UOp.alloc((n,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  ld_e = f"__builtin_nontemporal_load((const _u{n}*)({{1}}))" if stream else f"*((const _u{n}*)({{1}}))"
  code = f"({{{{ typedef unsigned int _u{n} __attribute__((ext_vector_type({n}), aligned(1))); *((_u{n}*)({{0}})) = {ld_e}; 0; }}}})"
  rr = reg.after(tok[0].store(UOp.native(code, shape=(), dtype=dtypes.int32, fmt=True).call(reg[0], ptr, inline=False)))
  return [rr[i].load() for i in range(n)]

def _load_u32(raw:UOp, base:UOp, offset:int|UOp, stream:bool=False) -> UOp:
  if raw.dtype == dtypes.uint8:
    bs = [raw[base + offset + i] for i in range(4)]
    if stream: bs = [_amd_load(b) for b in bs]
    return bs[0].cast(dtypes.uint32) | (bs[1].cast(dtypes.uint32) << 8) | (bs[2].cast(dtypes.uint32) << 16) | (bs[3].cast(dtypes.uint32) << 24)
  lo, hi = (raw[base+offset//2+i] for i in range(2))
  if stream: lo, hi = _amd_load(lo), _amd_load(hi)
  return lo.cast(dtypes.uint32) | (hi.cast(dtypes.uint32) << 16)

def _half(value:UOp) -> UOp: return value.cast(dtypes.uint16).bitcast(dtypes.float16).float()

def _iq4_bytes(packed:UOp, shift:int|UOp) -> UOp:
  selectors = (packed >> shift) & 0x0f0f0f0f
  low = _amd_byte_perm(UOp.const(0xf6eaddcf, dtypes.uint32), UOp.const(0xbfad9881, dtypes.uint32), selectors)
  high = _amd_byte_perm(UOp.const(0x71594535, dtypes.uint32), UOp.const(0x26190d01, dtypes.uint32), selectors & 0x07070707)
  return _amd_byte_perm(high, low, 0x03020100 | ((selectors & 0x08080808) >> 1))

def _mxfp4_bytes(packed:UOp, shift:int|UOp, bias:bool=False) -> UOp:
  selectors = (packed >> shift) & 0x0f0f0f0f
  lhi, llo, hhi, hlo = (0x18141210, 0x0f0e0d0c, 0x00040608, 0x090a0b0c) if bias else (0x0c080604, 0x03020100, 0xf4f8fafc, 0xfdfeff00)
  low = _amd_byte_perm(UOp.const(lhi, dtypes.uint32), UOp.const(llo, dtypes.uint32), selectors)
  high = _amd_byte_perm(UOp.const(hhi, dtypes.uint32), UOp.const(hlo, dtypes.uint32), selectors & 0x07070707)
  return _amd_byte_perm(high, low, 0x03020100 | ((selectors & 0x08080808) >> 1))

def _mxfp4_scale(e:UOp) -> UOp:
  return (e < 2).where(e.eq(0).where(UOp.const(0x00200000, dtypes.uint32), UOp.const(0x00400000, dtypes.uint32)),
                       (e - 1) << 23).bitcast(dtypes.float32)

def _q5_scales(raw:UOp, base:UOp, subgroup:UOp) -> tuple[UOp, UOp, UOp, UOp]:
  w1, w2, w3 = raw[base+1].load(), raw[base+2].load(), raw[base+3].load()
  sb = (subgroup & 3) * 8
  byte1, byte2, byte3 = (w1 >> sb) & 255, (w2 >> sb) & 255, (w3 >> sb) & 255
  scale = (subgroup < 4).where(byte1 & 63, (byte3 & 15) | ((byte1 >> 6) << 4))
  minimum = (subgroup < 4).where(byte2 & 63, (byte3 >> 4) | ((byte2 >> 6) << 4))
  d, dmin = (raw[base] & 0xffff).cast(dtypes.uint16), (raw[base] >> 16).cast(dtypes.uint16)
  return _half(d), _half(dmin), scale.float(), minimum.float()

def _iq4_scale(raw:UOp, base:UOp, subgroup:UOp) -> UOp:
  header, low = raw[base].load(), raw[base+1].load()
  scale = ((low >> (4*subgroup)) & 15) | (((header >> (16+2*subgroup)) & 3) << 4)
  return _half(header) * (scale.cast(dtypes.int32)-32).float()

@functools.cache
def _q8_quantize_kernel(q:UOp, scale:UOp, xsum:UOp, x:UOp, *rest:UOp, tokens:int, in_features:int, act:Callable|None=None,
                        gated:bool=True) -> UOp:
  groups = in_features//Q8_GROUP_SIZE
  token_group, lane = UOp.range(tokens*groups, 0, AxisType.GLOBAL), UOp.range(32, -1, AxisType.WARP)
  token, group = token_group//groups, token_group%groups
  if rest:
    skip = UOp.native("({{ if ({0} == 0.0f) return; 0; }})", shape=(), dtype=dtypes.int32, fmt=True).call(rest[0][token].load())
    x = x.after(skip)
  if act is None: value = x.reshape(tokens, groups, 32)[token, group, lane].load().float()
  elif not gated:
    x = x.reshape(tokens, in_features, x.shape[-1])
    up = sum((x[token, group*32 + lane, s].load() for s in range(1, x.shape[-1])), x[token, group*32 + lane, 0].load())
    value = act(up).float()
  else:
    x = x.reshape(tokens, 2*in_features, x.shape[-1])
    gate, up = (sum((x[token, h*in_features + group*32 + lane, s].load() for s in range(1, x.shape[-1])),
                    x[token, h*in_features + group*32 + lane, 0].load()) for h in range(2))
    value = act(gate, up).float()
  warp_max = warp_reduce(value.abs(), maximum=True, full_wave=True)
  d = UOp.native("({0}/127.0f)", shape=warp_max.shape, dtype=dtypes.float, fmt=True).call(warp_max).maximum(1e-8)
  rounded = UOp.native("__builtin_nearbyintf({0}/{1})", shape=value.shape, dtype=dtypes.float, fmt=True).call(value, d)
  quant = rounded.clip(-127, 127).cast(dtypes.int8)
  word = quant.cast(dtypes.uint8).cast(dtypes.uint32) << ((lane%4)*8).cast(dtypes.uint32)
  for offset in (1, 2):
    word |= UOp.native(f"__builtin_amdgcn_ds_swizzle({{0}}, {0x1f|offset<<10})", shape=word.shape, dtype=dtypes.uint32, fmt=True).call(word)
  stores = (q[token, group, (lane//4).valid((lane%4).eq(0))].store(word),
            scale[token, group.valid(lane.eq(0))].store(d),
            xsum[token, group, (lane//16).valid((lane%16).eq(0))].store(warp_reduce(quant.float())))
  return UOp.group(*stores).end(token_group, lane).sink(arg=KernelInfo(name="q8_quantize", opts_to_apply=()))

def q8_quantize(x:Tensor, tokens:int, in_features:int, act:Callable|None=None, gated:bool=True,
                live:Tensor|None=None) -> tuple[Tensor, Tensor, Tensor]:
  if act is None: x = x.reshape(-1, x.shape[-1])
  use_live = live is not None and act is not None and int(live.shape[0]) == tokens
  lkey = live.uop.key if use_live and live is not None else None
  groups, slot = in_features//Q8_GROUP_SIZE, hash((x.uop.key, tokens, in_features, act, gated, lkey)) % (1 << 62)
  q, scale, xsum = (Tensor(UOp.alloc(shape, dt, slot+i, device=x.device, bind_on_realize=True))
                    for i, (shape, dt) in enumerate((((tokens, groups, 8), dtypes.uint32), ((tokens, groups), dtypes.float32),
                                                     ((tokens, groups, 2), dtypes.float32))))
  fxn = functools.partial(_q8_quantize_kernel, tokens=tokens, in_features=in_features, act=act, gated=gated)
  srcs = (x, live.float()) if use_live and live is not None else (x,)
  q, scale, xsum = Tensor.custom_kernel(q, scale, xsum, *srcs, fxn=fxn)[:3]
  return q, scale, xsum

def _decode_linear(out:UOp, out_features:int, group_count:int, sets:Sequence[tuple[Callable, tuple[UOp, ...], Callable|None]], name:str,
                   share=False) -> UOp:
  chunks = out.shape[2]
  span = 2 if group_count <= 16 and out_features % 2 == 0 else 1
  outs = math.gcd(out_features//span, 4)
  rows = math.gcd(out_features//(span*outs), 4)
  tokens = share if type(share) is int else n if share and (n:=cast(int, out.shape[0])) <= 8 else 1
  rowblock, row = UOp.range(out.shape[0]//tokens, 0, AxisType.GLOBAL), UOp.range(out_features//(rows*span*outs), 1, AxisType.GLOBAL)
  chunk, lane, half = UOp.range(chunks, 2, AxisType.GLOBAL), UOp.range(32//span, 3, AxisType.LOCAL), UOp.range(span, 4, AxisType.LOCAL)
  wave = UOp.range(rows, 5, AxisType.LOCAL)
  token, outputs = rowblock*tokens, [((row*rows+wave)*outs+o)*span+half for o in range(outs)]
  group = lane+chunk*32
  pairs = list(itertools.product(range(tokens), outputs))
  def set_values(s:int, group_dot:Callable, tables:tuple[UOp, ...], live:Callable|None) -> list[UOp]:
    if tables:
      lts = [UOp.alloc((int(t.numel()),), t.dtype, addrspace=AddrSpace.LOCAL) for t in tables]
      fill = UOp.group(*[lt[(i:=lane+half*(32//span)+wave*32+k*rows*32).valid(i < n)].store(t[i.minimum(n-1)].load())
                         for lt, t in zip(lts, tables) for n in [int(t.numel())] for k in range(-(-n//(rows*32)))]).barrier()
      tables = tuple(lt.after(fill) for lt in lts)
    def dot(t:int, output:UOp, g:UOp) -> UOp:
      return (g < group_count).where(group_dot(token+t, output, g.minimum(group_count-1), *tables), UOp.const(0, dtypes.float32))
    if live is None: return [dot(t, output, group) for t, output in pairs]
    i = UOp.range(((group < group_count) & live(token, group.minimum(group_count-1))).where(1, 0), 6+s, AxisType.LOOP)
    acc = _reg((len(pairs),), 0)
    acc = acc.after(UOp.group(*[acc[k].store(acc.after(i)[k].load() + dot(t, output, group + i)) for k, (t, output) in enumerate(pairs)]).end(i))
    return [acc[k].load() for k in range(len(pairs))]
  values = [[warp_reduce(v, full_wave=span == 1) for v in set_values(s, *ws)] for s, ws in enumerate(sets)]
  stores = [out[token+t, output, chunk.valid(lane.eq(0))].store(functools.reduce(operator.add, vs).cast(out.dtype))
            for (t, output), *vs in zip(pairs, *values)]
  return UOp.group(*stores).end(rowblock, row, wave, chunk, lane, half).sink(arg=KernelInfo(name=name, opts_to_apply=()))

def _iq_grid(device:str|tuple[str, ...]|None, ggml_type:int) -> Tensor:
  from tinygrad.runtime.autogen import ggml_common as ggml
  grid, words = {IQ2_XS: (ggml.iq2xs_grid, 2), IQ2_S: (ggml.iq2s_grid, 2),
                 IQ3_XXS: (ggml.iq3xxs_grid, 1), IQ3_S: (ggml.iq3s_grid, 1)}[ggml_type]
  return Tensor.const(tuple((v >> (32*i)) & 0xffffffff for v in grid for i in range(words)), dtypes.uint32).to(device, force=True)

def _iq_even_signs(signs:UOp) -> UOp:
  popcount = UOp.native("__builtin_popcount({})", shape=signs.shape, dtype=dtypes.uint32, fmt=True)
  return signs | ((popcount.call(signs.cast(dtypes.uint32), inline=True) & 1) << 7)

def _iq_signed_word(word:UOp, signs:UOp) -> UOp:
  low = ((signs & 15) * 0x00204081) & 0x01010101
  return (word ^ _amd_byte_perm(UOp.const(0, dtypes.uint32), UOp.const(0, dtypes.uint32), low | 0x0c0c0c0c)) + low

def _quant_word(raw:UOp, base:UOp, subgroup:UOp, i:int|UOp, ggml_type:int, grid:UOp|None) -> UOp:
  def byte(offset): return _load_byte(raw, base, offset)
  def word(offset): return _load_u32(raw, base, offset, stream=ggml_type == Q6_K)
  if ggml_type == Q8_0: return _load_u32(raw, base, 2+i*4, stream=True)
  if ggml_type == Q5_0:
    high = (word(2) >> (4*i)) & 15
    return ((word(6+(i%4)*4) >> (4*(i//4))) & 0x0f0f0f0f) | (((high & 1) | ((high & 2) << 7) | ((high & 4) << 14) | ((high & 8) << 21)) << 4)
  if ggml_type in (Q4_K, Q5_K):
    offset = (4 if ggml_type == Q4_K else 12) + (subgroup//2)*8
    weights = (_amd_load(raw[base+offset], 8)[i] >> ((subgroup&1)*4).cast(dtypes.uint32)) & 0x0f0f0f0f
    if ggml_type == Q5_K: weights |= ((_amd_load(raw[base+4], 8)[i] >> subgroup.cast(dtypes.uint32)) & 0x01010101) << 4
    return weights
  if ggml_type == Q6_K:
    low = word((subgroup//4)*64 + (subgroup%2)*32 + i*4) >> ((subgroup%4//2)*4).cast(dtypes.uint32)
    high = word(128 + (subgroup//4)*32 + i*4) >> ((subgroup%4)*2).cast(dtypes.uint32)
    return (low & 0x0f0f0f0f) | ((high & 0x03030303) << 4)
  if ggml_type in (Q2_K, Q3_K):
    offset = (16 if ggml_type == Q2_K else 32) + (subgroup//4)*32 + i*4
    weights = (word(offset) >> ((subgroup%4)*2)) & 0x03030303
    if ggml_type == Q3_K: weights |= ((word(i*4) >> subgroup) & 0x01010101) << 2
    return weights
  if ggml_type in (IQ4_NL, IQ4_XS):
    packed = word(2+(i%4)*4) if ggml_type == IQ4_NL else _amd_load(raw[base+2+subgroup*4+i%4])
    return _iq4_bytes(packed, 4*(i//4))
  if ggml_type == MXFP4: return _mxfp4_bytes(word(1+(i%4)*4), 4*(i//4))
  assert grid is not None
  grid_words = 2 if ggml_type in (IQ2_XS, IQ2_S) else 1
  if ggml_type in (IQ3_S, IQ3_XXS):
    index = byte(2+subgroup*8+i)
    if ggml_type == IQ3_S:
      index |= ((byte(66+subgroup) >> i) & 1) << 8
      signs = byte(74+subgroup*4+i//2)
    else: signs = _iq_even_signs((word(66+subgroup*4) >> (7*(i//2))) & 127)
  elif ggml_type == IQ2_XS:
    packed = raw[base+1+subgroup*4+i//2].cast(dtypes.uint32)
    index, signs = packed & 511, _iq_even_signs(packed >> 9)
  else:
    index = byte(2+subgroup*4+i//2) | (((byte(66+subgroup) >> (2*(i//2))) & 3) << 8)
    signs = byte(34+subgroup*4+i//2)
  return _iq_signed_word(grid[index*grid_words+i%grid_words], signs >> (4*(i%2)))

def _quant_decode_body(out:UOp, xq:UOp, xd:UOp, xs:UOp, sets:tuple[tuple[UOp, tuple[UOp, ...], int, Callable|None, UOp|None], ...],
                       out_features:int, in_features:int, cdna:bool, xtoken:Callable|None=None, name:str="linear_", w:UOp|None=None,
                       tokens:int|None=None) -> UOp:
  gpk = in_features//32
  def group_dot(raw:UOp, ggml_type:int, gate:Callable|None, token:UOp, output:UOp, group:UOp, *grid:UOp) -> UOp:
    if w is None: return dot(raw, ggml_type, gate, token, output, group, *grid)
    return dot(raw, ggml_type, gate, k:=group//gpk*out.shape[0] + token, output, group%gpk, *grid) * w[k].load()
  def dot(raw:UOp, ggml_type:int, gate:Callable|None, token:UOp, output:UOp, group:UOp, grid:UOp|None=None) -> UOp:
    block, subgroup = group//8, group%8
    base = (output*in_features//256 + block) * (QUANT_SIZES[ggml_type]//raw.dtype.itemsize)
    if ggml_type in SMALL_BLOCK_QUANTS: base = (output*in_features//32 + group)*SMALL_BLOCK_QUANTS[ggml_type]
    if gate is not None: base = gate(token, base)
    if xtoken is not None: token = xtoken(token)
    def byte(offset): return _load_byte(raw, base, offset)
    def word(offset): return _load_u32(raw, base, offset)
    xwords = _amd_load(xq[token, group, 0], 8)
    dots = [UOp.const(0, dtypes.int32)] * (1 if ggml_type in (Q4_K, Q5_K, IQ4_XS, MXFP4) else 2)
    if ggml_type == MXFP4:
      pv = _ld_ua(raw[base + 1], 4)
      for i in range(8): dots[0] = _amd_dp4a(_mxfp4_bytes(pv[i % 4], 4 * (i // 4)), xwords[i], dots[0], cdna)
    else:
      for i in range(8):
        weights = _quant_word(raw, base, subgroup, i, ggml_type, grid)
        acc = i//(8//len(dots))
        dots[acc] = _amd_dp4a(weights, xwords[i], dots[acc], cdna)
    if ggml_type in (Q4_K, Q5_K):
      d, dmin, scale, minimum = _q5_scales(raw, base, subgroup)
      total = dots[0].float()*d*scale - (xs[token, group, 0].load()+xs[token, group, 1].load())*dmin*minimum
    elif ggml_type == IQ4_XS:
      total = dots[0].float() * _iq4_scale(raw, base, subgroup)
    elif ggml_type == MXFP4:
      total = dots[0].float() * _mxfp4_scale(byte(0))
    elif ggml_type == Q6_K:
      scales = [(raw[base+96+subgroup] >> (h*8)).cast(dtypes.uint8).bitcast(dtypes.int8).float() for h in range(2)]
      total = sum((dots[h].float()-32*xs[token, group, h].load())*scales[h] for h in range(2))
      return total * xd[token, group] * _half(raw[base+104])
    elif ggml_type in (Q2_K, Q3_K):
      total = UOp.const(0, dtypes.float32)
      for half in range(2):
        j = subgroup*2+half
        if ggml_type == Q2_K:
          scale = byte(j)
          total += dots[half].float() * (scale & 15).float() * _half(raw[base+40]) - \
                   xs[token, group, half] * (scale >> 4).float() * _half(raw[base+41])
        else:
          scale = ((byte(96+j%8) >> ((j//8)*4)) & 15) | (((byte(104+j%4) >> ((j//4)*2)) & 3) << 4)
          total += (dots[half].float() - 4*xs[token, group, half]) * (scale.cast(dtypes.int32)-32).float() * _half(raw[base+54])
    elif ggml_type == Q5_0:
      total = ((dots[0]+dots[1]).float() - 16*(xs[token, group, 0].load()+xs[token, group, 1].load())) * _half(raw[base])
    elif ggml_type in (IQ2_XS, IQ2_S):
      scales = byte((66 if ggml_type == IQ2_XS else 74)+subgroup)
      total = sum(dots[h].float() * (((scales >> (h*4)) & 15).float()+0.5) for h in range(2)) * 0.25 * _half(raw[base])
    else:
      total = (dots[0]+dots[1]).float() * _half(raw[base])
      if ggml_type == IQ3_S: total *= (1+2*((byte(106+subgroup//2) >> ((subgroup%2)*4)) & 15)).float()
      if ggml_type == IQ3_XXS: total *= ((word(66+subgroup*4) >> 28).float()+0.5)*0.5
    return total * xd[token, group]
  share = sets[0][3] is None if tokens is None else tokens
  groups = gpk * (1 if w is None else cast(int, w.shape[0])//cast(int, out.shape[0]))
  def is_live(live:UOp, token:UOp, group:UOp) -> UOp:
    base = group//gpk*out.shape[0] + token if w is not None else token
    return functools.reduce(lambda a, b: a | b, [live[base + t].load().ne(0) for t in range(cast(int, tokens))])
  name += "_".join(QUANT_NAMES[ggml_type] for _, _, ggml_type, _, _ in sets)
  dots = [(functools.partial(group_dot, raw, ggml_type, gate), grids, None if live is None else functools.partial(is_live, live))
          for raw, grids, ggml_type, gate, live in sets]
  return _decode_linear(out, out_features, groups, dots, name, share)

@functools.cache
def _expert_decode_kernel(out:UOp, xq:UOp, xd:UOp, xs:UOp, *srcs:UOp, out_features:int, in_features:int, sets:tuple[tuple[int, int, int], ...],
                          cdna:bool=False, weighted:bool=False, per:int=1, live:bool=False) -> UOp:
  def xtoken(row:UOp) -> UOp: return row % xq.shape[0]
  parts, at, w = [], 0, None
  for ggml_type, stride, offset in sets:
    count = 2 + (weighted or live) + (ggml_type in GRID_QUANTS)
    raw, slots, *rest = srcs[at:at+count]
    at += count
    def gate(row:UOp, base:UOp, slots=slots, stride=stride, offset=offset) -> UOp:
      return base + slots[row // per].cast(dtypes.weakint)*stride + offset
    w, grids = (rest[0], tuple(rest[1:])) if weighted or live else (None, tuple(rest))
    parts.append((raw, grids, ggml_type, gate, w))
  return _quant_decode_body(out, xq, xd, xs, tuple(parts), out_features, in_features, cdna, xtoken, "expert_sum_" if weighted else "expert_",
                            w if weighted else None, per)

def expert_linear(pool:Tensor, slots:Tensor, x:Tensor, out_features:int, in_features:int, ggml_type:int, stride:int, offset:int=0,
                  act:Callable|None=None, split:bool=False, w:Tensor|None=None, rows:int=1, per:int=1, live:Tensor|None=None) -> Tensor:
  return copies_linear([(pool, slots, ggml_type, stride, offset, w if w is not None else live)], x, out_features, in_features, act, split,
                       w is not None, rows, per)

@functools.cache
def _iq3_umap_kernel(umap:UOp, slots:UOp, live:UOp, n:int) -> UOp:
  tid = UOp.range(128, 0, AxisType.LOCAL)
  lds = UOp.alloc((384,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  tok = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  zoff = 2 + n * 6
  code = f"""({{{{
    int *umap = (int *)({{0}});
    const int *slots = (const int *)({{1}});
    const float *live = (const float *)({{2}});
    int tid = {{3}};
    int *sh_sl = (int *)({{4}});
    int *sh_lv = sh_sl + 128;
    int *sh_done = sh_sl + 256;
    if (tid < {n}) {{{{
      sh_sl[tid] = slots[tid];
      sh_lv[tid] = (live[tid] != 0.0f) ? 1 : 0;
      sh_done[tid] = 0;
    }}}}
    __builtin_amdgcn_s_barrier();
    if (tid == 0) {{{{
      int nu = 0, nz = 0;
      for (int i = 0; i < {n}; i++) {{{{
        if (!sh_lv[i]) {{{{
          umap[{zoff} + nz++] = i;
        }}}} else if (!sh_done[i]) {{{{
          int sl = sh_sl[i], cnt = 0, base = 2 + nu * 6;
          umap[base + 0] = sl;
          for (int j = i; j < {n} && cnt < 4; j++) {{{{
            if (sh_lv[j] && !sh_done[j] && sh_sl[j] == sl) {{{{ sh_done[j] = 1; umap[base + 2 + cnt++] = j; }}}}
          }}}}
          umap[base + 1] = cnt;
          nu++;
        }}}}
      }}}}
      umap[0] = nu;
      umap[1] = nz;
    }}}}
    0;
  }}}})"""
  r = UOp.native(code, shape=(), dtype=dtypes.int32, fmt=True).call(
    umap.flatten().index(0), slots.flatten().index(0), live.flatten().index(0), tid, lds.index(0), inline=False)
  return UOp.sink(tok.index(0).store(r).end(tid), arg=KernelInfo(name="iq3_umap", opts_to_apply=()))

@functools.cache
def _iq3_xxs_unique_gemv_kernel(out:UOp, xq:UOp, xd:UOp, raw:UOp, umap:UOp, grid:UOp,
                                n:int, x_rows:int, out_features:int, in_features:int, stride_u16:int, offset_u16:int,
                                grid_u:int, chunks:int, zero_inactive:bool) -> UOp:
  ug = UOp.range(grid_u, 0, AxisType.GLOBAL)
  ob = UOp.range(out_features // 16, 1, AxisType.GLOBAL)
  cg = UOp.range(chunks, 2, AxisType.GLOBAL) if chunks > 1 else None
  wave = UOp.range(4, 3 if chunks > 1 else 2, AxisType.LOCAL)
  lane = UOp.range(32, -1, AxisType.WARP)
  lds = UOp.alloc((256,), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  tok = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  groups, nblks, zoff = in_features // 32, in_features // 256, 2 + n * 6
  n_iters = 1 if chunks > 1 else (groups + 31) // 32
  wred = "".join(f"val += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, val), {0x1f | (o << 10)})); "
                 for o in (16, 8, 4, 2, 1))
  def _sw(g_expr:str, s_expr:str) -> str:
    return (f"({{{{ unsigned int _l = ((({s_expr}) & 15u) * 0x00204081u) & 0x01010101u; "
            f"(({g_expr}) ^ __builtin_amdgcn_perm(0u, 0u, _l | 0x0c0c0c0cu)) + _l; }}}})")
  decode_w = f"""
    unsigned int q0 = qv[0], q1 = qv[1];
    unsigned int s0 = (ss & 127u); s0 |= ((unsigned int)(__builtin_popcount(s0) & 1) << 7);
    unsigned int s1 = ((ss >> 7) & 127u); s1 |= ((unsigned int)(__builtin_popcount(s1) & 1) << 7);
    unsigned int s2 = ((ss >> 14) & 127u); s2 |= ((unsigned int)(__builtin_popcount(s2) & 1) << 7);
    unsigned int s3 = ((ss >> 21) & 127u); s3 |= ((unsigned int)(__builtin_popcount(s3) & 1) << 7);
    w0 = {_sw("grid_l[q0 & 255u]", "s0")};
    w1 = {_sw("grid_l[(q0 >> 8) & 255u]", "s0 >> 4")};
    w2 = {_sw("grid_l[(q0 >> 16) & 255u]", "s1")};
    w3 = {_sw("grid_l[q0 >> 24]", "s1 >> 4")};
    w4 = {_sw("grid_l[q1 & 255u]", "s2")};
    w5 = {_sw("grid_l[(q1 >> 8) & 255u]", "s2 >> 4")};
    w6 = {_sw("grid_l[(q1 >> 16) & 255u]", "s3")};
    w7 = {_sw("grid_l[q1 >> 24]", "s3 >> 4")};
  """
  def _dot_acc(xt_var:str, acc_var:str) -> str:
    return f"""{{{{
      const unsigned int *xp = xq + ({xt_var} * {groups} + group) * 8;
      int dot = 0;
      dot = __builtin_amdgcn_sudot4(true, (int)w0, true, (int)xp[0], dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w1, true, (int)xp[1], dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w2, true, (int)xp[2], dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w3, true, (int)xp[3], dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w4, true, (int)xp[4], dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w5, true, (int)xp[5], dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w6, true, (int)xp[6], dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w7, true, (int)xp[7], dot, false);
      {acc_var} += (float)dot * sc_f * xd[{xt_var} * {groups} + group];
    }}}}"""
  def out_idx(e_expr:str, r_expr:str) -> str:
    return f"(({e_expr}) * {out_features} + ({r_expr})) * {chunks} + cg" if chunks > 1 else f"({e_expr}) * {out_features} + ({r_expr})"
  zero_loop = (f"""
    int nz = umap[1];
    if (lane == 0) {{{{
      for (int zi = ug; zi < nz; zi += {grid_u}) {{{{
        int ze = umap[{zoff} + zi];
        out[{out_idx("ze", "row0 + 0")}] = 0.0f;
        out[{out_idx("ze", "row0 + 1")}] = 0.0f;
        out[{out_idx("ze", "row0 + 2")}] = 0.0f;
        out[{out_idx("ze", "row0 + 3")}] = 0.0f;
      }}}}
    }}}}
  """ if zero_inactive else "")
  cg_decl = "int cg = {11};" if chunks > 1 else "int cg = 0;"
  grp_expr = "cg * 32 + lane" if chunks > 1 else "lane"
  if chunks > 1 or n_iters == 1:
    # Single-chunk low-VGPR path: each lane handles at most 1 group; load x once per u (cnt==1) and stream rows o=0..3 with 1 scalar acc!
    cnt1_body = f"""
        int e0 = umap[base_u + 2];
        int xt0 = e0 % {x_rows};
        int group = {grp_expr};
        int g_ok = (group < {groups});
        unsigned int xw0 = 0u, xw1 = 0u, xw2 = 0u, xw3 = 0u, xw4 = 0u, xw5 = 0u, xw6 = 0u, xw7 = 0u;
        float xdf = 0.0f;
        if (g_ok) {{{{
          const unsigned int *xp = xq + (xt0 * {groups} + group) * 8;
          xw0 = xp[0]; xw1 = xp[1]; xw2 = xp[2]; xw3 = xp[3];
          xw4 = xp[4]; xw5 = xp[5]; xw6 = xp[6]; xw7 = xp[7];
          xdf = xd[xt0 * {groups} + group];
        }}}}
        int blk = group >> 3, sub = group & 7;
        for (int o = 0; o < 4; o++) {{{{
          float val = 0.0f;
          if (g_ok) {{{{
            long long base = sl_base + (long long)((row0 + o) * {nblks} + blk) * 49LL;
            const unsigned char *bp = (const unsigned char *)(raw + base);
            float d_f = (float)(*(const _Float16 *)(raw + base));
            _ua2 qv = __builtin_nontemporal_load((const _ua2 *)(bp + 2 + sub * 8));
            unsigned int ss = __builtin_nontemporal_load((const _ua1 *)(bp + 66 + sub * 4));
            unsigned int w0, w1, w2, w3, w4, w5, w6, w7;
            {decode_w}
            int dot = 0;
            dot = __builtin_amdgcn_sudot4(true, (int)w0, true, (int)xw0, dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)w1, true, (int)xw1, dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)w2, true, (int)xw2, dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)w3, true, (int)xw3, dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)w4, true, (int)xw4, dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)w5, true, (int)xw5, dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)w6, true, (int)xw6, dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int)w7, true, (int)xw7, dot, false);
            val = (float)dot * d_f * ((float)(ss >> 28) + 0.5f) * 0.5f * xdf;
          }}}}
          {wred}
          if (lane == 0) out[{out_idx("e0", "row0 + o")}] = val;
        }}}}
    """
    cntm_body = f"""
        int e0 = umap[base_u + 2], e1 = umap[base_u + 3];
        int e2 = (cnt > 2) ? umap[base_u + 4] : 0;
        int e3 = (cnt > 3) ? umap[base_u + 5] : 0;
        int xt0 = e0 % {x_rows}, xt1 = e1 % {x_rows}, xt2 = e2 % {x_rows}, xt3 = e3 % {x_rows};
        int group = {grp_expr};
        int g_ok = (group < {groups});
        int blk = group >> 3, sub = group & 7;
        for (int o = 0; o < 4; o++) {{{{
          float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
          int row = row0 + o;
          if (g_ok) {{{{
            long long base = sl_base + (long long)(row * {nblks} + blk) * 49LL;
            const unsigned char *bp = (const unsigned char *)(raw + base);
            float d_f = (float)(*(const _Float16 *)(raw + base));
            _ua2 qv = __builtin_nontemporal_load((const _ua2 *)(bp + 2 + sub * 8));
            unsigned int ss = __builtin_nontemporal_load((const _ua1 *)(bp + 66 + sub * 4));
            float sc_f = d_f * ((float)(ss >> 28) + 0.5f) * 0.5f;
            unsigned int w0, w1, w2, w3, w4, w5, w6, w7;
            {decode_w}
            {_dot_acc("xt0", "a0")}
            {_dot_acc("xt1", "a1")}
            if (cnt > 2) {_dot_acc("xt2", "a2")}
            if (cnt > 3) {_dot_acc("xt3", "a3")}
          }}}}
          float val;
          val = a0; {wred} if (lane == 0) out[{out_idx("e0", "row")}] = val;
          val = a1; {wred} if (lane == 0) out[{out_idx("e1", "row")}] = val;
          if (cnt > 2) {{{{ val = a2; {wred} if (lane == 0) out[{out_idx("e2", "row")}] = val; }}}}
          if (cnt > 3) {{{{ val = a3; {wred} if (lane == 0) out[{out_idx("e3", "row")}] = val; }}}}
        }}}}
    """
  else:
    cnt1_body = f"""
        int e0 = umap[base_u + 2];
        int xt0 = e0 % {x_rows};
        for (int o = 0; o < 4; o++) {{{{
          float val = 0.0f;
          int row = row0 + o;
          for (int it = 0; it < {n_iters}; it++) {{{{
            int group = it * 32 + lane;
            if (group < {groups}) {{{{
              int blk = group >> 3, sub = group & 7;
              long long base = sl_base + (long long)(row * {nblks} + blk) * 49LL;
              const unsigned char *bp = (const unsigned char *)(raw + base);
              float d_f = (float)(*(const _Float16 *)(raw + base));
              _ua2 qv = __builtin_nontemporal_load((const _ua2 *)(bp + 2 + sub * 8));
              unsigned int ss = __builtin_nontemporal_load((const _ua1 *)(bp + 66 + sub * 4));
              float sc_f = d_f * ((float)(ss >> 28) + 0.5f) * 0.5f;
              unsigned int w0, w1, w2, w3, w4, w5, w6, w7;
              {decode_w}
              {_dot_acc("xt0", "val")}
            }}}}
          }}}}
          {wred}
          if (lane == 0) out[{out_idx("e0", "row")}] = val;
        }}}}
    """
    cntm_body = f"""
        int e0 = umap[base_u + 2], e1 = umap[base_u + 3];
        int e2 = (cnt > 2) ? umap[base_u + 4] : 0;
        int e3 = (cnt > 3) ? umap[base_u + 5] : 0;
        int xt0 = e0 % {x_rows}, xt1 = e1 % {x_rows}, xt2 = e2 % {x_rows}, xt3 = e3 % {x_rows};
        for (int o = 0; o < 4; o++) {{{{
          float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
          int row = row0 + o;
          for (int it = 0; it < {n_iters}; it++) {{{{
            int group = it * 32 + lane;
            if (group < {groups}) {{{{
              int blk = group >> 3, sub = group & 7;
              long long base = sl_base + (long long)(row * {nblks} + blk) * 49LL;
              const unsigned char *bp = (const unsigned char *)(raw + base);
              float d_f = (float)(*(const _Float16 *)(raw + base));
              _ua2 qv = __builtin_nontemporal_load((const _ua2 *)(bp + 2 + sub * 8));
              unsigned int ss = __builtin_nontemporal_load((const _ua1 *)(bp + 66 + sub * 4));
              float sc_f = d_f * ((float)(ss >> 28) + 0.5f) * 0.5f;
              unsigned int w0, w1, w2, w3, w4, w5, w6, w7;
              {decode_w}
              {_dot_acc("xt0", "a0")}
              {_dot_acc("xt1", "a1")}
              if (cnt > 2) {_dot_acc("xt2", "a2")}
              if (cnt > 3) {_dot_acc("xt3", "a3")}
            }}}}
          }}}}
          float val;
          val = a0; {wred} if (lane == 0) out[{out_idx("e0", "row")}] = val;
          val = a1; {wred} if (lane == 0) out[{out_idx("e1", "row")}] = val;
          if (cnt > 2) {{{{ val = a2; {wred} if (lane == 0) out[{out_idx("e2", "row")}] = val; }}}}
          if (cnt > 3) {{{{ val = a3; {wred} if (lane == 0) out[{out_idx("e3", "row")}] = val; }}}}
        }}}}
    """
  code = f"""({{{{
    float *out = (float *)({{0}});
    const unsigned int *xq = (const unsigned int *)({{1}});
    const float *xd = (const float *)({{2}});
    const unsigned short *raw = (const unsigned short *)({{3}});
    const int *umap = (const int *)({{4}});
    const unsigned int *grid_g = (const unsigned int *)({{5}});
    unsigned int *grid_l = (unsigned int *)({{6}});
    int ug = {{7}}, ob = {{8}}, wave = {{9}}, lane = {{10}};
    {cg_decl}
    int nu = umap[0];
    int row0 = (ob * 4 + wave) * 4;
    {zero_loop}
    if (ug >= nu) return;
    int tid = wave * 32 + lane;
    grid_l[tid] = grid_g[tid];
    grid_l[tid + 128] = grid_g[tid + 128];
    __builtin_amdgcn_s_barrier();
    typedef unsigned int _ua2 __attribute__((ext_vector_type(2), aligned(1)));
    typedef unsigned int _ua1 __attribute__((aligned(1)));
    for (int u = ug; u < nu; u += {grid_u}) {{{{
      int base_u = 2 + u * 6;
      int sl = umap[base_u + 0];
      int cnt = umap[base_u + 1];
      long long sl_base = (long long)sl * {stride_u16}LL + {offset_u16}LL;
      if (cnt == 1) {{{{
        {cnt1_body}
      }}}} else {{{{
        {cntm_body}
      }}}}
    }}}}
    0;
  }}}})"""
  call_args = [out.flatten().index(0), xq.flatten().index(0), xd.flatten().index(0), raw.flatten().index(0),
               umap.flatten().index(0), grid.flatten().index(0), lds.index(0), ug, ob, wave, lane]
  end_axes = [ug, ob, wave, lane]
  if cg is not None:
    call_args.append(cg)
    end_axes.insert(2, cg)
  r = UOp.native(code, shape=(), dtype=dtypes.int32, fmt=True).call(*call_args, inline=False)
  return UOp.sink(tok.index(0).store(r).end(*end_axes),
                  arg=KernelInfo(name="iq3_xxs_unique_gemv", opts_to_apply=()))

def iq3_xxs_unique_gemv(pool:Tensor, xq:Tensor, xd:Tensor, slots:Tensor, live:Tensor, out_features:int, in_features:int,
                        stride:int, offset:int, umap:Tensor|None=None, grid_u:int=0, zero_inactive:bool=True,
                        out_buf:Tensor|None=None, split:bool=False) -> Tensor:
  ndev = int(pool.shape[0]) // int(pool.uop.shard_shape[0]) if pool.uop.axis == 0 else 1
  n, x_rows = int(slots.shape[0]), int(xq.uop.max_shard_shape[0])
  if umap is None:
    umap = Tensor.empty(2 + 7 * n, dtype=dtypes.int32, device=slots.device)
    umap = Tensor.custom_kernel(umap, slots.cast(dtypes.int32), live.float(), fxn=functools.partial(_iq3_umap_kernel, n=n))[0]
  gu = grid_u if grid_u > 0 else min(n, 64)
  chunks = ((in_features // 32) + 31) // 32 if split else 1
  out = out_buf if out_buf is not None else Tensor.empty(ndev * n, out_features, chunks, dtype=dtypes.float32,
                                                         device=pool.device, axis=0 if ndev > 1 else None)
  p_u16 = pool if pool.dtype == dtypes.uint16 else pool.bitcast(dtypes.uint16)
  fxn = functools.partial(_iq3_xxs_unique_gemv_kernel, n=n, x_rows=x_rows, out_features=out_features, in_features=in_features,
                          stride_u16=stride // 2, offset_u16=offset // 2, grid_u=gu, chunks=chunks, zero_inactive=zero_inactive)
  ret = Tensor.custom_kernel(out, xq, xd, p_u16, umap, _iq_grid(pool.device, IQ3_XXS), fxn=fxn)[0]
  if out_buf is not None: return ret
  if split: return ret.reshape(ndev, n, out_features, chunks) if ndev > 1 else ret.reshape(n, out_features, chunks)
  return ret.reshape(ndev, n, out_features) if ndev > 1 else ret.reshape(n, out_features)

MULTI_UNIQUE_QUANTS = (Q4_K, Q5_K, Q6_K, IQ3_XXS)

@functools.cache
def _multi_unique_gemv_kernel(out:UOp, xq:UOp, xd:UOp, xs:UOp, umap:UOp, *extra:UOp,
                              n:int, x_rows:int, out_features:int, in_features:int,
                              sets_cfg:tuple[tuple[int, int, int], ...],
                              grid_u:int, chunks:int, zero_inactive:bool) -> UOp:
  S = len(sets_cfg)
  has_grid = any(qt == IQ3_XXS for qt, _, _ in sets_cfg)
  groups, nblks, zoff = in_features // 32, in_features // 256, 2 + n * 6
  span = 2 if (chunks == 1 and groups <= 16 and out_features % 32 == 0) else 1
  n_iters = 1 if (chunks > 1 or span == 2) else (groups + 31) // 32
  ob = UOp.range(out_features // (16 * span), 0, AxisType.GLOBAL)
  cg = UOp.range(chunks, 1, AxisType.GLOBAL) if chunks > 1 else None
  ug = UOp.range(grid_u, 2 if chunks > 1 else 1, AxisType.GLOBAL)
  wave = UOp.range(4, 3 if chunks > 1 else 2, AxisType.LOCAL)
  lane = UOp.range(32, -1, AxisType.WARP)
  lds = UOp.alloc((256,), dtypes.uint32, addrspace=AddrSpace.LOCAL) if has_grid else None
  tok = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  red_offs = (8, 4, 2, 1) if span == 2 else (16, 8, 4, 2, 1)
  wred = "".join(f"val += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, val), {0x1f | (o << 10)})); "
                 for o in red_offs)
  lane0_cond = "(hl == 0)" if span == 2 else "(lane == 0)"
  grp_expr = "hl" if span == 2 else ("cg * 32 + lane" if chunks > 1 else "lane")
  def out_idx(e_expr:str, r_expr:str) -> str:
    return f"(({e_expr}) * {out_features} + ({r_expr})) * {chunks} + cg" if chunks > 1 else f"({e_expr}) * {out_features} + ({r_expr})"
  def _sw(g_expr:str, s_expr:str) -> str:
    return (f"({{{{ unsigned int _l = ((({s_expr}) & 15u) * 0x00204081u) & 0x01010101u; "
            f"(({g_expr}) ^ __builtin_amdgcn_perm(0u, 0u, _l | 0x0c0c0c0cu)) + _l; }}}})")
  def _decode_block(qt:int, raw_name:str) -> str:
    if qt in (Q4_K, Q5_K):
      blk_w = 36 if qt == Q4_K else 44
      if qt == Q4_K:
        w_code = f"""
          const unsigned int *qp = {raw_name} + base + 4 + (sub >> 1) * 8;
          _u4a qv0 = *(const _u4a *)(qp + 0);
          _u4a qv1 = *(const _u4a *)(qp + 4);
          unsigned int sh = (sub & 1) * 4;
          unsigned int w0 = (qv0[0] >> sh) & 0x0f0f0f0fu, w1 = (qv0[1] >> sh) & 0x0f0f0f0fu;
          unsigned int w2 = (qv0[2] >> sh) & 0x0f0f0f0fu, w3 = (qv0[3] >> sh) & 0x0f0f0f0fu;
          unsigned int w4 = (qv1[0] >> sh) & 0x0f0f0f0fu, w5 = (qv1[1] >> sh) & 0x0f0f0f0fu;
          unsigned int w6 = (qv1[2] >> sh) & 0x0f0f0f0fu, w7 = (qv1[3] >> sh) & 0x0f0f0f0fu;
        """
      else:
        w_code = f"""
          const unsigned int *hp = {raw_name} + base + 4;
          const unsigned int *qp = {raw_name} + base + 12 + (sub >> 1) * 8;
          _u4a hv0 = *(const _u4a *)(hp + 0);
          _u4a hv1 = *(const _u4a *)(hp + 4);
          _u4a qv0 = *(const _u4a *)(qp + 0);
          _u4a qv1 = *(const _u4a *)(qp + 4);
          unsigned int sh = (sub & 1) * 4;
          unsigned int w0 = ((qv0[0] >> sh) & 0x0f0f0f0fu) | (((hv0[0] >> sub) & 0x01010101u) << 4);
          unsigned int w1 = ((qv0[1] >> sh) & 0x0f0f0f0fu) | (((hv0[1] >> sub) & 0x01010101u) << 4);
          unsigned int w2 = ((qv0[2] >> sh) & 0x0f0f0f0fu) | (((hv0[2] >> sub) & 0x01010101u) << 4);
          unsigned int w3 = ((qv0[3] >> sh) & 0x0f0f0f0fu) | (((hv0[3] >> sub) & 0x01010101u) << 4);
          unsigned int w4 = ((qv1[0] >> sh) & 0x0f0f0f0fu) | (((hv1[0] >> sub) & 0x01010101u) << 4);
          unsigned int w5 = ((qv1[1] >> sh) & 0x0f0f0f0fu) | (((hv1[1] >> sub) & 0x01010101u) << 4);
          unsigned int w6 = ((qv1[2] >> sh) & 0x0f0f0f0fu) | (((hv1[2] >> sub) & 0x01010101u) << 4);
          unsigned int w7 = ((qv1[3] >> sh) & 0x0f0f0f0fu) | (((hv1[3] >> sub) & 0x01010101u) << 4);
        """
      return f"""
        long long base = sl_base + (long long)(row * {nblks} + blk) * {blk_w}LL;
        _u4a hdr = *(const _u4a *)({raw_name} + base);
        unsigned int hw0 = hdr[0], hw1 = hdr[1], hw2 = hdr[2], hw3 = hdr[3];
        _h2 dd = __builtin_bit_cast(_h2, hw0);
        float d_f = (float)dd[0], dmin_f = (float)dd[1];
        int sb = (sub & 3) * 8;
        unsigned int b1 = (hw1 >> sb) & 255u, b2 = (hw2 >> sb) & 255u, b3 = (hw3 >> sb) & 255u;
        float sc = (float)((sub < 4) ? (b1 & 63u) : ((b3 & 15u) | ((b1 >> 6) << 4)));
        float mn = (float)((sub < 4) ? (b2 & 63u) : ((b3 >> 4) | ((b2 >> 6) << 4)));
        float d_sc = d_f * sc, dmin_mn = dmin_f * mn;
        {w_code}
      """
    if qt == Q6_K:
      return f"""
        long long base = sl_base + (long long)(row * {nblks} + blk) * 105LL;
        const unsigned char *bp = (const unsigned char *)({raw_name} + base);
        float d_f = (float)(*(const _Float16 *)({raw_name} + base + 104));
        float sc0 = (float)(*(const signed char *)(bp + 192 + sub * 2 + 0));
        float sc1 = (float)(*(const signed char *)(bp + 192 + sub * 2 + 1));
        int lo_off = (sub >> 2) * 64 + (sub & 1) * 32;
        int hi_off = 128 + (sub >> 2) * 32;
        unsigned int lo_sh = ((sub & 3) >> 1) * 4, hi_sh = (sub & 3) * 2;
        _ua4 lv0 = *(const _ua4 *)(bp + lo_off);
        _ua4 lv1 = *(const _ua4 *)(bp + lo_off + 16);
        _ua4 hv0 = *(const _ua4 *)(bp + hi_off);
        _ua4 hv1 = *(const _ua4 *)(bp + hi_off + 16);
        unsigned int w0 = ((lv0[0] >> lo_sh) & 0x0f0f0f0fu) | (((hv0[0] >> hi_sh) & 0x03030303u) << 4);
        unsigned int w1 = ((lv0[1] >> lo_sh) & 0x0f0f0f0fu) | (((hv0[1] >> hi_sh) & 0x03030303u) << 4);
        unsigned int w2 = ((lv0[2] >> lo_sh) & 0x0f0f0f0fu) | (((hv0[2] >> hi_sh) & 0x03030303u) << 4);
        unsigned int w3 = ((lv0[3] >> lo_sh) & 0x0f0f0f0fu) | (((hv0[3] >> hi_sh) & 0x03030303u) << 4);
        unsigned int w4 = ((lv1[0] >> lo_sh) & 0x0f0f0f0fu) | (((hv1[0] >> hi_sh) & 0x03030303u) << 4);
        unsigned int w5 = ((lv1[1] >> lo_sh) & 0x0f0f0f0fu) | (((hv1[1] >> hi_sh) & 0x03030303u) << 4);
        unsigned int w6 = ((lv1[2] >> lo_sh) & 0x0f0f0f0fu) | (((hv1[2] >> hi_sh) & 0x03030303u) << 4);
        unsigned int w7 = ((lv1[3] >> lo_sh) & 0x0f0f0f0fu) | (((hv1[3] >> hi_sh) & 0x03030303u) << 4);
      """
    assert qt == IQ3_XXS
    return f"""
      long long base = sl_base + (long long)(row * {nblks} + blk) * 49LL;
      const unsigned char *bp = (const unsigned char *)({raw_name} + base);
      float d_f = (float)(*(const _Float16 *)({raw_name} + base));
      _ua2 qv = *(const _ua2 *)(bp + 2 + sub * 8);
      unsigned int ss = *(const _ua1 *)(bp + 66 + sub * 4);
      float sc_f = d_f * ((float)(ss >> 28) + 0.5f) * 0.5f;
      unsigned int q0 = qv[0], q1 = qv[1];
      unsigned int s0 = (ss & 127u); s0 |= ((unsigned int)(__builtin_popcount(s0) & 1) << 7);
      unsigned int s1 = ((ss >> 7) & 127u); s1 |= ((unsigned int)(__builtin_popcount(s1) & 1) << 7);
      unsigned int s2 = ((ss >> 14) & 127u); s2 |= ((unsigned int)(__builtin_popcount(s2) & 1) << 7);
      unsigned int s3 = ((ss >> 21) & 127u); s3 |= ((unsigned int)(__builtin_popcount(s3) & 1) << 7);
      unsigned int w0 = {_sw("grid_l[q0 & 255u]", "s0")};
      unsigned int w1 = {_sw("grid_l[(q0 >> 8) & 255u]", "s0 >> 4")};
      unsigned int w2 = {_sw("grid_l[(q0 >> 16) & 255u]", "s1")};
      unsigned int w3 = {_sw("grid_l[q0 >> 24]", "s1 >> 4")};
      unsigned int w4 = {_sw("grid_l[q1 & 255u]", "s2")};
      unsigned int w5 = {_sw("grid_l[(q1 >> 8) & 255u]", "s2 >> 4")};
      unsigned int w6 = {_sw("grid_l[(q1 >> 16) & 255u]", "s3")};
      unsigned int w7 = {_sw("grid_l[q1 >> 24]", "s3 >> 4")};
    """
  def _dot_preloaded(qt:int) -> str:
    if qt == Q6_K:
      return """
        int dot0 = 0, dot1 = 0;
        dot0 = __builtin_amdgcn_sudot4(true, (int)w0, true, (int)xw0, dot0, false);
        dot0 = __builtin_amdgcn_sudot4(true, (int)w1, true, (int)xw1, dot0, false);
        dot0 = __builtin_amdgcn_sudot4(true, (int)w2, true, (int)xw2, dot0, false);
        dot0 = __builtin_amdgcn_sudot4(true, (int)w3, true, (int)xw3, dot0, false);
        dot1 = __builtin_amdgcn_sudot4(true, (int)w4, true, (int)xw4, dot1, false);
        dot1 = __builtin_amdgcn_sudot4(true, (int)w5, true, (int)xw5, dot1, false);
        dot1 = __builtin_amdgcn_sudot4(true, (int)w6, true, (int)xw6, dot1, false);
        dot1 = __builtin_amdgcn_sudot4(true, (int)w7, true, (int)xw7, dot1, false);
        val = (((float)dot0 - 32.0f * xs0) * sc0 + ((float)dot1 - 32.0f * xs1) * sc1) * d_f * xdf;
      """
    tail = "val = ((float)dot * d_sc - (xs0 + xs1) * dmin_mn) * xdf;" if qt in (Q4_K, Q5_K) else "val = (float)dot * sc_f * xdf;"
    return f"""
      int dot = 0;
      dot = __builtin_amdgcn_sudot4(true, (int)w0, true, (int)xw0, dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w1, true, (int)xw1, dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w2, true, (int)xw2, dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w3, true, (int)xw3, dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w4, true, (int)xw4, dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w5, true, (int)xw5, dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w6, true, (int)xw6, dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w7, true, (int)xw7, dot, false);
      {tail}
    """
  def _dot_mem(qt:int, xt_var:str, acc_var:str) -> str:
    if qt == Q6_K:
      return f"""{{{{
        const unsigned int *xp = xq + ({xt_var} * {groups} + group) * 8;
        int dot0 = 0, dot1 = 0;
        dot0 = __builtin_amdgcn_sudot4(true, (int)w0, true, (int)xp[0], dot0, false);
        dot0 = __builtin_amdgcn_sudot4(true, (int)w1, true, (int)xp[1], dot0, false);
        dot0 = __builtin_amdgcn_sudot4(true, (int)w2, true, (int)xp[2], dot0, false);
        dot0 = __builtin_amdgcn_sudot4(true, (int)w3, true, (int)xp[3], dot0, false);
        dot1 = __builtin_amdgcn_sudot4(true, (int)w4, true, (int)xp[4], dot1, false);
        dot1 = __builtin_amdgcn_sudot4(true, (int)w5, true, (int)xp[5], dot1, false);
        dot1 = __builtin_amdgcn_sudot4(true, (int)w6, true, (int)xp[6], dot1, false);
        dot1 = __builtin_amdgcn_sudot4(true, (int)w7, true, (int)xp[7], dot1, false);
        float t0 = ((float)dot0 - 32.0f * xs[({xt_var} * {groups} + group) * 2 + 0]) * sc0;
        float t1 = ((float)dot1 - 32.0f * xs[({xt_var} * {groups} + group) * 2 + 1]) * sc1;
        {acc_var} += (t0 + t1) * d_f * xd[{xt_var} * {groups} + group];
      }}}}"""
    if qt in (Q4_K, Q5_K):
      acc_expr = (f"float xsm = xs[({xt_var} * {groups} + group) * 2 + 0] + xs[({xt_var} * {groups} + group) * 2 + 1]; "
                  f"{acc_var} += ((float)dot * d_sc - xsm * dmin_mn) * xd[{xt_var} * {groups} + group];")
    else:
      acc_expr = f"{acc_var} += (float)dot * sc_f * xd[{xt_var} * {groups} + group];"
    return f"""{{{{
      const unsigned int *xp = xq + ({xt_var} * {groups} + group) * 8;
      int dot = 0;
      dot = __builtin_amdgcn_sudot4(true, (int)w0, true, (int)xp[0], dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w1, true, (int)xp[1], dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w2, true, (int)xp[2], dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w3, true, (int)xp[3], dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w4, true, (int)xp[4], dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w5, true, (int)xp[5], dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w6, true, (int)xp[6], dot, false);
      dot = __builtin_amdgcn_sudot4(true, (int)w7, true, (int)xp[7], dot, false);
      {acc_expr}
    }}}}"""
  def _set_body(ci:int, qt:int, stride_el:int, offset_el:int) -> str:
    raw_name = f"raw_{ci}"
    need_xs = qt in (Q4_K, Q5_K, Q6_K)
    if n_iters == 1:
      xs_decl = "float xs0 = 0.0f, xs1 = 0.0f;" if need_xs else ""
      xs_load = (f"xs0 = xs[(xt0 * {groups} + group) * 2 + 0]; xs1 = xs[(xt0 * {groups} + group) * 2 + 1];"
                 if need_xs else "")
      cnt1 = f"""
        int e0 = umap[base_u + 2];
        int xt0 = e0 % {x_rows};
        int group = {grp_expr};
        int g_ok = (group < {groups});
        unsigned int xw0 = 0u, xw1 = 0u, xw2 = 0u, xw3 = 0u, xw4 = 0u, xw5 = 0u, xw6 = 0u, xw7 = 0u;
        float xdf = 0.0f;
        {xs_decl}
        if (g_ok) {{{{
          const unsigned int *xp = xq + (xt0 * {groups} + group) * 8;
          xw0 = xp[0]; xw1 = xp[1]; xw2 = xp[2]; xw3 = xp[3];
          xw4 = xp[4]; xw5 = xp[5]; xw6 = xp[6]; xw7 = xp[7];
          xdf = xd[xt0 * {groups} + group];
          {xs_load}
        }}}}
        int blk = group >> 3, sub = group & 7;
        float vals[4];
        #pragma unroll
        for (int o = 0; o < 4; o++) {{{{
          float val = 0.0f;
          int row = row0 + o;
          if (g_ok) {{{{
            {_decode_block(qt, raw_name)}
            {_dot_preloaded(qt)}
          }}}}
          vals[o] = val;
        }}}}
        #pragma unroll
        for (int o = 0; o < 4; o++) {{{{
          float val = vals[o];
          {wred}
          if {lane0_cond} out[{out_idx("e0", "row0 + o")}] = val;
        }}}}
      """
      cntm = f"""
        int e0 = umap[base_u + 2], e1 = umap[base_u + 3];
        int e2 = (cnt > 2) ? umap[base_u + 4] : 0;
        int e3 = (cnt > 3) ? umap[base_u + 5] : 0;
        int xt0 = e0 % {x_rows}, xt1 = e1 % {x_rows}, xt2 = e2 % {x_rows}, xt3 = e3 % {x_rows};
        int group = {grp_expr};
        int g_ok = (group < {groups});
        int blk = group >> 3, sub = group & 7;
        float a0[4], a1[4], a2[4], a3[4];
        #pragma unroll
        for (int o = 0; o < 4; o++) {{{{
          float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
          int row = row0 + o;
          if (g_ok) {{{{
            {_decode_block(qt, raw_name)}
            {_dot_mem(qt, "xt0", "v0")}
            {_dot_mem(qt, "xt1", "v1")}
            if (cnt > 2) {_dot_mem(qt, "xt2", "v2")}
            if (cnt > 3) {_dot_mem(qt, "xt3", "v3")}
          }}}}
          a0[o] = v0; a1[o] = v1; a2[o] = v2; a3[o] = v3;
        }}}}
        #pragma unroll
        for (int o = 0; o < 4; o++) {{{{
          int row = row0 + o;
          float val;
          val = a0[o]; {wred} if {lane0_cond} out[{out_idx("e0", "row")}] = val;
          val = a1[o]; {wred} if {lane0_cond} out[{out_idx("e1", "row")}] = val;
          if (cnt > 2) {{{{ val = a2[o]; {wred} if {lane0_cond} out[{out_idx("e2", "row")}] = val; }}}}
          if (cnt > 3) {{{{ val = a3[o]; {wred} if {lane0_cond} out[{out_idx("e3", "row")}] = val; }}}}
        }}}}
      """
    else:
      cnt1 = f"""
        int e0 = umap[base_u + 2];
        int xt0 = e0 % {x_rows};
        for (int o = 0; o < 4; o++) {{{{
          float val = 0.0f;
          int row = row0 + o;
          for (int it = 0; it < {n_iters}; it++) {{{{
            int group = it * 32 + lane;
            if (group < {groups}) {{{{
              int blk = group >> 3, sub = group & 7;
              {_decode_block(qt, raw_name)}
              {_dot_mem(qt, "xt0", "val")}
            }}}}
          }}}}
          {wred}
          if {lane0_cond} out[{out_idx("e0", "row")}] = val;
        }}}}
      """
      cntm = f"""
        int e0 = umap[base_u + 2], e1 = umap[base_u + 3];
        int e2 = (cnt > 2) ? umap[base_u + 4] : 0;
        int e3 = (cnt > 3) ? umap[base_u + 5] : 0;
        int xt0 = e0 % {x_rows}, xt1 = e1 % {x_rows}, xt2 = e2 % {x_rows}, xt3 = e3 % {x_rows};
        for (int o = 0; o < 4; o++) {{{{
          float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
          int row = row0 + o;
          for (int it = 0; it < {n_iters}; it++) {{{{
            int group = it * 32 + lane;
            if (group < {groups}) {{{{
              int blk = group >> 3, sub = group & 7;
              {_decode_block(qt, raw_name)}
              {_dot_mem(qt, "xt0", "a0")}
              {_dot_mem(qt, "xt1", "a1")}
              if (cnt > 2) {_dot_mem(qt, "xt2", "a2")}
              if (cnt > 3) {_dot_mem(qt, "xt3", "a3")}
            }}}}
          }}}}
          float val;
          val = a0; {wred} if {lane0_cond} out[{out_idx("e0", "row")}] = val;
          val = a1; {wred} if {lane0_cond} out[{out_idx("e1", "row")}] = val;
          if (cnt > 2) {{{{ val = a2; {wred} if {lane0_cond} out[{out_idx("e2", "row")}] = val; }}}}
          if (cnt > 3) {{{{ val = a3; {wred} if {lane0_cond} out[{out_idx("e3", "row")}] = val; }}}}
        }}}}
      """
    return f"""
      long long sl_base = (long long)sl * {stride_el}LL + {offset_el}LL;
      if (cnt == 1) {{{{
        {cnt1}
      }}}} else {{{{
        {cntm}
      }}}}
    """
  zero_loop = (f"""
    int nz = umap[1];
    if {lane0_cond} {{{{
      for (int zi = ug; zi < nz; zi += {grid_u}) {{{{
        int ze = umap[{zoff} + zi];
        out[{out_idx("ze", "row0 + 0")}] = 0.0f;
        out[{out_idx("ze", "row0 + 1")}] = 0.0f;
        out[{out_idx("ze", "row0 + 2")}] = 0.0f;
        out[{out_idx("ze", "row0 + 3")}] = 0.0f;
      }}}}
    }}}}
  """ if zero_inactive else "")
  raw_decls = []
  idx = 5
  for ci, (qt, _, _) in enumerate(sets_cfg):
    ctype = "const unsigned short *" if qt in HALFWORD_QUANTS else "const unsigned int *"
    raw_decls.append(f"{ctype}raw_{ci} = ({ctype})({{{idx}}});")
    idx += 1
  if has_grid:
    grid_decls = f"const unsigned int *grid_g = (const unsigned int *)({{{idx}}}); unsigned int *grid_l = (unsigned int *)({{{idx + 1}}});"
    grid_load = """
      int tid = wave * 32 + lane;
      grid_l[tid] = grid_g[tid];
      grid_l[tid + 128] = grid_g[tid + 128];
      __builtin_amdgcn_s_barrier();
    """
    idx += 2
  else:
    grid_decls, grid_load = "", ""
  ug_i, ob_i, wave_i, lane_i = idx, idx + 1, idx + 2, idx + 3
  cg_decl = f"int cg = {{{idx + 4}}};" if chunks > 1 else "int cg = 0;"
  row_decl = "int half = lane >> 4, hl = lane & 15; int row0 = (ob * 4 + wave) * 8 + half * 4;" if span == 2 else "int row0 = (ob * 4 + wave) * 4;"
  if S == 1:
    dispatch_body = _set_body(0, *sets_cfg[0])
  else:
    dispatch_body = f"""
      if (ci == 0) {{{{
        {_set_body(0, *sets_cfg[0])}
      }}}} else {{{{
        {_set_body(1, *sets_cfg[1])}
      }}}}
    """
  code = f"""({{{{
    float *out = (float *)({{0}});
    const unsigned int *xq = (const unsigned int *)({{1}});
    const float *xd = (const float *)({{2}});
    const float *xs = (const float *)({{3}});
    const int *umap = (const int *)({{4}});
    {" ".join(raw_decls)}
    {grid_decls}
    int ug = {{{ug_i}}}, ob = {{{ob_i}}}, wave = {{{wave_i}}}, lane = {{{lane_i}}};
    {cg_decl}
    int nu = umap[0];
    {row_decl}
    {zero_loop}
    if (ug >= nu) return;
    {grid_load}
    typedef unsigned int _u4a __attribute__((ext_vector_type(4), aligned(4)));
    typedef unsigned int _ua4 __attribute__((ext_vector_type(4), aligned(1)));
    typedef unsigned int _ua2 __attribute__((ext_vector_type(2), aligned(1)));
    typedef unsigned int _ua1 __attribute__((aligned(1)));
    typedef _Float16 _h2 __attribute__((ext_vector_type(2)));
    for (int u = ug; u < nu; u += {grid_u}) {{{{
      int base_u = 2 + u * 6;
      int sl_pack = umap[base_u + 0];
      int ci = sl_pack >> 24;
      int sl = sl_pack & 0xffffff;
      int cnt = umap[base_u + 1];
      {dispatch_body}
    }}}}
    0;
  }}}})"""
  call_args = [out.flatten().index(0), xq.flatten().index(0), xd.flatten().index(0), xs.flatten().index(0), umap.flatten().index(0)]
  call_args += [e.flatten().index(0) for e in extra[:S]]
  if has_grid:
    assert lds is not None
    call_args += [extra[S].flatten().index(0), lds.index(0)]
  call_args += [ug, ob, wave, lane]
  end_axes = [ob, ug, wave, lane]
  if cg is not None:
    call_args.append(cg)
    end_axes.insert(1, cg)
  r = UOp.native(code, shape=(), dtype=dtypes.int32, fmt=True).call(*call_args, inline=False)
  name = "multi_unique_" + "_".join(QUANT_NAMES[qt] for qt, _, _ in sets_cfg)
  return UOp.sink(tok.index(0).store(r).end(*end_axes), arg=KernelInfo(name=name, opts_to_apply=()))

def multi_unique_gemv(sets:list[tuple[Tensor, Tensor, int, int, int, Tensor|None]], xq:Tensor, xd:Tensor, xs:Tensor,
                      out_features:int, in_features:int, umap:Tensor, grid_u:int=0, zero_inactive:bool=True,
                      out_buf:Tensor|None=None, split:bool=False) -> Tensor:
  pool0, slots0 = sets[0][:2]
  ndev = int(pool0.shape[0]) // int(pool0.uop.shard_shape[0]) if pool0.uop.axis == 0 else 1
  n, x_rows = int(slots0.shape[0]), int(xq.uop.max_shard_shape[0])
  gu = grid_u if grid_u > 0 else min(n, 64)
  chunks = ((in_features // 32) + 31) // 32 if split else 1
  out = out_buf if out_buf is not None else Tensor.empty(ndev * n, out_features, chunks, dtype=dtypes.float32,
                                                         device=pool0.device, axis=0 if ndev > 1 else None)
  raws:list[Tensor] = []
  sets_cfg:list[tuple[int, int, int]] = []
  for p_s, _, qt_s, st_s, off_s, _ in sets:
    dt_s = dtypes.uint16 if qt_s in HALFWORD_QUANTS else dtypes.uint32
    raws.append(p_s if p_s.dtype == dt_s else p_s.bitcast(dt_s))
    sets_cfg.append((qt_s, st_s // dt_s.itemsize, off_s // dt_s.itemsize))
  has_grid = any(qt == IQ3_XXS for qt, _, _ in sets_cfg)
  extra = raws + ([_iq_grid(pool0.device, IQ3_XXS)] if has_grid else [])
  fxn = functools.partial(_multi_unique_gemv_kernel, n=n, x_rows=x_rows, out_features=out_features, in_features=in_features,
                          sets_cfg=tuple(sets_cfg), grid_u=gu, chunks=chunks, zero_inactive=zero_inactive)
  ret = Tensor.custom_kernel(out, xq, xd, xs, umap, *extra, fxn=fxn)[0]
  if out_buf is not None: return ret
  if split: return ret.reshape(ndev, n, out_features, chunks) if ndev > 1 else ret.reshape(n, out_features, chunks)
  return ret.reshape(ndev, n, out_features) if ndev > 1 else ret.reshape(n, out_features)

def copies_linear(sets:list[tuple[Tensor, Tensor, int, int, int, Tensor|None]], x:Tensor, out_features:int, in_features:int,
                  act:Callable|None=None, split:bool=False, weighted:bool=False, rows:int=1, per:int=1, gated:bool=True,
                  umap:Tensor|None=None, grid_u:int=0, zero_inactive:bool=True, out_buf:Tensor|None=None) -> Tensor:
  xrows = int(x.uop.max_shard_shape[-3]) if act is not None else prod(x.uop.max_shard_shape) // in_features
  if (not weighted and per == 1 and umap is not None and 1 <= len(sets) <= 2 and not _is_cdna(x.device)
      and not (len(sets) == 1 and sets[0][2] == IQ3_XXS)
      and all(s[2] in MULTI_UNIQUE_QUANTS and s[5] is not None for s in sets)
      and 1 <= int(sets[0][1].shape[0]) <= 128 and out_features % 16 == 0 and in_features % 256 == 0):
    live_all = sets[0][5] if len(sets) == 1 else functools.reduce(operator.add, [cast(Tensor, s[5]) for s in sets])
    xq, xd, xs = q8_quantize(x, xrows, in_features, act, gated=gated, live=live_all)
    return multi_unique_gemv(sets, xq, xd, xs, out_features, in_features, umap=umap, grid_u=grid_u,
                             zero_inactive=zero_inactive if not split else False,
                             out_buf=out_buf if not split else None, split=split)
  sets = sorted(sets, key=lambda s: s[2] not in GRID_QUANTS)
  pool, slots = sets[0][:2]
  words = [dtypes.uint8 if ggml_type in BYTE_QUANTS else dtypes.uint16 if ggml_type in HALFWORD_QUANTS else dtypes.uint32
           for _, _, ggml_type, _, _, _ in sets]
  for (_, _, ggml_type, stride, offset, _), word in zip(sets, words):
    assert stride % word.itemsize == 0 and offset % word.itemsize == 0, f"{QUANT_NAMES[ggml_type]} slots must be {word.itemsize} byte aligned"
  ndev = int(pool.shape[0]) // int(pool.uop.shard_shape[0])
  if not weighted and per == 1 and len(sets) == 1 and sets[0][2] == IQ3_XXS and sets[0][5] is not None and not _is_cdna(x.device) \
      and 1 <= int(slots.shape[0]) <= 128 and out_features % 16 == 0 and in_features % 256 == 0:
    p_s, sl_s, _, st_s, off_s, lv_s = sets[0]
    assert lv_s is not None
    xq, xd, _ = q8_quantize(x, xrows, in_features, act, gated=gated, live=lv_s)
    return iq3_xxs_unique_gemv(p_s, xq, xd, sl_s, lv_s, out_features, in_features, st_s, off_s,
                               umap=umap, grid_u=grid_u, zero_inactive=zero_inactive if not split else False,
                               out_buf=out_buf if not split else None, split=split)
  is_dual_mi = len(sets) == 2 and {s[2] for s in sets} == {MXFP4, IQ2_XS}
  if not weighted and per == 1 and 1 < int(slots.shape[0]) <= (128 if is_dual_mi else 64) and out_features % 16 == 0 and not _is_cdna(x.device) \
      and all(s[2] in (MXFP4, IQ2_XS) and s[5] is not None for s in sets) and (in_features % 256 == 0 or all(s[2] == MXFP4 for s in sets)):
    xq, xd, _ = q8_quantize(x, xrows, in_features, act, gated=gated)
    mpu = min(xrows, 16) if act is None else min(int(slots.shape[0]), 16)
    if is_dual_mi:
      s0 = next(s for s in sets if s[2] == MXFP4)
      s1 = next(s for s in sets if s[2] == IQ2_XS)
      assert s0[5] is not None and s1[5] is not None
      p0 = s0[0] if s0[0].dtype == dtypes.uint8 else s0[0].bitcast(dtypes.uint8)
      p1 = s1[0] if s1[0].dtype == dtypes.uint16 else s1[0].bitcast(dtypes.uint16)
      ret = dual_mxfp4_iq2_xs_unique_gemv(p0, p1, xq, xd, s0[1].cast(dtypes.int32), s0[5].float(),
                                          s1[1].cast(dtypes.int32), s1[5].float(),
                                          out_features, in_features, s0[3], s0[4], s1[3], s1[4], mpu)
      if ret is not None: return ret if split else ret[..., 0] if ret.shape[-1] == 1 else ret.sum(-1)
    outs = []
    for p_s, sl_s, qt_s, st_s, off_s, lv_s in sets:
      assert lv_s is not None
      fn_u, dt_u = (mxfp4_unique_gemv, dtypes.uint8) if qt_s == MXFP4 else (iq2_xs_unique_gemv, dtypes.uint16)
      p_u = p_s if p_s.dtype == dt_u else p_s.bitcast(dt_u)
      r = fn_u(p_u, xq, xd, sl_s.cast(dtypes.int32), lv_s.float(), out_features, in_features, st_s, off_s, mpu)
      if r is None: break
      outs.append(r)
    if len(outs) == len(sets):
      ret = outs[0] if len(outs) == 1 else functools.reduce(operator.add, outs)
      return ret if split else ret[..., 0] if ret.shape[-1] == 1 else ret.sum(-1)
  n, groups = slots.shape[0]*per if not weighted else rows, in_features//32 * (1 if not weighted else slots.shape[0]*per//rows)
  out = Tensor.empty(ndev*n, out_features, (groups+31)//32, dtype=dtypes.float32, device=pool.device, axis=0 if ndev > 1 else None)
  fxn = functools.partial(_expert_decode_kernel, out_features=out_features, in_features=in_features, cdna=_is_cdna(x.device), weighted=weighted,
                          sets=tuple((ggml_type, stride//word.itemsize, offset//word.itemsize) for (_, _, ggml_type, stride, offset, _), word
                                     in zip(sets, words)), per=per, live=not weighted and sets[0][5] is not None)
  srcs = [src for (pool, slots, ggml_type, _, _, live), word in zip(sets, words)
          for src in (pool if pool.dtype == word else pool.bitcast(word), slots.cast(dtypes.int32), *([] if live is None else [live]),
                      *([_iq_grid(x.device, ggml_type)] if ggml_type in GRID_QUANTS else []))]
  ret = Tensor.custom_kernel(out, *q8_quantize(x, xrows, in_features, act, gated=gated), *srcs, fxn=fxn)[0]
  ret = ret if split else ret[..., 0] if ret.shape[-1] == 1 else ret.sum(-1)
  return ret.reshape(ndev, n, *ret.shape[1:]) if ndev > 1 else ret

def _wmma_scale(raw:UOp, base:UOp, subgroup:UOp, half:int, ggml_type:int) -> tuple[UOp, int, UOp]:
  def byte(offset): return _load_byte(raw, base, offset)
  zero, minimum = 0, UOp.const(0, dtypes.float)
  if ggml_type in (Q4_K, Q5_K):
    d, dmin, sc, mn = _q5_scales(raw, base, subgroup)
    scale, minimum = d*sc, dmin*mn
  elif ggml_type == Q2_K:
    sc = byte(subgroup*2+half)
    scale, minimum = _half(raw[base+40])*(sc & 15).float(), _half(raw[base+41])*(sc >> 4).float()
  elif ggml_type == Q3_K:
    j = subgroup*2+half
    sc = ((byte(96+j%8) >> ((j//8)*4)) & 15) | (((byte(104+j%4) >> ((j//4)*2)) & 3) << 4)
    scale, zero = _half(raw[base+54])*(sc.cast(dtypes.int32)-32).float(), 4
  elif ggml_type == Q6_K:
    scale, zero = _half(raw[base+104])*byte(192+subgroup*2+half).cast(dtypes.uint8).bitcast(dtypes.int8).float(), 32
  elif ggml_type == Q5_0: scale, zero = _half(raw[base]), 16
  elif ggml_type == MXFP4: scale, zero = _mxfp4_scale(byte(subgroup*17)), 12
  else:
    scale = _half(raw[base])
    if ggml_type in (IQ2_XS, IQ2_S):
      sc = byte((66 if ggml_type == IQ2_XS else 74)+subgroup)
      scale *= (((sc >> (half*4)) & 15).float()+0.5)*0.25
    elif ggml_type == IQ3_S: scale *= (1+2*((byte(106+subgroup//2) >> ((subgroup%2)*4)) & 15)).float()
    elif ggml_type == IQ3_XXS: scale *= ((_load_u32(raw, base, 66+subgroup*4) >> 28).float()+0.5)*0.5
  return scale, zero, minimum

def _iq3_signs(device:str|tuple[str, ...]|None, dtype:DType=dtypes.half) -> Tensor:
  n, bits = 4 // dtype.itemsize, dtype.itemsize*8
  def mask(signs:int, half:int, part:int) -> int:
    signs |= (bin(signs).count("1") & 1) << 7
    return sum(1 << (bits*(b + 1) - 1) for b in range(n) if signs >> (4*half + n*part + b) & 1)
  return Tensor.const(tuple(mask(i, h, p) for i in range(128) for h in range(2) for p in range(dtype.itemsize)), dtypes.uint32).to(device, force=True)

def _iq3_grid(device:str|tuple[str, ...]|None, dtype:DType=dtypes.half) -> Tensor:
  from tinygrad.runtime.autogen import ggml_common as ggml
  n, fp8 = 4 // dtype.itemsize, dtype in dtypes.fp8s
  def value(b:float) -> int: return float_to_fp8(b, dtype) if fp8 else struct.unpack("<H", struct.pack("<e", b))[0]
  return Tensor.const(tuple(sum(value(((v >> 8*(n*p + b)) & 255)*(2*sc + 1)/8 if fp8 else (v >> 8*(n*p + b)) & 255) << (dtype.itemsize*8*b)
                                for b in range(n)) for sc in range(16 if fp8 else 1) for v in ggml.iq3xxs_grid for p in range(dtype.itemsize)),
                      dtypes.uint32).to(device, force=True)

_F16_PAIR = UOp.native("({{ typedef _Float16 h2 __attribute__((ext_vector_type(2))); __builtin_bit_cast(unsigned, "
  "(__builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, {0}, {4})) - __builtin_bit_cast(h2, {1})) * __builtin_bit_cast(h2, {2}) + "
  "__builtin_bit_cast(h2, {3})); }})", dtype=dtypes.uint32, fmt=True)
_F16_SIGNED = UOp.native("({{ typedef _Float16 h2 __attribute__((ext_vector_type(2))); __builtin_bit_cast(unsigned, "
  "__builtin_bit_cast(h2, (unsigned)({0})) * __builtin_bit_cast(h2, (unsigned)({1}))) ^ {2}; }})", dtype=dtypes.uint32, fmt=True)
TILE_QUANTS = (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ3_XXS, MXFP4)

@functools.cache
def _expert_wmma_kernel(out:UOp, raw:UOp, x:UOp, tiles:UOp, *extra:UOp, out_features:int, in_features:int, ggml_type:int, stride:int,
                        offset:int, act:Callable|None, tile:int, gather:bool, skip:bool, gated:bool=True) -> UOp:
  rows_src, tables = extra[:gather + skip], extra[gather + skip:]
  xrow, live = rows_src[0] if gather else None, rows_src[-1] if skip else None
  waves, type_words, fp8 = 8, QUANT_SIZES[ggml_type]//raw.dtype.itemsize, x.dtype in dtypes.fp8s
  output_words = in_features * type_words // GGML_BLOCK_SIZE
  token_block, output_block = UOp.range(out.shape[0]//tile, 0, AxisType.GLOBAL), UOp.range(out_features//(32*waves), 1, AxisType.GLOBAL)
  lane, wave = UOp.range(32, -1, axis_type=AxisType.WARP), UOp.range(waves, 3, axis_type=AxisType.LOCAL)
  ph, col, tid = lane//16, lane%16, wave*32 + lane
  def output(o:int|UOp, w:UOp, c:UOp|int) -> UOp:
    return (output_block*waves + w)*16 + c + o*(out_features//2) if act is not None and gated else (output_block*waves + w)*32 + o*16 + c
  outputs = tuple(output(o, wave, col) for o in range(2))
  def local(table:UOp) -> UOp:
    lds, n = UOp.alloc((int(table.numel()),), dtypes.uint32, addrspace=AddrSpace.LOCAL), int(table.numel())//256
    return lds.after(*(lds[tid*n + i].store(table[tid*n + i]) for i in range(n)))
  if tables: grid, signs = (local(t) for t in tables)
  slot = tiles[token_block].cast(dtypes.int32)
  steps = next(n for n in (2, 1) if (in_features // Q8_GROUP_SIZE) % n == 0)
  blk, sib = UOp.range((slot >= 0).where(in_features//GGML_BLOCK_SIZE, 0), 4, AxisType.LOOP), UOp.range(8//steps, 20, AxisType.LOOP)
  step = blk*(8//steps) + sib
  def row(o:int, c:UOp|int) -> UOp: return slot.maximum(0).cast(dtypes.int64)*stride + offset + output(o, wave, c)*output_words + blk*type_words
  if (small:=tile == 16 and waves*32*QUANT_SIZES[ggml_type] <= 32768):
    src = UOp.alloc((waves*32*type_words,), raw.dtype, addrspace=AddrSpace.LOCAL)
    src = src.after(UOp.group(*(src[((o*waves + wave)*16 + c)*type_words + w].store(raw[row(o, c) + w]) for o in range(2) for c in range(16)
                                for w in ((lane + i*32).minimum(type_words - 1) for i in range(-(-type_words//32))))).barrier())
    bases = [((o*waves + wave)*16 + col)*type_words for o in range(2)]
  else: src, bases = raw, [row(o, col) for o in range(2)]
  def xr(r:UOp) -> UOp: return r if xrow is None else xrow[r].cast(dtypes.int32).maximum(0).cast(dtypes.weakint)
  lds = UOp.alloc((2*steps*tile*20,), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  # (the staged x is only built when it's read: a direct kernel's x may be fp8, whose pairs aren't a word)
  if not (direct:=small or bool(tables)):
    staged = [lds[(((step % 2)*steps + k)*tile + r//16)*20 + r%16].store(_amd_load(x[xr(token_block*tile + r//16), ((step*steps + k)*16 + r%16)*2], 2)
                                                                       .bitcast(dtypes.uint32))
              for k in range(steps) for r in (tid + i*waves*32 for i in range(tile*16 // (waves*32)))]
  lds = src if direct else lds.after(UOp.group(*staged).barrier())
  def halves(w:UOp) -> list[UOp]: return [(w >> (16*i)).cast(dtypes.uint16).bitcast(dtypes.half) for i in range(2)]
  def pair(v:UOp) -> UOp: return v.cast(dtypes.half).bitcast(dtypes.uint16).cast(dtypes.uint32) * 0x10001
  def afrags(buf:UOp, k:int, t:int) -> list[UOp]:
    if direct:
      r, i0 = xr(token_block*tile + t*16 + col), (step*steps + k)*32
      return [UOp.stack(*(x.after(buf)[r, i0 + h*16 + 8*ph + j] for j in range(8))) for h in range(2)]
    return [UOp.stack(*(v for w in range(4) for v in halves(buf[(((step % 2)*steps + k)*tile + t*16 + col)*20 + h*8 + 4*ph + w].load())))
            for h in range(2)]
  accs = [[UOp.alloc((8,), dtypes.float32, addrspace=AddrSpace.REG) for _ in range(tile//16)] for _ in outputs]
  accs = [[acc.after(acc.store(acc.const_like(0))) for acc in row] for row in accs]
  sums = [[acc.after(acc.store(acc.const_like(0))) for acc in row] for row in
          [[UOp.alloc((8,), dtypes.float32, addrspace=AddrSpace.REG) for _ in range(tile//16)] for _ in outputs]] if fp8 else accs
  bfrags:list[list[list[UOp]]] = []
  for k in range(steps):
    sub = sib*steps + k
    bfrags.append([])
    for o, base in enumerate(bases):
      bfrags[k].append([])
      mx_pv = _ld_ua(src[base + sub * 17 + 1 + ph * 8], 2) if ggml_type == MXFP4 else None
      for h in range(2):
        scale, zero, minimum = _wmma_scale(src, base, sub, h, ggml_type)
        scale = scale.cast(dtypes.half)
        zero2, bias2 = UOp.const((0x6400 + zero) * 0x10001, dtypes.uint32), pair(-minimum)
        def word(i:UOp, half:int, mx_pv=mx_pv) -> list[UOp]:
          if tables and fp8:
            sw = _load_u32(src, base, 66+sub*4)
            return [grid[(sw >> 28)*256 + _load_byte(src, base, 2+sub*8+i)].load() ^ signs[((sw >> (7*(i//2))) & 127)*2 + half].load()]
          if tables:
            q, bits = _load_byte(src, base, 2+sub*8+i)*2, ((_load_u32(src, base, 66+sub*4) >> (7*(i//2))) & 127)*4 + half*2
            return [v for p in range(2) for v in halves(_F16_SIGNED.call(grid[q + p].load(), pair(scale), signs[bits + p].load()))]
          q = (_mxfp4_bytes(mx_pv[half], 4*h, bias=True) if mx_pv is not None
               else _quant_word(src, base, sub, i, ggml_type, None))
          return [v for sel in (0x04010400, 0x04030402) for v in halves(_F16_PAIR.call(q, zero2, pair(scale), bias2, UOp.const(sel, dtypes.uint32)))]
        bfrag = UOp.stack(*(v for j in range(2) for v in word(h*4 + 2*ph + j, j)))
        bfrags[k][o].append(bfrag.bitcast(x.dtype) if fp8 else bfrag)
  updates = []
  for t in range(tile//16):
    on = sib if live is None else UOp.range((live[token_block*tile + t*16] >= 0).where(1, 0).after(lds), 5 + t, AxisType.LOOP)
    vals = [sums[o][t].after(on) for o in range(len(outputs))]
    for k in range(steps):
      for o in range(len(outputs)):
        for afrag, bfrag in zip(afrags(lds if live is None else lds.after(on), k, t), bfrags[k][o]):
          vals[o] = UOp.wmma(afrag, bfrag, vals[o], WMMA_ARG[0], 32)
    stored = UOp.group(*(sums[o][t].store(v) for o, v in enumerate(vals)))
    updates.append(stored if live is None else stored.end(on))
  update = UOp.group(*updates).end(sib)
  if fp8:
    added = [accs[o][t].store(accs[o][t].after(update) + sums[o][t].after(update)*_half(src[base])*2) for o, base in enumerate(bases)
             for t in range(tile//16)]
    update = UOp.group(*(sums[o][t].after(*added).store(sums[o][t].const_like(0)) for o in range(len(outputs)) for t in range(tile//16)))
  update = update.end(blk)
  def value(o:int, t:int, j:int) -> UOp: return accs[o][t].after(update)[j].load()
  rows = [[(token_block*tile + t*16 + ph*8 + j).valid(slot >= 0) for j in range(8)] for t in range(tile//16)]
  if act is not None and gated:
    stores = [out[r, outputs[0]].store(act(value(0, t, j), value(1, t, j)).cast(out.dtype)) for t, rs in enumerate(rows) for j, r in enumerate(rs)]
  elif act is not None:
    stores = [out[r, output].store(act(value(o, t, j)).cast(out.dtype)) for o, output in enumerate(outputs) for t, rs in enumerate(rows)
              for j, r in enumerate(rs)]
  else:
    stores = [out[r, output].store(value(o, t, j).cast(out.dtype)) for o, output in enumerate(outputs) for t, rs in enumerate(rows)
              for j, r in enumerate(rs)]
  weights = cast(int, out.shape[0]) * out_features * in_features
  estimates = Estimates(2*weights, weights*QUANT_SIZES[ggml_type]//GGML_BLOCK_SIZE, weights*QUANT_SIZES[ggml_type]//GGML_BLOCK_SIZE)
  return UOp.group(*stores).end(token_block, output_block, lane, wave).sink(
    arg=KernelInfo(name=f"expert_{QUANT_NAMES[ggml_type]}_{'fp8' if fp8 else 'f16'}_wmma", opts_to_apply=(), estimates=estimates))

def tiles_dtype(device:str|tuple[str, ...]|None, ggml_types:Sequence[int]) -> DType:
  return dtypes.fp8e4m3 if amd_custom_kernels_supported(device) and _is_rdna4(device) and set(ggml_types) <= {IQ3_XXS} else dtypes.half

def expert_tiles(pool:Tensor, tiles:Tensor, x:Tensor, out_features:int, in_features:int, ggml_type:int, stride:int, offset:int=0,
                 xrow:Tensor|None=None, act:Callable|None=None, out:Tensor|None=None, tile:int=64, live:Tensor|None=None,
                 dtype:DType=dtypes.half, gated:bool=True, act_scale:float|None=None) -> Tensor:
  ndev, n = int(pool.shape[0]) // int(pool.uop.shard_shape[0]), tile * tiles.shape[0]
  if out is None:
    out = Tensor.empty(ndev*n, out_features // (1 if act is None or not gated else 2), dtype=dtypes.half, device=pool.device,
                       axis=0 if ndev > 1 else None)
  if (not gated and ggml_type == MXFP4 and tile == 64 and live is not None and _is_rdna4(pool.device) and
      out_features % 128 == 0 and in_features % 128 == 0 and stride % 4 == 0 and offset % 4 == 0 and
      (act is None or act_scale is not None)):
    res = expert_mxfp4_fp8(pool, x.reshape(-1, in_features), tiles, xrow if xrow is not None else live, out,
                           out_features, in_features, stride, offset, xrow is not None, 0.0 if act is None else float(act_scale or 0.0))
    if res is not None: return res
  word = dtypes.uint8 if ggml_type in BYTE_QUANTS else dtypes.uint16 if ggml_type in HALFWORD_QUANTS else dtypes.uint32
  assert stride % word.itemsize == 0 and offset % word.itemsize == 0, f"{QUANT_NAMES[ggml_type]} slots must be {word.itemsize} byte aligned"
  assert dtype == dtypes.half or ggml_type == IQ3_XXS, f"{dtype} tiles of {QUANT_NAMES[ggml_type]}"
  fxn = functools.partial(_expert_wmma_kernel, out_features=out_features, in_features=in_features, ggml_type=ggml_type,
                          stride=stride//word.itemsize, offset=offset//word.itemsize, act=act, tile=tile, gather=xrow is not None,
                          skip=live is not None, gated=gated)
  tables = (_iq3_grid(x.device, dtype), _iq3_signs(x.device, dtype)) if ggml_type == IQ3_XXS else ()
  srcs = (pool.bitcast(word), x.reshape(-1, in_features).cast(dtype).contiguous(), tiles.cast(dtypes.int32),
          *(t.cast(dtypes.int32) for t in (xrow, live) if t is not None), *tables)
  ret = Tensor.custom_kernel(out, *srcs, fxn=fxn)[0]
  return ret.reshape(ndev, n, -1) if ndev > 1 else ret

@functools.cache
def _route_topk_kernel(sel:UOp, w:UOp, logits:UOp, bias:UOp, k:int, live:UOp|int) -> UOp:
  T, E = cast(tuple[int, int], logits.shape)
  token, lane = UOp.range(T, 0, AxisType.GLOBAL), UOp.range(32, -1, AxisType.WARP)
  def sigmoid(e:UOp) -> UOp: return _sys("(1.0f / (1.0f + __builtin_expf(-{0})))", dtypes.float, logits[token, e].load())
  experts = [lane + 32*i for i in range(E // 32)]
  keys, picks, total = [sigmoid(e) + bias[e].load() for e in experts], [], UOp.const(0.0, dtypes.float)
  bad = functools.reduce(UOp.__or__, [_sys("__builtin_isnan({0})", dtypes.bool, key) for key in keys])
  valid = warp_reduce(bad.cast(dtypes.float), maximum=True, full_wave=True).eq(0)
  for _ in range(k):
    top = warp_reduce(functools.reduce(UOp.maximum, keys), maximum=True, full_wave=True)
    lowest = functools.reduce(UOp.minimum, [key.eq(top).where(e, E) for key, e in zip(keys, experts)]).cast(dtypes.float)
    e = (-warp_reduce(-lowest, maximum=True, full_wave=True)).cast(dtypes.int32).cast(dtypes.weakint)
    keys = [x.eq(e).where(-math.inf, key) for key, x in zip(keys, experts)]
    valid = valid & (e < E)
    picks.append((e, sigmoid(e.minimum(E - 1))))
    total = total + picks[-1][1]
  ok, stores = (token < live) & valid & (total > 0), []
  for r, (e, sg) in enumerate(picks):
    at = UOp.const(r, dtypes.weakint).valid(lane.eq(0))
    stores += [sel[token, at].store(ok.where(e.cast(dtypes.int32), -1)), w[token, at].store(ok.where(sg / total, 0.0))]
  return UOp.group(*stores).end(token, lane).sink(arg=KernelInfo(name="route_topk", opts_to_apply=()))

ROUTE_G, ROUTE_T = 64, 256
def _route_grid(N:int) -> tuple[int, int]:
  G = min(ROUTE_G, (N + ROUTE_T - 1) // ROUTE_T)
  return G, (N + G*ROUTE_T - 1) // (G*ROUTE_T)

@functools.cache
def _route_init_kernel(counts:UOp, entries:UOp, tiles:UOp) -> UOp:
  i = UOp.range(max(int(prod(b.shape)) for b in (counts, entries, tiles)), 0, AxisType.GLOBAL)
  return UOp.group(*(b[i.valid(i < int(prod(b.shape)))].store(UOp.const(v, dtypes.int32)) for b, v in ((counts, 0), (entries, -1), (tiles, -1)))) \
    .end(i).sink(arg=KernelInfo(name="route_init", opts_to_apply=()))

def _wave_scan(x:UOp, lane:UOp) -> UOp:
  for d in (1, 2, 4, 8, 16):
    other = _sys("__builtin_amdgcn_ds_bpermute({1}, {0})", dtypes.int32, x, ((lane - d).maximum(0)*4).cast(dtypes.int32))
    x = x + (lane >= d).where(other, UOp.const(0, dtypes.int32))
  return x

@functools.cache
def _route_count_kernel(rank:UOp, counts:UOp, sel:UOp, experts:int) -> UOp:
  N, per = int(prod(rank.shape)), (experts + ROUTE_T - 1) // ROUTE_T
  G, Q = _route_grid(N)
  wg, t = UOp.range(G, 0, AxisType.GLOBAL), UOp.range(ROUTE_T, 1, AxisType.LOCAL)
  hist = UOp.alloc((per*ROUTE_T,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  hist = hist.after(UOp.group(*(hist[t*per + m].store(UOp.const(0, dtypes.int32)) for m in range(per))).barrier())
  items = [(i, (e:=sel.reshape(-1)[i.minimum(N-1)].load()).maximum(0).cast(dtypes.weakint), (i < N) & (e >= 0))
           for i in ((wg*Q + q)*ROUTE_T + t for q in range(Q))]
  locs = [_sys("__hip_atomic_fetch_add({0}, {1}, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP)", dtypes.int32, hist[e], ok.cast(dtypes.int32))
          for i, e, ok in items]
  hist = hist.after(UOp.group(*locs).barrier())
  base = UOp.alloc((per*ROUTE_T,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  base = base.after(UOp.group(*(base[t*per + m].store(_sys("__hip_atomic_fetch_add({0}, {1}, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)",
    dtypes.int32, counts[(t*per + m).minimum(experts-1)], (t*per + m < experts).where(hist[t*per + m].load(), 0))) for m in range(per))).barrier())
  stores = [rank.reshape(-1)[i.valid(i < N)].store(base[e].load() + loc) for (i, e, _), loc in zip(items, locs)]
  return UOp.group(*stores).end(wg, t).sink(arg=KernelInfo(name="route_count", opts_to_apply=()))

@functools.cache
def _route_place_kernel(pos:UOp, entries:UOp, tiles:UOp, rank:UOp, counts:UOp, sel:UOp, experts:int, tile:int) -> UOp:
  N, per = int(prod(pos.shape)), (experts + ROUTE_T - 1) // ROUTE_T
  G, Q = _route_grid(N)
  wg, wave, lane = UOp.range(G, 0, AxisType.GLOBAL), UOp.range(ROUTE_T // 32, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
  t, zero = wave*32 + lane, UOp.const(0, dtypes.int32)
  pads = [(t*per + m < experts).where((counts[(t*per + m).minimum(experts-1)].load() + (tile-1)) // tile * tile, zero) for m in range(per)]
  total = functools.reduce(UOp.__add__, pads, zero)
  incl = _wave_scan(total, lane)
  sums = UOp.alloc((ROUTE_T // 32,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  sums = sums.after(sums[wave.valid(lane.eq(31))].store(incl).barrier())
  before = functools.reduce(UOp.__add__, [(v < wave).where(sums[v].load(), zero) for v in range(ROUTE_T // 32)], zero) + incl - total
  firsts = [before + functools.reduce(UOp.__add__, pads[:m], zero) for m in range(per)]
  first = UOp.alloc((per*ROUTE_T,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  first = first.after(UOp.group(*(first[t*per + m].store(f) for m, f in enumerate(firsts))).barrier())
  stores = []
  for i in ((wg*Q + q)*ROUTE_T + t for q in range(Q)):
    e = sel.reshape(-1)[i.minimum(N-1)].load()
    p = first[e.maximum(0).cast(dtypes.weakint)].load() + rank.reshape(-1)[i.minimum(N-1)].load()
    stores += [pos.reshape(-1)[i.valid(i < N)].store((e >= 0).where(p, -1)),
               entries[p.cast(dtypes.weakint).valid((i < N) & (e >= 0))].store(i.cast(dtypes.int32))]
  for m, f in enumerate(firsts):
    nt = UOp.range(((t*per + m < experts) & wg.eq(0)).where(pads[m] // tile, 0), 2 + m, AxisType.LOOP)
    stores.append(tiles[(f // tile + nt).cast(dtypes.weakint)].store((t*per + m).cast(dtypes.int32)).end(nt))
  return UOp.group(*stores).end(wg, wave, lane).sink(arg=KernelInfo(name="route_place", opts_to_apply=()))

def _moe_route_tensors(logits:Tensor, bias:Tensor, k:int, tile:int, live:UOp|None) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
  T, E = cast(tuple[int, int], logits.shape)
  N, R = T*k, round_up(T*k + (tile-1)*E, tile)
  sig = logits.float().sigmoid()
  keys = sig + bias.float()
  sel = keys.topk(k)[1]
  weights = sig.gather(-1, sel)
  total = weights.sum(-1, keepdim=True)
  w = weights / total
  valid = (total > 0) & ~keys.isnan().any(-1, keepdim=True)
  ok = ((Tensor.arange(T).reshape(T, 1) < (T if live is None else Tensor(live))) & valid).expand(T, k).reshape(N)
  onehot = ok.unsqueeze(-1) & (sel.reshape(N, 1) == Tensor.arange(E).reshape(1, E))
  counts = onehot.sum(0, dtype=dtypes.int32)
  padded = (counts + tile - 1) // tile * tile
  first = padded.cumsum() - padded
  pos = ok.where((onehot.where(first.reshape(1, E) + onehot.cast(dtypes.int32).cumsum(0) - 1, 0)).sum(-1), -1).cast(dtypes.int32)
  entries = Tensor.full((R + 1,), -1, dtype=dtypes.int32, device=logits.device).contiguous()
  entries = entries.scatter(0, ok.where(pos, R), Tensor.arange(N, dtype=dtypes.int32).to(logits.device))[:R]
  start = Tensor.arange(R // tile).reshape(-1, 1) * tile
  tiles = ((first.reshape(1, E) <= start) & (start < (first + padded).reshape(1, E))).where(Tensor.arange(E).reshape(1, E) + 1, 0).sum(-1) - 1
  return ok.reshape(T, k).where(w, 0.0), pos, entries, tiles.cast(dtypes.int32), counts

def moe_counts(logits:Tensor, bias:Tensor, k:int, live:UOp) -> Tensor:
  T, E = cast(tuple[int, int], logits.shape)
  if amd_custom_kernels_supported(logits.device) and E % 32 == 0:
    sel, _ = _moe_topk(logits, bias, k, live)
  else:
    sig = logits.float().sigmoid()
    keys = sig + bias.float()
    sel = keys.topk(k)[1]
    valid = (Tensor.arange(T) < Tensor(live)) & (sig.gather(-1, sel).sum(-1) > 0) & ~keys.isnan().any(-1)
    sel = valid.unsqueeze(-1).where(sel, -1)
  return (sel.reshape(-1, 1) == Tensor.arange(E)).sum(0, dtype=dtypes.int32)

def _moe_topk(logits:Tensor, bias:Tensor, k:int, live:UOp|None) -> tuple[Tensor, Tensor]:
  T = logits.shape[0]
  sel, w = Tensor.empty(T, k, dtype=dtypes.int32, device=logits.device), Tensor.empty(T, k, dtype=dtypes.float32, device=logits.device)
  sel, w = Tensor.custom_kernel(sel, w, _carry(logits.float().contiguous(), *([] if live is None else [live])), bias.float().contiguous(),
                                fxn=functools.partial(_route_topk_kernel, k=k, live=T if live is None else _unbind(live)))[:2]
  return sel, w

def moe_route(logits:Tensor, bias:Tensor, k:int, tile:int=64, live:UOp|None=None) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
  T, E = cast(tuple[int, int], logits.shape)
  N, R = T*k, round_up(T*k + (tile-1)*E, tile)
  if not amd_custom_kernels_supported(logits.device) or E % 32: return _moe_route_tensors(logits, bias, k, tile, live)
  sel, w = _moe_topk(logits, bias, k, live)
  counts, entries, tiles = Tensor.custom_kernel(*(Tensor.empty(n, dtype=dtypes.int32, device=logits.device) for n in (E, R, R // tile)),
                                                fxn=_route_init_kernel)
  rank = Tensor.empty(N, dtype=dtypes.int32, device=logits.device)
  rank, counts = Tensor.custom_kernel(rank, counts, sel, fxn=functools.partial(_route_count_kernel, experts=E))[:2]
  pos = Tensor.empty(N, dtype=dtypes.int32, device=logits.device)
  pos, entries, tiles = Tensor.custom_kernel(pos, entries, tiles, rank, counts, sel,
                                             fxn=functools.partial(_route_place_kernel, experts=E, tile=tile))[:3]
  return w, pos, entries, tiles, counts
