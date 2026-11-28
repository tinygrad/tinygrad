"""End-to-end LLM kernel benchmark & correctness suite for slopkernels on AMD GPUs (e.g. 7900XTX, 9060XT, 9070XT)."""
from __future__ import annotations

import argparse, functools, json, math, os, pathlib, re, statistics, sys, time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

if str(root := pathlib.Path(__file__).resolve().parent.parent) not in sys.path: sys.path.insert(0, str(root))

from tinygrad import Context, Device, Tensor, UOp, dtypes
from tinygrad.codegen import to_program, to_program_cache, to_program_config, to_program_context, to_program_key
from tinygrad.codegen.compile import compile_cache, compile_linear
from tinygrad.device import DEV, HCQ_RUNTIME_DEV, Buffer
from tinygrad.dtype import AddrSpace, DType
from tinygrad.engine.realize import ExecContext, link_linear, pm_exec
from tinygrad.engine.worker import _WorkerContext, _init_worker
from tinygrad.helpers import ALL2ALL, PARALLEL, ceildiv, colored, prod, unwrap
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.renderer import Renderer
from tinygrad.runtime.support.hcq2 import hcq_compile
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, ParamArg
from tinygrad.uop.uir import parse_uir

import slopkernels
from slopkernels.src.amd import _amd_load

_QUANT_META: dict[str, tuple[int, int, DType, str]] = {
  "Q8_0": (8, 272, dtypes.uint16, "q8_0"), "Q6_K": (14, 210, dtypes.uint16, "q6"), "Q5_K": (13, 176, dtypes.uint32, "q5_k"),
  "Q4_K": (12, 144, dtypes.uint32, "q4_k"), "Q3_K": (11, 110, dtypes.uint16, "q3_k"), "Q2_K": (10, 84, dtypes.uint16, "q2_k"),
  "IQ4_XS": (23, 136, dtypes.uint32, "iq4_xs"), "IQ4_NL": (20, 144, dtypes.uint16, "iq4_nl"), "IQ3_S": (21, 110, dtypes.uint16, "iq3_s"),
  "IQ3_XXS": (18, 98, dtypes.uint16, "iq3_xxs"), "IQ2_S": (22, 82, dtypes.uint16, "iq2_s"), "IQ2_XS": (17, 74, dtypes.uint16, "iq2_xs"),
  "IQ2_XXS": (16, 66, dtypes.uint16, "iq2_xxs"), "IQ1_S": (19, 50, dtypes.uint16, "iq1_s"), "MXFP4": (39, 136, dtypes.uint8, "mxfp4"),
  "NVFP4": (40, 144, dtypes.uint32, "nvfp4"),
}
_ALL_QUANTS: tuple[str, ...] = tuple(_QUANT_META)
_OTF_FP8_QUANTS: tuple[str, ...] = ("Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q3_K", "Q2_K", "IQ4_XS", "IQ3_S", "IQ3_XXS", "IQ2_S", "MXFP4")
_NON_OTF_QUANTS: tuple[str, ...] = ("IQ4_NL", "IQ2_XS", "IQ2_XXS", "IQ1_S", "NVFP4")
_QUANT_UNIT: dict[int, tuple[int, int]] = {8: (32, 34), 20: (32, 18), 39: (32, 17), 40: (64, 36)}
_AMD_PEAKS: dict[tuple[tuple[int, ...], int], tuple[str, float, float]] = {
  ((11, 0, 0), 96): ("RX 7900 XTX", 960.0, 122.9), ((11, 0, 0), 84): ("RX 7900 XT", 800.0, 103.0),
  ((11, 0, 0), 80): ("RX 7900 GRE", 576.0, 92.0), ((11, 0, 1), 60): ("RX 7800 XT", 624.0, 74.6),
  ((11, 0, 1), 54): ("RX 7700 XT", 432.0, 70.3), ((11, 0, 2), 32): ("RX 7600", 288.0, 43.5),
  ((12, 0, 1), 64): ("RX 9070 XT", 640.0, 195.0), ((12, 0, 1), 56): ("RX 9070", 640.0, 144.4),
  ((12, 0, 0), 32): ("RX 9060 XT", 320.0, 103.0),
  ((9, 4, 2), 304): ("MI300X", 5300.0, 1307.4), ((9, 5, 0), 256): ("MI350X", 8000.0, 2309.6),
}

@dataclass(frozen=True)
class BenchResult:
  name: str
  median_us: float
  min_us: float
  gb_s: float
  bw_pct: float
  tflops: float
  tflops_pct: float

@dataclass(frozen=True)
class KernelSpec:
  kname: str
  out_shape: tuple[int, ...]
  arg_specs: tuple[tuple[tuple[int, ...], DType] | int, ...]
  kw: tuple[tuple[str, int | float], ...]

VerifyFn = Callable[[Tensor], None]
SetupFn = Callable[[], tuple[Callable[[], Tensor], VerifyFn]]
FastSetupFn = Callable[[], tuple[tuple[Tensor | UOp, ...], VerifyFn]]

_SPECIALIZED_CACHE: dict[tuple[str, tuple[tuple[str, int | float], ...]], UOp] = {}
_PRECOMPILED_HCQ: dict[tuple[str, KernelSpec], tuple[UOp, tuple[int, ...]]] = {}
_WORKER_UIRS: dict[str, UOp] = {}

def _arch_info(dev:str) -> tuple[tuple[int, ...], bool]:
  raw = getattr(Device[dev], "target", None)
  target = tuple(int(x) for x in raw) if isinstance(raw, tuple) else (11, 0, 0)
  return target, target[0] == 9

def _peak_specs(dev:str) -> tuple[str, int, float, float]:
  d, target = Device[dev], _arch_info(dev)[0]
  cus = int(getattr(d, "cu_cnt", 0)) * int(getattr(d, "xccs", 1))
  spec = _AMD_PEAKS.get((target, cus)) or next((v for (t, _), v in _AMD_PEAKS.items() if t == target),
                                               (f"gfx{target[0]}{target[1]:x}{target[2]:x}", 0.0, 0.0))
  return spec[0], cus, spec[1], spec[2]

def _packed_words(rows:int, cols:int, qname:str) -> tuple[int, int, DType, str]:
  qtype, blk_bytes, w_dt, kname = _QUANT_META[qname]
  return qtype, (rows * cols * blk_bytes // 256) // w_dt.itemsize, w_dt, kname

def _nonuniform(shape:tuple[int, ...], dtype:DType, dev:str, scale:float=0.5, freq:float=0.017, phase:float=0.3) -> Tensor:
  t = (((Tensor.arange(prod(shape)) % 4093).cast(dtypes.float32) + Tensor.zeros(1, dtype=dtypes.float32, device=dev)) * freq + phase).sin() * scale
  return t.cast(dtype).reshape(shape).contiguous().realize()

@functools.cache
def _nonuniform_lut(dtype:DType, scale:float, freq:float, phase:float) -> tuple[np.ndarray, np.ndarray]:
  idx = np.arange(4093, dtype=np.float32)
  vals = (np.sin(idx * np.float32(freq) + np.float32(phase)) * np.float32(scale)).astype(np.float32)
  if dtype == dtypes.float16: vals = vals.astype(np.float16).astype(np.float32)
  elif dtype == dtypes.bfloat16:
    u = vals.view(np.uint32)
    vals = ((u + np.uint32(0x7fff) + ((u >> 16) & np.uint32(1))) & np.uint32(0xffff0000)).view(np.float32)
  return vals, np.concatenate([vals, vals])

def _eval_nonuniform_np(start:int, count:int, dtype:DType, scale:float=0.5, freq:float=0.017, phase:float=0.3) -> np.ndarray:
  lut, lut2 = _nonuniform_lut(dtype, scale, freq, phase)
  s0 = start % 4093
  if count <= 4093: return lut2[s0:s0 + count]
  reps = (s0 + count + 4092) // 4093
  return np.tile(lut, reps)[s0:s0 + count]

@functools.cache
def _make_tile_np(qname:str, seed:int=7) -> np.ndarray:
  qtype, blk_bytes, _, _ = _QUANT_META[qname]
  unit_elems, unit_bytes = _QUANT_UNIT.get(qtype, (256, blk_bytes))
  n_units = 509 if unit_elems < 256 else 127  # prime so rows & experts never alias
  rng = np.random.default_rng(seed + qtype)
  # Full [0, 256) payload exercises negative weights/scales, high nibbles/grid bits, and IQ1_S +/-0.125 delta.
  blocks = rng.integers(0, 256, size=(n_units, unit_bytes), dtype=np.uint8)
  if qtype == 39:  # MXFP4: e<2 subnormals, e<116 RDNA3 small branch, and >+5 exponent jumps for RDNA4 wRef rescale
    hi = ((np.arange(n_units) // 4) % 2) == 1
    exps = np.where(hi, rng.integers(122, 128, size=(n_units,), dtype=np.uint8),
                    rng.integers(110, 116, size=(n_units,), dtype=np.uint8))
    exps[1], exps[2] = 0, 1
    blocks[:, 0] = exps
    return blocks.reshape(-1)
  if qtype == 40:  # NVFP4: normal UE4M3 + subnormal (exp=0) + 0x7f (-> 0.0)
    sc = rng.integers(0x10, 0x30, size=(n_units, 4), dtype=np.uint8)
    sc[::17, 0] = rng.integers(0, 8, size=((n_units + 16) // 17,), dtype=np.uint8)
    sc[5::29, 1] = 0x7f
    blocks[:, :4] = sc
    return blocks.reshape(-1)
  # All other GGUF quants: sanitize only fp16 d / dmin header bytes, with 16x scale jumps between adjacent slabs
  # so RDNA4 OTF FP8 online wRef rescaling (tsc_need > old_r, 8x margin) fires on both bk=128 and bk=64.
  d_off, dmin_off, base_d, signed_d = {
    8: (0, None, 0.004, True), 10: (80, 82, 0.004, False), 11: (108, None, 0.002, True), 12: (0, 2, 0.002, False),
    13: (0, 2, 0.001, False), 14: (208, None, 0.001, True), 16: (0, None, 0.004, True), 17: (0, None, 0.004, True),
    18: (0, None, 0.004, True), 19: (0, None, 0.004, True), 20: (0, None, 0.002, True), 21: (0, None, 0.002, True),
    22: (0, None, 0.004, True), 23: (0, None, 0.001, True),
  }[qtype]
  hi_mask = (((np.arange(n_units) // 4) % 2) == 1) if unit_elems < 256 else ((np.arange(n_units) % 2) == 1)
  def _make_d(scale:float, allow_neg:bool) -> np.ndarray:
    mags = np.where(hi_mask, rng.uniform(scale * 12.0, scale * 20.0, size=(n_units,)),
                    rng.uniform(scale, scale * 1.5, size=(n_units,))).astype(np.float32)
    if allow_neg: mags *= rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n_units,))
    return mags.astype(np.float16).view(np.uint8).reshape(n_units, 2)
  blocks[:, d_off:d_off + 2] = _make_d(base_d, signed_d)
  if dmin_off is not None: blocks[:, dmin_off:dmin_off + 2] = _make_d(base_d * 0.5, False)
  return blocks.reshape(-1)

def _make_packed(rows:int, cols:int, qname:str, dev:str, seed:int=7) -> tuple[Tensor, Tensor]:
  qtype, blk_bytes, _, _ = _QUANT_META[qname]
  row_bytes = cols * blk_bytes // 256
  tile_rows = math.gcd(16, rows) if rows % 16 else min(16, rows)
  rng = np.random.default_rng(seed + qtype)
  if qtype == 39:
    blocks = rng.integers(0, 256, size=(tile_rows, cols // 32, 17), dtype=np.uint8)
    blocks[:, :, 0] = rng.integers(0x7b, 0x80, size=(tile_rows, cols // 32), dtype=np.uint8)
    tile_np = blocks.reshape(tile_rows, row_bytes)
  elif qtype == 40:
    blocks = rng.integers(0, 256, size=(tile_rows, cols // 64, 36), dtype=np.uint8)
    blocks[:, :, :4] = rng.integers(0x18, 0x20, size=(tile_rows, cols // 64, 4), dtype=np.uint8)
    tile_np = blocks.reshape(tile_rows, row_bytes)
  else: tile_np = rng.integers(0x20, 0x38, size=(tile_rows, row_bytes), dtype=np.uint8)
  tile_u8 = Tensor(tile_np, device=dev).realize()
  reps = rows // tile_rows
  packed = tile_u8.flatten() if reps == 1 else tile_u8.reshape(1, tile_rows, row_bytes).expand(reps, tile_rows, row_bytes).reshape(-1)
  return packed.contiguous().realize(), tile_u8

def _dequant_rows_np(tile_np:np.ndarray, qtype:int, start_byte:int, n_rows:int, row_bytes:int, cols:int) -> np.ndarray:
  n_bytes = n_rows * row_bytes
  idx = (start_byte + np.arange(n_bytes, dtype=np.int64)) % tile_np.size
  raw = tile_np[idx]
  try:
    from gguf import GGMLQuantizationType, dequantize
    return dequantize(raw, GGMLQuantizationType(qtype)).astype(np.float32, copy=False).reshape(n_rows, cols)
  except ImportError:
    return ggml_data_to_tensor(Tensor(raw, device="CPU"), n_rows * cols, qtype).reshape(n_rows, cols).numpy()

def _check_col_slices(n:int, cr:int=4) -> list[tuple[int, int]]:
  """Return head, middle (wave_n/tn/block_n > 0), and tail (end-of-N mask) column slices to verify."""
  if n <= cr * 2: return [(0, n)]
  mid = min(n - cr, max(cr, (n // 2) + (16 if n >= 256 else 0)))
  starts = list(dict.fromkeys([0, mid, n - cr]))
  return [(s, min(cr, n - s)) for s in starts]

def _assert_close(got:np.ndarray, ref:np.ndarray, rtol:float, atol:float) -> None:
  np.testing.assert_allclose(got, ref, rtol=rtol, atol=max(atol, rtol * float(np.max(np.abs(ref))) if ref.size else atol))

def _buf(t:Tensor) -> Buffer:
  b = t.uop.buffer
  assert isinstance(b, Buffer)
  return b

class _BenchWorkspace:
  """Reusable GPU scratch workspace: 1 compiled uint8 tiler + pooled nonuniform buffers -> zero setup compiles."""
  MAX_TILE_SRC = 65536
  def __init__(self, dev:str):
    self.dev = Device.canonicalize(dev)
    self._pools: dict[tuple[DType, float, float, float], Tensor] = {}
    self._packed_buf: Tensor | None = None
    self._packed_cap: int = 0
    self._packed_state: tuple[str, int] | None = None
    self._packed_filled: int = 0
    self._tiler_cap: int = 0
    self._tiler_linked: Any = None
    self._tiler_src: Tensor | None = None
    self._tiler_vars: tuple[UOp, UOp, UOp] | None = None
    self._src_cache: dict[tuple[str, int], Tensor] = {}
    self._out_pool: Tensor | None = None
    self._out_cap: int = 0

  def out_tensor(self, shape:tuple[int, ...]) -> Tensor:
    need = prod(shape)
    if self._out_pool is None or self._out_cap < need:
      self._out_cap = max(need, 8 * 1024 * 1024)
      self._out_pool = Tensor.empty(self._out_cap, dtype=dtypes.float32, device=self.dev).realize()
    view_buf = _buf(self._out_pool).view(need * 4, 0).ensure_allocated()
    return Tensor(UOp.from_buffer(view_buf, dtypes.float32, self.dev)).reshape(shape)

  def _ensure_tiler(self, need_bytes:int) -> None:
    if need_bytes <= self._packed_cap and self._tiler_linked is not None: return
    cap = max(need_bytes, 64 * 1024 * 1024)
    self._packed_buf = Tensor.empty(cap, dtype=dtypes.uint8, device=self.dev).realize()
    self._packed_cap, self._packed_state, self._packed_filled = cap, None, 0
    def _pv(slot:int, name:str, hi:int) -> UOp:
      return UOp.variable(name, 1, hi).replace(arg=ParamArg(slot, dtypes.weakint, (1, hi), name, AddrSpace.ALU, None))
    p_dst, p_src = UOp.param(0, dtypes.uint8, (cap,)), UOp.param(1, dtypes.uint8, (self.MAX_TILE_SRC,))
    v_nb, v_sl, v_wg = _pv(2, "n_bytes", cap), _pv(3, "src_len", self.MAX_TILE_SRC), _pv(4, "n_wg", (cap + 255) // 256)
    g, l = UOp.range(v_wg, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
    idx = g * 256 + l
    ok = idx < v_nb
    kern = p_dst[idx.valid(ok)].store(p_src[(idx % v_sl).valid(ok)].load()).end(l, g).sink(
      arg=KernelInfo(name="bench_tile_u8", opts_to_apply=()))
    self._tiler_src = Tensor.empty(self.MAX_TILE_SRC, dtype=dtypes.uint8, device=self.dev).realize()
    b_nb, b_sl, b_wg = UOp.variable("n_bytes", 1, cap), UOp.variable("src_len", 1, self.MAX_TILE_SRC), UOp.variable("n_wg", 1, (cap + 255) // 256)
    t_out = Tensor(self._packed_buf.uop.after(kern.call(self._packed_buf.uop, self._tiler_src.uop, b_nb, b_sl, b_wg)))
    linear, externs = t_out.linear_with_externs()
    self._tiler_linked = link_linear(compile_linear(linear, beam=0, profile=False, cache=True), list(externs))
    self._tiler_vars, self._tiler_cap = (b_nb, b_sl, b_wg), cap

  def packed(self, n_bytes:int, qname:str, seed:int=7) -> tuple[Tensor, np.ndarray]:
    tile_np = _make_tile_np(qname, seed)
    self._ensure_tiler(n_bytes)
    assert self._packed_buf is not None and self._tiler_src is not None and self._tiler_linked is not None
    if self._packed_state != (qname, seed) or self._packed_filled < n_bytes:
      if (src_t := self._src_cache.get((qname, seed))) is None:
        src_t = Tensor(np.pad(tile_np, (0, self.MAX_TILE_SRC - tile_np.size)), device=self.dev).realize()
        self._src_cache[(qname, seed)] = src_t
      _buf(self._tiler_src).copy_from(_buf(src_t))
      ctx = ExecContext({"n_bytes": n_bytes, "src_len": int(tile_np.size), "n_wg": (n_bytes + 255) // 256},
                        update_stats=False, wait=True, cache=True)
      for raw in self._tiler_linked.src: pm_exec.rewrite(raw.without_after, ctx)
      self._packed_state, self._packed_filled = (qname, seed), n_bytes
    return Tensor(UOp.from_buffer(_buf(self._packed_buf).view(n_bytes, 0), dtypes.uint8, self.dev)), tile_np

  def nonuniform(self, shape:tuple[int, ...], dtype:DType, scale:float=0.5, freq:float=0.017, phase:float=0.3) -> Tensor:
    need, key = prod(shape), (dtype, scale, freq, phase)
    pool = self._pools.get(key)
    if pool is None or pool.numel() < need:
      sz = max(need, 4 * 1024 * 1024 if dtype.itemsize <= 2 else 2 * 1024 * 1024)
      pool = _nonuniform((sz,), dtype, self.dev, scale=scale, freq=freq, phase=phase)
      self._pools[key] = pool
    return Tensor(UOp.from_buffer(_buf(pool).view(need * dtype.itemsize, 0), dtype, self.dev)).reshape(shape)

def _make_cache_flusher(flush_mb:int, dev:str) -> Callable[[], None]:
  if flush_mb <= 0: return lambda: None
  n_f32 = flush_mb * 1024 * 1024 // 4
  # Incompressible data so GPU memory compression (DCC) cannot bypass VRAM; temporal vector loads evict L2/L3.
  src = ((((Tensor.arange(n_f32, dtype=dtypes.uint32) + Tensor.zeros(1, dtype=dtypes.uint32, device=dev))
           * 2654435761) >> 24).cast(dtypes.float32) * 0.001).contiguous().realize()
  n_wg, threads = 1024, 256
  dst = Tensor.empty(n_wg * threads, dtype=dtypes.float32, device=dev).realize()
  p_dst, p_src = UOp.param(0, dtypes.float32, (n_wg * threads,)), UOp.param(1, dtypes.float32, (n_f32,))
  g, l = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(threads, 1, AxisType.LOCAL)
  tid, n_v4, stride = g * threads + l, n_f32 // 4, n_wg * threads
  it = UOp.range((n_v4 + stride - 1) // stride, 2)
  acc = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  acc = acc.after(acc[0].store(UOp.const(0.0, dtypes.float32)))
  idx = tid + it * stride
  v4 = _amd_load(p_src[idx.minimum(n_v4 - 1) * 4], 4, stream=False)
  upd = acc[0].store(acc.after(it)[0].load() + (idx < n_v4).where(v4[0] + v4[1] + v4[2] + v4[3], 0.0)).end(it)
  kern = p_dst[tid].store(acc.after(upd)[0].load()).end(l, g).sink(arg=KernelInfo(name="bench_flush_l2", opts_to_apply=()))
  Device[dev].synchronize()
  linear, externs = Tensor(dst.uop.after(kern.call(dst.uop, src.uop))).linear_with_externs()
  linked = link_linear(compile_linear(linear, beam=0, profile=False, cache=True), list(externs))
  ctx, keep = ExecContext({}, update_stats=False, wait=True, cache=True), (src, dst, linked)
  def _flush() -> None:
    _ = keep
    for raw in linked.src: pm_exec.rewrite(raw.without_after, ctx)
  _flush()
  return _flush

def _time_spec(spec:KernelSpec, raw_args:tuple[Tensor | UOp, ...], verify:VerifyFn|None, warmup:int, iters:int,
               flush_fn:Callable[[], None], ws:_BenchWorkspace, dev:str) -> tuple[float, float]:
  Device[dev].synchronize()
  if (pre := _PRECOMPILED_HCQ.get((dev, spec))) is not None:
    hcq_lin, ext_slots = pre
    out = ws.out_tensor(spec.out_shape)
    externs: list[UOp] = []
    for s in ext_slots:
      if s == 0: externs.append(out.uop.base)
      else:
        a = raw_args[s - 1]
        externs.append(a.uop.base if isinstance(a, Tensor) else a.base)
    linked = link_linear(hcq_lin, externs)
  else:
    out = _krun(spec.kname, spec.out_shape, dev, *raw_args, axis=None, **dict(spec.kw))
    linear, exts = out.linear_with_externs()
    linked = link_linear(compile_linear(linear, beam=0, profile=True, cache=True), list(exts))
  ctx = ExecContext({}, update_stats=False, wait=True, cache=True)
  def _run_once() -> float:
    return sum(sum(map(unwrap, pm_exec.rewrite(c, ctx)[c.arg.hcq is not None:])) for raw in linked.src for c in (raw.without_after,))
  _run_once()
  if verify is not None: verify(out)
  elif not math.isfinite(first := float(out.flatten()[:1].float().item())): raise RuntimeError(f"non-finite benchmark output: {first}")
  for _ in range(max(0, warmup - 1)): _run_once()
  times_us = []
  for _ in range(iters):
    flush_fn()
    times_us.append(_run_once() * 1e6)
  return statistics.median(times_us), min(times_us)

def _bind_alloc_device(k:UOp, dev:str|tuple[str, ...]) -> UOp:
  if k.op is Ops.SINK and k.arg is None:
    return k.substitute({b: b.replace(src=b.src[:1] + UOp.device_range_src(dev), arg=replace(b.arg, device=dev))
                         for b in k.toposort() if b.op is Ops.ALLOC and b.arg.device is None})
  return k

def _krun(name:str, shp:tuple[int, ...], dev:str|tuple[str, ...], *args:Tensor|UOp, axis:int|None=None, **kw:int|float) -> Tensor:
  kw_key = tuple(sorted(kw.items()))
  if (k := _SPECIALIZED_CACHE.get((name, kw_key))) is None:
    k = unwrap(slopkernels.get(name)).specialize(**kw)
    _SPECIALIZED_CACHE[(name, kw_key)] = k
  k, o = _bind_alloc_device(k, dev), UOp.alloc(shp, dtypes.float32, device=dev, axis=axis)
  used = {p.arg.slot for p in k.toposort() if p.op is Ops.PARAM}
  return Tensor(o.after(k.call(o, *(UOp.const(0) if i not in used else (a.uop if isinstance(a, Tensor) else a) for i, a in enumerate(args, 1)))))

@functools.cache
def _iq_lut(t:int, dev:str|tuple[str, ...]) -> tuple[UOp, int]:
  if t not in (16, 17, 18, 19, 21, 22): return Tensor(np.array([0], dtype=np.uint32), device=dev).realize().uop, 1
  from tinygrad.runtime.autogen import ggml_common as g
  grid, nw = {16:(g.iq2xxs_grid, 2), 17:(g.iq2xs_grid, 2), 19:(g.iq1s_grid, 2), 22:(g.iq2s_grid, 2), 18:(g.iq3xxs_grid, 1), 21:(g.iq3s_grid, 1)}[t]
  words = tuple((v >> (32 * i)) & 0xffffffff for v in grid for i in range(nw))
  return Tensor(np.array(words, dtype=np.uint32), device=dev).realize().uop, len(words)

_IQ_LUT_LEN: dict[int, int] = {16: 512, 17: 1024, 18: 256, 19: 4096, 21: 512, 22: 2048}

# ******** parallel UIR emit + specialize + deduplicated compilation ********

def _worker_emit_uir(name:str) -> str:
  slopkernels.get(name)
  return name

_KNAME_WEIGHT: dict[str, int] = {
  "amd_gated_delta": 0, "rdna4_flash_attn": 1, "rdna3_flash_attn": 1, "rdna4_gemm_f16": 2, "rdna3_gemm_f16": 2,
  "cdna_gemm_f16": 2, "amd_gemv_quant_f32": 3, "amd_flash_decode": 4, "amd_gemv_f16_f32": 5, "amd_hc_coeffs": 6,
}

def _worker_specialize(task:tuple[int, KernelSpec, str, Renderer, dict[str, Any]]) -> tuple[int, UOp, UOp, tuple[int, ...], list[tuple[Any, UOp]]]:
  idx, spec, dev, ren, ctx = task
  with Context(**{**ctx, "ALLOW_DEVICE_USAGE": 0, "SPEC": 0}):
    if (uir := _WORKER_UIRS.get(spec.kname)) is None:
      uir = parse_uir((slopkernels.UIR_DIR / f"{spec.kname}.uir").read_text(encoding="utf-8"))
      _WORKER_UIRS[spec.kname] = uir
    k = uir.specialize(**dict(spec.kw))
    k_dev = _bind_alloc_device(k, dev)
    o = UOp.alloc(spec.out_shape, dtypes.float32, device=dev)
    used = {p.arg.slot for p in k_dev.toposort() if p.op is Ops.PARAM}
    d_args = [UOp.const(0) if i not in used else
              (UOp.const(a) if isinstance(a, int) else UOp.new_buffer(dev, prod(a[0]), a[1]).reshape(a[0]))
              for i, a in enumerate(spec.arg_specs, 1)]
    linear, externs = Tensor(o.after(k_dev.call(o, *d_args))).linear_with_externs()
    buf_to_slot = {d_args[i].base: i + 1 for i in range(len(d_args)) if d_args[i].op is not Ops.CONST}
    ext_slots = tuple(buf_to_slot.get(e.base, 0) for e in externs)
    sinks = [(to_program_key(c.body, ren), c.body) for c in linear.toposort()
             if c.op is Ops.CALL and c.body.op is Ops.SINK and isinstance(c.body.arg, KernelInfo)]
    return idx, k, linear, ext_slots, sinks

def _worker_compile(task:tuple[Any, UOp, Renderer, dict[str, Any]]) -> tuple[Any, UOp]:
  key, ast, ren, ctx = task
  with Context(**{**ctx, "ALLOW_DEVICE_USAGE": 0}):
    return key, to_program(ast, ren)

def _worker_hcq_compile(task:tuple[int, UOp, str, str, dict[str, Any]]) -> tuple[int, UOp]:
  idx, lin_compiled, dev_str, hcq_dev_str, ctx = task
  with Context(**{**ctx, "DEV": dev_str, "HCQ_RUNTIME_DEV": hcq_dev_str, "ALLOW_DEVICE_USAGE": 0}):
    import tinygrad.runtime.ops_amd  # noqa: F401
    import tinygrad.runtime.support.usb  # noqa: F401
    return idx, hcq_compile(lin_compiled, True)

def _compile_cache_key(linear:UOp) -> tuple[Any, ...]:
  return (linear, 0, False, True, ALL2ALL >= 1, tuple(DEV.value), tuple(HCQ_RUNTIME_DEV.value), *[x.value for x in to_program_config])

def _sub_programs(linear:UOp, ren:Renderer) -> UOp:
  subs = {c: c.replace(src=(to_program_cache[to_program_key(c.body, ren)], *c.src[1:])) for c in linear.toposort()
          if c.op is Ops.CALL and c.body.op is Ops.SINK and isinstance(c.body.arg, KernelInfo)}
  return linear.substitute(subs) if subs else linear

def _precompile_specs(specs:list[KernelSpec], dev:str, jobs:int) -> tuple[int, float]:
  if not specs: return 0, 0.0
  t0 = time.perf_counter()
  dev = Device.canonicalize(dev)
  ren = Device.renderer_for(dev)
  dev_str = ";".join(dict.fromkeys([str(Device.target_for(dev)), str(Device.target_for(HCQ_RUNTIME_DEV.device))]))
  hcq_dev_str = str(Device.target_for(HCQ_RUNTIME_DEV.device, HCQ_RUNTIME_DEV))
  ctx = {v.key: v.value for v in to_program_context}
  knames = sorted({s.kname for s in specs}, key=lambda n: (_KNAME_WEIGHT.get(n, 9), n))
  uniq_specs = list(dict.fromkeys(specs))
  n_workers = min(max(1, jobs), max(len(uniq_specs), len(knames)))
  if n_workers <= 1:
    for name in knames: _worker_emit_uir(name)
    unique_asts: dict[Any, UOp] = {}
    linears: list[tuple[KernelSpec, UOp, tuple[int, ...]]] = []
    for i, sp in enumerate(uniq_specs):
      _, k, lin, ext_slots, sinks = _worker_specialize((i, sp, dev, ren, ctx))
      _SPECIALIZED_CACHE[(sp.kname, sp.kw)] = k
      linears.append((sp, lin, ext_slots))
      for key, ast in sinks:
        if key not in to_program_cache and key not in unique_asts: unique_asts[key] = ast
    for key, ast in unique_asts.items():
      _, prg = _worker_compile((key, ast, ren, ctx))
      to_program_cache[key] = prg
    for i, (sp, lin, ext_slots) in enumerate(linears):
      if (ck := _compile_cache_key(lin)) not in compile_cache:
        _, hcq_lin = _worker_hcq_compile((i, _sub_programs(lin, ren), dev_str, hcq_dev_str, ctx))
        compile_cache[ck] = hcq_lin
      _PRECOMPILED_HCQ[(dev, sp)] = (compile_cache[ck], ext_slots)
    return len(unique_asts), time.perf_counter() - t0

  with _WorkerContext().Pool(n_workers, _init_worker) as pool:
    list(pool.imap_unordered(_worker_emit_uir, knames))
    spec_tasks = sorted(((i, sp, dev, ren, ctx) for i, sp in enumerate(uniq_specs)),
                        key=lambda x: (_KNAME_WEIGHT.get(x[1].kname, 9), x[1].kname))
    unique_asts, linears_by_idx, ext_by_idx = {}, {}, {}
    for idx, k, lin, ext_slots, sinks in pool.imap_unordered(_worker_specialize, spec_tasks, chunksize=max(1, len(spec_tasks) // (n_workers * 4))):
      sp = uniq_specs[idx]
      _SPECIALIZED_CACHE[(sp.kname, sp.kw)] = k
      linears_by_idx[idx], ext_by_idx[idx] = lin, ext_slots
      for key, ast in sinks:
        if key not in to_program_cache and key not in unique_asts: unique_asts[key] = ast
    if unique_asts:
      # LPT (heaviest ASTs first) eliminates tail stragglers on 4-core / 8-core CI runners.
      compile_tasks = sorted(((key, ast, ren, ctx) for key, ast in unique_asts.items()), key=lambda x: len(x[1].toposort()), reverse=True)
      for key, prg in pool.imap_unordered(_worker_compile, compile_tasks):
        to_program_cache[key] = prg
    hcq_tasks = sorted(((idx, _sub_programs(lin, ren), dev_str, hcq_dev_str, ctx) for idx, lin in linears_by_idx.items()
                        if _compile_cache_key(lin) not in compile_cache),
                       key=lambda x: (_KNAME_WEIGHT.get(uniq_specs[x[0]].kname, 9), x[0]))
    if hcq_tasks:
      for idx, hcq_lin in pool.imap_unordered(_worker_hcq_compile, hcq_tasks, chunksize=max(1, len(hcq_tasks) // (n_workers * 4))):
        compile_cache[_compile_cache_key(linears_by_idx[idx])] = hcq_lin
    for idx, lin in linears_by_idx.items():
      _PRECOMPILED_HCQ[(dev, uniq_specs[idx])] = (compile_cache[_compile_cache_key(lin)], ext_by_idx[idx])
  return len(unique_asts), time.perf_counter() - t0

# ******** numpy reference verifiers (zero GPU verification compiles) ********

def _verify_sdpa_np(out_np:np.ndarray, q_np:np.ndarray, k_np:np.ndarray, v_np:np.ndarray,
                    causal:bool, q_start:int=0, rtol:float=5e-3, atol:float=5e-3) -> None:
  # q_np: (M, D), k_np: (V, D), v_np: (V, D)
  scores = (q_np @ k_np.T) * np.float32(1.0 / math.sqrt(q_np.shape[-1]))
  if causal:
    q_pos = q_start + np.arange(q_np.shape[0])[:, None]
    k_pos = np.arange(k_np.shape[0])[None, :]
    scores = np.where(k_pos <= q_pos, scores, np.float32(-np.inf))
  scores = scores - np.max(scores, axis=-1, keepdims=True)
  probs = np.exp(scores)
  probs = probs / np.sum(probs, axis=-1, keepdims=True)
  _assert_close(out_np, probs @ v_np, rtol=rtol, atol=atol)

# ******** benchmark suite builder ********

def _build_benchmark_entries(dev:str, ws:_BenchWorkspace) -> list[tuple[str, int, int, FastSetupFn, KernelSpec]]:
  target, cdna = _arch_info(dev)
  CR = 4
  arch = "cdna" if cdna else "rdna4" if target[0] == 12 else "rdna3"
  entries: list[tuple[str, int, int, FastSetupFn, KernelSpec]] = []
  seen_names: set[str] = set()

  def _add(name:str, io_bytes:int, flops:int, setup_fn:FastSetupFn, spec:KernelSpec) -> None:
    if name in seen_names: return
    seen_names.add(name)
    entries.append((name, io_bytes, flops, setup_fn, spec))

  # ---- 1. Quantized GEMV / SDOT4 / IQ4-LDS / Grouped / GEMM ----
  def _add_qlinear(qname:str, m:int, n:int, k:int, x_dt:DType, *, group_rows:int=0, groups:int=1,
                   arch_override:int|None=None, zero_row:bool=False, label_suffix:str="") -> None:
    qtype, w_len, w_dt, _ = _packed_words(groups * n, k, qname)
    raw_bytes, row_bytes = w_len * w_dt.itemsize, k * _QUANT_META[qname][1] // 256
    lut_len = _IQ_LUT_LEN.get(qtype, 1)
    tot_m = groups * m
    is_gemm = groups == 1 and m % 16 == 0 and n % 16 == 0
    k_arch = target[0] if arch_override is None else arch_override
    if is_gemm:
      mt = 8 if m % 128 == 0 and m >= 256 else 4 if m % 64 == 0 else 2 if m % 32 == 0 else 1
      kname = f"{arch}_gemm_f16"
      kw: dict[str, int | float] = dict(qtype=qtype, m_blks=m // (mt * 16), m_tiles=mt, out_features=n, in_features=k, raw_bytes=raw_bytes)
      spec = KernelSpec(kname, (m, n), (((raw_bytes,), dtypes.uint8), ((m, k), dtypes.float16), ((lut_len,), dtypes.uint32)),
                        tuple(sorted(kw.items())))
    else:
      kname = "amd_gemv_quant_f32"
      kw = dict(qtype=qtype, tokens=tot_m, x_rows=tot_m, out_features=n, in_features=k, raw_bytes=raw_bytes,
                group_rows=group_rows, use_sel=0, x_share=1, ndev=1, arch=k_arch, num_experts=0)
      spec = KernelSpec(kname, (tot_m, n), (((raw_bytes,), dtypes.uint8), ((tot_m, k), dtypes.float32),
                                            ((lut_len,), dtypes.int32), ((lut_len,), dtypes.uint32)), tuple(sorted(kw.items())))
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      w_u8, tile_np = ws.packed(raw_bytes, qname, seed=7)
      eff_xdt = dtypes.float16 if is_gemm else x_dt
      if zero_row:
        x_np_z = _eval_nonuniform_np(0, tot_m * k, eff_xdt, 0.5, 0.013, 0.3).reshape(tot_m, k).copy()
        x_np_z[0, :] = 0.0
        if tot_m > 1: x_np_z[-1, :min(64, k)] = 0.0
        x = Tensor(x_np_z.astype(np.float16 if eff_xdt == dtypes.float16 else np.float32), device=dev).realize()
      else:
        x_np_z = None
        x = ws.nonuniform((tot_m, k), eff_xdt, scale=0.5, freq=0.013, phase=0.3)
      lut, _ = _iq_lut(qtype, dev)
      col_slices = _check_col_slices(n, CR)
      def _verify(out:Tensor) -> None:
        out_np = out.numpy()
        rtol, atol = (8e-2, 8e-2) if (is_gemm and target[0] == 12 and m >= 64 and n >= 2048 and n % 128 == 0) else (4e-2, 5e-2)
        if groups == 1:
          w_ref = np.concatenate([_dequant_rows_np(tile_np, qtype, s * row_bytes, cnt, row_bytes, k) for s, cnt in col_slices], axis=0)
          check_m = min(m, 128)
          x_head = (x_np_z[:check_m] if x_np_z is not None else
                    _eval_nonuniform_np(0, check_m * k, eff_xdt, 0.5, 0.013, 0.3).reshape(check_m, k))
          got_chk = np.concatenate([out_np[:check_m, s:s + cnt] for s, cnt in col_slices], axis=1)
          ref_chk = x_head @ w_ref.T
          if m > 128:
            t_m = 8
            x_tail = (x_np_z[m - t_m:] if x_np_z is not None else
                      _eval_nonuniform_np((m - t_m) * k, t_m * k, eff_xdt, 0.5, 0.013, 0.3).reshape(t_m, k))
            got_tail = np.concatenate([out_np[m - t_m:, s:s + cnt] for s, cnt in col_slices], axis=1)
            got_chk = np.concatenate([got_chk, got_tail], axis=0)
            ref_chk = np.concatenate([ref_chk, x_tail @ w_ref.T], axis=0)
          _assert_close(got_chk, ref_chk, rtol=rtol, atol=atol)
        else:
          got_g, ref_g = [], []
          for g_i in (0, groups - 1):
            w_ref = np.concatenate([_dequant_rows_np(tile_np, qtype, (g_i * n + s) * row_bytes, cnt, row_bytes, k)
                                    for s, cnt in col_slices], axis=0)
            x_g = _eval_nonuniform_np(g_i * m * k, m * k, x_dt, 0.5, 0.013, 0.3).reshape(m, k)
            got_g.append(np.concatenate([out_np[g_i * m:(g_i + 1) * m, s:s + cnt] for s, cnt in col_slices], axis=1))
            ref_g.append(x_g @ w_ref.T)
          _assert_close(np.concatenate(got_g, axis=0), np.concatenate(ref_g, axis=0), rtol=rtol, atol=atol)
      return ((w_u8, x, lut) if is_gemm else (w_u8, x, lut, lut)), _verify
    kind = "gemm" if is_gemm else ("gquant" if groups > 1 else "gemv")
    g_tag = f"G{groups}_" if groups > 1 else ""
    z_tag = "_zrow" if zero_row else ""
    _add(f"quant_{kind}_{qname}_{g_tag}{m}x{n}x{k}{z_tag}{label_suffix}",
         raw_bytes + tot_m * k * (2 if is_gemm else x_dt.itemsize) + tot_m * n * 4, 2 * tot_m * n * k, _setup, spec)

  # ---- 2. MoE Decode & Prefill ----
  def _add_moe(qname:str, n_exp:int, topk:int, mn:int, mk:int, *, t_tok:int=1, down_proj:bool=False,
               route_mode:str="uniform", zero_row:bool=False, label_suffix:str="") -> None:
    qtype, per_e_words, w_dt, _ = _packed_words(mn, mk, qname)
    raw_bytes, row_bytes = n_exp * per_e_words * w_dt.itemsize, mk * _QUANT_META[qname][1] // 256
    m_tot = t_tok * topk
    x_rows, x_share = (m_tot, 1) if down_proj else (t_tok, topk)
    lut_len = _IQ_LUT_LEN.get(qtype, 1)
    kw: dict[str, int | float] = dict(qtype=qtype, tokens=m_tot, x_rows=x_rows, out_features=mn, in_features=mk, raw_bytes=raw_bytes,
                                      group_rows=0, use_sel=1, x_share=x_share, ndev=1, arch=target[0], num_experts=n_exp)
    spec = KernelSpec("amd_gemv_quant_f32", (m_tot, mn),
                      (((raw_bytes,), dtypes.uint8), ((x_rows, mk), dtypes.float32), ((m_tot,), dtypes.int32), ((lut_len,), dtypes.uint32)),
                      tuple(sorted(kw.items())))
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      w_u8, tile_np = ws.packed(raw_bytes, qname, seed=19 if t_tok == 1 else 23)
      if route_mode == "single_last":
        sel_np = np.full((m_tot,), n_exp - 1, dtype=np.int32)
      elif route_mode == "skewed":
        rng_m = np.random.default_rng(17 + n_exp + t_tok)
        hot = rng_m.random(m_tot) < 0.65
        sel_np = np.where(hot, rng_m.integers(0, min(2, n_exp), size=(m_tot,)),
                          rng_m.integers(0, n_exp, size=(m_tot,))).astype(np.int32)
      else:
        sel_np = (np.arange(topk, dtype=np.int32) % n_exp if t_tok == 1 else
                  np.random.default_rng(7 + n_exp + t_tok).integers(0, n_exp, size=(m_tot,), dtype=np.int32))
      sel = Tensor(sel_np, dtype=dtypes.int32, device=dev).realize()
      if zero_row:
        x_np_z = _eval_nonuniform_np(0, x_rows * mk, dtypes.float32, 0.5, 0.011, 0.3).reshape(x_rows, mk).copy()
        x_np_z[0, :] = 0.0
        x = Tensor(x_np_z, device=dev).realize()
      else:
        x_np_z = None
        x = ws.nonuniform((x_rows, mk), dtypes.float32, scale=0.5, freq=0.011, phase=0.3)
      lut, _ = _iq_lut(qtype, dev)
      col_slices = _check_col_slices(mn, CR)
      def _verify(out:Tensor) -> None:
        out_np = out.numpy()
        rtol, atol = (8e-2, 8e-2) if (target[0] == 12 and t_tok >= 16) else (4e-2, 5e-2)
        slots = list(range(min(m_tot, 16))) + (list(range(m_tot // 2, m_tot // 2 + 4)) if m_tot > 40 else []) + (
          list(range(m_tot - 4, m_tot)) if m_tot > 20 else [])
        got_rows, ref_rows = [], []
        for s_i in slots:
          eid, xr = int(sel_np[s_i]), s_i // x_share
          w_ref = np.concatenate([_dequant_rows_np(tile_np, qtype, (eid * mn + s) * row_bytes, cnt, row_bytes, mk)
                                  for s, cnt in col_slices], axis=0)
          x_r = x_np_z[xr] if x_np_z is not None else _eval_nonuniform_np(xr * mk, mk, dtypes.float32, 0.5, 0.011, 0.3)
          got_rows.append(np.concatenate([out_np[s_i, s:s + cnt] for s, cnt in col_slices], axis=0))
          ref_rows.append(x_r @ w_ref.T)
        _assert_close(np.stack(got_rows), np.stack(ref_rows), rtol=rtol, atol=atol)
      return (w_u8, x, sel, lut), _verify
    n_act = 1 if route_mode == "single_last" else min(m_tot, n_exp)
    io_w = n_act * per_e_words * w_dt.itemsize
    kind = "moe_prefill" if t_tok >= 16 else "moe_gemv"
    t_tag = f"T{t_tok}_" if t_tok > 1 else ""
    d_tag = "_down" if down_proj else ""
    r_tag = f"_{route_mode}" if route_mode != "uniform" else ""
    z_tag = "_zrow" if zero_row else ""
    _add(f"{kind}_{qname}_{t_tag}E{n_exp}k{topk}_{mn}x{mk}{d_tag}{r_tag}{z_tag}{label_suffix}", io_w, 2 * m_tot * mn * mk, _setup, spec)

  # ---- 3. Dense GEMV (f16, bf16, f32) ----
  def _add_dense(w_dt:DType, m:int, n:int, k:int) -> None:
    vc = 4 if k % 128 == 0 else 1
    kname = f"amd_gemv_{w_dt.name}_f32"
    kw: dict[str, int | float] = dict(tokens=m, out_features=n, in_blks=k // (32 * vc), val_chunk=vc)
    spec = KernelSpec(kname, (m, n), (((n, k), w_dt), ((m, k), dtypes.float32)), tuple(sorted(kw.items())))
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      w = ws.nonuniform((n, k), w_dt, scale=0.25, freq=0.019, phase=0.3)
      x = ws.nonuniform((m, k), dtypes.float32, scale=0.5, freq=0.023, phase=0.3)
      col_slices = _check_col_slices(n, CR)
      def _verify(out:Tensor) -> None:
        out_np = out.numpy()
        w_ref = np.concatenate([_eval_nonuniform_np(s * k, cnt * k, w_dt, 0.25, 0.019, 0.3).reshape(cnt, k)
                                for s, cnt in col_slices], axis=0)
        x_np = _eval_nonuniform_np(0, m * k, dtypes.float32, 0.5, 0.023, 0.3).reshape(m, k)
        got = np.concatenate([out_np[:, s:s + cnt] for s, cnt in col_slices], axis=1)
        tol = 1.5e-2 if w_dt == dtypes.bfloat16 else 3e-3
        _assert_close(got, x_np @ w_ref.T, rtol=tol, atol=tol)
      return (w, x), _verify
    _add(f"dense_gemv_{w_dt.name}_{m}x{n}x{k}", n * k * w_dt.itemsize + m * (k + n) * 4, 2 * m * n * k, _setup, spec)

  # ---- 4. Flash Attention Prefill ----
  def _add_fa_pre(fh:int, fhkv:int, fm:int, fn:int, fd:int, *, b:int=1, valid_len:int|None=None,
                  q_start_from_end:int=1, valid_kv_offset:int=0, score_mode:str="", label_suffix:str="") -> None:
    vlen_arg = fn if valid_len is None else valid_len
    kname = f"{arch}_flash_attn"
    kw: dict[str, int | float] = dict(B=b, H=fh, H_KV=fhkv, m_blks=fm // 32, d_blks=fd // 64, n_blks=fn // 32,
                                      valid_kv_offset=valid_kv_offset, q_start_from_end=q_start_from_end)
    spec = KernelSpec(kname, (b, fh, fm, fd), (((b, fh, fm, fd), dtypes.float16), ((2, b, fhkv, fn, fd), dtypes.float16), vlen_arg, fm),
                      tuple(sorted(kw.items())))
    eff_vlen = (vlen_arg + valid_kv_offset) if q_start_from_end == 1 else (vlen_arg + valid_kv_offset + fm)
    q_start = (eff_vlen - fm) if q_start_from_end == 1 else (vlen_arg + valid_kv_offset)
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      if score_mode:
        # Adversarial softmax modes: spike (+16.5 fires r_grow on non-zero acc/l_i), lazy (+13.5 tests high fp16 P
        # without rescale), neg (-18 -> -3 tests negative-score shift & rescale).
        rng_s = np.random.default_rng(91 + fm + fd + len(score_mode))
        q_np_all = (0.25 + rng_s.uniform(-0.04, 0.04, size=(b, fh, fm, fd))).astype(np.float16)
        kv_np_all = rng_s.uniform(-0.15, 0.15, size=(2, b, fhkv, fn, fd)).astype(np.float16)
        spike_pos = max(32, min(q_start - 16, (q_start // 64) * 32))
        sc = 1.0 / (0.25 * math.sqrt(fd) * math.log2(math.e))
        if score_mode == "spike":
          kv_np_all[0, :, :, spike_pos:spike_pos + 8, :] = np.float16(16.5 * sc)
          kv_np_all[1, :, :, :spike_pos, :] = rng_s.uniform(-80.0, 80.0, size=(b, fhkv, spike_pos, fd)).astype(np.float16)
          kv_np_all[1, :, :, spike_pos:, :] = rng_s.uniform(-0.05, 0.05, size=(b, fhkv, fn - spike_pos, fd)).astype(np.float16)
        elif score_mode == "lazy":
          kv_np_all[0, :, :, :spike_pos, :] = np.float16(0.0)
          kv_np_all[0, :, :, spike_pos:spike_pos + 8, :] = np.float16(13.5 * sc)
        else:  # neg: -18 early -> -3 late
          kv_np_all[0, :, :, :spike_pos, :] = np.float16(-18.0 * sc)
          kv_np_all[0, :, :, spike_pos:spike_pos + 8, :] = np.float16(-3.0 * sc)
        q, kv = Tensor(q_np_all, device=dev).realize(), Tensor(kv_np_all, device=dev).realize()
      else:
        q_np_all = kv_np_all = None
        q = ws.nonuniform((b, fh, fm, fd), dtypes.float16, scale=0.2, freq=0.029, phase=0.3)
        kv = ws.nonuniform((2, b, fhkv, fn, fd), dtypes.float16, scale=0.2, freq=0.031, phase=0.7)
      def _verify(out:Tensor) -> None:
        out_np, g = out.numpy(), fh // fhkv
        pairs = list(dict.fromkeys([(0, 0), (0, g // 2), (0, g - 1), (b - 1, fh - 1)]))
        kv_plane = b * fhkv * fn * fd
        for bi, hi in pairs:
          hkv = hi // g
          if q_np_all is not None and kv_np_all is not None:
            q_np = q_np_all[bi, hi].astype(np.float32)
            k_np = kv_np_all[0, bi, hkv, :eff_vlen].astype(np.float32)
            v_np = kv_np_all[1, bi, hkv, :eff_vlen].astype(np.float32)
          else:
            q_off, k_off = ((bi * fh + hi) * fm) * fd, ((bi * fhkv + hkv) * fn) * fd
            q_np = _eval_nonuniform_np(q_off, fm * fd, dtypes.float16, 0.2, 0.029, 0.3).reshape(fm, fd)
            k_np = _eval_nonuniform_np(k_off, eff_vlen * fd, dtypes.float16, 0.2, 0.031, 0.7).reshape(eff_vlen, fd)
            v_np = _eval_nonuniform_np(kv_plane + k_off, eff_vlen * fd, dtypes.float16, 0.2, 0.031, 0.7).reshape(eff_vlen, fd)
          _verify_sdpa_np(out_np[bi, hi], q_np, k_np, v_np, causal=True, q_start=q_start,
                          rtol=2e-2 if score_mode else 5e-3, atol=2e-2 if score_mode else 5e-3)
      return (q, kv, UOp.const(vlen_arg), UOp.const(fm)), _verify
    io_b = b * ((fh * fm * fd + 2 * fhkv * eff_vlen * fd) * 2 + fh * fm * fd * 4)
    b_tag = f"B{b}_" if b > 1 else ""
    v_tag = f"_V{eff_vlen}" if eff_vlen != fn else ""
    q_tag = "_qfe0" if q_start_from_end == 0 else ""
    s_tag = f"_{score_mode}" if score_mode else ""
    _add(f"flash_attn_prefill_{b_tag}H{fh}_KV{fhkv}_M{fm}_N{fn}{v_tag}_D{fd}{q_tag}{s_tag}{label_suffix}",
         io_b, 4 * b * fh * fm * eff_vlen * fd, _setup, spec)

  # ---- 5. Flash Attention Decode ----
  def _add_fa_dec(fh:int, fhkv:int, ctx:int, fd:int, *, b:int=1, valid_len:int|None=None,
                  valid_kv_offset:int=0, label_suffix:str="") -> None:
    vlen_arg = (ctx - valid_kv_offset) if valid_len is None else valid_len
    eff_vlen = vlen_arg + valid_kv_offset
    c_val = min(max(8, 64 // (b * fhkv)), 64, ceildiv(ctx, 64))
    kw: dict[str, int | float] = dict(B=b, H_KV=fhkv, G=fh // fhkv, d_blks=fd // 64, n_blks=ctx // 64, C=c_val, valid_kv_offset=valid_kv_offset)
    spec = KernelSpec("amd_flash_decode", (b, fh, 1, fd),
                      (((b, fh, 1, fd), dtypes.float16), ((2, b, fhkv, ctx, fd), dtypes.float16), vlen_arg), tuple(sorted(kw.items())))
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      q = ws.nonuniform((b, fh, 1, fd), dtypes.float16, scale=0.2, freq=0.037, phase=0.3)
      kv = ws.nonuniform((2, b, fhkv, ctx, fd), dtypes.float16, scale=0.2, freq=0.041, phase=1.1)
      def _verify(out:Tensor) -> None:
        out_np, g = out.numpy(), fh // fhkv
        pairs = list(dict.fromkeys([(0, 0), (0, g // 2), (0, g - 1), (b - 1, fh - 1)]))
        kv_plane = b * fhkv * ctx * fd
        for bi, hi in pairs:
          hkv = hi // g
          q_off = (bi * fh + hi) * fd
          k_off = ((bi * fhkv + hkv) * ctx) * fd
          q_np = _eval_nonuniform_np(q_off, fd, dtypes.float16, 0.2, 0.037, 0.3).reshape(1, fd)
          k_np = _eval_nonuniform_np(k_off, eff_vlen * fd, dtypes.float16, 0.2, 0.041, 1.1).reshape(eff_vlen, fd)
          v_np = _eval_nonuniform_np(kv_plane + k_off, eff_vlen * fd, dtypes.float16, 0.2, 0.041, 1.1).reshape(eff_vlen, fd)
          _verify_sdpa_np(out_np[bi, hi], q_np, k_np, v_np, causal=False)
      return (q, kv, UOp.const(vlen_arg)), _verify
    b_tag = f"B{b}_" if b > 1 else ""
    v_tag = f"_V{eff_vlen}" if eff_vlen != ctx else ""
    o_tag = f"_off{valid_kv_offset}" if valid_kv_offset else ""
    _add(f"flash_attn_decode_{b_tag}H{fh}_KV{fhkv}_N{ctx}{v_tag}_D{fd}{o_tag}{label_suffix}",
         b * (2 * fhkv * eff_vlen * fd * 2 + fh * fd * 6), 4 * b * fh * eff_vlen * fd, _setup, spec)

  # ---- 6. Gated Delta / KDA ----
  def _add_gd(gh:int, gt:int, gd_k:int, ak:int, *, b:int=1, gd_v:int|None=None, start_pos:int=1, wide_alpha:bool=False) -> None:
    gv = gd_k if gd_v is None else gd_v
    kw: dict[str, int | float] = dict(batch=b, heads=gh, tokens=gt, v_tiles=gv // 4, k_blks=gd_k // 32, alpha_k=ak, arch=target[0])
    spec = KernelSpec("amd_gated_delta", (b, gh, gt, gv),
                      (((b, gh, gt, gd_k), dtypes.float32), ((b, gh, gt, gd_k), dtypes.float32), ((b, gh, gt, gv), dtypes.float32),
                       ((b, gh, gt), dtypes.float32), ((b, gh, gt, ak), dtypes.float32), ((b, gh, gv, gd_k), dtypes.float32), start_pos),
                      tuple(sorted(kw.items())))
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      q = ws.nonuniform((b, gh, gt, gd_k), dtypes.float32, scale=0.05, freq=0.043, phase=0.3)
      k = ws.nonuniform((b, gh, gt, gd_k), dtypes.float32, scale=0.05, freq=0.047, phase=0.5)
      v = ws.nonuniform((b, gh, gt, gv), dtypes.float32, scale=0.2, freq=0.053, phase=0.9)
      beta_np = (_eval_nonuniform_np(0, b * gh * gt, dtypes.float32, 0.05, 0.059, 0.3) + np.float32(0.1)).reshape(b, gh, gt)
      a_sc, a_off = (0.42, 0.57) if wide_alpha else (0.05, 0.9)  # wide_alpha spans [0.15, 0.99] fast+slow decay
      alpha_np = (_eval_nonuniform_np(0, b * gh * gt * ak, dtypes.float32, a_sc, 0.061, 0.3) + np.float32(a_off)).reshape(b, gh, gt, ak)
      init_st = _eval_nonuniform_np(0, b * gh * gv * gd_k, dtypes.float32, 0.1, 0.037, 0.2).reshape(b, gh, gv, gd_k)
      beta = Tensor(beta_np, device=dev).realize()
      alpha = Tensor(alpha_np, device=dev).realize()
      state = Tensor(init_st, device=dev).realize()
      def _verify(out:Tensor) -> None:
        out_np, st_np = out.numpy(), state.numpy()
        pairs = list(dict.fromkeys([(0, 0), (b - 1, gh - 1)]))
        for bi, hi in pairs:
          q_off, v_off = (bi * gh + hi) * gt * gd_k, (bi * gh + hi) * gt * gv
          q0 = _eval_nonuniform_np(q_off, gt * gd_k, dtypes.float32, 0.05, 0.043, 0.3).reshape(gt, gd_k)
          k0 = _eval_nonuniform_np(q_off, gt * gd_k, dtypes.float32, 0.05, 0.047, 0.5).reshape(gt, gd_k)
          v0 = _eval_nonuniform_np(v_off, gt * gv, dtypes.float32, 0.2, 0.053, 0.9).reshape(gt, gv)
          b0, a0 = beta_np[bi, hi], alpha_np[bi, hi]
          st = np.zeros((gv, gd_k), dtype=np.float32) if start_pos == 0 else init_st[bi, hi].copy()
          ref = np.empty((gt, gv), dtype=np.float32)
          for t in range(gt):
            st *= a0[t]
            st += np.outer((v0[t] - st @ k0[t]) * b0[t], k0[t])
            ref[t] = st @ q0[t]
          _assert_close(out_np[bi, hi], ref, rtol=3e-3, atol=5e-4)
          _assert_close(st_np[bi, hi], st, rtol=3e-3, atol=5e-4)
      return (q, k, v, beta, alpha, state, UOp.const(start_pos)), _verify
    tag = "kda" if ak > 1 else ("decode" if gt == 1 else "prefill")
    b_tag = f"B{b}_" if b > 1 else ""
    d_tag = f"D{gd_k}" if gv == gd_k else f"K{gd_k}_V{gv}"
    sp_tag = "_sp0" if start_pos == 0 else ""
    wa_tag = "_wide" if wide_alpha else ""
    _add(f"gated_delta_{tag}_{b_tag}H{gh}_T{gt}_{d_tag}{sp_tag}{wa_tag}",
         b * (2 * gh * gt * (gd_k + gv) + 2 * gh * gv * gd_k) * 4, 6 * b * gh * gt * gv * gd_k, _setup, spec)

  # ---- 7. Fused mHC Coefficients ----
  def _add_hc(t_h:int, feats:int, iters:int=2, *, zero_flat:bool=False, large_mix:bool=False) -> None:
    kw: dict[str, int | float] = dict(tokens=t_h, features=feats, iters=iters, eps=1e-6, norm_eps=1e-6)
    spec = KernelSpec("amd_hc_coeffs", (t_h, 24),
                      (((t_h, 24), dtypes.float32), ((t_h, feats), dtypes.float32), ((24,), dtypes.float32), ((3,), dtypes.float32)),
                      tuple(sorted(kw.items())))
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      m_sc = 20.0 if large_mix else 0.2
      mix = ws.nonuniform((t_h, 24), dtypes.float32, scale=m_sc, freq=0.067, phase=0.3)
      flat = Tensor.zeros(t_h, feats, dtype=dtypes.float32, device=dev).contiguous().realize() if zero_flat else \
             ws.nonuniform((t_h, feats), dtypes.float32, scale=0.5, freq=0.071, phase=0.3)
      base_np = _eval_nonuniform_np(0, 24, dtypes.float16, 0.2, 0.073, 0.3)
      scale_np = (_eval_nonuniform_np(0, 3, dtypes.float32, 0.2, 0.079, 0.3) + np.float32(1.0)).astype(np.float16).astype(np.float32)
      base, scale = Tensor(base_np, device=dev).realize(), Tensor(scale_np, device=dev).realize()
      def _verify(out:Tensor) -> None:
        m_np = _eval_nonuniform_np(0, t_h * 24, dtypes.float32, m_sc, 0.067, 0.3).reshape(t_h, 24)
        if zero_flat:
          rms = np.full((t_h, 1), 1.0 / math.sqrt(1e-6), dtype=np.float32)
        else:
          lut_f, _ = _nonuniform_lut(dtypes.float32, 0.5, 0.071, 0.3)
          csq = np.concatenate([[0.0], np.cumsum(lut_f.astype(np.float64) ** 2)])
          tot_sq, full, rem = float(csq[4093]), *divmod(feats, 4093)
          rms = np.empty((t_h, 1), dtype=np.float32)
          for ti in range(t_h):
            s0 = (ti * feats) % 4093
            end = s0 + rem
            s_rem = float(csq[end] - csq[s0]) if end <= 4093 else float((tot_sq - csq[s0]) + csq[end - 4093])
            rms[ti, 0] = 1.0 / math.sqrt((full * tot_sq + s_rem) / feats + 1e-6)
        m_n = m_np * rms
        def _sig(z:np.ndarray) -> np.ndarray:
          zc = np.clip(z, -60.0, 60.0)
          return 1.0 / (1.0 + np.exp(-zc))
        pre = _sig(m_n[:, :4] * scale_np[0] + base_np[:4]) + 1e-6
        post = _sig(m_n[:, 4:8] * scale_np[1] + base_np[4:8]) * 2.0
        c_raw = (m_n[:, 8:] * scale_np[2] + base_np[8:]).reshape(t_h, 4, 4)
        c_raw = c_raw - np.max(c_raw, axis=-1, keepdims=True)
        comb = np.exp(np.clip(c_raw, -60.0, 0.0))
        comb = comb / np.sum(comb, axis=-1, keepdims=True) + 1e-6
        for i in range(2 * iters - 1): comb = comb / (np.sum(comb, axis=(-1 if i % 2 else -2), keepdims=True) + 1e-6)
        _assert_close(out.numpy(), np.concatenate([pre, post, comb.reshape(t_h, 16)], axis=-1), rtol=3e-3, atol=3e-3)
      return (mix, flat, base, scale), _verify
    it_tag = f"_it{iters}" if iters != 2 else ""
    zf_tag = "_zflat" if zero_flat else ("_lmix" if large_mix else "")
    _add(f"hc_coeffs_{t_h}x{feats}{it_tag}{zf_tag}", t_h * feats * 4, 0, _setup, spec)

  # ==================== EXHAUSTIVE LLM & ADVERSARIAL CONFIGURATION SUITE ====================
  # 1A. Quant GEMV M=1 across ALL 16 quantization formats (standard 4096x4096)
  for qn in _ALL_QUANTS: _add_qlinear(qn, 1, 4096, 4096, dtypes.float32)

  # 1B. Quant GEMV LLM & contrived shapes (w1_cond, lanes_k=8/16/32, rpw=1/2, wk_cap, odd/prime N, ragged K, non-256 K, vocab, router, MLA)
  for qn, m, n, k in (
    # Tiny/small LLMs & w1_cond branches (K=256 lanes_k=8, K=512 lanes_k=16, K=768/1024 lanes_k=32, small outf<=1024 & K<=5120)
    ("Q4_K", 1, 1024, 256), ("IQ3_XXS", 1, 1024, 256), ("Q4_K", 1, 2048, 512), ("IQ4_XS", 1, 2048, 512),
    ("Q6_K", 1, 2048, 768), ("Q4_K", 1, 3072, 1024), ("IQ4_XS", 1, 1024, 4096), ("Q4_K", 1, 512, 4096),
    # Contrived odd/prime out_features & ragged split-K (N=1, 17, 63, 127, 1025, 4099; K=1280, 3328, 6400)
    ("Q4_K", 1, 1, 1280), ("Q8_0", 1, 17, 1280), ("Q4_K", 1, 63, 2048), ("IQ3_XXS", 1, 127, 4096),
    ("Q4_K", 1, 1025, 3328), ("Q6_K", 1, 4099, 6400),
    # Router / LoRA / MLA
    ("Q8_0", 1, 128, 4096), ("Q8_0", 1, 256, 7168), ("Q4_K", 1, 1536, 7168), ("Q8_0", 1, 576, 7168),
    # Small-block non-256-aligned K (tiny K=32/64/96 + Qwen2.5-0.5B K=896, Gemma2/3, GPT-OSS K=2880, MLA K=576, ragged 288/320/1056)
    ("Q8_0", 1, 64, 32), ("MXFP4", 1, 64, 32), ("NVFP4", 1, 64, 64), ("IQ4_NL", 1, 64, 64),
    ("Q8_0", 1, 64, 96), ("MXFP4", 1, 64, 96),
    ("Q8_0", 1, 4864, 896), ("Q8_0", 1, 576, 288), ("IQ4_NL", 1, 2048, 576), ("MXFP4", 1, 2880, 2880),
    ("MXFP4", 1, 5760, 2880), ("MXFP4", 1, 1024, 1056), ("NVFP4", 1, 2048, 320), ("NVFP4", 1, 4096, 896),
    # Medium / Large FFN up & down projections (Llama-3 8B/70B, Qwen2.5-7B, Qwen3-14B/32B, Qwen3.8-27B, DeepSeek-V3)
    ("Q4_K", 1, 14336, 4096), ("Q8_0", 1, 14336, 4096), ("MXFP4", 1, 14336, 4096), ("Q4_K", 1, 4096, 14336),
    ("IQ3_XXS", 1, 4096, 14336), ("Q6_K", 1, 18944, 3584), ("Q4_K", 1, 25600, 5120), ("Q4_K", 1, 8192, 28672),
    ("Q4_K", 1, 28672, 8192), ("Q2_K", 1, 7168, 18432), ("IQ1_S", 1, 4096, 14336), ("NVFP4", 1, 14336, 4096),
    # IQ4_XS LDS decode branches (RDNA3 r3_mid <6144, 6144..8192, >=8192 + non-div4 outf + 17408 Qwen3.8-27B)
    ("IQ4_XS", 1, 4096, 2048), ("IQ4_XS", 1, 4098, 2048), ("IQ4_XS", 1, 4096, 6144), ("IQ4_XS", 1, 5120, 8192),
    ("IQ4_XS", 1, 5120, 17408), ("IQ4_XS", 1, 17408, 5120),
    # Vocab / LM Head projections (Llama-3 128256, Qwen3 151936, Gemma3 262144)
    ("Q6_K", 1, 128256, 4096), ("Q4_K", 1, 151936, 4096), ("Q8_0", 1, 128256, 2048), ("Q4_K", 1, 262144, 2560),
    # Small multi-token direct GEMV (M=2, 3 below SDOT4 threshold)
    ("Q4_K", 2, 4096, 4096), ("IQ4_XS", 2, 4096, 4096), ("MXFP4", 3, 4096, 4096), ("Q6_K", 3, 4096, 4096), ("IQ3_XXS", 2, 4096, 4096),
  ):
    _add_qlinear(qn, m, n, k, dtypes.float32)

  # Symbolic-token fallback (arch=0 in Linear._custom_quant) & Grouped quant linear (incl. contrived odd groups/rows)
  _add_qlinear("Q4_K", 1, 4096, 4096, dtypes.float32, arch_override=0, label_suffix="_sym")
  _add_qlinear("IQ4_XS", 1, 4096, 4096, dtypes.float32, arch_override=0, label_suffix="_sym")
  for qn, m, n, k, grps in (
    ("Q8_0", 1, 128, 512, 8), ("Q4_K", 2, 128, 1024, 8), ("Q4_K", 3, 96, 1280, 3),
    ("Q4_K", 4, 128, 1024, 8), ("IQ4_XS", 5, 256, 2048, 3), ("MXFP4", 8, 128, 1024, 16),
  ):
    _add_qlinear(qn, m, n, k, dtypes.float32, group_rows=m, groups=grps)

  # 1C. 2-kernel SDOT4 pipeline (M=4..15): ALL 16 quants + prime/contrived M=5/7/8/11/13/15 + IQ3_XXS wk_s=1/2 + wr_s=4 (outf%8==4)
  for qn in _ALL_QUANTS: _add_qlinear(qn, 4, 4096, 4096, dtypes.float32)
  for qn, m, n, k in (
    ("Q4_K", 5, 4096, 3328), ("IQ4_XS", 7, 4096, 4096), ("Q4_K", 8, 4096, 4096), ("MXFP4", 8, 4096, 4096),
    ("Q8_0", 11, 4096, 4096), ("Q4_K", 13, 2048, 1280), ("Q4_K", 15, 4096, 4096),
    ("IQ3_XXS", 4, 4096, 1024), ("IQ3_XXS", 8, 4096, 4096),
    ("Q4_K", 4, 1028, 2048), ("Q4_K", 4, 14336, 4096), ("IQ4_XS", 4, 5120, 17408),
    # Non-256 K >= 1024 sdot4 small-block quants
    ("Q8_0", 4, 1024, 1056), ("MXFP4", 7, 2880, 2880), ("NVFP4", 5, 2048, 1088), ("IQ4_NL", 4, 2048, 1152),
  ):
    _add_qlinear(qn, m, n, k, dtypes.float32)
  # Zero-row x stress on sdot4 (am == 0 clamping in amd_quant_q8_1)
  _add_qlinear("Q4_K", 4, 4096, 4096, dtypes.float32, zero_row=True)

  # 1D. Quant GEMM (prefill):
  # - M=32 (RDNA4 ZLDS / RDNA3 w4) across ALL 16 quants + M=16
  for qn in _ALL_QUANTS: _add_qlinear(qn, 32, 4096, 4096, dtypes.float16)
  for qn in ("Q8_0", "Q4_K", "IQ4_XS", "IQ3_XXS", "MXFP4", "NVFP4"): _add_qlinear(qn, 16, 4096, 4096, dtypes.float16)
  # - M=128 (RDNA4 FP8 WM=2 TN=1 BK=128 for OTF, ZLDS for non-OTF / RDNA3 c_md) across ALL 16 quants
  for qn in _ALL_QUANTS: _add_qlinear(qn, 128, 4096, 4096, dtypes.float16)
  # - M=512 (RDNA4 FP8 WM=4 TN=2 BK=128 / RDNA3 c_lg) across ALL 11 OTF + representative non-OTF
  for qn in _OTF_FP8_QUANTS: _add_qlinear(qn, 512, 4096, 4096, dtypes.float16)
  for qn in ("IQ4_NL", "IQ1_S", "NVFP4"): _add_qlinear(qn, 512, 4096, 4096, dtypes.float16)
  # - M=1024 (RDNA4 FP8 WM=8 TN=4 BK=64 / RDNA3 c_lg) across ALL 11 OTF + M=2048
  for qn in _OTF_FP8_QUANTS: _add_qlinear(qn, 1024, 4096, 4096, dtypes.float16)
  for qn in ("Q4_K", "IQ4_XS", "MXFP4"): _add_qlinear(qn, 2048, 4096, 4096, dtypes.float16)
  # - GEMM LLM + contrived tails: non-multiple M/N/K, small N (<2048 ZLDS), exact_q (N=16), wk_z=1/2/4, RDNA3 use_w2, small-block non-256 K
  for qn, m, n, k in (
    ("Q4_K", 48, 4096, 4096), ("Q4_K", 80, 4096, 4096), ("Q4_K", 112, 2176, 1280), ("Q4_K", 192, 4096, 4096),
    ("Q4_K", 320, 4096, 4096), ("Q4_K", 528, 4096, 3328), ("Q4_K", 1040, 2176, 1280), ("Q4_K", 1088, 4096, 4096),
    ("Q4_K", 64, 2048, 512), ("Q4_K", 128, 2064, 4096), ("Q4_K", 128, 2112, 4096), ("Q4_K", 128, 4112, 4096),
    ("Q4_K", 128, 1024, 4096), ("IQ4_XS", 128, 1024, 4096), ("Q8_0", 128, 1536, 7168), ("Q4_K", 128, 512, 4096),
    ("Q4_K", 32, 16, 256), ("IQ3_XXS", 32, 16, 256), ("IQ2_S", 32, 16, 256),
    ("Q4_K", 32, 48, 768), ("Q4_K", 32, 1024, 512), ("Q4_K", 32, 1024, 1536),
    ("Q4_K", 128, 14336, 4096), ("Q4_K", 128, 4096, 14336), ("IQ4_XS", 128, 5120, 17408), ("Q4_K", 256, 8192, 8192),
    ("MXFP4", 256, 14336, 4096), ("Q8_0", 256, 14336, 4096), ("Q4_K", 512, 14336, 4096),
    # Small-block non-256-aligned K -> RDNA4 k_f16 / RDNA3 bk=32 & bk=64 (incl. tiny K=32/64/96)
    ("Q8_0", 16, 64, 32), ("MXFP4", 16, 64, 32), ("NVFP4", 16, 64, 64), ("IQ4_NL", 16, 64, 64),
    ("Q8_0", 32, 64, 96), ("MXFP4", 32, 64, 96),
    ("Q8_0", 128, 2048, 288), ("Q8_0", 128, 4096, 896), ("IQ4_NL", 128, 2048, 576),
    ("MXFP4", 128, 2880, 2880), ("MXFP4", 256, 5760, 2880), ("MXFP4", 64, 1024, 1056),
    ("NVFP4", 128, 2048, 320), ("NVFP4", 128, 4096, 896),
  ):
    _add_qlinear(qn, m, n, k, dtypes.float16)
  # Zero-row x stress on RDNA4 FP8 dense GEMM (bk=128 & bk=64)
  _add_qlinear("Q4_K", 128, 4096, 4096, dtypes.float16, zero_row=True)
  _add_qlinear("MXFP4", 1024, 4096, 4096, dtypes.float16, zero_row=True)

  # 2A. MoE Decode across ALL 16 quants (OLMoE/Moonlight/Qwen-MoE shape E64 k8 1024x2048)
  for qn in _ALL_QUANTS: _add_moe(qn, 64, 8, 1024, 2048)

  # 2B. Real-world MoE LLM + contrived topologies (gate/up x_share=topk, down x_share=1, E=1..512, odd N, multi-token T=2/3/4)
  for qn, ne, tk, mn, mk, t_t, dn in (
    ("Q4_K", 1, 1, 1024, 2048, 1, False),       # Contrived degenerate E=1, topk=1
    ("Q4_K", 8, 2, 14336, 4096, 1, False),      # Mixtral-8x7B gate/up
    ("Q4_K", 8, 2, 4096, 14336, 1, True),       # Mixtral-8x7B down
    ("Q4_K", 16, 1, 8192, 5120, 1, False),      # Llama-4-Scout (topk=1!)
    ("MXFP4", 32, 4, 2880, 2880, 1, False),     # GPT-OSS-20B (non-256 K!)
    ("MXFP4", 128, 4, 2880, 2880, 1, True),     # GPT-OSS-120B down
    ("Q4_K", 64, 8, 2048, 4096, 1, False),      # Standard MoE 2048x4096
    ("IQ4_XS", 64, 8, 2048, 4096, 1, True),     # Standard MoE down
    ("Q4_K", 128, 8, 768, 2048, 1, False),      # Qwen3-30B-A3B / Qwen3.6-35B-A3B gate/up
    ("Q4_K", 128, 8, 1536, 2048, 1, False),     # Qwen3-30B-A3B fused gate_up
    ("Q4_K", 128, 8, 2048, 768, 1, True),       # Qwen3-30B-A3B down
    ("IQ4_XS", 128, 8, 1536, 4096, 1, False),   # Qwen3-235B-A22B gate/up
    ("IQ4_XS", 128, 8, 4096, 1536, 1, True),    # Qwen3-235B-A22B down
    ("Q4_K", 256, 8, 1024, 3584, 1, False),     # DeepSeek-V3 / GLM-4.7 (E=256)
    ("IQ3_XXS", 384, 8, 1024, 2048, 1, False),  # Kimi-K2 (E=384)
    ("Q4_K", 512, 8, 512, 1024, 1, False),      # Max supported E=512
    ("Q4_K", 6, 3, 77, 1280, 1, False),         # Contrived odd N=77, ragged K=1280, E=6, topk=3
    ("IQ4_XS", 64, 8, 2048, 512, 1, False),     # Small K MoE
    ("Q4_K", 64, 8, 1024, 2048, 2, False),      # Multi-token MoE decode (tok=16 -> rpw_pre=4!)
    ("Q4_K", 64, 8, 1024, 2048, 4, True),       # Multi-token MoE down (tok=32)
  ):
    _add_moe(qn, ne, tk, mn, mk, t_tok=t_t, down_proj=dn)

  # 2C. MoE Prefill (RDNA4 3-kernel FP8 WMMA pipeline for all 11 OTF + k_direct rpw_pre=4 for non-OTF / RDNA3 + contrived shapes)
  for qn in _OTF_FP8_QUANTS: _add_moe(qn, 64, 8, 1024, 2048, t_tok=128)
  for qn in _NON_OTF_QUANTS: _add_moe(qn, 64, 8, 1024, 2048, t_tok=32)
  for qn, ne, tk, mn, mk, t_t, dn in (
    ("Q4_K", 64, 8, 1024, 2048, 16, False),     # Minimum T=16 MoE FP8 threshold
    ("Q4_K", 16, 3, 64, 256, 17, False),        # Contrived min N=64, K=256, prime T=17, odd topk=3
    ("Q4_K", 24, 5, 704, 1280, 33, False),      # Contrived odd multiples N=704, K=1280, T=33
    ("Q4_K", 64, 8, 1024, 2048, 512, False),    # Large T=512 MoE prefill
    ("Q4_K", 64, 8, 2048, 1024, 128, True),     # Down-proj MoE prefill (x_share=1)
    ("Q4_K", 128, 8, 768, 2048, 128, False),    # Qwen3-30B-A3B prefill
    ("Q4_K", 256, 8, 1024, 2048, 64, False),    # DeepSeek-V3 E=256 prefill
    ("IQ3_XXS", 384, 8, 1024, 2048, 64, False), # Kimi-K2 E=384 prefill
    ("Q4_K", 512, 8, 512, 1024, 32, False),     # Max E=512 MoE prefill
    ("Q8_0", 64, 8, 1024, 384, 64, False),      # k_align=128 Q8_0 MoE FP8
    ("MXFP4", 64, 8, 1024, 640, 64, False),     # k_align=128 MXFP4 MoE FP8
    ("MXFP4", 32, 4, 2880, 2880, 64, False),    # GPT-OSS-20B prefill (non-128 K -> k_direct!)
  ):
    _add_moe(qn, ne, tk, mn, mk, t_tok=t_t, down_proj=dn)
  # Skewed (realistic Zipfian hot-expert), single-last-expert (binary search stress), & zero-row x MoE prefill
  _add_moe("Q4_K", 64, 8, 1024, 2048, t_tok=128, route_mode="skewed")
  _add_moe("IQ4_XS", 128, 8, 1024, 2048, t_tok=128, route_mode="skewed")
  _add_moe("Q4_K", 512, 8, 512, 1024, t_tok=64, route_mode="single_last")
  _add_moe("Q4_K", 64, 8, 1024, 2048, t_tok=128, zero_row=True)

  # 3. Dense GEMV across ALL 3 dtypes (f16, bf16, f32), ALL Ops.WHERE branches & contrived odd/prime shapes
  for w_dt, m, n, k in (
    # f16: fdot2_1t (N>=2048/1024/<1024/odd), lds_mt (tok=2..8, N%16==0 vs 8), k_base (K%256!=0, tok=11/15, vc=1), vocab
    (dtypes.float16, 1, 4096, 4096), (dtypes.float16, 1, 14336, 4096), (dtypes.float16, 1, 4096, 14336),
    (dtypes.float16, 1, 3072, 8192), (dtypes.float16, 1, 1024, 4096), (dtypes.float16, 1, 512, 4096),
    (dtypes.float16, 1, 1, 1024), (dtypes.float16, 1, 17, 160), (dtypes.float16, 1, 63, 2048),
    (dtypes.float16, 1, 1025, 2560), (dtypes.float16, 1, 1026, 2048), (dtypes.float16, 1, 128256, 4096),
    (dtypes.float16, 1, 4096, 896), (dtypes.float16, 1, 4096, 1152), (dtypes.float16, 1, 2048, 384),
    (dtypes.float16, 1, 1024, 96), (dtypes.float16, 1, 1024, 320), (dtypes.float16, 1, 1024, 576),
    (dtypes.float16, 2, 4096, 4096), (dtypes.float16, 3, 2048, 2048), (dtypes.float16, 4, 4096, 4096),
    (dtypes.float16, 7, 4096, 4096), (dtypes.float16, 8, 4096, 4096), (dtypes.float16, 4, 1032, 2048),
    (dtypes.float16, 4, 512, 4096), (dtypes.float16, 11, 4096, 4096), (dtypes.float16, 15, 2048, 2048),
    # bf16: decode, spec-decode, FFN, router, odd/non-256 K, val_chunk=1, vocab
    (dtypes.bfloat16, 1, 4096, 4096), (dtypes.bfloat16, 1, 14336, 4096), (dtypes.bfloat16, 1, 4096, 14336),
    (dtypes.bfloat16, 1, 2304, 896), (dtypes.bfloat16, 1, 63, 160), (dtypes.bfloat16, 1, 1024, 320),
    (dtypes.bfloat16, 1, 128, 4096), (dtypes.bfloat16, 4, 4096, 4096), (dtypes.bfloat16, 13, 2048, 2048),
    (dtypes.bfloat16, 1, 128256, 4096),
    # f32: router, dense, odd/non-128 K (val_chunk=1), multi-token
    (dtypes.float32, 1, 4096, 4096), (dtypes.float32, 1, 128, 4096), (dtypes.float32, 1, 256, 7168),
    (dtypes.float32, 1, 63, 96), (dtypes.float32, 1, 1024, 320), (dtypes.float32, 4, 4096, 4096), (dtypes.float32, 7, 2048, 2048),
  ):
    _add_dense(w_dt, m, n, k)

  # 4. Flash Attention Prefill (all GQA 1..8, all head dims 64..512, smallm M=32, qm=1, qm=2 M>=512, ds2, contrived M/ragged/B/qfe)
  if not cdna:
    fa_pre_complete: list[tuple[int, int, int, int, int, int, int | None, int]] = [
      # (H, H_KV, M, N_phys, D, B, valid_len, qfe)
      # Standard & smallm (M=32) across D=64, 128, plus smallm n_full_r==0 & q_start_from_end=0
      (32, 8, 32, 2048, 128, 1, None, 1),    # Llama-3 8B smallm
      (32, 8, 32, 512, 64, 1, None, 1),      # Llama-3.2-1B D=64 smallm
      (32, 8, 32, 128, 128, 1, 33, 1),       # smallm (nb=4) with n_full_r==0!
      (32, 8, 32, 256, 128, 1, 100, 0),      # smallm with q_start_from_end=0!
      (32, 8, 32, 64, 128, 1, 33, 1),        # Contrived M=32 N<128 ragged valid=33 -> k_gen fallback!
      # Every GQA ratio G=1, 2, 3, 4, 5, 6, 7, 8
      (32, 32, 256, 2048, 128, 1, None, 1),  # G=1 MHA
      (16, 8, 256, 2048, 128, 1, None, 1),   # G=2 Qwen3-1.7B
      (24, 8, 256, 2048, 128, 1, None, 1),   # G=3 Llama-3.2-3B
      (32, 8, 256, 2048, 128, 1, None, 1),   # G=4 Llama-3 8B
      (40, 8, 256, 2048, 128, 1, None, 1),   # G=5 Qwen3-14B / Phi-4
      (24, 4, 256, 2048, 128, 1, None, 1),   # G=6 D=128
      (28, 4, 256, 2048, 128, 1, None, 1),   # G=7 Qwen2.5-7B
      (64, 8, 256, 2048, 128, 1, None, 1),   # G=8 Llama-3 70B / Qwen3-32B
      # M=64, 96 (contrived), 128, 160 (contrived), 512, 544 (contrived qm=2!), 1024
      (32, 8, 64, 2048, 128, 1, None, 1),
      (24, 8, 96, 1024, 128, 1, 777, 1),     # Contrived M=96, ragged valid=777
      (32, 8, 128, 2048, 128, 1, None, 1),
      (28, 4, 160, 1024, 128, 1, 513, 1),    # Contrived G=7, M=160, ragged valid=513
      (32, 8, 512, 2048, 128, 1, None, 1),   # qm=2 D=128
      (32, 8, 544, 2048, 128, 1, None, 1),   # Contrived qm=2 odd m_qm_tot=17!
      (32, 8, 1024, 2048, 128, 1, None, 1),  # qm=2 large M
      (32, 8, 512, 2048, 64, 1, None, 1),    # qm=2 D=64
      (64, 8, 512, 4096, 128, 1, None, 1),   # 70B long prefill
      # Wide head dims: D=64, 192, 256 (G=2,4,6), 320, 384 (G=2 fits RDNA3 too!), and D=448/512 on RDNA4
      (32, 8, 256, 2048, 64, 1, None, 1),
      (16, 4, 256, 2048, 192, 1, None, 1),   # D=192 DeepSeek QK
      (24, 4, 256, 2048, 192, 1, None, 1),   # D=192 G=6 -> RDNA4 ds2 n_r2=1!
      (16, 8, 256, 2048, 256, 1, None, 1),   # D=256 G=2 Gemma2-9B
      (16, 4, 256, 2048, 256, 1, None, 1),   # D=256 G=4 Qwen3.5
      (24, 4, 256, 2048, 256, 1, None, 1),   # D=256 G=6 Qwen3.8-27B (RDNA4 ds2 is_g6!)
      (16, 4, 32, 2048, 256, 1, None, 1),    # D=256 M=32
      (16, 4, 256, 2048, 320, 1, None, 1),   # D=320 (RDNA4 ds2 d_blks=5)
      (8, 4, 256, 2048, 384, 1, None, 1),    # D=384 G=2 (RDNA4 ds2 & RDNA3 wd=2 wph=1)
      # Chunked prefill (ragged valid_len, q_start_from_end=0) & Multi-batch (B=2, B=3 odd, B=4) & TP-sharded (H_KV=1)
      (32, 8, 256, 2048, 128, 1, 1500, 1),   # Ragged valid_len
      (32, 8, 256, 2048, 128, 1, 1024, 0),   # Chunked q_start_from_end=0 (symbolic path!)
      (16, 4, 96, 1024, 128, 1, 317, 0),     # Contrived unaligned q_start=317, M=96, qfe=0!
      (32, 8, 256, 2048, 128, 2, None, 1),   # B=2 batched prefill
      (12, 4, 96, 512, 128, 3, 333, 1),      # Contrived odd B=3, G=3, M=96, ragged valid=333!
      (16, 4, 128, 1024, 128, 4, None, 1),   # B=4 batched prefill
      (8, 1, 256, 2048, 128, 1, None, 1),    # TP8 single KV head
      (8, 1, 512, 1024, 128, 1, None, 1),    # RDNA4 qm=2 low-occupancy w_per_head=1 fallback
    ]
    if target[0] == 12:
      fa_pre_complete += [
        (16, 4, 128, 2048, 384, 1, None, 1), # D=384 G=4 RDNA4 ds2
        (16, 4, 128, 1024, 448, 1, None, 1), # Contrived odd d_blks=7 D=448 RDNA4 ds2
        (16, 4, 256, 2048, 512, 1, None, 1), # D=512 RDNA4 ds2
        (8, 2, 32, 1024, 512, 1, None, 1),   # D=512 M=32 RDNA4 ds2
      ]
    for fh, fhkv, fm, fn, fd, b, vl, qfe in fa_pre_complete:
      _add_fa_pre(fh, fhkv, fm, fn, fd, b=b, valid_len=vl, q_start_from_end=qfe)
    # Adversarial online softmax modes: spike (+16.5 fires r_grow), lazy (+13.5 high fp16 P no-rescale), neg (-18 -> -3)
    for fh, fhkv, fm, fn, fd, sm in (
      (32, 8, 32, 512, 128, "spike"), (32, 8, 256, 512, 128, "spike"),
      (32, 8, 512, 1024, 128, "spike"), (24, 4, 256, 512, 256, "spike"),
      (32, 8, 256, 512, 128, "lazy"), (32, 8, 256, 512, 128, "neg"),
    ):
      _add_fa_pre(fh, fhkv, fm, fn, fd, score_mode=sm)

  # 5. Flash Attention Decode (all GQA 1..8, all D 64..512 incl. 448, ctx 64..32768 + ragged + offset + batched B=3/4/8/16)
  for fh, fhkv, ctx, fd, b, vl, voff in (
    # Every GQA ratio G=1..8
    (32, 32, 2048, 128, 1, None, 0),    # G=1 MHA
    (16, 8, 2048, 128, 1, None, 0),     # G=2 Qwen3-1.7B
    (24, 8, 2048, 128, 1, None, 0),     # G=3 Llama-3.2-3B
    (32, 8, 2048, 128, 1, None, 0),     # G=4 Llama-3 8B
    (40, 8, 2048, 128, 1, None, 0),     # G=5 Qwen3-14B
    (24, 4, 2048, 128, 1, None, 0),     # G=6 D=128
    (28, 4, 2048, 128, 1, None, 0),     # G=7 Qwen2.5-7B
    (64, 8, 2048, 128, 1, None, 0),     # G=8 Llama-3 70B
    # Every head dim D=64, 128, 192, 256, 320, 384, 448, 512 (exercises waves/gs/lpt/epl branches!)
    (32, 8, 2048, 64, 1, None, 0),      # D=64 (lpt=8, epl=2)
    (14, 2, 2048, 64, 1, None, 0),      # Qwen2.5-0.5B D=64 G=7
    (16, 4, 2048, 192, 1, None, 0),     # D=192 (gs=1, epl=2)
    (24, 4, 2048, 256, 1, None, 0),     # D=256 G=6 Qwen3.8-27B
    (16, 8, 2048, 256, 1, None, 0),     # D=256 G=2 Gemma2-9B
    (16, 2, 2048, 256, 1, None, 0),     # D=256 G=8 (high b1 -> waves=4!)
    (16, 4, 2048, 320, 1, None, 0),     # D=320 (epl=2)
    (16, 4, 2048, 384, 1, None, 0),     # D=384 (epl=4)
    (16, 4, 2048, 448, 1, None, 0),     # Contrived odd d_blks=7 D=448 (epl=2)
    (16, 4, 2048, 512, 1, None, 0),     # D=512 (epl=4, waves=4)
    (16, 2, 2048, 512, 1, None, 0),     # D=512 G=8 (max b1 -> waves=2!)
    # Context lengths: first-token, C=1 full, live_chunks=1 < C, contrived ragged boundary (37, 63, 65), 512..32768 + valid_kv_offset=1/3
    (32, 8, 64, 128, 1, 1, 0),          # First token (valid=1, C=1)
    (32, 8, 64, 128, 1, 64, 0),         # C=1 full block (n_full=1, n_tail=0)
    (32, 8, 512, 128, 1, 1, 0),         # live_chunks=1 < C=8!
    (8, 8, 2048, 64, 1, 65, 0),         # total_steps(2) < live_chunks(3) empty chunk!
    (32, 8, 128, 128, 1, 37, 0),        # Sub-block ragged tail
    (24, 4, 128, 128, 1, 63, 0),        # Boundary 64-1
    (24, 4, 128, 128, 1, 65, 0),        # Boundary 64+1
    (32, 8, 512, 128, 1, None, 0),
    (32, 8, 2048, 128, 1, 2034, 1),     # Ragged + valid_kv_offset=1
    (16, 4, 1024, 64, 1, 517, 3),       # Contrived valid_kv_offset=3
    (32, 8, 4096, 128, 1, None, 0),
    (32, 8, 8192, 128, 1, None, 0),
    (32, 8, 8192, 128, 1, 8173, 0),     # Long ragged
    (32, 8, 16384, 128, 1, None, 0),    # 16K context
    (32, 8, 32768, 128, 1, None, 0),    # 32K context
    (24, 4, 8192, 256, 1, None, 0),     # 8K Qwen3.8-27B
    # Batched decode (odd B=3, B=4, 8, 16) & TP8 single KV head
    (15, 3, 1024, 128, 3, 777, 0),      # Contrived odd B=3, H_KV=3, G=5, ragged 777
    (32, 8, 2048, 128, 4, None, 0),
    (32, 8, 2048, 128, 8, None, 0),
    (16, 4, 1024, 128, 16, None, 0),
    (8, 1, 4096, 128, 1, None, 0),
  ):
    _add_fa_dec(fh, fhkv, ctx, fd, b=b, valid_len=vl, valid_kv_offset=voff)

  # 6. Gated Delta Net & KDA (WMMA + scalar, GDN ak=1 + KDA ak=K, D=32..256, rectangular K!=V, odd H/B/T, sp=0/1)
  for gh, gt, gk, gv, ak, b, sp in (
    # Decode T=1 (scalar): Qwen3.5 0.8B/4B/27B, Kimi-Linear KDA, D=64/128/256, batched B=4, odd H=7
    (16, 1, 128, 128, 1, 1, 1),
    (32, 1, 128, 128, 1, 1, 1),
    (48, 1, 128, 128, 1, 1, 1),
    (64, 1, 128, 128, 128, 1, 1),       # KDA decode
    (32, 1, 64, 64, 1, 1, 1),
    (16, 1, 256, 256, 1, 1, 1),
    (32, 1, 128, 128, 1, 4, 1),         # Batched decode B=4
    # Small multi-token scalar (spec decode T=3, 4, 7, 8 < 16) & non-WMMA dims (K=32, K=96, V=16/48)
    (7, 3, 128, 128, 1, 1, 1),          # Contrived odd H=7, T=3
    (32, 4, 128, 128, 1, 1, 1),
    (32, 8, 128, 128, 128, 1, 1),
    (16, 32, 32, 16, 1, 1, 1),          # k_blks=1 rectangular V=16 -> scalar
    (16, 32, 96, 48, 1, 1, 1),          # k_blks=3 odd, v_tiles%8!=0 -> scalar
    (16, 32, 128, 48, 1, 1, 1),         # v_tiles%8!=0 -> scalar
    # WMMA GDN prefill: k_blks=2/4/6/8 (K=64/128/192/256), T=16/17/20/33/64/128/256/512, start_pos=0 reset, B=3/4, rectangular K!=V
    (16, 16, 128, 128, 1, 1, 1),
    (7, 17, 128, 128, 1, 1, 1),         # Contrived prime H=7, prime T=17!
    (16, 20, 128, 128, 1, 1, 1),        # Non-16-multiple T tail!
    (16, 33, 64, 128, 1, 3, 0),         # Contrived odd B=3, T=33, rectangular K=64 V=128, sp=0!
    (16, 64, 128, 128, 1, 1, 1),
    (32, 64, 128, 128, 1, 1, 0),        # start_pos=0 state reset!
    (48, 128, 128, 128, 1, 1, 1),       # Qwen3.5/3.6-27B prefill
    (32, 256, 128, 128, 1, 1, 1),
    (16, 512, 128, 128, 1, 1, 1),
    (16, 64, 64, 64, 1, 1, 1),          # k_blks=2 (k_split=2)
    (16, 64, 192, 192, 1, 1, 1),        # k_blks=6 (kt_w=3)
    (16, 64, 256, 256, 1, 1, 1),        # k_blks=8 (sup_ch=2)
    (16, 64, 128, 256, 1, 1, 1),        # Rectangular K=128, V=256
    (16, 64, 128, 64, 1, 1, 1),         # Rectangular K=128, V=64
    (16, 64, 128, 128, 1, 4, 1),        # Batched WMMA B=4
    # WMMA KDA prefill (alpha_k == K): K=64, 128, 192, 256, start_pos=0, prime T=19
    (16, 64, 64, 64, 64, 1, 1),
    (16, 19, 128, 128, 128, 1, 1),      # Contrived prime T=19 KDA!
    (16, 64, 128, 128, 128, 1, 1),
    (32, 128, 128, 128, 128, 1, 0),
    (16, 64, 192, 192, 192, 1, 1),
    (16, 64, 256, 256, 256, 1, 1),      # k_blks=8 KDA (sup_ch=1!)
  ):
    _add_gd(gh, gt, gk, ak, b=b, gd_v=gv, start_pos=sp)
  # Partial 2nd super-chunk (n_ch < sup_ch + tail) with wide fast+slow decay alpha in [0.15, 0.99]
  for gh, gt, gk, ak in ((16, 77, 128, 1), (16, 45, 128, 128), (16, 37, 256, 1), (16, 37, 256, 256)):
    _add_gd(gh, gt, gk, ak, wide_alpha=True)

  # 7. Fused mHC Coefficients (decode/spec/prefill + non-512 multi-iter tails + zero-flat & extreme mix stability)
  for t_h, feats, iters in (
    (1, 32, 1), (1, 4096, 2), (1, 16384, 2), (1, 28672, 20), (3, 96, 3), (4, 516, 5), (4, 4100, 3), (4, 8192, 3),
    (17, 1536, 4), (32, 256, 1), (32, 4096, 2), (128, 16384, 5), (512, 16384, 2), (1024, 28672, 20),
  ):
    _add_hc(t_h, feats, iters)
  _add_hc(4, 516, 5, zero_flat=True)
  _add_hc(4, 4100, 5, large_mix=True)

  return entries

_CATEGORY_ORDER: tuple[str, ...] = (
  "quant_gemv_decode", "quant_gemv_batch", "quant_gemm_prefill", "moe_decode", "moe_prefill",
  "dense_gemv", "flash_attn_prefill", "flash_attn_decode", "gated_delta", "hc_coeffs",
)

def _op_category(name:str) -> str:
  if name.startswith("quant_gquant_"): return "quant_gemv_decode"
  if name.startswith("quant_gemv_"):
    if (m := re.search(r"_(\d+)x\d+x\d+", name)) is not None and int(m.group(1)) >= 4: return "quant_gemv_batch"
    return "quant_gemv_decode"
  for pfx, cat in (("quant_gemm_", "quant_gemm_prefill"), ("moe_gemv_", "moe_decode"), ("moe_prefill_", "moe_prefill"),
                   ("dense_gemv_", "dense_gemv"), ("flash_attn_prefill_", "flash_attn_prefill"),
                   ("flash_attn_decode_", "flash_attn_decode"), ("gated_delta_", "gated_delta"), ("hc_coeffs_", "hc_coeffs")):
    if name.startswith(pfx): return cat
  return "other"

def _geomean(xs:list[float]) -> float:
  pos = [x for x in xs if x > 0]
  return math.exp(sum(math.log(x) for x in pos) / len(pos)) if pos else 0.0

def _print_summary(results:list[BenchResult], peak_bw:float, peak_tf:float,
                   baseline:dict[str, float]|None=None, gpu_name:str="", mode:str="", elapsed_s:float=0.0, compile_s:float=0.0) -> None:
  if not results: return
  by_cat: dict[str, list[BenchResult]] = {}
  for r in results: by_cat.setdefault(_op_category(r.name), []).append(r)
  cats = [c for c in _CATEGORY_ORDER if c in by_cat] + [c for c in by_cat if c not in _CATEGORY_ORDER]
  has_cmp = baseline is not None and any(r.name in baseline for r in results)
  cmp_hdr = f" {'Speedup':>9}" if has_cmp else ""
  print(f"\n{'Category':<24} {'Ops':>4} {'Geomean (us)':>13}{cmp_hdr} {'Total (ms)':>11} {'Mean GB/s':>10} {'Mean %BW':>9} "
        f"{'Mean TF':>9} {'Mean %TF':>9}", flush=True)
  width = 107 if has_cmp else 97
  print("-" * width, flush=True)
  md_rows: list[str] = []
  def _fmt_row(label:str, rs:list[BenchResult]) -> str:
    gm_us = _geomean([r.median_us for r in rs])
    tot_ms = sum(r.median_us for r in rs) / 1000.0
    bw_rs = [r for r in rs if r.gb_s > 0]
    tf_rs = [r for r in rs if r.tflops > 0]
    mean_bw = statistics.mean([r.gb_s for r in bw_rs]) if bw_rs else 0.0
    mean_bwp = statistics.mean([r.bw_pct for r in bw_rs]) if (bw_rs and peak_bw > 0) else 0.0
    mean_tf = statistics.mean([r.tflops for r in tf_rs]) if tf_rs else 0.0
    mean_tfp = statistics.mean([r.tflops_pct for r in tf_rs]) if (tf_rs and peak_tf > 0) else 0.0
    cmp_cell, md_cmp = "", ""
    if has_cmp and baseline is not None:
      ratios = [baseline[r.name] / r.median_us for r in rs if r.name in baseline and r.median_us > 0 and baseline[r.name] > 0]
      if ratios:
        sp = _geomean(ratios)
        pct = (sp - 1.0) * 100.0
        s_raw = f"{pct:+8.1f}%"
        cmp_cell = " " + colored(s_raw, "green" if pct >= 2.0 else "red" if pct <= -2.0 else "white")
        md_cmp = f" {pct:+.1f}% |"
      else:
        cmp_cell, md_cmp = f" {'-':>9}", " - |"
    bwp_s = f"{mean_bwp:>8.1f}%" if (bw_rs and peak_bw > 0) else f"{'-':>9}"
    tfp_s = f"{mean_tfp:>8.1f}%" if (tf_rs and peak_tf > 0) else f"{'-':>9}"
    md_rows.append(f"| `{label}` | {len(rs)} | {gm_us:.1f} |{md_cmp} {tot_ms:.2f} | {mean_bw:.1f} | "
                   f"{f'{mean_bwp:.1f}%' if bw_rs and peak_bw > 0 else '-'} | {mean_tf:.2f} | "
                   f"{f'{mean_tfp:.1f}%' if tf_rs and peak_tf > 0 else '-'} |")
    return f"{label:<24} {len(rs):>4} {gm_us:>13.1f}{cmp_cell} {tot_ms:>11.2f} {mean_bw:>10.1f} {bwp_s} {mean_tf:>9.2f} {tfp_s}"
  for cat in cats: print(_fmt_row(cat, by_cat[cat]), flush=True)
  print("-" * width, flush=True)
  print(_fmt_row("OVERALL", results), flush=True)
  if has_cmp and baseline is not None:
    diffs = sorted(((baseline[r.name] / r.median_us, r.name, baseline[r.name], r.median_us)
                    for r in results if r.name in baseline and r.median_us > 0 and baseline[r.name] > 0), reverse=True)
    wins = [d for d in diffs[:5] if d[0] >= 1.02]
    regs = [d for d in reversed(diffs[-5:]) if d[0] <= 0.98]
    if wins:
      print("\nTop speedups:", flush=True)
      for sp, nm, b_us, c_us in wins:
        print(f"  {colored(f'{(sp - 1) * 100:+6.1f}%', 'green')}  {nm:<54} {b_us:>8.1f} -> {c_us:>8.1f} us", flush=True)
    if regs:
      print("\nTop regressions:", flush=True)
      for sp, nm, b_us, c_us in regs:
        print(f"  {colored(f'{(sp - 1) * 100:+6.1f}%', 'red')}  {nm:<54} {b_us:>8.1f} -> {c_us:>8.1f} us", flush=True)
  if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
    cmp_th = " Speedup |" if has_cmp else ""
    cmp_sep = " ---: |" if has_cmp else ""
    md = [
      f"### slopkernels benchmark ({gpu_name}, {len(results)} ops in {elapsed_s:.1f}s, compile {compile_s:.1f}s)",
      f"| Category | Ops | Geomean (us) |{cmp_th} Total (ms) | Mean GB/s | Mean %BW | Mean TF | Mean %TF |",
      f"| --- | ---: | ---: |{cmp_sep} ---: | ---: | ---: | ---: | ---: |",
      *md_rows, "",
    ]
    with open(summary_path, "a", encoding="utf-8") as f: f.write("\n".join(md))

def build_benchmarks(dev:str) -> list[tuple[str, int, int, SetupFn]]:
  dev = Device.canonicalize(dev)
  ws = _BenchWorkspace(dev)
  def _wrap(sfn:FastSetupFn, sp:KernelSpec) -> SetupFn:
    def _setup() -> tuple[Callable[[], Tensor], VerifyFn]:
      raw_args, ver = sfn()
      return (lambda: _krun(sp.kname, sp.out_shape, dev, *raw_args, axis=None, **dict(sp.kw))), ver
    return _setup
  return [(name, io_b, flops, _wrap(setup_fn, sp)) for name, io_b, flops, setup_fn, sp in _build_benchmark_entries(dev, ws)]

def main() -> None:
  ap = argparse.ArgumentParser(description="Exhaustive adversarial LLM slopkernels benchmark & correctness suite on AMD GPUs")
  ap.add_argument("--warmup", type=int, default=2)
  ap.add_argument("--iters", type=int, default=5)
  ap.add_argument("--filter", type=str, default="", help="Regex filter on op names")
  ap.add_argument("--jobs", type=int, default=0, help="Parallel compile workers (0=auto from PARALLEL/CPU count)")
  ap.add_argument("--device", type=str, default="", help="Target device override (e.g. AMD:0, AMD:1)")
  ap.add_argument("--no-verify", action="store_true")
  ap.add_argument("--flush-mb", type=int, default=256)
  ap.add_argument("--json", type=str, default="", help="Save per-op results to JSON")
  ap.add_argument("--compare", type=str, default="", help="Compare against a baseline JSON file from --json")
  ap.add_argument("-q", "--quiet", action="store_true", help="Print only the summary speed report (omit per-op rows)")
  args = ap.parse_args()

  baseline: dict[str, float] | None = None
  if args.compare:
    with open(args.compare, encoding="utf-8") as f: raw_b = json.load(f)
    rows_b = raw_b["results"] if isinstance(raw_b, dict) else raw_b
    baseline = {r["name"]: float(r["median_us"]) for r in rows_b}

  dev = Device.canonicalize(args.device or Device.DEFAULT)
  target = getattr(Device[dev], "target", None)
  gpu_name, cus, peak_bw, peak_tf = _peak_specs(dev)
  t_start = time.perf_counter()
  ws = _BenchWorkspace(dev)
  pat = re.compile(args.filter) if args.filter else None
  all_entries = _build_benchmark_entries(dev, ws)
  entries = [e for e in all_entries if pat is None or pat.search(e[0])]

  jobs = args.jobs if args.jobs > 0 else (PARALLEL.value if PARALLEL.value > 0 else 1)
  n_compiled, t_compile = _precompile_specs([e[4] for e in entries], dev, jobs=jobs)

  flush_fn = _make_cache_flusher(args.flush_mb, dev)
  peak_str = f"{gpu_name} ({cus} CU, {peak_bw:.0f} GB/s, {peak_tf:.1f} TF)" if peak_bw > 0 else f"target={target}"
  print(f"slopkernels LLM benchmark | DEV={dev} | {peak_str} | ops={len(entries)} jobs={jobs} "
        f"warmup={args.warmup} iters={args.iters} flush={args.flush_mb}MB verify={not args.no_verify}", flush=True)
  print(f"Compiled {n_compiled} unique kernels in {t_compile:.1f}s.", flush=True)
  if not args.quiet:
    print(f"{'Op':<56} {'Median (us)':>12} {'Min (us)':>10} {'GB/s':>9} {'%BW':>7} {'TFLOPS':>9} {'%TF':>7}", flush=True)
    print("-" * 116, flush=True)
  results: list[BenchResult] = []
  for name, io_bytes, flops, setup_fn, spec in entries:
    raw_args, verify_fn = setup_fn()
    med_us, min_us = _time_spec(spec, raw_args, None if args.no_verify else verify_fn, args.warmup, args.iters, flush_fn, ws, dev)
    gb_s = (io_bytes / 1e9) / (med_us / 1e6) if io_bytes > 0 and med_us > 0 else 0.0
    tflops = (flops / 1e12) / (med_us / 1e6) if flops > 0 and med_us > 0 else 0.0
    bw_pct, tf_pct = (100.0 * gb_s / peak_bw if peak_bw > 0 else 0.0), (100.0 * tflops / peak_tf if peak_tf > 0 else 0.0)
    r = BenchResult(name=name, median_us=med_us, min_us=min_us, gb_s=gb_s, bw_pct=bw_pct, tflops=tflops, tflops_pct=tf_pct)
    results.append(r)
    if not args.quiet:
      bw_str = f"{r.gb_s:>9.1f} {bw_pct:>6.1f}%" if peak_bw > 0 else f"{r.gb_s:>9.1f} {'-':>7}"
      tf_str = f"{r.tflops:>9.2f} {tf_pct:>6.1f}%" if peak_tf > 0 and flops > 0 else f"{r.tflops:>9.2f} {'-':>7}"
      if peak_bw > 0 and (peak_tf <= 0 or flops <= 0 or bw_pct >= tf_pct):
        bw_str = colored(bw_str, "green" if bw_pct >= 85 else "yellow" if bw_pct >= 70 else "red")
      elif peak_tf > 0 and flops > 0:
        tf_str = colored(tf_str, "green" if tf_pct >= 70 else "yellow" if tf_pct >= 40 else "red")
      print(f"{r.name:<56} {r.median_us:>12.1f} {r.min_us:>10.1f} {bw_str} {tf_str}", flush=True)
  if not args.quiet: print("-" * 116, flush=True)
  elapsed_s = time.perf_counter() - t_start
  _print_summary(results, peak_bw, peak_tf, baseline=baseline, gpu_name=gpu_name, elapsed_s=elapsed_s, compile_s=t_compile)
  print(f"\nBenchmarked & verified {len(results)} LLM ops in {elapsed_s:.1f}s (compile {t_compile:.1f}s).", flush=True)
  if args.json:
    with open(args.json, "w") as f: json.dump([r.__dict__ for r in results], f, indent=2)

if __name__ == "__main__":
  from slopkernels.bench import main as _main
  _main()
