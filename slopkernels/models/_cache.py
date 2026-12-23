from __future__ import annotations
from typing import Callable
import hashlib, pathlib, zlib
from tinygrad import Tensor, UOp
from tinygrad.engine.jit import _TinyJit
from tinygrad.helpers import CACHELEVEL, diskcache_get, diskcache_put, to_tuple, unwrap
from tinygrad.uop.ops import Ops
from tinygrad.uop.uir import parse_uir, render_uir
import slopkernels

_MODELS_KEY = tuple(hashlib.sha256(p.read_bytes()).digest() for p in sorted(pathlib.Path(__file__).resolve().parent.glob("*.py")))

def gguf_file_sig(gguf:str|pathlib.Path, entries:dict[str, tuple[Tensor, tuple[int, ...], int]]) -> tuple:
  paths = sorted({u.device.removeprefix("DISK:") for dt, _, _ in entries.values()
                  if isinstance((u := dt.uop.buf_uop).device, str) and u.device.startswith("DISK:")}) or [str(pathlib.Path(gguf).resolve())]
  return tuple((p, (st := pathlib.Path(p).stat()).st_size, st.st_mtime_ns) for p in paths)

def jit_cache_key(cache_id:tuple, arch_name:str, max_context:int, chunk_sizes:tuple[int, ...], dev:str|tuple[str, ...], arch:int) -> str:
  raw = repr((cache_id, arch_name, max_context, chunk_sizes, dev, arch, slopkernels._UIR_KEY, _MODELS_KEY))
  return hashlib.sha256(raw.encode()).hexdigest()

def jit_cache_save(key:str, jits:dict[int, _TinyJit], named_bufs:dict[str, UOp]) -> None:
  if CACHELEVEL < 2 or not all(j.captured is not None for j in jits.values()): return
  caps = {k: unwrap(j.captured) for k, j in jits.items()}
  bufs = [b for b in UOp.sink(*(u for c in caps.values() for u in c.src[2:])).toposort() if b.op is Ops.BUFFER]
  if any(b.on_disk() for b in bufs): return
  rev = {u.buffer: name for name, u in named_bufs.items()}
  externs, slot_ref, inline = {}, {}, {}
  for i, b in enumerate(bufs):
    externs[b] = b.as_extern(slot := -1 - i)
    if b.buffer in rev: slot_ref[slot] = rev[b.buffer]
    elif b.nbytes() <= 1 << 20: inline[slot] = bytes(Tensor(b.unshard(0) if isinstance(b.device, tuple) else b).data())
    else: return
  jits_uir = {k: zlib.compress(render_uir(c.substitute(externs, walk=True), color=False).encode(), 1) for k, c in caps.items()}
  diskcache_put("slop_llm_jit", key, (jits_uir, slot_ref, inline))

def jit_cache_load(key:str, named_bufs:dict[str, UOp]) -> dict[int, _TinyJit]|None:
  if CACHELEVEL < 2 or (cached := diskcache_get("slop_llm_jit", key)) is None: return None
  jits_uir, slot_ref, inline = cached
  caps = {k: parse_uir(zlib.decompress(u).decode()) for k, u in jits_uir.items()}
  externs = [x for x in UOp.sink(*caps.values()).toposort() if x.op is Ops.EXTERN and x.arg.slot < 0]
  buf_map: dict[UOp, UOp] = {}
  inlines: dict[UOp, Tensor] = {}
  for e in externs:
    if (slot := e.arg.slot) in slot_ref:
      if (name := slot_ref[slot]) not in named_bufs: return None
      buf_map[e] = UOp.from_buffer(named_bufs[name].buffer, e.dtype)
    elif slot in inline: inlines[e] = Tensor(inline[slot]).shard(to_tuple(unwrap(e.device)), 0)
    else: return None
  if inlines:
    Tensor.realize(*inlines.values())
    buf_map.update({e: UOp.from_buffer(t.uop.buffer, e.dtype) for e, t in inlines.items()})
  return {k: _TinyJit(None, c.substitute(buf_map, walk=True)) for k, c in caps.items()}

def cached_steps(key:str|None, jits:dict[int, _TinyJit], named_bufs:dict[str, UOp]) -> dict[int, Callable]:
  if key is None or CACHELEVEL < 2: return dict(jits)
  if (loaded := jit_cache_load(key, named_bufs)) is not None: return dict(loaded)
  pending: dict[str, UOp]|None = named_bufs
  def _wrap(j:_TinyJit) -> Callable:
    def _call(*args):
      nonlocal pending
      out = j(*args)
      if pending is not None and all(x.captured is not None for x in jits.values()):
        jit_cache_save(key, jits, pending)
        pending = None
      return out
    return _call
  return {cs: _wrap(j) for cs, j in jits.items()}
