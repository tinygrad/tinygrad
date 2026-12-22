from typing import TypeVar, Generic, Callable, Any, cast, overload
import functools, itertools, os
from tinygrad.tensor import Tensor, all_tensors
from tinygrad.helpers import flatten, merge_dicts, dedup, DEBUG, Context, BEAM, getenv, JIT, disable_gc, SCACHE, to_tuple, unwrap
from tinygrad.device import Buffer
from tinygrad.dtype import AddrSpace
from tinygrad.uop.ops import UOp, Ops
from tinygrad.engine.realize import capturing, link_linear, run_linear
from tinygrad.codegen.compile import compile_linear
from tinygrad.codegen import create_linear
from tinygrad.codegen.memory import memory_plan_rewrite, _collect_bufs
from tinygrad.nn.state import get_parameters, safe_save, safe_load_metadata
from tinygrad.uop.movement import mop_cleanup
from tinygrad.uop.uir import render_uir, parse_uir

def prune_exports(exports:list[tuple[UOp, dict[UOp, UOp]]], needed:set[UOp], var_vals:dict[str, int]) -> list[tuple[UOp, dict[UOp, UOp]]]:
  linears = [l.substitute({e: x.unbound() if x.is_variable else x for e,x in externs.items()}, walk=True) for l,externs in exports]
  linear = link_linear(UOp(Ops.LINEAR, src=tuple(flatten(l.src for l in linears))))
  kept, onetime = [], []
  for si in linear.src:
    si_bufs = {b for src in si.src[1:] for b in _collect_bufs(src)}
    if not si_bufs.isdisjoint(needed):
      kept.append(si)
      needed |= si_bufs
    else: onetime.append(si)
  if DEBUG >= 1: print(f"pruned from {len(linear.src)} -> {len(kept)} kernels")
  run_linear(link_linear(compile_linear(linear.replace(src=tuple(onetime)))), var_vals)
  externs = {u.as_extern(i): u for i,u in enumerate(linear.replace(src=tuple(kept)).toposort()) if u.op is Ops.BUFFER or u.is_variable}
  return [(linear.replace(src=tuple(kept)).substitute({u: e for e,u in externs.items()}, walk=True), externs)]

class JitError(Exception): pass

def _ret_to_uop(ret) -> UOp:
  if ret is None: return UOp.sink()
  if isinstance(ret, Tensor): return ret.uop
  if isinstance(ret, dict): return UOp.sink(*[_ret_to_uop(x) for x in ret.values()], arg=tuple(ret))
  if isinstance(ret, (tuple, list)): return UOp.sink(*[_ret_to_uop(x) for x in ret], arg="tuple" if isinstance(ret, tuple) else "list")
  raise JitError(f"JIT return contains non-Tensor value of type {type(ret).__name__}")

def _uop_to_ret(u:UOp) -> Any:
  if u.op is not Ops.SINK: return Tensor(u)
  if u.arg is None: return None
  srcs = [_uop_to_ret(x) for x in u.src]
  return dict(zip(u.arg, srcs)) if isinstance(u.arg, tuple) else tuple(srcs) if u.arg == "tuple" else srcs

def _prepare_jit_inputs(args, kwargs):
  input_tensors: list[tuple[int|str, Tensor]] = [(name,t) for name,t in list(enumerate(args))+sorted(kwargs.items()) if t.__class__ is Tensor]
  names, tensors = [name for name,_ in input_tensors], [t for _,t in input_tensors]
  # extract tensors from containers (shallow, not recursive to avoid grabbing model weights)
  for x in args + tuple(kwargs.values()):
    it = x if isinstance(x, (tuple,list)) else x.values() if isinstance(x, dict) else []
    tensors += [t for t in it if t.__class__ is Tensor and not any(t is y for y in tensors)]
  if any(t.uop.is_virtual for t in tensors): raise JitError("JIT inputs must be real buffers; use .clone()")
  if len(unrealized_tensors := [x for x in tensors if not x.uop.is_realized]): Tensor.realize(*unrealized_tensors)
  # every storage an input reaches is an input slot, the key is each input as a view of its slots
  input_buf_uops = [b for t in tensors for b in _collect_bufs(t.uop)]
  if len(set(input_buf_uops)) != len(input_buf_uops): raise JitError("duplicate inputs to JIT")
  views = UOp.sink(*(t.uop for t in tensors)).substitute({b:b.as_extern(i) for i,b in enumerate(input_buf_uops)}, extra_pm=mop_cleanup).src
  inputs = [u.unbind_all() for u in views]
  _var_vals = merge_dicts([x[1] for x in inputs] + [dict(v.unbind() for v in (args + tuple(kwargs.values())) if isinstance(v, UOp))])
  var_vals = {k.expr:v for k,v in _var_vals.items()}
  return input_buf_uops, var_vals, UOp.sink(*[x[0] for x in inputs], arg=tuple(names))

ReturnType = TypeVar('ReturnType')
class _TinyJit(Generic[ReturnType]):
  def __init__(self, fxn:Callable[..., ReturnType]|None, captured:UOp|None=None, prune=False):
    assert fxn is not None or captured is not None, "need either a function or a captured jit"
    self.fxn = fxn
    self.captured: UOp|None = captured  # SINK of the linear, the inputs as views of their slots, the held storage and the return
    self.cnt: int = 2 if self.fxn is None else 0
    self.prune = prune
    self.free_intermediates()

  def free_intermediates(self):
    self._linked: UOp|None = None
    self._copies: dict[tuple[UOp, ...], tuple[UOp, dict[UOp, UOp]]] = {}  # aliased inputs -> (linked copies, staging)

  def run(self, input_uops:list[UOp], var_vals:dict[str, int]) -> ReturnType:
    linear, _, held, ret = unwrap(self.captured).src
    if self._linked is None: self._linked = link_linear(linear, [*input_uops, *held.src])
    # aliased inputs
    held_bufs = set(held.src)
    if (aliased:=tuple(u for u in input_uops if u in held_bufs)) not in self._copies:
      if any(u.on_disk() for u in aliased): raise JitError("cannot make an independent copy of a written DISK input")
      staging = {u: UOp.new_buffer(u.device, u.max_numel(), u.dtype) for u in aliased}
      self._copies[aliased] = (link_linear(compile_linear(UOp(Ops.LINEAR, src=tuple(s.store_call(u) for u,s in staging.items())))), staging)

    copies, staging = self._copies[aliased]
    if DEBUG >= 1 and len(self._linked.src) >= 10: print(f"jit execs {len(self._linked.src)} calls")
    run_linear(copies, jit=True)
    var_vals = dict(unwrap(self.captured).arg) | var_vals
    run_linear(self._linked, var_vals, input_uops=tuple(staging.get(u, u) for u in input_uops)+held.src, jit=True)
    ret_vars = {x:x.unbound().bind(var_vals.get(x.expr, x.arg.val)) for x in ret.toposort() if x.is_bound_var}
    return _uop_to_ret(ret.substitute(ret_vars, walk=True))

  def add_export(self, fn:UOp, externs:tuple[UOp, ...]):
    with Context(NO_MEMORY_PLANNER=1): used = (linear:=create_linear(fn)).toposort()
    self._exports.append((linear, {x.as_extern(i): x for i,x in enumerate(externs) if x.is_variable or x.as_extern(i) in used}))

  def reset(self):
    assert self.fxn is not None, "can't reset without function"
    self.cnt = 0
    self.captured = None
    self.free_intermediates()

  def __get__(self, obj, objtype): return functools.partial(self.__call__, obj) # add support for instance methods

  @disable_gc()
  def __call__(self, *args, **kwargs) -> ReturnType:
    input_buf_uops, var_vals, expected = _prepare_jit_inputs(args, kwargs)
    if not JIT or self.cnt == 0:
      # jit ignore
      assert self.fxn is not None
      with Context(BEAM=0 if getenv("IGNORE_JIT_FIRST_BEAM") else BEAM.value):
        ret = self.fxn(*args, **kwargs)
        if len(params:=get_parameters(ret)): Tensor.realize(*params)
    elif self.cnt == 1:
      # jit capture
      assert self.fxn is not None
      if capturing: raise RuntimeError(f"having TinyJit inside another TinyJit is not supported {len(capturing)=} {capturing=}")
      self._exports: list[tuple[UOp, dict[UOp, UOp]]] = []
      capturing.append(self)
      try:
        ret = self.fxn(*args, **kwargs)
        if len(params:=get_parameters(ret)): Tensor.realize(*params)
      finally: capturing.clear()
      if not len(self._exports): raise JitError("didn't JIT anything!")
      ret_uop = _ret_to_uop(ret)
      if DEBUG >= 1: print(f"JIT captured {len(self._exports)} exports with {len(input_buf_uops)} inputs")

      # the values of the Variables at capture, inputs are replaced every call
      capture_var_vals = merge_dicts([{x.expr: x.arg.val for x in externs.values() if x.is_bound_var} for _,externs in self._exports])
      exports, self._exports = self._exports, []
      if self.prune:
        input_vars = {x.unbound() for _,externs in exports for x in externs.values() if x.is_variable and x.expr in var_vals}
        exports = prune_exports(exports, set(input_buf_uops) | input_vars, capture_var_vals)
      storage = dedup(x for _,externs in exports for x in externs.values() if not x.is_variable and x not in input_buf_uops)
      # hold all buffers with real storage reachable from live Tensors (e.g. lazy .grad created during capture) and all buffers with
      # allocated storage in the captured linear (e.g. constants baked in by copies): the memory planner can't suballocate those
      live = {u for tref in list(all_tensors) if (t:=tref()) is not None for u in t.uop.toposort() if u.op is Ops.BUFFER}
      held = tuple(u for u in storage if u in live or u.buffer.is_allocated())
      table = {u: UOp.alloc((u.max_numel(),), u.dtype, device=u.device) for u in storage}
      table |= {u: UOp.param(i, u.dtype, u.max_numel(), u.device) for i,u in enumerate(input_buf_uops)}
      table |= {u: u.as_extern(len(input_buf_uops)+i) for i,u in enumerate(held)}
      linears = [l.substitute({e: x.unbound() if x.is_variable else table[x] for e,x in externs.items()}, walk=True) for l,externs in exports]
      linear = UOp(Ops.LINEAR, src=tuple(flatten(l.src for l in linears)))
      linear = compile_linear(memory_plan_rewrite(linear), beam=getenv("JITBEAM", BEAM.value), cache=SCACHE >= 2)
      self.captured = UOp.sink(linear, expected, UOp.sink(*held), ret_uop, arg=tuple(capture_var_vals.items()))
      ret = self.run(input_buf_uops, var_vals)
    elif self.cnt >= 2:
      # jit exec
      assert self.captured is not None
      if self.captured.src[1] is not expected: raise JitError(f"args mismatch in JIT: {self.captured.src[1]} != {expected}")
      ret = self.run(input_buf_uops, var_vals)

    if JIT: self.cnt += 1
    return ret

# overload signatures support both @TinyJit and @TinyJit(prune=True) syntax
@overload
def TinyJit(fxn:Callable[..., ReturnType], *, prune:bool=False) -> _TinyJit[ReturnType]: ...
@overload
def TinyJit(fxn:None=None, *, prune:bool=False) -> Callable[[Callable[..., ReturnType]], _TinyJit[ReturnType]]: ...
def TinyJit(fxn=None, **kwargs): return (lambda f: _TinyJit(f, **kwargs)) if fxn is None else _TinyJit(fxn, **kwargs)

def jit_save(jits:dict[str, _TinyJit], fn:str, refs:dict[Tensor, Tensor]|None=None, metadata:dict[str, str]|None=None):
  sink = UOp.sink(*[unwrap(j.captured) for j in jits.values()], arg=tuple(jits))
  bufs = [b for b in sink.toposort() if b.op is Ops.BUFFER and b.addrspace is AddrSpace.GLOBAL and not b.on_disk()]
  bufs.sort(key=lambda b: str(b.device))
  srcs = {t.uop.storage_base:src.flatten().uop for t,src in (refs or {}).items()}
  uir = UOp.sink(sink, UOp.sink(*bufs), UOp.sink(*[srcs.get(b, b) for b in bufs]))
  externs = {b:b.as_extern(-1-i) for i,b in enumerate(x for x in uir.toposort() if x.op is Ops.BUFFER and x.addrspace is AddrSpace.GLOBAL)}
  tensors: dict[str, Tensor] = {}
  for b in bufs:
    if b in srcs: continue
    tensors[name:=str(externs[b].arg.slot)] = Tensor(b.unshard(0) if isinstance(b.device, tuple) else b)
    if pad:=-tensors[name].nbytes() % 256: tensors[f"{name}_pad"] = Tensor(bytes(pad))
  safe_save(tensors, fn, {**(metadata or {}), "jit":render_uir(uir.substitute(externs, walk=True), color=False)})

@disable_gc()
def jit_load(fn:str) -> dict[str, _TinyJit]:
  file, start, header = safe_load_metadata(fn)
  data, uir = file[start:], parse_uir(header["__metadata__"]["jit"])
  disk = {b:UOp.new_buffer(b.device, b.max_numel(), b.dtype) for b in uir.toposort() if b.op is Ops.EXTERN and b.arg.slot < 0 and b.on_disk()}
  for b in disk:
    if not os.path.exists(path:=b.device.removeprefix("DISK:")): raise FileNotFoundError(path)
  sink, bufs, srcs = uir.substitute(disk, walk=True).src
  offs = {b:header[str(b.arg.slot)]["data_offsets"] for b,src in zip(bufs.src, srcs.src) if src is b}
  storage: dict[UOp, UOp] = {}
  for device, g in itertools.groupby(offs, key=lambda b: b.device):
    if isinstance(device, tuple) or (group:=list(g))[0].contiguous_view() is None: continue
    base = cast(Buffer, data[(lo:=offs[group[0]][0]):offs[group[-1]][1]].to(device).realize().uop.buffer)
    storage |= {b:UOp.from_buffer(base.view(b.nbytes(), offs[b][0]-lo), b.dtype) for b in group}
  loaded = {b:(data[slice(*offs[b])].bitcast(b.dtype) if b in offs else Tensor(src)).shard(to_tuple(b.device), 0)
            for b,src in zip(bufs.src, srcs.src) if b not in storage}
  if loaded: Tensor.realize(*loaded.values())
  uops = sink.substitute(storage | {b:t.uop.storage_base for b,t in loaded.items()}, walk=True).src
  return {name:_TinyJit(None, u) for name,u in zip(sink.arg, uops)}
