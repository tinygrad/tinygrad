from typing import TypeVar, Generic, Callable, Any, Iterable, overload
import ast, functools, itertools, json, pathlib
from tinygrad.tensor import Tensor, all_tensors
from tinygrad.helpers import flatten, merge_dicts, dedup, DEBUG, Context, BEAM, getenv, JIT, disable_gc, SCACHE, to_tuple
from tinygrad.uop.ops import UOp, Variable, Ops
from tinygrad.engine.realize import capturing, link_linear, run_linear
from tinygrad.codegen.compile import compile_linear
from tinygrad.codegen import create_linear
from tinygrad.codegen.memory import memory_plan_rewrite, _collect_bufs
from tinygrad.nn.state import get_parameters, safe_save, safe_load_metadata
from tinygrad.uop.movement import mop_cleanup
from tinygrad.uop.uir import render_uir, parse_uir
from dataclasses import dataclass, field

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

def _check_no_non_tensor_return(ret):
  if ret is None or isinstance(ret, Tensor): return
  if isinstance(ret, (tuple, list, dict)):
    for item in (ret.values() if isinstance(ret, dict) else ret): _check_no_non_tensor_return(item)
    return
  raise JitError(f"JIT return contains non-Tensor value of type {type(ret).__name__}")

ReturnType = TypeVar('ReturnType')
@dataclass
class CapturedJit(Generic[ReturnType]):
  ret: Any  # includes the Tensors or any other returned object
  _linear: UOp
  _externs: tuple[UOp, ...]  # the storage the jit holds, linked after the inputs
  expected_names: list[int|str]
  expected_input_info: list[tuple[UOp, tuple[Variable, ...]]]  # (view, bound variables) per input
  var_vals: dict[str, int]  # the values of the Variables at capture, inputs are replaced every call
  _linked: UOp|None = None
  _copies: dict[tuple[UOp, ...], tuple[UOp, dict[UOp, UOp]]] = field(default_factory=dict)  # aliased inputs -> (linked copies, staging)

  @functools.cached_property
  def _jit_bufs(self) -> set[UOp]: return set(self._externs)

  @functools.cached_property
  def _symbolic_ret(self) -> list[tuple[Tensor, UOp, dict[Variable, int]]]:
    return [(t, *ub) for t in get_parameters(self.ret) if (ub:=t.uop.unbind_all())[1]]

  def __call__(self, input_uops:list[UOp], var_vals:dict[str, int]) -> ReturnType:
    if self._linked is None: self._linked = link_linear(self._linear, [*input_uops, *self._externs])
    # aliased inputs
    if (aliased:=tuple(u for u in input_uops if u in self._jit_bufs)) not in self._copies:
      if any(u.on_disk() for u in aliased): raise JitError("cannot make an independent copy of a written DISK input")
      staging = {u: UOp.new_buffer(u.device, u.max_numel(), u.dtype) for u in aliased}
      self._copies[aliased] = (link_linear(compile_linear(UOp(Ops.LINEAR, src=tuple(s.store_call(u) for u,s in staging.items())))), staging)

    copies, staging = self._copies[aliased]
    if DEBUG >= 1 and len(self._linked.src) >= 10: print(f"jit execs {len(self._linked.src)} calls")
    run_linear(copies, jit=True)
    run_linear(self._linked, {**self.var_vals, **var_vals}, input_uops=tuple(staging.get(u, u) for u in input_uops)+self._externs, jit=True)
    for t,u,vals in self._symbolic_ret: t.uop = u.substitute({v:v.bind(var_vals.get(v.expr, i)) for v,i in vals.items()}, walk=True)
    return self.ret

  def free_intermediates(self): self._linked, self._copies = None, {}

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
  expected_input_info = [(x[0], tuple(sorted(x[1].keys(), key=lambda v: v.expr))) for x in inputs]
  return input_buf_uops, var_vals, names, expected_input_info

class _TinyJit(Generic[ReturnType]):
  def __init__(self, fxn:Callable[..., ReturnType]|None, captured:CapturedJit|None=None, prune=False):
    assert fxn or captured, "need either a function or a CapturedJit"
    self.fxn = fxn
    self.captured: CapturedJit|None = captured
    self.cnt: int = 2 if self.fxn is None else 0
    self.prune = prune

  def add_export(self, fn:UOp, externs:tuple[UOp, ...]):
    with Context(NO_MEMORY_PLANNER=1): used = (linear:=create_linear(fn)).toposort()
    self._exports.append((linear, {x.as_extern(i): x for i,x in enumerate(externs) if x.is_variable or x.as_extern(i) in used}))

  def reset(self):
    assert self.fxn is not None, "can't reset without function"
    self.cnt = 0
    self.captured = None

  def __get__(self, obj, objtype): return functools.partial(self.__call__, obj) # add support for instance methods

  @disable_gc()
  def __call__(self, *args, **kwargs) -> ReturnType:
    input_buf_uops, var_vals, names, expected_input_info = _prepare_jit_inputs(args, kwargs)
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
      _check_no_non_tensor_return(ret)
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
      self.captured = CapturedJit(ret, linear, held, names, expected_input_info, capture_var_vals)
      ret = self.captured(input_buf_uops, var_vals)
    elif self.cnt >= 2:
      # jit exec
      assert self.captured is not None
      if self.captured.expected_names != names: raise JitError(f"args mismatch in JIT: {self.captured.expected_names=} != {names}")
      if self.captured.expected_input_info != expected_input_info:
        raise JitError(f"args mismatch in JIT: {self.captured.expected_input_info=} != {expected_input_info=}")
      ret = self.captured(input_buf_uops, var_vals)

    if JIT: self.cnt += 1
    return ret

# overload signatures support both @TinyJit and @TinyJit(prune=True) syntax
@overload
def TinyJit(fxn:Callable[..., ReturnType], *, prune:bool=False) -> _TinyJit[ReturnType]: ...
@overload
def TinyJit(fxn:None=None, *, prune:bool=False) -> Callable[[Callable[..., ReturnType]], _TinyJit[ReturnType]]: ...
def TinyJit(fxn=None, **kwargs): return (lambda f: _TinyJit(f, **kwargs)) if fxn is None else _TinyJit(fxn, **kwargs)

# **** save and load captured jits ****

def _map_ret(ret, fxn:Callable):
  if isinstance(ret, dict): return {k:_map_ret(v, fxn) for k,v in ret.items()}
  if isinstance(ret, (tuple, list)): return type(ret)(_map_ret(v, fxn) for v in ret)
  return None if ret is None else fxn(ret)

def jit_save(jits:dict[str, _TinyJit], fn:str|pathlib.Path, weights:bool=True, zeros:Iterable[Tensor]=(), metadata:dict[str, str]|None=None):
  """
  Saves captured jits to a .safetensors file. The compiled programs are UIR in the metadata, the tensors are the storage the jits hold.
  With `weights=False`, storage that was copied from a file is saved as a reference to that file.
  The storage of `zeros`, like a KV cache, isn't saved. It's zeros when it's loaded.

  ```python
  jit_save({"step": step}, "step.safetensors")
  jits, metadata = jit_load("step.safetensors")
  ```
  """
  programs, args = {}, {}
  for name,jit in jits.items():
    if (c:=jit.captured) is None: raise JitError(f"can't save {name}, it isn't captured yet")
    inputs = [UOp.sink(view, *variables) for view,variables in c.expected_input_info]
    programs[name] = UOp.sink(c._linear, UOp.sink(*c._externs), UOp.sink(*[t.uop for t in get_parameters(c.ret)]), *inputs)
    args[name] = (_map_ret(c.ret, lambda _, idx=itertools.count(): next(idx)), c.expected_names, c.var_vals)

  storage = {u:i for i,u in enumerate(u for u in UOp.sink(*programs.values()).toposort() if u.op is Ops.BUFFER)}
  refs = {i:(o[0], o[1], o[1]+u.buffer.nbytes) for u,i in storage.items() if not weights and (o:=u.buffer.origin) is not None}
  not_saved = {t.uop.storage_base for t in zeros} | {u for u,i in storage.items() if i in refs or u.on_disk()}
  tensors = {str(i):Tensor(u.unshard(0) if isinstance(u.device, tuple) else u) for u,i in storage.items() if u not in not_saved}

  externs = {u:u.as_extern(i) for u,i in storage.items()}
  uirs = {f"jit.{name}":render_uir(program.substitute(externs, walk=True), color=False) for name,program in programs.items()}
  safe_save(tensors, str(fn), {**(metadata or {}), **uirs, "jit.args":repr(args), "jit.refs":json.dumps(refs)})

@disable_gc()
def jit_load(fn:str|pathlib.Path) -> tuple[dict[str, _TinyJit], dict[str, str]]:
  """
  Loads the jits and the metadata from a `jit_save` file. The jits aren't traced or compiled again, only the copies that load the tensors are.
  NOTE: a `python object` in UIR is eval'd, only load files you trust.
  """
  _, data_start, header = safe_load_metadata(fn)
  metadata = header.pop("__metadata__")
  args, refs = ast.literal_eval(metadata.pop("jit.args")), json.loads(metadata.pop("jit.refs"))
  programs = {name:parse_uir(metadata.pop(f"jit.{name}")) for name in args}

  saved = {i:(str(fn), *[data_start+x for x in t["data_offsets"]]) for i,t in header.items()}
  files = {path:Tensor(pathlib.Path(path)) for path,_,_ in (*saved.values(), *refs.values())}
  data = {int(i):files[path][start:end] for i,(path,start,end) in (saved|refs).items()}

  tensors = {}
  for e in UOp.sink(*[s for program in programs.values() for s in program.src[1:3]]).toposort():
    if e.op is not Ops.EXTERN: continue
    if e.on_disk(): tensors[e] = Tensor(UOp.new_buffer(e.device, e.max_numel(), e.dtype))
    elif (view:=data.get(e.arg.slot)) is None: tensors[e] = Tensor.zeros(e.max_numel(), dtype=e.dtype, device=e.device).contiguous()
    else: tensors[e] = view.bitcast(e.dtype).shard(to_tuple(e.device), 0 if str(e.arg.slot) in saved else None)
  if tensors: Tensor.realize(*tensors.values())

  # only what isn't in this file still matches its origin after the programs run
  storage = {e:t.uop.storage_base for e,t in tensors.items()}
  for e,u in storage.items():
    if str(e.arg.slot) in saved: u.buffer.origin = None

  jits: dict[str, _TinyJit] = {}
  for name,program in programs.items():
    linear, held, rets, *inputs = program.src
    held, rets = (x.substitute(storage, walk=True) for x in (held, rets))
    ret = _map_ret(args[name][0], lambda i, rets=rets: Tensor(rets.src[i]))
    jits[name] = _TinyJit(None, CapturedJit(ret, linear, held.src, args[name][1], [(x.src[0], x.src[1:]) for x in inputs], args[name][2]))
  return jits, metadata
