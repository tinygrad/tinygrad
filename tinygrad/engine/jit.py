from typing import TypeVar, Generic, Callable, Any, overload
import functools
from tinygrad.tensor import Tensor
from tinygrad.helpers import merge_dicts, DEBUG, Context, BEAM, getenv, JIT, pluralize, VIZ, disable_gc
from tinygrad.dtype import DType, AddrSpace
from tinygrad.uop.ops import UOp, PatternMatcher, Variable, Ops, rewrite_group, graph_rewrite
from tinygrad.engine.realize import capturing, link_linear, run_linear
from tinygrad.codegen.compile import compile_linear
from tinygrad.codegen import create_linear
from tinygrad.codegen.memory import _collect_bufs
from tinygrad.nn.state import get_parameters
from tinygrad.uop.movement import mop_cleanup
from dataclasses import dataclass, field

def prune_linear(linear:UOp, needed:set[UOp]) -> tuple[UOp, UOp]:
  kept, onetime = [], []
  for si in linear.src:
    si_bufs = {b for src in si.src[1:] for b in _collect_bufs(src)}
    if not si_bufs.isdisjoint(needed):
      kept.append(si)
      needed |= si_bufs
    else: onetime.append(si)
  return linear.replace(src=tuple(kept)), linear.replace(src=tuple(onetime))

@rewrite_group(lambda linear,held_bufs,input_uops,ret=(): f"JIT {pluralize('call', len(linear.src))}")
def jit_lower(linear:UOp, held_bufs:dict[UOp, UOp], input_uops:list[UOp]) -> tuple[UOp, tuple[UOp, ...]]:
  if VIZ: graph_rewrite(linear, PatternMatcher([]), name="View captured linear")

  # parametrize input buffers: map each input buffer UOp to a PARAM with the correct slot index
  linear = linear.substitute({u: UOp.param(i, u.dtype, u.max_numel(), u.device) for i,u in enumerate(input_uops)}, walk=True)
  # the storage it holds is linked after the inputs: the compiled linear has no buffers
  held = tuple(u for u in linear.toposort() if u.op is Ops.EXTERN)
  linear = linear.substitute({u: u.as_extern(len(input_uops)+i) for i,u in enumerate(held)}, walk=True)
  linear = compile_linear(linear, beam=getenv("JITBEAM", BEAM.value))
  if VIZ: graph_rewrite(linear, PatternMatcher([]), name="View compiled linear")
  return linear, tuple(held_bufs[u] for u in held)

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
  expected_input_info: list[tuple[UOp, tuple[Variable, ...], DType, str]]  # (view, variables, dtype, device) per input
  var_vals: dict[str, int]  # the values of the Variables at capture, inputs are replaced every call
  _linked: UOp|None = None
  _copies: dict[tuple[UOp, ...], tuple[UOp, dict[UOp, UOp]]] = field(default_factory=dict)  # aliased inputs -> (linked copies, staging)

  def __reduce__(self): return self.__class__, (self.ret, self._linear, self._externs, self.expected_names, self.expected_input_info, self.var_vals)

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
  def get_input_uops() -> list[UOp]: return [t.uop.src[0] if t.uop.op is Ops.UNSHARD else t.uop for t in tensors]
  if any(u.is_virtual for u in get_input_uops()): raise JitError("JIT inputs must be real buffers; use .clone()")
  if len(unrealized_tensors := [x for x in tensors if not x.uop.is_realized]): Tensor.realize(*unrealized_tensors)
  input_uops = get_input_uops()
  # collect buffer UOps (including MultiBuffer)
  input_buf_uops: list[UOp] = [u.base for u in input_uops if u.base.realized is not None]
  if len(set(input_buf_uops)) != len(input_buf_uops): raise JitError("duplicate inputs to JIT")
  inputs = [(*(u.substitute({u.base:UOp(Ops.NOOP)}, extra_pm=mop_cleanup).unbind_all()), u.dtype, u.device) for u in input_uops]
  _var_vals = merge_dicts([x[1] for x in inputs] + [dict(v.unbind() for v in (args + tuple(kwargs.values())) if isinstance(v, UOp))])
  var_vals = {k.expr:v for k,v in _var_vals.items()}
  expected_input_info = [(x[0], tuple(sorted(x[1].keys(), key=lambda v: v.expr)), x[2], x[3]) for x in inputs]
  return input_buf_uops, var_vals, names, expected_input_info

class _TinyJit(Generic[ReturnType]):
  def __init__(self, fxn:Callable[..., ReturnType]|None, captured:CapturedJit|None=None, prune=False):
    assert fxn or captured, "need either a function or a CapturedJit"
    self.fxn = fxn
    self.captured: CapturedJit|None = captured
    self.cnt: int = 2 if self.fxn is None else 0
    self.prune = prune

  def add_realize(self, tensors:list[Tensor]): self._realized += tensors

  def reset(self):
    assert self.fxn is not None, "can't reset without function"
    self.cnt = 0
    self.captured = None

  def __reduce__(self):
    assert self.captured is not None, "can't pickle an uncaptured JIT"
    return self.__class__, (None, self.captured)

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
      self._realized: list[Tensor] = []
      capturing.append(self)
      try:
        ret = self.fxn(*args, **kwargs)
        if len(params:=get_parameters(ret)): Tensor.realize(*params)
      finally: capturing.clear()
      if not len(self._realized): raise JitError("didn't JIT anything!")
      _check_no_non_tensor_return(ret)

      # all it was asked to realize is one export: its externs are the inputs and the storage the jit holds
      fn, externs = Tensor.export(*dict.fromkeys(self._realized))
      del self._realized
      table = {x: x.as_extern(i) for i,x in enumerate(externs)}
      big_linear = create_linear(fn).substitute({e: x.unbound() for x,e in table.items() if x.is_variable}, walk=True)
      inputs = [u.substitute(table, walk=True) for u in input_buf_uops]
      # the values of the Variables at capture, inputs are replaced every call
      capture_var_vals = {x.expr: x.arg.val for x in externs if x.is_bound_var}
      input_vars = {x.unbound() for x in externs if x.is_variable and x.expr in var_vals}

      if self.prune:
        big_linear, onetime_linear = prune_linear(big_linear, {b for u in inputs for b in _collect_bufs(u)} | input_vars)
        if DEBUG >= 1: print(f"pruned from {len(big_linear.src) + len(onetime_linear.src)} -> {len(big_linear.src)} kernels")
        # storage the pruned calls leave for the kept ones is held
        def allocs(l:UOp) -> set[UOp]: return {b for b in l.toposort() if b.op is Ops.ALLOC and b.addrspace is AddrSpace.GLOBAL}
        cross = {b: UOp.new_buffer(b.device, b.max_numel(), b.dtype) for b in allocs(big_linear) & allocs(onetime_linear)}
        cross = {b: table.setdefault(nb, nb.as_extern(len(table))) for b,nb in cross.items()}
        big_linear, onetime_linear = big_linear.substitute(cross, walk=True), onetime_linear.substitute(cross, walk=True)
        run_linear(link_linear(compile_linear(onetime_linear), list(table)), capture_var_vals, tuple(table))
        del onetime_linear

      linear, held = jit_lower(big_linear, {e: x for x,e in table.items()}, inputs)
      del big_linear, table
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
