from __future__ import annotations
from typing import Callable, Iterable, NamedTuple
import functools
from tinygrad.uop.ops import PatternMatcher, UPat, GroupOp, Ops, UOp, python_alu, range_str
from tinygrad.dtype import dtypes, Invalid, AddrSpace
from tinygrad.helpers import cpu_profile, is_image_shape, partition
import z3

# older versions of z3 dont have some operators like & overloaded
if z3.get_version() < (4, 12, 4, 0):
  raise ImportError("bounds checking requires z3 >= 4.12.4, use CHECK_OOB=0 to disable, or \"pip install 'z3-solver>=4.12.4\"")

class Z3Context(NamedTuple):
  solver: z3.Solver
  values: dict[UOp, z3.ExprRef]
  bv: z3.BitVecSortRef
  bits: int|None # if something can be undefined, the bits of a weakint. vmin/vmax can't be used then
  defined: list[tuple[UOp, z3.BoolRef]] # when are the ops that can be undefined not undefined
  race: RaceContext|None = None

z3_ops = {**python_alu, Ops.WHERE: z3.If, Ops.MAX: lambda a,b: z3.If(a<b, b, a), Ops.TRUNCDIV: lambda a,b: a/b, Ops.TRUNCMOD: z3.SRem,
          Ops.DIV: lambda a,b: (a-a%b)/b, Ops.MOD: lambda a,b: a%b}
z3_unsigned = {Ops.TRUNCDIV: z3.UDiv, Ops.TRUNCMOD: z3.URem, Ops.DIV: z3.UDiv, Ops.MOD: z3.URem}
z3_bool = {**python_alu, Ops.WHERE: z3.If, Ops.ADD: z3.Or, Ops.MAX: z3.Or, Ops.MUL: z3.And, Ops.SUB: z3.Xor,
           Ops.CMPLT: lambda a,b: z3.And(z3.Not(a), b)}
can_overflow = (Ops.ADD, Ops.SUB, Ops.MUL, Ops.NEG, Ops.SHL, Ops.DIV, Ops.TRUNCDIV)

# the first undefined op has sources with correct vmin/vmax, so if this is False for all UOps nothing is undefined
def maybe_undefined(x:UOp) -> bool:
  if x.op in z3_unsigned and x.src[1].vmin <= 0 <= x.src[1].vmax: return True
  if x.op in (Ops.SHL, Ops.SHR) and not 0 <= x.src[1].vmin <= x.src[1].vmax < x.dtype.bitsize: return True
  return x.op in can_overflow and x.dtype in dtypes.sints and not x.dtype.min < x.vmin <= x.vmax < x.dtype.max

def z3_alu(x:UOp, ctx:Z3Context) -> z3.ExprRef:
  src = [ctx.values[s] for s in x.src]
  if x.src[-1].dtype == dtypes.bool: return z3_bool[x.op](*src)
  if ctx.bits is None: return (z3_unsigned if x.op in z3_unsigned and all(s.vmin >= 0 for s in x.src) else z3_ops)[x.op](*src)
  ret, ok = z3_ops[x.op](*src), []
  if x.op in z3_unsigned: ok.append(src[1] != 0)
  if x.op in (Ops.SHL, Ops.SHR): ok += [0 <= src[1], src[1] < min(x.dtype.bitsize, ctx.bits)]
  lo, hi = (-1<<ctx.bits-1, (1<<ctx.bits-1)-1) if x.dtype == dtypes.weakint else (x.dtype.min, x.dtype.max)
  if x.op in can_overflow and not dtypes.is_unsigned(x.dtype): ok += [lo <= ret, ret <= hi]
  if not ok: return ret
  ctx.defined.append((x, z3.And(ok)))
  # an undefined result can be anything
  return z3.If(z3.And(ok), ret, create_undefined(x, lo, hi, ctx))

def create_bounded(name:str, vmin:int|z3.ExprRef, vmax:int|z3.ExprRef, ctx:Z3Context) -> z3.ExprRef:
  s = z3.BitVec(name, ctx.bv)
  ctx.solver.add(vmin <= s, s <= vmax)
  return s
def create_function(name:str, inputs:list[UOp], bounds:tuple[int|float, int|float]|None, ctx:Z3Context) -> z3.ExprRef:
  args = [ctx.values[u] for u in inputs]
  value = z3.Function(f"{name}{len(ctx.values)}", *(a.sort() for a in args), z3.BoolSort(ctx.solver.ctx) if bounds is None else ctx.bv)(*args)
  # Keep the bound inside the expression, so it also holds after substitution and under ForAll.
  return value if bounds is None else z3.If(z3.And(bounds[0] <= value, value <= bounds[1]), value, z3.BitVecVal(bounds[0], ctx.bv))
def create_undefined(x:UOp, vmin:int, vmax:int, ctx:Z3Context) -> z3.ExprRef:
  if ctx.race is None: return create_bounded(f"undefined{len(ctx.values)}", vmin, vmax, ctx)
  # each thread and loop iteration has its own value. a loop bound or group count can come before the ids
  return create_function("undefined", [u for u in (*ctx.race.thread_ids, *x.ranges) if u in ctx.values], (vmin, vmax), ctx)
def create_var(x:UOp, ctx:Z3Context) -> z3.ExprRef:
  name = x.expr if x.op is Ops.PARAM else f"{x.op.name.lower()}{len(ctx.values)}"
  return z3.Bool(name, ctx=ctx.solver.ctx) if x.dtype == dtypes.bool else create_bounded(name, x.vmin, x.vmax, ctx)
# a cast only converts between bool and int, z3_wrap models the width
def z3_cast(c:UOp, x:z3.ExprRef, bv:z3.BitVecSortRef) -> z3.ExprRef:
  if (c.src[0].dtype == dtypes.bool) == (c.dtype == dtypes.bool): return x
  return x != 0 if c.dtype == dtypes.bool else z3.If(x, z3.BitVecVal(1, bv), 0)
# Wrap full-range results to the dtype. Preserve wider bounds when signed overflow is explicit.
def z3_wrap(u:UOp, x:z3.ExprRef, ctx:Z3Context) -> z3.ExprRef:
  if u.op not in GroupOp.Elementwise or u.dtype not in dtypes.ints: return x
  if ctx.bits is None and (u.vmin, u.vmax) != (u.dtype.min, u.dtype.max): return x
  bits = u.dtype.bitsize
  return (z3.ZeroExt if dtypes.is_unsigned(u.dtype) else z3.SignExt)(x.size()-bits, z3.Extract(bits-1, 0, x))

z3_renderer = PatternMatcher([
  # the valid condition is a constraint
  (UPat.var("cond").where(UPat.var("x"), UPat(Ops.CONST, arg=Invalid)), lambda x,cond,ctx: ctx.solver.add(ctx.values[cond]) or ctx.values[x]),
  # variables
  (UPat((Ops.SPECIAL, Ops.RANGE), name="x"), lambda x,ctx:
   create_bounded(x.arg if x.op is Ops.SPECIAL else f"r{range_str(x)}", 0, ctx.values[x.src[0]]-1, ctx)),
  # unknown values are variables bounded by their vmin/vmax: params, loads (non-pointer INDEX is a LOAD) and anything from floats
  # an AFTER passes its value through, its extra srcs are ordering deps and are ignored
  (UPat(Ops.AFTER, name="x"), lambda x,ctx: ctx.values[x.src[0]] if x.src[0] in ctx.values else create_var(x, ctx)),
  (UPat((Ops.PARAM, Ops.LOAD, Ops.INDEX), name="x"), create_var),
  (UPat((Ops.CAST, Ops.BITCAST)+tuple(GroupOp.Comparison), src=UPat(dtype=dtypes.floats), name="x"), create_var),
  # constants
  (UPat(Ops.CONST, arg=Invalid), lambda ctx: z3.BitVec("Invalid", ctx.bv)),
  (UPat(Ops.CONST, name="x"), lambda x,ctx: z3.BoolVal(x.val, ctx=ctx.solver.ctx) if x.dtype == dtypes.bool else z3.BitVecVal(x.val, ctx.bv)),
  (UPat((Ops.CAST, Ops.BITCAST), src=(UPat.var("x"),), name="c"), lambda c,x,ctx: z3_cast(c, ctx.values[x], ctx.bv)),
  (UPat(GroupOp.ALU, name="x"), z3_alu),
])

def render_z3(solver:z3.Solver, *uops:UOp, race:RaceContext|None=None, all_defined:bool=False) -> Z3Context:
  pm = z3_race_renderer if race is not None else z3_renderer
  # gate on upstream memory addressing, but keep INDEX as an unknown LOAD
  lst = list(UOp.sink(*uops).toposort(gate=lambda x: x.op not in {Ops.SHRINK, Ops.ALLOC, Ops.BUFFER}
                                      and (x.dtype in dtypes.ints+(dtypes.bool, dtypes.weakint) or x.op is Ops.SINK)))[:-1]
  # one bit for the sign and one to spare for size-1 and a-a%b
  width = 2 + max((int(v).bit_length() for u in lst if u.arg is not Invalid for v in (u.vmin, u.vmax)), default=0)
  # if something can be undefined, make space to compute every result exactly
  bits = max([width]+[u.dtype.bitsize for u in lst if u.dtype in dtypes.ints]) if not all_defined and any(maybe_undefined(u) for u in lst) else None
  ctx = Z3Context(solver, {}, z3.BitVecSort(width if bits is None else 2*bits+2, ctx=solver.ctx), bits, [], race)
  for u in lst:
    if (z3_rewritten:=pm.rewrite(u, ctx=ctx)) is None: raise NotImplementedError(f"{u.op} is not supported by z3")
    ctx.values[u] = z3_wrap(u, z3_rewritten, ctx)
  assert all(u in ctx.values for u in uops), "UOp failed to rewrite to z3!"
  return ctx

def uops_to_z3(solver:z3.Solver, *uops:UOp) -> list[z3.ExprRef]:
  values = render_z3(solver, *uops).values
  return [values[u] for u in uops]

# z3 prints bitvectors as unsigned
def model_str(model:z3.ModelRef) -> str:
  return ", ".join(f"{d}={v.as_signed_long() if isinstance(v:=model[d], z3.BitVecNumRef) else v}" for d in model)

def validate_index_with_z3(sz:int, idx:UOp, gate:UOp) -> bool:
  solver = z3.Solver(ctx=z3.Context())
  # the size is part of the query, so the bitvectors are wide enough for it
  out_of_bounds = (idx.cast(dtypes.weakint) < 0) | (idx.cast(dtypes.weakint) >= sz)
  solver.add(*uops_to_z3(solver, gate, out_of_bounds))
  with cpu_profile("validate index with z3", "TINY"):
    match solver.check():
      case z3.unsat: return True
      case z3.sat: print(f"# OUT OF BOUNDS ACCESS: at {model_str(solver.model())} INDEX not in 0 - {sz}\nconstraints = {solver}")
      case z3.unknown: print(f"# UNKNOWN RESULT FROM Z3: {solver.reason_unknown()}\nconstraints = {solver}")
  print(f"idx={idx.render(simplify=False)}")
  print(f"mask={gate.render(simplify=False)}")
  return False

# *** data races: two different threads access overlapping bytes without ordering and at least one writes

RACE_TIMEOUT_MS = 300_000

def uniform_register_loads(ops:Iterable[UOp], local_ids:list[UOp]) -> set[UOp]:
  """A register stays uniform if it starts uniform and every update is uniform, including its gate and loop bounds."""
  def fixed_slot(ptr:UOp) -> tuple[UOp, UOp]|None:
    if ptr.op is Ops.INDEX and len(ptr.src) == 2 and ptr.src[0].without_after is ptr.buf_uop and ptr.src[1].vmin == ptr.src[1].vmax:
      return ptr.buf_uop, ptr.src[1]
    return None

  users: dict[UOp, list[UOp]] = {}
  stores: dict[tuple[UOp, UOp], list[UOp]] = {}
  loads: set[UOp] = set()
  varying = set(local_ids)
  for u in ops:
    if u.op in (Ops.CONST, Ops.PARAM, Ops.BUFFER, Ops.SPECIAL): continue
    if u.op is Ops.CALL: varying.update(s.buf_uop for s in u.src[1:] if s.addrspace is AddrSpace.REG)
    if u.op not in GroupOp.Elementwise | {Ops.RANGE, Ops.AFTER, Ops.INDEX, Ops.LOAD, Ops.STORE}:
      varying.add(u)
      continue
    # AFTER's extra sources order the computation but don't contribute to its value.
    for s in u.src[:1] if u.op is Ops.AFTER else u.src: users.setdefault(s, []).append(u)
    if u.op not in (Ops.LOAD, Ops.STORE) or (ptr:=u.src[0]).addrspace is not AddrSpace.REG: continue
    if u.op is Ops.LOAD: loads.add(u)
    else:
      # Close the loop from stores back to all reads, including those in the next iteration.
      users.setdefault(u, []).append(ptr.buf_uop)
      for r in u.ranges: users.setdefault(r, []).append(u)
      if len(u.src) == 2 and (slot:=fixed_slot(ptr)) is not None: stores.setdefault(slot, []).append(u)

  def mark_varying(pending:list[UOp]):
    while pending:
      varying.add(u:=pending.pop())
      pending.extend(users.pop(u, []))

  mark_varying(list(varying))
  # For remaining loads, require a preceding unconditional store to the same slot in an enclosing scope.
  for load in loads - varying:
    if (slot:=fixed_slot(load.src[0])) is None or not any(s.ranges.keys() <= load.ranges.keys() and s in load.backward_slice
                                                        for s in stores.get(slot, [])):
      mark_varying([load])
  return loads - varying

class RaceContext(NamedTuple):
  thread_ids: list[UOp]
  group_ids: list[UOp]
  barrier_loops: set[UOp]
  uniform_loads: set[UOp]

def z3_call(x:UOp, ctx:Z3Context) -> z3.ExprRef:
  """Give each unknown value its own function. Equal arguments force equal results across threads."""
  assert ctx.race is not None
  thread_ids, group_ids, barrier_loops, uniform_loads = ctx.race
  # Loads at the same index share a value. Local memory can be reused across workgroups and barrier iterations.
  if x.op is Ops.LOAD and (index:=x.src[0]).op is Ops.INDEX and index.addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL):
    inputs = list(index.src[1:])
    if index.addrspace is AddrSpace.LOCAL: inputs += [*group_ids, *(r for r in x.ranges if r in barrier_loops)]
  elif x in uniform_loads: inputs = [*group_ids, *x.ranges]
  else: inputs = [*thread_ids, *x.ranges]

  value = create_function(x.op.name.lower(), inputs, None if x.dtype == dtypes.bool else (x.vmin, x.vmax), ctx)
  if x.op is Ops.LOAD and len(x.src) == 3:
    _, fallback, gate = x.src
    return z3.If(ctx.values[gate], value, ctx.values[fallback])
  return value

# Only id and parameter bounds belong to the whole kernel. Access and barrier predicates bound their own ranges.
z3_race_renderer = PatternMatcher([
  (UPat((Ops.LOAD, Ops.INDEX, Ops.CALL), name="x"), z3_call),
  (UPat((Ops.CAST, Ops.BITCAST)+tuple(GroupOp.Comparison), src=(UPat(dtype=dtypes.floats),), allow_any_len=True, name="x"), z3_call),
  # After codegen moves gates to LOAD/STORE, any remaining invalid branch must not constrain unrelated accesses.
  (UPat.var("cond").where(UPat.var("x"), UPat(Ops.CONST, arg=Invalid)), lambda ctx,cond,x: ctx.values[x]),
  (UPat(Ops.RANGE, name="x"), lambda x,ctx: z3.BitVec(f"r{range_str(x)}", ctx.bv)),
]) + z3_renderer

def offset(ptr:UOp) -> UOp:
  if ptr.op in (Ops.AFTER, Ops.BITCAST, Ops.CAST): return offset(ptr.src[0])
  if ptr.op not in (Ops.INDEX, Ops.SHRINK): return UOp.const(0)
  base, idx = ptr.src[0], ptr.src[1].cast(dtypes.weakint)
  if is_image_shape(shape:=base._shape): idx = (idx*shape[1]+ptr.src[2].cast(dtypes.weakint))*4
  return offset(base) + idx*ptr.dtype.itemsize

def access_size(u:UOp) -> int: return u.src[0].max_numel()*u.src[0].dtype.itemsize

def make_substitution(coords:Iterable[z3.ExprRef], suffix:str) -> Callable:
  """Return a function that substitutes only the selected Z3 variables. For example, make_substitution([r], "k") maps r < n to r@k < n."""
  subs = [(v, z3.Const(f"{v}@{suffix}", v.sort())) for v in coords]
  @functools.cache
  def substitute(expr): return z3.substitute(expr, *subs)
  return substitute

def validate_races(sink:UOp, *, warp_size:int|None=None) -> None:
  """Rule out divergent barriers and conflicting memory accesses for two arbitrary threads."""
  ops = sink.toposort()
  if any(u.op is Ops.BACKEDGE for u in ops):
    print(f"# CHECK_RACES: skipping {sink.arg.name} (contains BACKEDGE)")
    return
  native = [u for u in ops if u.op is Ops.CALL and u.body.op is Ops.NATIVE]
  if cnt:=sum(any(x.addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL) for x in u.src[1:]) for u in native):
    print(f"# CHECK_RACES: {sink.arg.name} has {cnt} native calls with pointers whose memory accesses are not checked")
  if not (thread_ids:=sorted((u for u in ops if u.op is Ops.SPECIAL), key=lambda u: u.arg)): return

  barriers = [u for u in ops if u.op is Ops.BARRIER and u.arg in (None, "warp")]
  barriers.extend(u for u in native if "s_barrier(" in str(u.body.arg.code))
  barrier_loops = {r for b in barriers for r in b.ranges}
  local_ids, group_ids = partition(thread_ids, lambda u: u.arg[0] == "l")
  warp = UOp.const(0)
  if any(bar.arg == "warp" for bar in barriers):
    if warp_size is None or warp_size <= 0: raise RuntimeError("no proof: warp barrier requires a known warp size")
    local_id = UOp.const(0)
    for u in reversed(local_ids): local_id = local_id*u.src[0].cast(dtypes.weakint) + u.cast(dtypes.weakint)
    warp = local_id//warp_size

  # Only buffers with a store can race. Loads used in indices or gates are still rendered as dependencies.
  buffers: dict[UOp, list[UOp]] = {}
  for u in ops:
    if u.op in (Ops.LOAD, Ops.STORE) and u.src[0].addrspace in (AddrSpace.LOCAL, AddrSpace.GLOBAL):
      buffers.setdefault(u.src[0].buf_uop, []).append(u)
  buffers = {buf:group for buf,group in buffers.items() if any(u.op is Ops.STORE for u in group)}
  if not buffers and not barriers: return

  # Render once. Kernel parameters and uninterpreted functions stay shared.
  ranges = [r for r in ops if r.op is Ops.RANGE]
  span = {u:((start:=offset(u.src[0])), start+access_size(u)) for group in buffers.values() for u in group}
  inputs = [x for u,s in span.items() for x in (*s, *u.src[2:])]
  ctx = z3.Context()
  base = z3.Solver(ctx=ctx)
  uniform_loads = uniform_register_loads(ops, local_ids)
  render = functools.partial(render_z3, race=RaceContext(thread_ids, group_ids, barrier_loops, uniform_loads))
  rendered = render(base, *thread_ids, warp, *ranges, *inputs)
  z3map = rendered.values
  # vmin/vmax are wider than needed. If z3 can prove that nothing is undefined, render again without the undefined values.
  if rendered.defined:
    base.set(timeout=10_000)
    base.add(z3.Or([z3.And(z3.Not(ok), *(z3.And(z3map[r] >= 0, z3map[r] < z3map[r.src[0]]) for r in x.ranges)) for x,ok in rendered.defined]))
    proved = base.check() == z3.unsat
    base = z3.Solver(ctx=ctx)
    z3map = render(base, *thread_ids, warp, *ranges, *inputs, all_defined=proved).values
  # Give each access its own thread IDs and loop counters (r@1 and r@2).
  # Both thread mappings leave barrier counters (r@k) unchanged so the accesses refer to the same barrier occurrence.
  map_to_t1, map_to_t2 = (make_substitution((z3map[u] for u in thread_ids+ranges), suffix) for suffix in ("1", "2"))
  map_to_occurrence = make_substitution((z3map[r] for r in barrier_loops), "k")
  range_bounds = {r:z3.And(z3map[r] >= 0, z3map[r] < z3map[r.src[0]]) for r in ranges}

  # Pass ctx explicitly when the conjunction can be empty.
  same_group = z3.And([map_to_t1(z3map[g]) == map_to_t2(z3map[g]) for g in group_ids], ctx)
  same_warp = z3.And(same_group, map_to_t1(z3map[warp]) == map_to_t2(z3map[warp]))
  different_threads = z3.Or(*(map_to_t1(z3map[i]) != map_to_t2(z3map[i]) for i in thread_ids))
  bounds = z3.And(base.assertions())

  @functools.cache
  def possible(test:z3.BoolRef) -> bool:
    solver = z3.Solver(ctx=ctx)
    solver.set(timeout=RACE_TIMEOUT_MS, relevancy=0)
    solver.add(map_to_t1(bounds), map_to_t2(bounds), test)
    with cpu_profile("validate races with z3", "TINY"):
      if (res:=solver.check()) == z3.unsat: return False
    if res == z3.unknown: raise RuntimeError(f"no proof: {solver.reason_unknown()}")
    print(model_str(solver.model()))
    return True

  # Each barrier has a Boolean function phase(k) shared by both threads. True means occurrence k has already happened.
  barrier_phases = {}
  for i,bar in enumerate(barriers):
    # Can one thread reach barrier occurrence k while another in the same workgroup (or warp for a warp barrier) skips it?
    active = map_to_occurrence(z3.And([range_bounds[r] for r in bar.ranges], ctx))
    scope = same_warp if bar.arg == "warp" else same_group
    t1_is_active, t2_is_active = map_to_t1(active), map_to_t2(active)
    if possible(z3.And(scope, t1_is_active != t2_is_active)): raise RuntimeError("possible barrier divergence")
    occurrence_vars = {r:map_to_occurrence(z3map[r]) for r in sorted(bar.ranges, key=lambda r: -len(r.ranges))}
    phase = z3.Function(f"phase{i}", *(k.sort() for k in occurrence_vars.values()), z3.BoolSort(ctx))
    barrier_phases[bar] = occurrence_vars, phase(*occurrence_vars.values()), active

  def touches(u:UOp, byte:z3.BitVecRef) -> z3.BoolRef:
    """Can u access the chosen byte in the shared barrier phase?"""
    constraints = [range_bounds[r] for r in u.ranges] + [z3map[gate] for gate in u.src[2:]]
    if u.src[0].addrspace is AddrSpace.LOCAL:
      constraints.append(same_group)
      for bar,(occurrence_vars,shared_phase,occurrence_exists) in barrier_phases.items():
        # Has this access crossed occurrence k? If the access has no order wrt to the barrier than we get an OR condition
        crossed = True if bar in u.backward_slice else False if u in bar.backward_slice else shared_phase
        # Compare from the inside out. The outermost differing iteration decides.
        for r,k in occurrence_vars.items():
          if r not in u.ranges: continue
          if crossed is True: crossed = k <= z3map[r]
          elif crossed is False: crossed = k < z3map[r]
          else: crossed = z3.Or(k < z3map[r], z3.And(k == z3map[r], crossed))
        if crossed is shared_phase: continue
        # A store before the barrier in iteration i requires phase(k) == (k < i). A load after it requires phase(k) == (k <= i).
        same_phase = z3.Implies(occurrence_exists, shared_phase == crossed)
        if occurrence_vars: same_phase = z3.ForAll(list(occurrence_vars.values()), same_phase)
        constraints.append(z3.Implies(same_warp, same_phase) if bar.arg == "warp" else same_phase)
    start, end = span[u]
    return z3.simplify(z3.And(*constraints, z3map[start] <= byte, byte < z3map[end]))

  # Can one thread write a byte that another thread reads or writes? Both mappings preserve the byte and phase(k).
  for buf,group in buffers.items():
    start, _ = span[group[0]]
    byte = z3.FreshConst(z3map[start].sort(), "byte")
    touches_byte = {u:touches(u, byte) for u in group}
    t1_writes = map_to_t1(z3.Or([touches_byte[u] for u in group if u.op is Ops.STORE]))
    t2_accesses = map_to_t2(z3.Or(*touches_byte.values()))
    if possible(z3.And(different_threads, t1_writes, t2_accesses)):
      raise RuntimeError(f"possible data race on {buf.addrspace.name} buffer {buf.arg.slot}")
