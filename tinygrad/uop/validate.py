from typing import Callable
from tinygrad.uop.ops import PatternMatcher, UPat, GroupOp, Ops, UOp, python_alu, range_str
from tinygrad.dtype import dtypes, Invalid
from tinygrad.helpers import cpu_profile
import z3

# older versions of z3 dont have some operators like & overloaded
if z3.get_version() < (4, 12, 4, 0):
  raise ImportError("bounds checking requires z3 >= 4.12.4, use CHECK_OOB=0 to disable, or \"pip install 'z3-solver>=4.12.4\"")

# ints are signed bitvectors that are wide enough for all the values in the query. bools are z3 bools
z3_alu: dict[Ops, Callable[..., z3.ExprRef]] = {**python_alu, Ops.WHERE: z3.If, Ops.MAX: lambda a,b: z3.If(a<b, b, a)}

# z3 has fixed results for dividing by zero and for shift counts outside the dtype, but it can be anything
def undefined_if(cond:z3.BoolRef, x:z3.ExprRef) -> z3.ExprRef: return z3.If(cond, z3.FreshConst(x.sort(), "undefined"), x)
def z3_shift(x:UOp, ctx:tuple) -> z3.ExprRef:
  a, b = ctx[1][x.src[0]], ctx[1][x.src[1]]
  ret = a << b if x.op is Ops.SHL else a >> b
  if 0 <= x.src[1].vmin and x.src[1].vmax < x.dtype.bitsize: return ret
  return undefined_if(z3.Or(b < 0, b > min(x.src[1].vmax, x.dtype.bitsize-1)), ret)
# / on a bitvector truncates and % has the sign of the divisor. the unsigned versions are the same for positive values, but faster
z3_signed = {Ops.TRUNCDIV: lambda a,b: a/b, Ops.TRUNCMOD: z3.SRem, Ops.DIV: lambda a,b: (a-a%b)/b, Ops.MOD: lambda a,b: a%b}
z3_unsigned = {Ops.TRUNCDIV: z3.UDiv, Ops.TRUNCMOD: z3.URem, Ops.DIV: z3.UDiv, Ops.MOD: z3.URem}
def z3_divmod(x:UOp, ctx:tuple) -> z3.ExprRef:
  a, b = ctx[1][x.src[0]], ctx[1][x.src[1]]
  ret = (z3_unsigned if x.src[0].vmin >= 0 and x.src[1].vmin >= 0 else z3_signed)[x.op](a, b)
  return undefined_if(b == 0, ret) if x.src[1].vmin <= 0 <= x.src[1].vmax else ret

def create_bounded(name:str, vmin:int|z3.ExprRef, vmax:int|z3.ExprRef, ctx:tuple) -> z3.ExprRef:
  s = z3.BitVec(name, ctx[2], ctx=ctx[0].ctx)
  ctx[0].add(vmin <= s, s <= vmax)
  return s
def create_var(x:UOp, ctx:tuple) -> z3.ExprRef:
  name = x.expr if x.op is Ops.PARAM else f"{x.op.name.lower()}{len(ctx[1])}"
  return z3.Bool(name, ctx=ctx[0].ctx) if x.dtype == dtypes.bool else create_bounded(name, x.vmin, x.vmax, ctx)
# a cast only converts between bool and int, z3_wrap models the width
def z3_cast(c:UOp, x:UOp, ctx:tuple) -> z3.ExprRef:
  if (x.dtype == dtypes.bool) == (c.dtype == dtypes.bool): return ctx[1][x]
  return ctx[1][x] != 0 if c.dtype == dtypes.bool else z3.If(ctx[1][x], *(z3.BitVecVal(v, ctx[2], ctx=ctx[0].ctx) for v in (1, 0)))
# keep the low bits where vmin/vmax can't show the value fits its dtype. signed overflow has a larger vmin/vmax, so that is not hidden
def z3_wrap(u:UOp, x:z3.ExprRef) -> z3.ExprRef:
  if u.dtype not in dtypes.ints or u.op not in GroupOp.ALU|{Ops.CAST, Ops.BITCAST} or (u.vmin, u.vmax) != (u.dtype.min, u.dtype.max): return x
  bits = 8*u.dtype.itemsize
  return (z3.ZeroExt if dtypes.is_unsigned(u.dtype) else z3.SignExt)(x.size()-bits, z3.Extract(bits-1, 0, x))

# ctx is (solver, z3map, width of the bitvectors)
z3_renderer = PatternMatcher([
  # the valid condition is a constraint
  (UPat.var("cond").where(UPat.var("x"), UPat(Ops.CONST, arg=Invalid)), lambda x,cond,ctx: ctx[0].add(ctx[1][cond]) or ctx[1][x]),
  # variables
  (UPat((Ops.SPECIAL, Ops.RANGE), name="x"), lambda x,ctx:
   create_bounded(x.arg if x.op is Ops.SPECIAL else f"r{range_str(x)}", 0, ctx[1][x.src[0]]-1, ctx)),
  # unknown values are variables bounded by their vmin/vmax: params, loads (non-pointer INDEX is a LOAD) and anything from floats
  # an AFTER passes its value through, its extra srcs are ordering deps and are ignored
  (UPat(Ops.AFTER, name="x"), lambda x,ctx: ctx[1][x.src[0]] if x.src[0] in ctx[1] else create_var(x, ctx)),
  (UPat((Ops.PARAM, Ops.LOAD, Ops.INDEX), name="x"), create_var),
  (UPat((Ops.CAST, Ops.BITCAST)+tuple(GroupOp.Comparison), src=UPat(dtype=dtypes.floats), name="x"), create_var),
  # constants
  (UPat(Ops.CONST, arg=Invalid), lambda ctx: z3.BitVec("Invalid", ctx[2], ctx=ctx[0].ctx)),
  (UPat(Ops.CONST, name="x"), lambda x,ctx:
   z3.BoolVal(x.val, ctx=ctx[0].ctx) if x.dtype == dtypes.bool else z3.BitVecVal(x.val, ctx[2], ctx=ctx[0].ctx)),
  (UPat((Ops.CAST, Ops.BITCAST), src=(UPat.var("x"),), name="c"), z3_cast),
  (UPat((Ops.SHL, Ops.SHR), name="x"), z3_shift),
  (UPat(tuple(z3_signed), name="x"), z3_divmod),
  (UPat(GroupOp.ALU, name="x"), lambda x,ctx: z3_alu[x.op](*(ctx[1][s] for s in x.src))),
])

def uops_to_z3(solver:z3.Solver, *uops: UOp) -> list[z3.ExprRef]:
  # gate on upstream memory addressing, but keep INDEX as an unknown LOAD
  lst = list(UOp.sink(*uops).toposort(gate=lambda x: x.op not in {Ops.SHRINK, Ops.ALLOC, Ops.BUFFER}
                                      and (x.dtype in dtypes.ints+(dtypes.bool, dtypes.weakint) or x.op is Ops.SINK)))[:-1]
  # one bit for the sign and one to spare for size-1 and a-a%b
  width = 2 + max((int(v).bit_length() for u in lst if u.arg is not Invalid for v in (u.vmin, u.vmax)), default=0)
  z3map: dict[UOp, z3.ExprRef] = {}
  ctx = (solver, z3map, width)
  for u in lst:
    if (z3_rewritten:=z3_renderer.rewrite(u, ctx=ctx)) is None: raise NotImplementedError(f"{u.op} is not supported by z3")
    z3map[u] = z3_wrap(u, z3_rewritten)
  assert all(u in z3map for u in uops), "UOp failed to rewrite to z3!"
  return [z3map[u] for u in uops]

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
