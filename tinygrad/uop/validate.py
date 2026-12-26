from typing import NamedTuple
from tinygrad.uop.ops import PatternMatcher, UPat, GroupOp, Ops, UOp, python_alu, range_str
from tinygrad.dtype import dtypes, Invalid
from tinygrad.helpers import cpu_profile
import z3

# older versions of z3 dont have some operators like & overloaded
if z3.get_version() < (4, 12, 4, 0):
  raise ImportError("bounds checking requires z3 >= 4.12.4, use CHECK_OOB=0 to disable, or \"pip install 'z3-solver>=4.12.4\"")

class Z3Context(NamedTuple):
  solver: z3.Solver
  values: dict[UOp, z3.ExprRef]
  bv: z3.BitVecSortRef

# Z3 defines division by zero and out-of-range shifts. Leave their results unconstrained.
def undefined_if(cond:z3.BoolRef, x:z3.ExprRef) -> z3.ExprRef: return z3.If(cond, z3.FreshConst(x.sort(), "undefined"), x)

z3_ops = {**python_alu, Ops.WHERE: z3.If, Ops.MAX: lambda a,b: z3.If(a<b, b, a)}
# Bitvector / truncates and % has the sign of the divisor. Subtract the remainder first for floor division.
z3_divmod = {Ops.TRUNCDIV: (lambda a,b: a/b, z3.UDiv), Ops.TRUNCMOD: (z3.SRem, z3.URem),
             Ops.DIV: (lambda a,b: (a-a%b)/b, z3.UDiv), Ops.MOD: (lambda a,b: a%b, z3.URem)}
def z3_alu(x:UOp, *src:z3.ExprRef) -> z3.ExprRef:
  if x.op in z3_divmod:
    # Unsigned division is faster and equivalent when both inputs are nonnegative.
    signed, unsigned = z3_divmod[x.op]
    a, b = x.src
    ret = (unsigned if a.vmin >= 0 and b.vmin >= 0 else signed)(*src)
    return undefined_if(src[1] == 0, ret) if b.vmin <= 0 <= b.vmax else ret
  ret = z3_ops[x.op](*src)
  if x.op in (Ops.SHL, Ops.SHR) and ((count:=x.src[1]).vmin < 0 or count.vmax >= x.dtype.bitsize):
    return undefined_if(z3.Or(src[1] < 0, src[1] > min(count.vmax, x.dtype.bitsize-1)), ret)
  return ret

def create_bounded(name:str, vmin:int|z3.ExprRef, vmax:int|z3.ExprRef, ctx:Z3Context) -> z3.ExprRef:
  s = z3.BitVec(name, ctx.bv)
  ctx.solver.add(vmin <= s, s <= vmax)
  return s
def create_var(x:UOp, ctx:Z3Context) -> z3.ExprRef:
  name = x.expr if x.op is Ops.PARAM else f"{x.op.name.lower()}{len(ctx.values)}"
  return z3.Bool(name, ctx=ctx.solver.ctx) if x.dtype == dtypes.bool else create_bounded(name, x.vmin, x.vmax, ctx)
# a cast only converts between bool and int, z3_wrap models the width
def z3_cast(c:UOp, x:z3.ExprRef, bv:z3.BitVecSortRef) -> z3.ExprRef:
  if (c.src[0].dtype == dtypes.bool) == (c.dtype == dtypes.bool): return x
  return x != 0 if c.dtype == dtypes.bool else z3.If(x, z3.BitVecVal(1, bv), 0)
# Wrap full-range results to the dtype. Preserve wider bounds when signed overflow is explicit.
def z3_wrap(u:UOp, x:z3.ExprRef) -> z3.ExprRef:
  if u.op not in GroupOp.Elementwise or u.dtype not in dtypes.ints or (u.vmin, u.vmax) != (u.dtype.min, u.dtype.max): return x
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
  (UPat(GroupOp.ALU, name="x"), lambda x,ctx: z3_alu(x, *(ctx.values[s] for s in x.src))),
])

def uops_to_z3(solver:z3.Solver, *uops: UOp) -> list[z3.ExprRef]:
  # gate on upstream memory addressing, but keep INDEX as an unknown LOAD
  lst = list(UOp.sink(*uops).toposort(gate=lambda x: x.op not in {Ops.SHRINK, Ops.ALLOC, Ops.BUFFER}
                                      and (x.dtype in dtypes.ints+(dtypes.bool, dtypes.weakint) or x.op is Ops.SINK)))[:-1]
  # one bit for the sign and one to spare for size-1 and a-a%b
  width = 2 + max((int(v).bit_length() for u in lst if u.arg is not Invalid for v in (u.vmin, u.vmax)), default=0)
  ctx = Z3Context(solver, {}, z3.BitVecSort(width, ctx=solver.ctx))
  for u in lst:
    if (z3_rewritten:=z3_renderer.rewrite(u, ctx=ctx)) is None: raise NotImplementedError(f"{u.op} is not supported by z3")
    ctx.values[u] = z3_wrap(u, z3_rewritten)
  assert all(u in ctx.values for u in uops), "UOp failed to rewrite to z3!"
  return [ctx.values[u] for u in uops]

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
