import random
import z3
from tinygrad import dtypes, Device
from tinygrad.uop.validate import uops_to_z3
from tinygrad.uop.ops import UOp
from tinygrad.codegen.decomp.op import fast_idiv
random.seed(42)

powers_of_two = [2**i for i in range(64)]
if __name__ == "__main__":
  skipped = 0
  for i in range(10_000):
    if i % 1000 == 0:
      print(f"Progress: {i}")
    dt = random.choice(dtypes.ints)
    vmax = random.randint(1, 2**random.randint(1, dt.max.bit_length()))
    u = UOp.variable('x', random.randint(0, vmax-1) if vmax > 1 else 0, vmax, dtype=dt)
    d = random.randint(1, max(1, u.vmax)*2)
    if d in powers_of_two: continue
    expr = fast_idiv(Device[Device.DEFAULT].renderer, u, d)
    if expr is None: continue

    solver = z3.Solver()
    solver.set(timeout=5000)  # 64 bit multiplications can take very long to verify
    z3_expr, x, z3_d = uops_to_z3(solver, expr, u, UOp.const(d))

    solver.add(z3_expr != x/z3_d)
    if (check:=solver.check()) == z3.unknown: skipped += 1
    elif check == z3.sat:
      assert False, f"Failed: {expr.render()} != x//{d} at x={solver.model()}\nx={u}\nd={d}\n{z3_expr=}\n{x/z3_d=}"
  print(f"Skipped {skipped} expressions due to timeout")
