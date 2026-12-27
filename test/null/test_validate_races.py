import io, unittest
from contextlib import redirect_stdout
from dataclasses import replace
from unittest.mock import patch
from tinygrad import dtypes, Variable
from tinygrad.codegen import to_program, full_rewrite_to_sink
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import Context, Target
from tinygrad.renderer import Compiler
from tinygrad.renderer.cstyle import CUDARenderer, HIPRenderer, OpenCLRenderer
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, PatternMatcher, UOp
from tinygrad.uop.validate import access_size, maybe_undefined, validate_races

def buf(slot:int, size:int=64) -> UOp: return UOp.param(slot, dtypes.int, size)
def lds(size:int, slot:int=0) -> UOp: return UOp.placeholder((size,), dtypes.int, slot, AddrSpace.LOCAL)
def num(x:UOp) -> UOp: return x.cast(dtypes.int)

class TestValidateRaces(unittest.TestCase):
  def check(self, sink:UOp, warp_size:int|None=32):
    # codegen adds most of the missing barriers, check the kernel with only the ones it has
    with patch("tinygrad.codegen.pm_implicit_barriers", PatternMatcher([])):
      full = full_rewrite_to_sink(sink.sink(arg=KernelInfo(name="k", opts_to_apply=())), OpenCLRenderer(Target("CL")))
    validate_races(full, warp_size=warp_size)
  def assertRace(self, sink:UOp, msg:str="possible data race"):
    with self.assertRaisesRegex(RuntimeError, msg): self.check(sink)

  def setUp(self): self.t, self.g = UOp.range(8, 0, AxisType.LOCAL), UOp.range(8, 1, AxisType.GLOBAL)

  # GLOBAL memory
  def test_global_store(self):
    t, g = self.t, self.g
    self.check(buf(0)[g*8+t].store(1).end(t, g))
    self.assertRace(buf(0)[g*8+t//2].store(1).end(t, g), "GLOBAL buffer 0")
    self.assertRace(buf(0)[g*7+t].store(1).end(t, g))
  def test_global_gate(self):
    t, g = self.t, self.g
    self.check(buf(0)[g.valid(t.eq(3))].store(1).end(t, g))
    self.assertRace(buf(0)[g.valid(t >= 6)].store(1).end(t, g))
  def test_global_load_store(self):
    t, g = self.t, self.g
    self.check(buf(0)[g*8+t].store(buf(0)[g*8+t].load() + 1).end(t, g))
    self.assertRace(buf(0)[g*8+t].store(buf(0)[g*8+7-t].load()).end(t, g))
  def test_global_has_no_barrier(self):
    t, g = self.t, self.g
    st = buf(0)[g*8+t].store(1).barrier()
    self.assertRace(buf(1)[g*8+t].store(buf(0).after(st)[(g*8+t+1)%64].load()).end(t, g), "GLOBAL buffer 0")
  def test_symbolic(self):
    t, g, n = self.t, self.g, Variable("n", 1, 8)
    self.check(buf(0)[g*n+t.valid(t < n)].store(1).end(t, g))
    self.assertRace(buf(0)[g*n+t].store(1).end(t, g))

  # an index that depends on data
  def test_data_dependent_load(self):
    t, g = self.t, self.g
    idx = buf(1)[g*8+t].load().cast(dtypes.weakint)
    self.check(buf(0)[g*8+t].store(buf(2)[idx].load()).end(t, g))
    self.assertRace(buf(0)[g*8+t].store(buf(0)[idx].load()).end(t, g)) # not when that buffer is written
    self.check(buf(0)[g*8+t].store(buf(0)[g*8+t+(idx&0)].load()).end(t, g))
  def test_data_dependent_store(self):
    t, g = self.t, self.g
    data = buf(1)[g*8+t].load().cast(dtypes.weakint)
    self.assertRace(buf(0)[data].store(1).end(t, g))
    self.check(UOp.param(0, dtypes.int, 256)[(g*8+t)*4 + (data&3)].store(1).end(t, g)) # every thread has its own slice
    self.assertRace(UOp.param(0, dtypes.int, 256)[(g*8+t)*4 + (data&7)].store(1).end(t, g))

  def test_gated_load_index(self):
    t = UOp.special(8, "lidx0")
    def kernel(alt):
      data = buf(1)[t].load(UOp.const(alt, dtypes.int), t < 4)
      return buf(0)[t + (data.cast(dtypes.weakint)&1)*4].store(1).sink(arg=KernelInfo(name="gated"))
    # Lanes 0-3 can write 0-7. The fallback sends lanes 4-7 to either 8-11 or 4-7.
    validate_races(kernel(1))
    with self.assertRaisesRegex(RuntimeError, "possible data race"): validate_races(kernel(0))

  # an undefined index can be anything, and different for every thread
  def test_undefined_index(self):
    t, z = UOp.special(8, "gidx0"), UOp.variable("z", 0, 1, dtypes.int)
    a = UOp.variable("a", 126, 127, dtypes.int8)
    x = (a+1).cast(dtypes.int) - 127 # a+1 can overflow, but vmin/vmax say that x is in [0, 1]
    def validate(idx, gate=None):
      validate_races(buf(0)[idx].store(num(t), *(() if gate is None else (gate,))).sink(arg=KernelInfo(name="undefined")))
    five = UOp.const(5, dtypes.int)
    for idx, defined in ((five.alu(Ops.TRUNCDIV, z)+t, z > 0), (x+t, a < 127), (five.alu(Ops.TRUNCMOD, x+1)+t*8, a < 127)):
      with self.assertRaisesRegex(RuntimeError, "possible data race"): validate(idx)
      validate(idx, defined)
    validate(z*8+t)

  def test_overflow_looser_bounds(self):
    # vmin/vmax say that this can overflow, but it's at most 98
    t = UOp.special(8, "gidx0").cast(dtypes.int8)
    idx = t*14 - t*13 + t*13
    self.assertTrue(maybe_undefined(idx))
    validate_races(buf(0, 128)[idx].store(1).sink(arg=KernelInfo(name="loose")))

  # loads as functions of their address
  def test_uniform_load_of_written_buffer(self):
    t, g = self.t, self.g
    b1 = UOp.param(1, dtypes.int, 256)
    base = b1[g].load().cast(dtypes.weakint)%8
    st = buf(0)[g*8+(t+base)%8].store(1)
    # buffer 1 is written, but never at an address that's loaded
    self.check(UOp.group(st, b1[64+g*8+t].store(1)).end(t, g))
    self.assertRace(UOp.group(st, b1[g*8+t].store(1)).end(t, g), "GLOBAL buffer 1")
  def test_uniform_load_rewritten_in_loop(self):
    t, g, l, r = self.t, self.g, lds(1), UOp.range(4, 2)
    st = l.after(r)[UOp.const(0).valid(t.eq(0))].store(buf(1)[g*4+r].load()).barrier()
    sh = l.after(st)[0].load().cast(dtypes.weakint)%8
    self.check(UOp.param(0, dtypes.int, 256)[r*64+g*8+(t+sh)%8].store(1).barrier().end(r).end(t, g))
    # another iteration loads another value
    self.assertRace(buf(0)[g*8+(t+sh)%8].store(1).barrier().end(r).end(t, g), "GLOBAL buffer 0")
  def test_uniform_load_two_sections(self):
    # the same thread loads the same address twice, with a store in between. the values are different
    t, l = self.t, lds(1)
    st = l[UOp.const(0).valid(t.eq(0))].store(0).barrier()
    x = l.after(st)[0].load()
    st2 = l.after(st, buf(1)[t].store(x).barrier())[UOp.const(0).valid(t.eq(0))].store(5).barrier()
    y = l.after(st2)[0].load()
    self.assertRace(buf(0)[(t*(x.ne(y).cast(dtypes.weakint)*-1+1))].store(1).end(t), "GLOBAL buffer 0")

  # LOCAL memory
  def test_local_barrier(self):
    t, l = self.t, lds(8)
    def kernel(sync): return buf(0)[t].store(l.after(st.barrier() if sync else st)[7-t].load()).end(t)
    st = l[t].store(num(t))
    self.check(kernel(True))
    self.assertRace(kernel(False), "LOCAL buffer 0")
  def test_unordered_barrier(self):
    t, l = self.t, lds(8)
    st = l[t].store(num(t))
    def read(dep): return buf(0)[t].store(l.after(dep)[7-t].load())
    self.check(read(st.barrier()).end(t))
    # The barrier and the read both depend on st. Either can run first, independent of graph traversal order.
    self.assertRace(UOp.group(st.barrier(), read(st)).end(t))
    self.assertRace(UOp.group(read(st), st.barrier()).end(t))
    # A barrier before the read also needs to follow the write.
    self.assertRace(read(UOp.group(st, buf(1)[t].store(0).barrier())).end(t))
  def test_local_store(self):
    t, l = self.t, lds(8)
    self.check(buf(0)[t].store(l.after(l[UOp.const(0).valid(t.eq(0))].store(5).barrier())[0].load()).end(t))
    self.assertRace(buf(0)[t].store(l.after(l[0].store(5).barrier())[0].load()).end(t), "LOCAL buffer 0")
  def test_local_is_per_workgroup(self):
    t, g, l = self.t, self.g, lds(8)
    self.check(buf(0)[g*8+t].store(l.after(l[t].store(num(g)).barrier())[7-t].load()).end(t, g))
  def test_local_broadcast(self):
    t, g, l = self.t, self.g, lds(1)
    st = l[UOp.const(0).valid(t.eq(0))].store(buf(1)[g].load()).barrier()
    shift = l.after(st)[0].load().cast(dtypes.weakint)%8
    self.check(buf(0)[g*8+(t+shift)%8].store(1).end(t, g))
    self.assertRace(buf(0)[(g+shift)%8*8+t].store(1).end(t, g), "GLOBAL buffer 0")
  def test_global_and_loop_broadcast(self):
    t, g, r = self.t, self.g, UOp.range(4, 2)
    # uniform shift from a read-only GLOBAL buffer
    shift = buf(1)[g].load().cast(dtypes.weakint)%8
    self.check(buf(0)[g*8+(t+shift)%8].store(1).end(t, g))
    self.assertRace(buf(0)[(g+shift)%8*8+t].store(1).end(t, g), "GLOBAL buffer 0")
    # LOCAL broadcast read inside a loop after all writes
    l = lds(4)
    st = l[t.valid(t < 4)].store(buf(1)[g*4+t].load()).barrier()
    sh = l.after(st)[r].load().cast(dtypes.weakint)%8
    self.check(UOp.param(0, dtypes.int, 256)[r*64+g*8+(t+sh)%8].store(1).end(r, t, g))
    self.assertRace(buf(0)[g*8+(t+sh)%8].store(1).end(r, t, g), "GLOBAL buffer 0")
  def test_partial_overlap(self):
    t, l = self.t, lds(8)
    data = l.after(l[t].store(num(t))).bitcast(dtypes.uint8)
    def kernel(i): return buf(0)[t].store(data[i].load().cast(dtypes.int)).end(t)
    self.check(kernel(t*4+3))
    self.assertRace(kernel(((t+1)%8)*4+3), "LOCAL buffer 0")
  def test_nested_byte_offset(self):
    # Check the lowered pointer directly so codegen can't fold the SHRINK into the INDEX.
    t = UOp.special(8, "lidx0")
    def kernel(stride):
      view = UOp(Ops.SHRINK, src=(buf(0), t*stride, UOp.const(2)))
      return view.bitcast(dtypes.uint8)[(t%2)*4+3].store(1).sink(arg=KernelInfo(name="nested"))
    validate_races(kernel(2))
    with self.assertRaisesRegex(RuntimeError, "possible data race"): validate_races(kernel(1))
  def test_image_offset(self):
    t, img = UOp.special(8, "lidx0"), UOp.param(0, dtypes.float, 32)
    img = img.replace(arg=replace(img.arg, image=(2, 4)))
    def kernel(width): return img.index(t//4, t%width).store(1.).sink(arg=KernelInfo(name="image"))
    validate_races(kernel(4))
    self.assertEqual(access_size(kernel(2).src[0]), 16)
    with self.assertRaisesRegex(RuntimeError, "possible data race"): validate_races(kernel(2))
  def test_native_barrier(self):
    # a barrier in native code, it's ordered by what it returns
    def kernel(code:str) -> UOp:
      t, l, dep = self.t, lds(8), UOp.placeholder((1,), dtypes.int, 1, AddrSpace.REG)
      native = UOp.native(code, shape=(), dtype=dtypes.int, fmt=True).call(dep.after(l[t].store(num(t)))[0].load(), inline=False)
      return buf(0)[t].store(l.after(dep.after(l[t].store(num(t)))[0].store(native))[7-t].load()).end(t)
    self.check(kernel("({{ int _x = ({0}); __builtin_amdgcn_s_barrier(); _x; }})"))
    self.assertRace(kernel("({{ int _x = ({0}); __builtin_amdgcn_sched_barrier(0); _x; }})"), "LOCAL buffer 0")

  # LOCAL memory in a loop: write a buffer, barrier, read it
  def loop(self, nbufs:int, end_barrier:bool, n:int|UOp=4) -> UOp:
    t, r, l = self.t, UOp.range(n, 2), lds(16)
    acc = UOp.placeholder((1,), dtypes.int, 1, AddrSpace.REG)
    acc = acc.after(acc[0].store(0))
    st = l.after(r)[(r%nbufs)*8 + t].store(num(t+r)).barrier()
    upd = acc[0].store(acc.after(r)[0].load() + l.after(st)[(r%nbufs)*8 + 7-t].load())
    return buf(0)[t].store(acc.after((upd.barrier() if end_barrier else upd).end(r))[0].load()).end(t)
  def test_loop(self):
    self.check(self.loop(1, True))
    self.assertRace(self.loop(1, False)) # the store of the next iteration races with the load
    self.check(self.loop(2, False)) # except if that's in the other buffer
  def test_symbolic_loop(self):
    n = Variable("n", 0, 1000000)
    self.check(self.loop(1, False, 1))
    self.check(self.loop(2, False, n))
    self.assertRace(self.loop(1, False, n))
  def test_zero_trip_barrier(self):
    def kernel(minimum):
      t, l, r = self.t, lds(8), UOp.range(Variable("n", minimum, 4), 2)
      st = l[t].store(num(t))
      done = l.after(st, r)[t].store(num(t)).barrier().end(r)
      return buf(0)[t].store(l.after(done)[7-t].load()).end(t)
    self.check(kernel(1))
    self.assertRace(kernel(0))
  def test_loop_that_can_skip_barrier(self):
    # iteration 0 stores, iteration 2 loads. the only barrier in between is in a loop that can have zero iterations
    def kernel(minimum):
      t, l, o, r = self.t, lds(8), UOp.range(3, 2), UOp.range(Variable("n", minimum, 1), 3)
      st = l.after(o)[t.valid(o.eq(0))].store(num(t))
      read = buf(0)[t].store(l.after(st)[(7-t).valid(o.eq(2))].load())
      return buf(1).after(read, r)[t].store(num(t)).barrier().end(r).end(o).end(t)
    self.check(kernel(1))
    self.assertRace(kernel(0), "LOCAL buffer 0")
  def test_zero_trip_predicate(self):
    # the load after the loop only meets the store before it if the loop has no iterations
    def kernel(gate):
      t, l, n = self.t, lds(8), Variable("n", 0, 4)
      r = UOp.range(n, 2)
      st = l[t].store(num(t))
      sync = buf(1).after(st, r)[t].store(num(r)).barrier().end(r)
      return buf(0)[t].store(l.after(st, sync)[(7-t).valid(gate(n))].load()).end(t)
    self.check(kernel(lambda n: n > 0))
    self.assertRace(kernel(lambda n: n < 2), "LOCAL buffer 0")
  def test_loop_store_store(self):
    t, r, l = self.t, UOp.range(2, 2), lds(8)
    st = l.after(r)[(t+r)%8].store(num(t))
    self.check(st.barrier().end(r).end(t))
    self.assertRace(st.end(r).end(t))
  def test_dependent_loop_bound(self):
    t, l, outer = self.t, lds(8), UOp.range(4, 2)
    inner = UOp.range(outer%2+1, 3)
    st = l.after(outer, inner)[t].store(num(t))
    def kernel(dep): return buf(0)[t].store(l.after(dep)[7-t].load()).barrier().end(inner).barrier().end(outer).end(t)
    self.check(kernel(st.barrier()))
    self.assertRace(kernel(st))
  def test_dependent_symbolic_loop_bound(self):
    # the outer loop has a symbolic bound, and the barriers in one iteration depend on it
    t, l, outer = self.t, lds(8), UOp.range(Variable("n", 1, 3), 2)
    inner = UOp.range(3-outer, 3)
    st = l.after(outer, inner)[t].store(num(t))
    def kernel(dep): return buf(0)[t].store(l.after(dep)[7-t].load()).barrier().end(inner).end(outer).end(t)
    self.check(kernel(st.barrier()))
    self.assertRace(kernel(st))
  def test_backedge_skipped(self):
    t, l, r = self.t, lds(8), UOp.loop(2)
    st = l.after(r)[t].store(num(t)).barrier()
    read = buf(0)[t].store(l.after(st)[7-t].load())
    out = io.StringIO()
    with redirect_stdout(out): self.check(read.backedge(r, Variable("again", 0, 1).ne(0)).end(t))
    self.assertIn("skipping", out.getvalue())
  def test_nested_loop(self):
    # the inner loop starts again with buffer 0, the last load of it was from buffer 1 if it has an even number of iterations
    def kernel(n:int|UOp, outer:int|UOp=3) -> UOp:
      t, o, r, l = self.t, UOp.range(outer, 2), UOp.range(n, 3), lds(16)
      acc = UOp.placeholder((1,), dtypes.int, 1, AddrSpace.REG)
      acc = acc.after(acc[0].store(0))
      st = l.after(o, r)[(r%2)*8 + t].store(num(t+r)).barrier()
      upd = acc[0].store(acc.after(o, r)[0].load() + l.after(st)[(r%2)*8 + 7-t].load())
      return buf(0)[t].store(acc.after(upd.end(r).end(o))[0].load()).end(t)
    self.check(kernel(2))
    self.check(kernel(4))
    self.assertRace(kernel(3))
    # Both bounds are symbolic. Crossing the outer boundary requires a nonempty inner loop and at least two outer iterations.
    n, m = Variable("n", 0, 10000), Variable("m", 0, 10000)
    self.check(kernel(2*n, m))
    self.check(kernel(2*n+1, m.minimum(1)))
    self.assertRace(kernel(2*n+1, m))
  def test_barrier_divergence(self):
    t, g, l = self.t, self.g, lds(8)
    # barrier inside a thread-dependent trip count
    r = UOp.range(t%2 + 1, 2)
    st = l.after(r)[t].store(num(t)).barrier()
    self.assertRace(buf(0)[t].store(l.after(st)[7-t].load()).barrier().end(r).end(t), "barrier divergence")
    # barrier only thread 0 reaches
    r0 = UOp.range(t.eq(0).cast(dtypes.weakint), 3)
    st0 = l[t].store(num(t))
    self.assertRace(buf(0)[t].store(l.after(l.after(st0, r0)[t].store(num(t)).barrier().end(r0))[7-t].load()).end(t), "barrier divergence")
    # uniform bound from a read-only GLOBAL buffer is NOT divergent
    n = buf(1)[g].load().cast(dtypes.weakint).maximum(1).minimum(4)
    ru = UOp.range(n, 5)
    st_u = l.after(ru)[t].store(num(t)).barrier()
    self.check(buf(0)[g*8+t].store(l.after(st_u)[7-t].load()).barrier().end(ru).end(t, g))

  def test_barrier_register_update(self):
    # Like amd_indexer_topk, every lane updates its private loop condition from the same shared reduction.
    t, l, p = self.t, lds(8), UOp.range(4, 2)
    reg = UOp.placeholder((1,), dtypes.int, 1, AddrSpace.REG)
    def kernel(initial, varying=False):
      rem = reg.after(reg[0].store(initial), p)[0].load()
      active = UOp.range(rem.ne(0).cast(dtypes.weakint), 3)
      ready = l.after(active)[t].store(num(t)).barrier()
      r = UOp.range(8, 4)
      result = l.after(ready)[r].load().reduce(r, arg=(Ops.MAX, 0))
      update = reg.after(ready)[0].store(num(t) if varying else result)
      return update.end(active).barrier().end(p).end(t)
    self.check(kernel(1))
    self.assertRace(kernel(num(t)), "barrier divergence")
    self.assertRace(kernel(1, varying=True), "barrier divergence")

  def test_barrier_register_initialization(self):
    t, reg = self.t, UOp.placeholder((2,), dtypes.int, 1, AddrSpace.REG)
    def kernel(init):
      active = UOp.range(reg.after(init)[0].load().ne(0).cast(dtypes.weakint), 2)
      return buf(0).after(active)[t].store(1).barrier().end(active).end(t)
    self.check(kernel(reg[0].store(1)))
    self.assertRace(kernel(reg[1].store(1)), "barrier divergence")
    initialized = reg.after(reg[0].store(0))
    self.assertRace(kernel(initialized[UOp.const(0).valid(t.eq(0))].store(1)), "barrier divergence")
    r = UOp.range(t%2, 3)
    self.assertRace(kernel(initialized.after(r)[0].store(1).end(r)), "barrier divergence")

  def test_barrier_occurrences(self):
    # Odd lanes run one extra outer iteration. It matters only if the inner barrier executes there.
    t = self.t
    outer = UOp.range(t%2 + 1, 2)
    def kernel(when):
      inner = UOp.range(outer.eq(when).cast(dtypes.weakint), 3)
      return buf(0).after(inner)[t].store(num(outer)).barrier().end(inner).end(outer).end(t)
    self.check(kernel(0))
    self.assertRace(kernel(1), "barrier divergence")

  def test_barrier_same_count_different_iterations(self):
    # All lanes reach the barrier once, but disagree on which outer iteration contains it.
    t, outer = self.t, UOp.range(2, 2)
    inner = UOp.range(outer.eq(t%2).cast(dtypes.weakint), 3)
    self.assertRace(buf(0).after(inner)[t].store(num(outer)).barrier().end(inner).end(outer).end(t), "barrier divergence")

  def test_unordered_access(self):
    # the load has no order with the barrier, so it could run before or after it
    t, l = self.t, lds(8)
    ready = l[t].store(num(t)).barrier()
    ordered = buf(0)[t].store(l.after(ready)[7-t].load())
    self.check(ordered.end(t))
    self.assertRace(UOp.group(ordered, buf(1)[t].store(l[7-t].load())).end(t), "LOCAL buffer 0")
  def test_skipped_barrier_does_not_order_other_iterations(self):
    # only iteration 2 has a barrier. a load after it isn't ordered with a store in iteration 3
    t, r, l = self.t, UOp.range(4, 2), lds(8)
    inner = UOp.range(r.eq(2).cast(dtypes.weakint), 3)
    st = l.after(r)[t.valid(r.eq(3))].store(num(t))
    ready = UOp.group(st, inner).barrier().end(inner)
    self.assertRace(buf(0)[t].store(l.after(ready)[(7-t).valid(r.eq(2))].load()).end(r).end(t), "LOCAL buffer 0")

  def test_barrier_only_in_intermediate_iteration(self):
    # Neither endpoint executes a barrier. Only the iterations strictly between them can separate the accesses.
    t, l, r = self.t, lds(8), UOp.range(5, 2)
    def kernel(when):
      inner = UOp.range(r.eq(when).cast(dtypes.weakint), 3)
      st = l.after(r)[t.valid(r.eq(1))].store(num(t))
      read = buf(0)[t].store(l.after(st)[(7-t).valid(r.eq(3))].load())
      return UOp.group(read, inner).barrier().end(inner).end(r).end(t)
    self.check(kernel(2))
    self.assertRace(kernel(0))
    self.assertRace(kernel(4))

  def test_zero_trip_access(self):
    # The store address and value are independent of r. Its execution still requires n > 0.
    t, l, n = self.t, lds(8), Variable("n", 0, 4)
    r = UOp.range(n, 2)
    st = l.after(r)[t].store(num(t)).end(r)
    def kernel(gate): return buf(0)[t].store(l.after(st)[(7-t).valid(gate)].load()).end(t)
    self.check(kernel(n.eq(0)))
    self.assertRace(kernel(n.eq(1)))

  # warp barriers order the lanes of a warp, but not the warps of a workgroup
  def warp_reduce(self, n:int, steps:tuple[int, ...], arg:str|None="warp") -> UOp:
    # every step adds the value of another lane, like l[t] += l[t+step]
    t, l = UOp.range(n, 0, AxisType.LOCAL), lds(2*n)
    st = l[t].store(num(t)).barrier()
    for s in steps:
      new = l.after(st)[t].load() + l.after(st)[t+s].load()
      st = l.after(new.barrier(arg=arg))[t].store(new).barrier(arg=arg)
    return st.end(t)
  def test_warp_barrier(self):
    self.check(self.warp_reduce(32, (16, 8, 4, 2, 1)))
    self.check(self.warp_reduce(32, (16, 8, 4, 2, 1), arg=None))
    # these aren't barriers
    self.assertRace(self.warp_reduce(32, (16,), arg="system"), "LOCAL buffer 0")
    # with two warps lane 31 of the first warp reads from the second warp
    self.assertRace(self.warp_reduce(64, (1,)), "LOCAL buffer 0")
    self.assertRace(self.warp_reduce(64, (32,)), "LOCAL buffer 0")
    self.check(self.warp_reduce(64, (32, 1), arg=None))
  def test_warp_barrier_both_orders(self):
    t, l = self.t, lds(8)
    def load_store(arg): return l.after((x:=l[t].load()).barrier(arg=arg))[(t+1)%8].store(x + 1).end(t)
    def store_load(arg): return buf(0)[t].store(l.after(l[t].store(num(t)).barrier(arg=arg))[7-t].load()).end(t)
    for kernel in (load_store, store_load):
      self.check(kernel("warp"))
      self.assertRace(kernel("system"), "LOCAL buffer 0")
  def test_target_warp_size(self):
    # Lanes 0 and 32 share a wave on gfx9, but cross a warp boundary on gfx12 and CUDA.
    t, l = UOp.range(64, 0, AxisType.LOCAL), lds(64)
    ready = l[t].store(num(t)).barrier(arg="warp")
    read = buf(0)[t].store(l.after(ready)[(t+32)%64].load()).end(t)
    with self.assertRaisesRegex(RuntimeError, "known warp size"): self.check(read, warp_size=None)
    sink = read.sink(arg=KernelInfo(name="swap_halves", opts_to_apply=()))
    with patch("tinygrad.runtime.support.compiler_amd.HIPCompiler", return_value=Compiler()):
      cdna, rdna = (HIPRenderer(Target("AMD", arch=arch)) for arch in ("gfx942", "gfx1201"))
    with patch("tinygrad.runtime.support.compiler_cuda.NVRTCCompiler", return_value=Compiler()): cuda = CUDARenderer(Target("CUDA", arch="sm_70"))
    with Context(CHECK_RACES=1), patch.dict("tinygrad.codegen.to_program_cache", clear=True), \
         patch("tinygrad.codegen.pm_implicit_barriers", PatternMatcher([])):
      to_program(sink, cdna)
      for renderer in (rdna, cuda):
        with self.assertRaisesRegex(RuntimeError, "possible data race"): to_program(sink, renderer)
  def test_data_dependency_is_not_a_barrier(self):
    # the compiler can't reorder these, but that's only safe if the lanes are in lockstep
    t, l = self.t, lds(8)
    self.assertRace(l[(t+1)%8].store(l[t].load() + 1).end(t), "LOCAL buffer 0")
  def test_warp_barrier_warp_order(self):
    # the warp has the threads in the order of the first local id
    w, t, l = UOp.range(2, 1, AxisType.LOCAL), UOp.range(32, 0, AxisType.LOCAL), lds(64)
    ready = l[w*32+t].store(num(t)).barrier(arg="warp")
    self.check(buf(0)[w*32+t].store(l.after(ready)[w*32+31-t].load()).end(t, w))
    self.assertRace(buf(0)[w*32+t].store(l.after(ready)[(1-w)*32+t].load()).end(t, w), "LOCAL buffer 0")
  def test_warp_barrier_two_lanes_same_address(self):
    t, l = self.t, lds(8)
    self.assertRace(l.after(l[t].store(num(t)).barrier(arg="warp"))[t//2].store(1).end(t), "LOCAL buffer 0")
  def test_warp_barrier_global(self):
    # nothing orders GLOBAL
    t, g = self.t, self.g
    ready = buf(0)[g*8+t].store(num(t)).barrier(arg="warp")
    self.assertRace(buf(1)[g*8+t].store(buf(0).after(ready)[g*8+7-t].load()).end(t, g), "GLOBAL buffer 0")
  def test_warp_barrier_loop(self):
    # load in one iteration, store in the next one
    t, r, l = self.t, UOp.range(4, 2), lds(8)
    def kernel(end): return end((x:=l.after(r)[t].load()).barrier(arg="warp"), x).end(r).end(t)
    self.check(kernel(lambda b, x: l.after(b)[(t+1)%8].store(x).barrier(arg="warp")))
    self.assertRace(kernel(lambda b, x: l.after(b)[(t+1)%8].store(x)), "LOCAL buffer 0")
  def test_warp_barrier_divergence(self):
    t, l = UOp.range(64, 0, AxisType.LOCAL), lds(64)
    def kernel(n, arg):
      r = UOp.range(n.cast(dtypes.weakint), 2)
      w = t//32*32
      return l.after((x:=l.after(r)[t].load()).barrier(arg=arg))[w+(t+1)%32].store(x).barrier(arg=arg).end(r).end(t)
    # only the first warp enters the loop. the whole warp does, but not the whole workgroup
    self.check(kernel(t < 32, "warp"))
    with self.assertRaisesRegex(RuntimeError, "possible barrier divergence"): self.check(kernel(t < 32, "warp"), warp_size=64)
    self.assertRace(kernel(t < 32, None), "possible barrier divergence")
    # some lanes of a warp enter the loop
    self.assertRace(kernel(t < 40, "warp"), "possible barrier divergence")
  def test_warp_barrier_load_is_not_uniform_over_iterations(self):
    # x is the same for all lanes of an iteration, but it's different in the next iteration
    t, r, l, out = self.t, UOp.range(4, 2), lds(1), lds(64, 1)
    def kernel(arg):
      x = l.after(r)[0].load()
      write = out[((x & 7)*8+t)].store(num(t))
      return l.after(UOp.group(write, x).barrier(arg="warp"))[UOp.const(0).valid(t.eq(0))].store(x + 1).barrier(arg=arg).end(r).end(t)
    self.check(kernel("warp"))
    self.assertRace(kernel("system"))
  def test_warp_barrier_render(self):
    sink = self.warp_reduce(32, (16, 8)).sink(arg=KernelInfo(name="k", opts_to_apply=()))
    with patch("tinygrad.runtime.support.compiler_amd.HIPCompiler", return_value=Compiler()): hip = HIPRenderer(Target("AMD", arch="gfx1201"))
    with patch("tinygrad.runtime.support.compiler_cuda.NVRTCCompiler", return_value=Compiler()): cuda = CUDARenderer(Target("CUDA", arch="sm_70"))
    for renderer, warp, group in ((hip, '__builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");', "s_barrier"),
                                  (cuda, "__syncwarp();", "__syncthreads")):
      src = next(u.arg for u in to_program(sink, renderer).src if u.op is Ops.SOURCE)
      self.assertEqual(src.count(warp), 4)
      # an explicit warp barrier doesn't get an implicit workgroup barrier
      self.assertEqual(src.count(group), 1)

  def test_timeout_is_an_error(self):
    t, g = self.t, self.g
    sink = buf(0)[((g*8+t)^(t*5)) & 63].store(1).end(t, g)
    with patch("tinygrad.uop.validate.RACE_TIMEOUT_MS", 1): self.assertRace(sink, "no proof|possible data race")

  def test_slop_gemv(self):
    import slopkernels
    with Context(CACHELEVEL=0): gemv = slopkernels.get("amd_gemv_f16_f32").specialize(tokens=2, out_features=1024, in_blks=16, val_chunk=4, arch=12)
    # Render HIP source without needing ROCm. Check the specialized graph and both missing-barrier variants.
    with patch("tinygrad.runtime.support.compiler_amd.HIPCompiler", return_value=Compiler()):
      renderer = HIPRenderer(Target("AMD", arch="gfx1201"))
    with Context(CHECK_RACES=1), patch.dict("tinygrad.codegen.to_program_cache", clear=True), \
         patch("tinygrad.codegen.pm_implicit_barriers", PatternMatcher([])):
      to_program(gemv, renderer)
      ready, reuse = [u for u in gemv.toposort() if u.op is Ops.BARRIER]
      for barrier in (ready, reuse):
        with self.assertRaisesRegex(RuntimeError, "LOCAL buffer"): to_program(gemv.substitute({barrier:barrier.src[0]}), renderer)

  def test_to_program(self):
    t = self.t
    good, bad = (buf(0)[x].store(1).end(t).sink(arg=KernelInfo(name="k", opts_to_apply=())) for x in (t, t//2))
    renderer = OpenCLRenderer(Target("CL"))
    with Context(CHECK_RACES=0): to_program(bad, renderer)
    with Context(CHECK_RACES=1):
      to_program(good, renderer)
      # it's in the cache now
      to_program(bad, renderer)
      with patch.dict("tinygrad.codegen.to_program_cache", clear=True), patch("tinygrad.codegen.linearize", side_effect=AssertionError), \
           self.assertRaisesRegex(RuntimeError, "possible data race"):
        to_program(bad, renderer)

if __name__ == "__main__":
  unittest.main()
