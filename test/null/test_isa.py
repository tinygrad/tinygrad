# flake8: noqa: E702
import itertools, unittest
from enum import Enum, auto
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import Target
from tinygrad.codegen import line_rewrite
from tinygrad.codegen.late.regalloc import regalloc
from tinygrad.renderer.isa import ISARenderer, LinearContext, vdef, rdef, is_imm, vector_matcher
from tinygrad.uop.ops import Ops, UOp, graph_rewrite

pm_vectors = vector_matcher(128) + ISARenderer.pre_isel_matcher

def imm(i): return UOp.cconst(i, dtypes.int)
def view(x, start, count): return UOp(Ops.SHRINK, src=(x, imm(start), imm(count)))

def lower(*xs):
  return graph_rewrite(UOp.sink(*xs), pm_vectors, ctx=itertools.count(-1, -1), bottom_up=True).src

class TestVectorISA(unittest.TestCase):
  def test_accumulator(self):
    reg = UOp.placeholder((64,), dtypes.int, 0, AddrSpace.REG)
    a, b = (view(reg, i, 32) for i in (0,32))
    init = a.store(imm(0).broadcast(32))
    lo, hi = lower(view(reg.after(init), 0, 32).load(), b.load())
    self.assertIs(lo.src[0].src[1].src[0], lo.src[0].src[0])
    self.assertEqual(vdef(lo.src[0]).shape, (32,))
    self.assertIsNot(vdef(lo.src[0]), vdef(hi.src[0]))
    # A scalar access aliases the vector and both must use the same scratch buffer.
    vec, scalar = lower(a.load(), reg.index(imm(1)).load())
    self.assertIs(vec.src[0].buf_uop, scalar.src[0].buf_uop)
    self.assertIs(vec.src[0].addrspace, AddrSpace.LOCAL)

  def test_same_slot(self):
    # a LOCAL and a REG buffer can have the same slot, on the stack they are two buffers
    a, b = lower(*(UOp.placeholder((4,), dtypes.int, 0, space).index(imm(1)).load() for space in (AddrSpace.LOCAL, AddrSpace.REG)))
    self.assertEqual([x.src[0].addrspace for x in (a,b)], [AddrSpace.LOCAL]*2)
    self.assertIsNot(a.src[0].buf_uop, b.src[0].buf_uop)

  def test_gated_array(self):
    # the index of a false gate can be out of bounds, only a single register can be accessed then
    gate = UOp.variable("gate", 0, 1, dtypes.int) < 1
    for n, load, store in ((1, Ops.WHERE, 2), (4, Ops.LOAD, 3)):
      addr = UOp.placeholder((n,), dtypes.int, 0, AddrSpace.REG).index(UOp.variable("i", 0, n-1, dtypes.int))
      x, y = (graph_rewrite(u, ISARenderer.extra_matcher) for u in (addr.load(imm(0), gate), addr.store(imm(3), gate)))
      self.assertEqual((x.op, len(y.src)), (load, store))

  def test_split(self):
    x = UOp.param(0, dtypes.int16, 64).load()
    a, b = (UOp.param(i, dtypes.int, 32).load() for i in (1,2))
    joined = UOp.stack(*(s.index(imm(i)) for s in (a,b) for i in range(32)))
    wide = x.cast(dtypes.int)
    y = (wide < joined).where(wide, joined)
    packed, hi = lower(y.cast(dtypes.int16), UOp.stack(*(y.index(imm(i)) for i in range(32,64))))
    self.assertEqual(packed.shape, (64,))
    for i, (half,other) in enumerate(zip(packed.src[0].base.src, (a,b), strict=True)):
      part = view(x, i*32, 32).cast(dtypes.int)
      self.assertIs(half, (part < other).where(part, other))
    self.assertIs(hi, packed.src[0].base.src[1])

  def test_wide_load(self):
    src = UOp.param(0, dtypes.int, 64)
    packed, = lower(src.load().cast(dtypes.int16))
    self.assertEqual(packed.src[0].base.src, tuple(view(src, i, 32).load() for i in (0,32)))
    with self.assertRaisesRegex(RuntimeError, "no instruction for Ops.LOAD"):
      lower(UOp.param(0, dtypes.int, 33).load())

  def test_stack(self):
    src = UOp.param(0, dtypes.int16, 64)
    lanes = [src.index(imm(2*i)).load() + UOp.cconst(i, dtypes.int16) for i in range(32)]
    v, = lower(UOp.stack(*lanes))
    self.assertEqual((v.op, v.shape), (Ops.LOAD, (32,)))
    buf, *stores = v.src[0].src
    self.assertEqual((buf.addrspace, buf.shape), (AddrSpace.LOCAL, (32,)))
    self.assertEqual(stores, [buf.index(imm(i)).store(s) for i,s in enumerate(lanes)])

  def test_narrow_store(self):
    dst, src = (view(UOp.param(i, dtypes.int16, 64), 0, 32) for i in (0,1))
    val = src.load(UOp.cconst(0, dtypes.int16).broadcast(32), UOp.variable("gate", 0, 1, dtypes.int) < 1)
    group, = lower(dst.store(val))
    self.assertIs(group.op, Ops.AFTER)
    copies = group.src[1:]
    self.assertEqual([s.src[0] for s in copies], [dst.index(imm(i)) for i in range(32)])
    scratch = copies[0].src[1].src[0].src[0]
    self.assertEqual([s.src[1] for s in copies], [scratch.index(imm(i)).load() for i in range(32)])
    stores = [s for s in scratch.toposort() if s.op is Ops.STORE]
    self.assertEqual([(s.src[0].addrspace, s.shape) for s in stores], [(AddrSpace.LOCAL, (32,))]*2)

# a machine with two registers, small enough to run its instructions here
class T(Enum):
  LABEL = auto(); MOVi = auto(); ADDi = auto(); JMP = auto(); RET = auto()
  CMP = auto(); JF = auto(); LD = auto(); ST = auto(); OUT = auto()

class TinyRenderer(ISARenderer):
  has_local = False
  ops, write_flags, two_address, callee_saved = T, {T.CMP}, set(), ()
  def reg_class(self, x): return tuple(UOp.placeholder((1,), dtypes.int, i, AddrSpace.REG) for i in range(2))
  def loop_exit(self, idx, bound): return T.JF, idx.ins(T.CMP, bound, dtype=dtypes.void)
  def frame(self, size): return [UOp(Ops.NOOP).ins(T.LABEL, dtype=dtypes.void)]*2 # the slots need no stack pointer
  def spill(self, spill_slot, x): return x.ins(T.ST, UOp.const(spill_slot), dtype=dtypes.void)
  def fill(self, spill_slot, x): return UOp.const(spill_slot).ins(T.LD, dtype=x.dtype, regs=(x,))

def run(lst:list[UOp], renderer=TinyRenderer) -> list[int]:
  ctx = LinearContext(ren:=renderer(Target(device="CPU")), lst)
  lst = regalloc(ctx, line_rewrite(lst, ren.pre_regalloc_matcher, ctx))
  reg:dict[int, int] = {}; mem:dict[int, int] = {}; out:list[int] = []; flag, pc = False, 0
  labels = {u.src[1]:i for i,u in enumerate(lst) if u.body.arg.code is T.LABEL}
  def val(s:UOp) -> int: return s.src[0].val if is_imm(s) else s.val if s.op is Ops.CONST else reg[rdef(s).arg.slot]
  while (op:=(u:=lst[pc]).body.arg.code) is not T.RET:
    pc += 1
    if op is T.JMP or (op is T.JF and not flag): pc = labels[u.src[1]]
    if op in (T.LABEL, T.JMP, T.JF): continue
    a, *b = [val(s) for s in u.src_without_body if s.dtype is not dtypes.void]
    if op in (T.MOVi, T.LD, T.ADDi): reg[rdef(u).arg.slot] = a if op is T.MOVi else mem[a] if op is T.LD else a+b[0]
    elif op is T.ST: mem[b[0]] = a
    elif op is T.OUT: out.append(a)
    elif op is T.CMP: flag = a < b[0]
  return out

def movi(val:int, *regs:UOp) -> UOp: return UOp.const(val).ins(T.MOVi, dtype=dtypes.int, regs=regs)
def out(x:UOp) -> UOp: return x.ins(T.OUT, dtype=dtypes.void)

class TestRegalloc(unittest.TestCase):
  def test_barrier(self):
    class Threads(TinyRenderer): has_local = True
    lst = [a:=movi(1), o:=out(a), o.barrier()]
    self.assertEqual(run(lst), [1])
    with self.assertRaisesRegex(RuntimeError, "no instruction for Ops.BARRIER"): run(lst, Threads)

  def test_write_in_loop(self):
    # v loses its register before the loop, the body writes it and it is read after. the loop can run zero times
    v = UOp.placeholder((1,), dtypes.int, -9, AddrSpace.REG)
    for n in (0, 2):
      r = UOp.range(UOp.cconst(n, dtypes.int), 0, dtype=dtypes.int)
      lst = [movi(1, v), a:=movi(2), b:=movi(3), out(a), out(b), r, w:=movi(5, v), UOp(Ops.NOOP).after(w).end(r), out(v)]
      self.assertEqual(run(lst), [2, 3, 5 if n else 1])

if __name__ == "__main__": unittest.main()
