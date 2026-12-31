import unittest, io
from contextlib import redirect_stdout
from tinygrad import Tensor, Device
from tinygrad.helpers import DEV, Target
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.uop.ops import UOp, KernelInfo
from tinygrad.renderer.nir import LVPRenderer
from tinygrad.renderer.x86 import X86Renderer, X86Ops, RAX, RCX
from tinygrad.renderer.cstyle import TCCRenderer
from tinygrad.codegen import to_program
if DEV.renderer == "LLVM": from test.runtime import test_ops

@unittest.skipIf(Device.DEFAULT != "CPU", "only run on CPU")
class TestCPU(unittest.TestCase):
  def test_arch_feats(self):
    ast = (Tensor.empty(16) + Tensor.empty(16)).schedule_linear().src[-1].src[0]
    for ren in Device[Device.DEFAULT].renderers:
      for arch, expect_vmov in [("x86_64,x86-64,avx", True), ("x86_64,x86-64,-avx", False)]:
        with self.subTest(arch=arch):
          if ren is X86Renderer: continue # X86 requires avx support
          if ren in (LVPRenderer, TCCRenderer): continue # LVP and TCC do not play nice with cross compilation
          r = ren(Target(device="CPU", arch=arch))
          p = to_program(ast, r)
          lib = r.compiler.compile(p.src[2].arg)
          out = io.StringIO()
          with redirect_stdout(out): r.compiler.disassemble(lib)
          self.assertEqual("vmov" in out.getvalue(), expect_vmov, out.getvalue())

class TestOps(unittest.TestCase):
  @unittest.skipUnless(Device.DEFAULT == "CPU" and DEV.renderer == "LLVM", "DEVECTORIZE=0 only for LLVM")
  def test_strided_conv2d_simple_vec(self):
    test_ops.TestOps.test_strided_conv2d_simple(self)

@unittest.skipUnless(DEV.renderer == "X86", "requires the x86 renderer")
class TestX86(unittest.TestCase):
  def test_reg_liveness(self):
    def c(n:int): return UOp.cconst(n, dtypes.i32)
    def r(*cons:UOp): return UOp.stack(*cons)
    def custom_shr(out:UOp) -> UOp:
      dst = c(0x1234).ins(X86Ops.MOVi, regs=(r(RCX, RAX),))
      cnt = c(3).ins(X86Ops.MOVi, regs=(r(RCX),))
      inc = cnt.ins(X86Ops.ADDi, c(1), regs=(r(RCX),))
      shr = dst.ins(X86Ops.SHR, cnt, regs=(r(RCX, RAX),))
      # almost works without the .index on CALL
      #return out.store(UOp.stack(dst, inc, shr)).sink(arg=KernelInfo("custom_shr"))
      return out.store(UOp.stack(dst.index(0, 0), inc.index(0, 0), shr.index(0, 0))).sink(arg=KernelInfo("custom_shr"))
    out = Tensor.empty(3, dtype=dtypes.i32, device="CPU").custom_kernel(fxn=custom_shr)[0]
    # dst and cnt must both remain live until SHR reads them
    self.assertEqual(out.tolist(), [0x1234, 4, 0x1234 >> 3])

  def test_uint8_loop(self):
    def kernel(o):
      i = UOp.range(2**7+1, 0, dtype=dtypes.uint8)
      return o[0].store(i.cast(dtypes.int)).end(i).sink(arg=KernelInfo(opts_to_apply=()))
    self.assertEqual(Tensor.zeros(1, dtype=dtypes.int).contiguous().custom_kernel(fxn=kernel)[0].item(), 2**7)

  def test_local_and_reg_array_same_slot(self):
    for slot in (0, -1):
      def kernel(out:UOp, src:UOp) -> UOp:
        i, j, k = (UOp.range(4, a) for a in range(3))
        a, b = (UOp.placeholder((4,), dtypes.int, slot, space) for space in (AddrSpace.LOCAL, AddrSpace.REG))
        a, b = a.after(a[i].store(src[i]).end(i)), b.after(b[j].store(src[j]*10).end(j))
        return out[k].store(a[k]+b[3-k]).end(k).sink(arg=KernelInfo(opts_to_apply=()))
      with self.subTest(slot=slot):
        src = Tensor([1, 2, 3, 4], dtype=dtypes.int).realize()
        self.assertEqual(Tensor.empty_like(src).custom_kernel(src, fxn=kernel)[0].tolist(), [41, 32, 23, 14])

  def test_gated_reg_array(self):
    # the index is out of bounds when the gate is false
    def kernel(out:UOp, src:UOp) -> UOp:
      i = UOp.range(2, 0)
      buf, x = UOp.placeholder((4,), dtypes.int, 0, AddrSpace.REG), src[i]
      idx = x.valid((x >= 0) & (x < 4))
      return out[i].store(buf.after(buf[idx].store(9))[idx].load()).end(i).sink(arg=KernelInfo(opts_to_apply=()))
    src = Tensor([2, 1<<28], dtype=dtypes.int).realize()
    self.assertEqual(Tensor.empty_like(src).custom_kernel(src, fxn=kernel)[0].tolist(), [9, 0])

  def test_nested_loop_end(self):
    from tinygrad.renderer.x86 import X86Ops, RAX
    # the branch of the outer loop reads the inner one too, only the inner branch jumps back to it
    def kernel(buf:UOp) -> UOp:
      def in_rax(x:UOp): return x.ins(X86Ops.MOV, regs=(UOp.stack(RAX),)).index(0, 0)
      step = in_rax(buf[2].load())
      outer, inner = UOp.loop(0), UOp.loop(1)
      store = buf[0].store(buf.after(inner, outer)[0].load()+step)
      done = store.backedge(inner, (buf.after(inner, outer)[0].load()<4) & (in_rax(buf.after(store)[3].load())<100))
      end = inner.backedge(outer, buf.after(done)[1].load()<0)
      return buf.after(end, done)[4].store(1).sink(arg=KernelInfo(opts_to_apply=()))
    buf = Tensor([0, 0, 2, 99, 0], dtype=dtypes.int).realize()
    self.assertEqual(buf.custom_kernel(fxn=kernel)[0].tolist(), [6, 0, 2, 99, 1])

if __name__ == '__main__':
  unittest.main()
