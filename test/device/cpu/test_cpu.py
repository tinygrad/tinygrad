import unittest, io
from contextlib import redirect_stdout
from tinygrad import Tensor, Device
from tinygrad.helpers import DEV, Target
from tinygrad.dtype import dtypes
from tinygrad.uop.ops import UOp, Ops, KernelInfo
from tinygrad.renderer.nir import LVPRenderer
from tinygrad.renderer.x86 import X86Renderer, X86Ops, RAX, RDI, RCX, vreg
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
  def test_fill_preserves_shift_input(self):
    """
    in plain tensor language:
    target, count = 0x1234, 3
    out[:] = [target, count + 1, target >> count]
    """
    slots = iter(range(-1, -6, -1))
    def c(n:int): return UOp.cconst(n, dtypes.i32)
    def r(cons, dt=dtypes.i32): return vreg(next(slots), dt, cons)
    def custom_shift(out:UOp) -> UOp:
      out_ptr = RDI.ins(X86Ops.MOV, c(0), c(0), c(4), regs=(r((RDI,), dtypes.u64),)).after(out.base)
      target = c(0x1234).ins(X86Ops.MOVi, regs=(r((RCX, RAX)),))
      count = c(3).ins(X86Ops.MOVi, regs=(r((RCX,)),))
      inc = count.ins(X86Ops.ADDi, c(1), regs=(r((RCX,)),))
      shift = target.ins(X86Ops.SHR, count, regs=(r((RCX, RAX)),))
      s1 = out_ptr.ins(X86Ops.MOVm, c(0), c(0), c(4), target, dtype=dtypes.void)
      s2 = out_ptr.ins(X86Ops.MOVm, c(0), c(4), c(4), inc, dtype=dtypes.void)
      s3 = out_ptr.ins(X86Ops.MOVm, c(0), c(8), c(4), shift, dtype=dtypes.void)
      return UOp(Ops.PROGRAM, src=(UOp.group(s1, s2, s3).sink(arg=KernelInfo("custom_shift")),))

    out = Tensor.empty(3, dtype=dtypes.i32, device="CPU").custom_kernel(fxn=custom_shift)[0]
    # Filling the RCX-only shift count must not clobber the input filled earlier for the same instruction.
    self.assertEqual(out.tolist(), [0x1234, 4, 0x1234 >> 3])

if __name__ == '__main__':
  unittest.main()
