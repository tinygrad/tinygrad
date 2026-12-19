import array, ctypes, unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Tensor, Device, dtypes
from tinygrad.helpers import DEV, Context
from tinygrad.runtime.autogen import mesa
from tinygrad.uop.ops import UOp, Ops, AxisType, KernelInfo

@unittest.skipUnless(Device.DEFAULT == "QCOM", "QCOM only")
class TestQCOMEmu(unittest.TestCase):
  def test_mod_const(self):
    a = np.array([-4, 7, -7, -9, 2**20 + 1], np.int32)
    np.testing.assert_equal((Tensor(a) % 3).numpy(), a % 3)

  def test_half_const(self):
    np.testing.assert_equal((Tensor([1.5, 2.5, 1.0], dtype=dtypes.half) - 1.0).numpy(), np.array([0.5, 1.5, 0.0], np.float16))

  def test_u8_lerp(self):
    a = np.random.default_rng(0).integers(0, 32, (1, 1, 8, 8)).astype(np.uint8)
    ref = Tensor(a, device="CPU").interpolate((4, 4), mode="linear").numpy()
    np.testing.assert_equal(Tensor(a).interpolate((4, 4), mode="linear").numpy(), ref)

  @unittest.skipUnless(DEV.renderer == "IR3", "CL emulates half in float")
  def test_mad(self): # not fused, denormal products flush
    for dt, eps in ((np.float32, 2**-12), (np.float16, 2**-6)):
      a, c = np.array([1 + eps, 1 + 2 * eps, 1 + 3 * eps, 1.5], dt), np.array([-1, -1, -1, -2.25], dt)
      np.testing.assert_equal((Tensor(a) * Tensor(a) + Tensor(c)).numpy(), a * a + c)
    for dt, a, c, bits in ((np.float32, 2.0**-65, 2.0**-126, [0x800000, 0x80800000]), (np.float16, 2.0**-8, 2.0**-14, [0x400, 0x8400])):
      out = (Tensor(np.array([a, a], dt)) * Tensor(np.array([a, a], dt)) + Tensor(np.array([c, -c], dt))).numpy()
      self.assertEqual(out.view(f"u{out.itemsize}").tolist(), bits)

  @unittest.skipUnless(DEV.renderer == "IR3", "CL emulates half in float")
  def test_dst_conv(self):
    a = Tensor(np.array([1 + 2**-11 + 2**-13, 1e5, 2**-15 + 2**-17], np.float32))
    out = (a * Tensor(np.ones(3, np.float32))).half().numpy()
    self.assertEqual(out.view(np.uint16).tolist(), [0x3c00, 0x7bff, 0x0])

  @unittest.skipUnless(DEV.renderer == "IR3", "CL rounds to nearest even")
  def test_cov(self):
    np.testing.assert_equal(Tensor([2**24 + 3, -(2**24 + 3), 2**31 - 1], dtype=dtypes.int32).cast(dtypes.float32).numpy(),
                            np.array([2**24 + 2, -(2**24 + 2), 2**31 - 2**7], np.float32))
    np.testing.assert_equal(Tensor([1 + 2**-11 + 2**-13, 1e5, -1e30, 2**-20], dtype=dtypes.float32).cast(dtypes.half).numpy(),
                            np.array([1, 65504, -65504, 0], np.float16))

  def test_denormals(self):
    np.testing.assert_equal((Tensor(np.array([1e-45, -1e-39, 1.0], np.float32)) * 1.5).numpy(), np.array([0, -0.0, 1.5], np.float32))
    np.testing.assert_equal(Tensor(np.array([1e-40], np.float32)).log2().numpy(), np.array([-np.inf], np.float32))
    np.testing.assert_equal((Tensor(np.array([1e-3, 2**-12], np.float16)) ** 2).numpy(), np.array([0, 0], np.float16))

  def test_nan(self):
    for dt, bits in ((np.float32, 0x7fc00000), (np.float16, 0x7e00)):
      out = (Tensor(np.array([1.0], dt)) - Tensor(np.array([np.nan], dt))).numpy()
      self.assertEqual(int(out.view(f"u{out.itemsize}")[0]), bits)

  def test_minmax_nan(self):
    a, b = Tensor(np.array([np.nan, 1, -0.0, 0.0], np.float32)), Tensor(np.array([1, np.nan, 0.0, -0.0], np.float32))
    self.assertEqual(a.maximum(b).numpy().view(np.uint32).tolist(), [0x3f800000, 0x3f800000, 0, 0])
    self.assertEqual(a.minimum(b).numpy().view(np.uint32).tolist(), [0x3f800000, 0x3f800000, 0x80000000, 0x80000000])

  @unittest.skipUnless(DEV.renderer == "IR3", "CL emulates half in float")
  def test_half_rcp(self):
    out = Tensor(np.array([894.0, 17.52, 2418.0], np.float16)).reciprocal().numpy()
    np.testing.assert_equal(out.view(np.uint16), np.array([0x1494, 0x2b4e, 0x0ec6], np.uint16))

  def test_17_images(self):
    xs = [np.random.default_rng(i).random((4, 64)).astype(np.float32) for i in range(17)]
    with Context(IMAGE=1): out = sum([Tensor(x) for x in xs[1:]], Tensor(xs[0])).numpy()
    np.testing.assert_allclose(out, sum(xs), rtol=1e-6)

  def test_bar_in_loop(self):
    a = Tensor.arange(64 * 8).reshape(64, 8).float().contiguous().realize()
    def kernel(C:UOp, A:UOp) -> UOp:
      i, j = UOp.range(64, 0, AxisType.LOOP), UOp.range(8, 1, AxisType.LOCAL)
      return C[i].store(A[i, j].reduce(j, arg=Ops.ADD)).end(i).sink(arg=KernelInfo(opts_to_apply=()))
    np.testing.assert_equal(Tensor.custom_kernel(Tensor.empty(64), a, fxn=kernel)[0].numpy(), a.sum(1).numpy())

  @unittest.skipUnless(DEV.interface.startswith("MOCK"), "MOCK only")
  def test_predf_first(self): # a zeroed register file would hide a skipped mov
    from test.mockgpu.qcom import emu
    a = np.arange(1, 26, dtype=np.float32).reshape(5, 5)
    with patch.object(emu, "REG_INIT", 0x77777777), Context(IMAGE=1): np.testing.assert_equal(Tensor(a).triu(1).numpy(), np.triu(a, 1))

  @unittest.skipUnless(DEV.interface.startswith("MOCK"), "MOCK only")
  def test_mergedregs(self):
    from test.mockgpu.qcom import emu
    def mov(dst:int, src:int, t:int, imm:bool=True) -> int: return 1 << 61 | (0b10 if imm else 0) << 53 | t << 50 | t << 46 | dst << 32 | src
    def swz(d0:int, d1:int, s0:int, s1:int, t:int) -> int: return 1 << 61 | 0b10 << 57 | t << 50 | t << 46 | d0 << 32 | d1 << 16 | s1 << 8 | s0
    def stg(val:int, off:int) -> int: return 6 << 61 | 3 << 54 | mesa.TYPE_U32 << 49 | 4 << 41 | 1 << 40 | off << 32 | 1 << 24 | 1 << 23 | val << 1
    out = (ctypes.c_uint32 * 2)()
    insts = [mov(4, ctypes.addressof(out) & 0xffffffff, mesa.TYPE_U32), mov(5, ctypes.addressof(out) >> 32, mesa.TYPE_U32),
             mov(0, 0x11223344, mesa.TYPE_U32), mov(0, 0xaaaa, mesa.TYPE_U16), mov(1, 0xbbbb, mesa.TYPE_U16), swz(0, 1, 1, 0, mesa.TYPE_U16),
             mov(2, 1, mesa.TYPE_U16, imm=False), stg(0, 0), stg(1, 4), mesa.OPC_END << 55]
    for merged, want in ((False, [0x11223344, 0]), (True, [0xaaaabbbb, 0xaaaa])):
      emu.run(emu.Dispatch(b"".join(i.to_bytes(8, "little") for i in insts), (1, 1, 1), (1, 1, 1), merged=merged),
              array.array("I", bytes(4 * emu.NCONSTS)), [], [])
      self.assertEqual(list(out), want)

  @unittest.skipUnless(DEV.interface.startswith("MOCK"), "MOCK only")
  def test_error_in_one_lane(self): # lane 0 stores out of bounds, lane 1 doesn't and must not clear the error
    from test.mockgpu.qcom import emu
    def stl(val:int, addr:int, off:int) -> int:
      return 6 << 61 | (mesa.OPC_STL & 0x1F) << 54 | mesa.TYPE_U32 << 49 | addr << 41 | 1 << 40 | (off & 0xFF) << 32 | 1 << 24 | \
             (off >> 8 & 0x1F) << 9 | val << 1
    code = b"".join(i.to_bytes(8, "little") for i in (stl(1, 0, -1), mesa.OPC_END << 55)) # stl [r0.x - 1], r0.y
    with self.assertRaisesRegex(RuntimeError, "out of bounds local access"):
      emu.run(emu.Dispatch(code, (2, 1, 1), (1, 1, 1), localid_reg=0, lmem_size=1024), array.array("I", bytes(4 * emu.NCONSTS)), [], [])

  @unittest.skipUnless(DEV.interface.startswith("MOCK"), "MOCK only")
  def test_unsupported(self):
    from tinygrad.codegen.compile import lower_and_compile, compile_linear
    from test.mockgpu.qcom.qcomdriver import EmulatorError
    linear, externs = ((Tensor.empty(4) + 1).contiguous() * 2).linear_with_externs()
    linear = lower_and_compile(linear)
    binary = next(u for u in linear.toposort(enter_calls=True) if u.op is Ops.BINARY)
    lib = binary.arg.replace((mesa.OPC_END << 55).to_bytes(8, "little"), (mesa.OPC_KILL << 55).to_bytes(8, "little"), 1)
    with self.assertRaisesRegex(EmulatorError, "OPC_KILL is not emulated"):
      Tensor.run(compile_linear(linear.substitute({binary: binary.replace(arg=lib)}, enter_calls=True)), externs)
      Device[Device.DEFAULT].synchronize()
    np.testing.assert_equal((Tensor([1., 2.]) + 1).numpy(), [2., 3.])

if __name__ == "__main__":
  unittest.main()
