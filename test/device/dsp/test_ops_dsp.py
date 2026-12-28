import os, struct, subprocess, sys, unittest
import numpy as np
from tinygrad import Tensor, Device, TinyJit, dtypes
from tinygrad.device import Buffer
from tinygrad.helpers import DEV
from tinygrad.uop.ops import Ops, UOp, KernelInfo
from tinygrad.runtime.ops_dsp import DSPCompiler, map_src

@unittest.skipUnless(Device.DEFAULT == "DSP", "only tests for DSP")
class TestDSPVector(unittest.TestCase):
  def test_store_compare(self):
    self.assertEqual((Tensor([0, 1, 2, 3]) < 3).tolist(), [True, True, True, False])

  def test_load_unaligned(self):
    # the kernel loads vectors of 128 that start at element 1
    x = [i % 101 for i in range(1152)]
    self.assertEqual((Tensor(x, dtype=dtypes.uint8).realize()[1:1025] + 1).tolist(), [v + 1 for v in x[1:1025]])

@unittest.skipUnless(Device.DEFAULT == "DSP", "only tests for DSP")
class TestDSPCompiler(unittest.TestCase):
  def test_load_code_size(self):
    # each kernel has a bit more code than the last, so the code ends at different places in a page
    for n in range(0, 128, 8):
      def f(x):
        for i in range(n): x = (x ^ i) + 1
        return x
      self.assertEqual(f(Tensor([1, 2, 3, 4]).realize()).tolist(), [f(x) for x in [1, 2, 3, 4]], n)

  def test_int_division(self):
    for dt in dtypes.ints:
      vals = [v for v in (dt.min, -7, -1, 0, 1, 3, 100, dt.max) if v >= dt.min]
      # dt.min // -1 doesn't fit in dt
      pairs = [(a, b) for a in vals for b in vals if b != 0 and (a, b) != (dt.min, -1)]
      a, b = [Tensor(x, dtype=dt).realize() for x in zip(*pairs)]
      self.assertEqual((a // b).tolist(), [x // y for x,y in pairs], dt)
      self.assertEqual((a % b).tolist(), [x % y for x,y in pairs], dt)

  def test_c_kernel(self):
    src = "void f(int* restrict o, int* restrict i) { for (int j = 0; j < 3; j++) o[j] = i[j] + 1; }"
    def kernel(o, i):
      sink = UOp.sink(o, i, arg=KernelInfo("f"))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)))
    self.assertEqual(Tensor.empty(3, dtype=dtypes.int).custom_kernel(Tensor([1, 2, 3]), fxn=kernel)[0].tolist(), [2, 3, 4])

  def test_link_flags_in_cache_key(self):
    lib = (c:=DSPCompiler()).link(objs:=[c.compile("int entry(void) { return 0; }")])
    c.args.append("-s")
    self.assertNotEqual(c.link(objs), lib)

  def test_stack_frame(self):
    def compile_frame(size): Device.default.compiler.compile(f"int f(int i) {{ volatile char x[{size}]; x[i] = 1; return x[i]; }}")
    compile_frame(4096)
    with self.assertRaises(subprocess.CalledProcessError): compile_frame(16384)

@unittest.skipUnless(Device.DEFAULT == "DSP", "only tests for DSP")
class TestDSPMemory(unittest.TestCase):
  def test_freed_memory_is_reused(self): # 4 GB in all, which is more than the DSP can address
    for i in range(64): Buffer("DSP", (64 << 20) + i, preallocate=True)
    self.assertEqual((Tensor([1, 2, 3]) + 1).tolist(), [2, 3, 4])

  def test_two_chunks(self):
    a, b = [Tensor(np.full(41 << 20, i, dtype=np.uint8)).realize() for i in (1, 2)]
    self.assertIsNot(a.uop.base.buffer.meta, b.uop.base.buffer.meta)
    self.assertEqual((a[-4:] + b[-4:]).tolist(), [3] * 4)

  def test_kernel_with_many_buffers(self):
    self.assertEqual(sum(Tensor([i, 2 * i]).realize() for i in range(40)).tolist(), [780, 1560])

  def test_input_changes_between_calls(self): # and the last call still prefetches it
    def kernel(o, i):
      add = o[r:=UOp.range(1 << 13, 0)].store(i[r * 128] + 1).end(r)
      fetch = '__asm__ volatile("l2fetch(%0,%1)" :: "r"({0}), "r"(128ull<<32 | 128<<16 | 8192));'
      return UOp.native(fetch, fmt=True).call(i.after(add).index(0)).sink(arg=KernelInfo(name="prefetch"))
    @TinyJit
    def f(x): return Tensor.empty(1 << 13, dtype=dtypes.uint8).custom_kernel(x, fxn=kernel)[0].realize()
    x = Tensor(np.zeros(1 << 20, dtype=np.uint8)).realize()
    for i in range(20):
      x.uop.base.buffer.as_memoryview(allow_zero_copy=True)[:] = bytes([i]) * (1 << 20)
      np.testing.assert_equal(f(x).numpy(), i + 1)

@unittest.skipIf(Device.DEFAULT != "DSP" or DEV.interface == "MOCK", "needs a real DSP")
class TestDSPDevice(unittest.TestCase):
  def test_missing_signature(self):
    # the listener opens the signature file from the working directory. without one a kernel fails, it doesn't hang
    code = "import os; from tinygrad import Tensor; os.chdir('/'); Tensor([1]).add(1).realize()"
    ret = subprocess.run([sys.executable, "-c", code], timeout=60, capture_output=True, text=True)
    self.assertRegex(ret.stderr, "Cannot open lib: .*signature")

  def test_failed_map(self):
    # a library that fails doesn't run in place of the next kernel
    lib = (c:=Device.default.compiler).link([c.compile(map_src)])
    with open(os.devnull) as f, self.assertRaises(RuntimeError): Device.default.iface.exec_lib(lib, struct.pack("I", 4096), fds=(f.fileno(),))
    self.assertEqual((Tensor([1]) + 1).tolist(), [2])

if __name__ == "__main__":
  unittest.main()
