import subprocess, sys, unittest
from tinygrad import Tensor, Device, dtypes
from tinygrad.helpers import DEV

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

  def test_stack_frame(self):
    def compile_frame(size): Device.default.compiler.compile(f"int f(int i) {{ volatile char x[{size}]; x[i] = 1; return x[i]; }}")
    compile_frame(4096)
    with self.assertRaisesRegex(RuntimeError, "stack frame size"): compile_frame(16384)

@unittest.skipIf(Device.DEFAULT != "DSP" or DEV.interface == "MOCK", "needs a real DSP")
class TestDSPDevice(unittest.TestCase):
  def test_missing_signature(self):
    # the listener opens the signature file from the working directory. without one a kernel fails, it doesn't hang
    code = "import os; from tinygrad import Tensor; os.chdir('/'); Tensor([1]).add(1).realize()"
    ret = subprocess.run([sys.executable, "-c", code], timeout=60, capture_output=True, text=True)
    self.assertRegex(ret.stderr, "Cannot open lib: .*signature")

if __name__ == "__main__":
  unittest.main()
