import unittest
from tinygrad import Tensor, Device, dtypes

@unittest.skipUnless(Device.DEFAULT == "DSP", "only tests for DSP")
class TestDSPVector(unittest.TestCase):
  def test_store_compare(self):
    self.assertEqual((Tensor([0, 1, 2, 3]) < 3).tolist(), [True, True, True, False])

  def test_load_unaligned(self):
    # the kernel loads vectors of 128 that start at element 1
    x = [i % 101 for i in range(1152)]
    self.assertEqual((Tensor(x, dtype=dtypes.uint8).realize()[1:1025] + 1).tolist(), [v + 1 for v in x[1:1025]])

if __name__ == "__main__":
  unittest.main()
