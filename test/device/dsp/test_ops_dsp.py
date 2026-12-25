import unittest
from tinygrad import Tensor, Device

@unittest.skipUnless(Device.DEFAULT == "DSP", "only tests for DSP")
class TestDSPVector(unittest.TestCase):
  def test_store_compare(self): self.assertEqual((Tensor([0, 1, 2, 3]) < 3).tolist(), [True, True, True, False])

if __name__ == "__main__":
  unittest.main()
