import os, struct, unittest
from tinygrad.helpers import getenv
from tinygrad.runtime.support.intel_b70 import B70, PAGE, VRAM_USABLE


@unittest.skipUnless(getenv("B70_TEST"), "set B70_TEST=1 with Intel Arc B70 behind Chestnut ASM2464")
class TestIntelArcB70(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.dev = B70()

  def test_topology_and_32gib_host_rw(self):
    dev = self.dev
    dev.gt_reset()
    dev.gt_init()
    topo = dev.topology()
    self.assertEqual((topo["dss"], topo["eus_per_dss"], topo["threads"]), (32, 8, 2048))
    for off in (0, VRAM_USABLE - PAGE):
      pat = os.urandom(4096)
      dev.vwrite(off, pat)
      self.assertEqual(bytes(dev.vread(off, 4096)), pat)

  @unittest.skipUnless(getenv("B70_KERNEL_DIR", ""), "set B70_KERNEL_DIR to zebin directory")
  def test_zebin_fill2_and_add3(self):
    from tinygrad.runtime.support.intel_b70 import Runtime

    rt, here, N = Runtime(self.dev), getenv("B70_KERNEL_DIR", ""), 4096
    fill2 = rt.load(f"{here}/fill2_bmg.bin", "fill2")
    add3 = rt.load(f"{here}/add3_bmg.bin", "add3")
    out, a = rt.alloc(4 * N), rt.alloc(4 * N)
    rt.write(a, struct.pack(f"<{N}I", *[3 * i for i in range(N)]))
    rt.launch(fill2, (N // 32, 1, 1), (32, 1, 1), [out.va])
    vals = struct.unpack(f"<{N}I", rt.read(out, 4 * N))
    self.assertEqual(vals, tuple(0xC0DE0000 + i for i in range(N)))
    for K, local in ((0x1000, 32), (0x77, 64), (0xABCDE, 128)):
      with self.subTest(K=K, local=local):
        rt.launch(add3, (N // local, 1, 1), (local, 1, 1), [out.va, a.va, K])
        vals = struct.unpack(f"<{N}I", rt.read(out, 4 * N))
        self.assertEqual(vals, tuple(4 * i + K for i in range(N)))


if __name__ == "__main__":
  unittest.main()
