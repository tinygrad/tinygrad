import pathlib, tempfile, unittest
import numpy as np
from test.helpers import needs_devices
from tinygrad import Tensor, TinyJit, Variable, Device, dtypes
from tinygrad.engine.jit import jit_save, jit_load
from tinygrad.nn.state import safe_save, safe_load, safe_load_metadata

class TestJitSave(unittest.TestCase):
  def setUp(self):
    self.dir = tempfile.TemporaryDirectory()
    self.addCleanup(self.dir.cleanup)
    self.fn, self.fn2 = (str(pathlib.Path(self.dir.name) / name) for name in ("jit.safetensors", "jit2.safetensors"))
    self.x = Tensor.ones(1024).contiguous().realize()

  def _capture(self, fxn, *args):
    jit = TinyJit(fxn)
    for _ in range(2): jit(*args)
    return jit

  def _load_weight(self) -> Tensor:
    safe_save({"w": Tensor.arange(1024).cast(dtypes.float32).reshape(32, 32).contiguous()}, w:=str(pathlib.Path(self.dir.name) / "w.safetensors"))
    return safe_load(w)["w"]

  def test_ret_and_variable(self):
    v = Variable("v", 1, 1024)
    f = self._capture(lambda x, n: {"a": [x[:n]*2, None], "b": (x+n,)}, self.x, v.bind(3))
    jit_save({"f": f}, self.fn, metadata={"name": "test"})
    jits, metadata = jit_load(self.fn), safe_load_metadata(self.fn)[2]["__metadata__"]
    ret = jits["f"](self.x, v.bind(5))
    self.assertEqual((metadata["name"], ret["a"][0][:5].tolist(), ret["a"][1], ret["b"][0][0].item()), ("test", [2]*5, None, 6))

  def test_shared_state(self):
    state = Tensor.zeros(1024).contiguous().realize()
    write, read = self._capture(lambda x: state.assign(state+x)+0, self.x), self._capture(lambda x: state*x, self.x)
    jit_save({"write": write, "read": read}, self.fn)
    jits = jit_load(self.fn)
    jits["write"](self.x)
    self.assertEqual((jits["read"](self.x)[0].item(), read(self.x)[0].item()), (3, 2))
    jit_save(jits, self.fn2)
    self.assertEqual(jit_load(self.fn2)["read"](self.x)[0].item(), 3)

  def test_refs(self):
    disk = self._load_weight()
    w = disk.to(None).realize()
    f = self._capture(lambda x: x+w.flatten(), self.x)
    for refs in ({}, {w: disk}):
      jit_save({"f": f}, self.fn, refs=refs)
      self.assertEqual(sum(t.nbytes() for t in safe_load(self.fn).values()), w.nbytes() * (1 if refs else 2))
      np.testing.assert_equal(jit_load(self.fn)["f"](self.x).numpy(), np.arange(1024)+1)

  def test_refs_missing_file(self):
    disk = self._load_weight()
    w = disk.to(None).realize()
    jit_save({"f": self._capture(lambda x: x+w.flatten(), self.x)}, self.fn, refs={w: disk})
    (path:=pathlib.Path(self.dir.name) / "w.safetensors").unlink()
    with self.assertRaises(FileNotFoundError): jit_load(self.fn)
    self.assertFalse(path.exists())

  def test_refs_same_source(self):
    disk = self._load_weight()
    a, b = disk.to(None).realize(), disk.to(None).realize()
    f = self._capture(lambda x: (b.assign(b+x.reshape(32, 32))+a).flatten(), self.x)
    jit_save({"f": f}, self.fn, refs={a: disk, b: disk})
    f = jit_load(self.fn)["f"]
    for i in range(1, 3): np.testing.assert_equal(f(self.x).numpy(), np.arange(1024)*2+i)

  @needs_devices(3)
  def test_multi(self):
    devices = (f"{Device.DEFAULT}:1", f"{Device.DEFAULT}:2")
    state = Tensor.zeros(1024).contiguous().shard(devices, 0).realize()
    jit_save({"f": self._capture(lambda x: state.assign(state+x.shard(devices, 0)).contiguous(), self.x)}, self.fn)
    self.assertEqual(jit_load(self.fn)["f"](self.x).tolist(), [3]*1024)

  @needs_devices(3)
  def test_refs_multi(self):
    devices, disk = (f"{Device.DEFAULT}:1", f"{Device.DEFAULT}:2"), self._load_weight()
    x = Tensor.ones(32, 32).contiguous().shard(devices).realize()
    for axis in (0, 1, None):
      w = disk.shard(devices, axis).realize()
      jit_save({"f": self._capture(lambda x: (x+w).contiguous(), x)}, self.fn, refs={w: disk})
      np.testing.assert_equal(jit_load(self.fn)["f"](x).numpy(), np.arange(1024).reshape(32, 32)+1)

if __name__ == '__main__':
  unittest.main()
