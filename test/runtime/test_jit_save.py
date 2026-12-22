import pathlib, tempfile, unittest
import numpy as np
from test.helpers import needs_devices
from tinygrad import Tensor, TinyJit, Variable, Device, dtypes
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
    f = self._capture(lambda x, n: {"a": [x[:n]*2, None], "b": (x+n, x)}, self.x, v.bind(3))
    f.save(self.fn, metadata={"name": "test"})
    ret, metadata = TinyJit.load(self.fn)(self.x, v.bind(5)), safe_load_metadata(self.fn)[2]["__metadata__"]
    self.assertEqual((metadata["name"], ret["a"][0][:5].tolist(), ret["a"][1], ret["b"][0][0].item()), ("test", [2]*5, None, 6))
    self.assertEqual(ret["b"][1].tolist(), self.x.tolist())

  def test_state(self):
    state = Tensor.zeros(1024).contiguous().realize()
    f = self._capture(lambda x: state.assign(state+x)+0, self.x)
    f.save(self.fn)
    loaded = TinyJit.load(self.fn)
    self.assertEqual((loaded(self.x)[0].item(), f(self.x)[0].item(), state[0].item()), (3, 3, 3))
    loaded.save(self.fn2)
    self.assertEqual((TinyJit.load(self.fn2)(self.x)[0].item(), loaded(self.x)[0].item()), (4, 4))

  def test_refs(self):
    disk = self._load_weight()
    w = disk.to(None).realize()
    f = self._capture(lambda x: x+w.flatten(), self.x)
    for refs in ({}, {w: disk, disk.to(None).realize(): disk}):
      f.save(self.fn, refs=refs)
      self.assertEqual(sum(t.nbytes() for t in safe_load(self.fn).values()), w.nbytes() * (1 if refs else 2))
      np.testing.assert_equal(TinyJit.load(self.fn)(self.x).numpy(), np.arange(1024)+1)

  def test_refs_missing_file(self):
    disk = self._load_weight()
    w = disk.to(None).realize()
    self._capture(lambda x: x+w.flatten(), self.x).save(self.fn, refs={w: disk})
    (path:=pathlib.Path(self.dir.name) / "w.safetensors").unlink()
    with self.assertRaises(FileNotFoundError): TinyJit.load(self.fn)
    self.assertFalse(path.exists())

  def test_refs_same_source(self):
    disk = self._load_weight()
    a, b = disk.to(None).realize(), disk.to(None).realize()
    f = self._capture(lambda x: (b.assign(b+x.reshape(32, 32))+a).flatten(), self.x)
    f.save(self.fn, refs={a: disk, b: disk})
    f = TinyJit.load(self.fn)
    for i in range(1, 3): np.testing.assert_equal(f(self.x).numpy(), np.arange(1024)*2+i)

  @needs_devices(3)
  def test_multi(self):
    devices, disk = (f"{Device.DEFAULT}:1", f"{Device.DEFAULT}:2"), self._load_weight()
    x = Tensor.ones(32, 32).contiguous().shard(devices).realize()
    for axis in (0, 1, None):
      w = disk.shard(devices, axis).realize()
      f = self._capture(lambda x: (x+w).contiguous(), x)
      for refs in ({}, {w: disk}):
        f.save(self.fn, refs=refs)
        np.testing.assert_equal(TinyJit.load(self.fn)(x).numpy(), np.arange(1024).reshape(32, 32)+1)

if __name__ == '__main__':
  unittest.main()
