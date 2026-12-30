import pathlib, tempfile, unittest
import numpy as np
from test.helpers import needs_devices
from tinygrad import Tensor, TinyJit, Variable, Device, dtypes
from tinygrad.engine.jit import JitError, jit_save, jit_load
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

  def test_ret_and_variable(self):
    v = Variable("v", 1, 1024)
    f = self._capture(lambda x, n: {"a": [x[:n]*2, None], "b": (x+n, x)}, self.x, v.bind(3))
    jit_save(f, self.fn, metadata={"name": "test"})
    ret, metadata = jit_load(self.fn)(self.x, v.bind(5)), safe_load_metadata(self.fn)[2]["__metadata__"]
    self.assertEqual((metadata["name"], ret["a"][0][:5].tolist(), ret["a"][1], ret["b"][0][0].item()), ("test", [2]*5, None, 6))
    self.assertEqual(ret["b"][1].tolist(), self.x.tolist())

  def test_state(self):
    state = Tensor.zeros(1024).contiguous().realize()
    f = self._capture(lambda x: state.assign(state+x)+0, self.x)
    jit_save(f, self.fn)
    loaded = jit_load(self.fn)
    self.assertEqual((loaded(self.x)[0].item(), f(self.x)[0].item(), state[0].item()), (3, 3, 3))
    jit_save(loaded, self.fn2)
    self.assertEqual((jit_load(self.fn2)(self.x)[0].item(), loaded(self.x)[0].item()), (4, 4))

  def test_disk(self):
    safe_save({"w": Tensor.arange(1024).contiguous()}, self.fn2)
    w = safe_load(self.fn2)["w"]
    with self.assertRaises(JitError): jit_save(self._capture(lambda x: x+w.to(None), self.x), self.fn)

  def test_refs(self):
    model = {"w": Tensor.arange(1024, dtype="float32").contiguous(), "state": Tensor.zeros(1024).contiguous()}
    safe_save(model, self.fn2)
    Tensor.realize(*model.values())
    w, state = model.values()
    jits = {"step": self._capture(lambda x: state.assign(state+x+w)+0, self.x), "read": self._capture(lambda x: state*2+x, self.x)}
    jit_save(jits, self.fn, refs=model)
    loaded = jit_load(self.fn, refs=safe_load(self.fn2))
    self.assertEqual(loaded["step"](self.x).tolist(), list(range(1, 1025)))
    self.assertEqual(loaded["read"](self.x).tolist(), list(range(3, 2051, 2)))
    with self.assertRaises(KeyError): jit_load(self.fn)

  def test_refs_views(self):
    a = Tensor.zeros(16, dtype=dtypes.float32).contiguous().realize()
    jit_save(self._capture(lambda: a.clone()), self.fn, refs={"a": a})
    raw = Tensor(np.arange(16, dtype=np.float32).view(np.uint8)).realize()
    wb = raw.bitcast(dtypes.float32)
    loaded = jit_load(self.fn, refs={"a": wb})
    self.assertIn(raw.uop.buffer, [u.buffer for u in loaded.captured.src[2].src])
    np.testing.assert_equal(loaded().numpy(), np.arange(16, dtype=np.float32))
    # non-contiguous view ref must not silently double-transpose
    wt = Tensor(np.arange(16, dtype=np.float32).reshape(4, 4)).realize().T
    jit_save(self._capture(lambda: wt.clone()), self.fn, refs={"w": wt})
    with self.assertRaises(RuntimeError): jit_load(self.fn, refs={"w": wt})
    fp8 = Tensor(np.arange(16, 32, dtype=np.uint8)).bitcast(dtypes.fp8e4m3fnuz).realize()
    jit_save(self._capture(lambda: fp8.bitcast(dtypes.uint8).clone()), self.fn)
    np.testing.assert_equal(jit_load(self.fn)().numpy(), np.arange(16, 32, dtype=np.uint8))

  @needs_devices(3)
  def test_multi(self):
    devices = (f"{Device.DEFAULT}:1", f"{Device.DEFAULT}:2")
    x = Tensor.ones(32, 32).contiguous().shard(devices).realize()
    for axis in (0, 1, None):
      w = Tensor.arange(1024).reshape(32, 32).contiguous().shard(devices, axis).realize()
      jit = self._capture(lambda x: (x+w).contiguous(), x)
      for refs in (None, [w]):
        jit_save(jit, self.fn, refs=refs)
        np.testing.assert_equal(jit_load(self.fn, refs=refs)(x).numpy(), np.arange(1024).reshape(32, 32)+1)
    ws = Tensor(np.arange(64, dtype=np.uint8)).reshape(4, 16).shard(devices, 0).contiguous().realize().bitcast(dtypes.float32)
    ws2 = Tensor(np.arange(64, 128, dtype=np.uint8)).reshape(4, 16).shard(devices, 0).contiguous().realize().bitcast(dtypes.float32)
    jit_save(self._capture(lambda: ws.clone()), self.fn, refs={"w": ws})
    with self.assertRaises(KeyError): jit_load(self.fn)
    loaded = jit_load(self.fn, refs={"w": ws2})
    self.assertIn(ws2.uop.storage_base.buffer, [u.buffer for u in loaded.captured.src[2].src])
    np.testing.assert_equal(loaded().numpy(), ws2.numpy())

if __name__ == '__main__':
  unittest.main()
