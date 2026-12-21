import pathlib, tempfile, unittest
import numpy as np
from tinygrad import Tensor, TinyJit, Variable, dtypes
from tinygrad.engine.jit import JitError, jit_save, jit_load
from tinygrad.nn.state import safe_save, safe_load
from tinygrad.llm.model import Transformer, TransformerConfig

class TestJitSave(unittest.TestCase):
  def setUp(self):
    self.dir = tempfile.TemporaryDirectory()
    self.path, self.weights_path = (pathlib.Path(self.dir.name) / name for name in ("jit.safetensors", "weights.safetensors"))
  def tearDown(self): self.dir.cleanup()

  def _load_weight(self, n=1024) -> Tensor:
    safe_save({"w": Tensor.arange(n).cast(dtypes.float32).contiguous()}, str(self.weights_path))
    return safe_load(self.weights_path)["w"].to(None).realize()

  def _capture(self, fxn, *args):
    jit = TinyJit(fxn)
    for _ in range(2): jit(*args)
    return jit

  def test_simple(self):
    add = self._capture(lambda a, b: a.sum()+b+1, Tensor.rand(10, 10).realize(), Tensor.rand(10, 10).realize())
    jit_save({"add": add}, self.path, metadata={"name": "test"})
    del add
    jits, metadata = jit_load(self.path)
    self.assertEqual(metadata, {"name": "test"})
    ones = [Tensor.ones(10, 10).contiguous().realize() for _ in range(2)]
    np.testing.assert_equal(jits["add"](*ones).numpy(), 102)

  def test_nested_ret_and_variable(self):
    x, v = Tensor(list(range(8))).realize(), Variable("v", 1, 8)
    f = self._capture(lambda x, n: {"a": [x[:n]*2, None], "b": (x+n,)}, x, v.bind(3))
    jit_save({"f": f}, self.path)
    ret = jit_load(self.path)[0]["f"](x, v.bind(5))
    self.assertEqual(ret["a"][0][:5].tolist(), [0, 2, 4, 6, 8])
    self.assertIsNone(ret["a"][1])
    self.assertEqual(ret["b"][0].tolist(), list(range(5, 13)))

  def test_shared_state(self):
    state, x = Tensor.zeros(4).contiguous().realize(), Tensor.ones(4).contiguous().realize()
    write, read = self._capture(lambda x: state.assign(state+x)+0, x), self._capture(lambda x: state*x, x)
    jit_save({"write": write, "read": read}, self.path)
    jits, _ = jit_load(self.path)
    jits["write"](x)
    self.assertEqual(jits["read"](x).tolist(), [3]*4)
    self.assertEqual(read(x).tolist(), [2]*4)
    # what the jit wrote is saved, not what was loaded
    jit_save(jits, self.path.with_name("again.safetensors"), weights=False)
    self.assertEqual(jit_load(self.path.with_name("again.safetensors"))[0]["read"](x).tolist(), [3]*4)

  def test_weights_are_refs(self):
    w, x = self._load_weight(), Tensor.ones(1024).contiguous().realize()
    f = self._capture(lambda x: x+w, x)
    jit_save({"f": f}, self.path)
    self.assertGreater(sum(t.nbytes() for t in safe_load(self.path).values()), w.nbytes())
    jit_save({"f": f}, self.path, weights=False)
    # only the output
    self.assertEqual(sum(t.nbytes() for t in safe_load(self.path).values()), w.nbytes())
    np.testing.assert_equal(jit_load(self.path)[0]["f"](x).numpy(), np.arange(1024)+1)
    self.weights_path.unlink()
    with self.assertRaises(FileNotFoundError): jit_load(self.path)

  def test_written_weight_is_not_a_ref(self):
    w, x = self._load_weight(), Tensor.ones(1024).contiguous().realize()
    w.assign(w*2).realize()
    jit_save({"f": self._capture(lambda x: x+w, x)}, self.path, weights=False)
    np.testing.assert_equal(jit_load(self.path)[0]["f"](x).numpy(), np.arange(1024)*2+1)

  def test_weight_written_by_jit_is_not_a_ref(self):
    w, x = self._load_weight(), Tensor.ones(1024).contiguous().realize()
    jit_save({"f": self._capture(lambda x: w.assign(w+x)+0, x)}, self.path, weights=False)
    np.testing.assert_equal(jit_load(self.path)[0]["f"](x).numpy(), np.arange(1024)+3)

  def test_zeros(self):
    cache, x = Tensor.zeros(1024).contiguous().realize(), Tensor.ones(1024).contiguous().realize()
    f = self._capture(lambda x: cache.assign(cache+x).sum(), x)
    jit_save({"f": f}, self.path, zeros=[cache])
    self.assertLess(sum(t.nbytes() for t in safe_load(self.path).values()), cache.nbytes())
    self.assertEqual(jit_load(self.path)[0]["f"](x).item(), 1024)

  def test_uncaptured(self):
    with self.assertRaises(JitError): jit_save({"f": TinyJit(lambda x: x+1)}, self.path)

  def test_transformer(self):
    model = Transformer(TransformerConfig(num_blocks=2, dim=64, hidden_dim=128, n_heads=2, n_kv_heads=2, norm_eps=1e-5, vocab_size=100,
                                          head_dim=32, rope_theta=10000.0, rope_dim=32, v_head_dim=32, max_context=32))
    model.warmup()
    expected = [tok for tok,_ in zip(model.generate([5, 6, 7, 8]), range(8))]
    model.save(self.path, {"general.name": "test"})
    loaded, kv = Transformer.load(self.path)
    self.assertEqual((loaded.config, kv), (model.config, {"general.name": "test"}))
    self.assertEqual([tok for tok,_ in zip(loaded.generate([5, 6, 7, 8]), range(8))], expected)

if __name__ == '__main__':
  unittest.main()
