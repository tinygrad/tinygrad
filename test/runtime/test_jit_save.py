import pathlib, tempfile, unittest
import numpy as np
from tinygrad import Tensor, TinyJit, Variable, dtypes
from tinygrad.engine.jit import jit_save, jit_load
from tinygrad.nn.state import safe_save, safe_load
from tinygrad.llm.model import Transformer, TransformerConfig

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
    safe_save({"w": Tensor.arange(1024).cast(dtypes.float32).contiguous()}, w:=str(pathlib.Path(self.dir.name) / "w.safetensors"))
    return safe_load(w)["w"]

  def test_ret_and_variable(self):
    v = Variable("v", 1, 1024)
    f = self._capture(lambda x, n: {"a": [x[:n]*2, None], "b": (x+n,)}, self.x, v.bind(3))
    jit_save({"f": f}, self.fn, metadata={"name": "test"})
    jits, metadata = jit_load(self.fn)
    ret = jits["f"](self.x, v.bind(5))
    self.assertEqual((metadata, ret["a"][0][:5].tolist(), ret["a"][1], ret["b"][0][0].item()), ({"name": "test"}, [2]*5, None, 6))

  def test_shared_state(self):
    state = Tensor.zeros(1024).contiguous().realize()
    write, read = self._capture(lambda x: state.assign(state+x)+0, self.x), self._capture(lambda x: state*x, self.x)
    jit_save({"write": write, "read": read}, self.fn)
    jits, _ = jit_load(self.fn)
    jits["write"](self.x)
    self.assertEqual((jits["read"](self.x)[0].item(), read(self.x)[0].item()), (3, 2))
    jit_save(jits, self.fn2, weights=False)
    self.assertEqual(jit_load(self.fn2)[0]["read"](self.x)[0].item(), 3)

  def test_weights(self):
    w = self._load_weight().to(None).realize()
    f = self._capture(lambda x: x+w, self.x)
    for weights in (True, False):
      jit_save({"f": f}, self.fn, weights=weights)
      self.assertEqual(sum(t.nbytes() for t in safe_load(self.fn).values()), w.nbytes() * (2 if weights else 1))
      np.testing.assert_equal(jit_load(self.fn)[0]["f"](self.x).numpy(), np.arange(1024)+1)

  def test_written_weights(self):
    w = self._load_weight()
    a, b = w.to(None).realize(), w.to(None).realize()
    a.assign(a*2).realize()
    jit_save({"f": self._capture(lambda x: b.assign(b+x)+a, self.x)}, self.fn, weights=False)
    np.testing.assert_equal(jit_load(self.fn)[0]["f"](self.x).numpy(), np.arange(1024)*3+3)

  def test_transformer(self):
    model = Transformer(TransformerConfig(num_blocks=2, dim=64, hidden_dim=128, n_heads=2, n_kv_heads=2, norm_eps=1e-5, vocab_size=100,
                                          head_dim=32, rope_theta=10000.0, rope_dim=32, v_head_dim=32, max_context=32))
    model.warmup()
    expected = [tok for tok,_ in zip(model.generate([5, 6, 7, 8]), range(8))]
    model.save(self.fn, {"general.name": "test"})
    loaded, kv = Transformer.load(self.fn)
    self.assertEqual((loaded.config, kv), (model.config, {"general.name": "test"}))
    self.assertEqual([tok for tok,_ in zip(loaded.generate([5, 6, 7, 8]), range(8))], expected)

if __name__ == '__main__':
  unittest.main()
