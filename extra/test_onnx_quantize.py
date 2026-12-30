import unittest
import numpy as np
from onnx import checker, helper, numpy_helper, shape_inference, TensorProto
from tinygrad import Tensor, dtypes
from tinygrad.nn.onnx import OnnxRunner
from extra.onnx_quantize import DATA_BITS, Quantized, QuantizedRunner, quantize_weight, requantize

node = helper.make_node
def rand(*shape, seed=0): return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
def quantize(x):
  scale = float(max(np.abs(x).max(), 1e-34) / (2**DATA_BITS-1))
  return Quantized(Tensor(np.round(x / scale).astype(np.int16)), Tensor(scale))

def conv(w, b=None, **kwargs):
  return lambda x: x.conv2d(Tensor(w), Tensor(rand(len(w), seed=2) if b is None else b), **kwargs)

class TestQuantized(unittest.TestCase):
  def check(self, out, want, tol):
    want = want.numpy()
    np.testing.assert_allclose((out.float() if isinstance(out, Quantized) else out).numpy(), want, rtol=0, atol=tol*np.abs(want).max())

  def test_ops(self):
    x, y, w, b, mean = rand(1,32,5,5), rand(1,32,5,5, seed=1), rand(8,32,3,3, seed=1), rand(8, seed=2), rand(2,8,16,16) + 1
    ones, zero_bias = np.ones((1,32,5,5), np.float32), np.zeros(8, np.float32)
    # large weights cancel in the first output, the others keep their bits
    cancel = np.concatenate([np.float32(100 * (-1)**np.arange(32*9)).reshape(1,32,3,3), w[1:]])
    # one channel has zero weights and another has tiny weights
    small = np.concatenate([cancel[:1] / 100, w[:1] * 0, w[:1] * 0 + np.float32(4e-10), w[3:]])
    for i,(tol, f, *xs) in enumerate([
      # blocked, unblocked, depthwise, grouped and 1D convolutions
      (1e-3, conv(rand(40,64,3,3, seed=1), padding=(1,1,1,1)), rand(1,64,6,6)), (1e-3, conv(rand(5,7,3,3, seed=1), stride=2), rand(2,7,9,9)),
      (1e-3, conv(rand(8,1,5,5, seed=1), groups=8, padding=2), rand(1,8,6,6)), (1e-3, conv(rand(4,64,1,1, seed=1), groups=2), rand(1,128,3,3)),
      (1e-3, conv(rand(3,32,2, seed=1)), rand(2,32,5)), (5e-3, conv(cancel, zero_bias), ones), (5e-3, conv(small, zero_bias), ones),
      # vary the input, weight and bias scales independently
      *[(1e-3, conv(w*np.float32(ws), b*np.float32(bs)), x*np.float32(xs)) for xs, ws, bs in
        ((0, 1, 1), (1, 0, 1), (0, 0, 0), (1e-8, 1, 1), (1, 1, 1e9), (1e6, 1e-6, 1e-20))],
      # products and bias have the same sign. 511 inputs are the most without blocks
      *[(5e-3, conv(np.full((2,cin,k,k), sign, np.float32), np.full(2, sign*cin*k*k*0.28, np.float32)), np.ones((1,cin,k,k), np.float32))
        for sign in (1, -1) for cin, k in ((1, 3), (3, 7), (64, 3), (224, 1), (511, 1))],
      *[(1e-3, lambda x: x.gelu("tanh"), x*np.float32(s)) for s in (0.01, 1, 4, 1e6)],
      *[(2e-4, lambda x, y: x + y, x, y*np.float32(s)) for s in (1, 1e-3, 1e6)],
      *[(1e-3, lambda x, a=a: x.mean(*a), mean) for a in (((2, 3), True), ((-1,), False), (None, False))]]):
      with self.subTest(i=i): self.check(f(*map(quantize, xs)), f(*map(Tensor, xs)), tol)

  def test_gemm(self):
    x = rand(3,32)
    for transB in (0, 1):
      w = Tensor(rand(4,32) if transB else rand(32,4))
      self.check(quantize(x).gemm(w, transB=transB), Tensor(x) @ (w.T if transB else w), 1e-3)

  def test_zero_weight(self):
    for w in ([0., 0.], [0., 1.]):
      _, scale, extra_bits = quantize_weight(Tensor(w).reshape(2, 1, 1))
      self.assertTrue(np.isfinite((extra_bits.exp2() / scale).numpy()).all())

  def test_zero_data(self):
    # repeated operations on zeros can drive the scale down to its lower bound
    zero, w = Quantized(Tensor.zeros(1,1,1,1, dtype=dtypes.int16), Tensor(1.0)), np.zeros((1,1,1,1), np.float32)
    small = conv(w, np.zeros(1, np.float32))(conv(w, np.zeros(1, np.float32))(zero))
    self.check(conv(w, np.float32([2**28]))(small), Tensor([[[[2.0**28]]]]), 1e-3)
    for _ in range(6): small = small + small
    self.assertGreater(small.scale.item(), 0)
    self.check(small + quantize(np.ones((1,1,1,1), np.float32)), Tensor.ones(1,1,1,1), 1e-3)

  def test_requantize(self):
    # rounding costs at most half a step, even when the largest value rounds up to 2**DATA_BITS
    for top in (0, 5, 2**14-1, 2**14, 2**14+1, 2**15-1, 2**20-1, 2**30+2**29):
      acc = np.linspace(-top, top, 24).astype(np.int32).reshape(1, 4, 6)
      out = requantize(Tensor(acc), Tensor(1.0))
      data, scale = out.data.numpy().astype(np.int64), int(out.scale.item())
      with self.subTest(top=top):
        self.assertLessEqual(np.abs(data*scale - acc).max(), scale//2)
        self.assertTrue(scale == 1 or 2**(DATA_BITS-1) <= np.abs(data).max() <= 2**DATA_BITS)

  def test_gelu(self):
    data = Tensor(np.arange(-2**DATA_BITS, 2**DATA_BITS+1, dtype=np.int16))
    x = Quantized(data, Tensor(4.0 / 2**DATA_BITS))
    self.check(x.gelu("tanh"), x.float().gelu("tanh"), 1.5e-4)
    x = quantize(np.linspace(-9, 9, 64, dtype=np.float32))
    self.assertIsNone(x.gelu("none"))
    np.testing.assert_equal(x.gelu("tanh").data.numpy()[[*range(16), *range(48, 64)]], np.append(np.zeros(16), x.data.numpy()[48:]))

  def check_model(self, nodes, inputs, init, tol=1e-3, dtype=TensorProto.FLOAT, quantized=("f",)):
    ins = [helper.make_tensor_value_info(k, helper.np_dtype_to_tensor_dtype(v.dtype), v.shape) for k,v in inputs.items()]
    name = nodes[-1].output[0]
    outs = [helper.make_tensor_value_info(name, dtype, None)]
    graph = helper.make_graph(nodes, "g", ins, outs, [numpy_helper.from_array(v, k) for k,v in init.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model = shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
    checker.check_model(model)
    runner = QuantizedRunner(data:=Tensor(model.SerializeToString()))
    args = {k:Tensor(v) for k,v in inputs.items()}
    self.check(runner(args)[name], OnnxRunner(data)(args)[name].float(), tol)
    self.assertEqual({k for k,v in runner.graph_values.items() if isinstance(v, Quantized)}, set(quantized))

  def test_runner_image(self):
    img = np.random.default_rng(0).integers(0, 256, (1, 8*8*4), dtype=np.uint8)
    init = {"d":np.float16(-255), "s":np.array([1,8,8,4]), "s2":np.array([1,8]), "w":rand(8,4,3,3).astype(np.float16),
            "b":rand(8, seed=1).astype(np.float16), "ax":np.array([2,3]), "w2":rand(8,8,1,1, seed=2).astype(np.float16),
            "w3":rand(8,3, seed=3).astype(np.float16), "b3":rand(3, seed=4).astype(np.float16)}
    self.check_model([
      node("Cast", ["x"], ["f"], to=TensorProto.FLOAT16), node("Div", ["f", "d"], ["n"]), node("Reshape", ["n", "s"], ["r"]),
      node("Transpose", ["r"], ["t"], perm=[0,3,1,2]), node("Conv", ["t", "w", "b"], ["c"], pads=[1,1,1,1]),
      node("Gelu", ["c"], ["g"], approximate="tanh"), node("Conv", ["g", "w2"], ["c2"]), node("Add", ["c2", "c"], ["a"]),
      node("Relu", ["a"], ["l"]), node("ReduceMean", ["l", "ax"], ["m"]), node("Reshape", ["m", "s2"], ["v"]),
      node("Gemm", ["v", "w3", "b3"], ["out"])], {"x":img}, init, 2e-3, TensorProto.FLOAT16,
      quantized=("f", "n", "r", "t", "c", "g", "c2", "a", "l", "m", "v", "out"))

  def test_runner_float_fallback(self):
    # only the Cast is quantized, and it is the second argument of Div and Mul
    x, init = np.arange(8, dtype=np.uint8).reshape(2, 4), {"w":rand(4,4), "b":rand(2,4, seed=1), "w2":rand(2,4, seed=2)}
    self.check_model([
      node("Cast", ["x"], ["f"], to=TensorProto.FLOAT), node("Gemm", ["f", "w", "b"], ["g"]), node("Gemm", ["f", "w"], ["h"], alpha=0.5),
      node("Gemm", ["f", "w2"], ["t"], transA=1), node("Gelu", ["f"], ["e"]), node("Add", ["f", "w2"], ["a"]), node("Div", ["a", "f"], ["i"]),
      node("Exp", ["i"], ["i2"]), node("Mul", ["g", "f"], ["m"]),
      node("Concat", ["g", "f", "h", "e", "a", "i2", "m", "t"], ["out"], axis=0)], {"x":x+1}, init)

  def test_runner_large_sum(self):
    # 513 weights in one sum have too few bits, and a sum of 2**18 values doesn't fit in int32
    cast = node("Cast", ["x"], ["f"], to=TensorProto.FLOAT)
    self.check_model([cast, node("Gemm", ["f", "w"], ["out"])], {"x":np.ones((1,513), np.uint8)}, {"w":np.ones((513,1), np.float32)})
    self.check_model([cast, node("ReduceMean", ["f"], ["out"])], {"x":np.full(2**18, 255, np.uint8)}, {})

if __name__ == "__main__":
  unittest.main()
