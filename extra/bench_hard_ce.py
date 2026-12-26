"""Run with DEBUG=2 for individual kernel estimates or DEBUG=4 for generated source."""
import gc, time
import numpy as np
from tinygrad import Tensor, TinyJit, Device, dtypes
from tinygrad.helpers import GlobalCounters as counters

def bench(data, labels, mode):
  rows = np.arange(len(labels))
  z = data.astype(np.longdouble)
  z -= z.max(1, keepdims=True)
  e = np.exp(z)
  denom = e.sum(1, keepdims=True)
  ref_grad = e / denom
  e[rows, labels] = 0
  rest = e.sum(1)
  ref_grad[rows, labels] = -rest / denom[:, 0]
  selected = z[rows, labels]
  ref_loss = np.where(selected == 0, np.log1p(rest), np.log(denom[:, 0]) - selected)
  x, y = Tensor(data.copy()).realize(), Tensor(labels.copy()).realize()
  @TinyJit
  def step(x, y):
    if mode == "general": loss = -(x.log_softmax(1) * y.one_hot(data.shape[1])).sum(1)
    elif mode == "hard64": loss = x._hard_label_loss(y, 1, dtypes.float64)
    else: loss = x.cross_entropy(y, reduction="none")
    grad = loss.sum().gradient(x)[0]
    return loss.realize(grad), grad
  gc.collect()
  start_mem = counters.mem_used
  for _ in range(3): loss, grad = step(x, y)
  Device[Device.DEFAULT].synchronize()
  live = counters.mem_used - start_mem
  samples = []
  for _ in range(21):
    counters.reset()
    start = time.perf_counter_ns()
    loss, grad = step(x, y)
    Device[Device.DEFAULT].synchronize()
    samples.append((time.perf_counter_ns()-start)/1e3)
  kernels, traffic = counters.kernel_count, counters.global_mem
  l, g = loss.numpy(), grad.numpy()
  print(data.shape, mode, f"{np.median(samples):.1f} us {kernels} kernels {live} live B {traffic} estimated B",
        f"max abs loss {abs(l-ref_loss).max():.3g} grad {abs(g-ref_grad).max():.3g} tail rel {abs(g[0,0]/ref_grad[0,0]-1):.3g}")

if __name__ == "__main__":
  rng = np.random.default_rng(42)
  for shape in [(64, 128), (128, 4096)]:
    data = rng.normal(size=shape).astype(np.float32)
    labels = rng.integers(shape[1], size=shape[0], dtype=np.int32)
    data[0, 0], labels[0] = 40, 0
    data[1, :2], labels[1] = 10, 1
    for mode in ("general", "hard64", "hard32"): bench(data, labels, mode)
