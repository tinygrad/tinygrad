import unittest
from tinygrad.helpers import getenv
import torch
import tinygrad.nn.torch
import numpy as np

@unittest.skipIf(getenv("GPUS",1)<=1, "only single GPU")
class TestTorchBackendMultiGPU(unittest.TestCase):
  def setUp(self):
    self._prev_device = torch.get_default_device()
    torch.set_default_device("tiny")
  def tearDown(self): torch.set_default_device(self._prev_device)

  def test_transfer(self):
    a = torch.Tensor([[1,2],[3,4]]).to("tiny:0")
    b = torch.Tensor([[3,2],[1,0]]).to("tiny:1")
    self.assertNotEqual(a.device, b.device)
    np.testing.assert_array_equal(a.cpu(), a.to("tiny:1").cpu())
    np.testing.assert_array_equal(b.cpu(), b.to("tiny:1").cpu())

  def test_basic_ops(self):
    a = torch.Tensor([[1,2],[3,4]]).to("tiny:0")
    b = torch.Tensor([[3,2],[1,0]]).to("tiny:1")
    c1 = a + b.to("tiny:0")
    c2 = b + a.to("tiny:1")
    np.testing.assert_array_equal(c1.cpu(), torch.full((2,2),4).cpu())
    np.testing.assert_array_equal(c1.cpu(), c2.cpu())

  def test_fallback_devices(self):
    x = torch.tensor([[1., 0.], [2., 3.]], device="tiny:1")
    w, v = torch.linalg.eigh(x)
    torch.testing.assert_close(w.cpu(), torch.linalg.eigh(x.cpu()).eigenvalues)
    for y in (w, v, torch.linalg.det(x), torch.index_put(x, (torch.tensor([0]),), x[1:])):
      self.assertEqual(y.device, x.device)

  def test_factory_devices(self):
    d = torch.device("tiny:1")
    x = torch.zeros(2, 2, device=d)
    for y in (x.view(-1), torch.ones_like(x), torch.arange(4., device=d), torch.linspace(0, 1, 2, device=d),
              torch.eye(2, device=d), torch.rand(2, device=d).relu(), torch.diagonal_scatter(x, torch.ones(2, device=d))):
      self.assertEqual(y.device, d)

  def test_constant_nn_device(self):
    x = torch.ones(2, 1, 3, device="tiny:1", requires_grad=True)
    for y in (torch.nn.functional.pad(x, (1, 1), "circular"), torch.nn.functional.batch_norm(x, None, None, training=True)):
      self.assertEqual(y.device, x.device)
      self.assertEqual(torch.autograd.grad(y.sum(), x)[0].device, x.device)

  def test_conv_bias_grad(self):
    x = torch.ones(1, 1, 1, 1, dtype=torch.float64, device="tiny:1")
    for conv in (torch.nn.functional.conv2d, torch.nn.functional.conv_transpose2d):
      b = torch.zeros(1, dtype=x.dtype, device=x.device, requires_grad=True)
      conv(x, x, b).backward(torch.full_like(x, 1 + 2**-30))
      self.assertEqual(b.grad.item(), 1 + 2**-30)

  def test_slice_backward(self):
    x = torch.arange(4.).to("tiny:1").requires_grad_()
    x[1:3].sum().backward()
    np.testing.assert_array_equal(x.grad.cpu(), [0, 1, 1, 0])

  # TODO: torch.distributed functions

if __name__ == "__main__":
  unittest.main()

