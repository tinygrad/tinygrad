"""Runs a float ONNX model in int16, for devices without fast floats.

The quantization is dynamic, nothing is calibrated: a tensor is int16 data times one float scale, and every op picks the scale of
its output from the largest element of that output. The file has three parts: the memory layout, which is only for speed, the
quantized tensor with its ops, and the runner that uses it for ONNX ops. To add an op, add a method to Quantized and its name to the runner."""
from __future__ import annotations
import math
from tinygrad import Tensor, dtypes
from tinygrad.helpers import argsort, prod, resolve_pool_pads, round_up
from tinygrad.nn.onnx import OnnxDataType, OnnxRunner

# ***** memory layout, changes the speed and never a value *****

LANES = 32 # int32 elements in a vector register of the DSP, int16 has twice as many

def stored_as(x:Tensor, *order:int) -> Tensor: return x.permute(order).contiguous().permute(argsort(order))
def nhwc(x:Tensor) -> tuple[int, ...]: return (*range(x.ndim)[:1], *range(2, x.ndim), *range(x.ndim)[1:2])
def channels_last(x:Tensor) -> Tensor: return stored_as(x, *nhwc(x))

# the max of each lane first, elements that are next to each other in memory fill a vector
def abs_max(x:Tensor) -> Tensor: return x.maximum(-x).permute(nhwc(x)).reshape(-1, math.gcd(x.numel(), LANES)).max(0).max()

def pad_vectors(x:Tensor, pads:list[int]) -> Tensor:
  x = channels_last(x)
  if not any(pads): return x
  # pad whole vectors and cut off the rest, an edge inside of a vector would load its elements one by one
  wide = [round_up(p, 2*LANES // math.gcd(x.shape[1], 2*LANES)) for p in pads]
  return channels_last(x.pad(wide)).pad([p-q for p,q in zip(pads, wide)])

# weight is (outputs, blocks, inputs of a block, *kernel), a sum reads all blocks for one vector of outputs and then the next
def pack_weight(w:Tensor, lanes:int) -> Tensor:
  v = w.reshape(-1, lanes, *w.shape[1:])
  return stored_as(v, 0, 2, *range(4, v.ndim), 3, 1).reshape(w.shape)

# ***** quantized tensor *****

# data is at most 2**DATA_BITS, so the weights of an int32 sum can add up to 2**WEIGHT_BITS
DATA_BITS, WEIGHT_BITS = 14, 17
# input channels in one int32 sum. with fewer the weights get more bits, and the sums are shifted before they are added.
# on photos the driver monitoring model is off by up to .07 with blocks of 16, and by up to .3 with one sum for all inputs
BLOCK = 16
# scales of zeros, positive so that they can be divided by
MIN_WEIGHT_SCALE, MIN_SCALE = 2.0**-40, 2.0**-100

def bit_length(x:Tensor) -> Tensor: return (x.bitcast(dtypes.int32) >> 23) - 126 # 2**(ret-1) <= x < 2**ret for a positive float32

def quantize_uint8(x:Tensor) -> Quantized: return Quantized(x.cast(dtypes.int16) * 2**(DATA_BITS-8), Tensor(1 / 2**(DATA_BITS-8)))

# int32 acc * scale as int16, shifted so that the largest element fits. acc is at most 2**30 + 2**29, or rounding doesn't fit
def requantize(acc:Tensor, scale:Tensor) -> Quantized:
  acc = channels_last(acc)
  shift = bit_length(abs_max(acc).contiguous() / 2**DATA_BITS).maximum(0).contiguous()
  data = (acc + ((shift.const_like(1) << shift) >> 1)) >> shift
  return Quantized(data.cast(dtypes.int16), (scale * shift.exp2()).contiguous())

# float weight of (outputs, blocks, weights of a sum) as int16 * scale / 2**extra_bits, with extra_bits for each output
def quantize_weight(w:Tensor) -> tuple[Tensor, Tensor, Tensor]:
  # the smallest scale of each output with which every sum and every weight fits, rounding can add 1 for each weight
  sum_scale, max_scale = w.abs().sum(2) / (2**WEIGHT_BITS - w.shape[2]), w.abs().max(2) / (2**15-1)
  scales = sum_scale.maximum(max_scale).max(1).maximum(MIN_WEIGHT_SCALE)
  extra_bits = (bit_length(scales.max() / scales) - 1).contiguous()
  data = (w * (extra_bits.exp2() / scales.max()).reshape(-1, 1, 1)).round().cast(dtypes.int16)
  return data.contiguous(), scales.max().contiguous(), extra_bits

# sum of int32 acc (batch, blocks, outputs, *spatial) over the blocks, plus the bias
def sum_blocks(acc:Tensor, scale:Tensor, extra_bits:Tensor, bias:Tensor) -> Quantized:
  # shift so that the sum is below 2**30 and the bias at most 2**29
  shift = bit_length(bias.abs().max().contiguous() / 2**29 / scale).maximum(acc.shape[1].bit_length() + 1).contiguous()
  bias = (bias * (1 / scale / shift.exp2()).contiguous()).int()
  shifts, bias = [y.contiguous().reshape(-1, *[1]*(acc.ndim-3)) for y in ((extra_bits + shift).minimum(31), bias)]
  return requantize((acc >> shifts).sum(1) + bias, (scale * shift.exp2()).contiguous())

class Quantized:
  """The float tensor data * scale, int16 times a positive scalar. Methods have the name and arguments of Tensor's, so the ops in
  onnx.py can call them. They return None for arguments that need floats."""
  def __init__(self, data:Tensor, scale:Tensor): self.data, self.scale = data, scale
  shape, ndim, dtype = property(lambda self: self.data.shape), property(lambda self: self.data.ndim), dtypes.float
  def float(self) -> Tensor: return self.data.float() * self.scale
  def reshape(self, *args) -> Quantized: return Quantized(self.data.reshape(*args), self.scale)
  def permute(self, order) -> Quantized: return Quantized(self.data.permute(order), self.scale)
  def relu(self) -> Quantized: return Quantized(self.data.maximum(0), self.scale)
  def div(self, x:Tensor|Quantized, rounding_mode=None) -> Quantized|None:
    if x.shape != (): return None
    return Quantized(self.data * x.float().sign().cast(dtypes.int16), self.scale / x.float().abs())

  def conv2d(self, weight:Tensor|Quantized, bias:Tensor|Quantized|None=None, groups=1, stride=1, dilation=1, padding=0) -> Quantized|None:
    cout, cin, *kernel = weight.shape
    blocks = cin // BLOCK if groups == 1 and cin % BLOCK == 0 else 1
    if prod(weight.shape[1:]) // blocks > 2**(WEIGHT_BITS-8): return None # less than 8 bits for each weight
    w, w_scale, extra_bits = quantize_weight(weight.float().reshape(cout, blocks, -1))
    w = pack_weight(w.reshape(cout, blocks, cin//blocks, *kernel), math.gcd(cout, LANES) if groups == 1 else cout)
    x = pad_vectors(self.data, resolve_pool_pads(padding, self.ndim-2))
    # each block is a group of the conv, with its own int32 sum
    acc = x.int().conv2d(w.transpose(0, 1).flatten(0, 1).int(), groups=groups*blocks, stride=stride, dilation=dilation)
    bias = (Tensor.zeros(1) if bias is None else bias.float()).contiguous()
    return sum_blocks(acc.unflatten(1, (blocks, cout)), (self.scale * w_scale).maximum(MIN_SCALE), extra_bits, bias)

  # the arguments of the ONNX op, Tensor has no gemm
  def gemm(self, weight:Tensor|Quantized, bias:Tensor|Quantized|None=None, alpha=1.0, beta=1.0, transA=0, transB=0, broadcast=0) -> Quantized|None:
    if (alpha, beta, transA) != (1, 1, 0) or (bias is not None and bias.ndim > 1): return None
    ret = self.reshape(*self.shape, 1).conv2d(weight.float().transpose(transB, 1).unsqueeze(-1), bias)
    return None if ret is None else ret.reshape(self.shape[0], -1)

  def __add__(self, x:Tensor|Quantized) -> Quantized|None:
    if not isinstance(x, Quantized): return None
    scale = (self.scale.maximum(x.scale) / 2**DATA_BITS).maximum(MIN_SCALE).contiguous()
    a, b = [y.data.int() * (y.scale / scale).round().int().contiguous() for y in (self, x)]
    return requantize(a + b, scale)

  def mean(self, axis=None, keepdim=False) -> Quantized|None:
    acc = self.data.int().sum(axis, keepdim=keepdim)
    if (n := self.data.numel() // acc.numel()) > 2**(30-DATA_BITS): return None # the sum doesn't fit in int32
    return requantize(acc, self.scale / n)

  def gelu(self, approximate:str) -> Quantized|None:
    if approximate != "tanh": return None
    # gelu(x) = relu(x) - abs(x)*tail(abs(x)). tail is a polynomial of u = abs(x)/2 - 1 up to abs(x) = 4, and 0 after that
    mag, top = self.data.maximum(-self.data).int(), (4 / self.scale).clip(1, 2**30).int().contiguous()
    u = (((mag.minimum(top) * ((2**30 - 2**14) / top).int().contiguous()) >> 14) - 2**15).cast(dtypes.int16)
    # u is scaled by 2**15 and the coefficient of u**k by 2**(13+k), a product is shifted by 16. the constant is scaled by 2**29
    acc = Tensor(-21488, dtype=dtypes.int16)
    for c in (18552, 6265, -13852, 7217, -1787): acc = ((acc.int() * u.int()) >> 16).cast(dtypes.int16) + c
    tail = ((acc.int() * u.int() + 12138894) >> 14).maximum(0)
    return Quantized(((self.data.maximum(0).int() * 2**15 - mag * tail + 2**14) >> 15).cast(dtypes.int16), self.scale)

# ***** ONNX runner *****

class QuantizedRunner(OnnxRunner):
  """Quantizes a uint8 input where it is cast to float. All ops after that are quantized too, until one that isn't in the lists."""
  # ops of onnx.py that only call a method that Quantized has too
  SAME_OPS = ("Add", "Conv", "Div", "Gelu", "ReduceMean", "Reshape", "Transpose")
  # ops that need their own, called with the arguments of the ONNX op
  OWN_OPS = {"Relu":Quantized.relu, "Gemm":Quantized.gemm}

  def __call__(self, *args, **kwargs):
    return {k:v.float() if isinstance(v, Quantized) else v for k,v in super().__call__(*args, **kwargs).items()}

  def _select_op(self, op, required_opset):
    float_op = super()._select_op(op, required_opset)
    quantized_op = float_op if op in self.SAME_OPS else self.OWN_OPS.get(op)
    def run(*args, **kwargs):
      if op == "Cast" and args[0].dtype == dtypes.uint8 and dtypes.is_float(OnnxDataType(kwargs["to"]).to_dtype()): return quantize_uint8(args[0])
      if quantized_op and isinstance(args[0], Quantized) and (ret:=quantized_op(*args, **kwargs)) is not None: return ret
      return float_op(*[x.float() if isinstance(x, Quantized) else x for x in args], **kwargs)
    return run
