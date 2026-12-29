import unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Tensor, TinyJit, Device, dtypes, Context
from tinygrad.dtype import AddrSpace, _to_np_dtype
from tinygrad.codegen import to_program
from tinygrad.renderer import TinyELF
from tinygrad.renderer.hexagon import ARGS, SP, H, HexagonRenderer
from test.helpers import run_schedule
from tinygrad.uop.ops import AxisType, KernelInfo, UOp

@unittest.skipUnless(Device.DEFAULT == "DSP" and isinstance(Device["DSP"].renderer, HexagonRenderer), "only tests for the native renderer")
class TestHexagonRenderer(unittest.TestCase):
  def test_right_or_refused(self):
    vals, right = [0, 1, 2, 3, 100], set()
    for src in (dtypes.int, dtypes.float):
      x = Tensor(vals, dtype=src).realize()
      for dt in dtypes.all:
        y, want = x.cast(dt), [int(dt.const(v)) for v in vals]
        # as int, a bool is stored in a byte and that is refused
        for name, t, expected in (("lt", (y < 2.5).int(), [int(v < 2.5) for v in want]), ("eq", y.eq(2).int(), [int(v == 2) for v in want]),
                                  ("xor", y.int() ^ 5, [v ^ 5 for v in want])):
          with self.subTest(src=src, dtype=dt, op=name):
            try: got = t.tolist()
            except RuntimeError as e: self.assertIn("no instruction for", str(e))
            else:
              self.assertEqual(got, expected)
              right.add((src, dt))
    self.assertLessEqual({(dtypes.int, dt) for dt in (dtypes.int, dtypes.uint, dtypes.float, dtypes.bool)} | {(dtypes.float, dtypes.int)}, right)

  def test_unsigned(self):
    x = Tensor([1, 2**31, 2**32-1], dtype=dtypes.uint).realize()
    self.assertEqual((x < 2**31).int().tolist(), [1, 0, 0])
    self.assertEqual((x >> 31).tolist(), [0, 1, 1])

  def test_uint8(self):
    x = Tensor([-1, 128, 256, 511], dtype=dtypes.int).realize().cast(dtypes.uint8)
    self.assertEqual(x.float().tolist(), [255, 128, 0, 255])
    self.assertEqual(x.realize().float().tolist(), [255, 128, 0, 255])

  def test_float_small_int_cast(self):
    x = Tensor([0.0, 1.9, 200.5, 255.0]).realize()
    for dt in (dtypes.uint8, dtypes.uint16):
      self.assertEqual(x.cast(dt).tolist(), [0, 1, 200, 255])
      self.assertEqual(Tensor([0, 200, dt.max], dtype=dt).realize().float().tolist(), [0, 200, dt.max])

  def test_narrow_ints(self):
    for dt in dtypes.int8s + dtypes.int16s:
      npdt = _to_np_dtype(dt)
      a, b = np.array([dt.min, dt.max, 0, 1, 77, 100], npdt), np.array([dt.min, dt.max, 5, dt.max, 3, 100], npdt)
      x, y = Tensor(a).realize(), Tensor(b).realize()
      with np.errstate(over="ignore"):
        for name, got, want in (("add", x+y, a+b), ("sub", x-y, a-b), ("mul", x*y, a*b), ("shl", x<<3, a<<3), ("shr", x>>3, a>>3), ("lt", x<y, a<b),
                                ("max", x.maximum(y), np.maximum(a, b)), ("wide", x.int()*y.int(), a.astype(np.int32)*b), ("float", x.float(), a)):
          with self.subTest(dtype=dt, op=name): np.testing.assert_array_equal(got.numpy(), want.astype(npdt) if name[0] == "s" else want)
        # a value that is not stored in between changes its extension
        for to in dtypes.int8s + dtypes.int16s:
          with self.subTest(dtype=dt, to=to): np.testing.assert_array_equal((x+y).cast(to).int().numpy(), (a+b).astype(_to_np_dtype(to)))
          if to.itemsize == dt.itemsize: np.testing.assert_array_equal((x+y).bitcast(to).int().numpy(), (a+b).view(_to_np_dtype(to)))

  def test_float_division(self):
    rng = np.random.default_rng(0)
    a, b = ((rng.uniform(1, 2, 1000) * 10.0**rng.integers(-15, 15, 1000)).astype(np.float32) for _ in range(2))
    a[:8], b[:8] = [1, -1, 0, np.inf, 5, 0, 3e38, -7], [0, 0, 0, 2, np.inf, -3, 2e-3, 7]
    x, y = Tensor(a).realize(), Tensor(b).realize()
    with np.errstate(all="ignore"): np.testing.assert_array_equal((x/y - y/x).numpy(), a/b - b/a)

  def test_trunc(self):
    a = np.array([0.5, -0.5, 1.5, -2.5, 8388607.5, 8388608, -1e30, np.inf, np.nan], np.float32)
    np.testing.assert_array_equal(Tensor(a).realize().trunc().numpy(), np.trunc(a))

  def test_gated_memory(self):
    def kernel(out:UOp, src:UOp) -> UOp:
      i = UOp.range(6, 0)
      return out[i.valid(src[i]<255)].store(src[(i-1).valid(i>0)]).end(i).sink(arg=KernelInfo(opts_to_apply=()))
    out = Tensor([9]*6, dtype=dtypes.uint8).realize()
    src = Tensor([1, 2, 3, 255, 5, 6], dtype=dtypes.uint8).realize()
    self.assertEqual(out.custom_kernel(src, fxn=kernel)[0].tolist(), [0, 1, 2, 9, 255, 5])

  def test_stack_buffers(self):
    def kernel(out:UOp, src:UOp) -> UOp:
      i, j = UOp.range(4, 0), UOp.range(4, 1)
      buf = UOp.placeholder((4,), dtypes.int, 0, space)
      rev = buf.after(buf[i].store(src[i]).end(i))[3-j]
      return out[j].store(rev).end(j).sink(arg=KernelInfo(opts_to_apply=()))
    src = Tensor([1, 2, 3, 4], dtype=dtypes.int).realize()
    for space in (AddrSpace.LOCAL, AddrSpace.REG):
      self.assertEqual(Tensor.empty_like(src).custom_kernel(src, fxn=kernel)[0].tolist(), [4, 3, 2, 1])

  def test_stack_buffers_same_slot(self):
    def kernel(out:UOp, src:UOp) -> UOp:
      i, j, k = (UOp.range(4, a) for a in range(3))
      a, b = (UOp.placeholder((4,), dtypes.int, 0, space) for space in (AddrSpace.LOCAL, AddrSpace.REG))
      a, b = a.after(a[i].store(src[i]).end(i)), b.after(b[j].store(src[j]*10).end(j))
      return out[k].store(a[k]+b[3-k]).end(k).sink(arg=KernelInfo(opts_to_apply=()))
    src = Tensor([1, 2, 3, 4], dtype=dtypes.int).realize()
    self.assertEqual(Tensor.empty_like(src).custom_kernel(src, fxn=kernel)[0].tolist(), [41, 32, 23, 14])

  def test_constant_remainder(self):
    def kernel(out:UOp) -> UOp:
      i = UOp.range(13, 0)
      return out[i].store(i%7).end(i).sink(arg=KernelInfo(opts_to_apply=()))
    self.assertEqual(Tensor.empty(13, dtype=dtypes.int).custom_kernel(fxn=kernel)[0].tolist(), [i%7 for i in range(13)])

  def check_hvx(self, t, expected, *ops):
    linear, externs = t.linear_with_externs()
    prg = to_program(linear.src[-1].body, Device["DSP"].renderer)
    self.assertLessEqual(set(ops), {u.body.arg.code for u in prg.src[1].src})
    run_schedule(linear, externs)
    np.testing.assert_array_equal(t.numpy(), expected)
    return [u.body.arg.code for u in prg.src[1].src]

  def test_widen_shift(self):
    for dt, unpack in ((np.uint8, H.VUNPACKUB), (np.int8, H.VUNPACKB)):
      for rows, group in ((1,1), (2,2), (4,4), (4,1)):
        a = np.arange(384).astype(dt).reshape(rows, -1, group)
        x = Tensor(a).realize().permute(1,0,2).cast(dtypes.int16)
        self.check_hvx(x<<6, a.transpose(1,0,2).astype(np.int16)<<6, unpack, H.VSHUFF if rows > 1 else H.VASLH)

  def test_hvx_unroll(self):
    a = np.arange(5*128, dtype=np.int16).reshape(5, 128)
    b = a[::-1].copy()
    x, y = Tensor(a).realize(), Tensor(b).realize()
    ops = self.check_hvx((x.int()*y.int()).sum(0), (a.astype(np.int32)*b).sum(0), H.VMPYIE)
    self.assertEqual(ops.count(H.VMPYIE), 10)

  def test_hvx_matvec(self):
    rng = np.random.default_rng(3)
    a, b = (rng.integers(-32768, 32768, shape, dtype=np.int16) for shape in ((16, 1), (16, 64)))
    x, y = Tensor(a).realize(), Tensor(b).realize()
    self.check_hvx((x.int()*y.int()).sum(0), a[:,0].astype(np.int32)@b, H.VMPY)

  @Context(TC_OPT=1, SCACHE=0)
  def test_jit_halfword_view(self):
    a, b = np.arange(17, dtype=np.int16), np.arange(16*64, dtype=np.int16).reshape(16, 64)
    buf, y = Tensor(a).realize().uop.buffer, Tensor(b).realize()
    f = TinyJit(lambda x: (x.int().reshape(16, 1)*y.int()).sum(0).realize())
    def view(offset): return Tensor(UOp.from_buffer(buf.view(32, offset), dtypes.int16))
    f(view(0))
    with patch.object(TinyELF, "from_program", wraps=TinyELF.from_program) as build:
      f(view(0))
    np.testing.assert_array_equal(f(view(2)).numpy(), a[1:].astype(np.int32)@b)
    prg, = [c.args[0] for c in build.call_args_list if c.args[0].arg.target.device == "DSP"]
    ops = [u.body.arg.code for u in prg.src[1].src]
    self.assertIn(H.VMPY, ops)
    self.assertFalse(any(u.body.arg.code is H.LDW and u.src[1] not in (ARGS, SP) for u in prg.src[1].src))
    self.assertIn(H.LDH, ops)

  def test_hvx_mac(self):
    b = np.random.default_rng(119).integers(-2**31, 2**31, (4, 1056), dtype=np.int32)
    for a in (np.array([-32768, 32767, -1, 7], np.int16), np.array([65535, 1, 0, 32768], np.uint16), np.array([65537, -65536, -1, 70000], np.int32)):
      x, y = Tensor(a).realize(), Tensor(b).realize()
      ops = self.check_hvx((x.int().reshape(4, 1)*y).sum(0), a.astype(np.int32)@b, H.VMPYIE)
      if a.dtype == np.int16: self.assertLessEqual(ops.count(H.VMOV), 2)

  def test_hvx_zip(self):
    a = np.arange(2048, dtype=np.uint16).reshape(16, 128) + 32768
    src = Tensor(a.flatten()).realize()
    for first, second, op in ((0, 32, H.VSHUFFH), (32, 0, H.VSHUFFH), (0, 64, H.VSHUFF)):
      def kernel(out:UOp, x:UOp) -> UOp:
        i, j, k = UOp.range(16, 0), UOp.range(32, 1, AxisType.UPCAST), UOp.range(2, 2, AxisType.UPCAST)
        return out[i*64+j*2+k].store(x[i*128+first+k*(second-first)+j]).end(i,j,k).sink(arg=KernelInfo(opts_to_apply=()))
      t = Tensor.empty(1024, dtype=src.dtype).custom_kernel(src, fxn=kernel)[0]
      ops = self.check_hvx(t, np.stack((a[:,first:first+32], a[:,second:second+32]), axis=-1).flatten(), op)
      self.assertEqual(H.VROR in ops, first > second)

  @Context(TC_OPT=1)
  def test_hvx_interleave(self):
    rng = np.random.default_rng(123)
    a = rng.integers(-32768, 32768, (8, 4), dtype=np.int16)
    x = Tensor(a).realize().int()
    for n, op in ((32, H.VSHUFFH), (64, H.VSHUFF)):
      b = rng.integers(-32768, 32768, (4, n), dtype=np.int16)
      y = Tensor(b).realize()
      for t, val in ((y, b), (y.flip(0), b[::-1])):
        ops = self.check_hvx(x @ t.int(), a.astype(np.int32) @ val, H.VMPY, op)
        self.assertNotIn(H.EXTRACT, ops)
      for t, val in ((y[:,::2], b[:,::2]), (y.flip(1), b[:,::-1]), (y[:-1].pad((0,0,0,1)), np.pad(b[:-1], ((0,1),(0,0)))),
                     (y.pad((1,0)), np.pad(b, ((0,0),(1,0)))), (Tensor.full(b.shape, -7, dtype=y.dtype), np.full_like(b, -7)),
                     (Tensor(b.view(np.uint16)).realize(), b.view(np.uint16))):
        np.testing.assert_array_equal((x @ t.int()).numpy(), a.astype(np.int32) @ val)

  @Context(TC_OPT=1)
  def test_hvx_matmul(self):
    rng = np.random.default_rng(5)
    # with two products no loop is left around the core, its result is used directly
    for k in (2, 6):
      for f in (lambda x: x, lambda x: x.T, lambda x: x.astype(np.int16) if isinstance(x, np.ndarray) else x.cast(dtypes.int16)):
        a, b = (rng.integers(0, 64, shape, dtype=np.int16) for shape in ((2, k), (k, 32)))
        self.check_hvx(f(Tensor(a).realize().int() @ Tensor(b).realize().int()), f(a.astype(np.int32) @ b.astype(np.int32)), H.VMPY)

  def test_hvx_lanes(self):
    # a vector that is read lane by lane, and dtypes without vector instructions
    rng = np.random.default_rng(5)
    for dt in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32):
      a, b = (rng.integers(np.iinfo(dt).min, np.iinfo(dt).max, 1024, dtype=dt) for _ in range(2))
      x, y = Tensor(a).realize(), Tensor(b).realize()
      with self.subTest(dt=dt):
        np.testing.assert_array_equal((x<y).where(x, 1).numpy(), np.where(a<b, a, dt(1)))
        np.testing.assert_array_equal((~x).numpy(), ~a)
        np.testing.assert_array_equal((x+y).int().numpy(), (a+b).astype(np.int32))

  def test_hvx_spill(self):
    # more live vectors than registers, half of them from a register pair
    a = np.random.default_rng(3).integers(-32768, 32768, (40, 1024), dtype=np.int16)
    x = Tensor(a).realize()
    rows = [x[i].int() for i in range(40)]
    lo, hi = rows[0], rows[39]
    for r in rows[1:]: lo = lo*3+r
    for r in rows[:-1][::-1]: hi = hi*5+r
    want_lo, want_hi, w = a[0].astype(np.int32), a[39].astype(np.int32), a.astype(np.int32)
    for i in range(1, 40): want_lo = want_lo*3+w[i]
    for i in range(38, -1, -1): want_hi = want_hi*5+w[i]
    self.check_hvx(lo^hi, want_lo^want_hi, H.VSTU, H.VUNPACK)

  def test_hvx_alu(self):
    rng = np.random.default_rng(99)
    for dt in (np.int16, np.uint16, np.int32, np.uint32):
      a, b = (rng.integers(np.iinfo(dt).min, np.iinfo(dt).max, 1024, dtype=dt) for _ in range(2))
      s = rng.integers(0, a.itemsize*8, 1024, dtype=dt)
      x, y, z = (Tensor(v).realize() for v in (a, b, s))
      self.check_hvx((x+y).maximum(x*y)>>z, np.maximum(a+b, a*b)>>s, H.VMUX, H.VADDH if a.itemsize == 2 else H.VADD)
      if dt == np.int32:
        self.check_hvx(x.minimum(y), np.minimum(a, b), H.VMUX)
        self.check_hvx(x.maximum(-x), np.abs(a), H.VMUX)
      if a.itemsize == 2:
        self.check_hvx(((x.int()*y.int())>>11).cast(x.dtype), ((a.astype(np.int32)*b)>>11).astype(dt), H.VPACKE,
                       H.VUNPACK if dt == np.int16 else H.VUNPACKU)

  def test_narrow_store(self):
    # A 64-byte result can straddle two aligned vectors.
    a = np.arange(96, dtype=np.int32)
    def kernel(out:UOp, x:UOp) -> UOp:
      i, j = UOp.range(3, 0), UOp.range(32, 1, AxisType.UPCAST)
      return out[i*32+j+1].store(x[i*32+j].cast(dtypes.int16)).end(i,j).sink(arg=KernelInfo(opts_to_apply=()))
    t = Tensor.zeros(98, dtype=dtypes.int16).contiguous().realize().custom_kernel(Tensor(a).realize(), fxn=kernel)[0]
    self.check_hvx(t, np.pad(a.astype(np.int16), 1))

  def test_narrow_store_to_scratch(self):
    # half a register is stored, the lanes beside it keep their values
    a = np.arange(64, dtype=np.int16)
    for lo in (0, 32):
      def kernel(out:UOp, x:UOp) -> UOp:
        i, j, k = UOp.range(64, 0), UOp.range(32, 1, AxisType.UPCAST), UOp.range(64, 2)
        b = UOp.placeholder((64,), dtypes.int16, 0, AddrSpace.LOCAL)
        b = b.after(b[i].store(x[i]+1).end(i))
        b = b.after(b[j+lo].store(x[j]*3).end(j))
        return out[k].store(b[k]).end(k).sink(arg=KernelInfo(opts_to_apply=()))
      t = Tensor.empty(64, dtype=dtypes.int16).custom_kernel(Tensor(a).realize(), fxn=kernel)[0]
      expected = a + 1
      expected[lo:lo+32] = a[:32]*3
      np.testing.assert_array_equal(t.numpy(), expected)

  def test_narrow_accumulator(self):
    # a sum in a register is cut to the bits of its dtype before it is compared
    a, b = (np.random.default_rng(i).integers(0, 256, shape, dtype=np.uint8) for i,shape in enumerate(((3, 4), (4, 3))))
    np.testing.assert_array_equal((Tensor(a).realize() @ Tensor(b).realize()).max(0).numpy(), (a @ b).max(0))

  def test_hvx_requantize(self):
    a = np.arange(-32768, 32768, dtype=np.int16)
    x = Tensor(a).realize()
    self.check_hvx(x.maximum(-x).int()*65535 - x.int(), np.abs(a).astype(np.int32)*65535 - a, H.VMUX, H.VMPYIE)

  def test_hvx_mulhi(self):
    a = np.arange(-32768, 32768, dtype=np.int16)
    b = np.roll(a, 1)
    x, y = Tensor(a).realize(), Tensor(b).realize()
    for t, val in ((y.int(), b), (-32768, -32768), (32768, 32768)):
      self.check_hvx(((x.int()*t)>>16).cast(dtypes.int16), (a.astype(np.int32)*val>>16).astype(np.int16), H.VPACKE)

  def test_spill(self):
    # more values are live than there are registers, and the loop needs its own
    def kernel(out:UOp, x:UOp) -> UOp:
      i, n = UOp.range(4, 0), 40
      loads = [x[i*n+j] for j in range(n)]
      ret = loads[0]
      for a in loads[1:]: ret = (ret ^ a) + a
      for a in loads: ret = (ret + a) ^ a
      return out[i].store(ret).end(i).sink(arg=KernelInfo(opts_to_apply=()))
    vals, want = [(7*v) % 1000 for v in range(160)], []
    for i in range(4):
      row = vals[i*40:(i+1)*40]
      ret = row[0]
      for a in row[1:]: ret = (ret ^ a) + a
      for a in row: ret = (ret + a) ^ a
      want.append(ret)
    self.assertEqual(Tensor.empty(4, dtype=dtypes.int).custom_kernel(Tensor(vals, dtype=dtypes.int).realize(), fxn=kernel)[0].tolist(), want)

if __name__ == "__main__": unittest.main()
