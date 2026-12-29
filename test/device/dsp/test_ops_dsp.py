import os, signal, subprocess, sys, unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Tensor, Device, TinyJit, dtypes
from tinygrad.device import Buffer
from tinygrad.helpers import DEV
from tinygrad.uop.ops import Ops, UOp, KernelInfo
from tinygrad.codegen import to_program
from tinygrad.runtime.ops_dsp import DSPCompiler

@unittest.skipUnless(Device.DEFAULT == "DSP", "only tests for DSP")
class TestDSPVector(unittest.TestCase):
  def test_store_compare(self):
    self.assertEqual((Tensor([0, 1, 2, 3]) < 3).tolist(), [True, True, True, False])

  def test_store_compare_vector(self):
    a, b = [i*37 % 101 for i in range(1024)], [i*53 % 97 for i in range(1024)]
    for dt in (dtypes.uint8, dtypes.int16, dtypes.int32):
      x, y = Tensor(a, dtype=dt).realize(), Tensor(b, dtype=dt).realize()
      self.assertEqual((x < y).tolist(), [i < j for i,j in zip(a, b)], dt)
      self.assertEqual((x < y).cast(dt).tolist(), [int(i < j) for i,j in zip(a, b)], dt)

  def test_shift(self):
    for dt in (dtypes.int8, dtypes.int16, dtypes.int32):
      x = Tensor([-100, 100]*512, dtype=dt).realize()
      self.assertEqual((x >> 3).tolist(), [-13, 12]*512, dt)

  def test_reduce(self):
    vals, weights = [(i*37)%101 for i in range(4096)], [2, -3, 1, 4]
    expected = [max(0, sum(w*vals[k*1024+i] for k,w in enumerate(weights)) >> 2) for i in range(1024)]
    w = Tensor(weights, dtype=dtypes.int).realize().reshape(4, 1)
    for dt in dtypes.int8s + dtypes.int16s + dtypes.int32s:
      total = (Tensor(vals, dtype=dt).realize().reshape(4, 1024).int() * w).sum(0)
      self.assertEqual((total < 0).where(0, total >> 2).tolist(), expected, dt)

  def test_sum_products(self):
    a, b = [[[(i*m + j*11) % 2000 - 1000 for i in range(1024)] for j in range(16)] for m in (37, 53)]
    out = sum(Tensor(x, dtype=dtypes.int16).realize().int() * Tensor(y, dtype=dtypes.int32).realize() for x,y in zip(a, b))
    self.assertEqual(out.tolist(), [sum(x[i]*y[i] for x,y in zip(a, b)) for i in range(1024)])

  @Context(TC_OPT=1)
  def test_widening_matmul(self):
    # in column zero the last two products sum to 2**31, only adding them to the running sum one by one fits in int32
    a = np.array([[1000+i, 2000, -32768, -32768] for i in range(8)], dtype=np.int16)
    b = np.array([[-1000, -1000-j, -32768+j, -32768] for j in range(256)], dtype=np.int16).T.copy()
    ta, tb = Tensor(a).realize(), Tensor(b).realize()
    def matmul(): return (ta.int() @ tb.int()) >> 2
    uops = to_program(matmul().schedule_linear().src[-1].body, Device.default.renderer).src[1].src
    # the output of the core stays a vector: 32 lanes in both ops, and no lane is read alone
    for op in (Ops.WMMA, Ops.SHR): self.assertEqual({u.max_numel() for u in uops if u.op is op}, {32})
    self.assertFalse(any(u.op is Ops.INDEX and u.src[0].op in (Ops.WMMA, Ops.SHR) for u in uops))
    np.testing.assert_equal(matmul().numpy(), (a.astype(np.int64) @ b) >> 2)

  def test_repeat(self):
    for dt in (dtypes.uint8, dtypes.int16):
      x = Tensor([1, 4, 7], dtype=dt).realize().repeat(342)[:1024]
      self.assertEqual((x + 1).tolist(), ([2, 5, 8]*342)[:1024], dt)

  def test_repeat_computed(self):
    x = Tensor([[1], [2], [3]], dtype=dtypes.uint16).realize()
    self.assertEqual((x + (Tensor.arange(384) % 4).cast(dtypes.uint16)).tolist(), [[i + j%4 for j in range(384)] for i in (1, 2, 3)])

  def test_repeat_row_start(self):
    x = Tensor(list(range(1024)), dtype=dtypes.int16).realize().reshape(8, 128)
    y = x + x[:, :1] + x[:, :6].repeat(1, 22)[:, :128]
    self.assertEqual(y.tolist(), [[3*i*128 + j + j%6 for j in range(128)] for i in range(8)])

  def test_load_unaligned(self):
    # the kernel loads vectors of 128 that start at element 1
    x = [i % 101 for i in range(1152)]
    self.assertEqual((Tensor(x, dtype=dtypes.uint8).realize()[1:1025] + 1).tolist(), [v + 1 for v in x[1:1025]])

@unittest.skipUnless(Device.DEFAULT == "DSP", "only tests for DSP")
class TestDSPCompiler(unittest.TestCase):
  def test_load_code_size(self):
    # each kernel has a bit more code than the last, so the code ends at different places in a page
    for n in range(0, 128, 8):
      def f(x):
        for i in range(n): x = (x ^ i) + 1
        return x
      self.assertEqual(f(Tensor([1, 2, 3, 4]).realize()).tolist(), [f(x) for x in [1, 2, 3, 4]], n)

  def test_int_division(self):
    for dt in dtypes.ints:
      vals = [v for v in (dt.min, -7, -1, 0, 1, 3, 100, dt.max) if v >= dt.min]
      # dt.min // -1 doesn't fit in dt
      pairs = [(a, b) for a in vals for b in vals if b != 0 and (a, b) != (dt.min, -1)]
      pairs = (pairs * 1024)[:1024]
      a, b = [Tensor(x, dtype=dt).realize() for x in zip(*pairs)]
      self.assertEqual((a // b).tolist(), [x // y for x,y in pairs], dt)
      self.assertEqual((a % b).tolist(), [x % y for x,y in pairs], dt)

  def run_c(self, src, out, x):
    def kernel(o, i):
      sink = UOp.sink(o, i, arg=KernelInfo("f"))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())), UOp(Ops.SOURCE, arg=src)))
    return out.custom_kernel(x, fxn=kernel)[0].tolist()

  def test_c_kernel(self):
    src = "void f(int* restrict o, int* restrict i) { for (int j = 0; j < 3; j++) o[j] = i[j] + 1; }"
    self.assertEqual(self.run_c(src, Tensor.empty(3, dtype=dtypes.int), Tensor([1, 2, 3])), [2, 3, 4])

  def test_vector_mul_shift(self):
    # hexagon-vector-combine keeps only 16 bits of the shifted product
    src = """typedef short short_64 __attribute__((ext_vector_type(64))); typedef int int_64 __attribute__((aligned(128),ext_vector_type(64)));
    void f(int_64* restrict o, short_64* restrict i) { int_64 x = __builtin_convertvector(*i, int_64); *o = (x * x) >> 1; }"""
    self.assertEqual(self.run_c(src, Tensor.empty(64, dtype=dtypes.int), Tensor([1000]*64, dtype=dtypes.int16)), [500000]*64)

  def test_link_flags_in_cache_key(self):
    lib = (c:=DSPCompiler()).link(objs:=[c.compile("int entry(void) { return 0; }")])
    c.args.append("-s")
    self.assertNotEqual(c.link(objs), lib)

  def test_stack_frame(self):
    def compile_frame(size): Device.default.compiler.compile(f"int f(int i) {{ volatile char x[{size}]; x[i] = 1; return x[i]; }}")
    compile_frame(4096)
    with self.assertRaises(subprocess.CalledProcessError): compile_frame(16384)

@unittest.skipUnless(Device.DEFAULT == "DSP", "only tests for DSP")
class TestDSPPrefetch(unittest.TestCase):
  def fetches(self, x):
    prg = to_program(x.schedule_linear().src[-1].body, Device.default.renderer)
    return [u for u in prg.src[0].toposort() if u.op is Ops.CALL]

  def starts(self, x): return [u.src[1] for u in self.fetches(x)]

  def test_size(self): # a step reads 128 lines of 128 bytes, its last load starts in line 127. a fetch asks for 64 more
    x, i = Tensor.empty(32, 4096), UOp.variable("i", 0, 3).bind(1)
    for y in (x.sum(1), x.flip(1) + 1, x.roll(9, 1) + 1, Tensor.empty(32, 4, 4096)[:, i] + 1):
      (fetch,) = self.fetches(y)
      self.assertIn(f", {128<<32 | 128<<16 | 127 + 64}ll", fetch.body.arg.code)

  def test_next_step(self):
    (start,) = self.starts(Tensor.empty(17, 4097).sum(1))
    (r,) = start.ranges
    for step, row in ((0, 1), (7, 8), (16, 16)): # the last step has no next one
      self.assertEqual(start.src[1].substitute({r: r.const_like(step)}).ssimplify(), row*4097)

  def test_flipped_outer_loop(self):
    (start,) = self.starts(Tensor.empty(17, 4097).flip(0) + 1)
    (r,) = start.ranges
    self.assertEqual(start.src[1].substitute({r: r.const_like(0)}).ssimplify(), 15*4097 - 8192//4)

  def test_flipped_inner_loop(self): # the loads of a step go down, a fetch goes up from the lowest one
    (start,) = self.starts(Tensor.empty(17, 4096).flip(1) + 1)
    (r,) = start.ranges
    self.assertEqual(start.src[1].substitute({r: r.const_like(0)}).ssimplify(), 4096)

  def test_starts_in_buffer(self): # the rows of a pad are before and after the buffer
    x = Tensor.empty(64, 64)
    for y in (x.pad(((9, 9), (0, 0))), x.pad(((0, 0), (9, 9))), x.flip(0), x[5:]):
      (start,) = self.starts(y + 1)
      (r,) = start.ranges
      for step in (0, r.vmax): self.assertIn(start.src[1].substitute({r: r.const_like(step)}).ssimplify(), range(x.numel()))

  def test_start_index_dtype(self): # the last element of the buffer doesn't fit the dtype of the index
    i = UOp.variable("i", 0, 31, dtypes.int8).bind(5)
    for y, numel in ((Tensor.empty(200)[i] + Tensor.empty(37), 200), (Tensor.empty(3, 1<<30, dtype=dtypes.uint8)[0, :4096] + 1, 3<<30)):
      start = next(s for s in self.starts(y) if s.src[0].max_numel() == numel)
      self.assertTrue(0 <= start.src[1].vmin <= start.src[1].vmax < numel)

  def test_step_larger_than_cache(self): # every step of a sum over the first axis spans the whole buffer
    self.assertEqual(len(self.starts(Tensor.empty(256, 256).sum(0))), 1)
    self.assertEqual(len(self.starts(Tensor.empty(512, 512).sum(1))), 1)
    self.assertEqual(self.starts(Tensor.empty(512, 512).sum(0)), [])
    self.assertEqual(self.starts((Tensor.empty(300, 300) + Tensor.empty(300, 300)).sum(0)), []) # each of them fits, both don't

@unittest.skipUnless(Device.DEFAULT == "DSP", "only tests for DSP")
class TestDSPMemory(unittest.TestCase):
  def test_from_blob(self):
    x = np.arange(4)
    with self.assertRaisesRegex(AssertionError, "external pointer"): Tensor.from_blob(x.ctypes.data, x.shape)

  def test_freed_memory_is_reused(self): # 4 GB in all, which is more than the DSP can address
    for i in range(64): Buffer("DSP", (64 << 20) + i, preallocate=True)
    self.assertEqual((Tensor([1, 2, 3]) + 1).tolist(), [2, 3, 4])

  def test_two_chunks(self):
    a, b = [Tensor(np.full(41 << 20, i, dtype=np.uint8)).realize() for i in (1, 2)]
    self.assertIsNot(a.uop.base.buffer.meta, b.uop.base.buffer.meta)
    self.assertEqual((a[-4:] + b[-4:]).tolist(), [3] * 4)

  def test_vector_reads_are_mapped(self):
    Buffer("DSP", 1, preallocate=True)
    for heap, host in Device.default.allocator.chunks: self.assertLessEqual(heap.size + 128, host.nbytes)

  def test_kernel_with_many_buffers(self):
    self.assertEqual(sum(Tensor([i, 2 * i]).realize() for i in range(40)).tolist(), [780, 1560])

  def test_input_changes_between_calls(self): # and the last call still prefetches it
    def kernel(o, i):
      add = o[r:=UOp.range(1 << 13, 0)].store(i[r * 128] + 1).end(r)
      fetch = '__asm__ volatile("l2fetch(%0,%1)" :: "r"({0}), "r"(128ull<<32 | 128<<16 | 8192));'
      return UOp.native(fetch, fmt=True).call(i.after(add).index(0)).sink(arg=KernelInfo(name="prefetch"))
    @TinyJit
    def f(x): return Tensor.empty(1 << 13, dtype=dtypes.uint8).custom_kernel(x, fxn=kernel)[0].realize()
    x = Tensor(np.zeros(1 << 20, dtype=np.uint8)).realize()
    for i in range(20):
      x.uop.base.buffer.as_memoryview(allow_zero_copy=True)[:] = bytes([i]) * (1 << 20)
      np.testing.assert_equal(f(x).numpy(), i + 1)

@unittest.skipUnless(Device.DEFAULT == "DSP", "only tests for DSP")
class TestDSPBatch(unittest.TestCase):
  def test_same_name_different_signature(self): # the kernels only differ in the type of an argument
    outs = [Tensor([1, 2, 3], dtype=dt).realize() + UOp.variable(n, 1, 9, dt).bind(5) for n, dt in (("a", dtypes.int), ("b", dtypes.uint))]
    Tensor.realize(*outs)
    self.assertEqual([o.tolist() for o in outs], [[6, 7, 8]] * 2)

  def test_scalars(self): # a jitted batch gets new ones
    for dt, vals in ((dtypes.int8, (-3, 5)), (dtypes.int, (-7000, 9)), (dtypes.long, (-2**40, 7)), (dtypes.float, (1.5, -.25))):
      x, k = Tensor([2, 3], dtype=dt).realize(), UOp.variable("k", min(vals), max(vals), dt)
      f = TinyJit(lambda x, k: ((x + k).contiguous() * 2).realize())
      for v in vals * 2: self.assertEqual(f(x, k.bind(UOp.const(v))).tolist(), [(y + v) * 2 for y in (2, 3)], dt)

  def test_live_library_stays_open(self): # the other batches close each other's
    f, x, dev = TinyJit(lambda x: (x * 2).realize()), Tensor([1, 2, 3]).realize(), Device.default
    for _ in range(3): f(x)
    limit = max(len(dev.libs), len(set(dev.batches.values())) + 1) # at least one library can close
    with patch("tinygrad.runtime.ops_dsp.MAX_LIBS", limit), patch.object(dev.iface, "close_lib", wraps=dev.iface.close_lib) as close:
      for i in range(1, limit + 1): self.assertEqual((x + i).tolist(), [1 + i, 2 + i, 3 + i])
    close.assert_called()
    self.assertEqual(len(dev.libs), limit)
    self.assertLessEqual(set(dev.batches.values()), dev.libs.keys())
    self.assertEqual(f(x).tolist(), [2, 4, 6])

@unittest.skipIf(Device.DEFAULT != "DSP" or DEV.interface == "MOCK", "needs a real DSP")
class TestDSPDevice(unittest.TestCase):
  def test_missing_signature(self):
    # the listener opens the signature file from the working directory. without one a kernel fails, it doesn't hang
    code = "import os; from tinygrad import Tensor; os.chdir('/'); Tensor([1]).add(1).realize()"
    ret = subprocess.run([sys.executable, "-c", code], timeout=60, capture_output=True, text=True)
    self.assertRegex(ret.stderr, "Cannot open lib: .*signature")

  def test_signal_during_a_call(self): # waits for its end
    x = Tensor.full((1 << 22,), 2).contiguous().realize()
    self.addCleanup(signal.signal, signal.SIGALRM, signal.signal(signal.SIGALRM, lambda *_: None))
    self.addCleanup(signal.setitimer, signal.ITIMER_REAL, 0)
    signal.setitimer(signal.ITIMER_REAL, .001, .001)
    for _ in range(3): self.assertEqual(x.sum().item(), 1 << 23)

  def test_failed_map(self):
    with open(os.devnull) as f, self.assertRaises(RuntimeError): Device.default.iface.map(f.fileno(), 4096)
    self.assertEqual((Tensor([1]) + 1).tolist(), [2]) # the DSP still works

if __name__ == "__main__":
  unittest.main()
