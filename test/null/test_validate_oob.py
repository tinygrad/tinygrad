import unittest
from tinygrad import dtypes, Variable
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import Context
from tinygrad.uop.ops import Ops, UOp, AxisType
from tinygrad.uop.validate import validate_index_with_z3
from test.helpers import to_uops_list

class TestValidateOOB(unittest.TestCase):
  """Test z3 validation of index bounds for different ALU ops and patterns."""

  # basic index patterns
  def test_const_index(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 16)
      to_uops_list([buf.index(UOp.const(0)).load()])  # valid
      to_uops_list([buf.index(UOp.const(15)).load()])  # valid (last element)
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(UOp.const(16)).load()])  # off by one
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(UOp.const(42)).load()])  # way out

  def test_variable_index(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 16)
      to_uops_list([buf.index(Variable("i", 0, 15)).load()])  # valid
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(Variable("i", 0, 20)).load()])  # oob
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(Variable("i", -5, 10)).load()])  # negative

  def test_unnamed_param_slots_are_independent(self):
    buf = UOp.param(0, dtypes.int, 1)
    a, b = (UOp.param(slot, dtypes.int, vmin_vmax=(0, 8), addrspace=AddrSpace.ALU) for slot in (1, 2))
    with Context(CHECK_OOB=1, SPEC=2), self.assertRaises(RuntimeError):
      to_uops_list([buf.index(a - b).load()])

  def test_range_with_mask(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 16)
      r = UOp.range(42, 0, AxisType.GLOBAL)
      to_uops_list([buf.index(r.valid(r < 16)).load()])  # valid
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(r.valid(r < 17)).load()])  # oob

  def test_variable_with_mask(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 16)
      v = Variable("v", -5, 80)
      to_uops_list([buf.index(v.valid((v >= 0) & (v < 16))).load()])  # valid
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(v.valid(v < 20)).load()])  # negative not masked

  def test_gated_store(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 16)
      v = Variable("v", 0, 20)
      to_uops_list([buf.index(v.valid(v < 16)).store(0)])  # valid
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(v.valid(v < 20)).store(0)])  # oob

  # ALU ops in index
  def test_floordiv(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 16)
      to_uops_list([buf.index(UOp.range(32, 0, AxisType.GLOBAL) // 2).load()])  # 0..15 valid
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(UOp.range(34, 0, AxisType.GLOBAL) // 2).load()])  # 0..16 oob

  def test_mod(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 16)
      r = UOp.range(100, 0, AxisType.GLOBAL)
      to_uops_list([buf.index(r % 16).load()])  # 0..15 valid
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(r % 20).load()])  # 0..19 oob

  def test_shr(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 16)
      to_uops_list([buf.index(UOp.range(64, 0, AxisType.GLOBAL) >> 2).load()])  # 0..15 valid
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(UOp.range(128, 0, AxisType.GLOBAL) >> 2).load()])  # 0..31 oob

  def test_shl(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 64)
      r = UOp.range(8, 0, AxisType.GLOBAL)
      to_uops_list([buf.index(r << 2).load()])  # 0..28 valid
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(r << 4).load()])  # 0..112 oob

  def test_and(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 16)
      r = UOp.range(100, 0, AxisType.GLOBAL)
      to_uops_list([buf.index(r & 15).load()])  # 0..15 valid
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(r & 31).load()])  # 0..31 oob
      # align masks round down to a multiple of 2^k
      to_uops_list([buf.index((r & -4).valid(r < 16)).load()])  # 0..12 valid
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(r & -2).load()])  # 0..100 oob
      # any mask is modeled now, and r&21 can hit 16..21
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(r & 21).load()])

  def test_or(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 512)
      r = UOp.range(256, 0, AxisType.GLOBAL)
      # disjoint bits: a byte | high bits << 8
      to_uops_list([buf.index((r & 255) | ((r & 1) << 8)).load()])  # 0..511 valid
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index((r & 255) | ((r & 3) << 8)).load()])  # 0..1023 oob
      # overlapping bits
      to_uops_list([buf.index(r | (r << 1)).load()])  # 0..511 valid
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(r | (r << 3)).load()])  # 0..2047 oob

  def test_or_negative(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 16)
      v, u = Variable("v", -16, -1), Variable("u", 0, 15)
      # or with a negative side is negative, the mask is never true
      w = v | u
      to_uops_list([buf.index(w.valid(w >= 0)).load()])
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(w).load()])

  def test_or_in_mask(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 32)
      r = UOp.range(64, 0, AxisType.GLOBAL)
      to_uops_list([buf.index(r.valid((r < 8) | ((r >= 16) & (r < 32)))).load()])  # 0..7,16..31 valid
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(r.valid((r < 8) | (r >= 56))).load()])  # 8..55 unmasked

  def test_max(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 16)
      to_uops_list([buf.index(Variable("v", -10, 15).maximum(0)).load()])  # 0..15 valid
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(Variable("v2", -10, 20).maximum(0)).load()])  # 0..20 oob

  def test_xor_in_mask(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 16)
      r = UOp.range(32, 0, AxisType.GLOBAL)
      to_uops_list([buf.index(r.valid((r < 8) ^ ((r >= 8) & (r < 16)))).load()])  # 0..15 valid
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(r.valid((r < 10) ^ (r >= 20))).load()])  # 0..9,20..31 oob

  # cast patterns
  def test_float_cast_in_index(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 16)
      r = UOp.range(20, 0)
      i = (r.cast(dtypes.float) * 0.68).trunc().cast(dtypes.int)
      to_uops_list([buf.index(i.valid((i >= 0) & (i < 16))).load()])
      # a float entirely out of the int range has no value, not an empty one
      f = UOp.variable("f", 3e9, 4e9, dtypes.float32).cast(dtypes.int)
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(f).load()])

  def test_float_cast_in_mask(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 1)
      r = UOp.range(20, 0)
      unknown = r.cast(dtypes.float).cast(dtypes.bool)  # a bool from a float is unconstrained
      to_uops_list([buf.index(r.valid((r < 1) & unknown)).load()])
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(r.valid(unknown)).load()])

  def test_bitcast_in_index(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 16)
      r = UOp.range(16, 0)
      # the WEBGPU shift: int -> uint, shift, back to int
      i = (r.cast(dtypes.int).bitcast(dtypes.uint) << UOp.const(1).cast(dtypes.uint)).bitcast(dtypes.int)
      to_uops_list([buf.index(i.valid(i < 16)).load()])
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(i).load()])  # 0..30 oob
      # a negative char reads as a large uchar
      c = Variable("c", -128, -113).cast(dtypes.char)
      to_uops_list([UOp.param(1, dtypes.int, 144).index(c.bitcast(dtypes.uchar).cast(dtypes.int)).load()])  # 128..143 valid
      # the bits of a float are any int
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(r.cast(dtypes.float).bitcast(dtypes.int)).load()])

  def test_wrapping_int_in_index(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 2)
      c = UOp.variable("x", 256, 257, dtypes.int).cast(dtypes.uchar).cast(dtypes.int)  # wraps to 0..1
      to_uops_list([buf.index(c).load()])
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index(c-256).load()])  # -256..-255 oob
      # unsigned arithmetic wraps: u=1 gives y=0, so the index is 5
      y = UOp.variable("u", 0, 1, dtypes.uchar) + UOp.const(255, dtypes.uchar)
      with self.assertRaises(RuntimeError):
        to_uops_list([buf.index((y < UOp.const(128, dtypes.uchar)).where(5, 0).cast(dtypes.int)).load()])

  def test_bool_cast_in_mask(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf = UOp.param(0, dtypes.int, 1)
      r = UOp.range(20, 0)
      to_uops_list([buf.index(r.valid(r.cast(dtypes.bool).logical_not())).load()])  # only r=0 valid

  # load result as index/mask
  def test_load_as_index(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf0 = UOp.param(0, dtypes.int, 16)
      buf1 = UOp.param(1, dtypes.int, 64)
      r = UOp.range(42, 0, AxisType.GLOBAL)
      ld0 = buf0.index(r.valid(r < 8)).load().cast(dtypes.weakint)
      to_uops_list([buf1.index((ld0 * 2).valid((ld0 >= 0) & (ld0 < 32))).load()])  # valid
      with self.assertRaises(RuntimeError):
        to_uops_list([buf1.index((ld0 * 2).valid((ld0 >= 0) & (ld0 < 64))).load()])  # oob

  def test_load_as_index_keeps_its_gate(self):
    v, buf = Variable("v", 0, 3), UOp.param(1, dtypes.uchar, 3)
    for gate in (v<3, v.eq(1)):
      for ld in (buf.index(v.valid(gate)), buf.index(v.valid(gate)).load(), UOp(Ops.SHRINK, src=(buf, v.valid(gate), UOp.const(1))).load()):
        with Context(CHECK_OOB=1, SPEC=2):
          uops = to_uops_list([UOp.param(0, dtypes.int, 256).index(ld.cast(dtypes.weakint).valid(gate)).load()])
        self.assertTrue(all(len(u.src) == 3 for u in uops if u.op is Ops.LOAD))

  def test_load_from_shrink_as_index(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf0 = UOp.param(0, dtypes.int, 16)
      buf1 = UOp.param(1, dtypes.int, 64)
      shrink = UOp(Ops.SHRINK, src=(buf0, UOp.const(0, dtypes.int), UOp.const(4)))
      ld0 = shrink.load().index(0)
      to_uops_list([buf1.index(ld0.valid((ld0 >= 0) & (ld0 < 64))).load()])

  def test_shrink_access(self):
    with Context(CHECK_OOB=1, SPEC=2):
      r = UOp.range(4, 0, AxisType.GLOBAL)
      def shrink(n): return UOp(Ops.SHRINK, src=(UOp.param(0, dtypes.int, n), r*4, UOp.const(4)))
      vals = UOp.stack(*[UOp.const(0, dtypes.int)]*4)
      to_uops_list([shrink(16).load()])  # 0..15 valid
      to_uops_list([shrink(16).store(vals)])
      with self.assertRaises(RuntimeError):
        to_uops_list([shrink(15).load()])  # the last access reads 12..15 of 15
      with self.assertRaises(RuntimeError):
        to_uops_list([shrink(15).store(vals)])  # the last access writes 12..15 of 15

  def test_load_bool_as_mask(self):
    with Context(CHECK_OOB=1, SPEC=2):
      buf_bool = UOp.param(0, dtypes.bool, 16)
      buf_int = UOp.param(1, dtypes.int, 8)
      gidx = UOp(Ops.SPECIAL, src=(UOp.const(16),), arg="gidx0")
      ld_bool = buf_bool.index(gidx).load()
      with self.assertRaises(RuntimeError):
        to_uops_list([buf_int.index(gidx.valid(ld_bool)).load()])  # gidx 0..15, buf_int size 8

  # local memory
  def test_gated_local(self):
    with Context(CHECK_OOB=1, SPEC=2):
      gbuf = UOp.param(0, dtypes.uint, 400)
      sbuf = UOp.placeholder((8,), dtypes.uint, slot=0, addrspace=AddrSpace.LOCAL)
      gidx = UOp(Ops.SPECIAL, src=(UOp.const(416),), arg="gidx0")
      lidx = UOp(Ops.SPECIAL, src=(UOp.const(10),), arg="lidx0")
      store = sbuf.index(lidx.valid(lidx < 8)).store(UOp.const(1))
      load = sbuf.after(store).index(lidx.valid(lidx < 8)).load()
      to_uops_list([gbuf.index(gidx.valid(gidx < 400)).store(load)])  # valid: local store and load gated to 8, global store gated to 400
      with self.assertRaises(RuntimeError):
        to_uops_list([gbuf.index(gidx.valid(gidx < 400)).store(sbuf.after(store).index(lidx).load())])  # lidx 0..9 into 8
      with self.assertRaises(RuntimeError):
        to_uops_list([gbuf.index(gidx).store(load)])  # gidx 0..415 into 400

class TestShiftBounds(unittest.TestCase):
  def _check_max_index(self, idx, maximum):
    self.assertTrue(validate_index_with_z3(maximum+1, idx, UOp.const(True)))
    self.assertFalse(validate_index_with_z3(maximum, idx, UOp.const(True)))

  def test_constant_shifts(self):
    for count in (0, 1, 31, 64, 129):
      with self.subTest(count=count):
        self._check_max_index(Variable("a", 0, 15) << count, 15 << count)
        self._check_max_index(Variable("b", 0, 15 << count) >> count, 15)

  def test_symbolic_shifts(self):
    n = Variable("n", 0, 3)
    for dtype in (*dtypes.ints, dtypes.weakint):
      with self.subTest(dtype=str(dtype)):
        self._check_max_index(UOp.const(127, dtype) >> n, 127)
        self._check_max_index(UOp.const(1, dtype) << n, 8)

  def test_nonzero_shift_minimum(self):
    n = Variable("n", 3, 6)
    self._check_max_index(UOp.const(511) >> n, 63)
    self._check_max_index(UOp.const(1) << n, 64)
    self._check_max_index((UOp.const(-129) >> n) + 17, 14)

  def test_conditional_shift_count(self):
    n = Variable("n", 0, 3)
    shift = n.eq(0).where(0, n.eq(1).where(3, n.eq(2).where(6, 9)))
    self._check_max_index(UOp.const(65535) >> shift, 65535)
    self._check_max_index(UOp.const(1) << shift, 512)

  def test_signed_right_shift(self):
    n = Variable("n", 0, 3)
    for dtype in (*dtypes.sints, dtypes.weakint):
      with self.subTest(dtype=str(dtype)):
        # -9 >> n is -9, -5, -3, -2: arithmetic shifts round down, not toward zero.
        self._check_max_index((UOp.const(-9, dtype) >> n) + 9, 7)

  def test_lowered_shift_count(self):
    n = UOp.variable("n", 0, 63, dtypes.uint32)
    self._check_max_index(UOp.const(65535, dtypes.uint64).alu(Ops.SHR, n), 65535)

  def test_weak_shifts_beyond_64_bits(self):
    n = Variable("n", 64, 70)
    self._check_max_index(UOp.const(2**70) >> n, 64)
    self._check_max_index((UOp.const(1) << n) // 2**64, 64)

  def test_loaded_shift(self):
    shift = UOp.param(0, dtypes.uint32, 1).index(0).load() & 31
    self._check_max_index(UOp.const(256, dtypes.uint32) >> shift, 256)

  def test_negative_shift_is_not_assumed_safe(self):
    n = Variable("n", -1, 3)
    for op in (Ops.SHL, Ops.SHR):
      for count in (UOp.const(-1), n):
        idx = UOp.const(1, dtypes.int32).alu(op, count)
        self.assertFalse(validate_index_with_z3(9, idx, UOp.const(True)))
        self.assertTrue(validate_index_with_z3(9, idx, count >= 0))

  def test_large_shift_is_not_assumed_safe(self):
    n = Variable("n", 0, 8, dtypes.int8)
    for op in (Ops.SHL, Ops.SHR):
      self.assertFalse(validate_index_with_z3(128, UOp.const(1, dtypes.int8).alu(op, n), UOp.const(True)))
      self.assertTrue(validate_index_with_z3(128, UOp.const(1, dtypes.int8).alu(op, n), n < 7))

class TestUndefined(unittest.TestCase):
  def _check(self, size, idx, safe_if):
    self.assertFalse(validate_index_with_z3(size, idx, UOp.const(True)))
    self.assertTrue(validate_index_with_z3(size, idx, safe_if))

  def test_signed_overflow(self):
    a, m, d = UOp.variable("a", 126, 127, dtypes.int8), UOp.variable("m", 10, 20, dtypes.int8), UOp.variable("d", -128, -127, dtypes.int8)
    self._check(128, a+1, a < 127)
    self.assertFalse(validate_index_with_z3(1, (a+1) & 7, a >= 127))
    self._check(128, m*m, m <= 11)
    self._check(128, d.alu(Ops.TRUNCDIV, d.const_like(-1)), d > -128)

  def test_signed_shl_overflow(self):
    x, n = UOp.variable("x", 0, 64, dtypes.int8), UOp.variable("n", 0, 7, dtypes.int8)
    self._check(128, x << 7, x < 1)
    self._check(128, x << n, (x < 2) & (n < 7))

  def test_gate_with_different_ops(self):
    # the PTX renderer changes a*2 to a<<1 and a*2+1 to a MULACC, the gate still has to hold for the index
    a = UOp.variable("a", dtypes.int32.min, dtypes.int32.max, dtypes.int32)
    shl, mulacc = a.alu(Ops.SHL, UOp.const(1, dtypes.uint32)), a.alu(Ops.MULACC, a.const_like(2), a.const_like(1))
    self.assertTrue(validate_index_with_z3(8, mulacc, (shl > -2) & (shl < 7)))
    self.assertFalse(validate_index_with_z3(8, mulacc, (shl > -2) & (shl < 9)))
    self.assertFalse(validate_index_with_z3(8, mulacc, shl < 7))

  def test_mulacc_overflow(self):
    # a*2 is even, unless it overflows
    a = UOp.variable("a", 0, 127, dtypes.int8)
    self._check(1, a.alu(Ops.MULACC, a.const_like(2), a.const_like(0)) & 1, a < 64)

  def test_undefined_values_are_unrelated(self):
    # an overflow only depends on the exact result, but there is none when dividing by 0 or shifting too far
    a, b, n = (UOp.variable(name, 0, vmax, dtypes.int8) for name,vmax in (("a", 3), ("b", 3), ("n", 100)))
    for op,bad in ((Ops.SHL, n > 30), (Ops.TRUNCDIV, n < 1)):
      self.assertFalse(validate_index_with_z3(1, (a.alu(op, n) & 1) - (b.alu(op, n) & 1), bad))

  def test_unsigned_wraps(self):
    u = UOp.variable("u", 254, 255, dtypes.uint8)
    self.assertTrue(validate_index_with_z3(1, (u+1) & 7, u >= 255))

  def test_bounds_after_overflow(self):
    # a+1 can overflow, but vmin/vmax say that x is in [0, 1]
    a = UOp.variable("a", 126, 127, dtypes.int8)
    x = (a+1).cast(dtypes.int16) - 127
    self.assertEqual((x.vmin, x.vmax), (0, 1))
    self._check(2, x, a < 127)
    self._check(6, x.const_like(5).alu(Ops.TRUNCMOD, x+1), a < 127)
    self._check(3, UOp.range(2-x, 0, dtype=dtypes.int16), a < 127)
    self._check(257, x.cast(dtypes.weakint)*256, a < 127)

  def test_bool_alu(self):
    a, b = UOp.variable("a", False, True, dtypes.bool), UOp.variable("b", False, True, dtypes.bool)
    self.assertTrue(validate_index_with_z3(2, (a + b).cast(dtypes.int32), UOp.const(True)))
    self.assertTrue(validate_index_with_z3(2, a.maximum(b).cast(dtypes.int32), UOp.const(True)))
    self.assertTrue(validate_index_with_z3(2, (a < b).cast(dtypes.int32), UOp.const(True)))
    self.assertTrue(validate_index_with_z3(1, (a < b).cast(dtypes.int32), a))
    self.assertFalse(validate_index_with_z3(1, (a < b).cast(dtypes.int32), b))

if __name__ == "__main__":
  unittest.main()
