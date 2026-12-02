"""Focused ALU bring-up tests for the RDNA3 ISA renderer.

Run on the renderer with:
  DEV=AMD:RDNA3 python -m pytest test/amd/test_rdna3_alu.py -x -q
"""
import numpy as np
import pytest

from tinygrad import Tensor, dtypes


def _tensor(values, dtype):
  # Realize inputs separately so the operation under test cannot fold to constants.
  return Tensor(values, dtype=dtype).realize()


def _check(out:Tensor, expected, dtype, *, rtol=0.0, atol=0.0):
  assert out.dtype == dtype
  got = out.numpy()
  if rtol or atol: np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)
  else: np.testing.assert_array_equal(got, expected)


I64_A = [-0x123456789, -7, 0, 0x123456789]
I64_B = [3, -2, 5, 7]
U64_A = [0, 1, 0x1_00000001, 0x123456789ABCDEF0]
U64_B = [1, 7, 0xFF, 0x1111111111111111]


@pytest.mark.parametrize("name,dtype,a,b,op,expected", [
  pytest.param("add", dtypes.int64, I64_A, I64_B, lambda x,y: x+y,
               [-0x123456786, -9, 5, 0x123456790], id="i64-add"),
  pytest.param("sub", dtypes.int64, I64_A, I64_B, lambda x,y: x-y,
               [-0x12345678C, -5, -5, 0x123456782], id="i64-sub"),
  pytest.param("mul", dtypes.int64, I64_A, I64_B, lambda x,y: x*y,
               [-0x369D0369B, 14, 0, 0x7F6E5D4BF], id="i64-mul"),
  pytest.param("max", dtypes.int64, I64_A, I64_B, lambda x,y: x.maximum(y),
               [3, -2, 5, 0x123456789], id="i64-max"),
  pytest.param("and", dtypes.uint64, U64_A, U64_B, lambda x,y: x&y,
               [0, 1, 1, 0x1010101010101010], id="u64-and"),
  pytest.param("or", dtypes.uint64, U64_A, U64_B, lambda x,y: x|y,
               [1, 7, 0x1000000FF, 0x133557799BBDDFF1], id="u64-or"),
  pytest.param("xor", dtypes.uint64, U64_A, U64_B, lambda x,y: x^y,
               [1, 6, 0x1000000FE, 0x032547698BADCFE1], id="u64-xor"),
  pytest.param("max", dtypes.uint64, U64_A, U64_B, lambda x,y: x.maximum(y),
               [1, 7, 0x100000001, 0x123456789ABCDEF0], id="u64-max"),
])
def test_int64_binary(name, dtype, a, b, op, expected):
  del name
  _check(op(_tensor(a, dtype), _tensor(b, dtype)), expected, dtype)


@pytest.mark.parametrize("dtype,values,distances,op,expected", [
  pytest.param(dtypes.int64, [-0x123456789, -1, 1, 0x123456789], [0, 5, 32, 63], lambda x,y: x >> y,
               [-0x123456789, -1, 0, 0], id="i64-shr"),
  pytest.param(dtypes.uint64, [0xFEDCBA9876543210, 1, 1, 1], [0, 5, 32, 63], lambda x,y: x >> y,
               [0xFEDCBA9876543210, 0, 0, 0], id="u64-shr"),
  pytest.param(dtypes.uint64, [1, 1, 1, 1], [0, 5, 32, 63], lambda x,y: x << y,
               [1, 32, 0x100000000, 0x8000000000000000], id="u64-shl"),
])
def test_int64_shift(dtype, values, distances, op, expected):
  _check(op(_tensor(values, dtype), _tensor(distances, dtype)), expected, dtype)


@pytest.mark.parametrize("name,op,expected", [
  pytest.param("lt", lambda x,y: x < y, [True, True, True, False], id="i64-lt"),
  pytest.param("eq", lambda x,y: x == y, [False, False, False, False], id="i64-eq"),
  pytest.param("ne", lambda x,y: x != y, [True, True, True, True], id="i64-ne"),
])
def test_int64_comparison(name, op, expected):
  del name
  _check(op(_tensor(I64_A, dtypes.int64), _tensor(I64_B, dtypes.int64)), expected, dtypes.bool)


def test_int64_where():
  a, b = _tensor(I64_A, dtypes.int64), _tensor(I64_B, dtypes.int64)
  _check((a < b).where(a, b), [-0x123456789, -7, 0, 7], dtypes.int64)


F64_A = [-4.0, -0.5, 1.25, 8.0]
F64_B = [0.5, 2.0, -4.0, 0.25]


@pytest.mark.parametrize("name,op,expected", [
  pytest.param("add", lambda x,y: x+y, [-3.5, 1.5, -2.75, 8.25], id="f64-add"),
  pytest.param("sub", lambda x,y: x-y, [-4.5, -2.5, 5.25, 7.75], id="f64-sub"),
  pytest.param("mul", lambda x,y: x*y, [-2.0, -1.0, -5.0, 2.0], id="f64-mul"),
  pytest.param("div", lambda x,y: x/y, [-8.0, -0.25, -0.3125, 32.0], id="f64-div"),
  pytest.param("max", lambda x,y: x.maximum(y), [0.5, 2.0, 1.25, 8.0], id="f64-max"),
  pytest.param("mulacc", lambda x,y: x*y+1.0, [-1.0, 0.0, -4.0, 3.0], id="f64-mulacc"),
])
def test_float64_binary(name, op, expected):
  del name
  _check(op(_tensor(F64_A, dtypes.float64), _tensor(F64_B, dtypes.float64)), expected, dtypes.float64, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name,op,values,expected", [
  pytest.param("sqrt", lambda x: x.sqrt(), [0.25, 1.0, 2.0, 16.0], [0.5, 1.0, np.sqrt(2.0), 4.0], id="f64-sqrt"),
  pytest.param("exp2", lambda x: x.exp2(), [-2.0, -1.0, 0.0, 3.0], [0.25, 0.5, 1.0, 8.0], id="f64-exp2"),
  pytest.param("log2", lambda x: x.log2(), [0.25, 0.5, 1.0, 8.0], [-2.0, -1.0, 0.0, 3.0], id="f64-log2"),
])
def test_float64_unary(name, op, values, expected):
  tol = 2e-7 if name == "sqrt" else 1e-12
  _check(op(_tensor(values, dtypes.float64)), expected, dtypes.float64, rtol=tol, atol=tol)


@pytest.mark.parametrize("src_dtype,dst_dtype,values,expected", [
  pytest.param(dtypes.int32, dtypes.int64, [-2**31, -1, 0, 2**31-1], [-2**31, -1, 0, 2**31-1], id="i32-to-i64"),
  pytest.param(dtypes.uint32, dtypes.uint64, [0, 1, 2**31, 2**32-1], [0, 1, 2**31, 2**32-1], id="u32-to-u64"),
  pytest.param(dtypes.int64, dtypes.int32, [-0x100000001, -1, 0, 0x100000001], [-1, -1, 0, 1], id="i64-to-i32"),
  pytest.param(dtypes.uint64, dtypes.uint32, [0, 1, 0x100000001, 0xFFFFFFFFFFFFFFFF], [0, 1, 1, 0xFFFFFFFF], id="u64-to-u32"),
  pytest.param(dtypes.int64, dtypes.float64, [-2**40, -1, 0, 2**40], [-float(2**40), -1.0, 0.0, float(2**40)], id="i64-to-f64"),
  pytest.param(dtypes.uint64, dtypes.float64, [0, 1, 2**32+1, 2**53], [0.0, 1.0, float(2**32+1), float(2**53)], id="u64-to-f64"),
  pytest.param(dtypes.float64, dtypes.int64, [-2**40-0.75, -1.5, 0.0, 2**40+0.75], [-2**40, -1, 0, 2**40], id="f64-to-i64"),
  pytest.param(dtypes.float32, dtypes.float64, [-3.5, -0.0, 1.25, 65536.0], [-3.5, -0.0, 1.25, 65536.0], id="f32-to-f64"),
  pytest.param(dtypes.float64, dtypes.float32, [-3.5, -0.0, 1.25, 65536.0], [-3.5, -0.0, 1.25, 65536.0], id="f64-to-f32"),
])
def test_64bit_casts(src_dtype, dst_dtype, values, expected):
  _check(_tensor(values, src_dtype).cast(dst_dtype), expected, dst_dtype)


@pytest.mark.parametrize("dtype,a,b,op,expected", [
  pytest.param(dtypes.int8, [-100, -7, 0, 100], [3, -2, 5, 7], lambda x,y: x+y, [-97, -9, 5, 107], id="i8-add"),
  pytest.param(dtypes.uint8, [0, 1, 200, 250], [1, 7, 3, 5], lambda x,y: x+y, [1, 8, 203, 255], id="u8-add"),
  pytest.param(dtypes.int16, [-1000, -7, 0, 1000], [3, -2, 5, 7], lambda x,y: x*y, [-3000, 14, 0, 7000], id="i16-mul"),
  pytest.param(dtypes.uint16, [0, 1, 200, 65000], [1, 7, 3, 5], lambda x,y: x.maximum(y), [1, 7, 200, 65000], id="u16-max"),
  pytest.param(dtypes.int32, [-100000, -7, 0, 100000], [3, -2, 5, 7], lambda x,y: x-y, [-100003, -5, -5, 99993], id="i32-sub"),
  pytest.param(dtypes.uint32, [0, 1, 0x80000000, 0xFFFFFFFF], [1, 7, 0xFF, 0x11111111], lambda x,y: x^y,
               [1, 6, 0x800000FF, 0xEEEEEEEE], id="u32-xor"),
  pytest.param(dtypes.float16, [-4.0, -0.5, 1.25, 8.0], [0.5, 2.0, -4.0, 0.25], lambda x,y: x+y,
               [-3.5, 1.5, -2.75, 8.25], id="f16-add"),
  pytest.param(dtypes.float32, [-4.0, -0.5, 1.25, 8.0], [0.5, 2.0, -4.0, 0.25], lambda x,y: x/y,
               [-8.0, -0.25, -0.3125, 32.0], id="f32-div"),
])
def test_common_alu(dtype, a, b, op, expected):
  _check(op(_tensor(a, dtype), _tensor(b, dtype)), expected, dtype, rtol=1e-3 if dtypes.is_float(dtype) else 0.0)
