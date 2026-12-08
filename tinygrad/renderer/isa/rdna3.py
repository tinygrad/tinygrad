from __future__ import annotations
# flake8: noqa: E702
import itertools, functools, operator, types
from enum import Enum, auto
from tinygrad.dtype import dtypes, AddrSpace, DType, InvalidType, bitcast, to_storage_scalar
from tinygrad.helpers import Target, unwrap, prod, ceildiv
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, GroupOp
from tinygrad.renderer.amd.elf import assemble_linear
from tinygrad.codegen.decomp.transcendental import xexp2, xlog2
from tinygrad.codegen.decomp.op import fast_idiv
import tinygrad.renderer.amd.dsl as dsl
import tinygrad.runtime.autogen.amd.rdna3.ins as rdna3_ins
from tinygrad.renderer.isa import IselContext, ISARenderer, LinearContext, PHYSICAL_REGS, vreg, regs, vdef, rdef, register_choices, lanes
from tinygrad.renderer.cstyle import create_non_native_float_pats, pm_manual_bf16_cast
from tinygrad.renderer.tc import pm_validate_wmma_rdna3, get_amd

# opcodes print as v_add_f32_e32 and repr as RDNA3Ops.v_add_f32_e32, which evals back to the same opcode in this module
class RDNA3Op(functools.partial):
  def __str__(self): return self.args[0].name.lower()
  def __repr__(self):
    if not self.keywords: return f"RDNA3Ops.{self}"
    return f"RDNA3Op(RDNA3Ops.{self}, {', '.join(f'{k}={v!r}' for k,v in self.keywords.items())})"
RDNA3Ops = types.SimpleNamespace(**{k:RDNA3Op(v.func, *v.args) if isinstance(v, functools.partial) else v for k,v in vars(rdna3_ins).items()})

DT_ISA = {dt:dt.name for dt in (dtypes.f16, dtypes.f32, dtypes.f64, dtypes.i16, dtypes.i32, dtypes.i64, dtypes.u16, dtypes.u32, dtypes.u64)}
# instructions are v_{name}_{dtype} with an optional encoding suffix, 16 bit operands need e64 to address v128-v255
def ins(name:str, e64:bool=False):
  return next((op for sfx in (("_e64", "", "_e32") if e64 else ("_e32", "", "_e64")) if (op:=getattr(RDNA3Ops, name+sfx, None))), None)
def vins(name:str, dt:DType, e64:bool=False): return ins(f"v_{name}_{DT_ISA[dt]}", e64 or dt.itemsize == 2)
# (float name, int name) of each alu op, comparisons write an sgpr mask so they are always e64
ALU_NAMES = {Ops.ADD:("add", "add_nc"), Ops.SUB:("sub", "sub_nc"), Ops.MUL:("mul", "mul_lo"), Ops.MAX:("max",)*2, Ops.LOG2:("log",)*2,
  Ops.EXP2:("exp",)*2, Ops.SQRT:("sqrt",)*2, Ops.RECIP:("rcp",)*2, Ops.TRUNC:("trunc",)*2, Ops.MULACC:("fma",)*2,
  Ops.CMPLT:("cmp_lt",)*2, Ops.CMPEQ:("cmp_eq",)*2, Ops.CMPNE:("cmp_neq", "cmp_ne")}
def alu_ins(op:Ops, dt:DType): return vins(ALU_NAMES[op][not dtypes.is_float(dt)], dt, op in GroupOp.Comparison)
WMMA_INS = {(dtypes.half, dtypes.float):RDNA3Ops.v_wmma_f32_16x16x16_f16, (dtypes.half, dtypes.half):RDNA3Ops.v_wmma_f16_16x16x16_f16,
            (dtypes.bfloat16, dtypes.float):RDNA3Ops.v_wmma_f32_16x16x16_bf16, (dtypes.int8, dtypes.int32):RDNA3Ops.v_wmma_i32_16x16x16_iu8}
S_CMP = { Ops.CMPNE:RDNA3Ops.s_xor_b32, Ops.XOR:RDNA3Ops.s_xor_b32, Ops.OR: RDNA3Ops.s_or_b32, Ops.AND:RDNA3Ops.s_and_b32,
          Ops.CMPLT: RDNA3Ops.s_and_not1_b32, Ops.CMPEQ:RDNA3Ops.s_xnor_b32 }

class PseudoOps(Enum):
  PACK_REGS = auto(); EXTRACT_REG = auto(); SPILL = auto(); FILL = auto()

def phys(slot:int, name:str) -> UOp: return UOp.placeholder((1,), dtypes.uint32, slot, AddrSpace.REG, name=name)
SGPR, VGPR = tuple(phys(i, f"s{i}") for i in range(106)), tuple(phys(256+i, f"v{i}") for i in range(256))
KERNARG_PTR, WGIDS = SGPR[:2], SGPR[2:5]
SREGS, SAVE_EXEC = SGPR[5:105], SGPR[105]  # s105 saves exec around gated stores
VREGS = VGPR[1:254]  # v0 holds workitem ids, the top two VGPRs in the workgroup budget are reserved for spills
VCC_REG, NULL_REG, EXEC_REG = phys(106, "vcc_lo"), phys(124, "null"), phys(126, "exec_lo")
# In CU mode, two SIMDs share 1536 VGPRs with a 24-register allocation granule.
def max_vgprs(threads:int) -> int: return min(256, (1536 // ceildiv(threads, 64)) // 24 * 24)
PHYSICAL = {r.arg.name:r for r in SGPR+VGPR+(VCC_REG, NULL_REG, EXEC_REG)}
PHYSICAL_REGS.update(PHYSICAL)

PERM_LO16_HI16 = 0x05040100 # v_perm_b32 byte select: lo half of src1 into [15:0], lo half of src0 into [31:16]

# Statically indexed register buffers have one vreg per element. Dynamic indices go through scratch.
def regbuf(ctx:IselContext, idx:UOp) -> tuple[UOp, tuple[UOp, ...]]|None:
  buf = idx.src[0] if idx.op is Ops.INDEX else idx
  if idx.addrspace is not AddrSpace.REG or (b:=buf.without_after) in ctx.indexed_regs: return None
  if b.arg.name in PHYSICAL: return buf, (b,)
  i = const_val(idx.src[1]) if idx.op is Ops.INDEX else 0
  return buf, vreg(b.arg.slot, b.dtype, vgprs(b.dtype), name=f"buffer{i}")
SLOTS = {r.arg.slot:r for r in SGPR+VGPR}
def reg_at(x:UOp, i:int=0) -> UOp: return SLOTS[unwrap(rdef(x)).arg.slot+i]
def is_sgpr(r:UOp) -> bool: return lanes(r)[0].arg.slot < 256
def nbytes(x:UOp) -> int: return x.max_numel() * x.dtype.itemsize
def dwords(x:UOp) -> int: return max(1, nbytes(x) // 4)
@functools.cache
def reg_choices(width:int, sgpr:bool=False, align:int=1) -> UOp:
  base = SREGS if sgpr else VREGS
  cs = base if width == 1 else tuple(UOp(Ops.STACK, src=base[i:i+width]) for i in range(0, len(base)-width+1) if base[i].arg.slot%align == 0)
  return UOp(Ops.STACK, src=cs)
def vgprs(dt:DType) -> UOp: return reg_choices(1 if dt.itemsize <= 4 else 2)
def i32(dt:DType) -> DType: return dtypes.uint32 if dtypes.is_unsigned(dt) else dtypes.int32
def const(v, dtype=dtypes.uint32): return UOp.cconst(v, dtype)
def is_const(x:UOp) -> bool: return x.op is Ops.CONST or x.op in (Ops.CAST, Ops.BITCAST) and is_const(x.src[0])
def const_val(x:UOp):
  if x.op is Ops.CONST: return x.val
  val = const_val(x.src[0])
  return bitcast(val, x.src[0].dtype, x.dtype) if x.op is Ops.BITCAST else x.dtype.const(val)
def vcopy(x:UOp, dt:DType|None=None, *defs:UOp) -> UOp:
  if (dt:=dt or x.dtype).itemsize == 8: return UOp.ins(PseudoOps.PACK_REGS, (gep(x,0), gep(x,1)), dt, *defs)
  return UOp.ins(RDNA3Ops.v_mov_b32_e32, (x,), dt, *defs)
def recast(u:UOp, dt:DType) -> UOp: return UOp(u.op, src=tuple(s.cast(dt) for s in u.src)).cast(u.dtype)

# packed args are loaded from the kernarg segment into sgprs
ARG_LOAD = UPat(Ops.PARAM).bitcast().index(UPat.var("i")).load(name="x")
def kernarg(x:UOp, i:UOp) -> UOp:
  return UOp.ins(ins(f"s_load_b{32*dwords(x)}"), (KERNARG_PTR[0], const(const_val(i)*x.dtype.itemsize)), x.dtype)

def alloc_vregs(ctx:IselContext, x:UOp) -> UOp|None:
  if x.dtype is dtypes.void: return None
  if (dst:=vdef(x)) is not None:
    if dst.arg.name not in PHYSICAL: return None
    defs = tuple(p for choices in register_choices(x).values() for p in ctx.vreg(x.dtype, choices))
  else:
    writes_sgpr = x.dtype is dtypes.bool or getattr(x.body.arg.code, "func", None) is RDNA3Ops.SMEM
    defs = ctx.vreg(x.dtype, reg_choices(dwords(x), writes_sgpr, 2 if writes_sgpr else 1))
  return UOp.ins(x.body.arg.code, x.src_without_body, x.dtype, *defs)

def extend64(x:UOp, dt:DType) -> UOp:
  if x.dtype.itemsize == 8: return x.bitcast(dt)
  lo = x.cast(i32(x.dtype))
  return pack(lo, const(0) if dtypes.is_unsigned(x.dtype) else lo >> 31, dt=dt)

def byte_offset(idx:UOp, size:int=4, wide:bool=False) -> UOp:
  if is_const(idx): return const(const_val(idx)*size, dtypes.uint64 if wide else dtypes.uint32)
  if wide: idx = extend64(idx, dtypes.uint64)
  elif idx.dtype.itemsize == 8: idx = gep(idx, 0)
  elif idx.dtype.itemsize < 4: idx = idx.cast(i32(idx.dtype))
  return idx << const(size.bit_length()-1, idx.dtype)

def buf_ptr(buf:UOp) -> UOp:
  if buf.op is Ops.AFTER: return buf_ptr(buf.src[0]).after(*buf.src[1:])
  return buf.src[1] if buf.op is Ops.REFPARAM else buf

# global: (vaddr, saddr) with a 64 bit index as a full vaddr and no saddr, lds and scratch: (vaddr, offset, buffer)
def mem_src(idx:UOp, sz:int) -> tuple[UOp, ...]:
  buf, i = idx.src[:2]
  if idx.addrspace is AddrSpace.GLOBAL:
    lo, hi = (const_val(i)*sz,)*2 if is_const(i) else (i.vmin*sz, i.vmax*sz)
    return (byte_offset(i, sz, True) + buf_ptr(buf), NULL_REG) if lo < 0 or hi > 0xffffffff else (byte_offset(i, sz), buf)
  off = 0
  if i.op is Ops.ADD and is_const(i.src[1]) and const_val(i.src[1]) >= 0:
    i, off = i.src[0], const_val(i.src[1])
  return (byte_offset(i, sz), const(off*sz), buf)
def mem_ins(idx:UOp, opcode:str):
  space = {AddrSpace.GLOBAL:"global", AddrSpace.LOCAL:"ds", AddrSpace.REG:"scratch"}[idx.addrspace]
  op = getattr(RDNA3Ops, f"{space}_{opcode}")
  buf = idx.src[0].without_after
  return RDNA3Op(op, glc=1, dlc=1, slc=1) if buf.op in (Ops.PARAM, Ops.REFPARAM) and buf.arg.volatile else op

def load(ctx:IselContext, x:UOp, idx:UOp) -> UOp:
  if (loc:=regbuf(ctx, idx)) is not None:
    buf, reg = loc
    return vcopy(reg[0].after(buf), x.dtype)
  sz, width = nbytes(x), dwords(x)
  kind = "u" if dtypes.is_unsigned(x.dtype) else "i"
  op = mem_ins(idx, f"load_{kind}{8*sz}" if sz < 4 else f"load_b{32*width}")
  dst = ctx.vreg(x.dtype, reg_choices(width), x.shape) if width > 1 else ()
  return UOp.ins(op, mem_src(idx, x.dtype.itemsize), x.dtype, *dst)

def lane(x:UOp, i:int) -> UOp: return x.src[i] if x.op is Ops.STACK else x.index(const(i, dtypes.int32))
def gated_load(idx:UOp, alt:UOp, gate:UOp) -> UOp:
  ld = idx.replace(src=(idx.src[0], gate.where(idx.src[1], const(0, idx.src[1].dtype)), *idx.src[2:])).load()
  if (n:=ld.max_numel()) <= 1: return gate.where(ld, alt)
  return UOp(Ops.STACK, src=tuple(gate.where(lane(ld, i), lane(alt, i)) for i in range(n)))

def store(ctx:IselContext, x:UOp, idx:UOp, val:UOp) -> UOp:
  if (loc:=regbuf(ctx, idx)) is not None:
    buf, reg = loc
    if len(x.src) > 2:
      gate, prev = x.src[2], reg[0].after(buf)
      val = pack(*(gate.where(gep(val, i), gep(prev, i)) for i in range(2)), dt=buf.dtype) if buf.dtype.itemsize == 8 else gate.where(val, prev)
    return UOp(Ops.STACK).after(vcopy(val.after(buf), buf.dtype, *reg))
  return UOp.ins(mem_ins(idx, f"store_b{8*nbytes(val)}"), (*mem_src(idx, x.src[0].dtype.itemsize), val, *x.src[2:3]), dtypes.void)

# ***** 64 bit helpers *****
def gep(u:UOp, idx:int) -> UOp:
  if is_const(u): return const(bitcast(const_val(u), u.dtype, dtypes.uint64) >> 32*idx & 0xffffffff)
  return UOp.ins(PseudoOps.EXTRACT_REG, (u, const(idx)), dtypes.uint32)
def pack(*src: UOp, dt:DType): return UOp.ins(PseudoOps.PACK_REGS, src, dt)

def arith64_ops(op:str, dt:DType, a:UOp, b:UOp, dst:tuple[UOp, ...]=()) -> list[UOp]:
  def v(j:int): return vreg(j, dtypes.uint32, reg_choices(1), name=f"{dst[0].arg.name}_inc") if dst else ()
  a0, a1 = (UOp.ins(PseudoOps.EXTRACT_REG, (a, const(j)), dtypes.uint32, *v(j)) for j in (0, 1)) if dst else (gep(a,0), gep(a,1))
  lo = UOp.ins(ins(f"v_{op}_co_u32"), (a0, gep(b,0)), dtypes.uint32, *v(2))
  hi = UOp.ins(getattr(RDNA3Ops, f"v_{op}_co_ci_u32"), (a1 if dst else a1.after(lo), gep(b,1) if dst else gep(b,1).after(lo)), dtypes.uint32, *v(3))
  return [a0, a1, lo, hi, UOp.ins(PseudoOps.PACK_REGS, (lo, hi), dt, *dst)]

def mad(a:UOp, b:UOp, c:UOp=const(0, dtypes.uint64)) -> UOp: return UOp.ins(RDNA3Ops.v_mad_u64_u32, (a,b,c), dtypes.uint64)
def mul64(x:UOp, a:UOp, b:UOp) -> UOp:
  return mad(gep(a,0), gep(b,0), (mad(gep(a,1), gep(b,0)) << 32) + (mad(gep(a,0), gep(b,1)) << 32)).bitcast(x.dtype)

def f64_to_i64(y:UOp, dt:DType) -> UOp:
  hi = UOp.ins(RDNA3Ops.v_floor_f64_e32, (y.trunc() * const(2**-32, dtypes.double),), dtypes.double)
  return pack((y.trunc() - hi * const(2**32, dtypes.double)).cast(dtypes.uint32), hi.cast(i32(dt)), dt=dt)
def i64_to_f64(x:UOp, sticky:bool=False) -> UOp:
  lo, hi = gep(x, 0), gep(x, 1)
  if sticky:
    big = (hi >= const(0x200000)) if dtypes.is_unsigned(x.dtype) else ((hi + const(0x200000)) >= const(0x400000))
    lo = (big & ((lo & const(0x7ff)) != const(0))).where((lo & const(0xfffff800)) | const(0x800), lo)
  return lo.cast(dtypes.uint32).double() + hi.bitcast(i32(x.dtype)).double() * const(2**32, dtypes.double)

def f64_to_f16(y:UOp) -> UOp:
  lo, hi = gep(y, 0), gep(y, 1)
  sticky = (((hi >> const(20)) & const(0x7ff)) != const(0x7ff)) & ((lo & const(0x1fffffff)) != const(0))
  return pack(sticky.where((lo & const(0xe0000000)) | const(0x20000000), lo), hi, dt=dtypes.double).float().cast(dtypes.half)

# v_rcp is approximate, newton steps r += r*(1-b*r) refine it, div_fixup restores 0/inf/nan
def recip(b:UOp) -> UOp:
  r = UOp.ins(alu_ins(Ops.RECIP, b.dtype), (b,), b.dtype)
  for _ in range(b.dtype.itemsize // 4): r = r.alu(Ops.MULACC, (b * const(-1, b.dtype)).alu(Ops.MULACC, r, const(1, b.dtype)), r)
  return UOp.ins(vins("div_fixup", b.dtype), (r, b, const(1, b.dtype)), b.dtype)

def sqrt64(x:UOp) -> UOp:
  small = (x > 0) & (x < const(2**-512, x.dtype))
  xs = small.where(x * const(2**108, x.dtype), x)
  y = UOp.ins(RDNA3Ops.v_sqrt_f64_e32, (xs,), x.dtype)
  d = (y * const(-1, x.dtype)).alu(Ops.MULACC, y, xs)
  r = ((xs > 0) & (xs < const(float("inf"), x.dtype))).where(d.alu(Ops.MULACC, recip(y) * const(0.5, x.dtype), y), y)
  return small.where(r * const(2**-54, x.dtype), r)

# ***** integer division *****
def mulhi(a:UOp, b:UOp) -> UOp:
  if a.dtype.itemsize == 4: return UOp.ins(RDNA3Ops.v_mul_hi_u32, (a, b), dtypes.uint32)
  def mul(x:UOp, y:UOp) -> UOp: return pack(x * y, mulhi(x, y), dt=dtypes.uint64)
  a0, a1, b0, b1 = gep(a,0), gep(a,1), gep(b,0), gep(b,1)
  t = mul(a1, b0) + mulhi(a0, b0).cast(dtypes.uint64)
  return mul(a1, b1) + (t >> 32) + ((mul(a0, b1) + gep(t, 0).cast(dtypes.uint64)) >> 32)
def flip(v:UOp, s:UOp) -> UOp: return (v ^ s).alu(Ops.SUB, s)

# truncated division: z ~= 2**w/b from a float reciprocal, newton steps square its error, then two correction steps
def idiv(x:UOp, a:UOp, b:UOp) -> UOp:
  u, i = (dtypes.uint64, dtypes.int64) if x.dtype.itemsize == 8 else (dtypes.uint32, dtypes.int32)
  if signed:=dtypes.is_int(x.dtype) and not dtypes.is_unsigned(x.dtype):
    sa, sb = a.cast(i) >> (8*i.itemsize-1), b.cast(i) >> (8*i.itemsize-1)
    a, b, s = flip(a.cast(i), sa), flip(b.cast(i), sb), (sa ^ sb).bitcast(u)
  a, b = a.cast(u), b.cast(u)
  if u is dtypes.uint32: z = (b.float().reciprocal() * (2**32 - 2**10)).cast(u)
  else:
    m = (gep(b,1).float() * 2**32 + gep(b,0).float()).reciprocal() * (2**64 - 2**42)
    t = (m * 2**-32).trunc()
    z = pack((t * -2**32 + m).cast(dtypes.uint32), t.cast(dtypes.uint32), dt=u)
  for _ in range(u.itemsize // 4): z = z + mulhi(z, const(0, i).alu(Ops.SUB, (b * z).bitcast(i)).bitcast(u))
  q = mulhi(a, z)
  r = a.alu(Ops.SUB, q * b)
  for _ in range(2): q, r = (r < b).where(q, q + 1), (r < b).where(r, r.alu(Ops.SUB, b))
  return (flip(q, s) if signed else q).cast(x.dtype)

cast_floats = dtypes.floats + (dtypes.weakfloat,)
dwints = dtypes.int8s + dtypes.int16s + dtypes.int32s
extra_matcher = PatternMatcher([
  (UPat.cvar("c", dtypes.bfloat16), lambda c: UOp.const(c.val if isinstance(c.val, InvalidType) else
    to_storage_scalar(c.val, dtypes.bfloat16), dtypes.uint16).bitcast(dtypes.bfloat16)),
  (UPat(Ops.EXP2, dtypes.double, src=(UPat.var("d"),)), xexp2),
  (UPat(Ops.LOG2, dtypes.double, src=(UPat.var("d"),)), xlog2),
  (UPat(Ops.SUB, dtypes.double, src=(UPat.var("a"), UPat.var("b"))), lambda a,b: a + b * const(-1, dtypes.double)),
  (UPat(Ops.NEG, src=(UPat.var("x"),)), lambda x: const(0, x.dtype).alu(Ops.SUB, x) if not dtypes.is_float(x.dtype) else
    (x.bitcast(u:=dtypes.uints[x.dtype.itemsize.bit_length()-1]) ^ const(1 << (u.itemsize*8-1), u)).bitcast(x.dtype)),
  (UPat(Ops.RECIP, (dtypes.float32, dtypes.double), (UPat.var("b"),)), recip),
  (UPat(Ops.SQRT, dtypes.double, (UPat.var("x"),)), sqrt64),
  (UPat((Ops.TRUNCDIV, Ops.TRUNCMOD), dtypes.ints, (UPat.var("x"), UPat.cvar("d")), name="u"),
    lambda ctx,u,x,d: None if (q:=fast_idiv(ctx, x, d.val)) is None else q if u.op is Ops.TRUNCDIV else x - d*q),
  (UPat(Ops.TRUNCMOD, dtypes.ints, (UPat.var("a"), UPat.var("b"))), lambda a,b: a.alu(Ops.SUB, b * a.alu(Ops.TRUNCDIV, b))),
  (UPat(Ops.TRUNCDIV, dtypes.ints, (UPat.var("a"), UPat.var("b")), name="x"), idiv),
  (UPat(Ops.MAX, dtypes.int64s, src=(UPat.var("a"), UPat.var("b"))), lambda a,b: (a < b).where(b, a)),
  (UPat(Ops.MULACC, dtypes.ints, src=(UPat.var("a"), UPat.var("b"), UPat.var("c"))), lambda a,b,c: a*b + c),
  (UPat.var("a", dtypes.floats)*UPat.var("b")+UPat.var("c"), lambda a,b,c: a.alu(Ops.MULACC, b, c)),
  # **** no bool casting ****
  (UPat.var("x").cast(dtypes.bool), lambda x: x.alu(Ops.CMPEQ, const(1, x.dtype))),
  (UPat.var("y", dtypes.bool).cast(name="x"), lambda y,x: y.where(const(1, x.dtype), const(0, x.dtype))),
]) + pm_manual_bf16_cast + create_non_native_float_pats((dtypes.bfloat16,)) + pm_validate_wmma_rdna3

pre_isel_matcher = PatternMatcher([
  (UPat.cvar("c").cast((dtypes.double,)+dtypes.int64s, name="x"), lambda c,x: vcopy(x)),
  (UPat.var("x", dtypes.ints).cast(dtypes.int64s, name="c"), lambda x,c: extend64(x, c.dtype)),
  # **** casts without a v_cvt route through f64 (int64), f32 (half) or a 32 bit int (8/16 bit ints) ****
  (UPat.var("y", cast_floats).cast(dtypes.int64s, name="x"), lambda y,x: f64_to_i64(y.double(), x.dtype)),
  (UPat.var("y", dtypes.int64s).cast(cast_floats, name="x"), lambda y,x: i64_to_f64(y, x.dtype is not dtypes.double).cast(x.dtype)),
  (UPat.var("y", dtypes.double).cast(dtypes.half), f64_to_f16),
  (UPat.var("y", dtypes.half).cast(name="x"), lambda y,x: y.float().cast(x.dtype) if x.dtype is not dtypes.float else None),
  (UPat.var("y").cast(dtypes.half), lambda y: y.float().half() if y.dtype is not dtypes.float else None),
  (UPat.var("y", cast_floats).cast(dtypes.int8s+dtypes.int16s, name="x"), lambda y,x: y.cast(i32(x.dtype)).cast(x.dtype)),
  (UPat.var("y", dtypes.int8s+dtypes.int16s).cast(cast_floats, name="x"), lambda y,x: y.cast(i32(y.dtype)).cast(x.dtype)),
  # **** buffer pointers stay in sgprs ****
  (UPat(Ops.REFPARAM, src=(UPat.var("s"), ARG_LOAD), name="r"), lambda r,s,x,i: r.replace(src=(s, kernarg(x, i)))),
  (UPat((Ops.INDEX, Ops.SHRINK), name="idx").load(UPat.var("alt"), UPat.var("gate")), gated_load),
  # **** bool mask boundaries ****
  (UPat(Ops.WHERE, dtypes.bool, src=(UPat.var("m"), UPat.var("a"), UPat.var("b"))), lambda m,a,b: (m & a) | (~m & b)),
  (UPat(Ops.LOAD, dtypes.bool, (UPat.var("idx"),)), lambda idx: idx.bitcast(dtypes.uint8).load().eq(const(1, dtypes.uint8))),
  (UPat(Ops.STORE, src=(UPat.var("idx"), UPat.var("val", dtype=dtypes.bool)), allow_any_len=True, name="x"), lambda x,idx,val:
    x.replace(src=(idx.bitcast(dtypes.uint8), val.where(const(1, dtypes.uint8), const(0, dtypes.uint8)), *x.src[2:]))),
  # **** i8/i16/i32 *****
  (UPat(Ops.MUL, (dtypes.int16,dtypes.int32), name="x"), lambda x: recast(x, dtypes.uint32)),
  (UPat(GroupOp.ALU-{Ops.WHERE}, dtypes.int8s, name="x"), lambda x: recast(x, i32(x.dtype))),
  # **** vectors ****
  (UPat(Ops.INDEX, src=(UPat(Ops.STACK, name="v"), UPat.var("i"))), lambda v,i: v.src[const_val(i)] if is_const(i) else None),
  (UPat(Ops.BITCAST, src=(UPat(Ops.STACK, name="v"),), name="x"), lambda v,x:
    UOp(Ops.STACK, src=tuple(s.bitcast(x.dtype) for s in v.src)) if v.dtype.itemsize == x.dtype.itemsize else None),
  # 8 bit STACKs bitcast to u32 are packed four bytes per dword
  (UPat(Ops.BITCAST, dtypes.uint32, src=(UPat(Ops.STACK, dtypes.int8s, name="v"),)), lambda v: UOp(Ops.STACK, src=tuple(
    functools.reduce(operator.or_, [b.bitcast(dtypes.uint8).cast(dtypes.uint32) << const(8*j) for j,b in enumerate(v.src[i:i+4])])
    for i in range(0, len(v.src), 4)))),
  # **** 64 bit decomp ****
  (UPat((Ops.SHR, Ops.SHL), src=(UPat.var("val"), UPat.var("n", dtypes.int64s+(dtypes.double,))), name="x"),
    lambda val,n,x: x.replace(src=(val, n.cast(dtypes.uint32)))),
  (UPat((Ops.AND, Ops.OR, Ops.XOR, Ops.WHERE), dtypes.int64s+(dtypes.double,), name="x"), lambda x: pack(*[UOp(x.op,
    src=tuple(gep(s,i) if s.dtype.itemsize == 8 else s for s in x.src)) for i in range(2)], dt=x.dtype)),
  (UPat(GroupOp.Comparison, src=(UPat(dtype=dwints), UPat()), name="x"), lambda x: recast(x, i32(x.src[0].dtype))),
])

isel_matcher = PatternMatcher([
  # **** bool ****
  (UPat.cvar("x").cast(dtypes.bool), lambda x: UOp.ins(RDNA3Ops.s_mov_b32, (const((1 << 32) - 1 if x.val else 0),), dtypes.bool)),
  (UPat(GroupOp.Comparison|{Ops.AND, Ops.OR, Ops.XOR}, dtypes.bool, (UPat(dtype=dtypes.bool), UPat()), name="x"),
    lambda x: UOp.ins(S_CMP[x.op], x.src[::-1] if x.op is Ops.CMPLT else x.src, dtypes.bool)),
  (UPat(Ops.MUL, dtypes.int64s, (UPat.var("a"), UPat.var("b")), name="x"), mul64),
  (UPat((Ops.ADD, Ops.SUB), dtypes.int64s, (UPat.var("a"), UPat.var("b")), name="x"),
    lambda a,b,x: arith64_ops(x.op.name.lower(), x.dtype, a, b)[-1]),
  # **** general alu ****
  (UPat(GroupOp.Comparison, name="x"), lambda x: UOp.ins(alu_ins(x.op, x.src[0].dtype), x.src, dtypes.bool)),
  (UPat(Ops.SHR, dtypes.sints, name="x"), lambda x: UOp.ins(vins("ashrrev", x.dtype), x.src[::-1], x.dtype)),
  (UPat((Ops.SHL, Ops.SHR), name="x"), lambda x: UOp.ins(ins(f"v_l{x.op.name.lower()}rev_b{8*x.dtype.itemsize}"), x.src[::-1], x.dtype)),
  (UPat(tuple(ALU_NAMES), name="x"), lambda x: UOp.ins(op, x.src, x.dtype) if (op:=alu_ins(x.op, x.dtype)) else None),
  (UPat((Ops.AND, Ops.OR, Ops.XOR), name="x"), lambda x: UOp.ins(ins(f"v_{x.op.name.lower()}_b32"), x.src, x.dtype)),
  (UPat.var("pred").where(UPat.var("a"), UPat.var("b")).named("x"),
    lambda pred,a,b,x: UOp.ins(RDNA3Ops.v_cndmask_b32_e64, (b,a,pred), x.dtype)),
  # **** cast ins ****
  (UPat.var("y", dtypes.int8s+dtypes.int16s).cast(dwints, name="x"), lambda y,x: None if x.dtype.itemsize <= y.dtype.itemsize or is_const(y) else
    UOp.ins(RDNA3Ops.v_bfe_u32 if dtypes.is_unsigned(y.dtype) else RDNA3Ops.v_bfe_i32, (y, const(0), const(8*y.dtype.itemsize)), x.dtype)),
  (UPat.var("y", dtypes.int32s).cast(dtypes.int32s, name="x"), lambda y,x: y.bitcast(x.dtype)),
  (UPat.var("y").cast(name="x"), lambda y,x: UOp.ins(op, (y,), x.dtype)
    if (op:=ins(f"v_cvt_{DT_ISA.get(x.dtype)}_{DT_ISA.get(y.dtype)}", 2 in (x.dtype.itemsize, y.dtype.itemsize))) else None),
  # **** memory ops *****
  (ARG_LOAD, lambda x,i: vcopy(kernarg(x, i))),
  (UPat(Ops.CALL, src=(UPat(Ops.NATIVE, name="n"), UPat(Ops.INDEX, name="idx"), UPat.var("val"))), lambda n,idx,val:
    UOp.ins(getattr(RDNA3Ops, f"global_atomic_add_{DT_ISA[val.dtype]}"), (*mem_src(idx, val.dtype.itemsize), val), dtypes.void)
    if isinstance(n.arg.code, str) and "atomic_fetch_add" in n.arg.code else None),
  # runtime indexed buffers need scratch backing
  (UPat(Ops.BUFFER, name="b"), lambda ctx,b: UOp._buffer(b.max_numel(), b.dtype, b.arg.slot, AddrSpace.LOCAL, name="scratch")
    if b in ctx.indexed_regs else None),
  (UPat((Ops.INDEX, Ops.SHRINK), name="idx").or_bitcasted().store(UPat.var("val"), allow_any_len=True).named("x"), store),
  (UPat((Ops.INDEX, Ops.SHRINK), name="idx").or_bitcasted().load(name="x", allow_any_len=True), load),
  (UPat(Ops.BARRIER, name="x"), lambda x: UOp.ins(RDNA3Ops.s_barrier, x.src, dtypes.void)),
  (UPat(Ops.SPECIAL, name="x"), lambda x: UOp.ins(RDNA3Ops.v_bfe_u32, (VGPR[0], const(10*int(x.arg[-1])), const(10)), dtypes.uint32).cast(x.dtype)
    if x.arg[:-1] == "lidx" else vcopy(WGIDS[int(x.arg[-1])], x.dtype)),
  (UPat(Ops.REFPARAM, name="x"), lambda x: x.src[1]),
  (UPat(Ops.CALL, name="x"), alloc_vregs),
  (UPat(Ops.WMMA, name="x"), lambda ctx,x:
    UOp.ins(WMMA_INS[(x.arg[1], x.dtype)], x.src, x.dtype, *ctx.vreg(x.dtype, reg_choices(8), x.shape))),
  (UPat(Ops.STACK, dtypes.int32s+(dtypes.float32,), name="x"), lambda ctx,x:
    UOp.ins(PseudoOps.PACK_REGS, x.src, x.dtype, *ctx.vreg(x.dtype, reg_choices(len(x.src)), x.shape)) if len(x.shape) == 1 else None),
  # 16 bit STACKs are packed in pairs into u32 registers
  (UPat(Ops.STACK, (dtypes.half, dtypes.bfloat16)+dtypes.int16s, name="v"), lambda v: UOp(Ops.STACK, src=tuple(
    UOp.ins(RDNA3Ops.v_perm_b32, (hi, lo, const(PERM_LO16_HI16)), dtypes.uint32) for lo,hi in zip(v.src[::2], v.src[1::2]+v.src[-1:])))),
])

def lower_range(x:UOp) -> tuple[UOp, list[UOp]]:
  if x.dtype is dtypes.void: return x, [x]
  idx = vcopy(const(0, x.dtype), x.dtype, *vreg(0, x.dtype, vgprs(x.dtype), name=x.key.hex()))
  rng = x.replace(src=x.src+(idx,))
  return idx.after(rng), [idx, rng]

def lower_backedge(x:UOp) -> tuple[UOp, list[UOp]]:
  msk = UOp.ins(RDNA3Ops.s_and_b32, (x.src[2], EXEC_REG), dtypes.uint32, VCC_REG)
  return (br:=UOp.ins(RDNA3Ops.s_cbranch_vccnz, (x.src[1], x.src[0], msk), dtypes.void)), [EXEC_REG, msk, br]

# the exit compare goes before the END, regalloc can reload loop registers right before it
def lower_end(x:UOp, c:UOp) -> tuple[UOp, list[UOp]]:
  ops = arith64_ops("add", c.dtype, c, const(1, c.dtype), regs(c.src[0])) if c.dtype.itemsize == 8 \
    else [UOp.ins(RDNA3Ops.v_add_nc_u32_e32, (const(1), c), c.dtype, *regs(c.src[0]))]
  msk = UOp.ins(RDNA3Ops.v_cmp_gt_u64_e32 if c.dtype.itemsize == 8 else RDNA3Ops.v_cmp_gt_u32_e32, (c.src[1].src[0], ops[-1]), dtypes.void)
  return (end:=x.replace(src=(x.src[0], c.src[1], msk))), [*ops, msk, end]

def imm(x:UOp):
  val = const_val(x)
  if x.dtype not in dtypes.floats: return val
  if x.dtype.itemsize >= 4 and float(val) in dsl.SrcField._FLOAT_ENC: return float(val)
  return bitcast(val, x.dtype, dtypes.uints[x.dtype.itemsize.bit_length()-1])

commutative = {alu_ins(op, dt) for op in (Ops.ADD, Ops.MUL, Ops.MAX) for dt in DT_ISA} - {None} | {
  RDNA3Ops.v_and_b32_e32, RDNA3Ops.v_or_b32_e32, RDNA3Ops.v_xor_b32_e32}

vgpr_operands = {RDNA3Ops.VOP1:(), RDNA3Ops.VOP2:(1,), RDNA3Ops.VOPC:(1,), RDNA3Ops.VOP3:(), RDNA3Ops.GLOBAL:(0, 2),
  RDNA3Ops.DS:(0, 3), RDNA3Ops.SCRATCH:(0, 3)}

# An instruction has one literal dword. Repeated uses of that word can share it.
def operands_to_move(src:list[UOp], vgpr_only:tuple[int, ...]):
  literal = None
  for i,s in enumerate(src):
    if not is_const(s.without_after): continue
    if i in vgpr_only or s.op is Ops.AFTER: yield i; continue
    if not dsl._needs_literal(value:=imm(s)): continue
    word = value & 0xffffffff
    if s.dtype.itemsize <= 4 and literal is None: literal = word
    if s.dtype.itemsize > 4 or word != literal: yield i

def realize_operands(x:UOp):
  op = x.body.arg.code
  if (vgpr_only:=vgpr_operands.get(getattr(op, "func", None))) is None: return None
  src = [s.cast(x.dtype) if s.dtype in dtypes.weaks else s for s in x.src_without_body]
  if op in commutative and is_const(src[1]) and not is_const(src[0]): src.reverse()
  moves = []
  for i in operands_to_move(src, vgpr_only):
    s = src[i]
    src[i] = vcopy(s, s.dtype, *vreg(i, s.dtype, vgprs(s.dtype), name=x.key.hex()))
    moves.append(src[i])
  return (ret:=x.replace(src=(x.body, *src))), [*moves, ret]

# lane at byte offset b of a vector register: move its dword, then shift sub dword lanes down
def extract(x:UOp, vec:UOp, b:int) -> tuple[UOp, list[UOp]]:
  mov = UOp.ins(PseudoOps.EXTRACT_REG, (vec, const(b//4)), x.dtype, *vreg(0, x.dtype, reg_choices(1), name=x.key.hex()))
  if b % 4 == 0: return mov, [mov]
  sh = UOp.ins(RDNA3Ops.v_lshrrev_b32_e32, (const(b%4*8), mov), x.dtype, *vreg(1, x.dtype, reg_choices(1), name=x.key.hex()))
  return sh, [mov, sh]

pre_regalloc_matcher = PatternMatcher([
  (UPat(Ops.INDEX, src=(UPat(Ops.CALL, name="vec"), UPat.var("i")), name="x"), lambda x,vec,i:
    extract(x, vec, const_val(i) * x.dtype.itemsize) if vec.max_numel() > 0 and is_const(i) else None),
  (UPat(Ops.CALL, name="x"), realize_operands),
  (UPat(Ops.RANGE, name="x"), lower_range),
  (UPat(Ops.END, src=(UPat(), UPat(Ops.AFTER, name="c")), name="x"), lower_end),
  (UPat(Ops.BACKEDGE, name="x"), lower_backedge),
])

# VGPRs transfer up to four dwords per scratch instruction. SGPRs transfer through a VGPR, one dword at a time.
def spill_fill(ctx:RDNA3LinearContext, x:UOp) -> tuple[UOp, list[UOp]]:
  store = x.body.arg.code is PseudoOps.SPILL
  rs = tuple(reg_at(x.src[1], i) for i in range(dwords(x.src[1]))) if store else lanes(regs(x)[0])
  step = 1 if (scalar:=is_sgpr(rs[0])) else 4
  ops: list[UOp] = []
  slot = const_val(x.src[-1])
  for i in range(0, len(rs), step):
    r, width, offset = rs[i], min(step, len(rs)-i), slot + 4*i
    addr = (VGPR[0], const(offset), const(0))
    if offset >= 4096:
      ops.append(vcopy(const(offset), dtypes.uint32, ctx.spill_addr))
      addr = (ctx.spill_addr, const(0), const(offset))
    data = ctx.spill_tmp if scalar else r
    if width > 1: data = UOp.param(r.arg.slot, dtypes.uint32, (width,), name=r.arg.name, addrspace=AddrSpace.REG)
    if store:
      if scalar: ops.append(vcopy(r, dtypes.uint32, data))
      ops.append(UOp.ins(getattr(RDNA3Ops, f"scratch_store_b{32*width}"), (*addr, data), dtypes.void))
    else:
      ops.append(UOp.ins(getattr(RDNA3Ops, f"scratch_load_b{32*width}"), addr, dtypes.uint32, data))
      if scalar: ops.append(UOp.ins(RDNA3Ops.v_readfirstlane_b32_e32, (data,), dtypes.uint32, r))
  return x, ops

def buffer_offset(ctx:RDNA3LinearContext, x:UOp, addr:UOp, off:UOp, buf:UOp):
  fmt = getattr(x.body.arg.code, "func", None)
  if fmt not in (RDNA3Ops.DS, RDNA3Ops.SCRATCH): return None
  offset = const_val(off) + ctx.buf_off.get(buf.without_after, 0)
  if fmt is RDNA3Ops.SCRATCH and not -4096 <= offset < 4096:
    add = UOp.ins(RDNA3Ops.v_add_nc_u32_e32, (const(offset), addr), dtypes.uint32, ctx.spill_addr)
    return (ret:=x.replace(src=(x.body, ctx.spill_addr, const(0), buf, *x.src[4:]))), [add, ret]
  return (ret:=x.replace(src=(x.body, addr, const(offset), buf, *x.src[4:]))), [ret]

pm_buffer_offset = PatternMatcher([
  (UPat(Ops.NATIVE).call(UPat.var("addr"), UPat.var("off"), UPat.var("buf"), name="x", allow_any_len=True), buffer_offset),
])

def gated_store(x:UOp, gate:UOp):
  if getattr(x.body.arg.code, "func", None) not in (RDNA3Ops.GLOBAL, RDNA3Ops.DS, RDNA3Ops.SCRATCH): return None
  save = UOp.ins(RDNA3Ops.s_and_saveexec_b32, (gate,), dtypes.uint32, SAVE_EXEC)
  restore = UOp.ins(RDNA3Ops.s_mov_b32, (SAVE_EXEC,), dtypes.uint32, EXEC_REG)
  return (store:=x.replace(src=x.src[:-1])), [save, store, restore]

post_regalloc_matcher = PatternMatcher([
  (UPat.native(PseudoOps.EXTRACT_REG).call(UPat.var("base"), UPat.var("idx"), name="x"), lambda x,base,idx:
    (x, [vcopy(reg_at(base, const_val(idx)), dtypes.uint32, *regs(x))])),
  (UPat.native(PseudoOps.PACK_REGS).call(name="x", allow_any_len=True), lambda x:
    (x, [vcopy(s, dtypes.uint32, reg_at(x, i)) for i,s in enumerate(x.src_without_body)])),
  *[(UPat.native(op).call(name="x", allow_any_len=True), spill_fill) for op in (PseudoOps.SPILL, PseudoOps.FILL)],
  # ***** control flow *****
  (UPat(Ops.RANGE, name="x"),
    lambda x: (x, [x]) if x.dtype is dtypes.void else
      (x, [x, UOp.ins(RDNA3Ops.v_cmp_gt_u64_e32 if x.dtype.itemsize == 8 else RDNA3Ops.v_cmp_gt_u32_e32, (x.src[0], x.src[-1]), dtypes.void),
           UOp.ins(RDNA3Ops.s_cbranch_vccz, (x,), dtypes.void)])),
  (UPat(Ops.END, name="x"), lambda x: (x, [x, UOp.ins(RDNA3Ops.s_cbranch_vccnz, (x.src[1],), dtypes.void)])),
  *[(UPat(Ops.NATIVE).call(*(UPat(),)*n, UPat.var("gate", dtypes.bool), dtype=dtypes.void, name="x"), gated_store) for n in (3, 4)],
  (UPat(Ops.SINK, name="x"), lambda x: (x, [UOp.ins(RDNA3Ops.s_endpgm, (), dtypes.void)])),
  (UPat((Ops.CONST, Ops.CAST, Ops.BITCAST, Ops.AFTER, Ops.BUFFER, Ops.PARAM, Ops.SPECIAL, Ops.STACK, Ops.NOOP), name="x"), lambda x: (x, [])),
])

# (dst, *srcs) field names per encoding, dst is only set when the instruction has a result
ENC_FIELDS: dict[type, tuple[str, ...]] = {RDNA3Ops.SOP1:("sdst", "ssrc0"), RDNA3Ops.SOP2:("sdst", "ssrc0", "ssrc1"), RDNA3Ops.SOPP:("",),
  RDNA3Ops.SMEM:("sdata", "sbase", "offset"), RDNA3Ops.VOP2:("vdst", "src0", "vsrc1"), RDNA3Ops.VOPC:("", "src0", "vsrc1"),
  RDNA3Ops.GLOBAL:("vdst", "addr", "saddr", "data"), RDNA3Ops.SCRATCH:("vdst", "addr", "offset", "", "data"),
  RDNA3Ops.DS:("vdst", "addr", "offset0", "", "data0"),
  **{f:("vdst", "src0") for f in (RDNA3Ops.VOP1, RDNA3Ops.VOP1_SDST)},
  **{f:("vdst", "src0", "src1", "src2") for f in (RDNA3Ops.VOP3, RDNA3Ops.VOP3_SDST, RDNA3Ops.VOP3SD, RDNA3Ops.VOP3P)}}
ENC_FIXED = {RDNA3Ops.SOPP:{"simm16":0}, RDNA3Ops.SMEM:{"sbase":dsl.s[0:1]}, RDNA3Ops.VOP3SD:{"sdst":dsl.VCC_LO}}

def encfield(x:UOp):
  if is_const(x:=x.without_after): return imm(x)
  return dsl.Reg(unwrap(rdef(x)).arg.slot, dwords(x))

def encode(x:UOp):
  op, src = x.body.arg.code, x.src_without_body
  dst, *names = ENC_FIELDS[op.func]
  fields = {n:encfield(s) for n,s in zip(names, src) if n} | ENC_FIXED.get(op.func, {})
  if op in (RDNA3Ops.v_add_co_ci_u32, RDNA3Ops.v_sub_co_ci_u32): fields["src2"] = dsl.VCC_LO
  if op is RDNA3Ops.v_wmma_i32_16x16x16_iu8: fields["neg"] = 3
  if op.func is RDNA3Ops.SCRATCH: fields["sve"] = int(src[0] is not VGPR[0] or not is_const(src[2]))
  if op.func is RDNA3Ops.DS: fields["offset0"], fields["offset1"] = fields["offset0"] & 0xff, fields["offset0"] >> 8
  if x.dtype is not dtypes.void: fields[dst] = encfield(x)
  return op(**fields)

# gfx11 doesn't interlock transcendental results, wait for va_vdst=0
TRANS = {op for name,op in vars(RDNA3Ops).items() if name.startswith(("v_exp_", "v_log_", "v_rcp_", "v_rsq_", "v_sqrt_", "v_sin_", "v_cos_"))}

class RDNA3LinearContext(LinearContext):
  def __init__(self, ren:'ISARenderer', uops:list[UOp], local_size:tuple[int, ...]=()):
    super().__init__(ren, uops, local_size)
    self.max_vgpr = max_vgprs(prod(local_size)) if local_size else 256
    self.spill_addr, self.spill_tmp = VGPR[self.max_vgpr-2], VGPR[self.max_vgpr-1]
    self.buf_off: dict[UOp, int] = {}
    lds, scr = 0, 0
    for b in sorted([u for u in uops if u.op is Ops.BUFFER and u.addrspace is AddrSpace.LOCAL], key=lambda b: b.arg.slot):
      if b.arg.name == "scratch": self.buf_off[b], scr = scr, scr + nbytes(b)
      else: self.buf_off[b], lds = lds, lds + nbytes(b)
    self.stack_size = scr
  def insert_linearized(self, uops:list[UOp]) -> list[UOp]:
    from tinygrad.codegen import line_rewrite
    return line_rewrite(uops, pm_buffer_offset, self) if self.buf_off else uops
  def filter_choices(self, rs:tuple[UOp, ...]) -> tuple[UOp, ...]:
    if self.max_vgpr == 256 or is_sgpr(rs[0]) or len(rs) == 1: return rs
    return tuple(r for r in rs if lanes(r)[-1].arg.slot < 256 + self.max_vgpr - 2)
  # spilled registers get per workitem scratch bytes
  def spill_size(self, r:UOp) -> int: return 4*len(lanes(r))

class RDNA3Renderer(ISARenderer):
  device = "AMD"
  has_shared, shared_max, packed_args, byte_load_widths = True, 65536, True, (16, 8, 4)
  linear_ctx_type = RDNA3LinearContext
  extra_matcher, pre_isel_matcher, isel_matcher = extra_matcher, pre_isel_matcher, isel_matcher
  pre_regalloc_matcher, post_regalloc_matcher = pre_regalloc_matcher, post_regalloc_matcher
  code_for_op = {x: lambda: None for x in ( Ops.SQRT, Ops.LOG2, Ops.EXP2, Ops.SUB, Ops.NEG, Ops.RECIP, Ops.TRUNC, Ops.CMPLT,
                                              Ops.CMPEQ, Ops.CMPNE, Ops.XOR, Ops.SHR, Ops.SHL, Ops.MAX, Ops.AND, Ops.OR)}

  def __init__(self, target: Target):
    if target.arch.split(",")[0] != "gfx1100": raise RuntimeError(f"RDNA3Renderer only supports gfx1100, got {target.arch}")
    super().__init__(target)
    self.tensor_cores = get_amd(target.arch)

  def supported_dtypes(self): return {d for d in super().supported_dtypes() if d not in dtypes.fp8s}
  def spill(self, spill_slot:int, x:UOp) -> UOp: return UOp.ins(PseudoOps.SPILL, (x, const(spill_slot)), dtypes.void)
  def fill(self, spill_slot:int, x:UOp, reg:UOp) -> UOp: return UOp.ins(PseudoOps.FILL, (const(spill_slot),), x.dtype, reg)
  def asm_str(self, uops:list[UOp], function_name:str) -> str: return '\n'.join(str(encode(u)) for u in uops)
  def render(self, uops:list[UOp]) -> str:
    raise RuntimeError(f"Unlowered UOps remain in RDNA3 graph, cannot assemble: {[u.op for u in uops if u.op is not Ops.CALL]}")

  def asm(self, prg:UOp, lin:UOp) -> bytes:
    insts:list[dsl.Inst] = []
    starts, ends, branches, pending, scratch_min = {}, {}, {}, set[int](), 0
    waitcnt, depctr = RDNA3Ops.s_waitcnt(simm16=0), RDNA3Ops.s_waitcnt_depctr(simm16=0x0fff)
    for u in lin.src:
      if u.op is Ops.RANGE: starts[u] = len(insts); continue
      if u.op is Ops.END: ends[u.src[1]] = len(insts); continue
      if u.op is not Ops.CALL: raise RuntimeError(f"cannot assemble {u.op}")
      op = u.body.arg.code
      inst = op if (native:=isinstance(op, dsl.Inst)) else encode(u)
      branch = op in (RDNA3Ops.s_cbranch_vccz, RDNA3Ops.s_cbranch_vccnz)
      if op is RDNA3Ops.s_barrier or pending and (native or branch or any(not pending.isdisjoint(r.indices) for _,r in inst.reg_fields())):
        insts.append(waitcnt)
        pending.clear()
      if branch: branches[len(insts)] = (u.src[1], op)
      insts.append(inst)
      if native: continue
      if op in TRANS: insts.append(depctr)
      if op.func in (RDNA3Ops.SMEM, RDNA3Ops.GLOBAL, RDNA3Ops.DS, RDNA3Ops.SCRATCH) and u.dtype is not dtypes.void:
        pending.update(getattr(inst, "sdata" if op.func is RDNA3Ops.SMEM else "vdst").indices)
      if op.func is RDNA3Ops.SCRATCH and is_const(buf:=u.src_without_body[2]):
        scratch_min = max(scratch_min, max(const_val(u.src_without_body[1]), const_val(buf)) + 16)
    pcs = list(itertools.accumulate((inst.size() for inst in insts), initial=0))
    for i,(loop, op) in branches.items():
      disp = (pcs[(ends if op is RDNA3Ops.s_cbranch_vccz else starts)[loop]] - pcs[i+1]) // 4
      if not -32768 <= disp <= 32767: raise RuntimeError(f"branch displacement {disp} doesn't fit in signed 16 bits")
      insts[i] = op(simm16=disp & 0xffff)
    return assemble_linear(prg, lin.replace(src=tuple(UOp.native(inst).call() for inst in insts)), self.target.arch, (0, 1, 2),
                           scratch_min, max_vgprs(prod(prg.arg.local_size)))
