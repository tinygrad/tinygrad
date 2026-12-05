from __future__ import annotations
# flake8: noqa: E702
import itertools, functools, operator, types
from enum import Enum, auto
from tinygrad.dtype import dtypes, AddrSpace, DType, InvalidType, bitcast, to_storage_scalar
from tinygrad.helpers import Target, unwrap, prod, round_up, ceildiv
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, GroupOp
from tinygrad.renderer.amd.elf import assemble_linear
from tinygrad.codegen.decomp.transcendental import xexp2, xlog2
from tinygrad.codegen.decomp.op import fast_idiv
import tinygrad.renderer.amd.dsl as dsl
import tinygrad.runtime.autogen.amd.rdna3.ins as rdna3_ins
from tinygrad.renderer.isa import IselContext, ISARenderer, LinearContext, PHYSICAL_REGS, vreg, regs, vdef, rdef, register_choices
from tinygrad.renderer.cstyle import create_non_native_float_pats, pm_manual_bf16_cast
from tinygrad.renderer.tc import pm_validate_wmma_rdna3, get_amd

# opcodes print as v_add_f32_e32 and repr as RDNA3Ops.v_add_f32_e32, which evals back to the same opcode in this module
class RDNA3Op(functools.partial):
  def __str__(self): return self.args[0].name.lower()
  def __repr__(self): return f"RDNA3Ops.{self}"
RDNA3Ops = types.SimpleNamespace(**{k:RDNA3Op(v.func, *v.args) if isinstance(v, functools.partial) else v for k,v in vars(rdna3_ins).items()})

ISA_DT = dict(f16=dtypes.float16, f32=dtypes.float32, f64=dtypes.float64, i16=dtypes.int16, i32=dtypes.int32, i64=dtypes.int64,
              u16=dtypes.uint16, u32=dtypes.uint32, u64=dtypes.uint64)
DT_ISA = {v:k for k,v in ISA_DT.items()}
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

SGPR = tuple(UOp.placeholder((1,), dtypes.uint32, i, AddrSpace.REG, name=f"s{i}") for i in range(106))
VGPR = tuple(UOp.placeholder((1,), dtypes.uint32, 256+i, AddrSpace.REG, name=f"v{i}") for i in range(256))
KERNARG_PTR, WGIDS  = SGPR[:2], SGPR[2:5]
# s105 saves exec around gated stores
SREGS, SAVE_EXEC = SGPR[5:105], SGPR[105]
# v0 holds the workitem ids, v254 holds >=4KB scratch offsets, v255 moves spilled sgprs to scratch
VREGS, SPILL_ADDR, SPILL_TMP = VGPR[1:254], VGPR[254], VGPR[255]
VCC_REG = UOp.placeholder((1,), dtypes.uint32, 106, AddrSpace.REG, name="vcc_lo")
NULL_REG = UOp.placeholder((1,), dtypes.uint32, 124, AddrSpace.REG, name="null")
EXEC_REG = UOp.placeholder((1,), dtypes.uint32, 126, AddrSpace.REG, name="exec_lo")
PHYSICAL = {r.arg.name:r for r in SGPR+VGPR+(VCC_REG, NULL_REG, EXEC_REG)}
PHYSICAL_REGS.update(PHYSICAL)

PERM_LO16_HI16 = 0x05040100 # v_perm_b32 byte select: lo half of src1 into [15:0], lo half of src0 into [31:16]

def physical_reg(x:UOp) -> UOp|None: return PHYSICAL.get(x.arg.name)
# each element of a register buffer is its own virtual register
def regbuf(idx:UOp) -> tuple[UOp, tuple[UOp, ...]]:
  buf, i = (idx.src[0], const_val(idx.src[1])) if idx.op is Ops.INDEX else (idx, 0)
  if physical_reg(b:=buf.without_after) is not None: return buf, (b,)
  return buf, vreg(b.arg.slot, b.dtype, vgprs(b.dtype), name=f"buffer{i}")
SLOTS = {r.arg.slot:r for r in SGPR+VGPR}
def reg_at(x:UOp, i:int=0) -> UOp: return SLOTS[unwrap(rdef(x)).arg.slot+i]
def lanes(r:UOp) -> tuple[UOp, ...]: return r.src if r.op is Ops.STACK else (r,)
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

# ***** abi and vregs *****
def special(x:UOp) -> UOp:
  if x.arg[:-1] == 'lidx': return UOp.ins(RDNA3Ops.v_bfe_u32, (VGPR[0], const(10*int(x.arg[-1])), const(10)), dtypes.uint32).cast(x.dtype)
  return vcopy(WGIDS[int(x.arg[-1])], x.dtype)

# packed args are loaded from the kernarg segment into sgprs
ARG_LOAD = UPat(Ops.PARAM).bitcast().index(UPat.var("i")).load(name="x")
def kernarg(x:UOp, i:UOp) -> UOp:
  return UOp.ins(ins(f"s_load_b{32*dwords(x)}"), (KERNARG_PTR[0], const(const_val(i)*x.dtype.itemsize)), x.dtype)

def alloc_vregs(ctx:IselContext, x:UOp) -> UOp|None:
  if x.dtype is dtypes.void: return None
  if (dst:=vdef(x)) is not None:
    if physical_reg(dst) is None: return None
    defs = tuple(p for choices in register_choices(x).values() for p in ctx.vreg(x.dtype, choices))
  else:
    op = x.body.arg.code
    writes_sgpr = (not isinstance(op, PseudoOps) and op.func is RDNA3Ops.SMEM) or x.dtype is dtypes.bool
    defs = ctx.vreg(x.dtype, reg_choices(dwords(x), writes_sgpr, 2 if writes_sgpr else 1))
  return UOp.ins(x.body.arg.code, x.src_without_body, x.dtype, *defs)

def byte_offset(idx:UOp, size:int=4) -> UOp:
  if is_const(idx): return const(const_val(idx)*size, dtypes.int32)
  if idx.dtype.itemsize < 4: idx = idx.cast(i32(idx.dtype))
  return idx << const(size.bit_length()-1, idx.dtype)

# ***** memory ops *****

# global: (vaddr, saddr) with a 64 bit index as a full vaddr and no saddr, lds and scratch: (vaddr, offset, buffer)
def mem_src(idx:UOp, sz:int) -> tuple[UOp, ...]:
  buf, i = idx.src[:2]
  if idx.addrspace is AddrSpace.GLOBAL:
    return (byte_offset(i, sz) + buf.bitcast(i.dtype), NULL_REG) if i.dtype.itemsize == 8 and not is_const(i) else (byte_offset(i, sz), buf)
  off = 0
  if i.op is Ops.ADD and is_const(i.src[1]) and const_val(i.src[1]) >= 0:
    i, off = i.src[0], const_val(i.src[1])
  return (byte_offset(i, sz), const(off*sz), buf)
def mem_op(idx:UOp) -> str: return {AddrSpace.GLOBAL:"global", AddrSpace.LOCAL:"ds", AddrSpace.REG:"scratch"}[idx.addrspace]
# a register buffer indexed at runtime lives in per workitem scratch
def in_regs(ctx:IselContext, idx:UOp) -> bool:
  return idx.addrspace is AddrSpace.REG and (idx.src[0] if idx.op is Ops.INDEX else idx).without_after not in ctx.indexed_regs

def is_volatile(ctx:IselContext, idx:UOp) -> bool:
  return idx.addrspace is AddrSpace.GLOBAL and (b:=idx.src[0].without_after).op is Ops.CALL and len(b.src) == 3 and b.src[2] in ctx.volatile

def load(ctx:IselContext, x:UOp, idx:UOp) -> UOp:
  if in_regs(ctx, idx):
    buf, reg = regbuf(idx)
    return vcopy(reg[0].after(buf), x.dtype)
  width = dwords(x)
  if (sz:=nbytes(x)) < 4: op = getattr(RDNA3Ops, f"{mem_op(idx)}_load_{'iu'[dtypes.is_unsigned(x.dtype)]}{sz*8}")
  else: op = getattr(RDNA3Ops, f"{mem_op(idx)}_load_b{width*32}")
  if is_volatile(ctx, idx): op = RDNA3Op(op.func, *op.args, glc=1, dlc=1, slc=1)
  dst = ctx.vreg(x.dtype, reg_choices(width), x.shape) if width > 1 else ()
  return UOp.ins(op, mem_src(idx, x.dtype.itemsize), x.dtype, *dst)

def lane(x:UOp, i:int) -> UOp: return x.src[i] if x.op is Ops.STACK else x.index(const(i, dtypes.int32))
def gated_load(idx:UOp, alt:UOp, gate:UOp) -> UOp:
  ld = idx.replace(src=(idx.src[0], gate.where(idx.src[1], const(0, idx.src[1].dtype)), *idx.src[2:])).load()
  if (n:=ld.max_numel()) <= 1: return gate.where(ld, alt)
  return UOp(Ops.STACK, src=tuple(gate.where(lane(ld, i), lane(alt, i)) for i in range(n)))

def store(ctx:IselContext, x:UOp, idx:UOp, val:UOp) -> UOp:
  if in_regs(ctx, idx):
    buf, reg = regbuf(idx)
    return UOp(Ops.STACK).after(vcopy(val.after(buf), buf.dtype, *reg))
  op = getattr(RDNA3Ops, f"{mem_op(idx)}_store_b{8 * val.dtype.itemsize * val.max_numel()}")
  if is_volatile(ctx, idx): op = RDNA3Op(op.func, *op.args, glc=1, dlc=1, slc=1)
  # a gate stays the last src, the store is masked by it after regalloc
  return UOp.ins(op, (*mem_src(idx, x.src[0].dtype.itemsize), val, *x.src[2:3]), dtypes.void)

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
def i64_to_f64(x:UOp) -> UOp:
  return gep(x,0).cast(dtypes.uint32).double() + gep(x,1).bitcast(i32(x.dtype)).double() * const(2**32, dtypes.double)

# v_rcp is approximate, newton steps r += r*(1-b*r) refine it, div_fixup restores 0/inf/nan
def recip(b:UOp) -> UOp:
  r = UOp.ins(alu_ins(Ops.RECIP, b.dtype), (b,), b.dtype)
  for _ in range(b.dtype.itemsize // 4):
    r = r.alu(Ops.MULACC, (b * const(-1, b.dtype)).alu(Ops.MULACC, r, const(1, b.dtype)), r)
  return UOp.ins(vins("div_fixup", b.dtype), (r, b, const(1, b.dtype)), b.dtype)

def sqrt64(x:UOp) -> UOp:
  y = UOp.ins(RDNA3Ops.v_sqrt_f64_e32, (x,), x.dtype)
  d = (y * const(-1, x.dtype)).alu(Ops.MULACC, y, x)
  mid = ((x > 0) & (x < const(float("inf"), x.dtype)))
  return mid.where(d.alu(Ops.MULACC, recip(y) * const(0.5, x.dtype), y), y)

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

# ***** composed casts (route through intermediate) *****
def route_cast(y:UOp, x:UOp) -> UOp|None:
  s, d, narrow = y.dtype, x.dtype, dtypes.int8s+dtypes.int16s
  if d in dtypes.int64s and dtypes.is_float(s): return f64_to_i64(y.double(), d)
  if s in dtypes.int64s and dtypes.is_float(d): return i64_to_f64(y).cast(d)
  if dtypes.half in (s, d) and dtypes.float32 not in (s, d): return y.float().cast(d)
  if dtypes.is_float(s) and d in narrow: return y.cast(i32(d)).cast(d)
  if dtypes.is_float(d) and s in narrow: return y.cast(i32(s)).cast(d)
  return None

# **** lowering passes ****
dwints = dtypes.int8s + dtypes.int16s + dtypes.int32s
extra_matcher = PatternMatcher([
  (UPat.cvar("c", dtypes.bfloat16), lambda c: UOp.const(c.val if isinstance(c.val, InvalidType) else
    to_storage_scalar(c.val, dtypes.bfloat16), dtypes.uint16).bitcast(dtypes.bfloat16)),
  # **** expand unsupported instruction forms ****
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
  # **** general casts ****
  (UPat.cvar("c").cast((dtypes.double,)+dtypes.int64s, name="x"), lambda c,x: vcopy(x)),
  (UPat.var("x", dtype=dtypes.ints).cast(dtypes.int64s, name="c"),
    lambda x,c: x.bitcast(c.dtype) if x.dtype in dtypes.int64s else
    pack(y:=x.cast(i32(x.dtype)), const(0) if dtypes.is_unsigned(x.dtype) else y >> 31, dt=c.dtype)),
  # **** casts without a v_cvt route through f64 (int64), f32 (half) or a 32 bit int (8/16 bit ints) ****
  (UPat.var("y").cast(name="x"), route_cast),
  # **** buffer pointers stay in sgprs ****
  (UPat(Ops.REFPARAM, src=(UPat.var("s"), ARG_LOAD), name="r"), lambda r,s,x,i: r.replace(src=(s, kernarg(x, i)))),
  # **** gated loads ****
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
  # *** int8 alu *****
  (UPat(GroupOp.Comparison, src=(UPat(dtype=dwints), UPat()), name="x"), lambda x: recast(x, i32(x.src[0].dtype))),
])

isel_matcher = PatternMatcher([
  # **** bool ****
  (UPat.cvar("x").cast(dtypes.bool), lambda x: UOp.ins(RDNA3Ops.s_mov_b32, (const((1 << 32) - 1 if x.val else 0),), dtypes.bool)),
  (UPat(GroupOp.Comparison|{Ops.AND, Ops.OR, Ops.XOR}, dtypes.bool, (UPat(dtype=dtypes.bool), UPat()), name="x"),
    lambda x: UOp.ins(S_CMP[x.op], x.src[::-1] if x.op is Ops.CMPLT else x.src, dtypes.bool)),
  # **** 64 bit non-native alu ****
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
  # **** general/ABI ****
  (UPat(Ops.BARRIER, name="x"), lambda x: UOp.ins(RDNA3Ops.s_barrier, x.src, dtypes.void)),
  (UPat(Ops.SPECIAL, name="x"), special),
  (UPat(Ops.REFPARAM, name="x"), lambda x: x.src[1]),
  (UPat(Ops.CALL, name="x"), alloc_vregs),
  (UPat(Ops.WMMA, name="x"), lambda ctx,x:
    UOp.ins(WMMA_INS[(x.arg[1], x.dtype)], x.src, x.dtype, *ctx.vreg(x.dtype, reg_choices(8), x.shape))),
  # **** stack ****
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

commutative = {alu_ins(op, dt) for op in (Ops.ADD, Ops.MUL, Ops.MAX) for dt in ISA_DT.values()} - {None} | {
  RDNA3Ops.v_and_b32_e32, RDNA3Ops.v_or_b32_e32, RDNA3Ops.v_xor_b32_e32}

vgpr_operands = {RDNA3Ops.VOP1:(), RDNA3Ops.VOP2:(1,), RDNA3Ops.VOPC:(1,), RDNA3Ops.VOP3:(), RDNA3Ops.GLOBAL:(0, 2),
  RDNA3Ops.DS:(0, 3), RDNA3Ops.SCRATCH:(0, 3)}
def literal(s:UOp) -> int|None: return v & 0xffffffff if is_const(s) and dsl._needs_literal(v:=imm(s)) else None

# consts in vgpr only operands, consts ordered by an AFTER, 64 bit literals and all but one distinct 32 bit literal get moved to a vgpr
def realize_operands(x:UOp):
  if isinstance(op:=x.body.arg.code, PseudoOps) or (reg_only:=vgpr_operands.get(op.func)) is None: return None
  src = [s.cast(x.dtype) if s.dtype in dtypes.weaks else s for s in x.src_without_body]
  if op in commutative and is_const(src[1]) and not is_const(src[0]): src.reverse()
  lit = next((l for i,s in enumerate(src) if i not in reg_only and s.dtype.itemsize <= 4 and (l:=literal(s)) is not None), None)
  moves = {i:vcopy(s, s.dtype, *vreg(i, s.dtype, vgprs(s.dtype), name=x.key.hex())) for i,s in enumerate(src)
           if is_const(s) and (i in reg_only or (l:=literal(s)) is not None and (s.dtype.itemsize > 4 or l != lit))
           or s.op is Ops.AFTER and is_const(s.without_after)}
  return (ret:=x.replace(src=(x.body, *[moves.get(i, s) for i,s in enumerate(src)]))), [*moves.values(), ret]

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

def spill_addr(off:int) -> tuple[list[UOp], tuple[UOp, ...]]:
  if off < 4096: return [], (VGPR[0], const(off), const(0))
  return [UOp.ins(RDNA3Ops.v_mov_b32_e32, (const(off),), dtypes.uint32, SPILL_ADDR)], (SPILL_ADDR, const(0), const(off))
def wide(rs:tuple[UOp, ...]) -> UOp:
  return rs[0] if len(rs) == 1 else UOp.param(rs[0].arg.slot, dtypes.uint32, (len(rs),), name=rs[0].arg.name, addrspace=AddrSpace.REG)

# vgprs move to scratch at most 4 dwords at a time, sgprs (uniform) go through SPILL_TMP one dword at a time
# NOTE: for simplification we dont spill sgprs to vgprs yet, everything goes to scratch
def spill_regs(x:UOp) -> tuple[UOp, list[UOp]]:
  slot, val = const_val(x.src[-1]), x.src[1]
  rs, ops = tuple(reg_at(val, i) for i in range(dwords(val))), []
  if is_sgpr(rs[0]):
    for i,r in enumerate(rs):
      pre, addr = spill_addr(slot+4*i)
      ops += [*pre, UOp.ins(RDNA3Ops.v_mov_b32_e32, (r,), dtypes.uint32, SPILL_TMP),
              UOp.ins(RDNA3Ops.scratch_store_b32, (*addr, SPILL_TMP), dtypes.void)]
  else:
    for i in range(0, len(rs), 4):
      pre, addr = spill_addr(slot+4*i)
      op = getattr(RDNA3Ops, f"scratch_store_b{32*len(rs[i:i+4])}")
      ops += [*pre, UOp.ins(op, (*addr, wide(rs[i:i+4])), dtypes.void)]
  return x, ops

def fill_regs(x:UOp) -> tuple[UOp, list[UOp]]:
  slot, rs, ops = const_val(x.src[-1]), lanes(regs(x)[0]), []
  if is_sgpr(rs[0]):
    for i,r in enumerate(rs):
      pre, addr = spill_addr(slot+4*i)
      ops += [*pre, UOp.ins(RDNA3Ops.scratch_load_b32, addr, dtypes.uint32, SPILL_TMP),
              UOp.ins(RDNA3Ops.v_readfirstlane_b32_e32, (SPILL_TMP,), dtypes.uint32, r)]
  else:
    for i in range(0, len(rs), 4):
      pre, addr = spill_addr(slot+4*i)
      op = getattr(RDNA3Ops, f"scratch_load_b{32*len(rs[i:i+4])}")
      ops += [*pre, UOp.ins(op, addr, dtypes.uint32, wide(rs[i:i+4]))]
  return x, ops

# a store with a gate src runs with exec masked by the gate
def masked_store(x:UOp) -> tuple[UOp, list[UOp]]|None:
  if isinstance(op:=x.body.arg.code, PseudoOps) or op.func not in (RDNA3Ops.GLOBAL, RDNA3Ops.DS, RDNA3Ops.SCRATCH): return None
  if (gate:=x.src[-1]).dtype is not dtypes.bool: return None
  save = UOp.ins(RDNA3Ops.s_and_saveexec_b32, (gate,), dtypes.uint32, SAVE_EXEC)
  restore = UOp.ins(RDNA3Ops.s_mov_b32, (SAVE_EXEC,), dtypes.uint32, EXEC_REG)
  return x, [save, x.replace(src=x.src[:-1]), restore]

post_regalloc_matcher = PatternMatcher([
  # ***** packed register pseudo ops ******
  (UPat(Ops.CALL, src=(UPat(), UPat.var("base"), UPat.var("idx")), name="x"), lambda x,base,idx:
    (x, [UOp.ins(RDNA3Ops.v_mov_b32_e32, (reg_at(base, const_val(idx)),), dtypes.uint32, *regs(x))])
    if x.body.arg.code == PseudoOps.EXTRACT_REG else None),
  (UPat(Ops.CALL, name="x"), lambda x:
    (x, [UOp.ins(RDNA3Ops.v_mov_b32_e32, (s,), dtypes.uint32, reg_at(x, i)) for i,s in enumerate(x.src_without_body)])
    if x.body.arg.code == PseudoOps.PACK_REGS else None),
  # **** spill/fill scratch op expansions *****
  (UPat(Ops.CALL, name="x"), lambda x: spill_regs(x) if x.body.arg.code is PseudoOps.SPILL else None),
  (UPat(Ops.CALL, name="x"), lambda x: fill_regs(x) if x.body.arg.code is PseudoOps.FILL else None),
  # ***** control flow *****
  (UPat(Ops.RANGE, name="x"),
    lambda x: (x, [x]) if x.dtype is dtypes.void else
      (x, [x, UOp.ins(RDNA3Ops.v_cmp_gt_u64_e32 if x.dtype.itemsize == 8 else RDNA3Ops.v_cmp_gt_u32_e32, (x.src[0], x.src[-1]), dtypes.void),
           UOp.ins(RDNA3Ops.s_cbranch_vccz, (x,), dtypes.void)])),
  (UPat(Ops.END, name="x"), lambda x: (x, [x, UOp.ins(RDNA3Ops.s_cbranch_vccnz, (x.src[1],), dtypes.void)])),
  (UPat(Ops.CALL, dtypes.void, name="x"), masked_store),
  # ***** other *****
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
  if op.func is RDNA3Ops.SCRATCH: fields["sve"] = int(src[0] is SPILL_ADDR or not is_const(src[2]))
  if op.func is RDNA3Ops.DS: fields["offset0"], fields["offset1"] = fields["offset0"] & 0xff, fields["offset0"] >> 8
  if x.dtype is not dtypes.void: fields[dst] = encfield(x)
  return op(**fields)

class RDNA3LinearContext(LinearContext):
  def __init__(self, ren:'ISARenderer', uops:list[UOp]):
    super().__init__(ren, uops)
    self.stack_size = sum(nbytes(u) for u in uops if u.op is Ops.BUFFER and u.addrspace is AddrSpace.LOCAL and u.arg.name == "scratch")
  # spilled registers get per workitem scratch bytes
  def spill_size(self, r:UOp) -> int: return 4*len(lanes(r))
  def assign_spill_slot(self, r:UOp) -> int:
    slot = self.stack_size
    self.stack_size += self.spill_size(r)
    return slot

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
    insts:list[tuple[UOp|None, dsl.Inst]] = []
    starts, ends, out, lds, scr, scratch = {}, {}, list[UOp](), dict[UOp, int](), dict[UOp, int](), 0
    # lds and scratch buffers are laid out in slot order, spills go after the scratch buffers
    for b in sorted([u for u in prg.src[0].toposort() if u.op is Ops.BUFFER and u.addrspace is AddrSpace.LOCAL], key=lambda b: b.arg.slot):
      d = scr if b.arg.name == "scratch" else lds
      d[b] = sum(map(nbytes, d))
    spills = sum(map(nbytes, scr))
    WAITCNT = RDNA3Ops.s_waitcnt(simm16=0)
    pending:set[int] = set()
    def regs(inst, names=None):
      return {r for n,f in inst._fields if not isinstance(f, dsl.FixedBitField) and (names is None or n in names)
              and isinstance(v:=getattr(inst, n), dsl.Reg) for r in range(v.offset, v.offset+v.sz)}
    for u in lin.src:
      if u.op is Ops.RANGE: starts[u] = len(insts); continue
      if u.op is Ops.END: ends[u.src[1]] = len(insts); continue
      if u.op is not Ops.CALL: raise RuntimeError(f"cannot assemble {u.op}")
      if isinstance(u.body.arg.code, dsl.Inst):
        if pending: insts.append((None, WAITCNT)); pending.clear()
        insts.append((None, u.body.arg.code)); continue
      if (op:=u.body.arg.code) is RDNA3Ops.s_barrier: insts.append((None, WAITCNT)); pending.clear()
      if op.func in (RDNA3Ops.DS, RDNA3Ops.SCRATCH):
        addr, off, buf, *data = u.src_without_body
        if is_const(buf): scratch = max(scratch, max(const_val(off), const_val(buf)) + 16 - spills)
        base = lds[buf.without_after] if op.func is RDNA3Ops.DS else scr.get(buf.without_after, 0)
        u = u.replace(src=(u.body, addr, const(const_val(off) + base), buf, *data))
      inst = encode(u)
      if pending and (op in (RDNA3Ops.s_cbranch_vccz, RDNA3Ops.s_cbranch_vccnz) or pending & regs(inst)):
        insts.append((None, WAITCNT)); pending.clear()
      insts.append((u, inst))
      if op.func in (RDNA3Ops.SMEM, RDNA3Ops.GLOBAL, RDNA3Ops.DS, RDNA3Ops.SCRATCH) and u.dtype is not dtypes.void:
        pending |= regs(inst, ("sdata",) if op.func is RDNA3Ops.SMEM else ("vdst",))
    # in CU mode a workgroup's waves share the 1536 vgprs (24 granular) of 2 simds, a workgroup that doesn't fit faults the gpu
    threads = prod(prg.arg.local_size)
    nvgpr = max((r-255 for _,inst in insts for r in regs(inst) if 256 <= r < 512), default=0)
    if round_up(nvgpr, 24) * ceildiv(ceildiv(threads, 32), 2) > 1536: raise RuntimeError(f"{nvgpr} vgprs don't fit {threads} threads")
    pcs = list(itertools.accumulate((inst.size() for _,inst in insts), initial=0))
    for call,inst in insts:
      if call is not None and call.body.arg.code in (RDNA3Ops.s_cbranch_vccz, RDNA3Ops.s_cbranch_vccnz):
        target = pcs[ends[call.src[1]] if call.body.arg.code is RDNA3Ops.s_cbranch_vccz else starts[call.src[1]]]
        inst = call.body.arg.code(simm16=((target-pcs[len(out)+1])//4)&0xffff)
      out.append(UOp.native(inst).call())
    # the elf sizes the private segment from a scratch buffer in the sink
    if scratch:
      buf = UOp.placeholder((scratch,), dtypes.uint8, -1, AddrSpace.LOCAL, name="scratch")
      prg = prg.replace(src=(prg.src[0].replace(src=prg.src[0].src + (buf,)), *prg.src[1:]))
    return assemble_linear(prg, lin.replace(src=tuple(out)), self.target.arch, (0, 1, 2))
