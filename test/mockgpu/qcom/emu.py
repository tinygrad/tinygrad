import array, hashlib, itertools, math, pathlib, struct
from dataclasses import dataclass
from typing import Any
from tinygrad.codegen import to_program, to_program_config
from tinygrad.device import Device
from tinygrad.dtype import DType, dtypes, AddrSpace
from tinygrad.helpers import Context, DEV, dedup, diskcache_get, diskcache_put, getbits
from tinygrad.renderer import TinyELF
from tinygrad.runtime.autogen import mesa
from tinygrad.uop.ops import UOp, Ops, KernelInfo
from test.mockgpu import lifter
from test.mockgpu.lifter import CFGRegion, emit_instruction, cfg_regions, emu_loop_active

NREGS, A0, P0, INVALID_REG, MAX_LOCAL = 64 * 4, 61 * 4, 62 * 4, 63 * 4, 1024
NCONSTS, MAX_IMGS, IMG_META, MAX_CALLS = 4096, 1024, 5, 16
HALF_TYPES = (mesa.TYPE_F16, mesa.TYPE_U16, mesa.TYPE_S16, mesa.TYPE_U8, mesa.TYPE_U8_32)
FLOAT_IMMS = [0.0, 0.5, 1.0, 2.0, math.e, math.pi, 1/math.pi, math.log(2), math.log2(math.e), math.log10(2), math.log2(10), 4.0]
REG_INIT = 0 # tests set garbage here to catch reads of unwritten regs

FMAD_OPS = {mesa.OPC_MAD_F32, mesa.OPC_MAD_F16, mesa.OPC_ADD_F, mesa.OPC_MUL_F}
FMISC_OPS = {mesa.OPC_MIN_F, mesa.OPC_MAX_F, mesa.OPC_SIGN_F, mesa.OPC_ABSNEG_F, mesa.OPC_FLOOR_F, mesa.OPC_TRUNC_F, mesa.OPC_SEL_F32,
             mesa.OPC_CMPS_F, mesa.OPC_CMPV_F}
INT_OPS = {mesa.OPC_ADD_U, mesa.OPC_ADD_S, mesa.OPC_SUB_U, mesa.OPC_SUB_S, mesa.OPC_AND_B, mesa.OPC_OR_B, mesa.OPC_XOR_B, mesa.OPC_NOT_B,
           mesa.OPC_SHL_B, mesa.OPC_SHR_B, mesa.OPC_ASHR_B, mesa.OPC_GETBIT_B, mesa.OPC_MUL_S24, mesa.OPC_MUL_U24, mesa.OPC_MULL_U,
           mesa.OPC_MADSH_M16, mesa.OPC_MADSH_U16, mesa.OPC_MAD_U16, mesa.OPC_MAD_S24, mesa.OPC_SEL_B32, mesa.OPC_SEL_B16, mesa.OPC_SEL_S32,
           mesa.OPC_SEL_S16, mesa.OPC_SHRM, mesa.OPC_SHRG, mesa.OPC_SHLG, mesa.OPC_SHLM, mesa.OPC_ANDG, mesa.OPC_MIN_U, mesa.OPC_MIN_S,
           mesa.OPC_MAX_U, mesa.OPC_MAX_S, mesa.OPC_ABSNEG_S, mesa.OPC_CLZ_B, mesa.OPC_SAD_S32, mesa.OPC_CMPS_U, mesa.OPC_CMPV_U,
           mesa.OPC_CMPS_S, mesa.OPC_CMPV_S}
FLOAT_OPS, ALU_OPS = FMAD_OPS | FMISC_OPS, FMAD_OPS | FMISC_OPS | INT_OPS
SIGNED_IOPS = {mesa.OPC_ADD_S, mesa.OPC_SUB_S, mesa.OPC_MIN_S, mesa.OPC_MAX_S, mesa.OPC_ABSNEG_S,
               mesa.OPC_ASHR_B, mesa.OPC_SEL_S32, mesa.OPC_SEL_S16, mesa.OPC_SAD_S32, mesa.OPC_CMPS_S, mesa.OPC_CMPV_S}
CMPS = {mesa.OPC_CMPS_F, mesa.OPC_CMPS_U, mesa.OPC_CMPS_S, mesa.OPC_CMPV_F, mesa.OPC_CMPV_U, mesa.OPC_CMPV_S}
CMPV = {mesa.OPC_CMPV_F, mesa.OPC_CMPV_U, mesa.OPC_CMPV_S}
CAT2_1SRC = {mesa.OPC_SIGN_F, mesa.OPC_ABSNEG_F, mesa.OPC_FLOOR_F, mesa.OPC_TRUNC_F, mesa.OPC_ABSNEG_S, mesa.OPC_NOT_B, mesa.OPC_CLZ_B}
BITWISE = {mesa.OPC_AND_B, mesa.OPC_OR_B, mesa.OPC_XOR_B, mesa.OPC_NOT_B}
CAT3_HALF = {mesa.OPC_MAD_F16, mesa.OPC_SEL_B16, mesa.OPC_SEL_S16}
SFU_OPS = {mesa.OPC_RCP, mesa.OPC_RSQ, mesa.OPC_LOG2, mesa.OPC_EXP2, mesa.OPC_SIN, mesa.OPC_SQRT}
BRANCHES = {mesa.OPC_JUMP, mesa.OPC_BR, mesa.OPC_BRAO, mesa.OPC_BRAA, mesa.OPC_PREDT, mesa.OPC_PREDF}
JUMPS = BRANCHES | {mesa.OPC_CALL}
CTRL_OPS = BRANCHES | {mesa.OPC_NOP, mesa.OPC_PREDE, mesa.OPC_END, mesa.OPC_CALL, mesa.OPC_RET}
NO_BODY = CTRL_OPS - {mesa.OPC_CALL, mesa.OPC_RET} | {mesa.OPC_BAR, mesa.OPC_FENCE}
ERRS = ["", "relative const out of range", "out of bounds local access", "out of bounds private access", "texture is not bound",
        "IBO is not bound", "call stack overflow", "ret without call"]

def sext(x:int, n:int) -> int: return x - (1 << n) if x & (1 << (n - 1)) else x

class Field:
  def __init__(self, lo:int, hi:int|None=None): self.lo, self.hi = lo, lo if hi is None else hi
  def __get__(self, i:"Inst", owner=None) -> int: return getbits(i.word, self.lo, self.hi)

@dataclass(frozen=True)
class Src:
  kind:str
  val:int
  half:bool = False
  absneg:int = 0
  rpt:bool = False

def multisrc(x:int, half:bool, rpt:int) -> Src:
  absneg = getbits(x, 14, 15)
  if getbits(x, 11, 13) == 0b000: return Src("r", getbits(x, 0, 7), half, absneg, bool(rpt))
  if getbits(x, 10, 13) == 0b0011 and not half: return Src("rel", sext(getbits(x, 0, 9), 10), half, absneg)
  if getbits(x, 11, 12) == 0b10: return Src("c", getbits(x, 0, 10), half, absneg, bool(rpt))
  if getbits(x, 11, 13) == 0b100: return Src("i", sext(getbits(x, 0, 10), 11), half, absneg)
  if getbits(x, 11, 13) == 0b101:
    f, u = ("e", "H") if getbits(x, 10, 10) else ("f", "I")
    return Src("i", struct.unpack("<" + u, struct.pack("<" + f, FLOAT_IMMS[getbits(x, 0, 9)]))[0], half, absneg)
  raise NotImplementedError(f"multisrc encoding {x:#x}")

def cat3src(x:int, half:bool, immed:int, rpt:int, neg:int) -> Src:
  if getbits(x, 11, 12) == 0b00: return Src("r", getbits(x, 0, 7), half, neg, bool(rpt))
  if getbits(x, 12, 12): return Src("i", getbits(x, 0, 11), half, neg) if immed else Src("c", getbits(x, 0, 10), half, neg, bool(rpt))
  raise NotImplementedError(f"cat3 source encoding {x:#x}")

class Inst:
  cat, opc, repeat = Field(61, 63), Field(55, 58), 0
  srcs:list[Src]
  target:int
  def __init__(self, pc:int, word:int):
    self.pc, self.word = pc, word
    self.op, self.iterations = self.cat << 7 | self.opc, self.repeat + 1
  def error(self) -> NotImplementedError:
    return NotImplementedError(f"pc {self.pc}: {mesa.opc_t.get(self.op, self.op)} is not emulated {self.word:#x}")

class Cat0(Inst):
  immed, brtype, inv2, comp2 = Field(0, 31), Field(37, 39), Field(45), Field(46, 47)
  opc_hi, inv1, comp1 = Field(49), Field(52), Field(53, 54)
  def __init__(self, pc:int, word:int):
    super().__init__(pc, word)
    self.op = mesa.OPC_BR + self.brtype if (self.opc_hi, self.opc) == (0, 1) else self.opc_hi << 4 | self.opc
    self.target = pc + sext(self.immed, 32)
    if self.op not in CTRL_OPS: raise self.error()

class Cat1(Inst):
  dst, repeat, src_r, dst_type, dst_rel = Field(32, 39), Field(40, 41), Field(43), Field(46, 48), Field(49)
  src_type, src_mode, round, multi = Field(50, 52), Field(53, 54), Field(55, 56), Field(57, 58)
  def __init__(self, pc:int, word:int):
    super().__init__(pc, word)
    half = self.src_type in HALF_TYPES
    if (self.multi, self.dst_rel) == (0b10, 0):
      self.op, self.iterations = mesa.OPC_SWZ + self.repeat, 1 # swz, gat and sct share this encoding
      if self.op != mesa.OPC_SWZ: raise self.error()
      self.srcs, self.dst2 = [Src("r", getbits(word, 0, 7), half), Src("r", getbits(word, 8, 15), half)], getbits(word, 16, 23)
      return
    self.op = mesa.OPC_MOV
    if self.dst_rel or self.multi or self.src_mode == 0b11 or self.round > 1: raise self.error()
    if self.src_mode == 0b00:
      if getbits(word, 11, 11):
        if not getbits(word, 10, 10) or half: raise self.error()
        self.srcs = [Src("rel", sext(getbits(word, 0, 9), 10))]
      else: self.srcs = [Src("r", getbits(word, 0, 7), half, rpt=bool(self.src_r))]
    elif self.src_mode == 0b01: self.srcs = [Src("c", getbits(word, 0, 10), half, rpt=bool(self.src_r))]
    else: self.srcs = [Src("i", getbits(word, 0, 31), half)]

class Cat2(Inst):
  dst, repeat, sat, src1_r, dst_conv, ei = Field(32, 39), Field(40, 41), Field(42), Field(43), Field(46), Field(47)
  cond, src2_r, full, opc = Field(48, 50), Field(51), Field(52), Field(53, 58)
  def __init__(self, pc:int, word:int):
    super().__init__(pc, word)
    if self.op not in ALU_OPS or (self.op in CMPS and self.cond >= 6): raise self.error()
    if self.ei or (self.sat and self.op not in CMPS and self.op not in FLOAT_OPS): raise self.error()
    self.dst_half = (not self.full) ^ bool(self.dst_conv)
    self.srcs = [multisrc(getbits(word, 0, 15), not self.full, self.src1_r)]
    if self.op not in CAT2_1SRC: self.srcs.append(multisrc(getbits(word, 16, 31), not self.full, self.src2_r))

class Cat3(Inst):
  src1, alt, src1_neg, src2_r = Field(0, 12), Field(13), Field(14), Field(15)
  src3, src3_r, src2_neg, src3_neg = Field(16, 28), Field(29), Field(30), Field(31)
  dst, repeat, sat_full, src1_r, dst_conv, src2 = Field(32, 39), Field(40, 41), Field(42), Field(43), Field(46), Field(47, 54)
  cond = 0
  def __init__(self, pc:int, word:int):
    super().__init__(pc, word)
    self.op += 8 * self.alt
    if self.op not in ALU_OPS: raise self.error()
    half = not self.sat_full if self.alt else self.op in CAT3_HALF
    self.sat, self.dst_half = 0 if self.alt else self.sat_full, half ^ bool(self.dst_conv)
    if self.op == mesa.OPC_MAD_U16: self.dst_half = not self.dst_conv
    if self.sat and self.op not in FLOAT_OPS: raise self.error()
    self.srcs = [cat3src(self.src1, half, self.alt, self.src1_r, self.src1_neg), Src("r", self.src2, half, self.src2_neg, bool(self.src2_r)),
                 cat3src(self.src3, half, self.alt, self.src3_r, self.src3_neg)]

class Cat4(Inst):
  dst, repeat, sat, src_r, dst_conv, full, opc = Field(32, 39), Field(40, 41), Field(42), Field(43), Field(46), Field(52), Field(53, 58)
  def __init__(self, pc:int, word:int):
    super().__init__(pc, word)
    if self.op not in SFU_OPS: raise self.error()
    self.dst_half, self.srcs = (not self.full) ^ bool(self.dst_conv), [multisrc(getbits(word, 0, 15), not self.full, self.src_r)]

class Cat5(Inst):
  full, src1, tex, dst = Field(0), Field(1, 8), Field(25, 31), Field(32, 39)
  src3, desc_mode, wrmask, type, flags, opc = Field(21, 28), Field(29, 31), Field(40, 43), Field(44, 46), Field(48, 52), Field(54, 58)
  def __init__(self, pc:int, word:int):
    super().__init__(pc, word)
    self.s2en = self.flags == 0b01000 and self.desc_mode == 0
    if self.op != mesa.OPC_ISAM or (self.flags and not self.s2en) or not self.full: raise self.error()

class Load(Inst):
  off, addr, size, dst, type, opc = Field(1, 13), Field(14, 21), Field(24, 31), Field(32, 39), Field(49, 51), Field(54, 58)
  reg_off:tuple[int, int, int]|None = None
  def __init__(self, pc:int, word:int):
    super().__init__(pc, word)
    self.offset = sext(self.off, 13)
    if not self.size: raise self.error()

class Store(Inst):
  val, off_hi, size, off_lo, dst_off = Field(1, 8), Field(9, 13), Field(24, 31), Field(32, 39), Field(40)
  addr, type, opc = Field(41, 48), Field(49, 51), Field(54, 58)
  reg_off:tuple[int, int, int]|None = None
  def __init__(self, pc:int, word:int):
    super().__init__(pc, word)
    self.offset = sext(self.off_hi << 8 | self.off_lo, 13) if self.dst_off else 0
    if not self.size: raise self.error()

class Ldg(Load):
  size, src2, src2_add, src2_shift, has_src2 = Field(24, 26), Field(1, 8), Field(9, 10), Field(12, 13), Field(22)
  def __init__(self, pc:int, word:int):
    super().__init__(pc, word)
    if not getbits(word, 0, 0) or getbits(word, 52, 53) or (self.has_src2 and getbits(word, 11, 11)): raise self.error()
    if self.has_src2: self.offset, self.reg_off = 0, (self.src2, self.src2_shift, self.src2_add)

class Stg(Store):
  size, src2_add, src2_shift, has_src2 = Field(24, 26), Field(9, 10), Field(12, 13), Field(52)
  def __init__(self, pc:int, word:int):
    super().__init__(pc, word)
    if not getbits(word, 23, 23) or getbits(word, 53, 53) or (self.has_src2 and getbits(word, 11, 11)): raise self.error()
    if self.has_src2: self.offset, self.reg_off = 0, (self.off_lo, self.src2_shift, self.src2_add)

class Ibo(Inst):
  mode, bindless, d_minus_one, typed, type_size_minus_one, opc = Field(6, 7), Field(8), Field(9, 10), Field(11), Field(12, 13), Field(14, 19)
  has_offset, coord, val, ssbo, type = Field(23), Field(24, 31), Field(32, 39), Field(41, 48), Field(49, 51)
  def __init__(self, pc:int, word:int):
    super().__init__(pc, word)
    self.ncomp = self.type_size_minus_one + 1
    if self.op != mesa.OPC_STIB or self.mode or self.bindless or self.has_offset or not self.typed or self.d_minus_one != 1:
      raise self.error()

class Cat7(Inst):
  def __init__(self, pc:int, word:int):
    super().__init__(pc, word)
    if self.op not in (mesa.OPC_BAR, mesa.OPC_FENCE): raise self.error()

CATS = {0: Cat0, 1: Cat1, 2: Cat2, 3: Cat3, 4: Cat4, 5: Cat5, 7: Cat7}
CAT6 = {mesa.OPC_LDG: Ldg, mesa.OPC_STG: Stg, mesa.OPC_LDL: Load, mesa.OPC_LDP: Load, mesa.OPC_STL: Store, mesa.OPC_STP: Store}

def decode_inst(pc:int, word:int) -> Inst:
  cat = getbits(word, 61, 63)
  # a6xx ibo form of cat6, opcode in bits 14-19 instead of 54-58
  if cat == 6 and getbits(word, 52, 53) == 0b10 and getbits(word, 20, 22) == 0b110: return Ibo(pc, word)
  cls = CAT6.get(6 << 7 | getbits(word, 54, 58)) if cat == 6 else CATS.get(cat)
  if cls is None: raise NotImplementedError(f"pc {pc}: cat{cat} is not emulated {word:#x}")
  return cls(pc, word)

@dataclass(frozen=True)
class Image:
  addr:int
  width:int
  height:int
  pitch:int
  f16:bool

@dataclass(frozen=True)
class Dispatch:
  """What a lifted program depends on. consts, textures and ibos are runtime data passed to run."""
  code:bytes
  local_size:tuple[int, ...]
  groups:tuple[int, ...]
  localid_reg:int = INVALID_REG
  wgid_reg:int = INVALID_REG
  lmem_size:int = 0
  pvt_size:int = 0
  n_tex:int = 0
  n_ibo:int = 0
  demote:bool = False
  entry:int = 0
  merged:bool = False

I32, U32, U16, U8, U64, I64 = dtypes.int32, dtypes.uint32, dtypes.uint16, dtypes.uint8, dtypes.uint64, dtypes.int64
F32, F64, F16, I8, I16 = dtypes.float32, dtypes.float64, dtypes.half, dtypes.int8, dtypes.int16
def _c(v:int|float|bool, dt:DType=U32) -> UOp: return UOp.const(v, dt)
def _ci(v:int) -> UOp: return UOp.const(v, I32)
TRUE = _c(True, dtypes.bool)
def _all1(half:bool) -> UOp: return _c(0xFFFF, U16) if half else _c(0xFFFFFFFF)
def _fu(half:bool) -> tuple[DType, DType]: return (F16, U16) if half else (F32, U32)
def _ftz_u(u:UOp, half:bool) -> UOp:
  sign, tiny = (0x8000, 0x0400) if half else (0x80000000, 0x00800000)
  return ((u & (sign - 1)) < tiny).where(u & sign, u)
def _cnan_u(u:UOp, half:bool) -> UOp:
  sign, inf, qnan = (0x8000, 0x7C00, 0x7E00) if half else (0x80000000, 0x7F800000, 0x7FC00000)
  return ((u & (sign - 1)) > inf).where(qnan, u)
def _cov(v_f64:UOp, half:bool, rne:bool=False) -> UOp:
  fdt, udt = _fu(half)
  ru = (r:=v_f64.cast(fdt)).bitcast(udt)
  if not rne: ru = (r.cast(F64).abs() > v_f64.abs()).where(ru - 1, ru)
  return _ftz_u(ru, True) if half else ru
def _clz_u(u:UOp) -> UOp:
  bits = u.dtype.itemsize * 8
  x, n = u, _c(0, u.dtype)
  for s in (8, 4, 2, 1) if bits == 16 else (16, 8, 4, 2, 1):
    z = (x & (((1 << s) - 1) << (bits - s))).eq(0)
    n, x = z.where(n + s, n), z.where(x << s, x)
  return u.eq(0).where((1 << bits) - 1, n) # clz(0) is -1 on ir3
def _fminmax(a:UOp, b:UOp, half:bool, is_max:bool) -> UOp:
  fdt, udt = _fu(half)
  zres = ((a.bitcast(udt) & b.bitcast(udt)) if is_max else (a.bitcast(udt) | b.bitcast(udt))).bitcast(fdt)
  return a.ne(a).where(b, b.ne(b).where(a, (a.eq(0.0) & b.eq(0.0)).where(zres, ((a > b) if is_max else (a < b)).where(a, b))))
def _sat_pack(fv:UOp, half:bool, sat:int, dst_half:bool) -> UOp:
  if sat: fv = fv.ne(fv).where(fv, (fv < 0.0).where(0.0, (fv > 1.0).where(1.0, fv)))
  if dst_half: return fv.bitcast(U16).cast(U32) if half else _cov(fv.cast(F64), True).cast(U32)
  return fv.cast(F32).bitcast(U32) if half else fv.bitcast(U32)

# a wave is the whole workgroup: registers are laid out [reg * n + lane], every body loops the lanes whose pc is its block's
R = UOp.param(-1, U32, NREGS * MAX_LOCAL, name="r")
H = UOp.param(-1, U16, NREGS * MAX_LOCAL, name="h")
PCS = UOp.param(-1, I32, MAX_LOCAL, name="pcs")
WAVE = UOp.param(-1, I32, 2, name="wave") # lane count and the pc of the block running
CALLS = UOp.param(-1, I32, (MAX_CALLS + 1) * MAX_LOCAL, name="calls") # per lane: depth, then the return stack
VMEM, VMEM16, VMEM32 = UOp.param(-1, U8, 1 << 48, name="vmem"), UOp.param(-1, U16, 1 << 47, name="vmem16"), UOp.param(-1, U32, 1 << 46, name="vmem32")
CONSTS, LMEM, ERR = UOp.param(-1, U32, NCONSTS, name="consts"), UOp.param(-1, U8, 1 << 16, name="lmem"), UOp.param(-1, I32, 2, name="err")
TEXM, IBOM = UOp.param(-1, U64, MAX_IMGS * IMG_META, name="texm"), UOp.param(-1, U64, MAX_IMGS * IMG_META, name="ibom")
TAKEN, FALL, BPC = [UOp.variable(name, 0, 0xFFFFFFFF, U32) for name in ("taken", "fall", "bpc")]
COND_TAKEN, COND_NOT_TAKEN, UNCOND = range(3)
def _pvt(d:Dispatch) -> UOp: return UOp.param(-1, U8, max(d.pvt_size, 1) * MAX_LOCAL, name="pvt")

Path = tuple[str|int, ...]
def _value(i:Inst, k:int, path:Path, add:int=0, it:bool=False) -> int:
  v:Any = i
  for p in path: v = v[p] if isinstance(p, int) else getattr(v, p)
  return v + add + (k if it else 0)

class _Instruction:
  """Lowers iteration k of an instruction to a body run by every lane whose pc is the block's. Numbers that vary between instances
  (registers, immediates, offsets, pc) are dynamic params recorded as a path into the instruction, so instances share one body."""
  def __init__(self, i:Inst, d:Dispatch, k:int=0):
    self.i, self.d, self.k = i, d, k
    self.stores:list[UOp] = []
    self.loads:list[UOp] = []
    self.dynamic:dict[UOp, tuple[Path, int, bool]] = {} # path, offset, whether the iteration number adds to it
    self.n_lanes = WAVE.index(_ci(0)).load()
    self.lane = UOp.range(self.n_lanes, 0, dtype=dtypes.int)
    self.exec_mask = PCS.index(self.lane).load().eq(WAVE.index(_ci(1)).load())

  def _dynamic(self, path:Path, add:int=0, it:bool=False) -> UOp:
    for p, kind in self.dynamic.items():
      if kind == (path, add, it): return p
    p = UOp.variable(f"v{len(self.dynamic)}", 0, 0xFFFFFFFF, U32)
    self.dynamic[p] = (path, add, it)
    return p
  def ridx(self, reg:UOp) -> UOp: return reg * self.n_lanes + self.lane
  # a load comes after the store before it and a store after the loads before it: swz reads both halves of a merged register, then writes them
  def ld(self, buf:UOp, idx:UOp) -> UOp:
    self.loads.append(ret:=buf.after(*self.stores[-1:]).index(idx).load())
    return ret
  def st(self, buf:UOp, idx:UOp, v:UOp, gate:UOp=TRUE) -> None:
    self.stores.append(buf.after(*self.stores[-1:], *self.loads).index(idx.valid(self.exec_mask & gate)).store(v))
    self.loads = []
  def err(self, cond:UOp, msg:str) -> None:
    do = cond & self.ld(ERR, _ci(0)).eq(0)
    self.st(ERR, _ci(1), self._dynamic(("pc",)).bitcast(I32), do)
    self.st(ERR, _ci(0), _ci(ERRS.index(msg)), do)

  def rreg(self, path:Path, add:int=0, it:bool=False, half:bool=False) -> UOp:
    reg = self._dynamic(path, add, it).bitcast(I32)
    if not half or _value(self.i, self.k, path, add, it) >= A0:
      v = self.ld(R, self.ridx(reg.minimum(NREGS - 1)))
      return v.cast(U16) if half else v
    if not self.d.merged: return self.ld(H, self.ridx(reg))
    return (self.ld(R, self.ridx(reg >> 1)) >> ((reg & 1).bitcast(U32) * 16)).cast(U16)
  def wreg(self, path:Path, add:int, half:bool, v:UOp, it:bool=False) -> None:
    reg = self._dynamic(path, add, it).bitcast(I32)
    if not half or _value(self.i, self.k, path, add, it) >= A0: return self.st(R, self.ridx(reg.minimum(NREGS - 1)), v.cast(U32))
    if not self.d.merged: return self.st(H, self.ridx(reg), v.cast(U16))
    idx, sh = self.ridx(reg >> 1), (reg & 1).bitcast(U32) * 16
    self.st(R, idx, (self.ld(R, idx) & ((0xFFFF << sh) ^ 0xFFFFFFFF)) | ((v.cast(U32) & 0xFFFF) << sh))
  def wdst(self, half:bool, v:UOp) -> None: self.wreg(("dst",), 0, half, v, it=True)

  def src(self, j:int, half:bool, is_float:bool=False) -> UOp:
    s, path, udt = self.i.srcs[j], ("srcs", j, "val"), U16 if half else U32
    if s.kind == "r": return self.rreg(path, 0, s.rpt, half)
    if s.kind == "i": return self._dynamic(path).cast(udt)
    if s.kind == "rel":
      idx = self.ld(R, self.ridx(_ci(A0))).bitcast(I32) + self._dynamic(path).bitcast(I32)
      self.err((idx < 0) | (idx >= NCONSTS), "relative const out of range")
      return self.ld(CONSTS, idx.clamp(0, NCONSTS - 1)).cast(udt)
    c = self._dynamic(path, 0, s.rpt).bitcast(I32)
    # without demotion two half consts share a slot, with it each half const has its own slot holding it as fp32
    if half and not self.d.demote: return (self.ld(CONSTS, (c >> 1).minimum(NCONSTS - 1)) >> ((c & 1).bitcast(U32) * 16)).cast(U16)
    v = self.ld(CONSTS, c.minimum(NCONSTS - 1))
    if not half: return v
    return v.bitcast(F32).cast(F16).bitcast(U16) if is_float else v.cast(U16)
  def fsrc(self, j:int, half:bool) -> UOp:
    u, absneg = self.src(j, half, True), self.i.srcs[j].absneg
    if absneg & 2: u = u & (0x7FFF if half else 0x7FFFFFFF)
    if absneg & 1: u = u ^ (0x8000 if half else 0x80000000)
    return _ftz_u(u, half).bitcast(_fu(half)[0])
  def isrc(self, j:int, half:bool, signed:bool, bitwise:bool) -> UOp:
    u, absneg = self.src(j, half), self.i.srcs[j].absneg
    if signed and absneg & 2: u = (u.bitcast(I16 if half else I32) < 0).where(0 - u, u)
    if absneg & 1: u = (u ^ _all1(half)) if bitwise else 0 - u
    return u

  def alu(self, i:Cat2|Cat3) -> None:
    half = i.srcs[0].half
    (fdt, udt), sdt = _fu(half), I16 if half else I32
    is_float = i.op in FLOAT_OPS
    srcs = [self.fsrc(j, half) if is_float else self.isrc(j, half, i.op in SIGNED_IOPS, i.op in BITWISE) for j in range(len(i.srcs))]
    if i.op in CMPS:
      x, y = (srcs[0].bitcast(sdt), srcs[1].bitcast(sdt)) if i.op in (mesa.OPC_CMPS_S, mesa.OPC_CMPV_S) else (srcs[0], srcs[1])
      out = [x < y, (x < y) | x.eq(y), x > y, (x > y) | x.eq(y), x.eq(y), x.ne(y)][i.cond].cast(udt)
      if i.sat: out = out ^ 1 # (sat) inverts a compare on hardware, the closed compiler's sin relies on it
      return self.wdst(i.dst_half, ((0 - out) if i.op in CMPV else out).cast(U32))
    if is_float:
      if i.op in FMAD_OPS:
        a, b, c = (srcs[0], _c(1.0, fdt), srcs[1]) if i.op == mesa.OPC_ADD_F else (*srcs, _c(-0.0, fdt)) if i.op == mesa.OPC_MUL_F else srcs
        fu = _ftz_u((_ftz_u((a * b).bitcast(udt), half).bitcast(fdt) + c).bitcast(udt), half)
      else:
        a, b, c = srcs + [_c(0.0, fdt)] * (3 - len(srcs))
        tr = a.cast(F64).trunc()
        fout = {mesa.OPC_MIN_F: _fminmax(a, b, half, False), mesa.OPC_MAX_F: _fminmax(a, b, half, True), mesa.OPC_ABSNEG_F: a,
                mesa.OPC_SIGN_F: a.ne(a).where(0.0, (a > 0.0).where(1.0, (a < 0.0).where(-1.0, a))),
                mesa.OPC_FLOOR_F: (a.cast(F64) < tr).where(tr - 1.0, tr).cast(fdt), mesa.OPC_TRUNC_F: tr.cast(fdt),
                mesa.OPC_SEL_F32: ((b > 0.0) | b.eq(0.0)).where(a, c)}[i.op]
        fu = _ftz_u(fout.bitcast(udt), half)
      if i.op != mesa.OPC_SEL_F32: fu = _cnan_u(fu, half)
      return self.wdst(i.dst_half, _sat_pack(fu.bitcast(fdt), half, i.sat, i.dst_half))
    au, bu, cu = srcs + [_c(0, udt)] * (3 - len(srcs))
    ai, bi = au.bitcast(sdt), bu.bitcast(sdt)
    sh, sha = bu & (udt.itemsize * 8 - 1), au & (udt.itemsize * 8 - 1)
    a32, b32, c32 = au.cast(U32), bu.cast(U32), cu.cast(U32)
    ms24 = (((a32 & 0xFFFFFF) ^ 0x800000) - 0x800000) * (((b32 & 0xFFFFFF) ^ 0x800000) - 0x800000)
    madsh = (((a32 & 0xFFFF) * (b32 >> 16)) << 16) + c32
    out = {
      mesa.OPC_ADD_U: au + bu, mesa.OPC_ADD_S: au + bu, mesa.OPC_SUB_U: au - bu, mesa.OPC_SUB_S: au - bu, mesa.OPC_AND_B: au & bu,
      mesa.OPC_OR_B: au | bu, mesa.OPC_XOR_B: au ^ bu, mesa.OPC_NOT_B: au ^ _all1(half), mesa.OPC_SHL_B: au << sh, mesa.OPC_SHR_B: au >> sh,
      mesa.OPC_ASHR_B: (ai >> sh.bitcast(sdt)).bitcast(udt), mesa.OPC_GETBIT_B: (au >> sh) & 1, mesa.OPC_MUL_S24: ms24,
      mesa.OPC_MUL_U24: (a32 & 0xFFFFFF) * (b32 & 0xFFFFFF), mesa.OPC_MULL_U: (a32 & 0xFFFF) * (b32 & 0xFFFF),
      mesa.OPC_MADSH_M16: madsh, mesa.OPC_MADSH_U16: madsh, mesa.OPC_MAD_U16: (a32 & 0xFFFF) * (b32 & 0xFFFF) + c32,
      mesa.OPC_MAD_S24: ms24 + c32, mesa.OPC_SEL_B32: bu.ne(0).where(au, cu), mesa.OPC_SEL_B16: bu.ne(0).where(au, cu),
      mesa.OPC_SEL_S32: (bi >= 0).where(au, cu), mesa.OPC_SEL_S16: (bi >= 0).where(au, cu),
      mesa.OPC_SHRM: (bu >> sha) & cu, mesa.OPC_SHRG: (bu >> sha) | cu, mesa.OPC_SHLG: (bu << sha) | cu, mesa.OPC_SHLM: (bu << sha) & cu,
      mesa.OPC_ANDG: (bu & au) | cu, mesa.OPC_MIN_U: (au < bu).where(au, bu), mesa.OPC_MIN_S: (ai < bi).where(au, bu),
      mesa.OPC_MAX_U: (au > bu).where(au, bu), mesa.OPC_MAX_S: (ai > bi).where(au, bu), mesa.OPC_ABSNEG_S: au, mesa.OPC_CLZ_B: _clz_u(au),
      mesa.OPC_SAD_S32: au + bu + cu}[i.op].cast(U32)
    if half and not i.dst_half and i.op in SIGNED_IOPS: out = out.cast(U16).bitcast(I16).cast(I32).bitcast(U32)
    self.wdst(i.dst_half, out)

  def sfu(self, i:Cat4) -> None:
    half = i.srcs[0].half
    x = self.fsrc(0, half).cast(F64)
    y = {mesa.OPC_RCP: 1.0 / x, mesa.OPC_RSQ: 1.0 / x.sqrt(), mesa.OPC_LOG2: x.log2(), mesa.OPC_EXP2: x.exp2(),
         mesa.OPC_SIN: x.sin(), mesa.OPC_SQRT: x.sqrt()}[i.op].cast(F32)
    yu = _cov(y.cast(F64), True) if half else _ftz_u(y.bitcast(U32), False)
    self.wdst(i.dst_half, _sat_pack(_cnan_u(yu, half).bitcast(_fu(half)[0]), half, i.sat, i.dst_half))

  def mov(self, i:Cat1) -> None:
    src_t, dst_t = i.src_type, i.dst_type
    src_half, dst_half = src_t in HALF_TYPES, dst_t in HALF_TYPES
    if i.op == mesa.OPC_SWZ:
      v0, v1 = self.src(0, src_half).cast(U32), self.src(1, src_half).cast(U32)
      self.wreg(("dst",), 0, dst_half, v0)
      return self.wreg(("dst2",), 0, dst_half, v1)
    raw = self.src(0, src_half, src_t == mesa.TYPE_F16).cast(U32)
    if src_t == dst_t and src_t not in (mesa.TYPE_U8, mesa.TYPE_U8_32): return self.wdst(dst_half, raw)
    sb, si = raw.cast(U8).bitcast(I8), raw.cast(U16).bitcast(I16)
    floats = [raw.cast(U16).bitcast(F16).cast(F64), raw.bitcast(F32).cast(F64)]
    ints = [(raw & 0xFFFF).cast(I64), raw.cast(I64), si.cast(I64), raw.bitcast(I32).cast(I64), sb.cast(I64), sb.cast(I64)]
    if dst_t < mesa.TYPE_U16: out = _cov((floats + [x.cast(F64) for x in ints])[src_t], dst_t == mesa.TYPE_F16, i.round == 1).cast(U32)
    elif src_t < mesa.TYPE_U16:
      lo, hi = {mesa.TYPE_U16: (0, 0xFFFF), mesa.TYPE_U32: (0, 0xFFFFFFFF), mesa.TYPE_S16: (-0x8000, 0x7FFF),
                mesa.TYPE_S32: (-0x80000000, 0x7FFFFFFF), mesa.TYPE_U8: (0, 0xFF), mesa.TYPE_U8_32: (-0x80, 0x7F)}[dst_t]
      f = floats[src_t].ne(floats[src_t]).where(0.0, floats[src_t])
      out = (f < lo).where(float(lo), (f > hi).where(float(hi), f.trunc())).cast(I64).cast(U32)
    else: out = ints[src_t - mesa.TYPE_U16].cast(U32)
    if dst_t == mesa.TYPE_U8: out = out & 0xFF
    elif dst_t == mesa.TYPE_U8_32: out = out.cast(U8).bitcast(I8).cast(U16).cast(U32)
    self.wdst(dst_half, out)

  def mem(self, i:Load|Store) -> None:
    is_ld, half = isinstance(i, Load), i.type in HALF_TYPES
    esz, data = 1 if i.type in (mesa.TYPE_U8, mesa.TYPE_U8_32) else 2 if half else 4, ("dst",) if is_ld else ("val",)
    addr = self.rreg(("addr",))
    if i.op in (mesa.OPC_LDG, mesa.OPC_STG):
      gaddr = (addr.cast(U64) | (self.rreg(("addr",), 1).cast(U64) << 32)) + self._dynamic(("offset",)).bitcast(I32).cast(I64).bitcast(U64)
      if i.reg_off is not None:
        _, shift, add = i.reg_off
        gaddr = gaddr + ((self.rreg(("reg_off", 0)).cast(U64) << shift) + add) * esz
      buf, ok, base = VMEM, TRUE, gaddr.cast(I64)
    else:
      off = addr.bitcast(I32) + self._dynamic(("offset",)).bitcast(I32)
      local = i.op in (mesa.OPC_LDL, mesa.OPC_STL)
      ok = (off >= 0) & (off + esz * i.size <= (self.d.lmem_size if local else self.d.pvt_size))
      buf, base = (LMEM, off) if local else (_pvt(self.d), self.lane * max(self.d.pvt_size, 1) + off)
      # ldp past the private size reads 0 (the closed compiler emits some with a pvtmem 0 header, hardware runs them)
      if local or not is_ld: self.err(ok.logical_not(), "out of bounds local access" if local else "out of bounds private access")
    for comp in range(i.size):
      if is_ld:
        v = _c(0)
        for b in range(esz): v = v | (self.ld(buf, (base + (comp * esz + b)).valid(ok & self.exec_mask)).cast(U32) << (8 * b))
        if i.type == mesa.TYPE_U8_32: v = v.cast(U8).bitcast(I8).cast(U16).cast(U32)
        self.wreg(data, comp, half, v)
      else:
        v = self.rreg(data, comp, half=half).cast(U32)
        for b in range(esz): self.st(buf, base + (comp * esz + b), ((v >> (8 * b)) & 0xFF).cast(U8), ok)

  def img(self, meta:UOp, idx:UOp) -> list[UOp]: return [self.ld(meta, idx * IMG_META + j) for j in range(IMG_META)]

  def isam(self, i:Cat5) -> None:
    t_idx = self.rreg(("src3",), half=True).cast(I32) if i.s2en else self._dynamic(("tex",)).bitcast(I32)
    oob = (t_idx < 0) | (t_idx >= self.d.n_tex)
    addr, w, h, pitch, f16 = self.img(TEXM, t_idx.clamp(0, max(self.d.n_tex - 1, 0)))
    tx, ty = self.rreg(("src1",)).cast(U64), self.rreg(("src1",), 1).cast(U64)
    ok, elem, is16 = oob.logical_not() & (tx < w) & (ty < h), ty * pitch + tx * 4, f16.ne(0)
    dst_f16 = i.type == mesa.TYPE_F16
    channels = [ch for ch in range(4) if i.wrmask >> ch & 1]
    for j, ch in enumerate(channels):
      fv = is16.where(self.ld(VMEM16, ((addr >> 1) + elem + ch).cast(I64).valid(self.exec_mask & ok & is16)).bitcast(F16).cast(F32),
                      self.ld(VMEM32, ((addr >> 2) + elem + ch).cast(I64).valid(self.exec_mask & ok & is16.logical_not())).bitcast(F32))
      self.wreg(("dst",), j, dst_f16, fv.cast(F16).bitcast(U16).cast(U32) if dst_f16 else fv.bitcast(U32))
    self.err(oob, "texture is not bound")

  def stib(self, i:Ibo) -> None:
    if i.ssbo >= self.d.n_ibo: return self.err(TRUE, "IBO is not bound")
    addr, w, h, pitch, f16 = self.img(IBOM, self._dynamic(("ssbo",)).bitcast(I32))
    ix, iy = self.rreg(("coord",)).cast(U64), self.rreg(("coord",), 1).cast(U64)
    ok, elem, is16 = (ix < w) & (iy < h), iy * pitch + ix * 4, f16.ne(0)
    for comp in range(i.ncomp):
      vf = self.rreg(("val",), comp, half=True).bitcast(F16).cast(F32) if i.type == mesa.TYPE_F16 else self.rreg(("val",), comp).bitcast(F32)
      self.st(VMEM16, ((addr >> 1) + elem + comp).cast(I64), vf.cast(F16).bitcast(U16), ok & is16)
      self.st(VMEM32, ((addr >> 2) + elem + comp).cast(I64), vf.bitcast(U32), ok & is16.logical_not())

  def call(self) -> None:
    base = self.lane * (MAX_CALLS + 1)
    depth = self.ld(CALLS, base)
    ovf = depth >= MAX_CALLS
    self.err(ovf, "call stack overflow")
    self.st(CALLS, base + depth + 1, self._dynamic(("pc",), 1).bitcast(I32), ovf.logical_not())
    self.st(CALLS, base, ovf.where(depth, depth + 1))

  def ret(self) -> None:
    base = self.lane * (MAX_CALLS + 1)
    depth = self.ld(CALLS, base)
    self.err(depth <= 0, "ret without call")
    self.st(CALLS, base, (depth - 1).maximum(0))

  def lower(self) -> UOp:
    i = self.i
    if isinstance(i, Cat5): self.isam(i)
    elif isinstance(i, Ibo): self.stib(i)
    elif isinstance(i, (Cat2, Cat3)): self.alu(i)
    elif isinstance(i, Cat4): self.sfu(i)
    elif isinstance(i, Cat1): self.mov(i)
    elif isinstance(i, (Load, Store)): self.mem(i)
    elif i.op == mesa.OPC_CALL: self.call()
    else: self.ret()
    return UOp.sink(UOp.group(*self.stores).end(self.lane))

SEM_ATTRS = ("op", "dst_half", "sat", "cond", "src_type", "dst_type", "round", "type", "size", "wrmask", "s2en", "ncomp")
REG_ATTRS = {Cat1: ("dst", "dst2"), Cat2: ("dst",), Cat3: ("dst",), Cat4: ("dst",), Cat5: ("dst", "src1", "src3"), Load: ("dst", "addr"),
             Store: ("val", "addr"), Ibo: ("val", "coord")}

def _semantic_key(i:Inst, k:int, d:Dispatch) -> tuple:
  """Everything the lowering of iteration k decides on. Registers only matter for being past a0, the rest of the numbers are dynamic."""
  span = [k] if isinstance(i, (Cat1, Cat2, Cat3, Cat4)) else range(max(i.size if isinstance(i, (Load, Store)) else 1, 4))
  regs = next((a for c, a in REG_ATTRS.items() if isinstance(i, c)), ())
  ctx = d.pvt_size if i.op in (mesa.OPC_LDP, mesa.OPC_STP) else d.lmem_size if i.op in (mesa.OPC_LDL, mesa.OPC_STL) else \
        d.n_tex if isinstance(i, Cat5) else i.ssbo >= d.n_ibo if isinstance(i, Ibo) else None
  return (type(i).__name__, tuple(getattr(i, a, None) for a in SEM_ATTRS), d.merged, d.demote, ctx,
          tuple((s.kind, s.half, s.absneg, s.rpt, tuple(s.val + (j if s.rpt else 0) >= A0 for j in span) if s.kind == "r" else None)
                for s in getattr(i, "srcs", ())),
          tuple(tuple(getattr(i, a) + j >= A0 for j in span) if hasattr(i, a) else None for a in regs),
          None if not isinstance(i, (Load, Store)) or i.reg_off is None else (i.reg_off[0] >= A0, *i.reg_off[1:]))

def _bind(call:UOp, vals:dict[UOp, int]) -> UOp:
  return call.replace(src=(call.body, *(_c(vals[b] & 0xFFFFFFFF) if b in vals else b for b in call.src_without_body)))

def _name(prefix:str, key:tuple) -> str: return f"{prefix}_{hashlib.sha256(repr(key).encode()).hexdigest()[:12]}"

instruction_cache:dict[tuple, tuple[UOp, dict[UOp, tuple[Path, int, bool]]]] = {}
def instruction_calls(i:Inst, d:Dispatch) -> list[UOp]:
  """One CALL per (rpt) iteration, its instance values bound as constants. Instructions with the same semantics share a body."""
  if i.op in NO_BODY: return []
  calls = []
  for k in range(i.iterations):
    if (cached:=instruction_cache.get(key:=_semantic_key(i, k, d))) is None:
      ins = _Instruction(i, d, k)
      # the name is part of tinygrad's program cache key, so an equal body needs an equal name
      name = _name(f"qcom_{mesa.opc_t[i.op].removeprefix('OPC_').lower()}", key)
      cached = instruction_cache[key] = (emit_instruction(ins.lower().replace(arg=KernelInfo(name))), ins.dynamic)
    call, dynamic = cached
    calls.append(_bind(call, {p: _value(i, k, *kind) for p, kind in dynamic.items()}))
  return calls

branch_cache:dict[tuple, UOp] = {}
def branch_call(last:Inst, d:Dispatch, succs:dict[int, int]) -> UOp:
  """Moves the block's lanes to their next block's pc, or out of the wave."""
  if last.op == mesa.OPC_RET: key:tuple = ("ret",)
  elif len(succs) == 2 and isinstance(last, Cat0): key = ("cond", last.op, last.comp1, last.inv1, last.comp2, last.inv2)
  else: key = ("jump",) if succs else ("end",)
  if (call:=branch_cache.get(key)) is None:
    ins = _Instruction(last, d)
    def p(comp:int) -> UOp: return R.index(ins.ridx(_ci(P0 + comp))).load().ne(0)
    if key[0] == "ret":
      base = ins.lane * (MAX_CALLS + 1)
      target = CALLS.index(base + CALLS.index(base).load() + 1).load()
    elif key[0] == "cond":
      _, op, comp1, inv1, comp2, inv2 = key
      b1, b2 = (p(comp) ^ bool(inv) for comp, inv in ((comp1, inv1), (comp2, inv2)))
      taken = {mesa.OPC_PREDT: p(0).logical_not(), mesa.OPC_PREDF: p(0), mesa.OPC_BR: b1, mesa.OPC_BRAO: b1 | b2, mesa.OPC_BRAA: b1 & b2}[op]
      target = taken.where(TAKEN.bitcast(I32), FALL.bitcast(I32))
    else: target = TAKEN.bitcast(I32) if key[0] == "jump" else _ci(-1)
    # after an error every lane exits, so a bad ret or a loop on garbage values can't spin forever
    ins.st(PCS, ins.lane, ERR.index(_ci(0)).load().eq(0).where(target, -1))
    call = branch_cache[key] = emit_instruction(UOp.sink(UOp.group(*ins.stores).end(ins.lane)).replace(arg=KernelInfo(_name("qcom_branch", key))))
  return _bind(call, {TAKEN: succs.get(COND_TAKEN, succs.get(UNCOND, -1)), FALL: succs.get(COND_NOT_TAKEN, -1)})

SET_BPC = emit_instruction(UOp.sink(WAVE.index(_ci(1)).store(BPC.bitcast(I32))).replace(arg=KernelInfo("qcom_set_bpc")))

def wave_block(calls:list[UOp]) -> UOp:
  """lifter.emit_block's basic block without its wave loop and gate, the lanes gate themselves."""
  bufs = dedup([b for call in calls for b in call.src_without_body if b.op is Ops.PARAM or b.addrspace is AddrSpace.ALU])
  params = {b: UOp.param(j, b.dtype, b.shape, addrspace=b.addrspace) for j, b in enumerate(bufs)}
  linear = [*params.values(), *(call.replace(src=(call.body, *(params[b] for b in call.src_without_body))) for call in calls)]
  # named by content: tinygrad numbers same-named bodies per program, and the number is part of its compile cache key
  sink = UOp.sink(*linear, arg=KernelInfo(f"emu_block_{UOp.sink(*linear).key.hex()[:12]}"))
  return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*linear, sink)))).call(*bufs)

def decode(d:Dispatch) -> dict[int, Inst]:
  """The instructions reachable from the entry."""
  words, prog, todo = memoryview(d.code).cast("Q"), {}, [d.entry]
  while todo:
    if (pc:=todo.pop()) in prog: continue
    if not 0 <= pc < len(words): raise NotImplementedError(f"pc {pc} is outside the shader")
    i = prog[pc] = decode_inst(pc, words[pc])
    if i.op not in (mesa.OPC_END, mesa.OPC_JUMP, mesa.OPC_RET): todo.append(pc + 1)
    if i.op in JUMPS: todo.append(i.target)
  # predt/predf jump to the prede that ends their block, or past the predf in a predt, predf, prede block
  preds = [i for _, i in sorted(prog.items()) if i.op in (mesa.OPC_PREDT, mesa.OPC_PREDF, mesa.OPC_PREDE)]
  for i, nxt, after in zip(preds, preds[1:] + [None], preds[2:] + [None, None]):
    if i.op == mesa.OPC_PREDE: continue
    if nxt is not None and nxt.op == mesa.OPC_PREDE: i.target = nxt.pc
    elif nxt is not None and nxt.op != i.op and after is not None and after.op == mesa.OPC_PREDE: i.target = nxt.pc + 1
    else: raise i.error()
  return prog

def lift(d:Dispatch) -> UOp:
  prog = decode(d)
  leaders = {d.entry} | {i.target for i in prog.values() if i.op in JUMPS} | \
            {pc + 1 for pc, i in prog.items() if i.op in JUMPS | {mesa.OPC_END, mesa.OPC_RET}}
  ret_sites = {pc + 1: UNCOND for pc, i in prog.items() if i.op == mesa.OPC_CALL}
  blocks:dict[int, list[Inst]] = {}
  paths:dict[int, dict[int, int]] = {}
  for start in sorted(leaders & prog.keys()):
    block = blocks[start] = [prog[start]]
    while (nxt:=block[-1].pc + 1) in prog and nxt not in leaders: block.append(prog[nxt])
    last, fall = block[-1], block[-1].pc + 1
    if last.op == mesa.OPC_END: paths[start] = {}
    elif last.op == mesa.OPC_RET: paths[start] = ret_sites
    elif last.op in (mesa.OPC_JUMP, mesa.OPC_CALL): paths[start] = {last.target: UNCOND}
    elif last.op in BRANCHES:
      paths[start] = {last.target: UNCOND} if last.target == fall else {last.target: COND_TAKEN, fall: COND_NOT_TAKEN}
    else: paths[start] = {fall: UNCOND}
  block_calls = {pc: [_bind(SET_BPC, {BPC: pc}), *(c for i in block for c in instruction_calls(i, d)),
                      branch_call(block[-1], d, {kind: dst for dst, kind in paths[pc].items()})] for pc, block in blocks.items()}

  n = math.prod(d.local_size)
  (gx, gy, _), (lx, ly, _) = d.groups, d.local_size
  wg, t = UOp.range(math.prod(d.groups), 0, dtype=dtypes.int), UOp.range(n, 1, dtype=dtypes.int)
  ids = [(d.localid_reg, [t % lx, (t // lx) % ly, t // (lx * ly)]), (d.wgid_reg, [wg % gx, (wg // gx) % gy, wg // (gx * gy)])]
  init = [R.after(wg).index((reg + j) * n + t).store(v.cast(U32)) for reg, vs in ids if reg != INVALID_REG for j, v in enumerate(vs)]
  initialized = PCS.after(*init, CALLS.after(wg).index(t * (MAX_CALLS + 1)).store(_ci(0)), wg).index(t).store(_ci(d.entry)).end(t)
  # no pm_post_lift here, so the alloc gets its slot
  active, axes = UOp.alloc((1,), dtypes.bool, 0, AddrSpace.REG), itertools.count(10)

  def emit_dispatch(regions:list[CFGRegion], scopes:tuple[UOp, ...], end:UOp) -> UOp:
    # lanes only move forward through a run of blocks, so a run is one function: a function costs a compile, its size barely does
    for is_loop, group in itertools.groupby(regions, key=lambda region: bool(region[1])):
      if not is_loop:
        call = wave_block([c for pc, _ in group for c in block_calls[pc]])
        end = call.replace(src=(call.body, *(b if b.addrspace is AddrSpace.ALU else b.after(end, *scopes) for b in call.src_without_body)))
        continue
      for pc, body in group:
        loop = UOp.loop(next(axes), end)
        end = emit_dispatch(body, scopes + (loop,), loop)
        # the loop repeats while any lane is back at its header
        check = emu_loop_active(PCS.after(end, *scopes, loop), active, _ci(pc), _ci(n))
        end = end.backedge(loop, active.after(check, *scopes, loop)[0].load())
    return end
  ret = emit_dispatch(cfg_regions(paths, d.entry), (wg,), initialized).end(wg).sink(VMEM, arg=KernelInfo(name="qcom_emu"))
  state, nodes = (VMEM, VMEM16, VMEM32, CONSTS, LMEM, ERR, TEXM, IBOM, R, H, _pvt(d), CALLS, PCS, WAVE), set(ret.toposort())
  return ret.substitute({b: UOp.param(j, b.dtype, b.shape, name=b.arg.name, addrspace=b.addrspace)
                         for j, b in enumerate(b for b in state if b in nodes)})

SRC_HASH = hashlib.sha256(pathlib.Path(__file__).read_bytes() + pathlib.Path(lifter.__file__).read_bytes()).hexdigest()
# every block and instruction body is its own function: loaded once, shared by every program that links it
runtime_cache:dict[tuple[str, bytes], Any] = {}
dispatch_cache:dict[Dispatch, tuple[Any, tuple[str, ...]]] = {}

def program(d:Dispatch) -> tuple[Any, tuple[str, ...]]:
  """Lift and compile a dispatch, disk-cached: the codegen is most of the emulator's time, this way it runs once per machine."""
  if (ret:=dispatch_cache.get(d)) is not None: return ret
  with Context(DEV=DEV.target("CPU", renderer="LLVM"), NOOPT=1, CHECK_OOB=0, EMULATED_DTYPES="", TRANSCENDENTAL=1, CAPTURE_PROCESS_REPLAY=0,
               IMAGE=0, DEFAULT_FLOAT="float32", DEFAULT_INT="int32"):
    renderer = Device["CPU"].renderer
    key = hashlib.sha256(repr((SRC_HASH, type(renderer).__name__, renderer.target, *(x.value for x in to_program_config), d)).encode()).hexdigest()
    if (cached:=diskcache_get("qcom_emu", key)) is None:
      prg, elfs = to_program(lift(d), renderer), {}
      def collect(p:UOp) -> str:
        if (name:=p.src[0].arg.function_name) not in elfs:
          elfs[name] = (TinyELF.from_program(p), dedup([collect(c.body) for c in p.src[1].src if c.op is Ops.CALL and c.body.op is Ops.PROGRAM]))
        return name
      cached = diskcache_put("qcom_emu", key, (collect(prg), elfs, tuple(q.arg.name for q in prg.kernel_params)))
  root, elfs, names = cached
  def load(name:str) -> Any:
    elf, links = elfs[name]
    if (rt:=runtime_cache.get(k:=(name, elf.lib))) is None: rt = runtime_cache[k] = Device["CPU"].runtime(elf, links={l: load(l) for l in links})
    return rt
  dispatch_cache[d] = ret = (load(root), names)
  return ret

def _pack_images(imgs:list[Image]) -> array.array:
  return array.array("Q", [v for i in imgs for v in (i.addr, i.width, i.height, i.pitch // (2 if i.f16 else 4), int(i.f16))] or [0] * IMG_META)

def run(d:Dispatch, consts:array.array, textures:list[Image], ibos:list[Image]) -> None:
  n = math.prod(d.local_size)
  assert n <= MAX_LOCAL, f"local size {n} exceeds {MAX_LOCAL}"
  fn, names = program(d)
  err = array.array("i", [0, 0])
  arrs = {"consts": consts, "texm": _pack_images(textures), "ibom": _pack_images(ibos), "pcs": array.array("i", bytes(4 * n)),
          "wave": array.array("i", [n, 0]), "calls": array.array("i", bytes(4 * (MAX_CALLS + 1) * n)), "lmem": array.array("B", bytes(1 << 16)),
          "err": err, "r": array.array("I", [REG_INIT]) * (n * NREGS), "h": array.array("H", [REG_INIT & 0xFFFF]) * (n * NREGS),
          "pvt": array.array("B", bytes(max(d.pvt_size, 1) * n))}
  # the vmem views start at address 0: the mock's gpu addresses are host addresses
  fn(*[arrs[nm].buffer_info()[0] if nm in arrs else 0 for nm in names])
  code, epc = err
  if code: raise RuntimeError(f"pc {epc}: {ERRS[code]}")
