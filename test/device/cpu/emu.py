"""Small x86-64 emulator: Capstone -> CALL(NATIVE) -> UOp instruction bodies -> CPU kernels.

This is a functional emulator for leaf functions, not a system emulator. Instructions and control flow are lifted to
UOps and compiled by tinygrad's CPU/LLVM backend using the same instruction/block/CFG helpers as the AMD emulator.
"""
import collections, copy, ctypes, functools, itertools, re
from dataclasses import replace
from capstone import Cs, CsInsn, CS_ARCH_X86, CS_MODE_64
from capstone import x86 as cs_x86

from tinygrad.codegen import to_program, to_program_cache, to_program_config
from tinygrad.device import Buffer, BufferSpec, Device
from tinygrad.dtype import dtypes, DType, AddrSpace
from tinygrad.helpers import Context, PROFILE, VIZ, unwrap, getenv
from tinygrad.engine.realize import run_linear
from tinygrad.uop.ops import UOp, KernelInfo, Ops
from test.emulator.lifter import lower_body, instruction_block, cfg_regions, emit_cfg

REGS = UOp.param(0, dtypes.uint64, 16, name="regs")
XMM = UOp.param(1, dtypes.uint64, 256, name="xmm")  # 32 vector registers, up to 64 bytes each
FLAGS = UOp.param(2, dtypes.uint64, 6, name="flags")
VMEM = UOp.param(3, dtypes.uint8, 1 << 48, name="vmem")
MASKS = UOp.param(4, dtypes.uint64, 8, name="masks")
STATE = (REGS, XMM, FLAGS, VMEM, MASKS)
GPR_NAMES = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")
CF, PF, AF, ZF, SF, OF = range(6)

# Capstone register ID -> (GPR slot, byte width, is_high_byte). 32-bit writes zero the upper half; narrower writes merge.
_ALIASES = {
  "rax": ("rax", "eax", "ax", "al", "ah"), "rcx": ("rcx", "ecx", "cx", "cl", "ch"),
  "rdx": ("rdx", "edx", "dx", "dl", "dh"), "rbx": ("rbx", "ebx", "bx", "bl", "bh"),
  "rsp": ("rsp", "esp", "sp", "spl"), "rbp": ("rbp", "ebp", "bp", "bpl"),
  "rsi": ("rsi", "esi", "si", "sil"), "rdi": ("rdi", "edi", "di", "dil"),
  **{f"r{i}": (f"r{i}", f"r{i}d", f"r{i}w", f"r{i}b") for i in range(8, 16)},
}
REG_INFO = {}
for _slot, _name in enumerate(GPR_NAMES):
  for _alias in _ALIASES[_name]:
    _width = 8 if _alias == _name else 4 if _alias.startswith("e") or _alias.endswith("d") else 1 if _alias[-1] in "blh" else 2
    REG_INFO[getattr(cs_x86, f"X86_REG_{_alias.upper()}")] = (_slot, _width, _alias in ("ah", "ch", "dh", "bh"))

UINT_DT = {1: dtypes.uint8, 2: dtypes.uint16, 4: dtypes.uint32, 8: dtypes.uint64}
SINT_DT = {1: dtypes.int8, 2: dtypes.int16, 4: dtypes.int32, 8: dtypes.int64}

def _c(v:int, dt=dtypes.uint64) -> UOp: return UOp.const(v, dt)
def _mask(size:int) -> int: return (1 << (size * 8)) - 1
def _bool(v:UOp) -> UOp: return v if v.dtype == dtypes.bool else v.ne(_c(0, v.dtype))

def _half_to_float(value:UOp) -> UOp:
  """Convert raw IEEE binary16 bits to raw binary32 bits without host compiler-rt calls."""
  value = value.cast(dtypes.uint32)
  c = functools.partial(_c, dt=dtypes.uint32)
  sign, exponent, mantissa = (value & c(0x8000)) << c(16), (value >> c(10)) & c(0x1f), value & c(0x3ff)
  normal = sign | ((exponent + c(112)) << c(23)) | (mantissa << c(13))
  special = sign | c(0x7f800000) | (mantissa << c(13))
  subnormal = (mantissa.cast(dtypes.float32) * UOp.const(2**-24, dtypes.float32)).bitcast(dtypes.uint32) | sign
  return exponent.eq(c(0)).where(mantissa.eq(c(0)).where(sign, subnormal), exponent.eq(c(0x1f)).where(special, normal))

def _float_to_half(value:UOp, rounding:int=0) -> UOp:
  """Convert raw binary32 bits to binary16, including subnormals and the four x86 rounding modes."""
  value = value.cast(dtypes.uint32)
  c = functools.partial(_c, dt=dtypes.uint32)
  sign, exponent, mantissa = (value >> c(16)) & c(0x8000), (value >> c(23)) & c(0xff), value & c(0x7fffff)
  remainder = mantissa & c(0x1fff)
  normal = sign | ((exponent - c(112)) << c(10)) | (mantissa >> c(13))
  shift = c(126) - exponent
  shift = (shift < c(26)).where(shift, c(25))
  significand = mantissa | exponent.ne(c(0)).where(c(0x800000), c(0))
  subnormal = sign | (significand >> shift)
  sub_remainder = significand & ((c(1) << shift) - c(1))
  sub_halfway = c(1) << (shift - c(1))
  base = (exponent < c(113)).where(subnormal, normal)
  rem = (exponent < c(113)).where(sub_remainder, remainder)
  halfway = (exponent < c(113)).where(sub_halfway, c(0x1000))
  nearest = (rem > halfway) | (rem.eq(halfway) & (base & c(1)).ne(c(0)))
  directed = rem.ne(c(0)) & (sign.ne(c(0)) if rounding == 1 else sign.eq(c(0)))
  increment = nearest if rounding in (0, 4) else directed if rounding in (1, 2) else UOp.const(False)
  rounded = base + increment.cast(dtypes.uint32)
  inf, max_finite = sign | c(0x7c00), sign | c(0x7bff)
  if rounding in (0, 4): overflow = inf
  elif rounding == 3: overflow = max_finite
  else: overflow = (sign.eq(c(0)) if rounding == 2 else sign.ne(c(0))).where(inf, max_finite)
  special = mantissa.eq(c(0)).where(inf, sign | c(0x7e00) | (mantissa >> c(13)))
  return exponent.eq(c(0xff)).where(special, (exponent > c(142)).where(overflow, rounded)).cast(dtypes.uint16)

@functools.cache
def _decoder():
  md = Cs(CS_ARCH_X86, CS_MODE_64)
  md.detail = True
  return md

@functools.cache
def _libm_symbols() -> dict[int, tuple[str, DType, list[DType]]]:
  from tinygrad.runtime.support.c import DLL
  lib = DLL("m", "m")
  symbols:dict[int, tuple[str, DType, list[DType]]] = {}
  for base_name in ("exp2", "exp", "log2", "log", "pow", "sin", "cos", "tanh", "sqrt", "fmod", "copysign", "atan",
                    "asin", "acos", "atan2", "sinh", "cosh", "tan", "log10", "expm1", "log1p", "ceil", "floor", "trunc",
                    "round", "fabs", "fmax", "fmin"):
    for suffix, dt in (("", dtypes.float64), ("f", dtypes.float32)):
      name = base_name + suffix
      try: address = unwrap(ctypes.cast(getattr(lib, name), ctypes.c_void_p).value)
      except AttributeError: continue
      argc = 2 if base_name in ("pow", "fmod", "copysign", "atan2", "fmax", "fmin") else 1
      symbols[address] = (name, dt, [dt] * argc)
  return symbols

class _DLInfo(ctypes.Structure):
  _fields_ = [("fname", ctypes.c_char_p), ("fbase", ctypes.c_void_p), ("sname", ctypes.c_char_p), ("saddr", ctypes.c_void_p)]

def _external_symbol(target:int):
  stub = ctypes.string_at(target, 14)
  if stub[:6] == b"\xff\x25\x00\x00\x00\x00": return _external_symbol(int.from_bytes(stub[6:14], "little"))
  try: return _libm_symbols()[target]
  except KeyError:
    info = _DLInfo()
    ctypes.CDLL(None).dladdr(ctypes.c_void_p(target), ctypes.byref(info))
    name = info.sname.decode() if info.sname else f"{target:#x}"
    if name not in ("__extendhfsf2", "__truncsfhf2"): raise NotImplementedError(f"external call to {name} is not implemented") from None
    return name, dtypes.float32, []

def decode(code:bytes, base:int=0) -> list[UOp]:
  """Decode every instruction to CALL(NATIVE(CsInsn), register/XMM/flag/memory state)."""
  return [UOp.native(insn).call(*STATE) for insn in _decoder().disasm(code, base)]

def attach_body(call:UOp) -> UOp:
  """Attach the instruction's UOp SINK to its NATIVE node, preserving the decoded CALL and its arguments."""
  assert call.op is Ops.CALL and call.body.op is Ops.NATIVE
  compiler = _Instruction(call.body.arg.code)
  body = compiler.compile()
  return call.replace(src=(call.body.replace(src=(body,)),)+call.src[1:])

instruction_cache:dict[tuple, tuple[UOp, UOp|None, dict[UOp, tuple]]] = {}
method_cache:dict[tuple, UOp] = {}
method_dynamic:dict[tuple, list[int]] = {}
cache_stats:collections.Counter[str] = collections.Counter()

def compact_program(prg:UOp) -> UOp:
  """Drop compile-time graphs from a compiled program while retaining its runtime links and binary."""
  if not prg.src[0].src: return prg
  params = tuple(u for u in prg.src[1].src if u.op is Ops.PARAM)
  links = tuple(compact_program(u.body).call() for u in prg.src[1].src if u.op is Ops.CALL and u.body.op is Ops.PROGRAM)
  return prg.replace(src=(UOp.sink(arg=prg.src[0].arg), UOp(Ops.LINEAR, src=params+links), *prg.src[2:]))

def compact_method_programs() -> None:
  if VIZ.value or PROFILE.value: return
  for key, prg in list(to_program_cache.items()):
    if prg.src[0].arg.function_name.startswith(("x86_", "emu_")): to_program_cache[key] = compact_program(prg)

DYNAMIC_IMM = {"mov", "movabs", "add", "sub", "and", "or", "xor", "cmp", "test", "adc", "sbb", "imul", "push",
               "shl", "sal", "shr", "sar", "rol", "ror", "rorx", "bt", "bts", "btr", "btc"}

def _mem_token(mem) -> tuple: return mem.base, mem.index, mem.scale, mem.disp, mem.segment

def _operand_token(op) -> tuple:
  if op.type == cs_x86.X86_OP_REG: return op.type, op.reg, op.size
  if op.type == cs_x86.X86_OP_IMM: return op.type, op.imm, op.size
  if op.type == cs_x86.X86_OP_MEM: return op.type, op.size, _mem_token(op.mem)
  return op.type, op.size

def _operand_index(insn:CsInsn, op) -> int:
  operands = insn.operands
  for i,candidate in enumerate(operands):
    if candidate is op: return i
  token = _operand_token(op)
  return next(i for i,candidate in enumerate(operands) if _operand_token(candidate) == token)

def _register_shape(insn:CsInsn, reg:int) -> tuple:
  if reg in REG_INFO:
    _, width, high = REG_INFO[reg]
    return "gpr", width, high
  return "reg", insn.reg_name(reg)

def _operand_shape(insn:CsInsn, op) -> tuple:
  if op.type == cs_x86.X86_OP_REG: return ("reg", *_register_shape(insn, op.reg))
  if op.type == cs_x86.X86_OP_IMM:
    dynamic = insn.mnemonic in DYNAMIC_IMM or insn.mnemonic.startswith("j")
    return "imm", op.size, None if dynamic else op.imm & _mask(op.size)
  if op.type == cs_x86.X86_OP_MEM:
    base = None if not op.mem.base else "rip" if op.mem.base == cs_x86.X86_REG_RIP else _register_shape(insn, op.mem.base)
    index = None if not op.mem.index else _register_shape(insn, op.mem.index)
    return "mem", op.size, base, index, op.mem.scale if op.mem.index else 0, op.mem.segment
  return op.type, op.size

def _shape_name(shape) -> str:
  kind = shape[0]
  if kind == "reg": return f"r{shape[2]}" + ("h" if shape[3] else "") if shape[1] == "gpr" else str(shape[2])
  if kind == "imm": return f"i{shape[1]}" + ("" if shape[2] is None else f"_{shape[2]:x}")
  if kind == "mem":
    def reg_name(reg) -> str:
      if reg is None: return "0"
      if isinstance(reg, str): return reg
      return "b" if reg[0] == "gpr" else str(reg[1])
    return f"m{shape[1]}_{reg_name(shape[2])}_{reg_name(shape[3])}_{shape[4]}_{shape[5]}"
  return "_".join(map(str, shape))

def _semantic_encoding(insn:CsInsn) -> tuple[tuple, str]:
  shapes = tuple(_operand_shape(insn, op) for op in insn.operands)
  decorators = tuple(re.findall(r"\{[^}]+\}", insn.op_str))
  key = (insn.mnemonic, shapes, decorators)
  suffix = "_".join([*map(_shape_name, shapes), *(re.sub(r"[^a-zA-Z0-9_]", "", x) for x in decorators)])
  return key, f"x86_{insn.mnemonic}" + (f"_{suffix}" if suffix else "")

def _dynamic_value(insn:CsInsn, kind:tuple) -> int:
  if kind[0] == "imm": return next(op.imm for op in insn.operands if op.type == cs_x86.X86_OP_IMM) & _mask(8)
  mem_idx = kind[1] if len(kind) > 1 else next(i for i,op in enumerate(insn.operands) if op.type == cs_x86.X86_OP_MEM)
  op = insn.operands[mem_idx]
  if kind[0] == "reg": return REG_INFO[op.reg][0]
  if kind[0] in ("base", "index"): return REG_INFO[getattr(op.mem, kind[0])][0]
  mem = op.mem
  if kind[0] == "rip": return insn.address + insn.size + mem.disp
  if kind[0] == "disp": return (mem.disp if insn.disp_size else 0) & _mask(8)
  raise RuntimeError(f"unknown dynamic x86 field {kind}")

def instruction_call(call:UOp, inst_idx:int|None=None) -> tuple[UOp, UOp|None]:
  """Lower a decoded CALL(NATIVE), reusing bodies across register renames and dynamic encoded fields."""
  insn = call.body.arg.code
  key, name = _semantic_encoding(insn)
  if (cached:=instruction_cache.get(key)) is None:
    cache_stats["instruction_misses"] += 1
    compiler = _Instruction(insn)
    body = compiler.compile()
    cached = lower_body(UOp.sink(body).replace(arg=KernelInfo(name))), compiler.branch_cond, compiler.dynamic
    instruction_cache[key] = cached
  else: cache_stats["instruction_hits"] += 1
  lowered, branch_cond, dynamic = cached
  values = {}
  for param,kind in dynamic.items():
    value = param.bind(_dynamic_value(insn, kind))
    if inst_idx is not None: value = value.replace(arg=replace(value.arg, name=f"{value.arg.name}_i{inst_idx}"))
    values[param] = value
  return lowered.replace(src=(lowered.body, *(values.get(b, b) for b in lowered.src[1:]))), \
    branch_cond.substitute(values) if branch_cond is not None else None

class _Instruction:
  def __init__(self, insn:CsInsn):
    self.insn = insn
    self.stores:list[UOp] = []
    self.branch_cond:UOp|None = None
    self.dynamic:dict[UOp, tuple] = {}

  def _dynamic(self, kind:tuple) -> UOp:
    for param,existing in self.dynamic.items():
      if existing == kind: return param
    vmax = len(GPR_NAMES)-1 if kind[0] in ("reg", "base", "index") else dtypes.uint64.max
    param = UOp.variable(f"{kind[0]}_{len(self.dynamic)}", 0, vmax, dtypes.uint64)
    self.dynamic[param] = kind
    return param

  def compile(self) -> UOp:
    m = self.insn.mnemonic
    if m in ("nop", "endbr64", "ret", "retq", "vzeroupper", "vzeroall") or m == "jmp": return UOp.sink()
    if m.startswith("j"):
      self.branch_cond = self._condition(m[1:])
      return UOp.sink()
    if m in ("mov", "movabs"): self._mov()
    elif m == "lea": self._write_operand(self.insn.operands[0], self._address(self.insn.operands[1].mem))
    elif m in ("movzx", "movsx", "movsxd"): self._extend(m != "movzx")
    elif m in ("add", "sub", "and", "or", "xor", "cmp", "test", "adc", "sbb"): self._binary(m)
    elif m in ("inc", "dec", "neg", "not"): self._unary(m)
    elif m == "imul": self._imul()
    elif m == "mul": self._mul()
    elif m == "mulx": self._mulx()
    elif m in ("shl", "sal", "shr", "sar"): self._shift(m)
    elif m in ("shlx", "shrx", "sarx"): self._shift_bmi(m)
    elif m in ("rorx", "rol", "ror"): self._rotate(m)
    elif m in ("bextr", "andn", "blsi", "blsr", "blsmsk", "bzhi"): self._bmi(m)
    elif m in ("bt", "bts", "btr", "btc"): self._bit_test(m)
    elif m in ("cdq", "cqo", "cdqe"): self._sign_extend_rax(m)
    elif m in ("idiv", "div"): self._div(m == "idiv")
    elif m == "push": self._push()
    elif m == "pop": self._pop()
    elif m.startswith("cmov"): self._cmov(m[4:])
    elif m.startswith("set"): self._setcc(m[3:])
    elif m in ("movss", "movsd", "vmovss", "vmovsd"): self._move_xmm(m)
    elif m in ("addss", "addsd", "subss", "subsd", "mulss", "mulsd", "divss", "divsd", "minss", "minsd", "maxss", "maxsd",
               "vaddss", "vaddsd", "vsubss", "vsubsd", "vmulss", "vmulsd", "vdivss", "vdivsd",
               "vminss", "vminsd", "vmaxss", "vmaxsd"): self._binary_xmm(m)
    elif m in ("ucomiss", "ucomisd", "comiss", "comisd", "vucomiss", "vucomisd", "vcomiss", "vcomisd"): self._compare_xmm(m)
    elif m in ("movups", "movaps", "movupd", "movapd", "vmovups", "vmovaps", "vmovupd", "vmovapd", "movlps", "movlpd",
               "vmovlps", "vmovlpd", "movdqa", "movdqu", "vmovdqa", "vmovdqu", "vmovdqu64", "vmovdqu32",
               "vmovdqu16", "vmovdqu8", "vmovdqa64", "vmovdqa32", "vmovdqa16", "vmovdqa8"): self._move_vector(m)
    elif m in ("xorps", "xorpd", "pxor", "vxorps", "vxorpd", "vpxor", "andps", "andpd", "orps", "orpd",
               "vandps", "vandpd", "vorps", "vorpd", "andnps", "andnpd", "vandnps", "vandnpd"): self._logic_vector(m)
    elif m in ("addps", "addpd", "subps", "subpd", "mulps", "mulpd", "divps", "divpd", "minps", "minpd", "maxps", "maxpd",
               "vaddps", "vaddpd", "vsubps", "vsubpd", "vmulps", "vmulpd", "vdivps", "vdivpd",
               "vminps", "vminpd", "vmaxps", "vmaxpd"): self._binary_vector(m)
    elif m in ("vbroadcastss", "vbroadcastsd", "vbroadcastf128", "vbroadcasti128", "vbroadcastf32x4", "vbroadcasti32x4",
               "vbroadcastf64x4", "vbroadcasti64x4", "vpbroadcastb", "vpbroadcastw", "vpbroadcastd", "vpbroadcastq"): self._broadcast(m)
    elif m in ("vexpandps", "vexpandpd"): self._expand(m)
    elif m in ("haddps", "vhaddps"): self._horizontal_add(m)
    elif m in ("movshdup", "movsldup", "vmovshdup", "vmovsldup", "movddup", "vmovddup"): self._shuffle_dup(m)
    elif m in ("insertps", "vinsertps"): self._insert_ps(m)
    elif m == "insertq": self._insert_q()
    elif m in ("pinsrb", "pinsrw", "pinsrd", "vpinsrb", "vpinsrw", "vpinsrd", "pinsrq", "vpinsrq"): self._insert_int(m)
    elif m in ("pextrb", "vpextrb", "pextrw", "pextrd", "vpextrw", "vpextrd", "pextrq", "vpextrq", "extractps", "vextractps"): self._extract_int(m)
    elif m in ("shufps", "shufpd", "vshufps", "vshufpd"): self._shuffle(m)
    elif m in ("permilpd", "vpermilpd"): self._permute_pd_imm()
    elif m in ("movlhps", "movhlps", "vmovlhps", "vmovhlps"): self._move_low_high(m)
    elif m in ("movhpd", "vmovhpd", "movhps", "vmovhps"): self._move_high_double(m)
    elif m in ("vgatherdps", "vgatherdpd", "vgatherqps", "vgatherqpd", "vpgatherdd", "vpgatherdq", "vpgatherqd", "vpgatherqq"):
      self._gather(m)
    elif m.startswith("vpscatter") or m.startswith("vscatter"): self._scatter(m)
    elif m in ("vinserti128", "vinsertf128", "vextracti128", "vextractf128", "vinserti32x4", "vinsertf32x4",
               "vextracti32x4", "vextractf32x4", "vinserti64x4", "vinsertf64x4", "vextracti64x4", "vextractf64x4",
               "vinserti32x8", "vinsertf32x8", "vextracti32x8", "vextractf32x8"): self._insert_extract_128(m)
    elif m in ("vperm2f128", "vperm2i128"): self._permute_128(m)
    elif m in ("valignd", "valignq", "palignr", "vpalignr"): self._align_vector(m)
    elif m == "vpermq": self._permute_qwords(m)
    elif m in ("vpermt2ps", "vpermt2pd", "vpermt2d", "vpermt2q"): self._permute_two(m)
    elif m in ("vpermi2ps", "vpermi2pd", "vpermi2d", "vpermi2q"): self._permute_i2(m)
    elif m in ("vpermps", "vpermpd", "vpermd"):
      self._permute_qwords(m) if self.insn.operands[-1].type == cs_x86.X86_OP_IMM else self._permute_variable(m)
    elif m in ("blendps", "blendpd", "vblendps", "vblendpd", "pblendw", "vpblendw", "pblendd", "vpblendd"): self._blend(m)
    elif m in ("vblendvps", "vblendvpd"): self._blend_variable(m)
    elif m in ("sqrtss", "sqrtsd", "sqrtps", "sqrtpd", "vsqrtss", "vsqrtsd", "vsqrtps", "vsqrtpd"): self._sqrt_vector(m)
    elif m in ("vblendmps", "vblendmpd", "vblendmd", "vblendmq", "vpblendmb", "vpblendmw", "vpblendmd", "vpblendmq"): self._blend_masked(m)
    elif m in ("vrndscaleps", "vrndscalepd", "vrndscaless", "vrndscalesd", "roundps", "roundpd", "roundss", "roundsd",
               "vroundps", "vroundpd", "vroundss", "vroundsd"): self._round_vector(m)
    elif m in ("pshufd", "vpshufd", "permilps", "vpermilps"): self._shuffle_dwords(m)
    elif m in ("pshuflw", "vpshuflw", "pshufhw", "vpshufhw"): self._shuffle_words(m)
    elif m in ("pshufb", "vpshufb"): self._shuffle_bytes(m)
    elif m in ("pslldq", "vpslldq", "psrldq", "vpsrldq"): self._shift_bytes(m)
    elif m in ("psadbw", "vpsadbw"): self._sad_bytes(m)
    elif m.startswith("vptest"): self._test_vector(m)
    elif m == "vgf2p8affineqb": self._gf2_affine(m)
    elif m in ("vshuff64x2", "vshuff32x4", "vshufi64x2", "vshufi32x4"): self._shuffle_chunks(m)
    elif m.startswith(("punpck", "vpunpck", "unpck", "vunpck")): self._unpack(m)
    elif m.startswith(("vfmadd", "vfmsub", "vfnmadd", "vfnmsub")): self._fma_vector(m)
    elif m in ("movmskps", "movmskpd", "vmovmskps", "vmovmskpd", "pmovmskb", "vpmovmskb"): self._move_mask_from_vector(m)
    elif m.startswith(("cvt", "vcvt")): self._convert(m)
    elif m.startswith(("vpadd", "vpsub", "vpmul", "vpand", "vpor", "vpxor", "padd", "psub", "pmul", "pand", "por", "pxor")):
      self._integer_vector(m)
    elif m.startswith(("pack", "vpack")): self._pack(m)
    elif m.startswith("vpternlog"): self._ternlog(m)
    elif m.startswith(("vpmax", "vpmin")): self._integer_minmax(m)
    elif m.startswith(("vpsrl", "vpsll", "vpsra", "vprol", "vpror", "psrl", "psll", "psra")): self._shift_vector(m)
    elif m.startswith("vpmovm2"): self._mask_to_vector(m)
    elif m.startswith("vpmovd2m") or m.startswith("vpmovq2m") or m.startswith("vpmovw2m") or m.startswith("vpmovb2m"):
      self._vector_to_mask(m)
    elif m.startswith("vpmov"): self._extend_vector(m)
    elif m == "call": self._call()
    elif m in ("vmovd", "vmovq", "movd", "movq"): self._move_between_gpr_xmm(m)
    elif m.startswith("vpcmp"): self._compare_integer_mask(m)
    elif m.startswith("vcmp") or (m.startswith("cmp") and m.endswith(("ss", "sd", "ps", "pd"))): self._compare_vector_mask(m)
    elif m.startswith("kortest"): self._test_mask(m)
    elif m.startswith("kmov"): self._move_mask(m)
    elif m.startswith("kshift"): self._shift_mask(m)
    elif m.startswith(("kor", "kand", "kxor", "knot", "kxnor")): self._logic_mask(m)
    elif m.startswith("kunpck"): self._unpack_mask(m)
    else: raise NotImplementedError(f"{self.insn.address:#x}: {self.insn.mnemonic} {self.insn.op_str}")
    return UOp.sink(*self.stores)

  def _read_gpr(self, reg:int, size:int|None=None, kind:tuple|None=None) -> UOp:
    slot, width, high = REG_INFO[reg]
    value = REGS.index(self._dynamic(kind) if kind is not None else _c(slot)).load()
    if high: value = value >> _c(8)
    dt = UINT_DT[width if size is None else size]
    return value.cast(dt)

  def _write_gpr(self, reg:int, value:UOp, kind:tuple|None=None) -> None:
    slot, width, high = REG_INFO[reg]
    index = REGS.index(self._dynamic(kind) if kind is not None else _c(slot))
    if high:
      old = index.load()
      value = (old & _c(~0xff00 & _mask(8))) | ((value.cast(dtypes.uint64) & _c(0xff)) << _c(8))
    elif width == 4: value = value.cast(dtypes.uint32).cast(dtypes.uint64)  # x86-64 zero-extends every 32-bit GPR write
    elif width < 8:
      old = index.load()
      value = (old & _c(~_mask(width) & _mask(8))) | (value.cast(dtypes.uint64) & _c(_mask(width)))
    self.stores.append(index.store(value.cast(dtypes.uint64)))

  def _address(self, mem) -> UOp:
    idx = next(i for i,op in enumerate(self.insn.operands) if op.type == cs_x86.X86_OP_MEM and _mem_token(op.mem) == _mem_token(mem))
    if mem.base == cs_x86.X86_REG_RIP: return self._dynamic(("rip", idx))
    address = self._read_gpr(mem.base, 8, ("base", idx)).cast(dtypes.uint64) if mem.base else _c(0)
    if mem.index: address = address + self._read_gpr(mem.index, 8, ("index", idx)).cast(dtypes.uint64) * _c(mem.scale)
    return address + self._dynamic(("disp", idx))

  def _load(self, address:UOp, size:int) -> UOp:
    dt = UINT_DT[size]
    value = _c(0, dt)
    for i in range(size):
      byte = VMEM.index(address + _c(i)).load().cast(dt)
      value = value | (byte << _c(i * 8, dt)) if i else byte
    return value

  def _store(self, address:UOp, value:UOp, size:int) -> None:
    value = value.cast(dtypes.uint64)
    for i in range(size):
      byte = (value >> _c(i * 8)) & _c(0xff)
      self.stores.append(VMEM.index(address + _c(i)).store(byte.cast(dtypes.uint8)))

  def _read_operand(self, op, size:int|None=None) -> UOp:
    size = op.size if size is None else size
    if op.type == cs_x86.X86_OP_REG: return self._read_gpr(op.reg, size, ("reg", _operand_index(self.insn, op)))
    if op.type == cs_x86.X86_OP_IMM:
      if self.insn.mnemonic in DYNAMIC_IMM: return self._dynamic(("imm",)).cast(UINT_DT[size])
      return _c(op.imm & _mask(size), UINT_DT[size])
    if op.type == cs_x86.X86_OP_MEM: return self._load(self._address(op.mem), size)
    raise NotImplementedError(f"operand type {op.type} in {self.insn.mnemonic} {self.insn.op_str}")

  def _write_operand(self, op, value:UOp) -> None:
    if op.type == cs_x86.X86_OP_REG: self._write_gpr(op.reg, value, ("reg", _operand_index(self.insn, op)))
    elif op.type == cs_x86.X86_OP_MEM: self._store(self._address(op.mem), value, op.size)
    else: raise NotImplementedError(f"destination type {op.type} in {self.insn.mnemonic} {self.insn.op_str}")

  def _mov(self) -> None:
    dst, src = self.insn.operands
    self._write_operand(dst, self._read_operand(src, dst.size))

  def _extend(self, signed:bool) -> None:
    dst, src = self.insn.operands
    value = self._read_operand(src)
    value = value.cast(SINT_DT[src.size] if signed else UINT_DT[src.size]).cast(UINT_DT[dst.size])
    self._write_operand(dst, value)

  def _flag(self, flag:int) -> UOp: return FLAGS.index(_c(flag)).load().ne(_c(0))
  def _set_flag(self, flag:int, value:UOp) -> None: self.stores.append(FLAGS.index(_c(flag)).store(_bool(value).cast(dtypes.uint64)))

  def _common_flags(self, result:UOp, size:int) -> None:
    low = result.cast(dtypes.uint8)
    parity = _c(0, dtypes.uint8)
    for i in range(8): parity = parity ^ ((low >> _c(i, dtypes.uint8)) & _c(1, dtypes.uint8))
    self._set_flag(PF, parity.eq(_c(0, dtypes.uint8)))
    self._set_flag(ZF, result.eq(_c(0, result.dtype)))
    self._set_flag(SF, (result & _c(1 << (size * 8 - 1), result.dtype)).ne(_c(0, result.dtype)))

  def _binary(self, m:str) -> None:
    dst, src = self.insn.operands
    a, b = self._read_operand(dst), self._read_operand(src, dst.size)
    if m in ("adc", "sbb"): b = b + self._flag(CF).cast(b.dtype)
    if m in ("add", "adc"): result = a + b
    elif m in ("sub", "sbb", "cmp"): result = a - b
    elif m in ("and", "test"): result = a & b
    elif m == "or": result = a | b
    else: result = a ^ b
    result = result.cast(a.dtype)
    self._common_flags(result, dst.size)
    sign = _c(1 << (dst.size * 8 - 1), a.dtype)
    if m in ("add", "adc", "sub", "sbb", "cmp"):
      self._set_flag(AF, ((a ^ b ^ result) & _c(0x10, a.dtype)).ne(_c(0, a.dtype)))
      if m in ("add", "adc"):
        self._set_flag(CF, result < a if m == "add" else (result <= a) & b.ne(_c(0, b.dtype)))
        self._set_flag(OF, ((a ^ result) & (b ^ result) & sign).ne(_c(0, a.dtype)))
      else:
        self._set_flag(CF, a < b)
        self._set_flag(OF, ((a ^ b) & (a ^ result) & sign).ne(_c(0, a.dtype)))
    else:
      self._set_flag(CF, _c(0, dtypes.bool))
      self._set_flag(OF, _c(0, dtypes.bool))
      self._set_flag(AF, _c(0, dtypes.bool))
    if m not in ("cmp", "test"): self._write_operand(dst, result)

  def _unary(self, m:str) -> None:
    op = self.insn.operands[0]
    old = self._read_operand(op)
    if m == "not": return self._write_operand(op, old ^ _c(_mask(op.size), old.dtype))
    result = (old + _c(1, old.dtype)) if m == "inc" else (old - _c(1, old.dtype)) if m == "dec" else -old
    result = result.cast(old.dtype)
    self._common_flags(result, op.size)
    sign = _c(1 << (op.size * 8 - 1), old.dtype)
    if m == "neg":
      self._set_flag(CF, old.ne(_c(0, old.dtype)))
      self._set_flag(OF, old.eq(sign))
      self._set_flag(AF, ((old ^ result) & _c(0x10, old.dtype)).ne(_c(0, old.dtype)))
    else:
      self._set_flag(OF, result.eq(sign) if m == "inc" else old.eq(sign))
      self._set_flag(AF, ((old ^ result) & _c(0x10, old.dtype)).ne(_c(0, old.dtype)))
    self._write_operand(op, result)

  def _bit_test(self, m:str) -> None:
    dst, src = self.insn.operands
    value = self._read_operand(dst)
    bit = self._read_operand(src, dst.size) & _c(dst.size * 8 - 1, UINT_DT[dst.size])
    selected = (value >> bit) & _c(1, UINT_DT[dst.size])
    self._set_flag(CF, selected.ne(_c(0, UINT_DT[dst.size])))
    if m == "bt": return
    result = value | (_c(1, UINT_DT[dst.size]) << bit) if m == "bts" else \
      value & ((_c(1, UINT_DT[dst.size]) << bit) ^ _c(_mask(dst.size), UINT_DT[dst.size])) if m == "btr" else \
      value ^ (_c(1, UINT_DT[dst.size]) << bit)
    self._write_operand(dst, result)

  def _mul(self) -> None:
    src = self.insn.operands[0]
    a, b = self._read_gpr(cs_x86.X86_REG_RAX, src.size), self._read_operand(src)
    if src.size == 1:
      self._write_gpr(cs_x86.X86_REG_AX, a.cast(dtypes.uint16) * b.cast(dtypes.uint16))
      return
    product = a.cast(dtypes.uint64) * b.cast(dtypes.uint64)
    self._write_gpr(cs_x86.X86_REG_RAX, product)
    high = self._unsigned_mul_high(a, b) if src.size == 8 else product >> _c(32)
    self._write_gpr(cs_x86.X86_REG_RDX, high)

  def _imul(self) -> None:
    ops = self.insn.operands
    dst = ops[0]
    src1, src2 = (dst, ops[1]) if len(ops) == 2 else (ops[1], ops[2])
    a, b = self._read_operand(src1, dst.size), self._read_operand(src2, dst.size)
    result = (a * b).cast(a.dtype)
    self._write_operand(dst, result)
    if dst.size < 8:
      wide = a.cast(SINT_DT[dst.size]).cast(dtypes.int64) * b.cast(SINT_DT[dst.size]).cast(dtypes.int64)
      overflow = wide.ne(result.cast(SINT_DT[dst.size]).cast(dtypes.int64))
    else:
      # Unsigned 128-bit high half in 32-bit limbs, then adjust for two signed inputs.
      a0, a1 = a.cast(dtypes.uint32).cast(dtypes.uint64), (a >> _c(32)).cast(dtypes.uint32).cast(dtypes.uint64)
      b0, b1 = b.cast(dtypes.uint32).cast(dtypes.uint64), (b >> _c(32)).cast(dtypes.uint32).cast(dtypes.uint64)
      p00, p01, p10, p11 = a0*b0, a0*b1, a1*b0, a1*b1
      middle = (p00 >> _c(32)) + (p01 & _c(0xffffffff)) + (p10 & _c(0xffffffff))
      high = p11 + (p01 >> _c(32)) + (p10 >> _c(32)) + (middle >> _c(32))
      sign = _c(1 << 63)
      high = high - (a & sign).ne(_c(0)).where(b, _c(0)) - (b & sign).ne(_c(0)).where(a, _c(0))
      overflow = high.ne(result.cast(SINT_DT[8]).__rshift__(_c(63, SINT_DT[8])).cast(dtypes.uint64))
    self._set_flag(CF, overflow)
    self._set_flag(OF, overflow)

  def _unsigned_mul_high(self, a:UOp, b:UOp) -> UOp:
    a0, a1 = a.cast(dtypes.uint32).cast(dtypes.uint64), (a >> _c(32)).cast(dtypes.uint32).cast(dtypes.uint64)
    b0, b1 = b.cast(dtypes.uint32).cast(dtypes.uint64), (b >> _c(32)).cast(dtypes.uint32).cast(dtypes.uint64)
    p00, p01, p10, p11 = a0*b0, a0*b1, a1*b0, a1*b1
    middle = (p00 >> _c(32)) + (p01 & _c(0xffffffff)) + (p10 & _c(0xffffffff))
    return p11 + (p01 >> _c(32)) + (p10 >> _c(32)) + (middle >> _c(32))

  def _mulx(self) -> None:
    hi, lo, src = self.insn.operands
    a = self._read_gpr(cs_x86.X86_REG_RDX, src.size)
    b = self._read_operand(src)
    if src.size < 8:
      product = a.cast(dtypes.uint64) * b.cast(dtypes.uint64)
      high, low = product >> _c(32), product
    else: high, low = self._unsigned_mul_high(a, b), a*b
    if hi.type == cs_x86.X86_OP_REG and lo.type == cs_x86.X86_OP_REG and hi.reg == lo.reg:
      self._write_operand(hi, high)  # same destination is used by magic-division sequences to keep the high half
    else:
      self._write_operand(lo, low)
      self._write_operand(hi, high)

  def _shift(self, m:str) -> None:
    dst = self.insn.operands[0]
    old = self._read_operand(dst)
    count = _c(1, dtypes.uint32) if len(self.insn.operands) == 1 else self._read_operand(self.insn.operands[1]).cast(dtypes.uint32)
    count = count & _c(0x3f if dst.size == 8 else 0x1f, dtypes.uint32)
    count = count.cast(old.dtype)
    if m in ("shl", "sal"): result = old << count
    elif m == "shr": result = old >> count
    else: result = (old.cast(SINT_DT[dst.size]) >> count.cast(SINT_DT[dst.size])).cast(old.dtype)
    result = result.cast(old.dtype)
    self._write_operand(dst, result)
    self._common_flags(result, dst.size)
    safe_count = count.maximum(_c(1, old.dtype))
    shifted_out = (old >> (safe_count - _c(1, old.dtype))) & _c(1, old.dtype) if m in ("shr", "sar") else \
                  (old >> (_c(dst.size * 8, old.dtype) - safe_count)) & _c(1, old.dtype)
    self._set_flag(CF, count.ne(_c(0, old.dtype)) & shifted_out.ne(_c(0, old.dtype)))
    self._set_flag(OF, _c(0, dtypes.bool))
    self._set_flag(AF, _c(0, dtypes.bool))

  def _shift_bmi(self, m:str) -> None:
    dst, src, count = self.insn.operands
    value = self._read_operand(src)
    amount = self._read_operand(count, dst.size) & _c(dst.size * 8 - 1, UINT_DT[dst.size])
    if m == "shlx": result = value << amount
    elif m == "shrx": result = value >> amount
    else: result = value.cast(SINT_DT[dst.size]) >> amount.cast(SINT_DT[dst.size])
    self._write_operand(dst, result.cast(UINT_DT[dst.size]))

  def _rotate(self, m:str) -> None:
    dst, src = self.insn.operands[:2]
    value = self._read_operand(src)
    bits = dst.size * 8
    count = self._read_operand(self.insn.operands[2]).cast(value.dtype) if len(self.insn.operands) > 2 else _c(1, value.dtype)
    count = count & _c(bits - 1, value.dtype)
    reverse = _c(-1, value.dtype)
    if m == "rol": result = (value << count) | (value >> ((reverse*count) & _c(bits-1, value.dtype)))
    else: result = (value >> count) | (value << ((reverse*count) & _c(bits-1, value.dtype)))
    self._write_operand(dst, result)

  def _bmi(self, m:str) -> None:
    dst = self.insn.operands[0]
    if m == "bextr":
      src, control = self.insn.operands[1:3]
      value, control = self._read_operand(src), self._read_operand(control)
      start, length = control & _c(0xff, control.dtype), (control >> _c(8, control.dtype)) & _c(0xff, control.dtype)
      bits = src.size * 8
      mask = (length >= _c(bits, length.dtype)).where(_c(_mask(src.size), value.dtype),
        (_c(1, value.dtype) << length.cast(value.dtype)) - _c(1, value.dtype))
      value = (value >> start.cast(value.dtype).minimum(_c(bits-1, value.dtype))) & mask
      value = (start < _c(bits, start.dtype)).where(value, _c(0, value.dtype))
    else:
      left, right = self.insn.operands[1:3]
      a, b = self._read_operand(left), self._read_operand(right)
      if m == "andn": value = (a ^ _c(_mask(dst.size), a.dtype)) & b
      elif m == "bzhi":
        index = b & _c(0xff, b.dtype)
        amount = index.minimum(_c(dst.size * 8, b.dtype)).cast(a.dtype)
        value = (index >= _c(dst.size * 8, b.dtype)).where(_c(0, a.dtype), a & ((_c(1, a.dtype) << amount) - _c(1, a.dtype)))
      elif m == "blsi": value = a & (-a)
      elif m == "blsr": value = a & (a - _c(1, a.dtype))
      else: value = a ^ (a - _c(1, a.dtype))
    self._write_operand(dst, value)

  def _sign_extend_rax(self, m:str) -> None:
    if m == "cdqe":
      value = self._read_gpr(cs_x86.X86_REG_EAX).cast(dtypes.int32).cast(dtypes.int64).cast(dtypes.uint64)
      self._write_gpr(cs_x86.X86_REG_RAX, value)
    else:
      src = cs_x86.X86_REG_RAX if m == "cqo" else cs_x86.X86_REG_EAX
      dst = cs_x86.X86_REG_RDX if m == "cqo" else cs_x86.X86_REG_EDX
      size = 8 if m == "cqo" else 4
      sign = self._read_gpr(src).cast(SINT_DT[size]) >> _c(size * 8 - 1, SINT_DT[size])
      self._write_gpr(dst, sign.cast(UINT_DT[size]))

  def _unsigned_div_128(self, hi:UOp, lo:UOp, divisor:UOp) -> tuple[UOp, UOp]:
    quotient, remainder = _c(0), _c(0)
    for i in reversed(range(128)):
      bit = ((hi if i >= 64 else lo) >> _c(i % 64)) & _c(1)
      carry = remainder >> _c(63)
      shifted = (remainder << _c(1)) | bit
      subtract = carry.ne(_c(0)) | (shifted >= divisor)
      remainder = subtract.where(shifted - divisor, shifted)
      if i < 64: quotient = quotient | (subtract.cast(dtypes.uint64) << _c(i))
    return quotient, remainder

  def _div(self, signed:bool) -> None:
    op, size = self.insn.operands[0], self.insn.operands[0].size
    divisor = self._read_operand(op)
    if size == 8:
      hi, lo = self._read_gpr(cs_x86.X86_REG_RDX), self._read_gpr(cs_x86.X86_REG_RAX)
      if signed:
        sign = _c(1 << 63)
        negative = (hi & sign).ne(_c(0))
        divisor_negative = (divisor & sign).ne(_c(0))
        abs_lo = negative.where(-lo, lo)
        abs_hi = negative.where(~hi + lo.eq(_c(0)).cast(dtypes.uint64), hi)
        quotient, remainder = self._unsigned_div_128(abs_hi, abs_lo, divisor_negative.where(-divisor, divisor))
        quotient, remainder = (negative ^ divisor_negative).where(-quotient, quotient), negative.where(-remainder, remainder)
      else: quotient, remainder = self._unsigned_div_128(hi, lo, divisor)
    else:
      wide_size = size * 2
      wide_udt, wide_sdt = UINT_DT[wide_size], SINT_DT[wide_size]
      if size == 1: dividend = self._read_gpr(cs_x86.X86_REG_AX)
      else:
        hi_reg = {2:cs_x86.X86_REG_DX, 4:cs_x86.X86_REG_EDX}[size]
        lo_reg = {2:cs_x86.X86_REG_AX, 4:cs_x86.X86_REG_EAX}[size]
        dividend = (self._read_gpr(hi_reg).cast(wide_udt) << _c(size * 8, wide_udt)) | self._read_gpr(lo_reg).cast(wide_udt)
      divisor = divisor.cast(SINT_DT[size] if signed else UINT_DT[size]).cast(wide_sdt if signed else wide_udt)
      if signed: dividend = dividend.bitcast(wide_sdt)
      quotient, remainder = dividend.alu(Ops.TRUNCDIV, divisor), dividend.alu(Ops.TRUNCMOD, divisor)
    if size == 1:
      value = quotient.cast(dtypes.uint8).cast(dtypes.uint16) | (remainder.cast(dtypes.uint8).cast(dtypes.uint16) << _c(8, dtypes.uint16))
      self._write_gpr(cs_x86.X86_REG_AX, value)
    else:
      self._write_gpr({2:cs_x86.X86_REG_AX, 4:cs_x86.X86_REG_EAX, 8:cs_x86.X86_REG_RAX}[size], quotient.cast(UINT_DT[size]))
      self._write_gpr({2:cs_x86.X86_REG_DX, 4:cs_x86.X86_REG_EDX, 8:cs_x86.X86_REG_RDX}[size], remainder.cast(UINT_DT[size]))

  def _push(self) -> None:
    op = self.insn.operands[0]
    rsp = self._read_gpr(cs_x86.X86_REG_RSP) - _c(8)
    self._write_gpr(cs_x86.X86_REG_RSP, rsp)
    self._store(rsp, self._read_operand(op, 8), 8)

  def _pop(self) -> None:
    op = self.insn.operands[0]
    rsp = self._read_gpr(cs_x86.X86_REG_RSP)
    self._write_operand(op, self._load(rsp, 8))
    self._write_gpr(cs_x86.X86_REG_RSP, rsp + _c(8))

  def _condition(self, cc:str) -> UOp:
    if cc in ("e", "z"): return self._flag(ZF)
    if cc in ("ne", "nz"): return self._flag(ZF).logical_not()
    if cc in ("s",): return self._flag(SF)
    if cc in ("ns",): return self._flag(SF).logical_not()
    if cc in ("o",): return self._flag(OF)
    if cc in ("no",): return self._flag(OF).logical_not()
    if cc in ("b", "c", "nae"): return self._flag(CF)
    if cc in ("ae", "nb", "nc"): return self._flag(CF).logical_not()
    if cc in ("be", "na"): return self._flag(CF) | self._flag(ZF)
    if cc in ("a", "nbe"): return self._flag(CF).logical_not() & self._flag(ZF).logical_not()
    if cc in ("l", "nge"): return self._flag(SF) ^ self._flag(OF)
    if cc in ("ge", "nl"): return self._flag(SF).eq(self._flag(OF))
    if cc in ("le", "ng"): return self._flag(ZF) | (self._flag(SF) ^ self._flag(OF))
    if cc in ("g", "nle"): return self._flag(ZF).logical_not() & self._flag(SF).eq(self._flag(OF))
    if cc in ("p", "pe"): return self._flag(PF)
    if cc in ("np", "po"): return self._flag(PF).logical_not()
    raise NotImplementedError(f"condition code {cc}")

  def _cmov(self, cc:str) -> None:
    dst, src = self.insn.operands
    self._write_operand(dst, self._condition(cc).where(self._read_operand(src, dst.size), self._read_operand(dst)))

  def _setcc(self, cc:str) -> None:
    self._write_operand(self.insn.operands[0], self._condition(cc).cast(dtypes.uint8))

  def _xmm_number(self, reg:int) -> int:
    name = self.insn.reg_name(reg)
    return int(name.removeprefix("xmm").removeprefix("ymm").removeprefix("zmm"))
  def _float_type(self, m:str): return dtypes.float32 if m.endswith(("ss", "ps")) else dtypes.float64
  def _vector_size(self, reg:int) -> int:
    return {"x":16, "y":32, "z":64}[self.insn.reg_name(reg)[0]]
  def _vec_read(self, reg:int, size:int, count:int|None=None) -> list[UOp]:
    count = self._vector_size(reg) // size if count is None else count
    values = []
    for i in range(count):
      bit = i * size * 8
      raw = XMM.index(_c(self._xmm_number(reg) * 8 + bit // 64)).load()
      values.append((raw >> _c(bit % 64)).cast(UINT_DT[size]))
    return values
  def _vec_write(self, reg:int, values:list[UOp], size:int, predicated:bool=True) -> None:
    if predicated and (mask_match := re.search(r"\{k([0-7])\}", self.insn.op_str)) is not None:
      mask = MASKS.index(_c(int(mask_match[1]))).load()
      zeroing = "{z}" in self.insn.op_str
      old = self._vec_read(reg, size, len(values))
      values = [((mask >> _c(i)) & _c(1)).ne(_c(0)).where(value, _c(0, UINT_DT[size]) if zeroing else previous)
                for i,(value,previous) in enumerate(zip(values, old))]
    words:dict[int, UOp] = {}
    for i, value in enumerate(values):
      bit = i * size * 8
      word, shift = bit // 64, bit % 64
      if word not in words: words[word] = XMM.index(_c(self._xmm_number(reg) * 8 + word)).load()
      mask = _c(_mask(size) << shift)
      bits = value.cast(UINT_DT[size]).cast(dtypes.uint64) << _c(shift)
      words[word] = (words[word] & (mask ^ _c(_mask(8)))) | bits
    for word, value in words.items(): self.stores.append(XMM.index(_c(self._xmm_number(reg) * 8 + word)).store(value))
    if self.insn.reg_name(reg).startswith("xmm") and self.insn.mnemonic.startswith("v"):
      for word in range(2, 8): self.stores.append(XMM.index(_c(self._xmm_number(reg) * 8 + word)).store(_c(0)))
    elif self.insn.reg_name(reg).startswith("ymm") and self.insn.mnemonic.startswith("v"):
      for word in range(4, 8): self.stores.append(XMM.index(_c(self._xmm_number(reg) * 8 + word)).store(_c(0)))
  def _read_vector_operand(self, op, size:int, count:int) -> list[UOp]:
    if op.type == cs_x86.X86_OP_REG: return self._vec_read(op.reg, size, count)
    broadcast = "{1to" in self.insn.op_str
    values = [self._load(self._address(op.mem) + _c(i * size), size) for i in range(1 if broadcast else count)]
    return values * count if broadcast else values
  def _vector_operands(self, m:str) -> tuple:
    ops = [op for op in self.insn.operands if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    return (ops[0], ops[0], ops[1]) if len(ops) == 2 else (ops[0], ops[1], ops[2])
  def _move_vector(self, m:str) -> None:
    dst, src = [op for op in self.insn.operands if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    size = 1 if m.endswith(("dqu8", "dqa8")) else 2 if m.endswith(("dqu16", "dqa16")) else \
      8 if m.endswith(("upd", "apd", "lpd", "dqu64", "dqa64", "mpd", "mq")) else 4
    count = (dst.size if dst.type == cs_x86.X86_OP_MEM else src.size if src.type == cs_x86.X86_OP_MEM else self._vector_size(dst.reg)) // size
    values = self._read_vector_operand(src, size, count)
    if dst.type == cs_x86.X86_OP_REG: self._vec_write(dst.reg, values, size)
    else:
      mask_match = re.search(r"\{k([0-7])\}", self.insn.op_str)
      mask = MASKS.index(_c(int(mask_match[1]))).load() if mask_match is not None else _c(_mask(8))
      for i, value in enumerate(values):
        address = self._address(dst.mem) + _c(i * size)
        enabled = ((mask >> _c(i)) & _c(1)).ne(_c(0))
        self._store(address, enabled.where(value, self._load(address, size)), size)
  def _integer_vector(self, m:str) -> None:
    dst, left, right = self._vector_operands(m)
    op = m[1:] if m.startswith("v") else m
    size = 4 if op in ("pand", "por", "pxor") else {"b":1, "w":2, "d":4, "q":8}[op[-1]]
    count = self._vector_size(dst.reg) // size
    a, b = self._read_vector_operand(left, size, count), self._read_vector_operand(right, size, count)
    if op.startswith("padd"): values = [x+y for x,y in zip(a,b)]
    elif op.startswith("psub"): values = [x-y for x,y in zip(a,b)]
    elif op == "pmulhuw": values = [(x.cast(dtypes.uint32) * y.cast(dtypes.uint32)) >> _c(16) for x,y in zip(a,b)]
    elif op == "pmulhw": values = [(x.cast(dtypes.int16).cast(dtypes.int32) * y.cast(dtypes.int16).cast(dtypes.int32)) >> _c(16) for x,y in zip(a,b)]
    elif op == "pmuludq": values = [(x & _c(0xffffffff)) * (y & _c(0xffffffff)) for x,y in zip(a,b)]
    elif op == "pmuldq": values = [(x.cast(dtypes.uint32).cast(dtypes.int32).cast(dtypes.int64) * \
      y.cast(dtypes.uint32).cast(dtypes.int32).cast(dtypes.int64)).cast(dtypes.uint64) for x,y in zip(a,b)]
    elif op.startswith("pmul"): values = [x*y for x,y in zip(a,b)]
    elif op.startswith("pand"): values = [x&y for x,y in zip(a,b)]
    elif op.startswith("por"): values = [x|y for x,y in zip(a,b)]
    else: values = [x^y for x,y in zip(a,b)]
    self._vec_write(dst.reg, values, size)

  def _pack(self, m:str) -> None:
    dst, left, right = self._vector_operands(m)
    src_size = 4 if m.endswith("dw") else 2
    dst_size = src_size // 2
    src_dt, dst_dt = SINT_DT[src_size], UINT_DT[dst_size]
    unsigned = "us" in m
    lo, hi = (0, (1 << (dst_size * 8)) - 1) if unsigned else (-(1 << (dst_size * 8 - 1)), (1 << (dst_size * 8 - 1)) - 1)
    a = self._read_vector_operand(left, src_size, self._vector_size(dst.reg) // src_size)
    b = self._read_vector_operand(right, src_size, self._vector_size(dst.reg) // src_size)
    values = []
    for base in range(0, len(a), 16 // src_size):
      for value in a[base:base+16//src_size] + b[base:base+16//src_size]:
        value = value.cast(src_dt).maximum(_c(lo, src_dt)).minimum(_c(hi, src_dt))
        values.append(value.cast(dst_dt))
    self._vec_write(dst.reg, values, dst_size)

  def _ternlog(self, m:str) -> None:
    dst, left, right, imm = self.insn.operands
    size = 4 if m.endswith("d") else 8
    count = self._vector_size(dst.reg) // size
    a, b = self._read_vector_operand(dst, size, count), self._read_vector_operand(left, size, count)
    c = self._read_vector_operand(right, size, count)
    values = []
    for x,y,z in zip(a,b,c):
      value = _c(0, UINT_DT[size])
      for bit in range(size * 8):
        index = ((x >> _c(bit)) & _c(1)) * _c(4) + ((y >> _c(bit)) & _c(1)) * _c(2) + ((z >> _c(bit)) & _c(1))
        value = value | (((_c(imm.imm) >> index) & _c(1)) << _c(bit))
      values.append(value)
    self._vec_write(dst.reg, values, size)

  def _integer_minmax(self, m:str) -> None:
    dst, left, right = self._vector_operands(m)
    size = {"b":1, "w":2, "d":4, "q":8}[m[-1]]
    signed = m.startswith(("vpmaxs", "vpmins"))
    count = self._vector_size(dst.reg) // size
    a, b = self._read_vector_operand(left, size, count), self._read_vector_operand(right, size, count)
    if signed:
      a = [x.cast(SINT_DT[size]) for x in a]
      b = [x.cast(SINT_DT[size]) for x in b]
    values = [x.maximum(y) if m.startswith("vpmax") else x.minimum(y) for x,y in zip(a,b)]
    self._vec_write(dst.reg, values, size)

  def _shift_vector(self, m:str) -> None:
    if m.endswith("dq"): raise NotImplementedError(f"byte vector shift {m}")
    dst, left, right = self._vector_operands(m)
    size = {"w":2, "d":4, "q":8}[m[-1]]
    count = self._vector_size(dst.reg) // size
    values = self._read_vector_operand(left, size, count)
    op = m[1:] if m.startswith("v") else m
    variable = op.startswith(("psllv", "psrlv", "psrav", "prolv", "prorv"))
    amounts = self._read_vector_operand(right, size, count) if variable else \
      [_c(right.imm, UINT_DT[size]) if right.type == cs_x86.X86_OP_IMM else self._read_vector_operand(right, size, 1)[0]] * count
    shifted = []
    for value,amount in zip(values, amounts):
      if op.startswith("prol"): result = (value << amount) | (value >> ((_c(-1, UINT_DT[size])*amount) & _c(size*8-1, UINT_DT[size])))
      elif op.startswith("pror"): result = (value >> amount) | (value << ((_c(-1, UINT_DT[size])*amount) & _c(size*8-1, UINT_DT[size])))
      elif op.startswith("psll"): result = value << amount
      elif op.startswith("psrl"): result = value >> amount
      else: result = value.cast(SINT_DT[size]) >> amount.cast(SINT_DT[size])
      shifted.append(result.cast(UINT_DT[size]))
    self._vec_write(dst.reg, shifted, size)

  def _vector_to_mask(self, m:str) -> None:
    dst, src = self.insn.operands
    size = {"d":4, "q":8, "w":2, "b":1}[m[-3]]
    values = self._read_vector_operand(src, size, self._vector_size(src.reg) // size)
    bits = _c(0)
    for i,value in enumerate(values): bits = bits | ((value >> _c(size * 8 - 1)).cast(dtypes.uint64) << _c(i))
    self.stores.append(MASKS.index(_c(int(self.insn.reg_name(dst.reg)[1:]))).store(bits))

  def _mask_to_vector(self, m:str) -> None:
    dst, src = self.insn.operands
    size = {"b":1, "w":2, "d":4, "q":8}[m[-1]]
    mask = MASKS.index(_c(int(self.insn.reg_name(src.reg)[1:]))).load()
    values = [((mask >> _c(i)) & _c(1)).cast(UINT_DT[size]) * _c(_mask(size), UINT_DT[size]) for i in range(self._vector_size(dst.reg)//size)]
    self._vec_write(dst.reg, values, size)

  def _extend_vector(self, m:str) -> None:
    dst, src = self.insn.operands
    signed = m.startswith("vpmovs")
    src_size = {"b":1, "w":2, "d":4, "q":8}[m[-2]]
    dst_size = {"b":1, "w":2, "d":4, "q":8}[m[-1]]
    count = src.size // src_size if dst.type == cs_x86.X86_OP_MEM or dst_size < src_size else self._vector_size(dst.reg) // dst_size
    values = self._read_vector_operand(src, src_size, count)
    values = [value.cast(SINT_DT[src_size] if signed else UINT_DT[src_size]).cast(UINT_DT[dst_size]) for value in values]
    if dst.type == cs_x86.X86_OP_MEM:
      for i,value in enumerate(values): self._store(self._address(dst.mem) + _c(i * dst_size), value, dst_size)
    else:
      if dst_size < src_size: values += [_c(0, UINT_DT[dst_size])] * (self._vector_size(dst.reg) // dst_size - len(values))
      self._vec_write(dst.reg, values, dst_size)

  def _logic_vector(self, m:str) -> None:
    dst, left, right = self._vector_operands(m)
    size = 8 if m.endswith("pd") else 4
    count = self._vector_size(dst.reg) // size
    a, b = self._read_vector_operand(left, size, count), self._read_vector_operand(right, size, count)
    if "andn" in m: a = [x ^ _c(_mask(size), UINT_DT[size]) for x in a]
    op = "xor" if "xor" in m else "and" if "and" in m else "or"
    self._vec_write(dst.reg, [x^y if op == "xor" else x&y if op == "and" else x|y for x,y in zip(a,b)], size)
  def _binary_vector(self, m:str) -> None:
    dst, left, right = self._vector_operands(m)
    dt, size = self._float_type(m), 4 if m.endswith("ps") else 8
    count = self._vector_size(dst.reg) // size
    a = [x.bitcast(dt) for x in self._read_vector_operand(left, size, count)]
    b = [x.bitcast(dt) for x in self._read_vector_operand(right, size, count)]
    op = m.removeprefix("v")
    values = [x+y if op.startswith("add") else x-y if op.startswith("sub") else x*y if op.startswith("mul") else x/y if op.startswith("div")
              else x.minimum(y) if op.startswith("min") else x.maximum(y) for x,y in zip(a,b)]
    self._vec_write(dst.reg, [x.bitcast(UINT_DT[size]) for x in values], size)
  def _broadcast(self, m:str) -> None:
    dst, src = [op for op in self.insn.operands if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    if "64x4" in m:
      values = self._read_vector_operand(src, 8, 4)
      return self._vec_write(dst.reg, values * (self._vector_size(dst.reg) // 32), 8)
    if m.endswith(("128", "x4")):
      values = self._read_vector_operand(src, 4, 4)
      return self._vec_write(dst.reg, values * (self._vector_size(dst.reg) // 16), 4)
    size = 8 if m.endswith(("sd", "q")) else 4 if m.endswith(("ss", "d")) else {"b":1, "w":2}[m[-1]]
    count = self._vector_size(dst.reg) // size
    if src.type == cs_x86.X86_OP_REG and not self.insn.reg_name(src.reg).startswith(("xmm", "ymm", "zmm")):
      values = [self._read_gpr(src.reg, size)]
    else: values = self._read_vector_operand(src, size, 1)
    self._vec_write(dst.reg, values * count, size)
  def _expand(self, m:str) -> None:
    dst, src = self.insn.operands[0], self.insn.operands[-1]
    size = 4 if m.endswith("ps") else 8
    count = self._vector_size(dst.reg) // size
    source = self._read_vector_operand(src, size, count)
    old = self._vec_read(dst.reg, size, count)
    mask_match = re.search(r"\{k([0-7])\}", self.insn.op_str)
    mask = MASKS.index(_c(int(mask_match[1]))).load() if mask_match is not None else _c(_mask(8))
    prefix = _c(0)
    values = []
    for i in range(count):
      enabled = ((mask >> _c(i)) & _c(1)).ne(_c(0))
      value = _c(0, UINT_DT[size]) if "{z}" in self.insn.op_str else old[i]
      for j,candidate in enumerate(source): value = (enabled & prefix.eq(_c(j))).where(candidate, value)
      values.append(value)
      prefix = prefix + enabled.cast(dtypes.uint64)
    self._vec_write(dst.reg, values, size, predicated=False)

  def _horizontal_add(self, m:str) -> None:
    dst, left, right = self._vector_operands(m)
    count = self._vector_size(dst.reg) // 4
    a = [x.bitcast(dtypes.float32) for x in self._read_vector_operand(left, 4, count)]
    b = [x.bitcast(dtypes.float32) for x in self._read_vector_operand(right, 4, count)]
    values = []
    for base in range(0, count, 4): values += [a[base]+a[base+1], a[base+2]+a[base+3], b[base]+b[base+1], b[base+2]+b[base+3]]
    self._vec_write(dst.reg, [x.bitcast(dtypes.uint32) for x in values], 4)

  def _fma_vector(self, m:str) -> None:
    ops = [op for op in self.insn.operands if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    dst, left, right = ops
    dt, size = self._float_type(m), 4 if m.endswith(("ss", "ps")) else 8
    count = 1 if m.endswith(("ss", "sd")) else self._vector_size(dst.reg) // size
    a = [x.bitcast(dt) for x in self._read_vector_operand(dst, size, count)]
    b = [x.bitcast(dt) for x in self._read_vector_operand(left, size, count)]
    c = [x.bitcast(dt) for x in self._read_vector_operand(right, size, count)]
    form = int(unwrap(re.search(r"(132|213|231)", m))[1])  # operand ordering
    if form == 132: product, addend = [x*z for x,z in zip(a,c)], b
    elif form == 213: product, addend = [y*x for y,x in zip(b,a)], c
    else: product, addend = [y*z for y,z in zip(b,c)], a
    if m.startswith("vfnm"): product = [-x for x in product]
    values = [x-y for x,y in zip(product,addend)] if "msub" in m else [x+y for x,y in zip(product,addend)]
    if m.endswith(("ss", "sd")): return self._write_scalar_merged(dst, left, values[0].bitcast(UINT_DT[size]), size)
    self._vec_write(dst.reg, [x.bitcast(UINT_DT[size]) for x in values], size)
  def _move_between_gpr_xmm(self, m:str) -> None:
    dst, src = self.insn.operands
    size = 4 if m.endswith("d") else 8
    if dst.type == cs_x86.X86_OP_REG and self.insn.reg_name(dst.reg).startswith(("xmm", "ymm", "zmm")):
      value = self._vec_read(src.reg, size, 1)[0] if src.type == cs_x86.X86_OP_REG and \
        self.insn.reg_name(src.reg).startswith(("xmm", "ymm", "zmm")) else self._read_operand(src, size)
      self._vec_write(dst.reg, [value], size)
    else:
      value = self._vec_read(src.reg, size, 1)[0]
      self._write_operand(dst, value)

  def _move_mask_from_vector(self, m:str) -> None:
    dst, src = self.insn.operands
    size = 1 if "mskb" in m else 8 if m.endswith("pd") else 4
    values = self._vec_read(src.reg, size)
    bits = _c(0)
    for i,value in enumerate(values): bits = bits | (((value >> _c(size * 8 - 1)) & _c(1)) << _c(i))
    self._write_operand(dst, bits)

  def _convert(self, m:str) -> None:
    name = m.removeprefix("v").removeprefix("cvt")
    ops = self.insn.operands
    dst, src = ops[0], ops[-2] if ops[-1].type == cs_x86.X86_OP_IMM else ops[-1]
    if name.startswith("t") and name.endswith(("2si", "2usi")):
      dt = dtypes.float32 if "ss2" in name else dtypes.float64
      value = UOp(Ops.TRUNC, src=(self._read_xmm(src, "ss" if dt == dtypes.float32 else "sd"),))
      return self._write_operand(dst, value.cast(UINT_DT[dst.size] if name.endswith("usi") else SINT_DT[dst.size]))
    if "si2" in name:
      dt = dtypes.float32 if name.endswith("ss") else dtypes.float64
      value = self._read_operand(src).cast(UINT_DT[src.size] if name.startswith("usi2") else SINT_DT[src.size]).cast(dt)
      if len(ops) == 3: return self._write_scalar_merged(dst, ops[1], value.bitcast(UINT_DT[dt.itemsize]), dt.itemsize)
      return self._write_xmm(dst.reg, value, "ss" if dt == dtypes.float32 else "sd")
    if name in ("ss2sd", "sd2ss"):
      dt = dtypes.float64 if name == "ss2sd" else dtypes.float32
      value = self._read_xmm(src, "ss" if name == "ss2sd" else "sd").cast(dt)
      if len(ops) == 3: return self._write_scalar_merged(dst, ops[1], value.bitcast(UINT_DT[dt.itemsize]), dt.itemsize)
      return self._write_xmm(dst.reg, value, "sd" if name == "ss2sd" else "ss")
    vector_conversions = {
      "dq2ps":(4, 4, dtypes.float32, True), "ps2dq":(4, 4, dtypes.int32, False), "tps2dq":(4, 4, dtypes.int32, False),
      "dq2pd":(4, 8, dtypes.float64, True), "pd2ps":(8, 4, dtypes.float32, False), "ps2pd":(4, 8, dtypes.float64, False),
      "ph2ps":(2, 4, dtypes.float32, False), "ps2ph":(4, 2, dtypes.half, False), "udq2ps":(4, 4, dtypes.float32, False),
      "tps2uqq":(4, 8, dtypes.uint64, False), "tps2qq":(4, 8, dtypes.int64, False), "tps2uqd":(4, 4, dtypes.uint32, False),
      "tps2qd":(4, 4, dtypes.int32, False), "tpd2uqq":(8, 8, dtypes.uint64, False), "tpd2qq":(8, 8, dtypes.int64, False),
      "tpd2uqd":(8, 4, dtypes.uint32, False), "tpd2qd":(8, 4, dtypes.int32, False),
      "qq2ps":(8, 4, dtypes.float32, True), "uqq2ps":(8, 4, dtypes.float32, False),
      "qq2pd":(8, 8, dtypes.float64, True), "uqq2pd":(8, 8, dtypes.float64, False),
    }
    if name not in vector_conversions: raise NotImplementedError(f"conversion {m}")
    src_size, dst_size, dst_dt, signed = vector_conversions[name]
    source_kind = name.split("2")[0]
    src_dt = dtypes.half if "ph" in source_kind else dtypes.float32 if "ps" in source_kind else dtypes.float64 if "pd" in source_kind else \
      SINT_DT[src_size] if signed else UINT_DT[src_size]
    # Conversion count is set by the destination width (or by the source for narrowing stores to memory).
    count = self._vector_size(src.reg) // src_size if dst.type == cs_x86.X86_OP_MEM else self._vector_size(dst.reg) // dst_size
    values = self._read_vector_operand(src, src_size, count)
    rounding = ops[-1].imm & 7 if name == "ps2ph" and ops[-1].type == cs_x86.X86_OP_IMM else 0
    converted = []
    for value in values:
      if name == "ph2ps":
        converted.append(_half_to_float(value))
        continue
      if name == "ps2ph":
        converted.append(_float_to_half(value, rounding))
        continue
      value = value.bitcast(src_dt) if src_dt in (dtypes.half, dtypes.float32, dtypes.float64) else value.cast(src_dt)
      if name.startswith(("tps2", "tpd2")): value = UOp(Ops.TRUNC, src=(value,))
      elif name == "ps2dq": value = value.round()
      converted.append(value.cast(dst_dt).bitcast(UINT_DT[dst_size]) if dst_dt in (dtypes.half, dtypes.float32, dtypes.float64)
                       else value.cast(dst_dt).cast(UINT_DT[dst_size]))
    if dst.type == cs_x86.X86_OP_MEM:
      for i,value in enumerate(converted): self._store(self._address(dst.mem) + _c(i * dst_size), value, dst_size)
      return
    converted += [_c(0, UINT_DT[dst_size])] * (self._vector_size(dst.reg) // dst_size - len(converted))
    self._vec_write(dst.reg, converted, dst_size)

  def _call(self) -> None:
    target = self.insn.operands[0].imm
    symbol, ret_dt, arg_dts = _external_symbol(target)
    if symbol == "__extendhfsf2":
      value = self._vec_read(cs_x86.X86_REG_XMM0, 2, 1)[0]
      return self._write_xmm(cs_x86.X86_REG_XMM0, _half_to_float(value), "ss")
    if symbol == "__truncsfhf2":
      value = self._vec_read(cs_x86.X86_REG_XMM0, 4, 1)[0]
      return self._vec_write(cs_x86.X86_REG_XMM0, [_float_to_half(value)], 2)
    args = [self._vec_read(getattr(cs_x86, f"X86_REG_XMM{i}"), dt.itemsize, 1)[0].bitcast(dt) for i,dt in enumerate(arg_dts)]
    result = UOp.native(symbol, dtype=ret_dt).call(*args)
    self._write_xmm(cs_x86.X86_REG_XMM0, result, "ss" if ret_dt == dtypes.float32 else "sd")

  def _compare_vector_mask(self, m:str) -> None:
    dst = self.insn.operands[0]
    ops = [op for op in self.insn.operands[1:] if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    left, right = (dst, ops[0]) if len(self.insn.operands) == 2 else (ops[0], ops[1])
    size = 4 if m.endswith(("ss", "ps")) else 8
    count = 1 if m.endswith(("ss", "sd")) else self._vector_size(left.reg) // size
    dt = dtypes.float32 if size == 4 else dtypes.float64
    a = [x.bitcast(dt) for x in self._read_vector_operand(left, size, count)]
    b = [x.bitcast(dt) for x in self._read_vector_operand(right, size, count)]
    cc = m[3 if m.startswith("cmp") else 4:-2]
    bits = _c(0)
    for i,(x,y) in enumerate(zip(a,b)):
      unordered = x.ne(x) | y.ne(y)
      ordered = unordered.logical_not()
      if cc in ("eq", "o", "ord", "eq_uq"): cond = (unordered | x.eq(y)) if cc == "eq_uq" else ordered & x.eq(y) if cc == "eq" else ordered
      elif cc in ("ne", "neq", "unord", "neq_oq"):
        cond = (ordered & x.ne(y)) if cc == "neq_oq" else unordered | x.ne(y) if cc != "unord" else unordered
      elif cc == "lt": cond = ordered & (x < y)
      elif cc == "le": cond = ordered & (x <= y)
      elif cc == "gt": cond = ordered & (x > y)
      elif cc == "ge": cond = ordered & (x >= y)
      elif cc == "nlt": cond = unordered | (x >= y)
      elif cc == "nle": cond = unordered | (x > y)
      elif cc == "ngt": cond = unordered | (x <= y)
      elif cc == "nge": cond = unordered | (x < y)
      else: raise NotImplementedError(f"vector comparison {m}")
      bits = bits | (cond.cast(dtypes.uint64) << _c(i))
    if self.insn.reg_name(dst.reg).startswith("k"):
      if (wm := re.search(r"\{k([0-7])\}", self.insn.op_str)) is not None:
        mask = MASKS.index(_c(int(wm[1]))).load()
        bits = bits & mask
      self.stores.append(MASKS.index(_c(int(self.insn.reg_name(dst.reg)[1:]))).store(bits))
    else:
      values = [((bits >> _c(i)) & _c(1)).cast(UINT_DT[size]) * _c(_mask(size), UINT_DT[size]) for i in range(count)]
      self._vec_write(dst.reg, values, size, predicated=False)

  def _shuffle_dup(self, m:str) -> None:
    dst, src = self.insn.operands[0], self.insn.operands[-1]
    size = 8 if m.endswith("ddup") else 4
    values = self._read_vector_operand(src, size, self._vector_size(dst.reg) // size)
    odd = m.endswith("shdup")
    self._vec_write(dst.reg, [values[(i | 1) if odd else (i & ~1)] for i in range(len(values))], size)

  def _insert_q(self) -> None:
    dst, src, length, index = self.insn.operands
    n = length.imm or 64
    shift = index.imm
    mask = (_mask(8) if n == 64 else (1 << n) - 1) << shift
    value = (self._vec_read(dst.reg, 8, 1)[0] & _c(mask ^ _mask(8))) | ((self._vec_read(src.reg, 8, 1)[0] << _c(shift)) & _c(mask))
    self._vec_write(dst.reg, [value], 8)

  def _insert_ps(self, m:str) -> None:
    dst, left, right, imm = self.insn.operands
    values = self._vec_read(left.reg, 4)
    source = self._read_vector_operand(right, 4, 4)
    values[(imm.imm >> 4) & 3] = source[(imm.imm >> 6) & 3]
    for i in range(4):
      if imm.imm & (1 << i): values[i] = _c(0, dtypes.uint32)
    self._vec_write(dst.reg, values, 4)

  def _compare_integer_mask(self, m:str) -> None:
    ops = [op for op in self.insn.operands if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    dst, left, right = (self.insn.operands[0], *ops) if self.insn.reg_name(self.insn.operands[0].reg).startswith("k") else ops
    size = {"b":1, "w":2, "d":4, "q":8}[m[-1]]
    body = m[5:-1]
    aliases = {"ne":"neq", "e":"eq", "nle":"gt", "nlt":"ge", "nleu":"ugt", "nltu":"uge", "ngt":"le", "nge":"lt",
               "ltu":"ult", "leu":"ule", "gtu":"ugt", "geu":"uge"}
    cc = aliases.get(body, body)
    if cc not in ("neq", "ult", "ule", "ugt", "uge", "eq", "lt", "le", "gt", "ge"):
      raise NotImplementedError(f"integer vector comparison {m}")
    count = self._vector_size(left.reg) // size
    a, b = self._read_vector_operand(left, size, count), self._read_vector_operand(right, size, count)
    if cc[0] != "u":
      a = [x.cast(SINT_DT[size]) for x in a]
      b = [x.cast(SINT_DT[size]) for x in b]
    bits = _c(0)
    for i,(x,y) in enumerate(zip(a,b)):
      op = cc[-2:]
      cond = x.eq(y) if op == "eq" and cc != "neq" else x.ne(y) if cc == "neq" else x < y if op == "lt" else \
        x <= y if op == "le" else x > y if op == "gt" else x >= y
      bits = bits | (cond.cast(dtypes.uint64) << _c(i))
    if self.insn.reg_name(dst.reg).startswith("k"):
      if (wm := re.search(r"\{k([0-7])\}", self.insn.op_str)) is not None:
        mask = MASKS.index(_c(int(wm[1]))).load()
        bits = bits & mask
      self.stores.append(MASKS.index(_c(int(self.insn.reg_name(dst.reg)[1:]))).store(bits))
    else:
      values = [((bits >> _c(i)) & _c(1)).cast(UINT_DT[size]) * _c(_mask(size), UINT_DT[size]) for i in range(count)]
      self._vec_write(dst.reg, values, size, predicated=False)

  def _insert_int(self, m:str) -> None:
    ops = self.insn.operands
    dst, left, right, imm = (ops[0], ops[0], ops[1], ops[2]) if len(ops) == 3 else ops
    size = 1 if m.endswith("b") else 2 if m.endswith("w") else 8 if m.endswith("q") else 4
    values = self._vec_read(left.reg, size)
    values[imm.imm] = self._read_operand(right, size)
    self._vec_write(dst.reg, values, size)

  def _extract_int(self, m:str) -> None:
    dst, src, imm = self.insn.operands
    size = 1 if m.endswith("b") else 2 if m.endswith("w") else 8 if m.endswith("q") else 4
    self._write_operand(dst, self._vec_read(src.reg, size)[imm.imm])

  def _permute_pd_imm(self) -> None:
    dst, src, imm = [op for op in self.insn.operands if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    values = self._read_vector_operand(src, 8, self._vector_size(dst.reg) // 8)
    self._vec_write(dst.reg, [values[(i & ~1) + ((imm.imm >> i) & 1)] for i in range(len(values))], 8)

  def _shuffle(self, m:str) -> None:
    ops = [op for op in self.insn.operands if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    dst, left, right, imm = ops if len(ops) == 4 else (ops[0], ops[0], ops[1], ops[2])
    size = 4 if m.endswith("ps") else 8
    count = self._vector_size(dst.reg) // size
    a, b = self._read_vector_operand(left, size, count), self._read_vector_operand(right, size, count)
    values = []
    for base in range(0, count, 16 // size):
      if size == 4: values += [a[base+(imm.imm&3)], a[base+((imm.imm>>2)&3)], b[base+((imm.imm>>4)&3)], b[base+((imm.imm>>6)&3)]]
      else: values += [a[base+(imm.imm&1)], b[base+((imm.imm>>1)&1)]]
    self._vec_write(dst.reg, values, size)

  def _move_low_high(self, m:str) -> None:
    dst, left, right = self._vector_operands(m)
    a, b = self._vec_read(left.reg, 4), self._vec_read(right.reg, 4)
    values = a[:2] + b[:2] if m.endswith("lhps") else b[2:] + a[2:]
    self._vec_write(dst.reg, values, 4)

  def _move_high_double(self, m:str) -> None:
    dst, src = self.insn.operands[0], self.insn.operands[-1]
    if dst.type == cs_x86.X86_OP_MEM: return self._store(self._address(dst.mem), self._vec_read(src.reg, 8)[1], 8)
    left = self.insn.operands[1] if m.startswith("v") else dst
    values = self._vec_read(left.reg, 8)
    values[1] = self._read_operand(src, 8)
    self._vec_write(dst.reg, values, 8)

  def _gather(self, m:str) -> None:
    dst = self.insn.operands[0]
    mem = next(op for op in self.insn.operands if op.type == cs_x86.X86_OP_MEM)
    size = 8 if m.endswith(("pd", "dq", "qq")) else 4
    count = self._vector_size(dst.reg) // size
    indices = self._vec_read(mem.mem.index, 4 if m.startswith("vgatherd") else 8, count)
    if "gatherd" in m: indices = [index.cast(dtypes.int32).cast(dtypes.int64).cast(dtypes.uint64) for index in indices]
    base = self._dynamic(("rip",)) if mem.mem.base == cs_x86.X86_REG_RIP else \
      self._read_gpr(mem.mem.base, 8) if mem.mem.base else _c(0)
    mask_match = re.search(r"\{k([0-7])\}", self.insn.op_str)
    mask = MASKS.index(_c(int(mask_match[1]))).load() if mask_match is not None else _c(_mask(8))
    disp = 0 if mem.mem.base == cs_x86.X86_REG_RIP or not self.insn.disp_size else self._dynamic(("disp",))
    addresses = [base + index.cast(dtypes.uint64) * _c(mem.mem.scale) + disp for index in indices]
    fallback = REGS.index(_c(0)).cast(dtypes.uint64)
    for i,address in enumerate(addresses): fallback = ((mask >> _c(i)) & _c(1)).ne(_c(0)).where(address, fallback)
    values = []
    for i,address in enumerate(addresses):
      enabled = ((mask >> _c(i)) & _c(1)).ne(_c(0))
      values.append(self._load(enabled.where(address, fallback), size))
    self._vec_write(dst.reg, values, size)

  def _scatter(self, m:str) -> None:
    mem = next(op for op in self.insn.operands if op.type == cs_x86.X86_OP_MEM)
    src = next(op for op in reversed(self.insn.operands) if op.type == cs_x86.X86_OP_REG and not self.insn.reg_name(op.reg).startswith("k"))
    size = 8 if m.endswith(("qq", "dq")) else 4
    count = self._vector_size(src.reg) // size
    indices = self._vec_read(mem.mem.index, 4 if "scatterd" in m else 8, count)
    if "scatterd" in m: indices = [index.cast(dtypes.int32).cast(dtypes.int64).cast(dtypes.uint64) for index in indices]
    base = self._dynamic(("rip",)) if mem.mem.base == cs_x86.X86_REG_RIP else \
      self._read_gpr(mem.mem.base, 8) if mem.mem.base else _c(0)
    mask_match = re.search(r"\{k([0-7])\}", self.insn.op_str)
    mask = MASKS.index(_c(int(mask_match[1]))).load() if mask_match is not None else _c(_mask(8))
    disp = 0 if mem.mem.base == cs_x86.X86_REG_RIP or not self.insn.disp_size else self._dynamic(("disp",))
    addresses = [base + index.cast(dtypes.uint64) * _c(mem.mem.scale) + disp for index in indices]
    values = self._vec_read(src.reg, size, count)
    fallback_address = REGS.index(_c(0)).cast(dtypes.uint64)
    fallback_value = _c(0, UINT_DT[size])
    for i in reversed(range(count)):
      enabled = ((mask >> _c(i)) & _c(1)).ne(_c(0))
      fallback_address = enabled.where(addresses[i], fallback_address)
      fallback_value = enabled.where(values[i], fallback_value)
    for i,(address,value) in enumerate(zip(addresses, values)):
      enabled = ((mask >> _c(i)) & _c(1)).ne(_c(0))
      address = enabled.where(address, fallback_address)
      old = self._load(address, size)
      self._store(address, enabled.where(value, mask.ne(_c(0)).where(fallback_value, old)), size)

  def _align_vector(self, m:str) -> None:
    dst, left, right, imm = self.insn.operands
    size = 1 if m.endswith("alignr") else 4 if m.endswith("d") else 8
    count = self._vector_size(dst.reg) // size
    if size == 1:
      a = self._read_vector_operand(right, size, count)
      b = self._read_vector_operand(left, size, count)
      values = []
      for base in range(0, count, 16): values += (a[base:base+16] + b[base:base+16])[imm.imm:imm.imm+16]
    else: values = (self._read_vector_operand(right, size, count) + self._read_vector_operand(left, size, count))[imm.imm:imm.imm+count]
    self._vec_write(dst.reg, values, size)

  def _permute_128(self, m:str) -> None:
    dst, left, right, imm = self.insn.operands
    a = self._read_vector_operand(left, 4, self._vector_size(left.reg) // 4)
    b = self._read_vector_operand(right, 4, self._vector_size(right.reg) // 4)
    values = []
    for half in range(2):
      if imm.imm & (1 << (3 + half * 4)):
        values += [_c(0, dtypes.uint32)] * 4
        continue
      selected = (imm.imm >> (half * 4)) & 3
      source = a if selected < 2 else b
      start = (selected & 1) * 4
      values += source[start:start+4]
    self._vec_write(dst.reg, values, 4)

  def _insert_extract_128(self, m:str) -> None:
    dst, src, imm = self.insn.operands[0], self.insn.operands[-2], self.insn.operands[-1]
    size = 8 if "64x4" in m else 4
    chunk = (32 if "64x4" in m or "32x8" in m else 16) // size
    if m.startswith("vinsert"):
      left = next(op for op in self.insn.operands[1:] if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k"))
      values = self._vec_read(left.reg, size)
      values[imm.imm*chunk:imm.imm*chunk+chunk] = self._read_vector_operand(src, size, chunk)
      return self._vec_write(dst.reg, values, size)
    values = self._read_vector_operand(src, size, self._vector_size(src.reg) // size)[imm.imm*chunk:imm.imm*chunk+chunk]
    if dst.type == cs_x86.X86_OP_REG: return self._vec_write(dst.reg, values, size)
    for i,value in enumerate(values): self._store(self._address(dst.mem) + _c(i*size), value, size)

  def _permute_qwords(self, m:str) -> None:
    dst, src, imm = self.insn.operands
    values = self._read_vector_operand(src, 8, self._vector_size(src.reg) // 8)
    self._vec_write(dst.reg, [values[(imm.imm >> (2*(i%4))) & 3] for i in range(self._vector_size(dst.reg)//8)], 8)

  def _select_lanes(self, values:list[UOp], indices:list[UOp], size:int) -> list[UOp]:
    selected = []
    for index in indices:
      index = index & _c(len(values) - 1, index.dtype)
      value = values[0]
      for i,candidate in enumerate(values[1:], 1): value = index.eq(_c(i)).where(candidate, value)
      selected.append(value)
    return selected

  def _permute_two(self, m:str) -> None:
    dst, indices, right = self._vector_operands(m)
    size = 4 if m.endswith("ps") or (m.endswith("d") and not m.endswith("pd")) else 8
    count = self._vector_size(dst.reg) // size
    values = self._vec_read(dst.reg, size, count) + self._read_vector_operand(right, size, count)
    permuted = self._select_lanes(values, self._read_vector_operand(indices, size, count), size)
    self._vec_write(dst.reg, permuted, size)

  def _permute_variable(self, m:str) -> None:
    dst, indices, src = self._vector_operands(m)
    size = 4 if m.endswith(("ps", "d")) else 8
    count = self._vector_size(dst.reg) // size
    source = self._read_vector_operand(src, size, count)
    values = self._select_lanes(source, self._read_vector_operand(indices, size, count), size)
    self._vec_write(dst.reg, values, size)

  def _blend_variable(self, m:str) -> None:
    dst, left, right, mask = self.insn.operands
    size = 4 if m.endswith("ps") else 8
    count = self._vector_size(dst.reg) // size
    a, b = self._vec_read(left.reg, size, count), self._read_vector_operand(right, size, count)
    masks = self._vec_read(mask.reg, size, count)
    values = [_bool(v >> _c(size * 8 - 1, v.dtype)).where(y, x) for x,y,v in zip(a, b, masks)]
    self._vec_write(dst.reg, values, size, predicated=False)

  def _blend_masked(self, m:str) -> None:
    dst, left, right = [op for op in self.insn.operands if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    size = 1 if m.endswith("mb") else 2 if m.endswith("mw") else 4 if m.endswith(("mps", "md")) else 8
    count = self._vector_size(dst.reg) // size
    a, b = self._read_vector_operand(left, size, count), self._read_vector_operand(right, size, count)
    mask_match = re.search(r"\{k([0-7])\}", self.insn.op_str)
    mask = MASKS.index(_c(int(mask_match[1]))).load() if mask_match is not None else _c(_mask(8))
    values = [((mask >> _c(i)) & _c(1)).ne(_c(0)).where(y, x) for i,(x,y) in enumerate(zip(a,b))]
    self._vec_write(dst.reg, values, size, predicated=False)

  def _blend(self, m:str) -> None:
    dst, left, right, imm = self.insn.operands
    size = 2 if m.endswith("w") else 4 if m.endswith("ps") or (m.endswith("d") and not m.endswith("pd")) else 8
    count = self._vector_size(dst.reg) // size
    a, b = self._read_vector_operand(left, size, count), self._read_vector_operand(right, size, count)
    self._vec_write(dst.reg, [y if imm.imm & (1 << i) else x for i,(x,y) in enumerate(zip(a,b))], size)

  def _permute_i2(self, m:str) -> None:
    dst, left, right = self._vector_operands(m)
    size = 4 if m.endswith("ps") or (m.endswith("d") and not m.endswith("pd")) else 8
    count = self._vector_size(dst.reg) // size
    indices = self._vec_read(dst.reg, size, count)
    values = self._read_vector_operand(left, size, count) + self._read_vector_operand(right, size, count)
    permuted = self._select_lanes(values, indices, size)
    self._vec_write(dst.reg, permuted, size)

  def _round_vector(self, m:str) -> None:
    dst, src, imm = self.insn.operands[0], self.insn.operands[-2], self.insn.operands[-1]
    dt, size = self._float_type(m), 4 if m.endswith(("ss", "ps")) else 8
    count = 1 if m.endswith(("ss", "sd")) else self._vector_size(dst.reg) // size
    values = []
    for value in self._read_vector_operand(src, size, count):
      value = value.bitcast(dt)
      truncated = UOp(Ops.TRUNC, src=(value,))
      value = value.round() if imm.imm & 3 == 0 else (value < truncated).where(truncated - _c(1, dt), truncated) if imm.imm & 3 == 1 else \
        (value > truncated).where(truncated + _c(1, dt), truncated) if imm.imm & 3 == 2 else truncated
      values.append(value.bitcast(UINT_DT[size]))
    if m.endswith(("ss", "sd")) and len(self.insn.operands) == 4:
      return self._write_scalar_merged(dst, self.insn.operands[1], values[0], size)
    self._vec_write(dst.reg, values, size)

  def _sqrt_vector(self, m:str) -> None:
    dst, src = self.insn.operands[0], self.insn.operands[-1]
    dt, size = self._float_type(m), 4 if m.endswith(("ss", "ps")) else 8
    count = 1 if m.endswith(("ss", "sd")) else self._vector_size(dst.reg) // size
    values = [value.bitcast(dt).sqrt().bitcast(UINT_DT[size]) for value in self._read_vector_operand(src, size, count)]
    if m.endswith(("ss", "sd")) and len(self.insn.operands) == 3:
      return self._write_scalar_merged(dst, self.insn.operands[1], values[0], size)
    self._vec_write(dst.reg, values, size)

  def _shuffle_words(self, m:str) -> None:
    dst, left, right = self._vector_operands(m)
    imm = self.insn.operands[-1].imm
    values = self._read_vector_operand(left, 2, self._vector_size(dst.reg) // 2)
    result = list(values)
    for base in range(0, len(values), 8):
      start = base if m.endswith("lw") else base + 4
      for i in range(4): result[start+i] = values[start + ((imm >> (2*i)) & 3)]
    self._vec_write(dst.reg, result, 2)

  def _shift_bytes(self, m:str) -> None:
    dst, left, right = self._vector_operands(m)
    values = self._read_vector_operand(left, 1, self._vector_size(dst.reg))
    amount = right.imm
    shifted = []
    for base in range(0, len(values), 16):
      chunk = values[base:base+16]
      shifted += ([_c(0, dtypes.uint8)] * amount + chunk)[:16] if "lldq" in m else (chunk + [_c(0, dtypes.uint8)] * amount)[amount:amount+16]
    self._vec_write(dst.reg, shifted, 1)

  def _sad_bytes(self, m:str) -> None:
    dst, left, right = self._vector_operands(m)
    a = self._read_vector_operand(left, 1, self._vector_size(dst.reg))
    b = self._read_vector_operand(right, 1, self._vector_size(dst.reg))
    values = []
    for base in range(0, len(a), 8):
      total = _c(0, dtypes.uint16)
      for x,y in zip(a[base:base+8], b[base:base+8]):
        total = total + (x.maximum(y) - x.minimum(y)).cast(dtypes.uint16)
      values.append(total)
    self._vec_write(dst.reg, values, 8)

  def _shuffle_bytes(self, m:str) -> None:
    dst, left, right = self._vector_operands(m)
    count = self._vector_size(dst.reg)
    a, b = self._read_vector_operand(left, 1, count), self._read_vector_operand(right, 1, count)
    values = []
    for lane,index in enumerate(b):
      value = _c(0, dtypes.uint8)
      for i in range(16): value = (index & _c(0x8f, dtypes.uint8)).eq(_c(i)).where(a[lane // 16 * 16 + i], value)
      values.append(value)
    self._vec_write(dst.reg, values, 1)

  def _gf2_affine(self, m:str) -> None:
    dst, left, right, imm = self.insn.operands
    count = self._vector_size(dst.reg) // 8
    vectors = self._vec_read(dst.reg, 8, count)
    matrices = self._read_vector_operand(left, 8, count)
    values = []
    for vector,matrix in zip(vectors,matrices):
      result = _c(0)
      for byte in range(8):
        row = (matrix >> _c((7-byte)*8)) & _c(0xff)
        parity = vector & row
        parity = (parity ^ (parity >> _c(32))) & _c(0xffffffff)
        parity = (parity ^ (parity >> _c(16))) & _c(0xffff)
        parity = (parity ^ (parity >> _c(8))) & _c(0xff)
        parity = (parity ^ (parity >> _c(4))) & _c(0xf)
        parity = (parity ^ (parity >> _c(2))) & _c(3)
        parity = (parity ^ (parity >> _c(1))) & _c(1)
        result = result | (((parity ^ _c((imm.imm >> byte) & 1)) & _c(1)) << _c(byte))
      values.append(result)
    self._vec_write(dst.reg, values, 8)

  def _test_vector(self, m:str) -> None:
    dst = self.insn.operands[0]
    left, right = [op for op in self.insn.operands[1:] if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    size = {"b":1, "w":2, "d":4, "q":8}[m[-1]]
    count = self._vector_size(left.reg) // size
    a, b = self._read_vector_operand(left, size, count), self._read_vector_operand(right, size, count)
    bits = _c(0)
    for i,(x,y) in enumerate(zip(a,b)):
      nonzero = (x & y).ne(_c(0, UINT_DT[size]))
      cond = nonzero.logical_not() if "nm" in m else nonzero
      bits = bits | (cond.cast(dtypes.uint64) << _c(i))
    if (wm := re.search(r"\{k([0-7])\}", self.insn.op_str)) is not None:
      mask = MASKS.index(_c(int(wm[1]))).load()
      bits = bits & mask
    self.stores.append(MASKS.index(_c(int(self.insn.reg_name(dst.reg)[1:]))).store(bits))

  def _shuffle_dwords(self, m:str) -> None:
    dst, src, imm = [op for op in self.insn.operands if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    values = self._read_vector_operand(src, 4, self._vector_size(dst.reg) // 4 if dst.type == cs_x86.X86_OP_REG else src.size // 4)
    shuffled = []
    for base in range(0, len(values), 4): shuffled += [values[base+((imm.imm >> (2*i)) & 3)] for i in range(4)]
    self._vec_write(dst.reg, shuffled, 4)

  def _shuffle_chunks(self, m:str) -> None:
    ops = [op for op in self.insn.operands if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    dst, left, right, imm = ops
    size = 8 if "64x2" in m else 4
    chunk = 16 // size
    count = self._vector_size(dst.reg) // size
    a, b = self._read_vector_operand(left, size, count), self._read_vector_operand(right, size, count)
    values = []
    for i in range(count // chunk):
      source = a if i < count // (2 * chunk) else b
      selected = (imm.imm >> (2*i)) & 3
      values += source[selected*chunk:(selected+1)*chunk]
    self._vec_write(dst.reg, values, size)

  def _unpack(self, m:str) -> None:
    dst, left, right = self._vector_operands(m)
    kind = m.removeprefix("v").removeprefix("punpck").removeprefix("unpck")
    size = {"bw":1, "wd":2, "dq":4, "qdq":8, "ps":4, "pd":8}[kind[1:]]
    count = self._vector_size(dst.reg) // size
    a, b = self._read_vector_operand(left, size, count), self._read_vector_operand(right, size, count)
    values = []
    for base in range(0, count, 16 // size):
      half = 8 // size
      start = base if kind.startswith("l") else base + half
      for i in range(half): values += [a[start+i], b[start+i]]
    self._vec_write(dst.reg, values, size)

  def _test_mask(self, m:str) -> None:
    left, right = self.insn.operands
    a = MASKS.index(_c(int(self.insn.reg_name(left.reg)[1:]))).load()
    b = MASKS.index(_c(int(self.insn.reg_name(right.reg)[1:]))).load()
    self._set_flag(ZF, (a | b).eq(_c(0)))
    self._set_flag(CF, (a | b).eq(_c(_mask({"kortestb":1, "kortestw":2, "kortestd":4, "kortestq":8}[m]))))

  def _unpack_mask(self, m:str) -> None:
    dst, left, right = self.insn.operands
    shift = {"kunpckbw":8, "kunpckwd":16, "kunpckdq":32}[m]
    a = MASKS.index(_c(int(self.insn.reg_name(left.reg)[1:]))).load()
    b = MASKS.index(_c(int(self.insn.reg_name(right.reg)[1:]))).load()
    self.stores.append(MASKS.index(_c(int(self.insn.reg_name(dst.reg)[1:]))).store((a << _c(shift)) | b))

  def _move_mask(self, m:str) -> None:
    dst, src = self.insn.operands
    if dst.type == cs_x86.X86_OP_MEM:
      value = MASKS.index(_c(int(self.insn.reg_name(src.reg)[1:]))).load()
      return self._store(self._address(dst.mem), value, dst.size)
    if src.type == cs_x86.X86_OP_MEM:
      value = self._load(self._address(src.mem), src.size).cast(dtypes.uint64)
      return self.stores.append(MASKS.index(_c(int(self.insn.reg_name(dst.reg)[1:]))).store(value))
    if self.insn.reg_name(dst.reg).startswith("k"):
      value = MASKS.index(_c(int(self.insn.reg_name(src.reg)[1:]))).load() if self.insn.reg_name(src.reg).startswith("k") else \
        self._read_operand(src).cast(dtypes.uint64)
      self.stores.append(MASKS.index(_c(int(self.insn.reg_name(dst.reg)[1:]))).store(value))
    else:
      value = MASKS.index(_c(int(self.insn.reg_name(src.reg)[1:]))).load()
      self._write_operand(dst, value)

  def _shift_mask(self, m:str) -> None:
    dst, src, amount = self.insn.operands
    value = MASKS.index(_c(int(self.insn.reg_name(src.reg)[1:]))).load()
    value = value << _c(amount.imm) if m.startswith("kshiftl") else value >> _c(amount.imm)
    value = value & _c(_mask({"b":1, "w":2, "d":4, "q":8}[m[-1]]))
    self.stores.append(MASKS.index(_c(int(self.insn.reg_name(dst.reg)[1:]))).store(value))

  def _logic_mask(self, m:str) -> None:
    if m.startswith("knot"):
      dst, src = self.insn.operands
      values = [~MASKS.index(_c(int(self.insn.reg_name(src.reg)[1:]))).load()]
    else:
      dst, left, right = self.insn.operands
      a = MASKS.index(_c(int(self.insn.reg_name(left.reg)[1:]))).load()
      b = MASKS.index(_c(int(self.insn.reg_name(right.reg)[1:]))).load()
      values = [(a | b) if m.startswith("kor") else (a & b) if m.startswith("kand") else ~(a ^ b) if m.startswith("kxnor") else (a ^ b)]
    self.stores.append(MASKS.index(_c(int(self.insn.reg_name(dst.reg)[1:]))).store(values[0]))

  def _read_xmm(self, op, m:str) -> UOp:
    dt, size = self._float_type(m), 4 if m.endswith("ss") else 8
    if op.type == cs_x86.X86_OP_REG:
      bits = XMM.index(_c(self._xmm_number(op.reg) * 8)).load()
      return bits.cast(dtypes.uint32).bitcast(dt) if size == 4 else bits.bitcast(dt)
    bits = self._read_operand(op, size)
    return bits.bitcast(dt)

  def _write_xmm(self, reg:int, value:UOp, m:str) -> None:
    self._vec_write(reg, [value.bitcast(dtypes.uint32 if m.endswith("ss") else dtypes.uint64)], 4 if m.endswith("ss") else 8)

  def _write_scalar_merged(self, dst, left, value:UOp, size:int) -> None:
    values = self._vec_read(left.reg, size)
    if (wm := re.search(r"\{k([0-7])\}", self.insn.op_str)) is not None:
      enabled = (MASKS.index(_c(int(wm[1]))).load() & _c(1)).ne(_c(0))
      old = self._vec_read(dst.reg, size)[0]
      values[0] = enabled.where(value, _c(0, UINT_DT[size]) if "{z}" in self.insn.op_str else old)
    else: values[0] = value
    self._vec_write(dst.reg, values, size, predicated=False)

  def _move_xmm(self, m:str) -> None:
    ops = [op for op in self.insn.operands if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    dst, src = ops[0], ops[-1]
    value = self._read_xmm(src, m)
    if dst.type != cs_x86.X86_OP_REG:
      if (wm := re.search(r"\{k([0-7])\}", self.insn.op_str)) is not None:
        enabled = (MASKS.index(_c(int(wm[1]))).load() & _c(1)).ne(_c(0))
        value = enabled.where(value, self._load(self._address(dst.mem), dst.size).bitcast(self._float_type(m)))
      return self._store(self._address(dst.mem), value.bitcast(UINT_DT[dst.size]), dst.size)
    size = 4 if m.endswith("ss") else 8
    if len(ops) == 3: return self._write_scalar_merged(dst, ops[1], value.bitcast(UINT_DT[size]), size)
    if src.type == cs_x86.X86_OP_MEM:
      return self._vec_write(dst.reg, [value.bitcast(UINT_DT[size])] + [_c(0, UINT_DT[size])] * (16 // size - 1), size)
    self._write_xmm(dst.reg, value, m)

  def _binary_xmm(self, m:str) -> None:
    ops = [op for op in self.insn.operands if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    dst, left, right = (ops[0], ops[0], ops[1]) if len(ops) == 2 else (ops[0], ops[1], ops[2])
    a, b = self._read_xmm(left, m), self._read_xmm(right, m)
    op = m.removeprefix("v")
    result = a + b if op.startswith("add") else a - b if op.startswith("sub") else a * b if op.startswith("mul") else \
      a / b if op.startswith("div") else a.minimum(b) if op.startswith("min") else a.maximum(b)
    if len(ops) == 3:
      size = 4 if m.endswith("ss") else 8
      return self._write_scalar_merged(dst, left, result.bitcast(UINT_DT[size]), size)
    self._write_xmm(dst.reg, result, m)

  def _compare_xmm(self, m:str) -> None:
    a, b = [self._read_xmm(op, m) for op in self.insn.operands]
    unordered = a.ne(a) | b.ne(b)
    self._set_flag(ZF, unordered | a.eq(b))
    self._set_flag(PF, unordered)
    self._set_flag(CF, unordered | (a < b))
    for flag in (OF, SF, AF): self._set_flag(flag, _c(0, dtypes.bool))

COND_TAKEN, COND_NOT_TAKEN, UNCOND = range(3)

def lift(calls:list[UOp], base:int=0, name:str="x86", dynamic_values:list[int]|None=None) -> UOp:
  """Lift decoded x86 CALLs into the routed CFG structure shared with the AMD emulator."""
  insts = {call.body.arg.code.address:call.body.arg.code for call in calls}
  leaders = {base}
  for insn in insts.values():
    if X86Machine._is_branch(insn):
      if insn.group(cs_x86.X86_GRP_JUMP) and insn.operands[0].type == cs_x86.X86_OP_IMM: leaders.add(insn.operands[0].imm)
      leaders.add(insn.address + insn.size)
  starts = sorted(leaders & insts.keys())
  blocks:dict[int, list[int]] = {}
  paths:dict[int, dict[int, int]] = {}
  for i, start in enumerate(starts):
    end = starts[i+1] if i+1 < len(starts) else calls[-1].body.arg.code.address + calls[-1].body.arg.code.size
    blocks[start] = [pc for pc in insts if start <= pc < end]
    last = insts[blocks[start][-1]]
    fallthrough = last.address + last.size
    if last.group(cs_x86.X86_GRP_RET): paths[start] = {}
    elif last.group(cs_x86.X86_GRP_CALL): paths[start] = {fallthrough:UNCOND}
    elif last.group(cs_x86.X86_GRP_JUMP):
      target = last.operands[0].imm
      paths[start] = {target:UNCOND} if last.mnemonic == "jmp" else {target:COND_TAKEN, fallthrough:COND_NOT_TAKEN}
    else: paths[start] = {fallthrough:UNCOND} if fallthrough in insts else {}
  regions = cfg_regions(paths, base)

  # One route slot is the x86 RIP. AMD uses the same structure with one route per wave.
  routes = UOp.alloc((1,), dtypes.uint64, 6, AddrSpace.REG)
  active = UOp.alloc((1,), dtypes.bool, 7, AddrSpace.REG)
  dynamic_values = [] if dynamic_values is None else dynamic_values
  dynamic = UOp.param(5, dtypes.uint64, (1,), name="dynamic")
  route = UOp.param(6, dtypes.uint64, (1,), name="route")
  taken = UOp.param(7, dtypes.uint64, name="taken", addrspace=AddrSpace.ALU)
  fallthrough = UOp.param(8, dtypes.uint64, name="fallthrough", addrspace=AddrSpace.ALU)
  buffers = {REGS:REGS, XMM:XMM, FLAGS:FLAGS, VMEM:VMEM, MASKS:MASKS, dynamic:dynamic, route:routes}
  initialized = routes.index(_c(0, dtypes.int)).store(_c(base))
  axes = itertools.count(10)

  def emit_block(block_pc:int, end:UOp, scopes:tuple[UOp, ...]) -> UOp:
    cond = UOp.const(True)
    instructions = []
    by_address = {call.body.arg.code.address:(i, call) for i,call in enumerate(calls)}
    for pc in blocks[block_pc]:
      inst_idx, native_call = by_address[pc]
      call, branch_cond = instruction_call(native_call, inst_idx)
      if branch_cond is not None: cond = branch_cond
      instructions.append(call)
    values:dict[UOp, UOp] = {}
    dsts = {kind:dst for dst,kind in paths[block_pc].items()}
    target = cond.where(taken, fallthrough) if len(dsts) == 2 else taken
    values.update({taken:_c(dsts[COND_TAKEN]), fallthrough:_c(dsts[COND_NOT_TAKEN])} if len(dsts) == 2
                  else {taken:_c(next(iter(dsts.values()), -1))})
    instructions.append(lower_body(route[0].store(target).sink(arg=KernelInfo("x86_branch"))))
    # Load dynamic fields inside the chunks instead of promoting thousands of scalar arguments through every CFG helper.
    loaded = []
    for call in instructions:
      args = []
      for b in call.src[1:]:
        if b.is_bound_var:
          slot = len(dynamic_values)
          dynamic_values.append(b.arg.val)
          args.append(dynamic.index(_c(slot, dtypes.int)).load())
        else: args.append(b)
      loaded.append(call.replace(src=(call.body, *args)))
    # Unlike GPU code, x86 kernels often contain one enormous straight-line block. Keep each lowered helper a manageable size.
    chunks = []
    for i in range(0, len(loaded), 128):
      chunk, chunk_bufs = instruction_block(loaded[i:i+128], STATE)
      if dynamic in chunk_bufs:
        dynamic_param = next(p for p in chunk.src[1].toposort() if p.op is Ops.PARAM and p.arg.slot == chunk_bufs.index(dynamic))
        chunk = chunk.substitute({dynamic:dynamic_param})
      chunk = chunk.substitute({chunk.src[0]:chunk.src[0].replace(arg=KernelInfo("x86_chunk"))})
      chunks.append(chunk.call(*chunk_bufs))
    body, bufs = instruction_block(chunks, STATE)
    args = [values[b] if b.addrspace is AddrSpace.ALU else buffers[b] for b in bufs]
    args += [_c(block_pc).after(end, *scopes)]
    params = [UOp.param(i, a.dtype, a.shape, addrspace=AddrSpace.ALU if i >= len(bufs) or bufs[i].addrspace is AddrSpace.ALU
                        else AddrSpace.GLOBAL, name=bufs[i].arg.name if i < len(bufs) else None) for i,a in enumerate(args)]
    w = UOp.range(1, 0, dtype=dtypes.int)
    gates = (UOp.range(params[bufs.index(route)][0].load().eq(params[-1]).cast(dtypes.uint64), 1, dtype=dtypes.int),)
    call_args = [p if b.addrspace is AddrSpace.ALU else p.after(*gates, w) for b,p in zip(bufs, params)]
    block = UOp.group(body.call(*call_args), *gates, w).end(*gates).end(w).sink(arg=KernelInfo("x86_block", optimized=True))
    return block.call(*args)

  return emit_cfg(regions, routes, active, _c(1), axes, emit_block, initialized).sink(VMEM, arg=KernelInfo(name, optimized=True))

class X86Machine:
  """A decoded function lifted to one CPU program. Integer arguments use the SysV register ABI."""
  def __init__(self, code:bytes, base:int=0):
    self.code, self.base = code, base
    self.calls = decode(code, base)
    self.insns = {call.body.arg.code.address:call.body.arg.code for call in self.calls}
    emu_dev = "CPU:CLANG" if getenv("EMU_CLANG", 0) else "CPU:LLVM"
    with Context(DEV=emu_dev, NOOPT=1, CHECK_OOB=0, TUPLE_ORDER=0, EMULATED_DTYPES=""):
      renderer = copy.copy(Device["CPU"].renderer)
      key = (code, base, type(renderer), renderer.target, *(x.value for x in to_program_config))
      if (cached:=method_cache.get(key)) is None:
        cache_stats["method_misses"] += 1
        dynamic_values:list[int] = []
        cached = to_program(lift(self.calls, base, "x86_function", dynamic_values), renderer)
        compact_method_programs()
        cached = method_cache[key] = compact_program(cached) if not VIZ.value and not PROFILE.value else cached
        method_dynamic[key] = dynamic_values
      else: cache_stats["method_hits"] += 1
      self.prg = cached
      values = method_dynamic[key]
      self._dynamic = (ctypes.c_uint64 * max(1, len(values)))(*values)

  @staticmethod
  def _is_branch(insn:CsInsn) -> bool:
    return insn.group(cs_x86.X86_GRP_JUMP) or insn.group(cs_x86.X86_GRP_RET) or insn.group(cs_x86.X86_GRP_CALL)

  def _buffer(self, ptr:int, size:int, dt) -> UOp:
    return UOp.from_buffer(Buffer("CPU", size * dt.itemsize, options=BufferSpec(external_ptr=ptr), preallocate=True), dt)

  def reset(self, stack_size:int=65536) -> None:
    self._regs, self._xmm = (ctypes.c_uint64 * 16)(), (ctypes.c_uint64 * 256)()
    self._flags, self._masks = (ctypes.c_uint64 * 6)(), (ctypes.c_uint64 * 8)()
    self._stack = (ctypes.c_uint8 * stack_size)()
    stack_top = ((ctypes.addressof(self._stack) + stack_size - 16) & ~0xf) + 8  # SysV function-entry alignment
    self._regs[GPR_NAMES.index("rsp")] = stack_top
    self._state = {
      0:self._buffer(ctypes.addressof(self._regs), 16, dtypes.uint64),
      1:self._buffer(ctypes.addressof(self._xmm), 256, dtypes.uint64),
      2:self._buffer(ctypes.addressof(self._flags), 6, dtypes.uint64),
      3:self._buffer(0, 1 << 48, dtypes.uint8),
      4:self._buffer(ctypes.addressof(self._masks), 8, dtypes.uint64),
      5:self._buffer(ctypes.addressof(self._dynamic), len(self._dynamic), dtypes.uint64),
    }

  def run(self, *args:int) -> int:
    self.reset()
    for reg, value in zip(("rdi", "rsi", "rdx", "rcx", "r8", "r9"), args): self._regs[GPR_NAMES.index(reg)] = value & _mask(8)
    return self._run()

  def run_abi(self, args_ptr:int) -> int:
    """Run a tinygrad CPU kernel, whose sole System V argument is the packed kernargs pointer."""
    self.reset()
    self._regs[GPR_NAMES.index("rdi")] = args_ptr
    return self._run()

  def run_i32(self, *args:int) -> int: return ctypes.c_int32(self.run(*args)).value
  def run_f32(self, *args:float) -> float:
    self.reset()
    for i, value in enumerate(args): self._xmm[i*8] = ctypes.c_uint32.from_buffer(ctypes.c_float(value)).value
    self._run()
    return ctypes.c_float.from_buffer(ctypes.c_uint32(self._xmm[0] & 0xffffffff)).value

  def run_f64(self, *args:float) -> float:
    self.reset()
    for i, value in enumerate(args): self._xmm[i*8] = ctypes.c_uint64.from_buffer(ctypes.c_double(value)).value
    self._run()
    return ctypes.c_double.from_buffer(ctypes.c_uint64(self._xmm[0])).value

  def _run(self) -> int:
    with Context(DEV="CPU", NOOPT=1, CHECK_OOB=0, EMULATED_DTYPES=""):
      args = [self._state[3]] * (max(p.arg.slot for p in self.prg.kernel_params) + 1)
      for p in self.prg.kernel_params: args[p.arg.slot] = self._state[p.arg.slot]
      run_linear(UOp(Ops.LINEAR, src=(self.prg.call(*args),)), input_uops=args, update_stats=False)
    return self._regs[0]
