"""RDNA3 instructions as the SQTT timing model sees them."""
from __future__ import annotations
import functools
from collections.abc import Iterator
from dataclasses import dataclass
from enum import IntEnum, auto
from tinygrad.renderer.amd import dsl
from tinygrad.renderer.amd.dsl import Inst, Reg
from tinygrad.runtime.autogen.amd.common import Fmt
from tinygrad.runtime.autogen.amd.rdna3 import ins as ir3
from tinygrad.runtime.autogen.amd.rdna3.enum import DSOp, HWREG, SOP2Op, SOPPOp, SOPKOp, VOP2Op, VOP3Op, VOP3SDOp, VOPCOp, VOPDOp
from tinygrad.runtime.autogen.amd.rdna3.str_pcode import PCODE
from test.mockgpu.amd.pcode import Token, tokenize

VCC, VCC_HI, EXEC, EXEC_HI, SCC, NULL, VGPR0 = (r.offset for r in (dsl.VCC_LO, dsl.VCC_HI, dsl.EXEC_LO, dsl.EXEC_HI, dsl.SCC, dsl.NULL, dsl.v))
SCALAR_REGS = 128                       # operand codes below this are registers
def is_vgpr(r:int) -> bool: return r >= VGPR0
def is_sgpr(r:int) -> bool: return r < VCC

class Kind(IntEnum):
  VALU = auto()
  TRANS = auto()
  SALU = auto()
  SMEM = auto()
  DS = auto()
  VMEM = auto()
  BRANCH = auto()
  BARRIER = auto()
  WAITCNT = auto()
  NOP = auto()
  DELAY = auto()
  END = auto()
  SOPP = auto()

class ValuClass(IntEnum):
  NORMAL = auto()
  QUARTER = auto()
  B64 = auto()
  F64 = auto()

FORMAT_KIND = {ir3.SOP1: Kind.SALU, ir3.SOP2: Kind.SALU, ir3.SOPC: Kind.SALU, ir3.SOPK: Kind.SALU, ir3.SMEM: Kind.SMEM, ir3.DS: Kind.DS,
               ir3.GLOBAL: Kind.VMEM, ir3.FLAT: Kind.VMEM, ir3.SCRATCH: Kind.VMEM, ir3.MUBUF: Kind.VMEM,
               ir3.MTBUF: Kind.VMEM, ir3.MIMG: Kind.VMEM}
SOPP_KIND = {SOPPOp.S_NOP: Kind.NOP, SOPPOp.S_DELAY_ALU: Kind.DELAY, SOPPOp.S_BARRIER: Kind.BARRIER, SOPPOp.S_ENDPGM: Kind.END}
BRANCHES = frozenset({SOPPOp.S_BRANCH, SOPPOp.S_CBRANCH_SCC0, SOPPOp.S_CBRANCH_SCC1, SOPPOp.S_CBRANCH_VCCZ, SOPPOp.S_CBRANCH_VCCNZ,
                      SOPPOp.S_CBRANCH_EXECZ, SOPPOp.S_CBRANCH_EXECNZ, SOPPOp.S_CBRANCH_CDBGSYS, SOPPOp.S_CBRANCH_CDBGUSER,
                      SOPPOp.S_CBRANCH_CDBGSYS_OR_USER, SOPPOp.S_CBRANCH_CDBGSYS_AND_USER})
WAITS = frozenset({SOPPOp.S_WAITCNT, SOPPOp.S_WAITCNT_DEPCTR, SOPKOp.S_WAITCNT_VSCNT, SOPKOp.S_WAITCNT_VMCNT, SOPKOp.S_WAITCNT_EXPCNT,
                   SOPKOp.S_WAITCNT_LGKMCNT})
DPP = (ir3.VOP1_DPP16, ir3.VOP1_DPP8, ir3.VOP2_DPP16, ir3.VOP2_DPP8, ir3.VOPC_DPP16, ir3.VOPC_DPP8, ir3.VOP3_DPP16, ir3.VOP3_DPP8,
       ir3.VOP3SD_DPP16, ir3.VOP3SD_DPP8, ir3.VOP3P_DPP16, ir3.VOP3P_DPP8)
DPP16 = (ir3.VOP1_DPP16, ir3.VOP2_DPP16, ir3.VOPC_DPP16, ir3.VOP3_DPP16, ir3.VOP3SD_DPP16, ir3.VOP3P_DPP16)

# VALU timing classes by VOP3 opcode
TRANS = frozenset({VOP3Op.V_EXP_F32, VOP3Op.V_LOG_F32, VOP3Op.V_RCP_F32, VOP3Op.V_RCP_IFLAG_F32, VOP3Op.V_RSQ_F32, VOP3Op.V_SQRT_F32,
                   VOP3Op.V_SIN_F32, VOP3Op.V_COS_F32, VOP3Op.V_EXP_F16, VOP3Op.V_LOG_F16, VOP3Op.V_RCP_F16, VOP3Op.V_RSQ_F16,
                   VOP3Op.V_SQRT_F16, VOP3Op.V_SIN_F16, VOP3Op.V_COS_F16})
QUARTER = frozenset({VOP3Op.V_MUL_LO_U32, VOP3Op.V_MUL_HI_U32, VOP3Op.V_MUL_HI_I32, VOP3SDOp.V_MAD_U64_U32, VOP3SDOp.V_MAD_I64_I32})
B64_SHIFTS = frozenset({VOP3Op.V_LSHLREV_B64, VOP3Op.V_LSHRREV_B64, VOP3Op.V_ASHRREV_I64})
CARRY_IN = frozenset({VOP3SDOp.V_ADD_CO_CI_U32, VOP3SDOp.V_SUB_CO_CI_U32, VOP3SDOp.V_SUBREV_CO_CI_U32})
CARRY = CARRY_IN | {VOP3SDOp.V_ADD_CO_U32, VOP3SDOp.V_SUB_CO_U32, VOP3SDOp.V_SUBREV_CO_U32}
# accumulators read their destination
ACCUMULATES = frozenset({VOP3Op.V_FMAC_F32, VOP3Op.V_FMAC_F16, VOP3Op.V_FMAC_DX9_ZERO_F32, VOP2Op.V_PK_FMAC_F16,
                         VOP2Op.V_DOT2ACC_F32_F16_E32})
VOPD_ACCUMULATES = frozenset({VOPDOp.V_DUAL_FMAC_F32, VOPDOp.V_DUAL_DOT2ACC_F32_F16, VOPDOp.V_DUAL_DOT2ACC_F32_BF16})

# E32 opcode offsets in the VOP3 opcode space
_E32_BASE = {ir3.VOP1: 384, ir3.VOP2: 256, ir3.VOPC: 0}
_VOP3_OPS = {op.value: op for op in (*VOP3Op, *VOP3SDOp)}
COMPARES = frozenset(_VOP3_OPS[op.value] for op in VOPCOp if op.value in _VOP3_OPS)

def vop3_op(inst:Inst):
  """A VALU op's VOP3 opcode, None for other formats."""
  if isinstance(inst, (ir3.VOP3, ir3.VOP3SD)): return inst.op
  if not isinstance(inst, (ir3.VOP1, ir3.VOP2, ir3.VOPC)): return None
  base = next(b for fmt, b in _E32_BASE.items() if isinstance(inst, fmt))
  return _VOP3_OPS.get(inst.op.value + base, inst.op)

def is_f64(inst:Inst) -> bool: return any(fmt is Fmt.FMT_NUM_F64 for fmt, _, _ in inst.operands.values())

def valu_class(inst:Inst) -> ValuClass:
  if isinstance(inst, ir3.VOPD): return ValuClass.NORMAL
  op = vop3_op(inst)
  if op in QUARTER: return ValuClass.QUARTER
  if op in B64_SHIFTS: return ValuClass.B64
  if is_f64(inst): return ValuClass.F64
  return ValuClass.NORMAL

def kind(inst:Inst) -> Kind:
  op = getattr(inst, 'op', None)
  if op in WAITS: return Kind.WAITCNT
  if isinstance(inst, ir3.SOPP): return SOPP_KIND.get(inst.op, Kind.BRANCH if inst.op in BRANCHES else Kind.SOPP)
  for fmt, k in FORMAT_KIND.items():
    if isinstance(inst, fmt): return k
  return Kind.TRANS if vop3_op(inst) in TRANS else Kind.VALU

def statements(code:str) -> Iterator[list[Token]]:
  for line in code.splitlines():
    for statement in line.split('//', 1)[0].split(';'):
      if not (statement := statement.strip()) or statement.startswith(('declare', '"')): continue
      if toks := [t for t in tokenize(statement) if t.type != 'EOF']: yield toks

class PcodeUse:
  """The special names an instruction's pseudocode reads and writes."""
  NAMES = frozenset(('SCC', 'EXEC', 'EXECZ', 'VCC', 'VCCZ', 'D0', 'MEM'))
  BLOCKS = frozenset(('if', 'elsif', 'else', 'endif', 'for', 'endfor'))

  def __init__(self, code:str):
    self.writes: set[str] = set()
    self.reads: set[str] = set()
    self.blocks: list[tuple[set[str], set[str]]] = []  # names written before each open if and names it assigns
    self.has_else: list[bool] = []
    for toks in statements(code): self.statement(toks)
    if 'EXECZ' in self.reads: self.reads.add('EXEC')
    if 'VCCZ' in self.reads: self.reads.add('VCC')

  def used(self, toks:list[Token]): self.reads |= {t.val for t in toks if t.type == 'IDENT' and t.val in self.NAMES} - self.writes

  def statement(self, toks:list[Token]):
    word = toks[0].val if toks[0].type == 'IDENT' else None
    if word in self.BLOCKS:
      self.used(toks)
      if word == 'if':
        self.blocks.append((set(self.writes), set()))
        self.has_else.append(False)
      elif word == 'else' and self.blocks: self.has_else[-1] = True
      elif word == 'endif' and self.blocks:
        before, assigned = self.blocks.pop()
        if not self.has_else.pop(): self.reads |= assigned - before
      return
    eq = next((i for i, t in enumerate(toks) if t.type in ('EQUALS', 'ASSIGN_OP')), None)
    if eq is None or word is None and toks[0].type != 'LBRACE':
      self.used(toks)
      return
    targets = [t.val for i, t in enumerate(toks[:eq]) if t.type == 'IDENT' and toks[i - 1].type != 'DOT'] if word is None else [word]
    if word is not None: self.used(toks[1:eq])
    self.used(toks[eq + 1:])
    for target in targets:
      if toks[eq].type == 'ASSIGN_OP' and target not in self.writes: self.reads.add(target)
      for _, assigned in self.blocks: assigned.add(target)
      self.writes.add(target)

@functools.cache
def pcode_use(op) -> PcodeUse: return PcodeUse(PCODE.get(op, ''))

DESTINATIONS = frozenset(('vdst', 'sdst', 'sdata'))

def regs(inst) -> tuple[dict[str, frozenset[int]], frozenset[int]]:
  """Registers read by operand name and registers written."""
  reads: dict[str, set[int]] = {}
  writes: set[int] = set()
  if isinstance(inst, ir3.VOPD): _vopd_regs(inst, reads, writes)
  else:
    for name in inst.operands:
      # VOP3 fields are src* where the table says vsrc*
      if not hasattr(inst, name): name = name.removeprefix('v')
      val = getattr(inst, name)
      if name in DESTINATIONS: writes |= _regs(val)
      else: _add_read(reads, name, _regs(val))
    _implicit_regs(inst, reads, writes)
  return {name: frozenset(rs) for name, rs in reads.items()}, frozenset(writes)

def _regs(val) -> set[int]:
  if not isinstance(val, Reg): return set()
  if SCALAR_REGS <= val.offset < VGPR0 and val.offset != SCC: return set()
  return set(range(val.offset, val.offset + val.sz))

def _add_read(reads:dict[str, set[int]], name:str, rs:set):
  if rs: reads.setdefault(name, set()).update(rs)

def _vopd_regs(inst:ir3.VOPD, reads:dict[str, set[int]], writes:set[int]):
  for side, op, dst, src0, src1 in (('x', inst.opx, inst.vdstx, inst.srcx0, inst.vsrcx1), ('y', inst.opy, inst.vdsty, inst.srcy0, inst.vsrcy1)):
    writes |= _regs(dst)
    _add_read(reads, 'src' + side + '0', _regs(src0))
    if op is not VOPDOp.V_DUAL_MOV_B32: _add_read(reads, 'vsrc' + side + '1', _regs(src1))
    if op in VOPD_ACCUMULATES: _add_read(reads, 'acc' + side, _regs(dst))

def _implicit_regs(inst, reads:dict[str, set[int]], writes:set[int]):
  # registers the encoding leaves out
  pcode = pcode_use(inst.op)
  if vop3_op(inst) in ACCUMULATES: _add_read(reads, 'acc', _regs(inst.vdst))
  if isinstance(inst, DPP): _add_read(reads, 'src0', _regs(inst.vsrc0))
  if 'EXEC' in pcode.writes:
    # a VOP3 v_cmpx does not write its sdst field
    if vop3_op(inst) in COMPARES: writes.clear()
    writes.add(EXEC)
  if isinstance(inst, ir3.VOPC) and 'EXEC' not in pcode.writes: writes.add(VCC)
  if isinstance(inst, ir3.VOP2):  # VCC is implicit in the E32 encoding
    if 'VCC' in pcode.reads: _add_read(reads, 'vcc', {VCC})
    if 'VCC' in pcode.writes: writes.add(VCC)
  if isinstance(inst, ir3.SOPP) and 'VCC' in pcode.reads: _add_read(reads, 'vcc', {VCC})
  if isinstance(inst, (ir3.SOP1, ir3.SOP2, ir3.SOPC, ir3.SOPK, ir3.SOPP, ir3.SMEM)):
    if 'SCC' in pcode.writes: writes.add(SCC)
    if 'SCC' in pcode.reads: _add_read(reads, 'scc', {SCC})
    if 'EXEC' in pcode.reads: _add_read(reads, 'exec', {EXEC})
    if 'D0' in pcode.reads: _add_read(reads, 'sdst', _regs(getattr(inst, 'sdst', None)))
  if isinstance(inst, ir3.SOPK) and 'D0' not in pcode.writes:  # s_cmpk and s_setreg read their sdst field
    compared = _regs(inst.sdst)
    writes -= compared
    _add_read(reads, 'sdst', compared)

SALU_MULTIPLIES = frozenset({SOP2Op.S_MUL_I32, SOP2Op.S_MUL_HI_U32, SOP2Op.S_MUL_HI_I32, SOPKOp.S_MULK_I32})
DPP_ROW_START = 0x100         # dpp_ctrl below this is a quad_perm
HWREG_ID = 0x3f               # s_getreg's register id field

@dataclass(frozen=True, eq=False)
class Op:
  """An instruction decoded once."""
  inst: Inst
  kind: Kind
  opcode: object                # the VOP3 opcode for a VALU op
  imm: int                      # simm16
  size: int                     # bytes
  cls: ValuClass|None           # None for TRANS
  dpp: int|None
  reads: dict[str, frozenset[int]]
  srcs: frozenset[int]
  writes: frozenset[int]
  vsrc: tuple[int, ...]
  vdst: frozenset[int]
  sgpr_srcs: tuple[int, ...]    # ascending
  sgpr_dsts: frozenset[int]
  scalar_srcs: tuple[int, ...]
  @staticmethod
  @functools.cache
  def decode(inst:Inst) -> Op:
    reads, writes = regs(inst)
    k, srcs = kind(inst), frozenset(r for rs in reads.values() for r in rs)
    opcode = vop3_op(inst) or getattr(inst, 'op', None)
    cls = valu_class(inst) if k is Kind.VALU else None
    dpp = inst.dpp if isinstance(inst, DPP16) else None
    return Op(inst, k, opcode, getattr(inst, 'simm16', 0), inst.size(), cls, dpp, reads, srcs, writes,
              vsrc=tuple(r for r in srcs if is_vgpr(r)), vdst=frozenset(r for r in writes if is_vgpr(r)),
              sgpr_srcs=tuple(sorted(r for r in srcs if is_sgpr(r))), sgpr_dsts=frozenset(r for r in writes if is_sgpr(r)),
              scalar_srcs=tuple(r for r in srcs if not is_vgpr(r)))

  @property
  def writes_sgpr(self) -> bool: return bool(self.sgpr_dsts)
  @functools.cached_property
  def addr_vgprs(self) -> int: return sum(is_vgpr(r) for r in self.reads.get('addr', ()))

  @property
  def trans(self) -> bool: return self.kind is Kind.TRANS
  @property
  def compare(self) -> bool: return self.opcode in COMPARES
  @property
  def carry(self) -> bool: return self.opcode in CARRY
  @property
  def carry_in(self) -> bool: return self.opcode in CARRY_IN
  @property
  def salu_multiply(self) -> bool: return self.opcode in SALU_MULTIPLIES
  @property
  def readfirstlane(self) -> bool: return self.opcode is VOP3Op.V_READFIRSTLANE_B32
  @property
  def reads_lane(self) -> bool: return self.opcode in (VOP3Op.V_READFIRSTLANE_B32, VOP3Op.V_READLANE_B32)
  @property
  def getreg(self) -> bool: return self.opcode is SOPKOp.S_GETREG_B32
  @functools.cached_property
  def acc_vgprs(self) -> frozenset[int]:
    return frozenset().union(*(self.reads.get(f, frozenset()) for f in ('acc', 'accx', 'accy')))
  @property
  def returns_vgpr(self) -> bool: return bool(self.vdst)  # a load or a returning atomic
  @functools.cached_property
  def writes_mem(self) -> bool: return 'MEM' in pcode_use(self.opcode).writes
  @functools.cached_property
  def atomic(self) -> bool: return self.writes_mem and 'MEM' in pcode_use(self.opcode).reads

  @property
  def branch_offset(self) -> int: return 4 * (((self.imm + 0x8000) & 0xffff) - 0x8000)  # in bytes
  @property
  def vop3_no_src2(self) -> bool:
    # its zero src2 field reads s0
    return isinstance(self.inst, (ir3.VOP3, ir3.VOP3SD, ir3.VOP3P)) and 'src2' not in self.inst.operands
  @property
  def row_dpp(self) -> bool: return self.dpp is not None and self.dpp >= DPP_ROW_START
  @property
  def offset(self) -> int: return getattr(self.inst, 'offset', 0)
  @property
  def getreg_reads_cycles(self) -> bool: return self.getreg and self.imm & HWREG_ID == HWREG.HW_REG_SHADER_CYCLES.value

# element bytes and offset stride of two-address DS ops
DS_TWO_ADDR = {DSOp.DS_LOAD_2ADDR_B32: (4, 1), DSOp.DS_LOAD_2ADDR_STRIDE64_B32: (4, 64), DSOp.DS_LOAD_2ADDR_B64: (8, 1),
               DSOp.DS_LOAD_2ADDR_STRIDE64_B64: (8, 64), DSOp.DS_STORE_2ADDR_B32: (4, 1), DSOp.DS_STORE_2ADDR_STRIDE64_B32: (4, 64),
               DSOp.DS_STORE_2ADDR_B64: (8, 1), DSOp.DS_STORE_2ADDR_STRIDE64_B64: (8, 64), DSOp.DS_STOREXCHG_2ADDR_RTN_B32: (4, 1),
               DSOp.DS_STOREXCHG_2ADDR_STRIDE64_RTN_B32: (4, 64), DSOp.DS_STOREXCHG_2ADDR_RTN_B64: (8, 1),
               DSOp.DS_STOREXCHG_2ADDR_STRIDE64_RTN_B64: (8, 64)}

def lds_width(inst:ir3.DS) -> int:
  """Request width in bits of a one-address DS op."""
  return inst.op_bits.get('data0', inst.op_bits.get('vdst', 32))

def ds_addresses(inst:ir3.DS, base:list[int]) -> list[list[int]]:
  """Byte address per lane, one list per address."""
  if inst.op in DS_TWO_ADDR:
    size, stride = DS_TWO_ADDR[inst.op]
    return [[a + inst.offset0 * size * stride for a in base], [a + inst.offset1 * size * stride for a in base]]
  return [[a + (inst.offset1 << 8 | inst.offset0) for a in base]]
