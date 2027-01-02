"""Cycle-level RDNA3 WGP/CU simulator and SQTT packet encoder for mockgpu."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
import array, functools, itertools, operator
from tinygrad.renderer.amd.dsl import Inst, Reg, VCC_LO, EXEC_LO, NULL, SCC, M0, VCCZ, EXECZ, SRC_LDS_DIRECT
from tinygrad.renderer.amd.sqtt import (InstOp, AluSrc, MemSrc, LAYOUT_HEADER, REG, TS_DELTA_OR_MARK, TS_DELTA_SHORT,
  WAVESTART, WAVEEND, WAVERDY, INST, VALUINST, IMMEDIATE, IMMEDIATE_MASK, ALUEXEC, VMEMEXEC)
from tinygrad.runtime.autogen.amd.rdna3 import ins as r3
from tinygrad.runtime.autogen.amd.rdna3.enum import OpType
from tinygrad.runtime.autogen.amd.rdna3.str_pcode import PCODE
from tinygrad.viz.serve import amd_decode, get_cfg
from test.mockgpu.amd.pcode import tokenize

# gfx1100 cycle latencies calibrated against extra/sqtt/examples/gfx1100 captures
TRACE_STRIDE, WAVE_LAUNCH_LAT = 1 << 21, 416
L0I_MISS_LAT, BARRIER_LAT = 148, 14
VALU_ISSUE_LAT, VALU_RAW_LAT = 7, 5
LDS_RD_LAT, LDS_WR_LAT = 29, 30
SMEM_HIT_LAT, SMEM_MISS_LAT = 28, 885
VMEM_RD_LAT, VMEM_WR_LAT = 780, 324
_HW_WAVESTART_ID7 = 0x3120  # WAVESTART id7 tag observed in gfx1100 captures (expected by rocprof)

_EVENT_PRIO = {REG: 0, WAVESTART: 0, INST: 1, VALUINST: 1, WAVERDY: 2, IMMEDIATE: 3, IMMEDIATE_MASK: 3, ALUEXEC: 4, VMEMEXEC: 5, WAVEEND: 6}
_EXCLUDE_BIT = {VMEMEXEC: 0, ALUEXEC: 1, VALUINST: 2, WAVERDY: 3, WAVESTART: 4, WAVEEND: 4, IMMEDIATE: 5, IMMEDIATE_MASK: 5, REG: 6, INST: 8}
_OTHER_OPS: dict[str, InstOp] = {InstOp(v).name: InstOp(v) for v in range(0x50, 0x67)}
_SPECIAL_S = {VCCZ.offset: VCC_LO.offset, EXECZ.offset: EXEC_LO.offset, SCC.offset: SCC.offset, SRC_LDS_DIRECT.offset: M0.offset}
_TRACKED = set("D D0 S0 S1 S2 VDST DST SCC VCC VCCZ EXEC EXECZ EXEC_LO EXEC_HI M0 SDATA VDATA DATA RETURN_DATA".split())
_SRC_FIELDS = "src0 src1 src2 vsrc0 vsrc1 ssrc0 ssrc1 addr vaddr data data0 data1 vdata saddr sbase soffset srsrc ssamp".split()
_MEM_BASES, _VALU_KINDS = ("GLOBAL", "FLAT", "SCRATCH", "MUBUF", "MTBUF", "MIMG"), ("VALU", "WMMA", "TFU")
_EXEC_BASES = ("VOP1", "VOP2", "VOP3", "VOP3P", "VOP3SD", "VOPC", "VINTERP", "DS", "LDSDIR", *_MEM_BASES)
_F64_SLOW = ("ADD", "MUL", "FMA", "RCP", "RSQ", "SQRT", "CVT", "DIV", "FREXP", "FRACT", "FLOOR", "CEIL", "TRUNC", "RNDNE", "LDEXP")
_TFU_PFX = ("V_RCP_", "V_RSQ_", "V_SQRT_", "V_EXP_", "V_LOG_", "V_SIN_", "V_COS_")
_VALU4_OPS = ("V_MAD_U64_U32", "V_MAD_I64_I32", "V_MUL_LO_U32", "V_MUL_HI_U32", "V_MUL_HI_I32")
_VOPD_PCODE_OP: dict[r3.VOPDOp, Enum] = {op: r3.VOP2Op[nm] if nm in r3.VOP2Op.__members__ else r3.VOP1Op[nm]
  for op in r3.VOPDOp for nm in (f"V_{op.name[7:]}_E32",) if nm in r3.VOP2Op.__members__ or nm in r3.VOP1Op.__members__}

def _op_name(inst: Inst) -> str: return "" if isinstance(inst, (r3.VOPD, r3.EXP)) else inst.op_name

@functools.lru_cache(maxsize=64)
def _decode_blocks(code: bytes) -> tuple[dict[int, Inst], dict[int, tuple[tuple[int, bool], ...]]]:
  return (insts := amd_decode(code, "rdna3")), {bpc: tuple((off, _op_name(insts[off]) == "S_BRANCH") for off in offs)
                                                for bpc, offs in get_cfg(insts)["blocks"].items()}

@functools.lru_cache(maxsize=None)
def _pcode_rw(op) -> tuple[frozenset[str], frozenset[str]]:
  if not (code := PCODE.get(op, "")): return (frozenset(), frozenset())
  reads: set[str] = set()
  writes: set[str] = set()
  killed: set[str] = set()
  depth = 0
  for stmt in (s.strip() for raw in code.splitlines() for s in raw.split("//")[0].split(";") if s.strip()):
    try: toks = tokenize(stmt)[:-1]
    except RuntimeError: continue
    if not toks: continue
    depth += toks[0].val in ("if", "for")
    if (eq_i := next((i for i, tk in enumerate(toks) if tk.type in ("EQUALS", "ASSIGN_OP")), -1)) < 0:
      reads.update(tk.val for tk in toks if tk.type == "IDENT" and tk.val in _TRACKED and tk.val not in killed)
    else:
      lhs, rhs = toks[:eq_i], toks[eq_i + 1:]
      roots: list[str] = []
      br_toks, sq_toks = [], []
      b_depth, p_depth = 0, 0
      for tk in lhs:
        if tk.type in ("LBRACKET", "RBRACKET"): b_depth = max(0, b_depth + (1 if tk.type == "LBRACKET" else -1))
        elif tk.type in ("LPAREN", "RPAREN"): p_depth = max(0, p_depth + (1 if tk.type == "LPAREN" else -1))
        elif b_depth > 0 or p_depth > 0:
          br_toks.append(tk)
          if b_depth > 0: sq_toks.append(tk)
        elif tk.type == "IDENT" and tk.val in _TRACKED and (not roots or lhs[0].type == "LBRACE"): roots.append(tk.val)
      reads.update(tk.val for tk in (*rhs, *br_toks) if tk.type == "IDENT" and tk.val in _TRACKED and tk.val not in killed)
      is_dyn = any(tk.type == "IDENT" and tk.val in _TRACKED - {"EXEC", "EXEC_LO", "EXEC_HI"} for tk in sq_toks)
      for root in roots:
        if (toks[eq_i].val != "=" or is_dyn) and root not in killed: reads.add(root)
        writes.add(root)
        if depth == 0 and toks[eq_i].val == "=" and not is_dyn: killed.add(root)
    depth = max(0, depth - (toks[0].val in ("endif", "endfor", "}") or toks[-1].val in ("endif", "endfor", "}")))
  return (frozenset(reads | ({"VCC"} if "VCCZ" in reads else set()) | ({"EXEC"} if reads & {"EXECZ", "EXEC_LO", "EXEC_HI"} else set())),
          frozenset(writes | ({"EXEC"} if writes & {"EXEC_LO", "EXEC_HI"} else set())))

def writes_exec(inst: Inst) -> bool: return EXEC_LO.offset in _classify_regs(inst)[3]

def _add_regs(inst: Inst, fld: str, v_set: set[int] | None, s_set: set[int] | None):
  if not isinstance(reg := getattr(inst, fld, None), Reg): return
  if 256 <= reg.offset < 512 and v_set is not None: v_set.update(range(reg.offset, reg.offset + reg.sz))
  elif s_set is not None and (0 <= reg.offset < NULL.offset or reg.offset in (M0.offset, EXEC_LO.offset, EXEC_LO.offset + 1)):
    s_set.update(range(reg.offset, reg.offset + reg.sz))
  elif s_set is not None and reg.offset in _SPECIAL_S: s_set.add(_SPECIAL_S[reg.offset])

@dataclass(slots=True)
class InstInfo:
  kind: str
  sqop: InstOp | None
  dwords: int
  v_rd: frozenset[int]
  v_wr: frozenset[int]
  s_rd: frozenset[int]
  s_wr: frozenset[int]
  exec_cycles: int
  off2_bytes: tuple[int, int] | None = None
  bank_mode: int = 0
  exec_masked: bool = False
  vopd_groups: tuple[frozenset[int], frozenset[int]] | None = None
  inc_lgkm: bool = False

def _vopd_rw(inst: r3.VOPD) -> tuple[tuple[frozenset[int], frozenset[int], frozenset[int], frozenset[int]], tuple[frozenset[int], frozenset[int]]]:
  s01: set[int] = set()
  s2: set[int] = set()
  v_wr: set[int] = set()
  s_rd = {EXEC_LO.offset}
  for suf in ("x", "y"):
    sub_op = getattr(inst, f"op{suf}")
    pcode_op = _VOPD_PCODE_OP.get(sub_op)
    p_rd = _pcode_rw(pcode_op)[0] if pcode_op is not None else (frozenset(("S0", "S1", "D0")) if "ACC" in sub_op.name else frozenset(("S0", "S1")))
    for sym, fld in (("S0", f"src{suf}0"), ("S1", f"vsrc{suf}1")):
      if sym in p_rd: _add_regs(inst, fld, s01, s_rd)
    if "D0" in p_rd: _add_regs(inst, f"vdst{suf}", s2, None)
    _add_regs(inst, f"vdst{suf}", v_wr, None)
    if "VCC" in p_rd: s_rd.add(VCC_LO.offset)
  return ((frozenset(s01 | s2), frozenset(v_wr), frozenset(s_rd), frozenset()), (frozenset(s01), frozenset(s2)))

def _classify_regs(inst: Inst) -> tuple[frozenset[int], frozenset[int], frozenset[int], frozenset[int]]:
  if isinstance(inst, r3.VOPD): return _vopd_rw(inst)[0]
  v_rd: set[int] = set()
  v_wr: set[int] = set()
  s_rd: set[int] = set()
  s_wr: set[int] = set()
  if isinstance(inst, r3.EXP):
    for k in range(4):
      if inst.en & (1 << k): _add_regs(inst, f"vsrc{k}", v_rd, None)
    return (frozenset(v_rd), frozenset(), frozenset({EXEC_LO.offset}), frozenset())
  base, ops = type(inst).__name__.split("_")[0], inst.operands
  op_name = _op_name(inst)
  is_lane = any(x in op_name for x in ("READLANE", "WRITELANE", "READFIRSTLANE"))
  p_rd, p_wr = _pcode_rw(getattr(inst, "op"))
  is_load = base in ("SMEM", "DS", *_MEM_BASES) and (bool(p_wr & {"SDATA", "VDATA", "RETURN_DATA"})
                                                    or (base == "MIMG" and "STORE" not in op_name and "ATOMIC" not in op_name))
  for fld in _SRC_FIELDS:
    if fld not in ops and f"v{fld}" not in ops and fld != "vsrc0": continue
    if fld == "vdata" and is_load and "VDATA" not in p_rd and "DATA" not in p_rd: continue
    if (fld == "addr" and base == "SCRATCH" and not getattr(inst, "sve", 1)) or \
       (fld == "vaddr" and base in ("MUBUF", "MTBUF") and not getattr(inst, "offen", 0) and not getattr(inst, "idxen", 0)): continue
    _add_regs(inst, fld, v_rd, s_rd)
  for dst_f in ("vdst", "sdst", "sdata", "vdata"):
    if dst_f not in ops or ops[dst_f][2] is OpType.OPR_EXEC or ops[dst_f][2].name.startswith("OPR_SIMM"): continue
    if dst_f == "sdata":
      _add_regs(inst, dst_f, None, s_wr if ("SDATA" in p_wr or not p_rd) else None)
      if "SDATA" in p_rd: _add_regs(inst, dst_f, None, s_rd)
    elif dst_f == "vdata": _add_regs(inst, dst_f, v_wr if (is_load and not ("ATOMIC" in op_name and not getattr(inst, "glc", 0))) else None, None)
    elif dst_f == "sdst" and base == "VOP3SD": _add_regs(inst, dst_f, None, s_wr)
    elif dst_f == "vdst" and base in _MEM_BASES and "ATOMIC" in op_name: _add_regs(inst, dst_f, v_wr if getattr(inst, "glc", 0) else None, None)
    else:
      if "D0" in p_rd or (base == "SOPK" and "S0" in p_rd) or "WRITELANE" in op_name or "CMOV" in op_name or "SWAPREL" in op_name:
        _add_regs(inst, dst_f, v_rd, s_rd)
      if (bool(p_wr & {"D", "D0", "VDST", "RETURN_DATA", "VDATA"}) or "VDST" in p_rd or "DST" in p_rd
          or (base == "DS" and "vdst" in ops) or base == "LDSDIR" or "SENDMSG_RTN" in op_name):
        _add_regs(inst, dst_f, v_wr, s_wr)
  if "S0" in p_wr or ("DST" in p_rd and "SWAP" in op_name): _add_regs(inst, "src0", v_wr, s_wr)
  s_rd |= ({SCC.offset} if "SCC" in p_rd else set()) | ({M0.offset} if ("M0" in p_rd or base == "LDSDIR" or "_LDS" in op_name) else set()) | \
    ({EXEC_LO.offset} if ("EXEC" in p_rd or (base in _EXEC_BASES and not is_lane)) else set()) | \
    ({VCC_LO.offset} if base != "VOP3SD" and "VCC" in p_rd and not (base == "VOP3" and "src2" in ops and "CNDMASK" in op_name) else set())
  s_wr |= ({SCC.offset} if "SCC" in p_wr else set()) | ({EXEC_LO.offset} if "EXEC" in p_wr else set()) | ({M0.offset} if "M0" in p_wr else set()) | \
    ({VCC_LO.offset} if base != "VOP3SD" and ("VCC" in p_wr or (base == "VOPC" and "D0" in p_wr and "EXEC" not in p_wr)) else set())
  return (frozenset(v_rd), frozenset(v_wr), frozenset(s_rd), frozenset(s_wr))

def classify_inst(inst: Inst) -> InstInfo:
  if isinstance(inst, r3.VOPD): return InstInfo("VALU", None, 1, *(v_rw := _vopd_rw(inst))[0], 1, exec_masked=True, vopd_groups=v_rw[1])
  op, base = _op_name(inst), type(inst).__name__.split("_")[0]
  regs = _classify_regs(inst)
  if op.startswith("S_ENDPGM") or op == "S_DELAY_ALU": return InstInfo("S_ENDPGM" if op.startswith("S_ENDPGM") else op, None, 1, *regs, 0)
  if isinstance(inst, r3.EXP): return InstInfo("EXP", InstOp.MESSAGE, 1, *regs, 1, exec_masked=True)
  if op.endswith("_INV"): return InstInfo("IMM", None, 1, *regs, 1)
  if base.startswith("SOP") or isinstance(inst, r3.SMEM):
    if op == "S_BARRIER": return InstInfo("BARRIER", InstOp.BARRIER, 1, *regs, 1)
    if isinstance(inst, r3.SMEM) or op.startswith("S_SENDMSG_RTN"): return InstInfo("SMEM", InstOp.SMEM_RD, 1, *regs, 1)
    if op.startswith("S_SENDMSG"): return InstInfo("MESSAGE", InstOp.MESSAGE, 1, *regs, 1)
    if op in ("S_CALL_B64", "S_SETPC_B64", "S_SWAPPC_B64"): return InstInfo("CALL", InstOp.CALL, 1, *regs, 1)
    if "BRANCH" in op: return InstInfo("BRANCH", None, 1, *regs, 1)
    if op.startswith("S_WAITCNT_") or base == "SOPP": return InstInfo("IMM", None, 1, *regs, 1)
    return InstInfo("SALU", InstOp.SALU_WR_EXEC if EXEC_LO.offset in regs[3] else InstOp.SALU, 1, *regs, 1)
  if base == "LDSDIR": return InstInfo("LDS_RD", InstOp.LDS_RD, 1, *regs, 1, exec_masked=True)
  op_regs, is_load = inst.op_regs, any(k in op for k in ("LOAD", "READ", "SWIZZLE", *(("SAMPLE", "GATHER", "GET_", "BVH") * (base == "MIMG"))))
  if isinstance(inst, r3.DS):
    no_addr = "addr" not in inst.operands
    bus_dw = op_regs.get("vdst", 1) if is_load else (op_regs.get("data0", 0) + op_regs.get("data1", 0) or op_regs.get("vdst", 1))
    mem_dw = op_regs["data0"] if (not is_load and "2ADDR" not in op and "data1" in op_regs) else bus_dw
    scale = (256 if "STRIDE64" in op else 4) * (mem_dw // 2)
    off2 = (inst.offset0 * scale, inst.offset1 * scale) if ("2ADDR" in op and not no_addr) else None
    # Atomics, CAS/exchange, and sub-dword stores serialize on identical LDS addresses rather than coalescing
    no_bcast = not is_load and (("STORE" not in op and "WRITE" not in op and "NOP" not in op) or "CMPST" in op or "XCHG" in op
                                or any(x in op for x in ("_B8", "_B16", "_U8", "_I8", "_U16", "_I16")))
    bank_mode = 0 if (no_addr or "SWIZZLE" in op or "PERMUTE" in op) else (2 if no_bcast else 1)
    if is_load: return InstInfo("LDS_RD", InstOp.LDS_RD, mem_dw, *regs, bus_dw, off2, bank_mode, True, inc_lgkm=True)
    ds_op = InstOp.LDS_WR_1 if no_addr else InstOp(min(InstOp.LDS_WR_5.value, InstOp.LDS_WR_1.value + bus_dw))
    return InstInfo("LDS_WR", ds_op, 1 if no_addr else mem_dw, *regs, 1 if no_addr else 1 + bus_dw, off2, bank_mode, True, inc_lgkm=True)
  if base in _MEM_BASES:
    dw = op_regs.get("vdst", op_regs.get("vdata", 1)) if is_load else op_regs.get("data", op_regs.get("vdata", 1))
    is_global, saddr = base in ("GLOBAL", "MUBUF", "MTBUF", "SCRATCH", "MIMG") or op.startswith("GLOBAL_"), getattr(inst, "saddr", NULL)
    no_saddr = (base == "FLAT" and not is_global) or (base == "GLOBAL" and isinstance(saddr, Reg) and saddr.offset == NULL.offset)
    if base == "SCRATCH": addr_c = int(bool(getattr(inst, "sve", 1)))
    elif base in ("MUBUF", "MTBUF"): addr_c = int(bool(getattr(inst, "offen", 0))) + int(bool(getattr(inst, "idxen", 0)))
    elif base == "MIMG": addr_c = max(1, op_regs.get("vaddr", 1))
    elif "addr" not in inst.operands: addr_c = 0
    else: addr_c = 1 + int(no_saddr)
    cyc = max(1, addr_c) if is_load else max(2 if is_global else 3, addr_c + dw)
    if is_load:
      return InstInfo("VMEM_RD", InstOp.FLAT_RD_2 if not is_global else (InstOp.SGMEM_RD_2 if cyc >= 2 else InstOp.SGMEM_RD_1),
                      dw, *regs, cyc, exec_masked=True, inc_lgkm=not is_global)
    wr_op = (InstOp(min(InstOp.SGMEM_WR_6.value, InstOp.SGMEM_WR_2.value + max(0, cyc - 2))) if is_global
             else InstOp(min(InstOp.FLAT_WR_6.value, InstOp.FLAT_WR_3.value + max(0, cyc - 3))))
    return InstInfo("VMEM_RD" if ("ATOMIC" in op and bool(getattr(inst, "glc", 0))) else "VMEM_WR", wr_op, dw, *regs, cyc,
                    exec_masked=True, inc_lgkm=not is_global)

  # Scalar-dest VALU (non-VGPR vdst/sdst) and WRITELANE execute unconditionally even when EXEC_LO == 0
  masked = not regs[3] and "WRITELANE" not in op and all(inst.operands[f][2] is OpType.OPR_VGPR for f in ("vdst", "sdst") if f in inst.operands)
  if op.startswith("V_WMMA"): return InstInfo("WMMA", None, 1, *regs, 16 if "IU4" in op else 32, exec_masked=masked)
  sqop: InstOp | None = InstOp.VINTERP if base == "VINTERP" else None
  v_cyc = 2 if "V_SWAP" in op else 1
  if "_F64" in op and any(k in op for k in _F64_SLOW): sqop, v_cyc = InstOp.VALUB_16, 16
  elif op.startswith(_TFU_PFX): return InstInfo("TFU", InstOp.VALUT_4, 1, *regs, 4, exec_masked=masked)
  elif ("_F64" in op or op in ("V_LSHLREV_B64", "V_LSHRREV_B64", "V_ASHRREV_I64")
        or ("V_CMP" in op and op.endswith(("_I64_E32", "_U64_E32", "_I64_E64", "_U64_E64")))):
    sqop, v_cyc = InstOp.VALUB_2, 2
  elif op in _VALU4_OPS: sqop, v_cyc = InstOp.VALUB_4, 4
  return InstInfo("VALU", InstOp.VALU1_WR_EXEC if ("CMPX" in op or EXEC_LO.offset in regs[3]) else sqop, 1, *regs, v_cyc, exec_masked=masked)

@functools.lru_cache(maxsize=512)
def lds_bank_cycles(addrs: tuple[int, ...] | None, exec_lo: int, dwords: int, is_store: bool,
                    off2_bytes: tuple[int, int] | None = None, no_bcast: bool = False) -> int:
  if not (mask := exec_lo & 0xffffffff): return 1
  min_cyc = max(1, (bin(mask).count("1") * dwords + 31) // 32)
  if addrs is None: return min_cyc + int(is_store)
  is_b96 = off2_bytes is None and dwords == 3
  per_dw, offsets = (1, (0, 4, 8)) if is_b96 else ((dwords // 2, off2_bytes) if off2_bytes is not None else (dwords, (0,)))
  n_phases = 1 if (is_b96 or dwords <= 0) else (dwords // 2 if off2_bytes is not None else dwords)
  phase_sz, tot = 32 // n_phases, 0
  for off_b, phase in itertools.product(offsets, range(n_phases)):
    if not (lanes := [lane for lane in range(phase * phase_sz, (phase + 1) * phase_sz) if mask & (1 << lane)]): continue
    banks: list[set[int]] = [set() for _ in range(32)]
    for idx, (lane, dw_i) in enumerate(itertools.product(lanes, range(per_dw))):
      word = (addrs[lane] + off_b + 4 * dw_i) >> 2
      banks[word & 31].add(idx if no_bcast else word)
    tot += max(len(b) for b in banks)
  return max(min_cyc, tot) + int(is_store)

@dataclass(slots=True, eq=False)
class PipeOp:
  w: "WaveState"
  info: InstInfo
  pc: int
  issue_t: int
  min_exec_t: int
  cyc: int
  smem_line: tuple[int, int, int, int] = (0, 0, 0, 0)
  v_deps: tuple["PipeOp", ...] = ()
  v_fwd_ok: frozenset[int] = frozenset()
  exec_end: int | None = None
  retire_t: int = 0
  done: bool = False

@dataclass(slots=True, eq=False)
class WaveState:
  wg: int
  simd: int
  slot: int
  steps: Sequence[tuple]
  ready_t: int
  end_t: int
  idx: int = 0
  prio: int = 0
  lds_valu_ready: int = 0
  lds_fifo_t: int = 0
  lgkmcnt: int = 0
  vmcnt: int = 0
  vscnt: int = 0
  expcnt: int = 0
  valu_inflight: int = 0
  salu_inflight: int = 0
  arb_stalls: int = 0
  in_barrier: bool = False
  last_line: int = -1
  last_non_imm_t: int = -999
  last_valu_exec: int = -999
  last_vdst_exec: int = -999
  last_salu_exec: int = -999
  salu_issue_t: int = -999
  last_valu_v_wr_t: int = -999
  last_wr: dict[int, PipeOp] = field(default_factory=dict)
  v_ret: dict[int, int] = field(default_factory=dict)
  v_rd_exec: dict[int, int] = field(default_factory=dict)
  s_ready: dict[int, tuple[int, int, int]] = field(default_factory=dict)
  s_gen: dict[int, int] = field(default_factory=dict)
  last_valu_v_wr: frozenset[int] = frozenset()
  hist: tuple[list[PipeOp], list[PipeOp]] = field(default_factory=lambda: ([], []))
  pending_delays: list[tuple[int, int]] = field(default_factory=list)

class RDNA3CU:
  def __init__(self, insts: Mapping[int, Inst], wave_traces: list, simd_sel: int = 0, base_t: int = 200, cu: int = 0,
               pending_wgs: list | None = None, max_cu_wgs: int = 32, max_simd_w: int = 16, wgp_mode: bool = False):
    assert not (wave_traces and pending_wgs), "pass either wave_traces or pending_wgs"
    self.insts, self.dec = insts, {pc: classify_inst(ins) for pc, ins in insts.items()}
    self.simd_sel, self.cu = simd_sel, cu
    self.events: list[tuple] = [(base_t + i, WAVESTART, {"sa": (cu >> 3) & 1, "simd": s, "wgp": cu & 7, "wave": slot, "id7": _HW_WAVESTART_ID7})
                                for i, (_, s, slot, _) in enumerate(wave_traces)]
    self.waves = [WaveState(wg, s, slot, steps, base_t + WAVE_LAUNCH_LAT + sum(s2 == s for _, s2, _, _ in wave_traces[:i]) * 4,
                            base_t + WAVE_LAUNCH_LAT) for i, (wg, s, slot, steps) in enumerate(wave_traces)]
    self.icache = {steps[0][0] >> 7: base_t + WAVE_LAUNCH_LAT for _, _, _, steps in wave_traces if steps and steps[0][0] >= 0}
    self.inflight: list[PipeOp] = []
    self.bar_releases: list[tuple[int, list[WaveState]]] = []
    self.bar_arrived: dict[int, list[tuple[WaveState, int]]] = {}
    self.smem_lines: dict[tuple[int, int, int, int], int] = {}
    self.wg_live: dict[int, int] = {}
    self.icache_bus_free, self.t = base_t, base_t
    self.has_prio, self.next_wg = False, 0
    self.pending_wgs, self.wgp_mode = list(pending_wgs or []), wgp_mode
    self.max_cu_wgs, self.lds_ret = max_cu_wgs, [0, 0]
    self.cu_live, self.cu_cnt = [0, 0], [0, 0]
    self.free_slots, self.vmem_in_free = [list(range(max_simd_w)) for _ in range(4)], [0, 0]
    self.simds = [0, 1, 2, 3] if self.pending_wgs else sorted({w.simd for w in self.waves})
    self.mem_q: tuple[tuple[list[PipeOp], list[PipeOp]], tuple[list[PipeOp], list[PipeOp]]] = (([], []), ([], []))
    self.mem_free, self.mem_rr = ([0, 0], [0, 0]), ([0, 0], [0, 0])
    self.valu_free, self.tfu_free = {s: 0 for s in self.simds}, {s: 0 for s in self.simds}
    self.tfu_in_free, self.salu_free = {s: 0 for s in self.simds}, {s: 0 for s in self.simds}
    self.last_valu_aluexec, self.vgpr_banks = {s: -1 for s in self.simds}, {s: [0, 0, 0, 0] for s in self.simds}
    self.by_simd = {s: [w for w in self.waves if w.simd == s] for s in self.simds}
    self.alu_q: tuple[dict[int, list[PipeOp]], dict[int, list[PipeOp]]] = ({s: [] for s in self.simds}, {s: [] for s in self.simds})
    if self.pending_wgs: self._launch_pending(base_t)

  def _can_launch(self) -> int:
    if not self.pending_wgs: return -1
    nw = len(self.pending_wgs[0])
    if self.wgp_mode: return 2 if (self.cu_live[0] < self.max_cu_wgs and sum(len(f) for f in self.free_slots) >= nw) else -1
    for c in (self.next_wg & 1, (self.next_wg & 1) ^ 1):
      if self.cu_live[c] < self.max_cu_wgs and len(self.free_slots[c]) + len(self.free_slots[c | 2]) >= nw: return c
    return -1

  def _launch_pending(self, t: int):
    launched, wg_n = 0, 0
    s_cnt, (sa, wgp) = [0, 0, 0, 0], ((self.cu >> 3) & 1, self.cu & 7)
    while (c := self._can_launch()) >= 0:
      wg_steps, wg_id = self.pending_wgs.pop(0), self.next_wg
      self.next_wg, self.wg_live[wg_id] = wg_id + 1, len(wg_steps)
      self.cu_live[0 if self.wgp_mode else c] += 1
      for i, steps in enumerate(wg_steps):
        if self.wgp_mode: s = max(range(4), key=lambda x: (len(self.free_slots[x]), -((x - i) & 3)))
        elif len(wg_steps) == 1:
          # gfx1100 alternates SIMD0/SIMD2 in pairs (0, 2, 2, 0) for single-wave WGs
          k, self.cu_cnt[c] = self.cu_cnt[c], self.cu_cnt[c] + 1
          pref = (c | 2) if ((k ^ (k >> 1)) & 1) else c
          s = pref if self.free_slots[pref] else (pref ^ 2)
        else: s = c if (len(self.free_slots[c | 2]), i & 1) <= (len(self.free_slots[c]), (i & 1) ^ 1) else (c | 2)
        slot = self.free_slots[s].pop(0)
        self.events.append((t + launched, WAVESTART, {"sa": sa, "simd": s, "wgp": wgp, "wave": slot, "id7": _HW_WAVESTART_ID7}))
        # gfx1100 wave startup stagger: 4 cyc per same-SIMD wave, 3 cyc per extra WG
        self.waves.append(w := WaveState(wg_id, s, slot, steps, t + WAVE_LAUNCH_LAT + s_cnt[s] * 4 + wg_n * 3, t + WAVE_LAUNCH_LAT))
        self.by_simd[s].append(w)
        s_cnt[s], launched = s_cnt[s] + 1, launched + 1
        if steps and steps[0][0] >= 0: self.icache.setdefault(steps[0][0] >> 7, t + WAVE_LAUNCH_LAT)
      wg_n += 1

  def _inst(self, t: int, slot: int, op: InstOp): self.events.append((t, INST, {"wave": slot, "op": op, "flag1": 0, "flag2": 0}))

  def _s_busy(self, w: WaveState, regs: frozenset[int], skip_vcc: bool = False, salu_fwd: bool = False) -> bool:
    return any(r in w.last_wr and not w.last_wr[r].done and not (skip_vcc and r == VCC_LO.offset and w.last_wr[r].info.kind in _VALU_KINDS)
               and not (salu_fwd and w.last_wr[r].info.kind == "SALU") for r in regs)

  def _check_bar(self, wg: int):
    if (arr := self.bar_arrived.get(wg)) and len(arr) >= sum(1 for wave in self.waves if wave.wg == wg):
      self.bar_releases.append((max(self.t, max(at for _, at in arr)) + BARRIER_LAT, [wave for wave, _ in arr]))
      self.bar_arrived.pop(wg, None)

  def _wait_ready(self, w: WaveState, inst: Inst, t: int, fetch_t: int) -> tuple[bool, int]:
    op, imm = _op_name(inst), inst.simm16 if isinstance(inst, (r3.SOPP, r3.SOPK)) else 0
    t3 = w.last_non_imm_t + 3
    if op in ("S_NOP", "S_SLEEP"): return (t >= (req := max(fetch_t, t3) + ((imm & 0xf) if op == "S_NOP" else 64 * (imm & 0x7f))), req)
    if op == "S_WAIT_IDLE":
      drained = not (w.lgkmcnt or w.vmcnt or w.vscnt or w.expcnt or w.valu_inflight or w.salu_inflight)
      return (drained and t >= t3, max(fetch_t, t3) if drained else 10**18)
    if op.startswith("S_WAITCNT") and op != "S_WAITCNT_DEPCTR":
      if op == "S_WAITCNT":
        lgkm_lim, vm_lim = (imm >> 4) & 0x3f, (imm >> 10) & 0x3f
        ok = ((imm & 7) == 7 or w.expcnt <= (imm & 7)) and (lgkm_lim == 0x3f or w.lgkmcnt <= lgkm_lim) and (vm_lim == 0x3f or w.vmcnt <= vm_lim)
      else:
        is_dyn = isinstance(inst, r3.SOPK) and isinstance(inst.sdst, Reg) and inst.sdst.offset != NULL.offset
        # RDNA3 ISA: 6-bit wrapping sum (S0[5:0] + S1[5:0]) & 0x3f (3-bit for EXPCNT), no clamping
        max_cnt = (((w.steps[w.idx][3] if isinstance(w.steps[w.idx][3], int) else 0) + imm) if is_dyn else imm) & (7 if "EXP" in op else 0x3f)
        cnt = {"S_WAITCNT_EXPCNT": w.expcnt, "S_WAITCNT_LGKMCNT": w.lgkmcnt, "S_WAITCNT_VMCNT": w.vmcnt}.get(op, w.vscnt)
        ok = cnt <= max_cnt
      return (ok and t >= t3, max(w.ready_t, t3) if ok else 10**18)
    if op != "S_WAITCNT_DEPCTR": return (t >= w.ready_t, w.ready_t)
    va_vdst, va_sdst = (imm >> 12) & 0xf, (imm >> 9) & 7
    va_ssrc, vm_vsrc = (imm >> 8) & 1, (imm >> 2) & 7
    sa_vcc, sa_sdst = (imm >> 1) & 1, imm & 1
    wv = [d for d in self.alu_q[0][w.simd] + self.inflight if d.w is w and d.info.kind in _VALU_KINDS]
    if ((sa_sdst == 0 and w.salu_inflight) or (va_vdst < 0xf and sum(bool(d.info.v_wr) for d in wv) > va_vdst)
        or (va_sdst < 7 and sum(bool(d.info.s_wr - {VCC_LO.offset}) for d in wv) > va_sdst)
        or (sa_vcc == 0 and any(VCC_LO.offset in d.info.s_wr for d in wv))
        or (va_ssrc == 0 and any(d.w is w and (d.info.s_rd - {EXEC_LO.offset}) for d in self.alu_q[0][w.simd]))):
      return (False, 10**18)
    if vm_vsrc < 7:
      vm_ops = ([d for d in self.mem_q[0][w.simd & 1] + self.mem_q[1][w.simd & 1] if d.w is w and d.info.v_rd]
                + [d for d in self.inflight if d.w is w and d.info.v_rd and d.info.kind.startswith(("LDS", "VMEM"))
                   and d.exec_end is not None and d.exec_end > t])
      if len(vm_ops) > vm_vsrc:
        return (False, sorted(d.exec_end if d.exec_end is not None else 10**18 for d in vm_ops)[len(vm_ops) - vm_vsrc - 1])
    return (t >= (req := max(w.ready_t, t3, (w.last_salu_exec + 5) if sa_sdst == 0 else 0, (w.last_vdst_exec + 9) if va_vdst == 0 else 0)), req)

  def _delay_ready(self, w: WaveState, t: int) -> tuple[bool, int]:
    req, (valu_hist, tfu_hist) = 0, w.hist
    for skip_cnt, dep_id in w.pending_delays:
      if skip_cnt != 0: continue
      if 1 <= dep_id <= 4 and len(valu_hist) >= dep_id:
        op, est_b = valu_hist[-dep_id], list(self.vgpr_banks[w.simd])
        est_f, last_ex = [self.valu_free[w.simd], self.tfu_free[w.simd]], self.last_valu_aluexec[w.simd]
        if op.exec_end is not None: req = max(req, op.issue_t + VALU_RAW_LAT, op.exec_end - 4)
        elif op.cyc > 1 or t >= op.min_exec_t: return (False, 10**18)
        else:
          for qop in self.alu_q[0][w.simd]:
            q_tfu = qop.info.kind == "TFU"
            q_ok, q_t = self._valu_operand_ready(qop, max(est_f[q_tfu], qop.min_exec_t), est_b)
            if not q_ok and q_t >= 10**18: return (False, 10**18)
            q_st = max(est_f[q_tfu], q_t, last_ex + 1 - (0 if q_tfu else qop.cyc))
            if qop is op and q_st > op.min_exec_t: return (False, 10**18)
            if qop is op: break
            est_f[q_tfu], last_ex = q_st + qop.cyc, q_st if q_tfu else q_st + qop.cyc
            for r in (qop.info.v_rd - qop.v_fwd_ok if qop.info.kind != "WMMA" else ()): est_b[r & 3] = q_st + 1
          req = max(req, op.issue_t + VALU_RAW_LAT)
      elif 5 <= dep_id <= 7 and len(tfu_hist) >= dep_id - 4:
        if (exec_end := tfu_hist[-(dep_id - 4)].exec_end) is None: return (False, 10**18)
        req = max(req, exec_end)
      elif dep_id == 8 and valu_hist: req = max(req, valu_hist[-1].issue_t + 1)
      elif 9 <= dep_id <= 11: req = max(req, w.salu_issue_t + dep_id - 7)
    return (t >= req, req)

  def _can_issue(self, w: WaveState, t: int) -> tuple[bool, int]:
    pc = w.steps[w.idx][0] if w.idx < len(w.steps) else -1
    if (info := self.dec.get(pc)) is None or info.kind == "S_ENDPGM":
      drained = not (w.lgkmcnt or w.vmcnt or w.vscnt or w.expcnt or w.valu_inflight or w.salu_inflight)
      req = max(w.ready_t + 12, w.end_t)  # gfx1100 wave drain + S_ENDPGM tail (12 cyc)
      return (drained and t >= req, req if drained else 10**18)
    if info.kind == "S_DELAY_ALU":
      return (False, w.ready_t if w.ready_t > t else self.icache.get(pc >> 7, max(t, self.icache_bus_free) + L0I_MISS_LAT))
    masked_off = w.steps[w.idx][2] == 0 and info.exec_masked
    d_ok, d_t = self._delay_ready(w, t) if (w.pending_delays and not masked_off and info.kind in (*_VALU_KINDS, "SALU")) else (True, 0)
    if (base_req := max(w.ready_t, d_t)) > t or not d_ok: return (False, base_req)
    req = max(base_req, self.icache[pc >> 7] if (pc >> 7) in self.icache else max(t, self.icache_bus_free) + L0I_MISS_LAT)
    if info.kind == "IMM":
      if self._s_busy(w, info.s_rd): return (False, 10**18)
      s_req = max(req, max((w.s_ready[x][0] for x in info.s_rd if x in w.s_ready), default=0))
      w_ok, w_req = self._wait_ready(w, self.insts[pc], t, req)
      return (w_ok and t >= s_req, max(s_req, w_req))
    if masked_off:
      if self._s_busy(w, frozenset({EXEC_LO.offset})): return (False, 10**18)
      ex_r = w.s_ready.get(EXEC_LO.offset, (0, 0, 0))[1]
      return (t >= (req := max(req, (ex_r + 1) if ex_r > 0 else 0)), req)
    if info.kind.startswith(("LDS", "VMEM")):
      is_vmem = int(info.kind.startswith("VMEM"))
      # VALU/WMMA -> LDS interlock and VGPR RAW/WAR wait (measured on gfx1100)
      v_raw_busy = any(r in w.last_wr and not w.last_wr[r].done and w.last_wr[r].info.kind in _VALU_KINDS for r in info.v_rd)
      if (not is_vmem and w.valu_inflight) or self._s_busy(w, info.s_rd) or v_raw_busy: return (False, 10**18)
      raw_lat, war_lat = (9 if (not is_vmem or info.kind == "VMEM_WR") else 8), {"LDS_RD": 10, "LDS_WR": 9, "VMEM_WR": 9}.get(info.kind, 8)
      req = max(req, self.vmem_in_free[w.simd & 1] if is_vmem else 0,
                (w.last_valu_exec + 9) if (not is_vmem and w.last_valu_exec > 0) else 0,
                max((w.v_ret[r] + raw_lat for r in info.v_rd if r in w.v_ret), default=0),
                max((w.v_rd_exec[r] + war_lat for r in info.v_wr if r in w.v_rd_exec), default=0))
    elif info.kind in _VALU_KINDS:
      # Per-SIMD 8-entry VALU issue FIFO backpressure across resident waves
      if sum(w2.valu_inflight for w2 in self.by_simd[w.simd]) >= 8 or self._s_busy(w, info.s_rd, skip_vcc=True): return (False, 10**18)
      req = max(req, w.lds_valu_ready, self.tfu_in_free[w.simd] if info.kind == "TFU" else 0)
    elif self._s_busy(w, info.s_rd, salu_fwd=(info.kind == "SALU")): return (False, 10**18)
    sidx = 2 if info.kind in ("BRANCH", "CALL") else (1 if (info.kind in _VALU_KINDS or info.kind.startswith(("LDS", "VMEM"))) else 0)
    return (t >= (req := max(req, max((w.s_ready[r][sidx] for r in info.s_rd if r in w.s_ready), default=0))), req)

  def _retire_at(self, t: int):
    if (done_ops := [op for op in self.inflight if op.retire_t <= t]):
      self.inflight = [op for op in self.inflight if op.retire_t > t]
      for op in done_ops:
        w, kind = op.w, op.info.kind
        op.done, w.end_t = True, max(w.end_t, t)
        if kind in _VALU_KINDS:
          w.valu_inflight, w.last_valu_exec = w.valu_inflight - 1, max(w.last_valu_exec, t) if kind != "WMMA" else w.last_valu_exec
          if op.info.v_wr: w.last_vdst_exec = max(w.last_vdst_exec, t)
          w.v_ret.update((r, t) for r in op.info.v_wr if w.last_wr.get(r) is op)
          w.s_ready.update((r, (t + 7, t + 7, t + 7) if r == EXEC_LO.offset else (t, 0 if r == VCC_LO.offset else t, t))
                           for r in op.info.s_wr if w.last_wr.get(r) is op)
        elif kind in ("SMEM", "MESSAGE"):
          w.lgkmcnt -= 1
          w.s_ready.update((r, (t, t, t)) for r in op.info.s_wr if w.last_wr.get(r) is op)
        elif kind in ("SALU", "CALL"):
          w.salu_inflight, w.last_salu_exec = w.salu_inflight - 1, max(w.last_salu_exec, t)
          w.s_ready.update((r, (op.issue_t + 1, t + 3, t + {SCC.offset: 6, EXEC_LO.offset: 5}.get(r, 3)))
                           for r in op.info.s_wr if w.last_wr.get(r) is op)
        elif kind == "EXP": w.expcnt -= 1
        elif kind.startswith(("LDS", "VMEM")):
          w.lgkmcnt, w.vmcnt = w.lgkmcnt - op.info.inc_lgkm, w.vmcnt - (kind == "VMEM_RD")
          w.vscnt -= kind == "VMEM_WR"
          for r in (r for r in op.info.v_wr if r not in w.last_wr or w.last_wr[r].issue_t < op.issue_t): w.v_ret.pop(r, None)
    if (rel_now := [b for b in self.bar_releases if b[0] <= t]):
      self.bar_releases = [b for b in self.bar_releases if b[0] > t]
      for rel_t, waiters in rel_now:
        for wave in waiters: wave.in_barrier, wave.ready_t = False, rel_t

  def _valu_operand_ready(self, op: PipeOp, t: int, banks: list[int] | None = None) -> tuple[bool, int]:
    w, info = op.w, op.info
    is_wmma = info.kind == "WMMA"
    if any(not d.done for d in op.v_deps): return (False, 10**18)
    raw_t = max((d.retire_t + (0 if (is_wmma and d.info.kind == "WMMA" and (d.info.v_wr & info.v_rd) <= info.v_wr)
                 else (4 if is_wmma else VALU_RAW_LAT)) for d in op.v_deps), default=0)
    if is_wmma: return (t >= (req := max(op.min_exec_t, raw_t)), req)
    # 4-bank VGPR read-port conflicts serialize same-bank reads unless forwarded from the prior VALU
    req, banks = max(op.min_exec_t, raw_t - int(info.kind == "VALU")), self.vgpr_banks[w.simd] if banks is None else banks
    bank_req = 0
    for grp in (info.vopd_groups or (info.v_rd,)):
      bank_cnt = [0, 0, 0, 0]
      for r in grp - op.v_fwd_ok: bank_cnt[r & 3] += 1
      bank_req = max(bank_req, req, max((max(req, banks[b]) + bank_cnt[b] - 1 for b in range(4) if bank_cnt[b]), default=req))
    return (t >= bank_req, bank_req)

  def _exec_at(self, t: int):
    for is_vmem, cu_half in ((0, 0), (0, 1), (1, 0), (1, 1)):
      if self.mem_free[is_vmem][cu_half] > t or not (q := self.mem_q[is_vmem][cu_half]): continue
      first_s = {op.w.simd: idx for idx, op in reversed(list(enumerate(q)))}
      if not (cands := [(int(((s >> 1) & 1) != self.mem_rr[is_vmem][cu_half]), idx) for s, idx in first_s.items() if t >= q[idx].min_exec_t]):
        continue
      op = q.pop(min(cands)[1])
      w, info = op.w, op.info
      self.mem_rr[is_vmem][cu_half], self.mem_free[is_vmem][cu_half] = ((w.simd >> 1) & 1) ^ 1, t + op.cyc
      if (w.simd & 1) == (self.simd_sel & 1):
        srcs = (MemSrc.VMEM, MemSrc.VMEM_ALT) if is_vmem else (MemSrc.LDS, MemSrc.LDS_ALT)
        self.events.append((t, VMEMEXEC, {"src": srcs[w.simd != self.simd_sel]}))
      op.exec_end = t + op.cyc
      if is_vmem: op.retire_t = t + (VMEM_RD_LAT if info.kind == "VMEM_RD" else VMEM_WR_LAT)
      elif info.kind == "LDS_RD":
        # gfx1100 LDS return latency: 29 cyc b32, 31 b64, 33 b96, 34 b128
        base_ret = t + LDS_RD_LAT + 2 * (info.dwords - 1) - int(info.dwords >= 4) + max(0, op.cyc - info.dwords)
        ret_t = self.lds_ret[cu_half] = max(base_ret, self.lds_ret[cu_half] + info.dwords) if info.dwords > 1 else base_ret
        op.retire_t = w.lds_fifo_t = max(ret_t, w.lds_fifo_t)
      else: op.retire_t = w.lds_fifo_t = max(t + LDS_WR_LAT + 2 * (info.dwords - 1) + max(0, op.cyc - info.exec_cycles), w.lds_fifo_t)
      self.inflight.append(op)
    for s in self.simds:
      # Single in-order VALU/TFU FIFO guarantees monotonic ALUEXEC(VALU) matching sqtt_timeline
      while (valu_q := self.alu_q[0][s]):
        op, is_tfu = valu_q[0], valu_q[0].info.kind == "TFU"
        pipe_free, exec_t = (self.tfu_free if is_tfu else self.valu_free), (t if is_tfu else t + op.cyc)
        if pipe_free[s] > t or exec_t <= self.last_valu_aluexec[s] or not self._valu_operand_ready(op, t)[0]: break
        w, info = valu_q.pop(0).w, op.info
        pipe_free[s] = op.exec_end = op.retire_t = (exec_end := t + op.cyc)
        for r in (info.v_rd - op.v_fwd_ok if info.kind != "WMMA" else ()): self.vgpr_banks[s][r & 3] = t + 1
        self.last_valu_aluexec[s] = exec_t
        if w.simd == self.simd_sel: self.events.append((exec_t, ALUEXEC, {"src": AluSrc.VALU}))
        for r in info.v_rd: w.v_rd_exec[r] = max(w.v_rd_exec.get(r, 0), exec_end)
        self.inflight.append(op)
      if (salu_q := self.alu_q[1][s]) and self.salu_free[s] <= t and salu_q[0].min_exec_t <= t:
        op, self.salu_free[s] = salu_q.pop(0), t + 1
        if op.w.simd == self.simd_sel and op.info.kind not in ("MESSAGE", "EXP"): self.events.append((t, ALUEXEC, {"src": AluSrc.SALU}))
        op.exec_end = t
        if op.info.kind == "SMEM" and isinstance(self.insts[op.pc], r3.SMEM):
          line_ready = self.smem_lines.get(op.smem_line, 0)
          op.retire_t = max(line_ready + 1, t + SMEM_HIT_LAT) if line_ready > t else t + (SMEM_HIT_LAT if line_ready else SMEM_MISS_LAT)
          if not line_ready or line_ready > t: self.smem_lines[op.smem_line] = op.retire_t
        else: op.retire_t = t + (SMEM_HIT_LAT if op.info.kind in ("SMEM", "MESSAGE", "EXP") else 0)
        self.inflight.append(op)

  def _release_wave(self, w: WaveState):
    self.waves.remove(w)
    self.by_simd[w.simd].remove(w)
    if w.wg in self.wg_live:
      self.free_slots[w.simd], self.wg_live[w.wg] = sorted([*self.free_slots[w.simd], w.slot]), self.wg_live[w.wg] - 1
      if not self.wg_live[w.wg]:
        del self.wg_live[w.wg]
        self.cu_live[0 if self.wgp_mode else (w.simd & 1)] -= 1
    self._check_bar(w.wg)

  def _issue(self, w: WaveState, t: int, used: set[str]):
    if w.idx >= len(w.steps) or self.dec[w.steps[w.idx][0]].kind == "S_ENDPGM":
      w.idx = min(w.idx + 1, len(w.steps))
      self.events.append((t, WAVEEND, {"sa": (self.cu >> 3) & 1, "simd": w.simd, "wgp": self.cu & 7, "wave": w.slot}))
      return self._release_wave(w)
    pc, taken, exec_lo, ds_addrs = w.steps[w.idx]
    info = self.dec[pc]
    if info.kind == "IMM" or (exec_lo == 0 and info.exec_masked): cat = "IMM"
    else: cat = "VALU" if info.kind in _VALU_KINDS else ("MEM" if info.kind.startswith(("LDS", "VMEM")) else "SALU")
    if cat in used:
      if w.simd == self.simd_sel and w.arb_stalls == 0 and t - w.last_non_imm_t >= 9: self.events.append((t, WAVERDY, {"mask": 1 << w.slot}))
      w.arb_stalls, w.ready_t = w.arb_stalls + 1, max(w.ready_t, t + 1)
      return
    if cat != "IMM": used.add(cat)
    w.last_line, w.idx = pc >> 7, w.idx + 1
    w.ready_t, w.arb_stalls = t + 1, 0
    traced, same_cu = (w.simd == self.simd_sel), ((w.simd & 1) == (self.simd_sel & 1))
    if w.pending_delays and (info.kind in (*_VALU_KINDS, "SALU") or not any(sk == 0 for sk, _ in w.pending_delays)):
      w.pending_delays = [(sk - 1, dep) for sk, dep in w.pending_delays if sk > 0]
    if cat == "IMM":
      if traced: self.events.append((t, IMMEDIATE, {"wave": w.slot}))
      if info.kind == "IMM":
        if isinstance(ins := self.insts[pc], r3.SOPP) and ins.op is r3.SOPPOp.S_SETPRIO: w.prio, self.has_prio = ins.simm16 & 3, True
        if _op_name(ins) in ("S_DCACHE_INV", "S_GL1_INV"): self.smem_lines.clear()
        w.last_valu_v_wr = frozenset()
      elif info.kind in _VALU_KINDS:
        # RDNA3 ISA: EXEC==0 skipped VALU/TFU counts in VALU_DEP/TRANS32_DEP history as already ready
        w.hist[info.kind == "TFU"][:] = (w.hist[info.kind == "TFU"] + [PipeOp(w, info, pc, 0, 0, 0, exec_end=0, done=True)])[-4:]
      return
    w.last_non_imm_t = t
    for r in info.s_wr: w.s_gen[r] = w.s_gen.get(r, 0) + 1
    if info.kind in _VALU_KINDS:
      if traced: self.events.append((t, VALUINST, {"wave": w.slot, "flag": 0})) if info.sqop is None else self._inst(t, w.slot, info.sqop)
      is_tfu, v_rd_s = info.kind == "TFU", info.v_rd | (info.s_rd & {VCC_LO.offset})
      op = PipeOp(w, info, pc, t, t + (8 if is_tfu else (VALU_ISSUE_LAT if info.v_rd else VALU_RAW_LAT)), info.exec_cycles,
                  v_deps=tuple({w.last_wr[r] for r in v_rd_s if r in w.last_wr and w.last_wr[r].info.kind in _VALU_KINDS}),
                  v_fwd_ok=w.last_valu_v_wr if (t - w.last_valu_v_wr_t) <= 16 else frozenset())
      w.last_valu_v_wr, w.last_valu_v_wr_t = info.v_wr, t
      w.valu_inflight += 1
      w.last_wr.update(dict.fromkeys(info.v_wr | info.s_wr, op))
      if VCC_LO.offset in info.s_wr: w.s_ready.pop(VCC_LO.offset, None)
      if is_tfu: self.tfu_in_free[w.simd] = t + 4
      w.hist[is_tfu][:] = (w.hist[is_tfu] + [op])[-4:]
      self.alu_q[0][w.simd].append(op)
      if info.kind == "VALU" and info.exec_cycles >= 2 and info.sqop is not None:
        w.ready_t = t + (32 if info.exec_cycles == 16 else info.exec_cycles)  # gfx1100 double-rate F64 spacing
    elif info.kind in ("SALU", "SMEM", "MESSAGE", "CALL", "EXP"):
      if traced and info.sqop is not None: self._inst(t, w.slot, info.sqop)
      sline = (0, 0, 0, 0)
      if isinstance(ins := self.insts[pc], r3.SMEM):
        sbase = ins.sbase.offset if isinstance(ins.sbase, Reg) else 0
        sline = (-1, 0, 0, ds_addrs) if isinstance(ds_addrs, int) else (
          sbase, w.s_gen.get(sbase, 0) - int(sbase in info.s_wr), w.s_gen.get(sbase + 1, 0) - int((sbase + 1) in info.s_wr), ins.offset >> 6)
      op = PipeOp(w, info, pc, t, t + 4, 1, sline)
      if info.kind in ("SMEM", "MESSAGE"):
        w.lgkmcnt += 1
        w.last_wr.update(dict.fromkeys(info.s_wr, op))
      elif info.kind == "EXP": w.expcnt += 1
      else:
        w.salu_inflight, w.salu_issue_t = w.salu_inflight + 1, t
        for r in info.s_wr: w.last_wr[r], w.s_ready[r] = op, (t + 1, 0, 0)
        if info.kind == "CALL": w.ready_t, w.end_t = t + 27, max(w.end_t, t + 27)  # gfx1100 call/setpc fetch bubble (profile_call)
      self.alu_q[1][w.simd].append(op)
    elif info.kind.startswith(("LDS", "VMEM")):
      # RDNA3 does not hardware-scoreboard async LDS/VMEM VGPR RAW (enforced by s_waitcnt)
      is_vmem, cu_half = int(info.kind.startswith("VMEM")), w.simd & 1
      cyc = max(info.exec_cycles, lds_bank_cycles(ds_addrs, exec_lo, info.dwords, info.kind == "LDS_WR", info.off2_bytes,
                                                  info.bank_mode == 2)) if info.bank_mode else info.exec_cycles
      if same_cu and info.sqop is not None:
        pfx, bounds = ("LDS", (1, 5)) if not is_vmem else (("VMEM", (1, 13)) if info.sqop.name.startswith("SGMEM") else ("FLAT", (2, 6)))
        n_op = 1 if info.kind == "LDS_RD" else min(bounds[1], max(bounds[0], info.exec_cycles))
        self._inst(t, w.slot, info.sqop if traced else _OTHER_OPS[f"OTHER_{pfx}_{n_op}"])
      if is_vmem: self.vmem_in_free[w.simd & 1] = t + 1
      w.last_valu_v_wr = frozenset()
      w.lgkmcnt, w.vmcnt = w.lgkmcnt + info.inc_lgkm, w.vmcnt + (info.kind == "VMEM_RD")
      w.vscnt += info.kind == "VMEM_WR"
      if not is_vmem: w.lds_valu_ready = max(w.lds_valu_ready, t + (VALU_ISSUE_LAT if info.kind == "LDS_RD" else 8))
      self.mem_q[is_vmem][cu_half].append(PipeOp(w, info, pc, t, t + 3, cyc))
    elif info.kind == "BARRIER":
      if traced: self._inst(t, w.slot, InstOp.BARRIER)
      w.in_barrier, w.last_valu_v_wr = True, frozenset()
      self.bar_arrived.setdefault(w.wg, []).append((w, t))
      self._check_bar(w.wg)
    else:
      br_taken = taken or _op_name(self.insts[pc]) == "S_BRANCH"
      if traced: self._inst(t, w.slot, InstOp.JUMP if br_taken else InstOp.JUMP_NO)
      w.ready_t = t + (27 if br_taken else 3)  # gfx1100 taken-branch fetch bubble (profile_sync/gemm)
      w.end_t = max(w.end_t, w.ready_t)

  def _next_event_t(self, t: int) -> int:
    t1 = t + 1
    if self._can_launch() >= 0: return t1
    nxt = min((*(op.retire_t for op in self.inflight), *(b[0] for b in self.bar_releases)), default=10**18)
    if nxt <= t1: return t1
    for s in self.simds:
      if (salu_q := self.alu_q[1][s]): nxt = min(nxt, max(self.salu_free[s], salu_q[0].min_exec_t))
      if (valu_q := self.alu_q[0][s]):
        op, (vr_ok, vr_t) = valu_q[0], self._valu_operand_ready(valu_q[0], t)
        if vr_t < 10**18:
          is_tfu = op.info.kind == "TFU"
          nxt = min(nxt, max(self.tfu_free[s] if is_tfu else self.valu_free[s],
                             (self.last_valu_aluexec[s] + 1) if is_tfu else max(0, self.last_valu_aluexec[s] + 1 - op.cyc), t1 if vr_ok else vr_t))
      if nxt <= t1: return t1
    nxt = min(nxt, min((max(self.mem_free[is_vmem][cu_half], op.min_exec_t) for is_vmem, cu_half in ((0, 0), (0, 1), (1, 0), (1, 1))
                        for op in self.mem_q[is_vmem][cu_half]), default=10**18))
    if nxt <= t1: return t1
    for w in self.waves:
      if not w.in_barrier and (issue_res := self._can_issue(w, t))[1] < 10**18: nxt = min(nxt, t1 if issue_res[0] else issue_res[1])
    return max(t1, nxt)

  def _fetch_icache(self, line: int, last_line: int, t: int):
    if line not in self.icache: self.icache[line], self.icache_bus_free = (st := max(t, self.icache_bus_free)) + L0I_MISS_LAT, st + 4
    if line != last_line: self.icache.setdefault(line + 1, max(t, self.icache[line]) + L0I_MISS_LAT)

  def run(self) -> list[tuple]:
    while True:
      t = self.t
      if self.pending_wgs: self._launch_pending(t)
      self._retire_at(t)
      self._exec_at(t)
      self._retire_at(t)
      for s in self.simds:
        used: set[str] = set()
        for w in (sorted(self.by_simd[s], key=lambda w: -w.prio) if self.has_prio else list(self.by_simd[s])):
          if w.in_barrier: continue
          while w.idx < len(w.steps) and self.dec[w.steps[w.idx][0]].kind == "S_DELAY_ALU":
            if t < w.ready_t: break
            pc_del = w.steps[w.idx][0]
            self._fetch_icache(line := pc_del >> 7, w.last_line, t)
            if t < self.icache[line]: break
            if isinstance(ins := self.insts[pc_del], r3.SOPP):
              simm = ins.simm16
              w.pending_delays.extend((skip, dep_id) for skip, dep_id in ((0, simm & 0xf), ((simm >> 4) & 7, (simm >> 7) & 0xf)) if dep_id)
            w.last_line, w.idx = line, w.idx + 1
          if w.idx < len(w.steps) and (cur_info := self.dec[w.steps[w.idx][0]]).kind not in ("S_ENDPGM", "S_DELAY_ALU") and t >= w.ready_t:
            if (not w.pending_delays or (w.steps[w.idx][2] == 0 and cur_info.exec_masked)
                or cur_info.kind not in (*_VALU_KINDS, "SALU") or self._delay_ready(w, t)[0]):
              self._fetch_icache(w.steps[w.idx][0] >> 7, w.last_line, t)
          if self._can_issue(w, t)[0]: self._issue(w, t, used)
      if not self.pending_wgs and not self.waves: return _sort_evs(self.events)
      self.t = self._next_event_t(t)
      assert self.t < 10**18, f"RDNA3CU deadlock at t={t}"

def _sort_evs(evs: list[tuple]) -> list[tuple]: return sorted(evs, key=lambda e: (e[0], _EVENT_PRIO.get(e[1], 9)))

def simulate_cu(insts: Mapping[int, Inst], wave_traces: list, simd_sel: int = 0, base_t: int = 200, cu: int = 0,
                pending_wgs: list | None = None, max_cu_wgs: int = 32, max_simd_w: int = 16, wgp_mode: bool = False):
  return RDNA3CU(insts, wave_traces, simd_sel, base_t, cu, pending_wgs, max_cu_wgs, max_simd_w, wgp_mode).run()

def encode_sqtt(events: list[tuple], simd_sel: int = 0, clock_mhz: int = 2400, token_exclude: int = 0, wgp_sel: int = 0) -> bytes:
  cur_t, bits = 0, 0
  out, acc = bytearray(), 0
  def push(cls, kw: dict, delta: int = -1):
    nonlocal acc, bits
    val = cls.encoding.default
    for k, v in kw.items():
      if k != "encoding" and (bf := cls._fields.get(k)) is not None: val |= ((v.value if isinstance(v, Enum) else v) & bf.mask) << bf.lo
    if delta >= 0: val |= (delta & cls.delta.mask) << cls.delta.lo
    acc, bits = acc | (val << bits), bits + 4 * cls._size_nibbles
    if bits >= 64:
      out.extend((acc & ((1 << ((n_bytes := bits >> 3) << 3)) - 1)).to_bytes(n_bytes, "little"))
      acc, bits = acc >> (n_bytes << 3), bits & 7
  def adv(t: int, max_d: int) -> int:
    nonlocal cur_t
    assert t >= cur_t, f"SQTT timestamp regression: {t} < {cur_t}"
    dt, cur_t = t - cur_t, t
    if dt <= max_d: return dt
    while dt > 0xfffffffff:
      push(TS_DELTA_OR_MARK, {"delta": 0xfffffffff, "pl": 0, "rt": 0})
      dt -= 0xfffffffff
    if dt: push(TS_DELTA_SHORT, {"delta": dt - 4}) if 4 <= dt <= 19 else push(TS_DELTA_OR_MARK, {"delta": dt, "pl": 0, "rt": 0})
    return 0
  kept = [e for e in events if _EXCLUDE_BIT.get(e[1]) is None or not (token_exclude & (1 << _EXCLUDE_BIT[e[1]]))] if token_exclude else events
  start_t = min(100, kept[0][0]) if kept else 100
  # gfx1100 LAYOUT_HEADER sel_a=6 observed across official captures
  push(LAYOUT_HEADER, {"layout": 3, "simd": simd_sel, "group": wgp_sel, "sel_a": 6, "sel_b": 0, "flag4": 0})
  adv(start_t, 0)
  push(TS_DELTA_OR_MARK, {"delta": 1000, "pl": 0, "rt": 1})
  def merge(grp: list[tuple], ixs: Sequence[int], pkt: tuple): return [pkt if i == ixs[0] else e for i, e in enumerate(grp) if i not in ixs[1:]]
  # Coalesce same-cycle IMMEDIATE -> IMMEDIATE_MASK, WAVERDY masks, and VALU+SALU -> VALU_SALU
  for t, g in itertools.groupby(kept, key=operator.itemgetter(0)):
    if len(grp := list(g)) > 1:
      if len(imms := [i for i, e in enumerate(grp) if e[1] is IMMEDIATE]) >= 2:
        waves = [grp[j][2]["wave"] for j in imms]
        assert len(set(waves)) == len(waves), f"duplicate same-wave IMMEDIATE at t={t}"
        grp = merge(grp, imms, (t, IMMEDIATE_MASK, {"mask": functools.reduce(int.__or__, (1 << w for w in waves), 0)}))
      if len(wrds := [i for i, e in enumerate(grp) if e[1] is WAVERDY]) >= 2:
        grp = merge(grp, wrds, (t, WAVERDY, {"mask": functools.reduce(int.__or__, (grp[j][2]["mask"] for j in wrds), 0)}))
      alu_v = [i for i, e in enumerate(grp) if e[1] is ALUEXEC and e[2]["src"] is AluSrc.VALU]
      if alu_v and (alu_s := [i for i, e in enumerate(grp) if e[1] is ALUEXEC and e[2]["src"] is AluSrc.SALU]):
        grp = merge(grp, (min(alu_v[0], alu_s[0]), max(alu_v[0], alu_s[0])), (t, ALUEXEC, {"src": AluSrc.VALU_SALU}))
    for _, cls, kw in grp: push(cls, kw, adv(t, cls.delta.mask) if cls.delta else -1)
  adv(end_t := max(cur_t, start_t) + 240, 0)
  push(TS_DELTA_OR_MARK, {"delta": 1000 + max(1, ((end_t - start_t) * 100) // clock_mhz), "pl": 0, "rt": 1})
  if bits: out.extend(acc.to_bytes((bits + 7) >> 3, "little"))
  return bytes(out + bytes(16 + (-(len(out) + 16) & 31)))

@functools.lru_cache(maxsize=32)
def _unpack_wave(code: bytes, raw: bytes) -> tuple[tuple, ...]:
  insts, blocks = _decode_blocks(code)
  arr, steps = memoryview(raw).cast("I").tolist(), []
  exec_map: dict[int, int] = {}
  aux_map: dict[int, int | tuple[int, ...]] = {}
  i, n = 0, len(arr)
  while i < n:
    tag_t, off_k = arr[i] >> 30, arr[i] & 0x3fffffff
    if tag_t == 0:
      assert i + 3 <= n, f"truncated trace record at {i}"
      offs, (br, cur_ex) = blocks.get(arr[i], ()), (bool(arr[i + 1]), arr[i + 2])
      for k, (off, is_br) in enumerate(offs):
        cur_ex = exec_map.pop(off, cur_ex)
        steps.append((off, is_br or (br and k == len(offs) - 1), cur_ex, aux_map.pop(off, None)))
      exec_map, aux_map = {}, {}
      i += 3
    elif tag_t == 2 and isinstance(insts.get(off_k), r3.DS):
      assert i + 17 <= n, f"truncated DS trace record at {i}"
      aux_map[off_k], i = tuple(((word >> shift) & 0xffff) << 2 for word in arr[i + 1:i + 17] for shift in (0, 16)), i + 17
    else:
      assert i + 2 <= n, f"truncated trace record at {i}"
      (exec_map if tag_t == 1 else aux_map)[off_k], i = arr[i + 1], i + 2
  # Avoid a dangling taken branch on a saturated trace: fall through if S_ENDPGM follows CBRANCH, else drop it
  if steps and steps[-1][1] and "BRANCH" in (last_op := _op_name(insts[steps[-1][0]])):
    nxt = steps[-1][0] + insts[steps[-1][0]].size()
    if "CBRANCH" in last_op and nxt in insts and _op_name(insts[nxt]).startswith("S_ENDPGM"):
      steps[-1] = (steps[-1][0], False, steps[-1][2], steps[-1][3])
    else: steps.pop()
  return tuple(steps)

def unpack_trace(code: bytes, buf, n_waves: int, stride: int = TRACE_STRIDE) -> list[tuple[tuple, ...]]:
  out = []
  for w in range(n_waves):
    base, cnt = w * stride, int(buf[w * stride])
    assert cnt < stride and (base + 1 + cnt) <= len(buf), f"SQTT trace truncated for wave {w}: {cnt}"
    raw = buf[base + 1:base + 1 + cnt]
    out.append(_unpack_wave(code, raw.tobytes() if isinstance(buf, memoryview) else array.array("I", raw).tobytes()))
  return out

def cu_schedule(se_masks: list[int]) -> list[tuple[int, int]]:
  se_wgps = [[c for c in range(4) if m & (1 << c)] + [8 + c for c in range(4) if m & (1 << (16 + c))] for m in se_masks]
  return [(se, wgps[k]) for k in range(max((len(w) for w in se_wgps), default=0)) for se, wgps in enumerate(se_wgps) if k < len(wgps)]

def se_occupancy_events(ref_evs: list[tuple], n_wg: int, wg_waves: int, total_cus: int, se_wg_offsets: Sequence[tuple[int, int]],
                        skip_cu: int = -1, base_t: int = 200, merge: list[tuple] | None = None, max_wgs: int | None = None) -> list[tuple]:
  ws_map: dict[tuple[int, int], list[int]] = {}
  pairs: list[tuple[int, int, int, int]] = []
  ref_cu = next(((kw["sa"], kw["wgp"]) for _, c, kw in ref_evs if c is WAVESTART), None)
  for t, c, kw in ref_evs:
    if (kw.get("sa"), kw.get("wgp")) != ref_cu: continue
    if c is WAVESTART: ws_map.setdefault((kw["simd"], kw["wave"]), []).append(t)
    elif c is WAVEEND and (ts := ws_map.get((kw["simd"], kw["wave"]))): pairs.append((ts.pop(0), t, kw["simd"], kw["wave"]))
  if not (pairs := sorted(pairs)): return list(merge or ())
  t0, dur = pairs[0][0], max(1, max(p[1] for p in pairs) - pairs[0][0] + 1)
  out, lim = list(merge or ()), max_wgs or n_wg
  for o_cu, o_pos in se_wg_offsets:
    if o_cu == skip_cu or o_pos >= n_wg: continue
    sa, wgp = (o_cu >> 3) & 1, o_cu & 7
    for k in range(min((n_wg - 1 - o_pos) // total_cus + 1, lim) * wg_waves):
      ws_t, we_t, s, slot = pairs[k % len(pairs)]
      shift = base_t - t0 + (k // len(pairs)) * dur
      out.extend(((ws_t + shift, WAVESTART, {"sa": sa, "simd": s, "wgp": wgp, "wave": slot, "id7": _HW_WAVESTART_ID7}),
                  (we_t + shift, WAVEEND, {"sa": sa, "simd": s, "wgp": wgp, "wave": slot})))
  return _sort_evs(out)

def simulate_dispatch(code: bytes, gl: Sequence[int], lc: Sequence[int], wave_steps: list, total_cus: int, simd_sel: int = 0,
                      base_t: int = 200, cu: int = 0, wg_offset: int = 0, rsrc1: int = 0, rsrc2: int = 0) -> list[tuple]:
  n_wg, wg_waves = max(1, gl[0] * gl[1] * gl[2]), max(1, (lc[0] * lc[1] * lc[2] + 31) // 32)
  if total_cus <= 0 or wg_offset >= n_wg: return []
  wgp_wgs = min((n_wg - 1 - wg_offset) // total_cus + 1, len(wave_steps) // wg_waves)
  max_s = min(16, 1536 // (((((rsrc1 & 0x3f) + 1) * 8 + 23) // 24) * 24))  # gfx1100 Wave32 24-VGPR block granularity
  # CU mode caps at 16 WGs / 64 KB LDS per CU; WGP mode spans all 4 SIMDs (32 WGs / 128 KB LDS)
  lds_bytes = ((rsrc2 >> 15) & 0x1ff) * 512
  wgp_mode = lds_bytes > 65536 or bool((rsrc1 >> 29) & 1) or wg_waves > 2 * max_s
  if wgp_mode and 4 * max_s < wg_waves: max_s = (wg_waves + 3) // 4
  max_wgs = max(1, min(32 if wgp_mode else 16, ((4 if wgp_mode else 2) * max_s) // wg_waves,
                       ((131072 if wgp_mode else 65536) // lds_bytes) if lds_bytes else 32))
  return simulate_cu(_decode_blocks(code)[0], [], simd_sel, base_t, cu,
                     [wave_steps[g * wg_waves:(g + 1) * wg_waves] for g in range(wgp_wgs)], max_wgs, max_s, wgp_mode)
