"""SQTT trace encoder for waves timed by sqtt_model."""
from __future__ import annotations
from collections import Counter
from tinygrad.helpers import ceildiv, prod
from tinygrad.renderer.amd.dsl import Inst, NULL
from tinygrad.renderer.amd.sqtt import (PacketType, InstOp, AluSrc, MemSrc, LAYOUT_HEADER, WAVESTART, WAVEEND, INST, IMMEDIATE, IMMEDIATE_MASK,
                                        VALUINST, ALUEXEC, VMEMEXEC, TS_DELTA_OR_MARK)
from tinygrad.runtime.autogen import hsa
from tinygrad.runtime.autogen.amd.rdna3 import ins as ir3
from tinygrad.runtime.autogen.amd.rdna3.enum import SOPPOp
from test.mockgpu.amd.sqtt_decode import EXEC, Kind, Op, ValuClass
from test.mockgpu.amd.sqtt_model import CU, Wave

CUS = 96                                 # compute units of the mock device
LAYOUT, SEL_A = 3, 6                     # LAYOUT_HEADER fields of an RDNA3 thread trace
END_PAD_NIBBLES, ALIGN_NIBBLES = 32, 64  # trailing zero padding and blob alignment
# a slot's WAVEEND comes before its refill's WAVESTART
CYCLE_ORDER = {WAVEEND: 0, WAVESTART: 1, INST: 2, VALUINST: 3, IMMEDIATE: 4, IMMEDIATE_MASK: 4, ALUEXEC: 5, VMEMEXEC: 6}
Event = tuple[int, type[PacketType], dict]

SOPP_NO_PACKET = frozenset({SOPPOp.S_ENDPGM, SOPPOp.S_ENDPGM_SAVED, SOPPOp.S_ENDPGM_ORDERED_PS_DONE, SOPPOp.S_DELAY_ALU})
SOPP_IMMEDIATE = frozenset({SOPPOp.S_NOP, SOPPOp.S_CLAUSE, SOPPOp.S_WAIT_IDLE, SOPPOp.S_WAIT_EVENT, SOPPOp.S_SLEEP,
                            SOPPOp.S_SET_INST_PREFETCH_DISTANCE})

VALU_CLASS_OP = {ValuClass.B64: InstOp.VALUB_2, ValuClass.QUARTER: InstOp.VALUB_4, ValuClass.F64: InstOp.VALUB_16}

def memory_count(inst) -> tuple[str, bool, int]:
  unit = 'LDS' if isinstance(inst, ir3.DS) else 'SGMEM' if isinstance(inst, ir3.GLOBAL) else 'FLAT'
  n = 2 if unit == 'FLAT' or (unit == 'SGMEM' and inst.saddr == NULL) else 1
  writes = Op.decode(inst).writes_mem
  if writes: n += ceildiv(inst.op_bits.get('data0', inst.op_bits.get('data', 32)) + inst.op_bits.get('data1', 0), 32)
  return unit, writes, n  # n is the count in the op name

def memory_op(inst) -> InstOp:
  unit, writes, n = memory_count(inst)
  return InstOp.LDS_RD if unit == 'LDS' and not writes else InstOp[f"{unit}_{'WR' if writes else 'RD'}_{n}"]

def other_memory_op(inst) -> InstOp:
  unit, _, n = memory_count(inst)
  return InstOp[f"OTHER_{'VMEM' if unit == 'SGMEM' else unit}_{n}"]

def packet(inst:Inst, taken:bool|None, lone:bool=False) -> tuple[type[PacketType], InstOp|None]|None:
  """The packet an issued instruction leaves in the trace, if any."""
  op = Op.decode(inst)
  if op.kind is Kind.WAITCNT: return IMMEDIATE, None
  if isinstance(inst, ir3.SOPP):
    if op.opcode in SOPP_NO_PACKET: return None
    if op.opcode in SOPP_IMMEDIATE: return IMMEDIATE, None
    if op.kind is Kind.BARRIER: return (IMMEDIATE, None) if lone else (INST, InstOp.BARRIER)
    if op.kind is Kind.BRANCH: return INST, InstOp.JUMP if taken else InstOp.JUMP_NO
    return INST, InstOp.SALU
  if op.kind is Kind.TRANS: return INST, InstOp.VALUT_4
  if op.kind is Kind.VALU:
    if isinstance(inst, ir3.VOPD): return VALUINST, None
    if EXEC in op.writes: return INST, InstOp.VALU1_WR_EXEC
    return (INST, VALU_CLASS_OP[op.cls]) if op.cls in VALU_CLASS_OP else (VALUINST, None)
  if op.kind is Kind.SMEM: return INST, InstOp.SMEM_RD
  if op.kind in (Kind.DS, Kind.VMEM): return INST, memory_op(inst)
  return INST, InstOp.SALU_WR_EXEC if EXEC in op.writes else InstOp.SALU

def wave_events(index:int, wave:Wave, lone:bool=False) -> list[Event]:
  assert 0 <= wave.slot <= WAVESTART.wave.mask, f"wave slot {wave.slot} does not fit the WAVESTART packet"
  events: list[Event] = [(wave.start, WAVESTART, {'simd': 0, 'wgp': 0, 'wave': wave.slot, 'id7': index & WAVESTART.id7.mask})]
  for issue in wave.issued:
    if (p := packet(issue.inst, issue.step.taken, lone)) is None: continue
    cls, op = p
    events.append((issue.at, cls, {'wave': wave.slot} if op is None else {'wave': wave.slot, 'op': op}))
    # VIZ pairs execs with dispatches in issue order
    if issue.alu_exec is not None: events.append((issue.alu_exec, ALUEXEC, {'src': AluSrc.VALU}))
    if issue.salu_exec is not None: events.append((issue.salu_exec, ALUEXEC, {'src': AluSrc.SALU}))
    if issue.mem_exec is not None:
      events.append((issue.mem_exec, VMEMEXEC, {'src': MemSrc.LDS if isinstance(issue.inst, ir3.DS) else MemSrc.VMEM}))
  end = wave.issued[-1].at if wave.issued else wave.start
  events.append((end + 1, WAVEEND, {'simd': 0, 'wgp': 0, 'wave': wave.slot}))
  return events

def other_events(wave:Wave) -> list[Event]:
  events: list[Event] = []
  for issue in wave.issued:
    if issue.op.kind not in (Kind.DS, Kind.VMEM): continue
    events.append((issue.at, INST, {'wave': wave.slot, 'op': other_memory_op(issue.inst)}))
    if issue.mem_exec is not None:
      events.append((issue.mem_exec, VMEMEXEC, {'src': MemSrc.LDS_ALT if isinstance(issue.inst, ir3.DS) else MemSrc.VMEM_ALT}))
  return events

def merge_alu_exec(events:list[Event]) -> list[Event]:
  # a VALU and a SALU in one cycle share one ALUEXEC
  alu = {(at, f['src']) for at, cls, f in events if cls is ALUEXEC}
  both = {at for at, src in alu if src is AluSrc.VALU and (at, AluSrc.SALU) in alu}
  return [(at, cls, {'src': AluSrc.VALU_SALU} if cls is ALUEXEC and at in both else f)
          for at, cls, f in events if not (cls is ALUEXEC and at in both and f['src'] is AluSrc.SALU)]

def merge_immediates(events:list[Event]) -> list[Event]:
  # same-cycle IMMEDIATEs share one IMMEDIATE_MASK
  masks: dict[int, int] = {}
  for at, cls, f in events:
    if cls is IMMEDIATE: masks[at] = masks.get(at, 0) | 1 << f['wave']
  shared = {at: mask for at, mask in masks.items() if mask & (mask - 1)}
  out: list[Event] = []
  for at, cls, f in events:
    if cls is IMMEDIATE and at in shared:
      if (mask := shared[at]): out.append((at, IMMEDIATE_MASK, {'mask': mask}))
      shared[at] = 0
    else: out.append((at, cls, f))
  return out

def nibbles(cls:type[PacketType], **fields) -> list[int]:
  raw = cls.encoding.default
  for name, value in fields.items(): raw = cls._fields[name].set(raw, value)
  return [(raw >> (4 * i)) & 0xF for i in range(cls._size_nibbles)]

def pack(events:list[Event]) -> bytes:
  out = nibbles(LAYOUT_HEADER, layout=LAYOUT, sel_a=SEL_A)
  now = 0
  for at, cls, fields in sorted(events, key=lambda e: (e[0], CYCLE_ORDER[e[1]])):  # stable sort keeps ties in wave order
    delta = at - now
    if delta > cls._fields['delta'].mask:
      out += nibbles(TS_DELTA_OR_MARK, delta=delta)
      delta = 0
    out += nibbles(cls, delta=delta, **fields)
    now = at
  out += [0] * END_PAD_NIBBLES
  out += [0] * (-len(out) % ALIGN_NIBBLES)
  return bytes(lo | hi << 4 for lo, hi in zip(out[::2], out[1::2]))

def encode(waves:list[Wave]) -> bytes:
  """The SQTT trace of SIMD 0 with SIMD 1's memory ops."""
  sizes = Counter(wave.group for wave in waves)
  events = [e for index, wave in enumerate(waves)
            for e in (wave_events(index, wave, sizes[wave.group] == 1) if wave.simd == 0 else other_events(wave))]
  return pack(merge_immediates(merge_alu_exec(events)))

def trace_dispatch(steps:list, lc:list[int], rsrc2:int, ses:int=1) -> list[bytes]:
  """The SQTT trace of each traced CU's share of one dispatch."""
  lds_granules = (rsrc2 & hsa.AMD_COMPUTE_PGM_RSRC_TWO_GRANULATED_LDS_SIZE) >> hsa.AMD_COMPUTE_PGM_RSRC_TWO_GRANULATED_LDS_SIZE_SHIFT
  wg_waves = ceildiv(prod(lc), 32)
  return [encode(CU([w for i, w in enumerate(steps) if i // wg_waves % ses == se], wg_waves=wg_waves, lds_bytes=lds_granules * 512).run())
          for se in range(ses)]
