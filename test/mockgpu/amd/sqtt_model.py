"""Cycle model of one RDNA3 compute unit that times emulated SQTT traces.
Constants are in cycles unless noted."""
from __future__ import annotations
import collections, functools
from dataclasses import dataclass, field
from typing import Iterable, Sequence
from tinygrad.helpers import getbits, round_up
from tinygrad.renderer.amd.dsl import Inst
from tinygrad.runtime.autogen.amd.rdna3.enum import DSOp, SOPKOp, SOPPOp
from tinygrad.runtime.autogen.amd.rdna3.ins import DS
from test.mockgpu.amd.sqtt_decode import Kind, Op, ValuClass, DS_TWO_ADDR, lds_width, ds_addresses, is_vgpr, is_sgpr
from test.mockgpu.amd.sqtt_decode import VCC, VCC_HI, EXEC, EXEC_HI, SCC, NULL, VGPR0

NEVER = -1 << 30                    # a time long past
OPEN = 1 << 40                      # a cycle not known yet
KERNARG_SGPRS = frozenset((0, 1))  # s[0:1] hold the kernarg pointer at launch
VGPR_BANKS = 4
def bank(vgpr:int) -> int: return vgpr % VGPR_BANKS
def sgpr_pair(r:int) -> int: return r >> 1
def pair_regs(p:int) -> set[int]: return {2 * p, 2 * p + 1}

SALU_RESULT_VISIBLE = 5       # a SALU result reaches the VALUs this long after exec
MEM_AFTER_RESULT = 4          # DS and VMEM issue after the latest VALU result
VALU_AFTER_VGPR_READ = 5      # next VALU after a memory op read its last VGPR
CODE_LINE = 64                # code bytes per line
# VALUs after a SALU EXEC write and their exec delay
EXEC_FRESH_VALUS, EXEC_FRESH_EXEC = 2, 9

@dataclass(frozen=True)
class Step:
  """One executed instruction of a wave."""
  inst: Inst
  taken: bool|None = None
  addrs: list[int]|None = None  # DS address per active lane

@dataclass
class Issue:
  at: int
  step: Step
  op: Op
  alu_exec: int|None = None     # ALUEXEC cycle of a VALU or TRANS
  salu_exec: int|None = None    # ALUEXEC cycle of a SALU or SMEM
  mem_exec: int|None = None     # VMEMEXEC cycle of a DS or VMEM op
  @property
  def inst(self): return self.step.inst

@dataclass(eq=False)
class Pending:
  at: int = OPEN

@dataclass(frozen=True)
class ValuIssue:
  at: int
  passes: int

@dataclass
class BankWrite:
  at: int
  banks: frozenset[int]

@dataclass
class MaskWrite:
  by_valu: bool
  at: int
  index: int

@dataclass(eq=False)
class VectorState:
  """Per-wave state of a SIMD's vector side."""
  vgpr_exec: dict[int, int] = field(default_factory=dict)
  vgprs_written: set[int] = field(default_factory=lambda: {VGPR0})
  latched_vgprs: set[int] = field(default_factory=set)
  evicted: set[int] = field(default_factory=set)
  cold_results: set[int] = field(default_factory=set)
  first_valu: int = NEVER
  valu_issues: list[ValuIssue] = field(default_factory=list)
  trans_issues: list[int] = field(default_factory=list)
  valu_write: BankWrite = field(default_factory=lambda: BankWrite(NEVER, frozenset()))
  trans_write: BankWrite = field(default_factory=lambda: BankWrite(NEVER, frozenset()))
  valus_since_exec_write: int = EXEC_FRESH_VALUS
  vcc_writes: list[int] = field(default_factory=list)
  mask_writes: dict[int, MaskWrite] = field(default_factory=dict)
  salu_hold: int = 0
  sgpr_landed: int = 0
  carry_hold: int = 0

  @property
  def last_result(self) -> int: return max(self.valu_write.at, self.trans_write.at)
  @property
  def vcc_landed(self) -> int: return self.vcc_writes[-1] if self.vcc_writes else 0
  def hold_salu(self, at:int): self.salu_hold = max(self.salu_hold, at)
  def salu_wrote(self, op:Op, t:int, index:int):
    if VCC in op.writes: self.mask_writes[VCC] = MaskWrite(False, t, index)
    for r in op.sgpr_dsts: self.mask_writes.pop(r, None)
  def loaded(self, regs:frozenset):
    self.latched_vgprs -= regs
    self.evicted |= regs

@dataclass(eq=False)
class ScalarState:
  """Per-wave state of a SIMD's ScalarUnit."""
  salu_issue_of: dict[int, int] = field(default_factory=dict)
  writer: dict[int, QueuedSalu] = field(default_factory=dict)
  flag_writer: dict[int, QueuedSalu] = field(default_factory=dict)
  last_salu: int = NEVER
  last_entry: QueuedSalu|None = None
  last_getreg: int = NEVER
  last_getreg_cycles: bool = False

  @property
  def last_salu_exec(self) -> int: return NEVER if self.last_entry is None else self.last_entry.exec
  @property
  def visible_at(self) -> int: return self.last_salu_exec + SALU_RESULT_VISIBLE
  def salu_exec_of(self, r:int, default:int) -> int: return default if (q := self.writer.get(r)) is None else q.exec
  def valu_read_at(self, r:int) -> int:
    if (q := self.writer.get(r)) is None: return 0
    return q.exec + SALU_RESULT_VISIBLE + (SALU_MUL_EXTRA if q.op.salu_multiply else 0)
  def branch_ready(self, f:int) -> int: return 0 if (q := self.flag_writer.get(f)) is None else q.exec + SCC_AFTER_SALU_EXEC
  def overwritten(self, r:int): self.writer.pop(r, None)

@dataclass(eq=False)
class Wave:
  steps: list[Step]
  simd: int
  slot: int
  start: int
  group: int = 0
  index: int = 0
  next_issue: int = 0
  issued: list[Issue] = field(default_factory=list)
  pc: int = 0
  redirect_line: int|None = None
  delays: list[tuple[int, int]] = field(default_factory=list)  # pairs of instructions ahead and dependency id
  at_barrier: bool = False
  vgpr_ready: dict[int, int] = field(default_factory=lambda: {VGPR0: 0})
  scalar_ready: dict[int, int] = field(default_factory=dict)
  lgkm: list[Pending] = field(default_factory=list)
  vm: list[int] = field(default_factory=list)
  kernarg_regs: set[int] = field(default_factory=lambda: set(KERNARG_SGPRS))
  valu_hold: int = 0
  ds_unread: int = 0
  last_ds: LDSRequest|None = None
  last_smem: int = NEVER
  v: VectorState = field(default_factory=VectorState)
  s: ScalarState = field(default_factory=ScalarState)

  @property
  def done(self) -> bool: return self.index >= len(self.steps)
  @property
  def step(self) -> Step: return self.steps[self.index]
  @functools.cached_property
  def ops(self) -> list[Op]: return [Op.decode(s.inst) for s in self.steps]
  @property
  def op(self) -> Op: return self.ops[self.index]
  @property
  def earliest(self) -> int: return max(self.start, self.next_issue)
  @property
  def last_kind(self) -> Kind|None: return self.issued[-1].op.kind if self.issued else None
  def wrote(self, regs:frozenset): self.kernarg_regs -= regs
  def hold_valu(self, at:int): self.valu_hold = max(self.valu_hold, at)

def scalar_sources_ready(w:Wave, op:Op, t:int) -> int: return max([t, *(w.scalar_ready.get(r, 0) for r in op.scalar_srcs if r != NULL)])
def after_valu_results(w:Wave, t:int, collide:bool=False) -> int: return max(t, w.v.last_result + MEM_AFTER_RESULT + (1 if collide else 0))

# wave start per SIMD and slot after slot 0
WAVE_START = ((0, 4, 15, 24, 36, 48, 56, 64, 72, 80, 86, 94, 102, 113, 120, 128),
              (0, 6, 12, 24, 32, 44, 52, 63, 70, 78, 86, 94, 102, 108, 119, 126))
GETREG_EARLY = frozenset({(0, 2), (0, 13), (1, 7), (1, 14)})  # slots that start a cycle early when s_getreg is first
SIMD1_START, SIMD1_START_PAIR = 6, 4  # SIMD1's start offset and the same for two-wave groups
WAVE_SLOTS = 16                        # waves resident per SIMD
VGPR_FILE, VGPR_GRANULE = 1536, 24     # VGPRs per SIMD lane and the allocation granule
CU_LDS, CU_GROUPS = 65536, 32          # LDS bytes and workgroups per CU
REFILL_LAT = 391                       # a refilled slot starts this long after the last VMEM
REFILL_AFTER_END = 2                   # and at least this long after the last issue
CYCLE_LIMIT = 1 << 22
SHARED_PORT = {Kind.TRANS: Kind.VALU, Kind.BRANCH: Kind.SOPP, Kind.BARRIER: Kind.SOPP}
def resident_groups(wg_waves:int, lds_bytes:int, vgprs:int) -> int:
  slots = min(WAVE_SLOTS, VGPR_FILE // round_up(vgprs, VGPR_GRANULE)) if vgprs else WAVE_SLOTS
  return max(1, min(2 * slots // wg_waves, CU_LDS // lds_bytes if lds_bytes else CU_GROUPS, CU_GROUPS))
def wave_start(simd:int, slot:int, getreg_first:bool=False) -> int:
  return WAVE_START[simd][slot] - (1 if getreg_first and (simd, slot) in GETREG_EARLY else 0)
def port(op:Op) -> Kind|None: return None if op.kind is Kind.NOP else SHARED_PORT.get(op.kind, op.kind)

class SIMD:
  """A SIMD's units by instruction kind."""
  def __init__(self, simd:int, lds:LDSPort, scache:ScalarCache, vmem:VmemPipe):
    self.salu = ScalarUnit()
    self.valu = VectorUnit(self.salu, lds.vgpr_reads[simd])
    self.units: dict[Kind, VectorUnit|ScalarUnit|VmemPipe|ScalarCache|LDSPort] = {
      Kind.VALU: self.valu, Kind.TRANS: self.valu, Kind.SALU: self.salu, Kind.VMEM: vmem, Kind.SMEM: scache, Kind.DS: lds}

class CU:
  """The traced compute unit."""
  def __init__(self, waves:Sequence[Sequence[Step|tuple]], wg_waves:int|None=None, lds_bytes:int=0):
    steps = [[s if isinstance(s, Step) else Step(*s) for s in wave] for wave in waves]
    ops = [Op.decode(s.inst) for wave in steps for s in wave]  # VGPR allocation is per kernel
    vgprs = max((r - VGPR0 + 1 for op in ops for r in op.srcs | op.writes if is_vgpr(r)), default=0)
    wg = wg_waves or max(1, len(waves))
    resident = resident_groups(wg, lds_bytes, vgprs) * wg
    placed = [(i % 2, i % resident // 2) for i in range(len(waves))]
    assert all(slot < len(WAVE_START[simd]) for simd, slot in placed), f"{resident} resident waves do not fit {2 * WAVE_SLOTS} slots"
    self.refills = {i: i - resident for i in range(resident, len(waves))}
    s1 = SIMD1_START_PAIR if wg == 2 else SIMD1_START
    getreg_first = [bool(wave) and Op.decode(wave[0].inst).getreg for wave in steps]
    starts = [OPEN if i in self.refills else wave_start(simd, slot, getreg_first[i]) + s1 * simd for i, (simd, slot) in enumerate(placed)]
    self.waves = [Wave(steps=wave, simd=simd, slot=slot, start=start, group=i // wg)
                  for i, (wave, (simd, slot), start) in enumerate(zip(steps, placed, starts))]
    self.groups = [self.waves[i:i + wg] for i in range(0, len(self.waves), wg)]
    self.ended = sum(w.done for w in self.waves)
    # ports serve waves by workgroup then by slot
    self.port_order = sorted(range(len(self.waves)), key=lambda i: (self.waves[i].group, self.waves[i].slot, i))
    self.lds = LDSPort()
    self.scache = ScalarCache(len(self.waves))
    self.vmem = VmemPipe(self.lds.port)
    self.simds = [SIMD(s, self.lds, self.scache, self.vmem) for s in (0, 1)]
    self.fetcher = InstFetch(FETCH_MEM)
    self.barriers: dict[int, Barrier] = collections.defaultdict(Barrier)
    self.seq = Sequencer(self.barriers, lone=wg == 1, simds=self.simds)

  def run(self, limit:int=CYCLE_LIMIT) -> list[Wave]:
    t, ended = 0, -1
    order = [self.waves[i] for i in self.port_order]
    resident: list[list[Wave]] = [[], []]
    while t < limit and self.ended < len(self.waves):
      if ended != self.ended:
        ended = self.ended
        self.refill()
        resident = [[w for w in order if w.simd == s and w.start != OPEN and not w.done] for s in (0, 1)]
      self.lds.tick(t)
      self.vmem.tick(t)
      moved = self.step_simd(0, resident[0], t)
      moved |= self.step_simd(1, resident[1], t)
      moved |= self.release_barrier(resident[0] + resident[1])
      if moved: t += 1
      else: t = max(t + 1, min([self.lds.next_tick(t), *(self.issue_at(w) for w in resident[0] + resident[1] if not w.at_barrier)]))
    if self.ended < len(self.waves): raise RuntimeError(f"waves still running after {limit} cycles")
    return self.waves

  def step_simd(self, simd:int, waves:list[Wave], t:int) -> bool:
    # TRANS run claims come before any issue this cycle
    used: set[Kind] = set()
    moved = False
    for w in waves:
      if not w.at_barrier and w.op.trans: self.simds[simd].valu.claim_run(w, w.op, self.seq.issue_at(w, w.op, w.earliest))
    for w in waves:
      if w.at_barrier or w.start > t: continue
      if w.op.kind is Kind.DELAY:
        moved = True
        if self.take_delays(w, t): continue
      issue_port = port(w.op)
      if issue_port in used or self.issue_at(w) > t: continue
      takes_port = self.seq.takes_port(w, w.op, t)
      self.issue(w, t)
      moved = True
      if issue_port is not None and takes_port: used.add(issue_port)
    return moved

  def issue_at(self, w:Wave) -> int:
    op = w.op
    t = self.seq.issue_at(w, op, w.earliest)
    unit = self.simds[w.simd].units.get(op.kind)
    return t if unit is None else unit.issue_at(w, op, t)

  def issue(self, w:Wave, t:int):
    op = w.op
    issue = Issue(t, w.step, op)
    w.issued.append(issue)
    w.next_issue = t + 1
    self.vmem.track_clause(w, op, w.index + 1 < len(w.steps) and w.ops[w.index + 1].kind is Kind.VMEM)
    unit = self.simds[w.simd].units.get(op.kind)
    if unit is not None: unit.book(w, op, issue)
    self.seq.book(w, op, issue)
    w.wrote(op.writes)
    self.advance(w, t)

  def advance(self, w:Wave, t:int):
    op = w.op
    jump = op.branch_offset if op.kind is Kind.BRANCH and w.step.taken else 0
    prev_pc = w.pc
    w.pc += op.size + jump
    w.index += 1
    w.next_issue = max(w.next_issue, self.fetcher.fetch(t, prev_pc, w.pc, None if w.done else w.op.size))
    if w.done: self.ended += 1

  def take_delays(self, w:Wave, t:int) -> bool:
    # s_delay_alu takes no issue cycle unless after s_waitcnt
    if w.last_kind is Kind.WAITCNT: w.next_issue = max(w.next_issue, t) + 1
    while not w.done and w.op.kind is Kind.DELAY:
      self.seq.take_delay(w, w.op)
      self.advance(w, max(t, w.next_issue - 1))
    return w.done

  def release_barrier(self, resident:list[Wave]) -> bool:
    released = False
    for g in sorted({w.group for w in resident if w.at_barrier}):
      if not all(w.at_barrier or w.done for w in self.groups[g]): continue
      at = self.barriers.pop(g).release()
      for w in self.groups[g]:
        if w.at_barrier: w.at_barrier, w.next_issue = False, max(w.next_issue, at)
      released = True
    return released

  def refill(self):
    for i, before in list(self.refills.items()):
      prev = self.waves[before]
      if not prev.done: continue
      vmem = [x.at for x in prev.issued if x.op.kind is Kind.VMEM]
      end = prev.issued[-1].at if prev.issued else prev.start
      self.waves[i].start = max((vmem[-1] if vmem else end) + REFILL_LAT, end + REFILL_AFTER_END)
      del self.refills[i]

VALU_DEPS, TRANS_DEPS = range(1, 5), range(5, 8)  # s_delay_alu ids VALU_DEP_1-4 and TRANS32_DEP_1-3
SALU_CYCLE_1 = 9
DEPCTR_VA_VCC = 1 << 1        # depctr bit to wait on VALU VCC writes
DEPCTR_VA_VDST = 0xF << 12    # depctr field to wait on VALU VGPR writes
# gaps after an ALU op to s_waitcnt, s_clause and a lone wave's s_barrier
WAITCNT_AFTER_ALU, CLAUSE_AFTER_ALU, LONE_BARRIER_AFTER = 2, 3, 3
# s_delay_alu holds for VALU, TRANS and SALU dependencies
DELAY_VALU, DELAY_TRANS, DELAY_SALU_CYCLE = 4, 10, 1
# next issue after a not-taken, near and far branch
BRANCH_NOT_TAKEN, BRANCH_NEAR, BRANCH_FAR = 3, 10, 26
TARGET_BLOCK = 16             # a near target crossing this many bytes adds a cycle
FAR_UPPER_HALF = 1            # a far target in a line's upper half adds a cycle
LINE_START_BYTES = 12         # far backward branches near a line start cost extra
FETCH_WINDOW_LINES = 3        # a forward target within this many lines is near
ALU_OR_VMEM_DS = frozenset((Kind.VALU, Kind.TRANS, Kind.SALU, Kind.DS, Kind.VMEM))
SLEEP_TICK = 64               # s_sleep wakes on ticks of this period
def delay_alu_fields(imm:int) -> tuple[int, int, int]: return getbits(imm, 0, 3), getbits(imm, 4, 6), getbits(imm, 7, 10)  # ID0, INSTSKIP and ID1
def waitcnt_fields(imm:int) -> tuple[int, int]: return getbits(imm, 10, 15), getbits(imm, 4, 9)  # vmcnt, lgkmcnt

class Sequencer:
  """Per-wave sequencing rules."""
  def __init__(self, barriers:dict[int, Barrier], lone:bool, simds:list[SIMD]):
    self.barriers = barriers
    self.lone = lone
    self.simds = simds
    self.sleep_phase = 0       # the sleep timer's phase at launch

  def issue_at(self, w:Wave, op:Op, t:int) -> int:
    t = self.kind_at(w, op, self.delay_at(w, op, t))
    # a wave's own full SALU queue holds its next op
    if w.last_kind is Kind.SALU and op.kind in (Kind.VALU, Kind.TRANS, Kind.VMEM, Kind.SMEM): t = self.simds[w.simd].salu.entry_at(t, w)
    return t

  def book(self, w:Wave, op:Op, issue:Issue):
    t = issue.at
    w.delays = [(countdown - 1, dep) for countdown, dep in w.delays if countdown > 0]
    if op.kind is Kind.BRANCH:
      target = w.pc + op.size + op.branch_offset    # w.pc is still the branch's own address
      target_size = w.ops[w.index + 1].size if w.index + 1 < len(w.steps) else 4
      w.next_issue = max(w.next_issue, t + self.branch_delay(w, issue.step.taken, w.pc, target, target_size))
      if issue.step.taken: w.redirect_line = target // CODE_LINE
    elif op.kind is Kind.BARRIER:
      w.at_barrier = not self.lone
      if w.at_barrier: self.barriers[w.group].arrive(w.simd, t)
    elif op.kind is Kind.WAITCNT:
      w.lgkm = [c for c in w.lgkm if c.at > t]
      w.vm = [d for d in w.vm if d > t]

  def delay_at(self, w:Wave, op:Op, t:int) -> int:
    after_smem = w.issued[-1].at if w.last_kind is Kind.SMEM else None
    for countdown, dep in w.delays:
      if countdown: continue
      if dep in VALU_DEPS:
        if len(w.v.valu_issues) >= dep:
          dependency = w.v.valu_issues[-dep]
          # counted in cycles the VALU queue had a free entry
          t = max(t, self.simds[w.simd].valu.queue.free_cycles_after(dependency.at, dependency.passes + DELAY_VALU))
        if after_smem is not None: t = max(t, after_smem + DELAY_VALU)
      if dep in TRANS_DEPS:
        back = dep - TRANS_DEPS.start + 1
        if len(w.v.trans_issues) >= back: t = max(t, w.v.trans_issues[-back] + DELAY_TRANS)
      if dep == SALU_CYCLE_1 and op.kind is Kind.SALU and w.issued: t = max(t, w.issued[-1].at + 1 + DELAY_SALU_CYCLE)
    return t

  def kind_at(self, w:Wave, op:Op, t:int) -> int:
    after_alu = w.last_kind in ALU_OR_VMEM_DS
    if op.opcode is SOPPOp.S_CLAUSE and after_alu: return max(t, w.issued[-1].at + CLAUSE_AFTER_ALU)
    if op.opcode is SOPPOp.S_SLEEP and op.imm > 0:
      lo = t + SLEEP_TICK * (op.imm - 1) + 1
      return lo + (self.sleep_phase - lo) % SLEEP_TICK
    if op.kind is Kind.BRANCH:
      flags_ready = [w.s.branch_ready(f) for f in (SCC, EXEC) if f in op.srcs]
      return max([scalar_sources_ready(w, op, t), *flags_ready])
    if op.kind is Kind.BARRIER and self.lone:
      last_valu = w.v.valu_issues[-1].at if w.v.valu_issues else NEVER
      return max(t, w.s.last_salu + LONE_BARRIER_AFTER, last_valu + LONE_BARRIER_AFTER)
    if op.kind is Kind.BARRIER: return self.barriers[w.group].issue_at(w.simd, t)
    if op.kind is Kind.NOP: return t + op.imm + (WAITCNT_AFTER_ALU if after_alu else 0)
    if op.kind is Kind.WAITCNT: return self.wait_at(w, op, t + (WAITCNT_AFTER_ALU if after_alu else 0))
    return t

  def wait_at(self, w:Wave, op:Op, t:int) -> int:
    if op.opcode is SOPKOp.S_WAITCNT_VMCNT: t = max(t, self.covered(w.vm, op.imm))
    elif op.opcode is SOPKOp.S_WAITCNT_LGKMCNT: t = max(t, self.covered([c.at for c in w.lgkm], op.imm))
    elif op.opcode is SOPPOp.S_WAITCNT:
      vmcnt, lgkmcnt = waitcnt_fields(op.imm)
      t = max(t, self.covered(w.vm, vmcnt), self.covered([c.at for c in w.lgkm], lgkmcnt))
    elif op.opcode is SOPPOp.S_WAITCNT_DEPCTR:
      if not op.imm & DEPCTR_VA_VCC: t = max(t, w.v.vcc_landed)
      if not op.imm & DEPCTR_VA_VDST: t = after_valu_results(w, t)
    return t

  @staticmethod
  def covered(pending:list[int], n:int) -> int:
    # waits for all but the n newest requests
    return sorted(pending)[len(pending) - n - 1] if len(pending) > n else 0

  @staticmethod
  def takes_port(w:Wave, op:Op, t:int) -> bool:
    # a wait with nothing outstanding takes no port
    return op.kind is not Kind.WAITCNT or any(d > t for d in (*(c.at for c in w.lgkm), *w.vm))

  @staticmethod
  def take_delay(w:Wave, op:Op):
    # ID0 holds the next op and ID1 the one INSTSKIP later
    id0, skip, id1 = delay_alu_fields(op.imm)
    w.delays = [(countdown, dep) for countdown, dep in ((0, id0), (skip, id1)) if dep]

  @staticmethod
  def branch_delay(w:Wave, taken:bool|None, pc:int, target:int, target_size:int=4) -> int:
    if not taken: return BRANCH_NOT_TAKEN
    crosses_block = target // TARGET_BLOCK != (target + target_size - 1) // TARGET_BLOCK
    near = BRANCH_NEAR + (1 if crosses_block else 0)
    if target < pc and target // CODE_LINE == pc // CODE_LINE: return near
    if pc < target <= pc + FETCH_WINDOW_LINES * CODE_LINE: return near
    delay = BRANCH_FAR
    if target % CODE_LINE >= CODE_LINE // 2: delay += FAR_UPPER_HALF
    entered_in_order = pc // CODE_LINE != w.redirect_line
    if target < pc and entered_in_order and pc % CODE_LINE < LINE_START_BYTES: delay += (LINE_START_BYTES - pc % CODE_LINE) // 4
    return delay


FETCH_MEM, FETCH_L2 = 370, 280  # fetch latency from memory and from L2
CODE_UNIT, UNITS_PER_BLOCK = 128, 2  # bytes per fetch unit and units per block
LINES_PER_BLOCK = UNITS_PER_BLOCK * CODE_UNIT // CODE_LINE
FETCH_RESUME_LOWER, FETCH_RESUME_UPPER = 4, 2  # resume gap for targets in the lower and upper half

class InstFetch:
  """Instruction fetch, prefetched a block ahead."""
  def __init__(self, latency:int):
    self.present_at = dict.fromkeys(range(UNITS_PER_BLOCK), NEVER)  # the first block is present at launch
    self.latency = latency
    self.missed: dict[int, int] = {}
    self.resumed: dict[int, int] = {}

  def fetch(self, t:int, prev_pc:int, pc:int, next_size:int|None) -> int:
    self.prefetch(prev_pc, t)
    unit = pc // CODE_UNIT
    block_start = unit - unit % UNITS_PER_BLOCK
    if unit not in self.present_at:
      self.request(range(block_start, block_start + 2 * UNITS_PER_BLOCK), t)
      self.prefetch(pc, t)
      self.missed[unit] = t
    at = self.present_at[unit]
    if unit in self.missed and at > t: at = self.waiter_resume(unit, pc, t, at)
    if next_size is None: return at
    end = (pc + next_size - 1) // CODE_UNIT
    if end != unit:
      end_block = end - end % UNITS_PER_BLOCK
      self.request(range(end_block, end_block + UNITS_PER_BLOCK), t)
      at = max(at, self.present_at[end])
    return at

  def waiter_resume(self, unit:int, pc:int, t:int, at:int) -> int:
    if unit in self.resumed:
      resume = FETCH_RESUME_UPPER if pc % CODE_UNIT >= CODE_UNIT // 2 else FETCH_RESUME_LOWER
      at = max(at, self.resumed[unit] + resume)
    self.resumed[unit] = at
    return at

  def prefetch(self, pc:int, t:int):
    # entering line 1 or 2 prefetches the next block
    line = pc // CODE_LINE
    block, line_in_block = divmod(line, LINES_PER_BLOCK)
    if line_in_block in (1, 2): self.request([UNITS_PER_BLOCK * (block + 1) + line_in_block - 1], t)

  def request(self, units, t:int):
    for u in units: self.present_at.setdefault(u, t + self.latency)

BARRIER_RELEASE = 12          # release after the last accepted arrival
BARRIER_ARRIVAL_GAP = 7       # gap between a SIMD's accepted arrivals

class Barrier:
  """Arrivals are accepted one per cycle in issue order."""
  def __init__(self):
    self.arrivals: list[tuple[int, int]] = []
    self.last: list[int|None] = [None, None]
    self.paired = [False, False]
  def issue_at(self, simd:int, t:int) -> int:
    last = self.last[simd]
    if last is None: return t
    if t <= last + 1 and not self.paired[simd]: return max(t, last + 1)
    return max(t, self.accepted(simd) + BARRIER_ARRIVAL_GAP)
  def arrive(self, simd:int, t:int):
    last = self.last[simd]
    self.paired[simd] = last is not None and t == last + 1 and not self.paired[simd]
    self.last[simd] = t
    self.arrivals.append((t, simd))
  def accepted(self, simd:int|None=None) -> int:
    done, last = NEVER, NEVER
    for t, s in sorted(self.arrivals):
      done = max(t, done + 1)
      if simd is None or s == simd: last = done
    return last
  def release(self) -> int: return self.accepted() + BARRIER_RELEASE

QUEUE_MEMORY = 64             # returned entries are kept this long

class CreditQueue:
  """Entries held from issue until their credit returns."""
  def __init__(self, depth:int):
    self.depth = depth
    self.entries: list[tuple[int, int, bool]] = []  # issue, back and trans per entry
  def add(self, t:int, back:int, trans:bool=False):
    self.entries = [e for e in self.entries if e[1] > t - QUEUE_MEMORY] + [(t, back, trans)]
  def out(self, x:int) -> int: return sum(at < x < back for at, back, _ in self.entries)
  def free_at(self, t:int, need:int=1, trans_late:int=0) -> int:
    out = [x for _, back, trans in self.entries if (x := back + (trans_late if trans else 0)) > t]
    if (over := len(out) - (self.depth - need)) <= 0: return t
    return max(t, sorted(out)[over - 1])
  def free_at_trans(self, t:int, need:int, trans_late:int) -> int:
    es = self.entries
    late = [trans_late if tr and (i + 1 == len(es) or es[i + 1][2]) else 1 for i, (_, _, tr) in enumerate(es)]
    out = sorted(x for x in (b + l for (_, b, _), l in zip(es, late)) if x > t)
    over = len(out) - (self.depth - need)
    return t if over <= 0 else max(t, out[over - 1])
  def free_cycles_after(self, t:int, n:int) -> int:
    # the end of n cycles after t with a free entry
    live = [(at, back) for at, back, _ in self.entries if back > t + 1]
    while n:
      t += 1
      if sum(at < t < back for at, back in live) < self.depth: n -= 1
    return t

SALU_QUEUE = 7                # SALU queue entries per SIMD
SALU_LAT, SALU_EXEC = 1, 2    # dependent SALU issue gap and exec after issue
SALU_REPORT = 2               # ALUEXEC after exec
SALU_MUL_EXTRA = 1            # extra delay of a multiply result to the VALUs
SGPR_CACHE_SLOTS = 8          # SGPR pair cache slots, direct mapped
SALU_COLD = 2                 # extra delay of a cold pair read
SALU_FILE_READ_AGE = 2        # a source this old reads the register file
SALU_CREDIT = 3               # queue entry return after exec
SALU_HELD_CREDIT = 5          # the same when a VALU file read delayed the SALU
SCC_AFTER_SALU_EXEC = 5       # SCC or EXEC branch after the setting SALU executes
# s_getreg gaps after s_getreg, SALU exec and VALU result
GETREG_GAP, GETREG_AFTER_SALU_EXEC, GETREG_AFTER_RESULT = 17, 6, 5

class WarmPairs:
  """A SIMD's SALU read cache of SGPR pairs."""
  def __init__(self):
    self.slots: dict[int, tuple[Wave, int]] = {}
    self.stale: set[tuple[Wave, int]] = set()
  def all_warm(self, w:Wave, regs:Iterable[int]) -> bool:
    return all(self.slots.get(sgpr_pair(r) % SGPR_CACHE_SLOTS) == (w, sgpr_pair(r)) and (w, r) not in self.stale for r in regs)
  def wrote(self, w:Wave, regs:Iterable[int]):
    for r in regs: self.stale.add((w, r))
  def touch(self, w:Wave, regs:Iterable[int]):
    for p in sorted({sgpr_pair(r) for r in regs}):
      self.slots[p % SGPR_CACHE_SLOTS] = (w, p)
      self.stale -= {(w, r) for r in pair_regs(p)}

@dataclass(eq=False)
class QueuedSalu:
  """An issued SALU and its exec cycle."""
  wave: Wave
  issue: Issue
  op: Op
  exec: int
  cold: bool
  back: int

class ScalarUnit:
  """A SIMD's SALU side."""
  def __init__(self):
    self.queued: list[QueuedSalu] = []
    self.last_exec = NEVER
    self.warm = WarmPairs()
    self.file_reads: set[int] = set()  # cycles a VALU reads the register file

  def issue_at(self, w:Wave, op:Op, t:int) -> int:
    t = max(scalar_sources_ready(w, op, t), w.v.salu_hold)
    t = max(self.entry_at(t), w.v.carry_hold)
    if VCC in op.writes: t = max(t, w.v.vcc_landed)
    if op.getreg:
      if w.s.last_getreg_cycles and op.getreg_reads_cycles: t = max(t, w.s.last_salu_exec + GETREG_AFTER_SALU_EXEC)
      else: t = max(t, w.s.last_getreg + GETREG_GAP)
      t = max(t, w.v.last_result + GETREG_AFTER_RESULT)
    return t

  def entry_at(self, t:int, own:Wave|None=None) -> int:
    backs = sorted(q.back for q in self.queued if q.back > t and (own is None or q.wave is own))
    return t if len(backs) < SALU_QUEUE else backs[-SALU_QUEUE]

  def exec_at(self, w:Wave, op:Op, t:int) -> tuple[int, list[int], bool, bool]:
    file_regs = [r for r in op.sgpr_srcs if w.s.salu_exec_of(r, NEVER) <= t - SALU_FILE_READ_AGE]
    cold = bool(file_regs) and not self.warm.all_warm(w, file_regs)
    x = t + SALU_EXEC + (SALU_COLD if cold else 0)
    x = free = max([x, self.last_exec + 1, *(q.exec + SALU_EXEC for r in op.srcs if (q := w.s.writer.get(r)) is not None)])
    while cold and x in self.file_reads: x += 1
    return x, file_regs, cold, x != free

  def book(self, w:Wave, op:Op, issue:Issue):
    t = issue.at
    x, file_regs, cold, held = self.exec_at(w, op, t)
    back = x + (SALU_HELD_CREDIT if held else SALU_CREDIT)
    self.last_exec = x
    entry = QueuedSalu(w, issue, op, x, cold, back)
    self.queued = [q for q in self.queued if q.back > t] + [entry]
    self.warm.touch(w, file_regs)
    w.s.last_salu, w.s.last_entry = t, entry
    issue.salu_exec = x + SALU_REPORT
    for f in {SCC, EXEC} & op.writes: w.s.flag_writer[f] = entry
    for r in op.writes:
      w.s.salu_issue_of[r] = t
      w.s.writer[r] = entry
      w.scalar_ready[r] = t + SALU_LAT
    w.v.salu_wrote(op, t, len(w.issued) - 1)
    self.warm.wrote(w, op.sgpr_dsts)
    if op.getreg: w.s.last_getreg, w.s.last_getreg_cycles = t, op.getreg_reads_cycles
    if EXEC in op.writes: w.v.valus_since_exec_write = 0

  def valu_file_read(self, at:int):
    # a cold SALU skips cycles a VALU reads the file
    self.file_reads.add(at)
    prev = NEVER
    for q in sorted((q for q in self.queued if q.exec >= at), key=lambda q: q.exec):
      x = max(q.exec, prev + 1)
      while q.cold and x in self.file_reads: x += 1
      if x != q.exec: self.hold(q, x)
      prev = x
    self.last_exec = max(self.last_exec, prev)

  def hold(self, q:QueuedSalu, x:int): q.issue.salu_exec, q.exec, q.back = x + SALU_REPORT, x, x + SALU_HELD_CREDIT

VALU_QUEUE, VALU_CREDIT = 13, 4  # queue entries per SIMD and credit return after exec
VALU_FILE_READ = 2            # VALU SGPR file read after issue
# TRANS issue cadence, pause and free entries needed
TRANS_CADENCE, TRANS_PAUSE, TRANS_FREE_ENTRIES = 4, 4, 3
TRANS_SLOTS, TRANS_SLOT_HOLD = 10, 7  # TRANS slots and how long each is held past ALUEXEC
TRANS_WAITED_HOLD = 3         # slot hold of a TRANS a VALU waited on
F64_OTHER = 4                 # other VALUs execute this long after an f64 ALUEXEC
# DPP extra exec, row DPP hold and extra latency
DPP_QUAD_EXEC, DPP_ROW_EXEC, DPP_ROW_HOLD, DPP_RESULT = 1, 2, 2, 1
# scalar result landing after issue by kind
SGPR_LAND, VCC_LAND, CMP_TO_SALU, CARRY_READ_LAND = 18, 17, 16, 15
VALU_SCALAR_LAND = 9          # scalar results are visible this long after exec
VCC_INFLIGHT = 7              # VCC writes in flight per wave
# SALU holds after a VOP3 without src2 and a VCC access
VOP3_SALU_HOLD, VOP3_F64_SALU_HOLD, VCC_SCALAR_HOLD = 5, 1, 9
# SALU holds after a VALU reads a lane mask
MASK_FWD_HOLD, MASK_RF_HOLD, MASK_FWD_WINDOW = 5, 7, 13

# SGPR write queue thresholds and late landing delay
SGPR_QUEUE_FAST, SGPR_QUEUE_LATE, SGPR_QUEUE_ISSUE = 8, 14, 11
CARRY_EXEC_SLOTS, CARRY_EXEC_HOLD = 8, 13

@dataclass(frozen=True)
class ValuTiming:
  latency: int                # result after exec
  passes: int                 # cycles in the exec pipe
  report: int                 # ALUEXEC after exec
VALU_TIMING = {ValuClass.NORMAL: ValuTiming(5, 1, 0), ValuClass.QUARTER: ValuTiming(8, 4, 3), ValuClass.B64: ValuTiming(6, 2, 1),
               ValuClass.F64: ValuTiming(38, 32, 29)}
TRANS_TIMING = ValuTiming(10, 1, 0)
def valu_timing(op:Op) -> ValuTiming: return TRANS_TIMING if op.cls is None else VALU_TIMING[op.cls]

class CarryExecSlots:
  """Exec slots for VALUs that queue an SGPR write."""
  def __init__(self): self.takes: list[tuple[int, Wave]] = []
  def free_at(self, w:Wave, x:int) -> int:
    if len(self.takes) < CARRY_EXEC_SLOTS: return x
    oldest = len(self.takes) - CARRY_EXEC_SLOTS
    held = sum(wave is w for _, wave in self.takes[oldest:])
    return max(x, self.takes[oldest][0] + CARRY_EXEC_HOLD + (1 if held < 2 else 0))
  def take(self, w:Wave, x:int): self.takes = [*self.takes, (x, w)][-2 * CARRY_EXEC_SLOTS:]

@dataclass(eq=False)
class SgprWrite:
  lands: int
  claimed: bool = False

class SgprWriteQueue:
  """A SIMD's unlanded VALU SGPR writes."""
  def __init__(self): self.writes: list[SgprWrite] = []
  @staticmethod
  def takes(op:Op) -> bool: return op.kind is Kind.VALU and (op.writes_sgpr or op.carry)
  def free_at(self, t:int, extra:int=0) -> int:
    pending = sorted(x.lands for x in self.writes if x.lands > t)
    if len(pending) + extra < SGPR_QUEUE_ISSUE: return t
    return max(t, pending[-(SGPR_QUEUE_ISSUE - extra)])
  def enqueue(self, t:int, lands:int) -> tuple[int, bool]:
    self.writes = [x for x in self.writes if x.lands > t]
    unclaimed = [x for x in self.writes if not x.claimed]
    late = len(self.writes) >= SGPR_QUEUE_FAST and bool(unclaimed)
    if late:
      first = min(unclaimed, key=lambda x: x.lands)
      first.claimed = True
      lands = max(lands, first.lands + SGPR_QUEUE_LATE)
    self.writes.append(SgprWrite(lands))
    return lands, late

class TransSlots:
  def __init__(self):
    self.reports: list[int] = []
    self.results: list[tuple[Wave, int, int]] = []
    self.waits: dict[tuple[Wave, int, int], int] = {}
  def free_at(self, t:int) -> int:
    waited = {at for _, _, at in self.waits}
    releases = [at + (TRANS_WAITED_HOLD if at in waited else TRANS_SLOT_HOLD + 1) for at in self.reports] + list(self.waits.values())
    releases = sorted(at for at in releases if at > t)
    return releases[-TRANS_SLOTS - 1] if len(releases) > TRANS_SLOTS else t
  def track(self, w:Wave, op:Op, t:int, x:int, report:int):
    if op.trans: self.reports = [at for at in self.reports if at + TRANS_SLOT_HOLD >= t] + [report]
    self.waits = {k: back for k, back in self.waits.items() if back > t}
    if not op.trans:
      for r in op.vsrc:
        xt = next((at for wave, reg, at in self.results if wave is w and reg == r), None)
        if xt is None or xt + TRANS_TIMING.latency <= t: continue
        self.waits[(w, r, xt)] = max(self.waits.get((w, r, xt), NEVER), x + VALU_CREDIT)
    self.results = [(wave, reg, at) for wave, reg, at in self.results if wave is not w or reg not in op.vdst]
    if op.trans: self.results += [(w, reg, x) for reg in sorted(op.vdst)]

BANK_RD_QUEUE = 10            # queued half-cycle reads before VALU issue waits
OPC_PER_BANK = 4              # operand cache entries per VGPR bank
OPE_RELEASE = 5               # operands leave their entries this long before exec
# exec after issue by the slowest operand path
PATH_IMM, PATH_SGPR, PATH_FORWARD, PATH_REGFILE, PATH_COLD = 6, 7, 7, 8, 9
FORWARD_WINDOW = 5
SGPR_HELD, SGPR_FWD_WINDOW = 6, 3  # latched SGPR path and the SALU forward window

class VgprBanks:
  """VGPR bank reads counted in half cycles."""
  def __init__(self): self.queued_until = [NEVER] * VGPR_BANKS
  def slot_at(self, b:int) -> int: return (self.queued_until[b] - BANK_RD_QUEUE + 2) // 2
  def read_slot_at(self, t:int, banks:set[int]) -> int: return max([t, *(self.slot_at(b) for b in banks)])
  def queue(self, t:int, vgprs:list[int]):
    for b in {bank(r) for r in vgprs}:
      reads = sum(bank(r) == b for r in vgprs)
      self.queued_until[b] = max(self.queued_until[b], 2 * t) + reads

class OperandCache:
  """A cached source reads as if forwarded."""
  def __init__(self): self.banks: list[list[tuple[Wave, int]]] = [[] for _ in range(VGPR_BANKS)]
  def holds(self, w:Wave, r:int) -> bool: return (w, r) in self.banks[bank(r)]
  def insert(self, w:Wave, vgprs):
    for r in set(vgprs):
      entries = self.banks[bank(r)]
      if (w, r) in entries: entries.remove((w, r))
      entries.append((w, r))
      del entries[:-OPC_PER_BANK]
  def drop_wave(self, w:Wave): self.banks = [[(ew, r) for ew, r in entries if ew is not w] for entries in self.banks]
  def drop(self, w:Wave, vgprs:set): self.banks = [[(ew, r) for ew, r in entries if ew is not w or r not in vgprs] for entries in self.banks]

class SgprLatch:
  """A VALU SGPR file read latches the aligned pair."""
  def __init__(self):
    self.wave: Wave|None = None
    self.regs: set[int] = set()
  def file_read(self, w:Wave, t:int, r:int) -> bool:
    return t - w.s.salu_issue_of.get(r, NEVER) > SGPR_FWD_WINDOW and not (self.wave is w and r in self.regs)
  def read(self, w:Wave, t:int, regs:tuple[int, ...]) -> list[int]:
    return [self.read_path(w, t, r) for r in regs]
  def read_path(self, w:Wave, t:int, r:int) -> int:
    mine = self.regs if self.wave is w else set()
    self.wave = w
    if t - w.s.salu_issue_of.get(r, NEVER) <= SGPR_FWD_WINDOW:
      if r not in mine: self.regs = {r}
      return SGPR_HELD
    if r in mine: return SGPR_HELD
    self.regs = pair_regs(sgpr_pair(r))
    return PATH_SGPR

@dataclass(frozen=True)
class PrevValu:
  """The SIMD's previous VALU or TRANS."""
  at: int = NEVER
  wave: Wave|None = None
  trans: bool = False
  exec: int = 0
  queued_write: bool = True

@dataclass(eq=False)
class OperandEntry:
  wave: Wave
  reg: int
  free: int

def forwarded(w:Wave, r:int, t:int) -> bool: return w.vgpr_ready.get(r, NEVER) >= t + FORWARD_WINDOW  # the result is still in flight

def regfile_reads(w:Wave, op:Op, t:int) -> list[int]: return [r for r in op.vsrc if not forwarded(w, r, t)]

def other_wave_started(w:Wave, t:int, prev:PrevValu) -> bool:
  return prev.wave is not None and prev.wave is not w and prev.at == t - 1 and prev.wave.v.first_valu == prev.at

def vgpr_path(w:Wave, r:int, t:int, cached:set) -> int:
  if r not in w.vgpr_ready: return PATH_REGFILE
  if r in cached or forwarded(w, r, t): return PATH_FORWARD
  return PATH_REGFILE

def late_read(op:Op, path:int, starting:bool) -> int:
  # a file read is a cycle late while a wave starts
  return 1 if path == PATH_REGFILE and (op.readfirstlane or (bool(op.vsrc) and starting and not op.carry)) else 0

def bank_extra(w:Wave, srcs:tuple[int, ...], unread:set[int]) -> int:
  # sources sharing a bank add a cycle each
  rf = {r for r in srcs if r in w.vgpr_ready and r not in unread}
  return max(sum(bank(r) == b for r in rf) for b in range(VGPR_BANKS)) - 1 if rf else 0

def cold_path(w:Wave, op:Op, t:int, path:int, prev:Wave|None, after_start:bool) -> tuple[int, list[int]]:
  # the SIMD's first VALU without VGPR reads does not forward
  cold = [w.vgpr_ready[r] for r in op.vsrc if r in w.v.cold_results and forwarded(w, r, t)]
  if cold:
    window_end = t + PATH_REGFILE - (1 if after_start else 0)
    handoff = prev is not None and prev is not w and max(cold) + 1 >= window_end
    path = max(path, PATH_COLD + (1 if handoff else 0))
  return path, [c + 1 for c in cold]

class OperandPath:
  """A VALU's operand reads."""
  def __init__(self, port_reads:list[tuple[int, int]]):
    self.banks = VgprBanks()
    self.cache = OperandCache()
    self.latch = SgprLatch()
    self.last_exec_at = NEVER
    self.last_exec_wave: Wave|None = None
    self.port_reads = port_reads
    self.file_reads: list[list[int]] = [[] for _ in range(VGPR_BANKS)]
    self.entries: list[list[OperandEntry]] = [[] for _ in range(VGPR_BANKS)]

  def read_slot_at(self, w:Wave, op:Op, t:int) -> int: return self.banks.read_slot_at(t, {bank(r) for r in regfile_reads(w, op, t)})
  def drop_wave(self, w:Wave): self.cache.drop_wave(w)
  def executed(self, w:Wave, x:int):
    if x >= self.last_exec_at:
      self.last_exec_at = x
      self.last_exec_wave = w

  def read(self, w:Wave, op:Op, t:int, prev_valu:PrevValu) -> tuple[int, list[tuple[int, int]]]:
    if op.readfirstlane: self.cache.drop_wave(w)
    self.cache.drop(w, w.v.evicted)
    w.v.evicted = set()
    first_valu = t if w.v.first_valu == NEVER else w.v.first_valu
    cached = self.cached_sources(w, op.vsrc) - op.acc_vgprs  # an accumulator reads the register file
    latched = w.v.latched_vgprs if self.last_exec_wave is w else set()
    no_read = cached | latched | {r for r in op.acc_vgprs if forwarded(w, r, t)}
    path, cold = self.path_latency(w, op, t, prev_valu, first_valu, cached, no_read)
    regfile = regfile_reads(w, op, t)
    entry_at, cold_read, shared, pins = self.take_entries(w, op, t)
    slot = self.book_file_reads(w, op, t, entry_at, [r for r in regfile if r not in no_read and r not in shared], no_read)
    results = [*(w.vgpr_ready.get(r, 0) for r in op.vsrc), *(w.s.valu_read_at(r) for r in op.srcs)]
    w.v.first_valu = first_valu
    w.v.latched_vgprs = set(op.vsrc) if op.acc_vgprs else set(op.vsrc) - op.vdst  # a VALU's own destination leaves the latch
    self.banks.queue(t, regfile)
    self.close_cold_window(w, op)
    if not op.readfirstlane: self.cache.insert(w, op.vsrc)  # a lane read is not cached
    return max([slot + path, cold_read, *results, *cold]), pins

  def pin(self, w:Wave, t:int, x:int, pins:list[tuple[int, int]]):
    # a wave's VALUs share a register's entry
    for r, later in pins:
      entries = self.entries[bank(r)] = [e for e in self.entries[bank(r)] if e.free > t]
      e = next((e for e in entries if e.wave is w and e.reg == r), None)
      if e is None: entries.append(OperandEntry(w, r, x - OPE_RELEASE + later))
      else: e.free = max(e.free, x - OPE_RELEASE + later)

  def path_latency(self, w:Wave, op:Op, t:int, prev_valu:PrevValu, first_valu:int, cached:set[int], no_read:set[int]) -> tuple[int, list[int]]:
    path = max([PATH_IMM, *self.latch.read(w, t, op.sgpr_srcs), *(vgpr_path(w, r, t, cached) for r in op.vsrc)])
    after_start = other_wave_started(w, t, prev_valu)
    path += late_read(op, path, t - first_valu <= 1 or after_start)
    path += bank_extra(w, op.vsrc, no_read)
    # two cached sources in one bank cost a cycle
    cached_per_bank = [sum(bank(r) == b for r in set(op.vsrc) if r in cached) for b in range(VGPR_BANKS)]
    if max(cached_per_bank) >= 2: path += 1
    return cold_path(w, op, t, path, prev_valu.wave, after_start)

  def take_entries(self, w:Wave, op:Op, t:int) -> tuple[list[int], int, set[int], list[tuple[int, int]]]:
    entry_at, cold_read, shared, pins = [t] * VGPR_BANKS, 0, set(), []
    for b in range(VGPR_BANKS):
      srcs = [r for r in sorted(set(op.vsrc)) if bank(r) == b]
      if not srcs: continue
      fwd = {r for r in srcs if forwarded(w, r, t)}
      for at in sorted({t} | {e.free for e in self.entries[b] if e.free > t}):
        held = [e for e in self.entries[b] if e.free > at]
        own = {e.reg for e in held if e.wave is w}
        if len(held) + sum(r not in own for r in srcs) <= OPC_PER_BANK:
          entry_at[b] = at
          shared |= own & set(srcs)
          break
      if entry_at[b] > t and not fwd: cold_read = max(cold_read, entry_at[b] + PATH_COLD)
      pins += [(r, int(bool(fwd) and r not in fwd and r in op.vdst)) for r in srcs]
    return entry_at, cold_read, shared, pins

  def book_file_reads(self, w:Wave, op:Op, t:int, entry_at:list[int], file:list[int], no_read:set[int]) -> int:
    # one file read per bank per cycle shared with LDS
    slot = max([t, *entry_at])
    for b in sorted({bank(r) for r in file}):
      # a file read behind a forwarded source waits a cycle
      behind = any(bank(r) == b and r not in no_read and forwarded(w, r, t) for r in op.vsrc)
      reads = sum(bank(r) == b for r in file)
      natural = t + behind + reads - 1
      s = last = entry_at[b] + behind
      for _ in range(reads):
        while s in self.file_reads[b] or (s, b) in self.port_reads: s += 1
        self.file_reads[b].append(s)
        last, s = s, s + 1
      slot = max(slot, t + last - natural)
      self.file_reads[b] = [x for x in self.file_reads[b] if x >= t]
    return slot

  def cached_sources(self, w:Wave, vsrc:tuple[int, ...]) -> set[int]:
    # several sources hit only all together
    held = [r in w.v.vgprs_written and self.cache.holds(w, r) for r in vsrc]
    if len(set(vsrc)) == 1: return {r for r, h in zip(vsrc, held) if h}
    if all(held): return set(vsrc)
    if set(vsrc) <= w.v.latched_vgprs and self.last_exec_wave is w: return set(vsrc)
    return set()

  def close_cold_window(self, w:Wave, op:Op):
    w.v.cold_results -= set(op.vsrc) | op.writes
    if self.last_exec_wave is None and not op.vsrc: w.v.cold_results = set(op.vdst)  # the SIMD's first VALU without VGPR sources

class VectorUnit:
  """A SIMD's VALU and TRANS side."""
  def __init__(self, salu:ScalarUnit, lds_reads:list[tuple[int, int]]):
    self.salu = salu
    self.queue = CreditQueue(VALU_QUEUE)
    self.sgpr_writes = SgprWriteQueue()
    self.carry_slots = CarryExecSlots()
    self.operands = OperandPath(lds_reads)
    self.valu_pipe_free = 0
    self.trans_pipe_free = 0
    self.after_f64 = 0
    self.multipass_hold = 0             # a multi-pass VALU holds every wave's next VALU
    self.last_trans_issue = NEVER
    self.last_trans_wave: Wave|None = None
    self.last_trans_exec = NEVER
    self.trans_slots = TransSlots()
    self.run_claim: Wave|None = None
    self.prev = PrevValu()

  def issue_at(self, w:Wave, op:Op, t:int) -> int:
    t, capped = self.stages_at(w, op, t)
    if t == OPEN: return OPEN
    # right after a TRANS the TRANS credits come late
    if op.trans and self.prev.trans:
      late = TRANS_CADENCE - (1 if self.other_trans_filled(w) else 0)
      return self.queue.free_at_trans(t, TRANS_FREE_ENTRIES, late)
    if capped: return self.queue.free_at(t, TRANS_FREE_ENTRIES - 1, trans_late=TRANS_CADENCE - 1)
    return self.queue.free_at(t)

  def stages_at(self, w:Wave, op:Op, t:int) -> tuple[int, bool]:
    t = self.before_trans_at(w, op, t)
    return (OPEN, False) if t == OPEN else self.trans_at(w, op, t, valu_timing(op))

  def before_trans_at(self, w:Wave, op:Op, t:int) -> int:
    if w.ds_unread: return OPEN
    t = max(t, w.valu_hold, w.s.valu_read_at(EXEC), self.multipass_hold)
    t = self.scalar_write_at(w, op, t)
    t = self.operands.read_slot_at(w, op, t)
    # a lane read writing an SGPR waits for its sources
    if op.reads_lane and op.writes_sgpr: t = max([t, *(w.v.vgpr_exec.get(r, 0) for r in op.vsrc)])
    return t

  def claim_run(self, w:Wave, op:Op, t:int):
    # the oldest capped wave claims the next TRANS run
    if not (op.trans and self.opens_run(w)) or self.claimed_by_older(w): return
    if self.stages_at(w, op, t)[1]: self.run_claim = w

  def claimed_by_older(self, w:Wave) -> bool: return self.run_claim is not None and self.run_claim.slot < w.slot

  def other_trans_filled(self, w:Wave) -> bool:
    return self.last_trans_wave is not w and self.queue.out(self.last_trans_issue + 1) >= self.queue.depth

  def scalar_write_at(self, w:Wave, op:Op, t:int) -> int:
    # a scalar write waits for the latest SALU result
    if any(not is_vgpr(r) and r not in (EXEC, EXEC_HI) for r in op.writes): t = max(t, w.s.visible_at)
    if SgprWriteQueue.takes(op): t = self.sgpr_writes.free_at(t)
    if not self.prev.queued_write and self.prev.exec > t:
      t = max(t, min(self.sgpr_writes.free_at(t, extra=1), self.prev.exec))
    if VCC in op.writes and len(pending_vcc := sorted(x for x in w.v.vcc_writes if x > t)) >= VCC_INFLIGHT:
      t = max(t, pending_vcc[-VCC_INFLIGHT])
    return t

  def trans_at(self, w:Wave, op:Op, t:int, timing:ValuTiming) -> tuple[int, bool]:
    # multi-pass VALUs keep the TRANS cadence
    if op.trans or timing.passes > 1: t = max(t, self.last_trans_issue + TRANS_CADENCE)
    if op.trans and self.last_trans_issue != NEVER:
      pause = TRANS_PAUSE - 1 if self.other_trans_filled(w) else TRANS_PAUSE
      t = max(t, self.queue.free_cycles_after(self.last_trans_issue, pause))
    if op.trans and self.opens_run(w) and self.claimed_by_older(w): return OPEN, False
    if op.trans and (release := self.trans_slots.free_at(t)) > t: return release, release > max(t, self.prev.at + 1)
    return t, False

  @staticmethod
  def opens_run(w:Wave) -> bool:
    return not w.v.trans_issues or (bool(w.v.valu_issues) and w.v.valu_issues[-1].at > w.v.trans_issues[-1])

  def book(self, w:Wave, op:Op, issue:Issue):
    t, timing = issue.at, valu_timing(op)
    if any(self.operands.latch.file_read(w, t, r) for r in op.sgpr_srcs): self.salu.valu_file_read(t + VALU_FILE_READ)
    x = self.execute(w, op, t, timing)
    issue.alu_exec = x + timing.report
    self.trans_slots.track(w, op, t, x, issue.alu_exec)
    if op.trans and self.run_claim is w: self.run_claim = None
    w.v.hold_salu(self.queue.free_at(t))  # counts this VALU's own entry
    self.results(w, op, t, x, timing)
    self.prev = PrevValu(t, w, op.trans, x, SgprWriteQueue.takes(op))

  def execute(self, w:Wave, op:Op, t:int, timing:ValuTiming) -> int:
    ready, pins = self.operand_ready(w, op, t)
    x = self.pipe_slot(w, op, t, ready)
    self.commit_pipes(w, op, t, x, timing, pins)
    return x

  def operand_ready(self, w:Wave, op:Op, t:int) -> tuple[int, list[tuple[int, int]]]:
    if w.v.valus_since_exec_write == 0: self.operands.drop_wave(w)
    ready, pins = self.operands.read(w, op, t, self.prev)
    if w.v.valus_since_exec_write < EXEC_FRESH_VALUS:
      w.v.valus_since_exec_write += 1
      if op.vsrc: ready = max(ready, t + EXEC_FRESH_EXEC)
    w.v.vgprs_written |= op.vdst
    return ready, pins

  def pipe_slot(self, w:Wave, op:Op, t:int, ready:int) -> int:
    # VALU and TRANS execute in issue order
    if op.trans: order = max(self.trans_pipe_free, self.valu_pipe_free)
    else: order = max(self.valu_pipe_free, self.last_trans_exec + 1)
    if op.cls is not ValuClass.F64: order = max(order, self.after_f64)
    if op.dpp is None: x = max(ready, order)
    else:
      x = max(ready, order - 1) + (DPP_ROW_EXEC if op.row_dpp else DPP_QUAD_EXEC)
      if op.row_dpp: w.hold_valu(t + DPP_ROW_HOLD)
    if SgprWriteQueue.takes(op):
      x = self.carry_slots.free_at(w, x)
      self.carry_slots.take(w, x)
    return x

  def commit_pipes(self, w:Wave, op:Op, t:int, x:int, timing:ValuTiming, pins:list[tuple[int, int]]):
    self.operands.pin(w, t, x, pins)
    self.operands.executed(w, x)
    self.queue.add(t, x + VALU_CREDIT, op.trans)
    if op.trans:
      self.trans_pipe_free = x + max(timing.passes, TRANS_CADENCE)
      self.last_trans_issue, self.last_trans_wave = t, w
      self.last_trans_exec = x
      w.v.trans_issues.append(t)
    else:
      self.valu_pipe_free = x + timing.passes
      if op.cls is ValuClass.F64: self.after_f64 = x + timing.report + F64_OTHER
      if timing.passes > 1: self.multipass_hold = t + timing.passes
      w.v.valu_issues.append(ValuIssue(t, timing.passes))

  def results(self, w:Wave, op:Op, t:int, x:int, timing:ValuTiming):
    self.record_bank_write(w, op, x + timing.latency)
    # mask reads must precede this VALU's mask writes
    self.salu_read_holds(w, op, t, x)
    self.record_mask_writes(w, op, t)
    if VCC in op.srcs and op.carry_in: w.v.carry_hold = x + VCC_SCALAR_HOLD
    if VCC in op.writes:
      w.v.vcc_writes = [at for at in w.v.vcc_writes if at > t] + [x + VALU_SCALAR_LAND]
    lands, late = self.queue_sgpr_write(op, t, x)
    ready = x + timing.latency + (DPP_RESULT if op.dpp is not None else 0)
    for r in op.vdst:
      w.vgpr_ready[r] = ready
      w.v.vgpr_exec[r] = x
    for r in op.writes - op.vdst: self.scalar_result(w, op, r, t, x, lands)
    self.hold_salus(w, op, t, x, lands, late)

  def queue_sgpr_write(self, op:Op, t:int, x:int) -> tuple[int|None, bool]:
    if not SgprWriteQueue.takes(op): return None, False
    if op.carry and op.writes_sgpr: due = x + VALU_SCALAR_LAND
    elif op.writes_sgpr and not op.compare: due = t + SGPR_LAND
    elif VCC in op.writes or op.compare: due = t + VCC_LAND
    else: due = t + CARRY_READ_LAND
    return self.sgpr_writes.enqueue(t, due)

  @staticmethod
  def scalar_result(w:Wave, op:Op, r:int, t:int, x:int, lands:int|None):
    w.s.overwritten(r)
    if r in (EXEC, EXEC_HI):
      w.scalar_ready[r] = x + VALU_SCALAR_LAND
      return
    if lands is None: lands = t + (VCC_LAND if r in (VCC, VCC_HI, NULL) else SGPR_LAND)
    w.scalar_ready[r] = max(lands - (VCC_LAND - CMP_TO_SALU), x + VALU_SCALAR_LAND) if op.compare else lands
    w.v.sgpr_landed = max(w.v.sgpr_landed, lands)

  @staticmethod
  def hold_salus(w:Wave, op:Op, t:int, x:int, lands:int|None, late:bool):
    if op.vop3_no_src2: w.v.hold_salu(t + VOP3_SALU_HOLD + (VOP3_F64_SALU_HOLD if op.cls is ValuClass.F64 else 0))
    if op.writes_sgpr: w.v.hold_salu(max(t + (CMP_TO_SALU if op.compare else SGPR_LAND), x + VALU_SCALAR_LAND))
    if late and lands is not None and (op.writes_sgpr or VCC not in op.writes): w.v.hold_salu(lands + 1)

  @staticmethod
  def record_bank_write(w:Wave, op:Op, at:int):
    # VALU and TRANS writes to one bank go a cycle apart
    last = w.v.trans_write if op.trans else w.v.valu_write
    if at < last.at: return
    banks = frozenset(bank(r) for r in op.vdst)
    if at == last.at: banks |= last.banks
    if op.trans: w.v.trans_write = BankWrite(at, banks)
    else: w.v.valu_write = BankWrite(at, banks)

  @staticmethod
  def salu_read_holds(w:Wave, op:Op, t:int, x:int):
    masks = [] if op.carry else [r for r in op.srcs if r in w.v.mask_writes]
    for r in masks:
      m = w.v.mask_writes[r]
      forwarded_mask = m.by_valu and t - m.at <= MASK_FWD_WINDOW
      hold = MASK_FWD_HOLD if forwarded_mask else MASK_RF_HOLD
      if not m.by_valu and m.index == len(w.issued) - 2: hold -= 1
      landed = 0 if r == VCC else m.at + VCC_LAND if m.by_valu else w.scalar_ready.get(r, 0)
      w.v.hold_salu(max(t + hold, landed))
    if any(is_sgpr(r) and r not in masks for r in op.srcs): w.v.hold_salu(min(x, t + PATH_SGPR))

  @staticmethod
  def record_mask_writes(w:Wave, op:Op, t:int):
    for r in op.writes:
      if r == VCC or (is_sgpr(r) and op.compare): w.v.mask_writes[r] = MaskWrite(True, t, len(w.issued) - 1)
      elif is_sgpr(r): w.v.mask_writes.pop(r, None)

SMEM_HIT = 29                 # cache hit latency
SMEM_REPORT = 4               # ALUEXEC after issue
KERNARG_NEXT = 85             # latency of the line after the kernarg line
SMEM_MISS = 750               # cache miss latency
FILL_BURST = 2                # each SIMD's first misses of a line fill return back to back
FILL_SIMD1_LAG, FILL_SIMD1_LAG_PAIR = 2, 1  # SIMD1's fill return lag and the same with two waves
SMEM_LINE = 64                # cache line bytes

@dataclass
class LineFill:
  first: int
  returned: list[int] = field(default_factory=lambda: [0, 0])

class ScalarCache:
  def __init__(self, waves:int):
    self.waves = waves
    self.fills: dict[object, LineFill] = {}
    self.missed: set[Wave] = set()

  def issue_at(self, w:Wave, op:Op, t:int) -> int:
    t = max(scalar_sources_ready(w, op, t), w.v.carry_hold, w.s.visible_at)
    if op.writes_sgpr: t = max(t, w.v.sgpr_landed)
    return t

  def book(self, w:Wave, op:Op, issue:Issue):
    t, first = issue.at, w.last_smem == NEVER  # a wave's first scalar load waits for the kernarg fill
    w.last_smem = t
    sbase = op.reads.get('sbase', frozenset())
    # only kernarg pointer loads hit the kernarg lines
    line = op.offset // SMEM_LINE if sbase and sbase <= w.kernarg_regs else None
    done = self.load(w.simd, t, line, first, w in self.missed, (sbase, op.offset))
    issue.salu_exec = t + SMEM_REPORT
    if line is None: self.missed.add(w)
    w.lgkm.append(Pending(done))
    for r in op.writes:
      w.scalar_ready[r] = done
      w.s.overwritten(r)

  def load(self, simd:int, t:int, line:int|None, first:bool, missed:bool, key) -> int:
    if line == 0 and first: return self.fill_done('kernarg', simd, t)
    if line == 0: return t + SMEM_HIT
    if line == 1: return t + KERNARG_NEXT
    if missed: return t + SMEM_HIT
    return self.fill_done(key, simd, t)

  def fill_done(self, key, simd:int, t:int) -> int:
    f = self.fills.setdefault(key, LineFill(t + SMEM_MISS))
    rank = f.returned[simd]
    f.returned[simd] += 1
    order = rank if rank < FILL_BURST else 2 * rank - simd
    return max(f.first + order + simd * (FILL_SIMD1_LAG if self.waves > 2 else FILL_SIMD1_LAG_PAIR), t + SMEM_HIT)

VMEM_LAT = 800
VMEM_AFTER_SMEM = 9           # VMEM issue after the wave's last SMEM
VMEM_WINDOW = 9               # issue window entries per SIMD
VMEM_REACH = 3                # a request reaches the pipe after issue
# clauses per SIMD turn and window entries freed together
VMEM_TURN, VMEM_TURN_SINGLE, VMEM_FREE_GROUP = 2, 3, 2
VMEM_VALU_AFTER = VALU_AFTER_VGPR_READ + 1 - VMEM_REACH  # next VALU after the pipe reads the address

@dataclass(frozen=True)
class VmemReq:
  cycles: int                 # address plus store-data VGPRs
  first: bool
  more: bool
  wave: Wave
  addr_vgprs: int
  issue: Issue
  @property
  def arrive(self) -> int: return self.issue.at + VMEM_REACH

class VmemPipe:
  """The global memory pipe both SIMDs share."""
  def __init__(self, lds_port:InputPort):
    self.lds_port = lds_port            # global stores count in the LDS port balance
    self.now = 0
    self.clause: dict[Wave, int] = {}
    self.pos = (True, False)              # clause position of the op being issued
    self.clause_owner: list[Wave|None] = [None, None]
    self.req: list[collections.deque[VmemReq]] = [collections.deque(), collections.deque()]
    self.window_used = [0, 0]
    self.frees: list[collections.deque[tuple[int, int]]] = [collections.deque(), collections.deque()]
    self.free = 0
    self.serving_simd: int|None = None
    self.clause_simd: int|None = None
    self.balance = 0                    # SIMD0 clauses served minus SIMD1's
    self.turn = 0

  def issue_at(self, w:Wave, op:Op, t:int) -> int:
    collide = w.v.valu_write.at == w.v.trans_write.at and bool(w.v.valu_write.banks & w.v.trans_write.banks)
    t = after_valu_results(w, t, collide)
    t = max(t, w.s.visible_at, w.last_smem + VMEM_AFTER_SMEM)
    port_locked = self.clause_owner[w.simd] is not None and self.clause_owner[w.simd] is not w
    return max(t, self.now + 1) if port_locked or self.window_used[w.simd] >= VMEM_WINDOW else t

  def book(self, w:Wave, op:Op, issue:Issue):
    t, n = issue.at, max(1, op.addr_vgprs)
    data = sum(1 for r in op.reads.get('data', ()) if is_vgpr(r))
    first, more = self.pos
    self.req[w.simd].append(VmemReq(n + data, first, more, w, n, issue))
    self.window_used[w.simd] += 1
    w.hold_valu(t + VMEM_REACH + n + VMEM_VALU_AFTER)
    if op.returns_vgpr:
      w.vm.append(t + VMEM_LAT)
      for r in op.vdst: w.vgpr_ready[r] = t  # a VALU before the s_waitcnt reads the old value
      w.v.loaded(op.vdst)
    else:
      w.vm.append(t + 1)
      self.lds_port.global_store(w.simd)

  def track_clause(self, w:Wave, op:Op, next_vmem:bool):
    # runs before the unit books the instruction
    if op.opcode is SOPPOp.S_CLAUSE:
      self.clause[w] = -(op.imm + 1)
      return
    left = self.clause.get(w, 0)
    first, left = left <= 0, abs(left) - 1
    self.clause[w] = max(left, 0)
    if op.kind is not Kind.VMEM:
      if self.clause_owner[w.simd] is w: self.clause_owner[w.simd] = None
      return
    more = left > 0 and next_vmem
    self.clause_owner[w.simd] = w if more else None
    self.pos = (first, more)

  def tick(self, t:int):
    for c in range(self.now + 1, t + 1):
      if not any(self.req) and not any(self.frees) and self.turn == 0: break
      self.step(c)
    self.now = t
    for w, hold in self.valu_holds(): w.hold_valu(hold)

  def step(self, c:int):
    for simd in (0, 1):
      while self.frees[simd] and self.frees[simd][0][0] <= c: self.window_used[simd] -= self.frees[simd].popleft()[1]
    if c < self.free: return
    if (s := self.pick_simd(c)) is None:
      if self.clause_simd is None and self.turn: self.end_turn(c)
      return
    req = self.req[s].popleft()
    if self.serving_simd != s or c > self.free: self.end_turn(c)
    self.free = c + req.cycles
    req.issue.mem_exec = c
    req.wave.hold_valu(c + req.addr_vgprs + VMEM_VALU_AFTER)
    if req.first: self.balance += 1 if s == 0 else -1
    self.serving_simd, self.clause_simd = s, (s if req.more else None)
    self.turn += 1
    if self.turn % VMEM_FREE_GROUP == 0: self.frees[s].append((self.free, VMEM_FREE_GROUP))

  def pick_simd(self, c:int) -> int|None:
    ready = [bool(self.req[s]) and self.req[s][0].arrive <= c for s in (0, 1)]
    if self.clause_simd is not None: return self.clause_simd if ready[self.clause_simd] else None
    if self.serving_simd is not None and ready[self.serving_simd]:
      head = self.req[self.serving_simd][0]
      lone = head.cycles == 1 and head.first and not head.more
      behind = -((VMEM_TURN_SINGLE if lone else VMEM_TURN) - 1)
      ahead = self.balance >= 1 if self.serving_simd == 0 else self.balance <= behind
      return 1 - self.serving_simd if ready[1 - self.serving_simd] and ahead else self.serving_simd
    return 1 if ready[1] else 0 if ready[0] else None

  def end_turn(self, c:int):
    if self.serving_simd is not None and self.turn % VMEM_FREE_GROUP:
      at = max(self.frees[self.serving_simd][-1][0] if self.frees[self.serving_simd] else NEVER, min(self.free, c))
      self.frees[self.serving_simd].append((at, self.turn % VMEM_FREE_GROUP))
    self.turn = 0

  def valu_holds(self) -> list[tuple[Wave, int]]:
    return [(r.wave, max(self.now, r.arrive - 1) + 1 + r.addr_vgprs + VMEM_VALU_AFTER) for q in self.req for r in q]

LDS_BANKS, LDS_PASS_LANES, LDS_STAGE_SLOTS, LDS_PLACES = 32, 16, 17, 20
LDS_RETURN_RING, LDS_CREDITS = 8, 9  # return ring dwords and credits per SIMD
LDS_EXEC_AFTER_ADMIT = 2      # VMEMEXEC after the first request's admission
# input port service units per turn and per store
LDS_TURN_UNITS, LDS_STORE_UNITS = 2, 2
# service balance thresholds for handing the port over
LDS_BAL_HI, LDS_BAL_LO, LDS_BAL_FRESH = 2, -1, 0
LDS_VGPR_READ = (0, 1)        # VALU issue offsets that meet the port's address read
LDS_ADDR_READS_KEPT = 8
LDS_B96_FIRST_DWORD = 2       # a b96 load's first dword completes this much earlier
# b128 return beat, pair gap and stage latency
LDS_B128_BEAT, LDS_B128_PAIR_GAP, LDS_STAGE_LAT = 12, 4, 24
LDS_BEAT_LOADS = 2            # b128 loads per beat
LDS_ATOMIC_LANE_CYCLES = 2    # cycles per lane sharing an atomic address
LDS_CREDIT_END0, LDS_CREDIT_ADM1 = 4, 9  # credit return for SIMD0 and SIMD1
LDS_COUNT, LDS_RETURN_DWORDS, LDS_STORE_TOKENS = LDS_STAGE_SLOTS - 1, 4 * LDS_PLACES, 2 * LDS_TURN_UNITS
LDS_BEAT_REST = LDS_B128_BEAT - LDS_B128_PAIR_GAP
LDS_RETURN_PIPE = 2 * LDS_B128_BEAT  # time a load spends in the return pipe

@dataclass(frozen=True)
class LdsTiming:
  no_addr_service: int        # bank cycles when lane addresses are unknown
  clean_service: int          # bank cycles without conflicts
  load_ret: int               # load completion after bank service
  store_ret: int
  align: int|None             # lane address alignment in bytes
  store_data_pad: int         # extra VGPRs a store's data slot moves
# b96 is timed as b128 but conflicts on 3 dwords
LDS_TIMING = {32: LdsTiming(1, 1, 29, 29, None, 0), 64: LdsTiming(2, 2, 30, 29, 8, 0), 96: LdsTiming(3, 4, 31, 28, 16, 1),
              128: LdsTiming(6, 4, 32, 29, 16, 0)}

@dataclass(eq=False)
class LDSRequest:
  wave: Wave
  credit: Pending|None        # only a two-address op's first request holds the credit
  issued: int
  width: int
  store: bool
  lanes: list[int]|None
  transfer: int                 # VGPRs through the input port
  atomic: bool
  dst: list[int]
  completion: Pending|None = None  # the op's LGKM entry on its last request
  addr_reg: int|None = None
  follows: bool = False         # the previous load's address read serves this one
  issue: Issue|None = None
  admitted: int = OPEN
  heads_pair: bool = False      # returns as a pair with the next b128 load
  service: int = 0
  bank_end: int = OPEN
  done: int = OPEN

  @property
  def simd(self) -> int: return self.wave.simd
  @property
  def read_end(self) -> int: return self.admitted + self.transfer
  @property
  def leaves(self) -> int: return self.done - LDS_RETURN_PIPE
  @property
  def release(self) -> int:
    return self.leaves + LDS_B128_BEAT // 2 * (self.width // 32 - 1) if self.store else self.done
  @property
  def b128_load(self) -> bool: return self.width == 128 and not self.store
  @property
  def dwords(self) -> int: return 4 if (self.store or self.width >= 96) else self.width // 32

@dataclass(frozen=True)
class PortView:
  stage_full: bool
  slots_left: int
  dw_used: int
  other_in: list[bool]
  other_in_stage: list[bool]
  filling: bool

class InputPort:
  """Admits each SIMD's requests in issue order."""
  def __init__(self):
    self.free = 0
    self.waiting: list[list[LDSRequest]] = [[], []]
    self.credits: list[list[Pending]] = [[], []]
    self.balance = 0                    # SIMD1's service units minus SIMD0's
    self.run_simd: int|None = None
    self.gated = [False, False]
    self.tokens = [LDS_STORE_TOKENS] * 2

  @property
  def busy(self) -> bool: return bool(self.waiting[0] or self.waiting[1])
  def next_admit(self, t:int) -> int:
    heads = [q[0].issued + 1 for q in self.waiting if q]
    return max(t + 1, self.free, min(heads)) if heads else OPEN

  def credit_at(self, simd:int, t:int, fresh:bool=False) -> int:
    backs = sorted(c.at for c in self.credits[simd] if c.at > t - (0 if fresh else 1))
    if len(backs) < LDS_CREDITS: return t
    return backs[len(backs) - LDS_CREDITS] + 1

  def take_credit(self, simd:int, t:int) -> Pending:
    self.credits[simd] = [c for c in self.credits[simd] if c.at >= t]
    credit = Pending()
    self.credits[simd].append(credit)
    return credit

  def b128_waiting(self, s:int) -> bool: return any(req.b128_load for req in self.waiting[s])
  def contended(self, s:int, view:PortView) -> bool:
    return view.other_in_stage[s] or self.b128_waiting(1 - s)

  def in_run(self, s:int, t:int) -> bool: return self.run_simd == s and t <= self.free

  def readable(self, s:int, t:int, view:PortView) -> bool:
    q = self.waiting[s]
    if not q or q[0].issued >= t: return False
    h = q[0]
    return self.places_free(h, view) and self.stage_open(h, view) and self.entry_free(h, t, view) and self.store_turn(h)

  def places_free(self, h:LDSRequest, view:PortView) -> bool: return view.dw_used + h.dwords <= LDS_RETURN_DWORDS
  def stage_open(self, h:LDSRequest, view:PortView) -> bool:
    # a full stage holds a contended SIMD's b128 loads
    return view.filling if h.b128_load and view.stage_full and self.contended(h.simd, view) else True
  def entry_free(self, h:LDSRequest, t:int, view:PortView) -> bool:
    if h.store: return True
    if view.slots_left <= 0: return False
    s = h.simd
    starts_run = not self.in_run(s, t) and (view.other_in[s] or bool(self.waiting[1 - s]))
    exempt = h.b128_load and self.contended(s, view) and not self.waiting[1 - s]
    return not (starts_run and not exempt and view.slots_left < LDS_TURN_UNITS)
  def store_turn(self, h:LDSRequest) -> bool: return not (h.store and self.gated[h.simd] and self.tokens[h.simd] < LDS_STORE_UNITS)

  def pick(self, t:int, view:PortView) -> int|None:
    # a two-address op's second address goes first
    ready = [s for s in (0, 1) if self.readable(s, t, view)]
    second_halves = [s for s in ready if self.waiting[s][0].credit is None]
    if second_halves: ready = second_halves
    if len(ready) < 2: return ready[0] if ready else None
    if self.run_simd is not None and self.in_run(self.run_simd, t):
      return int(self.balance < LDS_BAL_HI) if self.run_simd == 1 else int(self.balance <= LDS_BAL_LO)
    return int(self.balance <= LDS_BAL_FRESH)

  def serve(self, s:int, units:int): self.balance += units if s == 1 else -units
  def global_store(self, s:int): self.serve(s, LDS_STORE_UNITS)

  def admit(self, s:int, t:int) -> LDSRequest:
    req = self.waiting[s].pop(0)
    self.run_simd = s
    if req.credit is not None:
      self.serve(s, LDS_STORE_UNITS if req.store else 1)
      if s == 0: req.credit.at = t - 1 + max(1, req.transfer) + LDS_CREDIT_END0
      else: req.credit.at = t - 1 + LDS_CREDIT_ADM1
    self.free = t + max(1, req.transfer)
    return req

  # while gated a SIMD's stores get turns per b128 beat
  def gate(self, gated:list[bool]):
    for s in (0, 1):
      if gated[s] and not self.gated[s]: self.tokens[s] = LDS_STORE_TOKENS
      self.gated[s] = gated[s]
  def spend_tokens(self, req:LDSRequest):
    if self.gated[req.simd] and req.store: self.tokens[req.simd] -= LDS_STORE_UNITS
  def beat_opened(self, s:int): self.tokens[s] = min(LDS_STORE_TOKENS, self.tokens[s] + LDS_TURN_UNITS)

class BankStage:
  """Serves one request at a time for its busiest bank."""
  def __init__(self): self.free = 0

  def serve(self, req:LDSRequest, admitted:int) -> int:
    # a store enters the stage after its data
    start = max(admitted + (max(1, req.transfer) if req.store else 0), self.free)
    hold = self.service(req.width, req.lanes)
    if req.atomic and req.lanes:
      same_address = max(collections.Counter(req.lanes).values())
      hold = max(hold, LDS_ATOMIC_LANE_CYCLES * same_address - 1)
    self.free = start + hold
    req.service = hold
    return self.free

  def service(self, width:int, lanes:list[int]|None) -> int:
    # a b128 load is served in 16-lane passes
    timing = LDS_TIMING[width]
    if not lanes: return timing.no_addr_service
    if (align := timing.align) is not None and any(a % align for a in lanes):
      group = LDS_BANKS // (width // 32)
      chunks = [lanes[i:i + group] for i in range(0, len(lanes), group)]
      return sum(len(c) if any(a % align for a in c) else self.busiest_bank(width, c) for c in chunks)
    if width == 128: passes = [lanes[i:i + LDS_PASS_LANES] for i in range(0, len(lanes), LDS_PASS_LANES)]
    else: passes = [lanes]
    return max(sum(self.busiest_bank(width, p) for p in passes), timing.clean_service)

  @staticmethod
  def busiest_bank(width:int, lanes:list[int]) -> int:
    per_bank = [0] * LDS_BANKS
    for address in set(lanes):
      for dword in range(width // 32): per_bank[(address // 4 + dword) % LDS_BANKS] += 1
    return max(per_bank)

@dataclass(eq=False)
class Beat:
  out: int
  loads: list[LDSRequest] = field(default_factory=list)

class AdmissionStage:
  """Stage slots for b128 loads, filled two per beat."""
  def __init__(self): self.beats: list[Beat] = []

  def add(self, admitted:int, req:LDSRequest) -> bool:
    if not self.beats or len(self.beats[-1].loads) == LDS_BEAT_LOADS:
      out = max(admitted + LDS_STAGE_LAT, self.beats[-1].out + LDS_B128_BEAT if self.beats else NEVER)
      self.beats = [b for b in self.beats if b.out > admitted] + [Beat(out)]
    self.beats[-1].loads.append(req)
    return len(self.beats[-1].loads) == 1  # the load opened a beat

  def full(self, t:int) -> bool: return sum(len(b.loads) for b in self.beats if b.out > t) >= LDS_STAGE_SLOTS
  def other_in(self, s:int, t:int) -> bool:
    return any(b.out > t and any(x.wave.simd != s for x in b.loads) for b in self.beats)
  def half_beat(self, t:int) -> bool: return bool(self.beats) and len(self.beats[-1].loads) == 1 and self.beats[-1].out > t

@dataclass(frozen=True)
class RunHead:
  """The last b128 load that can still head a pair."""
  req: LDSRequest
  port_free: int
  rival: bool

class Pairing:
  """Which b128 loads return as pairs."""
  def __init__(self):
    self.head: RunHead|None = None
    self.joined = [False, False]
    self.first_done: list[int|None] = [None, None]
    self.late_join = False

  def admitted(self, req:LDSRequest, t:int, port_free:int, rival:bool):
    head, s = self.head, req.simd
    pair = head is not None and head.req.simd == s and head.port_free == t and (head.rival or head.req.wave is req.wave)
    if head is not None and pair: head.req.heads_pair = True
    self.head = None if pair else RunHead(req, port_free, rival)
    if not self.joined[s]:
      self.joined[s] = True
      other = self.first_done[1 - s]
      self.late_join |= other is not None and other <= t

  def returned(self, s:int, done:int):
    if self.first_done[s] is None: self.first_done[s] = done

class ReturnPath:
  """The LDS return-pipe arbiter."""
  def __init__(self):
    self.stage = AdmissionStage()
    self.pairing = Pairing()
    self.bus = ReturnBus(self.pairing)
    self.pending: list[list[LDSRequest]] = [[], []]
    self.ahead: list[LDSRequest] = []
    self.buffered: list[LDSRequest] = []

  def prune(self, t:int):
    self.buffered = [r for r in self.buffered if r.release >= t]
    self.ahead = [r for r in self.ahead if r.leaves > t]
  def dw_used(self) -> int: return sum(r.dwords for r in self.buffered)
  def filling(self, t:int) -> bool:
    # after a late join a full stage lets the beat finish
    return self.pairing.late_join and self.stage.half_beat(t)

  def enqueue(self, req:LDSRequest, bank_end:int, admitted:int):
    req.bank_end, req.admitted = bank_end, admitted
    self.buffered.append(req)
    if not req.store: self.ahead.append(req)
    self.pending[req.simd].append(req)

  def admit_b128(self, req:LDSRequest, t:int, port_free:int, rival:bool) -> bool:
    opened = self.stage.add(t, req)
    self.pairing.admitted(req, t, port_free, rival)
    return opened

  def candidates(self) -> list[int]:
    # an open beat's second load goes before the oldest head
    heads = [s for s, q in enumerate(self.pending) if q]
    if not heads: return []
    oldest = min(heads, key=lambda s: self.pending[s][0].admitted)
    o = self.pending[oldest][0]
    wide = not o.store and o.width > 64
    beat = [s for s in heads if self.pending[s][0].b128_load and self.pending[s][0].wave is self.bus.open_beat] if wide else []
    return beat + [oldest]

  def arb_at(self, req:LDSRequest) -> int:
    if req.b128_load: dur = LDS_B128_PAIR_GAP if self.bus.open_beat is req.wave else LDS_BEAT_REST
    else: dur = 1 if req.store else req.service
    return self.bus.return_at(req) - dur - LDS_RETURN_PIPE

  def next_arb(self, t:int) -> int:
    ats = [self.arb_at(self.pending[s][0]) for s in self.candidates()]
    return max(t + 1, min(ats)) if ats else OPEN

  def tick(self, t:int):
    while True:
      s = next((s for s in self.candidates() if self.arb_at(self.pending[s][0]) <= t), None)
      if s is None: return
      req = self.pending[s].pop(0)
      req.done = self.bus.complete(req)
      if req.b128_load: self.pairing.returned(s, req.done)
      if req.completion is not None: req.completion.at = req.done

class BeatSlots:
  """The b128 return slots, a request behind the chain slides them back."""
  def __init__(self):
    self.last, self.prev = NEVER, NEVER
    self.own = NEVER                      # the last slot before any slide

  def next_at(self, own:int, after_last:int, prev_floor:int) -> int:
    return max(own, self.last + after_last, max(self.prev, prev_floor) + LDS_B128_BEAT)
  def take(self, done:int): self.last, self.prev, self.own = done, self.last, done
  def slide(self, cycles:int): self.last, self.prev = self.last + cycles, self.prev + cycles

@dataclass(eq=False)
class ChainTail:
  """Requests returning behind the b128 chain."""
  done: int = NEVER
  free_narrow: int = NEVER      # the last narrow load back on its own latency
  b64_prev: int = NEVER         # the slot ahead of a shared b64 slot
  b64_wave: Wave|None = None

class ReturnBus:
  """When each LDS request returns."""
  def __init__(self, pairing:Pairing):
    self.pairing = pairing
    self.last_done = [0, 0]
    self.slots = BeatSlots()
    self.tail = ChainTail()
    self.open_beat: Wave|None = None    # the wave whose b128 pair has one load returned
    self.ring = [NEVER] * (LDS_RETURN_RING - 1)

  @property
  def chain_end(self) -> int: return max(self.slots.own, self.tail.done)

  def own_at(self, req:LDSRequest) -> int:
    timing = LDS_TIMING[req.width]
    return max(req.bank_end + (timing.store_ret if req.store else timing.load_ret), self.last_done[req.simd])

  def behind(self, req:LDSRequest, own:int) -> bool:
    return not req.b128_load and self.chain_end >= own - (LDS_B96_FIRST_DWORD if req.width == 96 and not req.store else 0)

  def return_at(self, req:LDSRequest) -> int:
    own = self.own_at(req)
    return self.b128_return_at(req, own) if req.b128_load else self.narrow_return_at(req, own, self.behind(req, own))

  def b128_return_at(self, req:LDSRequest, own:int) -> int:
    prev_floor = max(self.tail.free_narrow if self.tail.free_narrow < self.slots.own else NEVER, self.tail.b64_prev)
    after_last = LDS_BEAT_REST if self.pairing.late_join and req.heads_pair else LDS_B128_PAIR_GAP
    return max(self.slots.next_at(own, after_last, prev_floor), self.ring[-(LDS_RETURN_RING - 2)] + LDS_B128_BEAT + 1)

  def narrow_return_at(self, req:LDSRequest, own:int, behind:bool) -> int:
    ring96 = self.ring[-(LDS_RETURN_RING - 1)] + LDS_B128_BEAT if req.width == 96 and not req.store else NEVER
    if behind: return max(self.chain_end + (1 if req.store else req.service), ring96)
    return own if req.store else max(own, ring96, self.last_done[req.simd] + req.width // 32)

  def complete(self, req:LDSRequest) -> int:
    own = self.own_at(req)
    if req.b128_load:
      done = self.b128_return_at(req, own)
      self.tail.b64_prev = NEVER
      self.slots.take(done)
      self.open_beat = None if self.open_beat is req.wave else req.wave
    else:
      behind = self.behind(req, own)
      done = self.narrow_return_at(req, own, behind)
      if behind: self.push_chain(req, done, 1 if req.store else req.service)
      elif done > own: self.push_chain(req, done, done - own)
      if not req.store and done != self.tail.done: self.tail.free_narrow = done
    if not req.store: self.ring = (self.ring + [done - k for k in range(req.width // 32 - 1, -1, -1)])[-(LDS_RETURN_RING - 1):]
    self.last_done[req.simd] = done
    return done

  def push_chain(self, req:LDSRequest, done:int, push:int):
    # two b64 loads in an open beat share one slot
    tail = self.tail
    if req.width == 64 and not req.store and self.open_beat is req.wave:
      if tail.b64_wave is req.wave: push, tail.b64_wave = 0, None
      else:
        tail.b64_prev = self.slots.last if tail.b64_prev != NEVER else self.slots.own
        push, tail.b64_wave = 2 * req.service, req.wave
    tail.done = done
    self.slots.slide(push)

def ds_requests(w:Wave, op:Op, issue:Issue, credit:Pending) -> list[LDSRequest]:
  t, store = issue.at, not op.returns_vgpr or op.atomic  # atomics are timed as stores
  assert isinstance(op.inst, DS) and isinstance(op.opcode, DSOp)
  two_addr = DS_TWO_ADDR.get(op.opcode)
  width = 8 * two_addr[0] if two_addr else max(32, lds_width(op.inst))
  transfer = len(op.vsrc) + (LDS_TIMING[width].store_data_pad if store else 0)
  parts: list[list[int]|None] = [*ds_addresses(op.inst, issue.step.addrs)] if issue.step.addrs else [None] * (2 if two_addr else 1)
  dst = sorted(op.vdst)
  per_part = len(dst) // len(parts)
  completion = Pending()
  addr = next(iter(op.reads.get('addr', ())), None)
  prev = w.last_ds
  follows = prev is not None and not prev.store and prev.issued == t - 1 and prev.addr_reg == addr
  # one request per address
  return [LDSRequest(wave=w, credit=credit if i == 0 else None, issued=t, width=width, store=store, lanes=lanes,
                     transfer=transfer if i == 0 else 0, atomic=op.atomic, dst=dst[i * per_part:(i + 1) * per_part],
                     completion=completion if i == len(parts) - 1 else None, addr_reg=addr, follows=follows,
                     issue=issue if i == 0 else None) for i, lanes in enumerate(parts)]

class LDSPort:
  """The CU's LDS, shared by both SIMDs."""
  def __init__(self):
    self.port = InputPort()
    self.bank = BankStage()
    self.ret = ReturnPath()
    self.vgpr_reads: list[list[tuple[int, int]]] = [[], []]
    self.last_adm: list[tuple[int, Wave|None, int|None]] = [(NEVER, None, None), (NEVER, None, None)]

  def next_tick(self, t:int) -> int: return min(self.port.next_admit(t), self.ret.next_arb(t))

  def issue_at(self, w:Wave, op:Op, t:int) -> int:
    t = after_valu_results(w, t)
    # the issuing wave sees a returning credit a cycle early
    if w.last_kind is Kind.DS and w.issued[-1].at == t - 1 and self.port.credit_at(w.simd, t, fresh=True) == t: return t
    return self.port.credit_at(w.simd, t)

  def book(self, w:Wave, op:Op, issue:Issue):
    reqs = ds_requests(w, op, issue, self.port.take_credit(w.simd, issue.at))
    self.port.waiting[w.simd] += reqs
    w.last_ds = reqs[-1]
    assert reqs[-1].completion is not None
    w.lgkm.append(reqs[-1].completion)
    w.ds_unread += 1
    w.v.loaded(op.vdst)

  def tick(self, t:int):
    # the return arbiter runs before admission
    self.ret.tick(t)
    req = self.admit(t)
    if req is None: return
    w = req.wave
    for r in req.dst: w.vgpr_ready[r] = req.issued
    if req.completion is None: return
    w.hold_valu(req.read_end + VALU_AFTER_VGPR_READ)
    w.ds_unread -= 1

  def admit(self, t:int) -> LDSRequest|None:
    if t < self.port.free or not self.port.busy: return None
    view = self.sense(t)
    self.port.gate(view.other_in_stage)
    s = self.port.pick(t, view)
    if s is None: return None
    req = self.port.admit(s, t)
    if req.issue is not None: req.issue.mem_exec = t + LDS_EXEC_AFTER_ADMIT
    self.record_addr_read(req, t)
    self.port.spend_tokens(req)
    self.ret.enqueue(req, self.bank.serve(req, t), t)
    if req.b128_load:
      if self.ret.admit_b128(req, t, self.port.free, self.port.b128_waiting(1 - s)): self.port.beat_opened(1 - s)
      self.port.gate([self.ret.stage.other_in(i, t) for i in (0, 1)])
    return req

  def record_addr_read(self, req:LDSRequest, t:int):
    # a latched address needs no VGPR file read
    s = req.simd
    if req.store or req.credit is None:
      self.last_adm[s] = (NEVER, None, None)
      return
    at, wave, addr = self.last_adm[s]
    latched = at == t - 1 and wave is req.wave and addr == req.addr_reg
    self.last_adm[s] = (t, req.wave, req.addr_reg)
    if req.addr_reg is not None and not (req.follows or latched):
      self.vgpr_reads[s].append((t + LDS_VGPR_READ[s], bank(req.addr_reg)))
      del self.vgpr_reads[s][:-LDS_ADDR_READS_KEPT]

  def sense(self, t:int) -> PortView:
    self.ret.prune(t)
    return PortView(stage_full=self.ret.stage.full(t), slots_left=LDS_COUNT - len(self.ret.ahead),
                    dw_used=self.ret.dw_used(), other_in=[any(r.simd != s for r in self.ret.ahead) for s in (0, 1)],
                    other_in_stage=[self.ret.stage.other_in(s, t) for s in (0, 1)], filling=self.ret.filling(t))
