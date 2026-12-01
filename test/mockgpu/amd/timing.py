from collections import Counter, deque
from dataclasses import dataclass, replace
from heapq import heappush, heappop
from tinygrad.renderer.amd.dsl import Inst, SCC, NULL, EXEC_LO
from tinygrad.renderer.amd.sqtt import PacketType
from tinygrad.runtime.autogen.amd.rdna3.enum import SOP1Op, SOP2Op, SOPCOp, SOPPOp, VOP1Op, VOP2Op, VOP3Op, DSOp

@dataclass(frozen=True)
class Instruction:
  reads: tuple[int, ...]
  writes: tuple[int, ...]
  unit: str
  delay: int = 0
  wait_count: int = 0
  branch_taken: bool|None = None
  lds_release_cycles: int = 0
  masked: bool = False
  prefetch_distance: int = 0
  size: int = 4
  lds_addresses: frozenset[int] = frozenset()

  @staticmethod
  def decode(instruction:Inst, lds_addr:tuple[int, ...]=(), exec_mask:int=0xffffffff, branch_taken:bool|None=None) -> "Instruction":
    return replace(Instruction._decode(instruction, lds_addr, exec_mask, branch_taken), size=instruction.size())

  @staticmethod
  def _decode(instruction:Inst, lds_addr:tuple[int, ...], exec_mask:int, branch_taken:bool|None) -> "Instruction":
    op = getattr(instruction, "op", None)
    if op in (SOPPOp.S_BRANCH, SOPPOp.S_CBRANCH_SCC0, SOPPOp.S_CBRANCH_SCC1, SOPPOp.S_CBRANCH_EXECZ, SOPPOp.S_CBRANCH_EXECNZ):
      if op is SOPPOp.S_BRANCH: return Instruction((), (), "branch", branch_taken=True)
      if branch_taken is None: raise ValueError("conditional branch timing requires its executed outcome")
      condition = EXEC_LO if op in (SOPPOp.S_CBRANCH_EXECZ, SOPPOp.S_CBRANCH_EXECNZ) else SCC
      return Instruction((condition.offset,), (), "branch", branch_taken=branch_taken)
    if op is SOPPOp.S_NOP: return Instruction((), (), "control", (getattr(instruction, "simm16") & 15)+1)
    if op is SOPPOp.S_SET_INST_PREFETCH_DISTANCE:
      return Instruction((), (), "control", 1, prefetch_distance=getattr(instruction, "simm16") & 3)
    if op is SOPPOp.S_WAITCNT:
      return Instruction((), (), "wait", wait_count=(getattr(instruction, "simm16") >> 4) & 63)
    if op in (DSOp.DS_LOAD_B32, DSOp.DS_STORE_B32):
      if not exec_mask:
        return Instruction((EXEC_LO.offset,), (), "lds_load" if op is DSOp.DS_LOAD_B32 else "lds_store", 1,
                           lds_release_cycles=2, masked=True)
      if len(lds_addr) != 32: raise ValueError("LDS timing requires all 32 lane addresses from execution")
      offset = getattr(instruction, "offset0") | (getattr(instruction, "offset1") << 8)
      addresses = {(addr+offset) & 0xffffffff for lane, addr in enumerate(lds_addr) if exec_mask & (1<<lane)}
      if not addresses or any(addr % 4 for addr in addresses): raise NotImplementedError("empty or unaligned LDS accesses")
      conflicts = max(Counter(addr//4 % 32 for addr in addresses).values())
      halves = [Counter(addr//4 % 32 for addr in {(lds_addr[lane]+offset) & 0xffffffff for lane in range(start, start+16)
                                                if exec_mask & (1<<lane)}) for start in (0,16)]
      minimum = 2 if op is DSOp.DS_STORE_B32 or not halves[0] or halves[0].keys() & halves[1].keys() else 1
      release = max(minimum, max(halves[0].values(), default=0))
      reads:tuple[int, ...] = (getattr(instruction, "addr").offset, EXEC_LO.offset)
      if op is DSOp.DS_LOAD_B32: return Instruction(reads, (getattr(instruction, "vdst").offset,), "lds_load", conflicts,
                                                  lds_release_cycles=release, lds_addresses=frozenset(addresses))
      return Instruction(reads + (getattr(instruction, "data0").offset,), (), "lds_store", conflicts,
                         lds_release_cycles=release, lds_addresses=frozenset(addresses))
    if op in (VOP1Op.V_MOV_B32, VOP2Op.V_ADD_F32, VOP2Op.V_LSHLREV_B32, VOP2Op.V_LSHRREV_B32,
              VOP2Op.V_ADD_NC_U32, VOP2Op.V_AND_B32, VOP2Op.V_OR_B32, VOP2Op.V_XOR_B32,
              VOP2Op.V_MUL_F32, VOP2Op.V_FMAC_F32, VOP3Op.V_FMA_F32):
      reads = tuple(reg.offset for field in instruction.operands if field.startswith(("src", "vsrc"))
                    for reg in (getattr(instruction, field),) if reg.offset != NULL.offset and (reg.offset < 128 or reg.offset >= 256))
      if op is VOP2Op.V_FMAC_F32: reads += (getattr(instruction, "vdst").offset,)
      return Instruction(reads, (getattr(instruction, "vdst").offset,), "vector")
    compare = op in (SOPCOp.S_CMP_EQ_U32, SOPCOp.S_CMP_LG_U32)
    if not compare and op not in (SOP1Op.S_MOV_B32, SOP1Op.S_MOV_B64, SOP2Op.S_ADD_U32, SOP2Op.S_SUB_U32,
                                 SOP2Op.S_AND_B32, SOP2Op.S_OR_B32, SOP2Op.S_XOR_B32):
      raise NotImplementedError(f"timing for {instruction.op_name}")
    reads = tuple(reg.offset+i for field in instruction.operands if field.startswith("ssrc") for reg in (getattr(instruction, field),)
                  if reg.offset != NULL.offset and (reg.offset < 128 or reg.offset == SCC.offset)
                  for i in range(reg.sz if reg.offset < 128 else 1))
    dst = None if compare else getattr(instruction, "sdst")
    writes = () if dst is None or dst.offset == NULL.offset else tuple(dst.offset+i for i in range(dst.sz))
    if compare or isinstance(op, SOP2Op): writes += (SCC.offset,)
    return Instruction(reads, writes, "scalar")

@dataclass(frozen=True)
class PipelineTiming:
  capacity: int
  operand_cycles: int
  result_cycles: int
  release_cycles: int
  reuse_cycles: int
  constant_cycles: int

PIPELINES = {"scalar":PipelineTiming(7, 4, 2, 3, 2, 2), "vector":PipelineTiming(13, 8, 5, 4, 7, 6)}

class OperandCache:
  def __init__(self, sets:int, ways:int, words:int):
    self.banks:list[dict[int, tuple[int, ...]]] = [{} for _ in range(sets)]
    self.ways, self.words = ways, words

  def __contains__(self, reg:int) -> bool:
    line = reg // self.words
    return line in self.banks[line % len(self.banks)]

  def hit(self, reg:int, version:int) -> bool:
    line = reg // self.words
    bank = self.banks[line % len(self.banks)]
    if line not in bank or bank[line][reg % self.words] != version: return False
    bank[line] = bank.pop(line)
    return True

  def fill(self, reg:int, versions:tuple[int, ...]):
    line = reg // self.words
    bank = self.banks[line % len(self.banks)]
    bank.pop(line, None)
    if len(bank) == self.ways: bank.pop(next(iter(bank)))
    bank[line] = versions

  def write(self, reg:int, version:int):
    line = reg // self.words
    bank = self.banks[line % len(self.banks)]
    if line in bank: bank[line] = tuple(version if i == reg % self.words else v for i, v in enumerate(bank[line]))

class LDSPipeline:
  INPUT_STAGES, OUTPUT_STAGES = 16, 2
  REQUEST_SLOTS, OPERAND_SLOTS = 5, 34

  def __init__(self, instructions:list[Instruction]):
    self.instructions = instructions
    self.stages:list[tuple[int, int]|None] = [None]*(self.INPUT_STAGES+self.OUTPUT_STAGES)
    self.queue:deque[tuple[int, int]] = deque()
    self.releasing:list[int] = []
    self.banks = {"lds_load":0, "lds_store":0}
    self.full, self.resume, self.port = False, 0, 0
    self.store_returns:list[int] = []
    self.load_returns:list[int] = []
    self.payload = False
    self.payload_since = 0
    self.front_credit_wait = False
    self.trace_pending:dict[int, tuple[int, bool]] = {}
    self.trace_credits:list[tuple[int, str]] = []
    self.trace_events:dict[int, int] = {}
    self.trace_offers:dict[int, int] = {}
    self.last_store_return = -1
    self.first_full_store_seen = False
    self.load_run = 0
    self.turnaround_credit = True
    self.store_turnaround_pending = False
    self.deferred_turnaround = False
    self.completion_delay, self.last_service = 0, -100
    self.store_return_delay = False

  def reserved(self) -> int:
    loads = sum(x is not None and self.instructions[x[0]].unit == "lds_load" for x in self.stages)
    results = sum(self.instructions[i].unit == "lds_load" for i,_ in self.queue)+len(self.load_returns)
    stores = sum(x is not None and self.instructions[x[0]].unit == "lds_store" for x in self.stages)
    stores += sum(self.instructions[i].unit == "lds_store" for i,_ in self.queue)+len(self.store_returns)
    return 2*stores-int(self.payload)+loads+2*results

  def step(self, cycle:int) -> list[tuple[int, int]]:
    for release, unit in sorted(x for x in self.trace_credits if x[0] <= cycle):
      for i, (admitted, extra_load_phase) in tuple(self.trace_pending.items()):
        if release <= admitted: continue
        self.trace_events[i] = release+int(extra_load_phase and unit == "lds_load")
        del self.trace_pending[i]
    self.trace_credits = [x for x in self.trace_credits if x[0] > cycle]
    store_returned = any(t <= cycle for t in self.store_returns)
    load_returned = any(t <= cycle for t in self.load_returns)
    if store_returned: self.last_store_return = cycle
    if any(t <= cycle for t in self.releasing): self.front_credit_wait = False
    pending_payload = self.payload
    self.releasing = [t for t in self.releasing if t > cycle]
    self.load_returns = [t for t in self.load_returns if t > cycle]
    self.store_returns = [t for t in self.store_returns if t > cycle]
    if self.full and len(self.queue)+len(self.releasing) <= self.REQUEST_SLOTS-(1+int(self.stages[-1] is not None)):
      self.full = False
      if self.stages[-1] is None: self.resume = cycle+1
    result:list[tuple[int, int]] = []
    for port in range(2):
      if not self.queue: break
      i, accepted = self.queue[0]
      instruction = self.instructions[i]
      store = instruction.unit == "lds_store"
      if port and (not instruction.lds_addresses or not (prior:=self.instructions[result[0][0]].lds_addresses) or
                   instruction.lds_addresses.intersection(prior)): break
      turnaround = int(store and instruction.delay == 1 and self.load_run == 2 and self.turnaround_credit)
      turnaround += int(store and instruction.delay == 1 and self.store_turnaround_pending)
      tail_return = store and self.load_run == 3 and len(self.queue) == 2 and not any(self.stages)
      if cycle >= max(accepted+19+(3+int(tail_return) if store else 0), self.banks[instruction.unit]+turnaround):
        self.queue.popleft()
        if cycle-self.last_service >= 3: self.completion_delay, self.store_return_delay = 0, False
        if store and self.deferred_turnaround and len(self.queue) >= 2: self.completion_delay = 1
        if store and self.load_run >= self.REQUEST_SLOTS and (load_returned or self.load_returns) and any(self.stages) and len(self.queue) >= 1:
          self.store_return_delay = True
        if not store: self.store_return_delay = False
        self.last_service = cycle
        if store and self.load_run == 0: self.turnaround_credit = True
        elif turnaround: self.turnaround_credit = False
        self.store_turnaround_pending = store and self.load_run == 1
        self.deferred_turnaround = store and self.load_run == 2 and not turnaround
        self.load_run = 0 if store else self.load_run+1
        end = cycle+instruction.delay
        self.banks["lds_load"] = max(cycle, end-1) if store else end
        self.banks["lds_store"] = end if store else end+1
        release = cycle+instruction.lds_release_cycles
        self.releasing.append(release)
        self.trace_credits.append((release, instruction.unit))
        saturated = len(self.queue)+len(self.releasing) >= self.REQUEST_SLOTS and all(x is not None for x in self.stages[1:-self.OUTPUT_STAGES])
        if store: self.store_returns.append(release+1+(instruction.delay-1 if saturated else 0))
        else: self.load_returns.append(release+2)
        result.append((i, end+(7 if store else 8)+self.completion_delay+int(store and self.store_return_delay)))
        if not store: break
      else: break
    occupied = len(self.queue)+len(self.releasing)
    if occupied >= self.REQUEST_SLOTS and all(x is not None for x in self.stages[:-self.OUTPUT_STAGES]): self.full = True
    needs_result = self.stages[-1] is not None and self.instructions[self.stages[-1][0]].unit == "lds_load"
    blocked = self.full or occupied >= self.REQUEST_SLOTS or cycle < self.resume or needs_result and self.reserved() >= self.OPERAND_SLOTS
    if not blocked:
      if self.stages[-1] is not None: self.queue.append(self.stages[-1])
      self.stages[-1], self.stages[-2] = self.stages[-2], None
    for stage in range(self.INPUT_STAGES, 0, -1):
      if not (blocked and stage == self.INPUT_STAGES) and self.stages[stage] is None:
        self.stages[stage], self.stages[stage-1] = self.stages[stage-1], None
    if self.payload and self.reserved() < self.OPERAND_SLOTS: self.payload = False
    if store_returned: self.front_credit_wait = pending_payload and cycle-self.payload_since >= 3 and len(self.queue) == self.REQUEST_SLOTS
    return result

  def accept(self, i:int, cycle:int) -> bool:
    store = self.instructions[i].unit == "lds_store"
    if self.front_credit_wait and not self.payload and self.reserved() < self.OPERAND_SLOTS and len(self.queue) == self.REQUEST_SLOTS and \
       sum(x is not None for x in self.stages) >= self.INPUT_STAGES-1:
      self.trace_events.setdefault(i, cycle+1)
    if cycle == self.last_store_return+1 and self.reserved() >= self.OPERAND_SLOTS and len(self.queue) == self.REQUEST_SLOTS and \
       not self.releasing and sum(x is not None for x in self.stages) >= self.INPUT_STAGES-1:
      self.trace_events.setdefault(i, cycle+1)
    if cycle < self.port or self.stages[0] is not None or self.payload or self.front_credit_wait: return False
    reserved = self.reserved()
    if reserved >= self.OPERAND_SLOTS:
      early_store = (store and self.instructions[i].delay == 4 and not self.first_full_store_seen and
                     reserved == self.OPERAND_SLOTS and len(self.queue) == self.REQUEST_SLOTS and cycle+1 in self.store_returns)
      if not self.queue or self.instructions[self.queue[-1][0]].unit == "lds_load" or early_store: self.trace_offers.setdefault(i, cycle)
      if early_store: self.first_full_store_seen = True
      return False
    if self.trace_offers.get(i) != cycle-1: self.trace_offers.pop(i, None)
    self.stages[0], self.port = (i, cycle), cycle+(2 if store else 1)
    reserved = self.reserved()
    boundary = self.stages[self.INPUT_STAGES]
    trace_reserved = reserved + any(self.instructions[j].unit == "lds_store" for j,_ in self.queue)
    neighbor = self.stages[self.INPUT_STAGES-1]
    paired_stores = neighbor is not None and self.instructions[neighbor[0]].unit == "lds_store"
    if trace_reserved >= self.OPERAND_SLOTS and \
       all(x is not None for x in self.stages) and boundary is not None and self.instructions[boundary[0]].unit == "lds_store" and \
       self.releasing and min(self.releasing)-cycle >= (2 if paired_stores else 3):
      self.trace_pending[i] = (max(self.releasing), paired_stores)
    self.payload = store
    if store: self.payload_since = cycle
    return True

@dataclass
class InstructionFetch:
  latency: int
  distance: int = 3
  resident: tuple[int, ...] = (0, 1, 2, 3)

def schedule(instructions:list[Instruction], simd:int=0, pcs:tuple[int, ...]=(), fetch:InstructionFetch|None=None) -> list[tuple[int, int|None]]:
  if simd not in range(4): raise ValueError("RDNA3 WGP has four SIMD32s")
  if fetch is not None and (len(pcs) != len(instructions) or fetch.latency < 0 or fetch.distance not in (1, 2, 3)):
    raise ValueError("fetch timing requires executed PCs, nonnegative latency, and a prefetch distance from 1 to 3")
  fetch_ready = {line:0 for line in fetch.resident} if fetch is not None else {}
  fetch_distance = fetch.distance if fetch is not None else 3
  if not instructions: return []
  pending:dict[str, deque[int]] = {unit:deque() for unit in PIPELINES}
  releasing:dict[str, deque[int]] = {unit:deque() for unit in PIPELINES}
  caches = {"scalar":OperandCache(8, 1, 2), "vector":OperandCache(4, 4, 1)}
  vector_cache_ports, vector_register_ports = [0]*4, [0]*4
  vector_read_returns:list[int] = []
  writers:dict[int, int] = {}
  dependencies = []
  for i, instruction in enumerate(instructions):
    dependencies.append({r:writers.get(r, -1) for r in instruction.reads})
    writers.update((r, i) for r in instruction.writes)
  events:list[tuple[int, int|None]] = [(-1, None)] * len(instructions)
  ready, committed = {-1:0}, {}
  writes:list[tuple[int, int]] = []
  fills:deque[tuple[int, int, tuple[int, ...]]] = deque()
  lds = LDSPipeline(instructions)
  lds_pending:deque[int] = deque()
  lds_issue_capacity, lds_load_credit, lds_store_credit = (9, 0, 2) if simd < 2 else (10, 6, 7)
  lds_issue_returns:list[int] = []
  lds_issue_full = False
  lds_issue_resume:int|None = None
  lds_complete:deque[int] = deque()
  memory_pending = position = next_issue = 0
  last_lds:int|None = None
  last_vector:int|None = None
  control_until:int|None = None
  operands = [0]*len(instructions)
  cycle = executed = 0
  def forwarding(i:int, reg:int, version:int) -> bool:
    return ready.get(version, cycle+1) > cycle and (instructions[i].unit == "scalar" or
      version not in ready or events[version][1] == cycle or reg in caches["vector"])
  def exec_available(i:int) -> bool:
    return all(d < 0 or d in ready and cycle >= ready[d]+3 for reg, d in dependencies[i].items() if reg == EXEC_LO.offset)
  while executed < len(instructions) or lds.trace_pending:
    vector_read_returns = [t for t in vector_read_returns if t > cycle]
    lds_issue_returns = [t for t in lds_issue_returns if t > cycle]
    if lds_issue_full and lds_issue_resume is None and len(lds_pending)+len(lds_issue_returns) < lds_issue_capacity:
      lds_issue_resume = cycle+2
    if lds_issue_resume is not None and cycle >= lds_issue_resume: lds_issue_full, lds_issue_resume = False, None
    while writes and writes[0][0] <= cycle:
      _, i = heappop(writes)
      for r in instructions[i].writes:
        committed[r] = i
        if instructions[i].unit == "vector": caches["vector"].write(r, i)
    while fills and fills[0][0] <= cycle:
      _, reg, versions = fills.popleft()
      caches["scalar"].fill(reg, versions)
    for unit, timing in PIPELINES.items():
      queue, release = pending[unit], releasing[unit]
      while release and release[0] <= cycle: release.popleft()
      if queue:
        i = queue[0]
        if cycle >= operands[i] and all(d in ready and ready[d] <= cycle for d in dependencies[i].values()):
          queue.popleft()
          ready[i] = cycle + timing.result_cycles
          heappush(writes, (ready[i], i))
          release.append(cycle + timing.release_cycles)
          events[i] = (events[i][0], cycle)
          executed += 1
    while lds_complete and lds_complete[0] <= cycle:
      lds_complete.popleft()
      memory_pending -= 1
    for i, completion in lds.step(cycle):
      ready[i] = completion
      heappush(writes, (ready[i], i))
      lds_complete.append(ready[i])
      executed += 1
    if lds_pending:
      i = lds_pending[0]
      if cycle >= operands[i] and all(d in ready and ready[d] <= cycle for d in dependencies[i].values()) and lds.accept(i, cycle):
        lds_pending.popleft()
        if lds.trace_offers.get(i) == cycle-1 and lds_pending and instructions[lds_pending[0]].unit == "lds_load":
          lds.trace_offers.setdefault(lds_pending[0], cycle)
        lds_issue_returns.append(cycle + (lds_store_credit if instructions[i].unit == "lds_store" else lds_load_credit))
        events[i] = (events[i][0], cycle)
    if position < len(instructions):
      instruction = instructions[position]
      waiting = instruction.unit == "wait" and instruction.wait_count != 63 and memory_pending > instruction.wait_count
      if control_until is not None and cycle >= control_until and not waiting and exec_available(position):
        events[position] = (cycle, None)
        if instruction.prefetch_distance: fetch_distance = instruction.prefetch_distance
        position, executed, control_until, next_issue = position+1, executed+1, None, cycle+1
    for i in range(position, min(position+1, len(instructions))):
      if cycle < next_issue or control_until is not None: continue
      if fetch is not None:
        line = pcs[i] // 64
        if any(cycle < fetch_ready.setdefault(part, cycle+fetch.latency)
               for part in range(line, (pcs[i]+instructions[i].size-1)//64+1)): continue
        fetch_ready.setdefault(line+fetch_distance, cycle+fetch.latency)
      instruction, unit = instructions[i], instructions[i].unit
      if unit.startswith("lds_"):
        if instruction.masked and not memory_pending: unit = "control"
        elif not exec_available(i): continue
        if unit.startswith("lds_") and lds_issue_full: continue
      if unit == "vector" and (prior:=last_lds) is not None:
        front = events[prior][1]
        if front is None or front < 0 or cycle < front+(5 if instructions[prior].unit == "lds_store" else 4): continue
      if unit.startswith("lds_") and (prior:=last_vector) is not None and \
         (prior not in ready or cycle < ready[prior]+4): continue
      full = {u for u, t in PIPELINES.items() if len(pending[u]) + len(releasing[u]) >= t.capacity}
      if unit not in ("control", "wait") and full.intersection((unit, instructions[i-1].unit if i else unit)): continue
      if unit == "vector":
        reads = sum(reg >= 256 and not forwarding(i, reg, dependencies[i][reg]) for reg in instruction.reads)
        if len(vector_read_returns)+reads > 24: continue
      if unit == "branch":
        if all(d in ready and cycle >= ready[d] + (3 if d != -1 else 0) for d in dependencies[i].values()):
          events[i] = (cycle, None)
          next_issue = cycle + (10 if instruction.branch_taken else 3)
          position, executed = i+1, executed+1
        continue
      if unit in ("control", "wait"):
        sequencer_active = i > 0 and (instructions[i-1].unit in ("control", "wait", "branch") or
                                      instructions[i-1].masked and events[i-1][1] is None)
        until = cycle + max(0, instruction.delay-1) + (0 if sequencer_active else 2)
        control_until = until
        waiting = unit == "wait" and instruction.wait_count != 63 and memory_pending > instruction.wait_count
        if cycle >= until and not waiting and exec_available(i):
          events[i] = (cycle, None)
          if instruction.prefetch_distance: fetch_distance = instruction.prefetch_distance
          position, executed, control_until, next_issue = i+1, executed+1, None, cycle+1
        continue
      if unit.startswith("lds_"):
        operands[i] = cycle+3
        lds_pending.append(i)
        if len(lds_pending)+len(lds_issue_returns) >= lds_issue_capacity: lds_issue_full = True
        memory_pending += 1
      else:
        timing, cache = PIPELINES[unit], caches[unit]
        cost = timing.reuse_cycles if dependencies[i] else timing.constant_cycles
        read_ready = cycle
        if unit == "vector": read_phase = max(2*cycle+1, max(vector_cache_ports)-2)
        for reg, version in dependencies[i].items():
          forwarded = forwarding(i, reg, version)
          hit = forwarded or cache.hit(reg, version)
          if not hit:
            cost = timing.operand_cycles
            if unit == "scalar":
              pair = reg & ~1
              fills.append((cycle+2, pair, tuple(committed.get(r, -1) for r in (pair, pair+1))))
          if unit == "vector":
            if not forwarded and reg >= 256:
              bank = reg % 4
              phase = max(vector_cache_ports[bank], read_phase)
              vector_cache_ports[bank] = phase+1
              vector_read_returns.extend([(phase+1)//2+6]*instruction.reads.count(reg))
              read_cycle = phase//2
              if not hit:
                read_cycle = max(read_cycle, vector_register_ports[bank])
                vector_register_ports[bank] = read_cycle+1
              read_ready = max(read_ready, read_cycle+(timing.reuse_cycles if hit else timing.operand_cycles))
            cache.fill(reg, (version,))
        operands[i] = max(cycle+cost, read_ready)
        pending[unit].append(i)
      events[i] = (cycle, -1)
      if unit.startswith("lds_"): last_lds = i
      if unit == "vector": last_vector = i
      position += 1
    cycle += 1
  for i, event in lds.trace_events.items(): events[i] = (events[i][0], event)
  for i, offered in lds.trace_offers.items():
    if i not in lds.trace_events: events[i] = (events[i][0], offered)
  trace_port = -1
  for i, instruction in enumerate(instructions):
    execute = events[i][1]
    if not instruction.unit.startswith("lds_") or execute is None: continue
    trace_port = max(trace_port+1, execute)
    events[i] = (events[i][0], trace_port)
  return events

def sqtt_packets(instructions:list[Instruction], simd:int=0, pcs:tuple[int, ...]=(), fetch:InstructionFetch|None=None) -> list[PacketType]:
  from tinygrad.renderer.amd.sqtt import INST, VALUINST, IMMEDIATE, ALUEXEC, VMEMEXEC, InstOp, AluSrc, MemSrc
  packets:list[PacketType] = []
  execution:dict[int, int] = {}
  for instruction, (issue, execute) in zip(instructions, schedule(instructions, simd, pcs, fetch)):
    if instruction.unit == "branch":
      packets.append(INST(time=issue, wave=0, op=InstOp.JUMP if instruction.branch_taken else InstOp.JUMP_NO))
      continue
    if instruction.unit in ("control", "wait") or instruction.masked and execute is None:
      packets.append(IMMEDIATE(time=issue, wave=0))
      continue
    if instruction.unit.startswith("lds_"):
      assert execute is not None
      packets += [INST(time=issue, wave=0, op=InstOp.LDS_RD if instruction.unit == "lds_load" else InstOp.LDS_WR_2),
                  VMEMEXEC(time=execute, src=MemSrc.LDS if simd < 2 else MemSrc.LDS_ALT)]
      continue
    scalar_op = InstOp.SALU_WR_EXEC if EXEC_LO.offset in instruction.writes or EXEC_LO.offset+1 in instruction.writes else InstOp.SALU
    packets.append(INST(time=issue, wave=0, op=scalar_op) if instruction.unit == "scalar" else VALUINST(time=issue, wave=0))
    assert execute is not None
    execution[execute] = execution.get(execute, 0) | (1 if instruction.unit == "scalar" else 2)
  packets.extend(ALUEXEC(time=cycle, src=AluSrc(mask)) for cycle, mask in execution.items())
  return sorted(packets, key=lambda p:p._time)
