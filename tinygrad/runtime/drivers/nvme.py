from __future__ import annotations
import ctypes
from dataclasses import replace
from tinygrad.uop.ops import UOp, uopfunc
from tinygrad.dtype import dtypes
from tinygrad.helpers import lo32, hi32
from tinygrad.runtime.autogen import nvme, pci
from tinygrad.runtime.support.system import PCIDevState, mem_load, mem_store, mem_copy, cfg_read, cfg_write, wait_cond

# **** drives

PCI_IDS = (0x5030, 0x5050) # of 0x15b7
SQE, CQE, ENTRIES = 1 << nvme.NVME_NVM_IOSQES, 1 << nvme.NVME_NVM_IOCQES, 0x1000 >> nvme.NVME_NVM_IOSQES # a queue is a page of each

# **** state

class State(PCIDevState): # sq, cq: the queue to set up. id_ctrl, id_ns: what identify fills. seq: the admin commands sent
  _fields_ = [(name, ctypes.c_uint64) for name in ("sq", "cq", "id_ctrl", "id_ns", "seq", "db_stride")]

def state_for(host:str) -> UOp: return UOp.extern((ctypes.sizeof(State),), dtypes.uint8, host, "nvme_state")
def mmio_for(s:UOp) -> UOp: return (m:=UOp.extern((1 << 12,), dtypes.uint32, s.device, "nvme_mmio")).replace(arg=replace(m.arg, volatile=True))
def mem_for(s:UOp) -> UOp: return (m:=UOp.extern((1 << 12,), dtypes.uint32, s.device, "nvme_mem")).replace(arg=replace(m.arg, volatile=True))

# host memory, a page each: the admin queue, then what identify says of the controller and of its first namespace
ADMIN_SQ, ADMIN_CQ, ID_CTRL, ID_NS = range(0, 0x4000, 0x1000)

# **** access

def RREG32(s:UOp, reg:int) -> tuple[UOp, UOp]: return mem_load(s, mmio_for(s), reg // 4)

def WREG32(s:UOp, reg:UOp|int, val:UOp|int) -> UOp: return mem_store(s, mmio_for(s), reg // 4, val)

def WREG64(s:UOp, reg:int, val:UOp) -> UOp: return WREG32(WREG32(s, reg, lo32(val)), reg + 4, hi32(val))

def wait_reg(s:UOp, reg:int, mask:int, value:int, **kwargs) -> UOp: return wait_cond(s, lambda s: RREG32(s, reg), mask, value, **kwargs)

# **** boot

@uopfunc
def nvme_init(s:UOp) -> UOp:
  s, cmd = cfg_read(s, pci.PCI_COMMAND, 2)
  s = s.after(cfg_write(s, pci.PCI_COMMAND, 2, cmd | pci.PCI_COMMAND_MEMORY | pci.PCI_COMMAND_MASTER))
  s, cap = RREG32(s, nvme.NVME_REG_CAP)
  s, cap_hi = RREG32(s, nvme.NVME_REG_CAP + 4)
  s = s.after(s.cfield(State.db_stride).store((4 << (cap_hi & 0xf)).cast(dtypes.uint64)))
  timeout_ms = (cap >> 24 & 0xff) * 500

  # The controller starts over, with the admin queue
  s = WREG32(s, nvme.NVME_REG_CC, 0)
  s = wait_reg(s, nvme.NVME_REG_CSTS, nvme.NVME_CSTS_RDY, 0, timeout_ms=timeout_ms, err="the controller does not stop")
  s = WREG32(s, nvme.NVME_REG_AQA, (ENTRIES - 1) << 16 | (ENTRIES - 1))
  s = WREG64(s, nvme.NVME_REG_ASQ, s.cfield(State.sq).load())
  s = WREG64(s, nvme.NVME_REG_ACQ, s.cfield(State.cq).load())
  s = WREG32(s, nvme.NVME_REG_CC, nvme.NVME_CC_IOCQES | nvme.NVME_CC_IOSQES | nvme.NVME_CC_CSS_NVM | nvme.NVME_CC_ENABLE)
  s = wait_reg(s, nvme.NVME_REG_CSTS, nvme.NVME_CSTS_RDY, nvme.NVME_CSTS_RDY, timeout_ms=timeout_ms, err="the controller does not start")

  # What the controller and its first namespace are, and as many queues as it has
  s = admin_submit(s, nvme.struct_nvme_identify(opcode=nvme.nvme_admin_identify, cns=1), s.cfield(State.id_ctrl).load())
  s = admin_submit(s, nvme.struct_nvme_identify(opcode=nvme.nvme_admin_identify, nsid=1), s.cfield(State.id_ns).load())
  queues = nvme.struct_nvme_features(opcode=nvme.nvme_admin_set_features, fid=nvme.NVME_FEAT_NUM_QUEUES, dword11=0xfffe << 16 | 0xfffe)
  return admin_submit(s, queues).sink()

# **** queues

def admin_submit(s:UOp, cmd:ctypes.Structure, prp1:UOp|int=0) -> UOp:
  def submit(s:UOp) -> UOp:
    # The command in its slot of the admin queue, the doorbell
    seq = s.cfield(State.seq).load()
    slot, tail = seq % ENTRIES, (seq + 1) % ENTRIES
    s = mem_copy(s, mem_for(s), ADMIN_SQ + slot * SQE, bytes(cmd), [(nvme.struct_nvme_common_command.dptr.offset, UOp.const(prp1, dtypes.uint64))])
    s = WREG32(s.after(s.barrier()), nvme.NVME_REG_DBS, tail)

    # The answer has the phase of this pass over the queue, and no status
    dw3, phase = (ADMIN_CQ + slot * CQE) // 4 + 3, (seq // ENTRIES + 1 & 1) << 16
    s = wait_cond(s, lambda s: mem_load(s, mem_for(s), dw3), 1 << 16, phase, err=f"no answer to admin command {cmd.opcode:#x}")
    s = wait_cond(s, lambda s: mem_load(s, mem_for(s), dw3), 0xfffe0000, 0, timeout_ms=0, err=f"admin command {cmd.opcode:#x} failed")
    s = WREG32(s, nvme.NVME_REG_DBS + s.cfield(State.db_stride).load(), tail)
    return s.after(s.cfield(State.seq).store(seq + 1))
  return UOp.cond(s.cfield(State.err).load().eq(0), submit, s) # no command after one that failed

@uopfunc
def nvme_create_queue(s:UOp, qid:int) -> UOp:
  cq = nvme.struct_nvme_create_cq(opcode=nvme.nvme_admin_create_cq, cqid=qid, qsize=ENTRIES - 1, cq_flags=nvme.NVME_QUEUE_PHYS_CONTIG)
  sq = nvme.struct_nvme_create_sq(opcode=nvme.nvme_admin_create_sq, sqid=qid, qsize=ENTRIES - 1, sq_flags=nvme.NVME_QUEUE_PHYS_CONTIG, cqid=qid)
  return admin_submit(admin_submit(s, cq, s.cfield(State.cq).load()), sq, s.cfield(State.sq).load()).sink()
