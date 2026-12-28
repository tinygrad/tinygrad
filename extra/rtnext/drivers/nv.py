from __future__ import annotations
import ctypes, functools
from dataclasses import dataclass, replace
from typing import Any, Callable
from tinygrad.uop.ops import UOp, uopfunc
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.helpers import getbits
from tinygrad.runtime.autogen import pci, nv_regs
from tinygrad.runtime.support import c
from tinygrad.codegen.hcq2 import get_time_ms
from extra.rtnext.support.system import mem_load, mem_store, mem_copy, sleep, pci_cfg, pci_reset

# **** gpus: a chip is the template of the programs, all of it is known when they are compiled

PCI_IDS = {0x2b: "gb202", 0x2c: "gb202", 0x2d: "gb202", 0x2f: "gb202"} # by the high byte of the device id

@dataclass(frozen=True)
class NVReg:
  base:int; off:Any; fields:dict[str, tuple[int, int]] # noqa: E702

  @property
  def addr(self) -> int: return self.base + self.off
  def __getitem__(self, idx:int) -> NVReg: return replace(self, off=self.off(idx))
  def with_base(self, base:int) -> NVReg: return replace(self, base=base + self.base)
  def mask(self, *names) -> int:
    return functools.reduce(int.__or__, (((1 << (self.fields[nm][1] - self.fields[nm][0] + 1)) - 1) << self.fields[nm][0] for nm in names), 0)
  def encode(self, **fields) -> int: return functools.reduce(int.__or__, (value << self.fields[name][0] for name, value in fields.items()), 0)
  def decode(self, val) -> dict: return {name: getbits(val, start, end) for name, (start, end) in self.fields.items()}

@functools.cache
def regs_for(chip:str) -> dict[str, Any]: # a later header overrides the ones before it
  headers = [("nv_ref", "regs"), ("dev_fb", "tu102"), ("dev_gc6_island", "ga102"), ("dev_therm", "gb202"), ("dev_mmu", "gh100"), ("dev_gsp", "ga102"),
    ("dev_falcon_v4", "gh100"), ("dev_vm", "tu102"), ("dev_vm", "gh100"), ("dev_fsp_pri", "gh100"), ("dev_bus", "tu102")]
  regs = {k: v for name, arch in headers for k, v in getattr(getattr(nv_regs, name), arch).items()}
  return {k: NVReg(*v) if isinstance(v, tuple) else v for k, v in regs.items()}

# **** state: what the programs know only when they run. python reads it too

class State(c.Struct):
  _fields_ = [(name, ctypes.c_uint64) for name in ("err", "cfg", "wpr2", "vram_size", "bar0", "bar1", "bar3", "ids", "subsystem_ids", "revision",
    "fault")] + [("err_msg", ctypes.c_char * 64)]

# what the programs link to: the state of a gpu, and its registers
def state_for(host:str) -> UOp: return UOp.extern((ctypes.sizeof(State),), dtypes.uint8, host, "nv_state")
def mmio_for(s:UOp) -> UOp: return (m:=UOp.extern((1 << 22,), dtypes.uint32, s.device, "nv_mmio")).replace(arg=replace(m.arg, volatile=True))

# **** boot and finalization

@uopfunc
def nv_probe(s:UOp, chip:str) -> UOp: # a gpu that was not finalized has its wpr2 up, only a reset takes it down. No dma during the reset
  s, wpr2 = RREG32(s, regs_for(chip)["NV_PFB_PRI_MMU_WPR2_ADDR_HI"])
  s = s.after(s.cfield(State.wpr2).store(wpr2.cast(dtypes.uint64)))
  return UOp.cond(wpr2.ne(0), lambda s: nv_set_bus_master(s, chip, False), s).sink()

@uopfunc
def nv_set_bus_master(s:UOp, chip:str, enable:bool) -> UOp: # read back to flush
  cfg = s.cfield(State.cfg).load()
  s, cmd = pci_cfg(s, cfg, pci.PCI_COMMAND, 2)
  s, _ = pci_cfg(s, cfg, pci.PCI_COMMAND, 2, cmd | pci.PCI_COMMAND_MASTER if enable else cmd & ~pci.PCI_COMMAND_MASTER)
  return pci_cfg(s, cfg, pci.PCI_COMMAND, 2)[0].sink()

@uopfunc
def nv_wait_for_reset(s:UOp, chip:str) -> UOp:
  s = UOp.cond(s.cfield(State.wpr2).load().ne(0), lambda s: sleep(s, 0.1), s) # until the device can respond again
  s = s.after(nv_set_bus_master(s, chip, True))
  s = wait_reg(s, regs_for(chip)["NV_THERM_I2CS_SCRATCH"], 0xffffffff, 0xff, err="gpu is not ready after the reset")

  # Vram, and what the gsp wants to know about the pci device
  s, vram_mb = RREG32(s, regs_for(chip)["NV_PGC6_AON_SECURE_SCRATCH_GROUP_42"])
  s = s.after(s.cfield(State.vram_size).store(vram_mb.cast(dtypes.uint64) << 20))
  cfg, ids = s.cfield(State.cfg).load(), [(State.ids, pci.PCI_VENDOR_ID, 4), (State.subsystem_ids, pci.PCI_SUBSYSTEM_VENDOR_ID, 4)]
  for field, off, size in [*ids, (State.revision, pci.PCI_REVISION_ID, 1)]:
    s, val = pci_cfg(s, cfg, off, size)
    s = s.after(s.cfield(field).store(val.cast(dtypes.uint64)))

  # Bus addresses of the bars: bar 0 is 32 bit, the others are 64 bit
  for field, off in [(State.bar0, pci.PCI_BASE_ADDRESS_0), (State.bar1, pci.PCI_BASE_ADDRESS_1), (State.bar3, pci.PCI_BASE_ADDRESS_3)]:
    s, lo = pci_cfg(s, cfg, off, 4)
    s, hi = pci_cfg(s, cfg, off + 4, 4)
    addr = (lo & pci.PCI_BASE_ADDRESS_MEM_MASK).cast(dtypes.uint64)
    s = s.after(s.cfield(field).store(addr if off == pci.PCI_BASE_ADDRESS_0 else hi.cast(dtypes.uint64) << 32 | addr))
  return s.sink()

def nv_init(iface:Any):
  iface.run(nv_probe)
  if iface.state.wpr2: pci_reset(iface.name)
  iface.run(nv_wait_for_reset)

# **** access

def RREG32(s:UOp, reg:NVReg) -> tuple[UOp, UOp]: return mem_load(s, mmio_for(s), reg.addr // 4)

def WREG32(s:UOp, reg:NVReg, val:UOp|int=0, **fields) -> UOp: return mem_store(s, mmio_for(s), reg.addr // 4, val | reg.encode(**fields))

def WREG32_FIELD(s:UOp, reg:NVReg, **fields) -> UOp:
  s, val = RREG32(s, reg)
  return WREG32(s, reg, val & (~reg.mask(*fields) & 0xffffffff), **fields)

def wait_cond(s:UOp, cb:Callable, mask=0xffffffff, value:UOp|int|bool=True, timeout_ms=10000, err="") -> UOp: # may time out without err
  start, miss = get_time_ms(s), UOp.placeholder((1,), dtypes.bool, addrspace=AddrSpace.REG)
  loop = UOp.loop(next(UOp.unique_num), s, start)
  read, val = cb(s.after(loop))
  polled = miss.after(read).index(0).store((val if val.dtype is dtypes.bool else val & mask) != value)
  alive = s.after(polled).cfield(State.err).load().eq(0) & (get_time_ms(polled) - start < timeout_ms)
  s = s.after(polled.backedge(loop, miss.after(polled).index(0).load() & alive))
  if not err: return s

  # The first error stays, the waits after it do not wait
  failed = miss.after(s).index(0).load() & s.cfield(State.err).load().eq(0)
  msg = err.encode().ljust(State.err_msg.size, b"\0")
  return UOp.cond(failed, lambda s: mem_copy(s.after(s.cfield(State.err).store(1)), s.bitcast(dtypes.uint32), State.err_msg.offset, msg), s)

def wait_reg(s:UOp, reg:NVReg, mask:int, value:int, **kwargs) -> UOp:
  return wait_cond(s, lambda s: RREG32(s, reg), mask, value, **kwargs)
