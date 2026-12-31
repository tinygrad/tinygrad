from __future__ import annotations
import array, ctypes, functools
from dataclasses import replace
from typing import Any, cast
from tinygrad.uop.ops import UOp, uopfunc
from tinygrad.dtype import dtypes
from tinygrad.helpers import lo32, hi32, pad_bytes, getbits, getenv, fetch_fw, mv_address, ceildiv
from tinygrad.runtime.autogen import pci, libc
from tinygrad.runtime.autogen.am import am, fw
from tinygrad.runtime.support.memory import TLSFAllocator
from tinygrad.runtime.support.amd import RING_SIZE, AMDIP, AMDReg, import_module, import_soc
from tinygrad.runtime.support.system import PCIDevState, pci_bar, mem_load, mem_store, mem_copy, sleep, cfg_read, cfg_write, wait_cond

# **** gpus: an arch is the template of the programs, all of it is known when they are compiled

PCI_IDS = {0x744c: "gfx1100", 0x7480: "gfx1102", 0x7550: "gfx1201", 0x7551: "gfx1201", 0x7590: "gfx1200", 0x74a1: "gfx942", 0x75a0: "gfx950"}

VERSIONS:dict[str, dict[str, tuple[int, int, int]]] = {
  "gfx942": dict(gc=(9,4,3), sdma=(4,4,2), mp=(13,0,6), nbio=(7,9,0), hdp=(4,4,2), mmhub=(1,8,0), osssys=(4,4,2)),
  "gfx950": dict(gc=(9,5,0), sdma=(4,4,4), mp=(13,0,12), nbio=(7,9,1), hdp=(4,4,2), mmhub=(1,8,1), osssys=(4,4,2)),
  "gfx1100": dict(gc=(11,0,0), sdma=(6,0,0), mp=(13,0,0), nbio=(4,3,0), hdp=(6,0,0), mmhub=(3,0,0), osssys=(6,0,0)),
  "gfx1102": dict(gc=(11,0,2), sdma=(6,0,2), mp=(13,0,7), nbio=(4,3,1), hdp=(6,0,1), mmhub=(3,0,2), osssys=(6,0,2)),
  "gfx1200": dict(gc=(12,0,0), sdma=(7,0,0), mp=(14,0,2), nbio=(6,3,1), hdp=(7,0,0), mmhub=(4,1,0), osssys=(7,0,0)),
  "gfx1201": dict(gc=(12,0,1), sdma=(7,0,1), mp=(14,0,3), nbio=(6,3,1), hdp=(7,0,0), mmhub=(4,1,0), osssys=(7,0,0))}

# the register segments of every instance of an ip block. mi3xx has 4 aids, with 2 xccs and 4 sdmas each
MI3XX:dict[str, list[tuple[int, ...]]] = dict(
  gc=[(0x2000 + 0x10000 * xcc, 0xa000 + 0x10000 * xcc) for xcc in range(8)], mmhub=[(0x18000 + 0x20000 * aid,) for aid in range(4)],
  sdma=[(base + 0x20000 * aid,) for aid in range(4) for base in (0x1260, 0x1860, 0x19400, 0x19800)], hdp=[(0xf20,)], osssys=[(0x10a0,)],
  mp=[(0x16000,)], nbio=[(0x0, 0x14, 0xd20, 0xea0, 0x10400, 0x500000, 0x241b000, 0x2420000, 0x4040000)])
NAVI:dict[str, list[tuple[int, ...]]] = dict(
  gc=[(0x1260, 0xa000, 0x1c000, 0x2402c00)], mmhub=[(0x1a000, 0x2408800)], sdma=[(0x1260, 0xa000, 0x1c000, 0x2402c00)] * 2,
  hdp=[(0xf20, 0x240a400)], osssys=[(0x10a0, 0x240a000)], mp=[(0x16000, 0xdc0000, 0xe00000, 0xe40000, 0x243fc00)],
  nbio=[(0x0, 0x14, 0xd20, 0x10400, 0x241b000, 0x4040000)])

@functools.cache
def ips_for(arch:str, ip:str, ver:str="") -> list[AMDIP]: # an ip block by instance: the registers of each are its own. kfd says the version
  name = "nbif" if ip == "nbio" and arch.startswith("gfx12") else ip
  major, minor, rev = map(int, (ver or "%d.%d.%d" % VERSIONS[arch][ip]).split("."))
  return [AMDIP(name, (major, minor, rev), {0: bases}) for bases in (MI3XX if arch.startswith("gfx9") else NAVI)[ip]]
def ip_for(arch:str, ip:str, ver:str="") -> AMDIP: return ips_for(arch, ip, ver)[0]

MP1 = AMDIP("mp", (11, 0, 0), {0: (0x16000,)}) # the mailbox of the smu, the same on every arch
def smu_for(arch:str): return import_module("smu", VERSIONS[arch]["mp"])

# **** state: what the programs know only when they run. python reads it too

class State(PCIDevState):
  _fields_ = [(name, ctypes.c_uint64) for name in ("ret", "force_reset", "partial", "fault", "vram_size", "fb_base", "fb_end",
    "mc_base", "paddr_base", "hive", "tmr_size", "ih_rptr", "ih_wptr", "pf_status", "pf_addr", "ras", "msg1", # msg1: where the gpu sees it
    "sdma")] # its engines get rings

# what the programs link to: the state of a gpu. Its memory is where the state says
def state_for(host:str) -> UOp: return UOp.extern((ctypes.sizeof(State),), dtypes.uint8, host, "am_state")
def mmio_for(s:UOp) -> UOp: return pci_bar(s, 5, dtypes.uint32, 1 << 19, "am_mmio")
def vram_for(s:UOp) -> UOp: return pci_bar(s, 0, dtypes.uint32, 1 << 38, "am_vram")

# boot memory is the first 213MB of vram: a partial boot finds there what a full boot set up. The tmr is after it
VERSION = 0xA0000012
ROOT_PT, SYSTEM_PAGE, FAULT_PAGE, IH_RINGS, IH_RING_SIZE = 0x0, 0x1000, 0x2000, ((0x3000, 0x43000, ""), (0x44000, 0x84000, "_RING1")), 256 << 10
PSP_CMD, PSP_FENCE, PSP_RING, PSP_RING_SIZE, PSP_MSG1 = 0x85000, 0x86000, 0x87000, 0x10000, 0x100000
SMU_TABLE, MQDS, VRAM_USED, PAGE_TABLES, HOST_PTES = 0x97000, 0x9b000, 0xab000, 0x300000, 0x400000
SDMA_RINGS, RINGS = 8, 0x4400000 # the compute ring, then the sdma rings
QUEUE_PTRS = RINGS + (1 + SDMA_RINGS) * RING_SIZE # of a queue: its read pointer, its write pointer
QUEUE_EOP, TMR = QUEUE_PTRS + 0x1000, QUEUE_PTRS + 0x100000

# **** boot, finalization and recovery

# AM boot process:
# The GPU being passed can be in one of several states: 1. Not initialized. 2. Initialized by amdgpu. 3. Initialized by AM.
# The 1st and 2nd states require a full GPU setup since their states are unknown. The 2nd state also requires a mode1 reset to
# reinitialize all components.
#
# The 3rd state can be set up partially to optimize boot time. In this case, only the GFX and SDMA IPs need to be initialized.
# To enable this, AM uses a separate boot memory that is guaranteed not to be overwritten. This physical memory is utilized for
# all blocks that are initialized only during the initial AM boot.
# To determine if the GPU is in the third state, AM uses regSCRATCH_REG7 as a flag.
# To determine if the previous AM session finalized correctly, AM uses regSCRATCH_REG6 as a flag.
@uopfunc
def am_init_state(s:UOp, arch:str) -> UOp:
  gc = ip_for(arch, "gc")
  s = s.after(gmc_init_state(s, arch))

  # Boot state: am sets SCRATCH_REG7 to its version once booted, and SCRATCH_REG6 to 0 when finalized cleanly
  s, ver = RREG32(s, gc.regSCRATCH_REG7)
  s, fini = RREG32(s, gc.regSCRATCH_REG6)
  s, fault = RREG32(s, gmc_pf_status_reg(arch))
  # aqua (gc 9.5.0): full boot over live state can kill the fabric (power cycle recovers); partial boot+reset_mec is the deepest safe reset
  clean = UOp.const(True) if arch == "gfx950" else fini.eq(0) & fault.eq(0) & s.cfield(State.force_reset).load().eq(0)
  partial = ver.eq(VERSION) & clean
  return s.after(s.cfield(State.partial).store(partial.cast(dtypes.uint64))).sink()

# The blocks of a boot in order, a program and its args each: a host with no room for all of them runs one at a time
# A full boot sets up every block, a partial boot (of a gpu am booted and finalized) keeps the first ones
def am_init_blocks(arch:str, partial:bool) -> list[tuple]:
  full = [(am_reset,), (soc_init_hw,), (gmc_init_hw,), (ih_init_hw,), *psp_init_blocks(arch), (smu_init_hw,)]
  return ([] if partial else full) + [(gfx_init_hw,), (sdma_init_hw,), (am_late_init,)]

@uopfunc
def am_init(s:UOp, arch:str, blocks:list[tuple]) -> UOp: # the blocks in one program: it ends at the first that fails
  for init_hw, *args in blocks: s = UOp.cond(s.cfield(State.err).load().eq(0), lambda s: init_hw(s, arch, *args), s)
  return s.sink()

@uopfunc
def am_boot(s:UOp, arch:str) -> UOp: # of a gpu in any state, in one program: one that am booted and finalized keeps the first blocks
  s = s.after(am_init_state(s, arch))
  blocks, kept = am_init_blocks(arch, False), len(am_init_blocks(arch, True))
  s = UOp.cond(s.cfield(State.partial).load().eq(0), lambda s: am_init(s, arch, blocks[:-kept]), s)
  return s.after(am_init(s, arch, blocks[-kept:])).sink()

@uopfunc
def am_late_init(s:UOp, arch:str) -> UOp:
  gc, partial = ip_for(arch, "gc"), s.cfield(State.partial).load().ne(0)

  # Boot state for the next boot: the tmr size, the version, a session to finalize. Scratch registers are writable after gfx init
  s = UOp.cond(partial.logical_not(), lambda s: WREG32(s, gc.regSCRATCH_REG5, s.cfield(State.tmr_size).load()), s)
  s, tmr_size = RREG32(s, gc.regSCRATCH_REG5)
  s = s.after(s.cfield(State.tmr_size).store(tmr_size.cast(dtypes.uint64)))
  s = WREG32(s, gc.regSCRATCH_REG7, VERSION)
  s = WREG32(s, gc.regSCRATCH_REG6, 1)

  # Power and clocks
  if (watts:=getenv("AM_POWER_LIMIT", 0.0)) > 0: s = s.after(smu_set_power_limit(s, arch, watts))
  s = s.after(smu_set_clocks(s, arch, {"auto": None, "high": -1, "low": 0}[getenv("AM_PERF_LEVEL", "auto" if watts > 0 else "high")]))
  for set_clockgating_state in [soc_set_clockgating_state, gfx_set_clockgating_state]: s = s.after(set_clockgating_state(s, arch))

  # The address space is empty
  s = mem_copy(s, vram_for(s), ROOT_PT, bytes(0x1000))
  return gmc_flush_tlb(s, arch).sink()

@uopfunc
def am_setup_queues(s:UOp, arch:str) -> UOp:
  s = mem_copy(s, vram_for(s), QUEUE_PTRS, bytes(0x1000))
  for i in range(1 + min(len(ips_for(arch, "sdma")), SDMA_RINGS)):
    ptrs = VRAM[1] + QUEUE_PTRS + i * 16
    args = (VRAM[1] + RINGS + i * RING_SIZE, RING_SIZE, ptrs, ptrs + 8)
    if i == 0: s = s.after(gfx_setup_ring(s, arch, *args, VRAM[1] + QUEUE_EOP, 0x1000, 0))
    else: s = UOp.cond(s.cfield(State.sdma).load().ne(0), lambda s: sdma_setup_ring(s, arch, *args, i - 1), s)
  return s.sink()

@uopfunc
def am_fini(s:UOp, arch:str) -> UOp:
  for fini_hw in [sdma_fini_hw, gfx_dequeue_hqds]: s = s.after(fini_hw(s, arch))
  s = s.after(smu_set_clocks(s, arch, 0))
  dirty = s.cfield(State.fault).load() | s.cfield(State.err).load()
  return WREG32(s, ip_for(arch, "gc").regSCRATCH_REG6, dirty.cast(dtypes.uint32)).sink() # finalized, cleanly unless the gpu faulted

@uopfunc
def am_recover(s:UOp, arch:str) -> UOp:
  for recover_hw in [gfx_reset_mec, sdma_fini_hw, sdma_init_hw]: s = s.after(recover_hw(s, arch))
  return s.after(s.cfield(State.fault).store(s.cfield(State.err).load())).sink() # recovered, unless a block failed

@uopfunc
def am_reset(s:UOp, arch:str) -> UOp:
  # No dma during the reset. A gpu with a live sos and smu was set up: a mode1 reset makes it new
  s, cmd = RCFG(s, pci.PCI_COMMAND, 2)
  s = WCFG(s, pci.PCI_COMMAND, cmd & ~pci.PCI_COMMAND_MASTER, 2)
  s, sos = psp_sos_alive(s, arch)
  s = UOp.cond(sos, lambda s: smu_send_msg(s, arch, smu_for(arch).PPSMC_MSG_GetSmuVersion, timeout_ms=100, err=""), s)
  s, smu = RREG32(s, MP1.regMP1_SMN_C2PMSG_90)
  live, hive = sos & smu.ne(0), s.cfield(State.hive).load().ne(0)
  s = wait_cond(s, lambda s: (s, live & hive), value=False, timeout_ms=0, err="the hive is in a bad state, use extra/amdpci/hive_reset.py")
  s = UOp.cond(live & hive.logical_not(), lambda s: am_mode1_reset(s, arch), s)

  # The dma is back
  s, cmd = RCFG(s, pci.PCI_COMMAND, 2)
  return WCFG(s, pci.PCI_COMMAND, cmd | pci.PCI_COMMAND_MASTER, 2).sink()

@uopfunc
def am_mode1_reset(s:UOp, arch:str) -> UOp:
  # Quiesce first: mode1 reset over live engines can wedge the GPU until power cycled. Clocks of an am session go low, a timeout is fine
  s, ver = RREG32(s, ip_for(arch, "gc").regSCRATCH_REG7)
  s = s.after(gfx_dequeue_hqds(s, arch))
  s = UOp.cond(ver.eq(VERSION), lambda s: smu_set_clocks(s, arch, 0), s)
  s = s.after(s.cfield(State.err).store(0))
  for halt in [gfx_halt_engines, sdma_halt_engines]: s = s.after(halt(s, arch))
  s = sleep(s, 0.1)
  s = sleep(s.after(smu_mode1_reset(s, arch)), 0.5)

  # Config reads fail fast (0xffff) on a wedged gpu; mmio reads would hang until the root port completion timeout
  s = wait_cond(s, lambda s: RCFG(s, pci.PCI_VENDOR_ID, 2), value=0x1002, timeout_ms=2000, err="no return from mode1 reset, reboot required")
  return s.sink()

# **** access

def RCFG(s:UOp, off:int, size:int) -> tuple[UOp, UOp]: return cfg_read(s, off, size)

def WCFG(s:UOp, off:int, val:UOp|int, size:int) -> UOp: # read back to flush
  return RCFG(s.after(cfg_write(s, off, size, val)), off, size)[0]

def RREG32(s:UOp, reg:AMDReg) -> tuple[UOp, UOp]:
  if (addr:=reg.addr[0]) < mmio_for(s).max_numel(): return mem_load(s, mmio_for(s), addr)
  return mem_load(mem_store(s, mmio_for(s), 0x14, addr * 4), mmio_for(s), 0x15)

def WREG32(s:UOp, reg:AMDReg, val:UOp|int=0, **fields) -> UOp:
  val = val | reg.encode(**fields)
  if (addr:=reg.addr[0]) < mmio_for(s).max_numel(): return mem_store(s, mmio_for(s), addr, val)
  return mem_store(mem_store(s, mmio_for(s), 0x14, addr * 4), mmio_for(s), 0x15, val)

def WREG32_FIELD(s:UOp, reg:AMDReg, **fields) -> UOp:
  s, val = RREG32(s, reg)
  return WREG32(s, reg, val & (~reg.fields_mask(*fields) & 0xffffffff), **fields)

def WREG32_PAIR(s:UOp, lo:AMDReg, hi:AMDReg, val:UOp|int) -> UOp: return WREG32(WREG32(s, lo, lo32(val)), hi, hi32(val))

def WREG32_AID(s:UOp, reg:AMDReg, val:int, aid:int) -> UOp: # of another aid: BIF_BX0_PCIE_INDEX2, its HI and DATA2
  addr = reg.addr[0] * 4 + ((aid << 32 | 1 << 34) if aid > 0 else 0)
  s = mem_store(s, mmio_for(s), 0xe, lo32(addr))
  if hi32(addr) > 0: s = mem_store(s, mmio_for(s), 0x11, hi32(addr))
  s = mem_store(s, mmio_for(s), 0xf, val)
  return mem_store(s, mmio_for(s), 0x11, 0) if hi32(addr) > 0 else s

def wait_reg(s:UOp, reg:AMDReg, mask:int, value:int, **kwargs) -> UOp:
  return wait_cond(s, lambda s: RREG32(s, reg), mask, value, **kwargs)

# **** firmware: what psp loads, (types, blob) in the order it loads them

def fw_blob(name:str, *headers, versioned_header:str="") -> tuple: # a firmware blob and its headers
  blob = memoryview(bytearray(fetch_fw("amdgpu", name, fw.hashes[name])))
  if versioned_header:
    chdr = am.struct_common_firmware_header.from_address(mv_address(blob))
    headers += (getattr(am, f"{versioned_header}_v{chdr.header_version_major}_{chdr.header_version_minor}"),)
  return (blob, *[hdr.from_address(mv_address(blob)) for hdr in headers])

@functools.cache
def fw_sos(arch:str) -> dict[int, memoryview]: # the components the bootloader loads
  blob, hdr = fw_blob("psp_%d_%d_%d_sos.bin" % VERSIONS[arch]["mp"], versioned_header="struct_psp_firmware_header")
  count = hdr.psp_aux_fw_bin_index if hdr.header.header_version_minor == 1 else hdr.psp_fw_bin_count
  descs = (am.struct_psp_fw_bin_desc * count).from_address(ctypes.addressof(hdr.psp_fw_bin))
  return {d.fw_type: blob[(start:=d.offset_bytes + hdr.header.ucode_array_offset_bytes):start + d.size_bytes] for d in descs}

@functools.cache
def fw_smu(arch:str) -> memoryview:
  blob, hdr = fw_blob("smu_%d_%d_%d.bin" % VERSIONS[arch]["mp"], versioned_header="struct_smc_firmware_header")
  return blob[(start:=hdr.v1_0.header.ucode_array_offset_bytes):start + hdr.v1_0.header.ucode_size_bytes]

@functools.cache
def fw_gfx(arch:str, name:str) -> tuple:
  return fw_blob("gc_%d_%d_%d" % VERSIONS[arch]["gc"] + f"_{name.lower()}.bin", versioned_header="struct_gfx_firmware_header")

@functools.cache
def fw_ips(arch:str) -> list[tuple[list[int], memoryview]]:
  gc, ret = "gc_%d_%d_%d" % VERSIONS[arch]["gc"], []
  def add(blob:memoryview, off:int, size:int, *types:str): ret.append(([getattr(am, f"GFX_FW_TYPE_{t}") for t in types], blob[off:off+size]))

  # P2S table
  if arch == "gfx942":
    blob, hdr = fw_blob("smu_%d_%d_%d.bin" % VERSIONS[arch]["mp"], versioned_header="struct_smc_firmware_header")
    for table in (am.struct_smc_soft_pptable_entry * hdr.pptable_count).from_buffer(blob[hdr.pptable_entry_offset:]):
      if table.id == (__P2S_TABLE_ID_X:=0x50325358): add(blob, table.ppt_offset_bytes, table.ppt_size_bytes, "P2S_TABLE")

  # SDMA
  blob, hdr = fw_blob("sdma_%d_%d_%d.bin" % VERSIONS[arch]["sdma"], versioned_header="struct_sdma_firmware_header")
  off = hdr.header.ucode_array_offset_bytes
  if hdr.header.header_version_major == 1: add(blob, off, hdr.header.ucode_size_bytes, "SDMA0", "SDMA1", "SDMA2", "SDMA3")
  elif hdr.header.header_version_major == 2:
    add(blob, hdr.ctl_ucode_offset, hdr.ctl_ucode_size_bytes, "SDMA_UCODE_TH1")
    add(blob, off, hdr.ctx_ucode_size_bytes, "SDMA_UCODE_TH0")
  else: add(blob, off, hdr.ucode_size_bytes, "SDMA_UCODE_TH0")

  # PFP, ME, MEC: the code, then the jump table or the stack
  for name in ("PFP", "ME", "MEC") if arch.startswith("gfx12") else ("MEC",):
    blob, hdr = fw_gfx(arch, name)
    off = hdr.header.ucode_array_offset_bytes
    if hdr.header.header_version_major == 1:
      add(blob, off, hdr.header.ucode_size_bytes - hdr.jt_size * 4, f"CP_{name}")
      add(blob, off + hdr.jt_offset * 4, hdr.jt_size * 4, f"CP_{name}_ME1")
    else:
      add(blob, off, hdr.ucode_size_bytes, f"RS64_{name}")
      add(blob, hdr.data_offset_bytes, hdr.data_size_bytes, f"RS64_{name}_P0_STACK")

  # IMU
  if not arch.startswith("gfx9"):
    blob, hdr = fw_blob(f"{gc}_imu.bin", am.struct_imu_firmware_header_v1_0)
    add(blob, off:=hdr.header.ucode_array_offset_bytes, hdr.imu_iram_ucode_size_bytes, "IMU_I")
    add(blob, off + hdr.imu_iram_ucode_size_bytes, hdr.imu_dram_ucode_size_bytes, "IMU_D")

  # RLC
  headers = [getattr(am, f"struct_rlc_firmware_header_v2_{i}") for i in range(4)]
  blob, hdr0, hdr1, hdr2, hdr3 = fw_blob(f"{gc}_rlc.bin", *headers)
  minor, parts = hdr0.header.header_version_minor, []
  if minor == 1:
    parts += [(hdr1, "save_restore_list_cntl", "RLC_RESTORE_LIST_SRM_CNTL"), (hdr1, "save_restore_list_gpm", "RLC_RESTORE_LIST_GPM_MEM"),
              (hdr1, "save_restore_list_srm", "RLC_RESTORE_LIST_SRM_MEM")]
  if minor >= 2: parts += [(hdr2, "rlc_iram_ucode", "RLC_IRAM"), (hdr2, "rlc_dram_ucode", "RLC_DRAM_BOOT")]
  if minor == 3: parts += [(hdr3, "rlcp_ucode", "RLC_P"), (hdr3, "rlcv_ucode", "RLC_V")]
  for hdr, part, t in parts: add(blob, getattr(hdr, f"{part}_offset_bytes"), getattr(hdr, f"{part}_size_bytes"), t)
  add(blob, hdr0.header.ucode_array_offset_bytes, hdr0.header.ucode_size_bytes, "RLC_G")
  return ret

# **** soc

@uopfunc
def soc_init_hw(s:UOp, arch:str) -> UOp:
  nbio = ip_for(arch, "nbio")
  if arch.startswith("gfx9"):
    s = WREG32(s, nbio.regXCC_DOORBELL_FENCE, 0x0) # every xcc is alive
    for aid in range(1, 4): s = WREG32_AID(s, nbio.regXCC_DOORBELL_FENCE, nbio.regXCC_DOORBELL_FENCE.encode(shub_slv_mode=1), aid)
    s = WREG32(s, nbio.regBIFC_GFX_INT_MONITOR_MASK, 0x7ff)
    s = WREG32(s, nbio.regBIFC_DOORBELL_ACCESS_EN_PF, 0xfffff)
  else: s = WREG32_FIELD(s, nbio.regRCC_DEV0_EPF2_STRAP2, strap_no_soft_reset_dev0_f2=0x0)
  return WREG32(s, nbio.regRCC_DEV0_EPF0_RCC_DOORBELL_APER_EN, 0x1).sink()

def soc_set_clockgating_state(s:UOp, arch:str) -> UOp:
  if arch.startswith("gfx9"): return s
  return WREG32_FIELD(s, ip_for(arch, "hdp").regHDP_MEM_POWER_CTRL, atomic_mem_power_ctrl_en=1, atomic_mem_power_ds_en=1)

@uopfunc
def soc_doorbell_enable(s:UOp, arch:str, port:int, awid=0, awaddr_31_28_value=0, offset=0, size=0, aid=0) -> UOp:
  reg = getattr(ip_for(arch, "nbio"), f"{'regGDC_S2A0_S2A' if arch.startswith('gfx12') else 'regS2A'}_DOORBELL_ENTRY_{port}_CTRL")
  val = reg.encode(**{f"s2a_doorbell_port{port}_enable":1, f"s2a_doorbell_port{port}_awid":awid, f"s2a_doorbell_port{port}_range_size":size,
    f"s2a_doorbell_port{port}_awaddr_31_28_value":awaddr_31_28_value, f"s2a_doorbell_port{port}_range_offset":offset})
  return (WREG32_AID(s, reg, val, aid) if arch.startswith("gfx9") else WREG32(s, reg, val)).sink()

# **** gmc

@uopfunc
def gmc_init_state(s:UOp, arch:str) -> UOp:
  mm, gc = ip_for(arch, "mmhub"), ip_for(arch, "gc")

  # Vram, and its aperture in the memory controller
  s, vram_mb = mem_load(s, mmio_for(s), 0xde3)
  s, base = RREG32(s, mm.regMMMC_VM_FB_LOCATION_BASE)
  s, end = RREG32(s, mm.regMMMC_VM_FB_LOCATION_TOP)
  vram_size, fb_base, fb_end = [val.cast(dtypes.uint64) << shift for val, shift in [(vram_mb, 20), (base & 0xffffff, 24), (end & 0xffffff, 24)]]

  # A hive has multiple XGMI regions; single-node parts (like MI350P) may still program LFB_SIZE with region 0 only
  hive = paddr_base = UOp.const(0, dtypes.uint64)
  if arch.startswith("gfx9"):
    s, cntl = RREG32(s, gc.regGCMC_VM_XGMI_LFB_CNTL)
    s, size = RREG32(s, gc.regGCMC_VM_XGMI_LFB_SIZE)
    lfb = gc.regGCMC_VM_XGMI_LFB_CNTL.decode(cntl) | gc.regGCMC_VM_XGMI_LFB_SIZE.decode(size)
    hive = (lfb["pf_max_region"].ne(0) & lfb["pf_lfb_size"].ne(0)).cast(dtypes.uint64)
    paddr_base = lfb["pf_lfb_region"].cast(dtypes.uint64) * (lfb["pf_lfb_size"].cast(dtypes.uint64) << 24)

  fields = [(State.vram_size, vram_size), (State.fb_base, fb_base), (State.fb_end, fb_end), (State.hive, hive), (State.paddr_base, paddr_base),
            (State.mc_base, fb_base + paddr_base), (State.msg1, fb_base + paddr_base + PSP_MSG1)]
  return s.after(*[s.cfield(field).store(val) for field, val in fields]).sink()

def gmc_pf_status_reg(arch:str) -> AMDReg:
  return getattr(ip_for(arch, "gc"), f"regGCVM_L2_PROTECTION_FAULT_STATUS{'_LO32' if arch.startswith('gfx12') else ''}")

@uopfunc
def gmc_init_hw(s:UOp, arch:str, ip:str="mmhub") -> UOp:
  gfx9, mtype_uc = arch.startswith("gfx9"), import_soc(VERSIONS[arch]["gc"]).MTYPE_UC
  kinds = ['pde0', 'dummy_page', 'range', 'valid', 'read', 'write', 'execute']
  faults = {f'{x}_protection_fault_enable_{y}':1 for x in kinds for y in ['interrupt', 'default']}
  paddr_base = s.cfield(State.paddr_base).load()
  for hub in ips_for(arch, ip):
    def reg(name:str) -> AMDReg: return getattr(hub, f"reg{'MM' if ip == 'mmhub' else 'GC'}{name}")

    # Init system apertures, agp is disabled
    s = WREG32(s, reg("MC_VM_AGP_BASE"), 0)
    s = WREG32(s, reg("MC_VM_AGP_BOT"), 0xffffffffffff >> 24)
    s = WREG32(s, reg("MC_VM_AGP_TOP"), 0)
    s = WREG32(s, reg("MC_VM_SYSTEM_APERTURE_LOW_ADDR"), s.cfield(State.fb_base).load() >> 18)
    s = WREG32(s, reg("MC_VM_SYSTEM_APERTURE_HIGH_ADDR"), s.cfield(State.fb_end).load() >> 18)
    s = WREG32_PAIR(s, reg("MC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_LSB"), reg("MC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_MSB"),
                    (paddr_base + SYSTEM_PAGE) >> 12)
    s = WREG32_PAIR(s, reg("VM_L2_PROTECTION_FAULT_DEFAULT_ADDR_LO32"), reg("VM_L2_PROTECTION_FAULT_DEFAULT_ADDR_HI32"),
                    (paddr_base + FAULT_PAGE) >> 12)
    s = WREG32_FIELD(s, reg("VM_L2_PROTECTION_FAULT_CNTL2"), active_page_migration_pte_read_retry=1)

    # Init TLB and cache
    s = WREG32_FIELD(s, reg("MC_VM_MX_L1_TLB_CNTL"), enable_l1_tlb=1, system_access_mode=3, enable_advanced_driver_model=1,
      system_aperture_unmapped_access=0, mtype=mtype_uc)
    s = WREG32_FIELD(s, reg("VM_L2_CNTL"), enable_l2_cache=1, enable_default_page_out_to_system_memory=1,
      l2_pde0_cache_tag_generation_mode=0, pde_fault_classification=0, context1_identity_access_mode=1, identity_mode_fragment_size=0,
      enable_l2_fragment_processing=int(gfx9))
    s = WREG32_FIELD(s, reg("VM_L2_CNTL2"), invalidate_all_l1_tlbs=1, invalidate_l2_cache=1)
    s = WREG32(s, reg("VM_L2_CNTL3"), l2_cache_4k_associativity=1, l2_cache_bigk_associativity=1,
      bank_select=12 if gfx9 else 9, l2_cache_bigk_fragment_size=9 if gfx9 else 6)
    s = WREG32(s, reg("VM_L2_CNTL4"), l2_cache_4k_partition_count=1)
    if not gfx9: s = WREG32(s, reg("VM_L2_CNTL5"), walker_priority_client_id=0x1ff)

    # Context 0 is the page table of the memory manager. The identity aperture is disabled
    pairs = [("VM_CONTEXT0_PAGE_TABLE_START_ADDR", 0), ("VM_CONTEXT0_PAGE_TABLE_END_ADDR", 0x7fffffffffff >> 12),
      ("VM_CONTEXT0_PAGE_TABLE_BASE_ADDR", (paddr_base + ROOT_PT) | 1), ("VM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR", 0xfffffffff),
      ("VM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR", 0x0), ("VM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET", 0x0),
      *[(f"VM_INVALIDATE_ENG{eng}_ADDR_RANGE", 0x1fffffffff) for eng in range(18)]]
    for name, val in pairs: s = WREG32_PAIR(s, reg(f"{name}_LO32"), reg(f"{name}_HI32"), val)
    s = WREG32(s, reg("VM_CONTEXT0_CNTL"), 0x1800000, **faults, enable_context=1,
      page_table_depth=(2 if gfx9 else 3) - am.AMDGPU_VM_PDB2, page_table_block_size=9 if gfx9 else 0)
  return s.sink()

@uopfunc
def gmc_flush_hdp(s:UOp, arch:str) -> UOp:
  s, flush = RREG32(s, ip_for(arch, "nbio").regBIF_BX0_REMAP_HDP_MEM_FLUSH_CNTL)
  return mem_store(s, mmio_for(s), flush // 4, 0).sink()

@functools.cache # it runs on every unmap of host memory
@uopfunc
def gmc_flush_tlb(s:UOp, arch:str) -> UOp:
  s = s.after(gmc_flush_hdp(s, arch))
  inv = dict(per_vmid_invalidate_req=1, invalidate_l2_ptes=1, invalidate_l2_pde0=1, invalidate_l2_pde1=1, invalidate_l2_pde2=1, invalidate_l1_ptes=1)
  for gc in ips_for(arch, "gc"):
    s = WREG32(s, gc.regGCVM_INVALIDATE_ENG17_REQ, **inv)
    s = wait_reg(s, gc.regGCVM_INVALIDATE_ENG17_ACK, 0x1, 1, err="tlb flush timeout")

  # The mm hub shares the engine: hold its semaphore
  for mm in ips_for(arch, "mmhub"):
    s = wait_reg(s, mm.regMMVM_INVALIDATE_ENG17_SEM, 0x1, 1, err="mm tlb flush timeout")
    s = WREG32(s, mm.regMMVM_INVALIDATE_ENG17_REQ, **inv)
    s = wait_reg(s, mm.regMMVM_INVALIDATE_ENG17_ACK, 0x1, 1, err="tlb flush timeout")
    s = WREG32(s, mm.regMMVM_INVALIDATE_ENG17_SEM, 0x0)

    # Invalidate the reserved cache, read back to ensure the invalidation is complete
    if not arch.startswith("gfx9"):
      s = WREG32_FIELD(s, mm.regMMVM_L2_BANK_SELECT_RESERVED_CID2, reserved_cache_private_invalidation=1)
      s, _ = RREG32(s, mm.regMMVM_L2_BANK_SELECT_RESERVED_CID2)
  return s.sink()

def gmc_pte(arch:str, paddr_base:int, lv:int, paddr:int, table=False, align=0x1000, system=False, uncached=False, snooped=False) -> int:
  gfx9, gfx12, mtype = arch.startswith("gfx9"), arch.startswith("gfx12"), import_soc(VERSIONS[arch]["gc"]).MTYPE_UC if uncached else 0
  flags = am.AMDGPU_PTE_VALID | (am.AMDGPU_PTE_SYSTEM * system) | (am.AMDGPU_PTE_SNOOPED * snooped)
  flags |= (am.AMDGPU_PTE_MTYPE_VG10 if gfx9 else am.AMDGPU_PTE_MTYPE_GFX12 if gfx12 else am.AMDGPU_PTE_MTYPE_NV10)(0, mtype)

  # A page is an entry of the last level or a huge one. The ones that are aligned are one tlb fragment: 0 is 4KB, 1 is 8KB and so on
  if not table:
    flags |= am.AMDGPU_PTE_WRITEABLE | am.AMDGPU_PTE_READABLE | am.AMDGPU_PTE_EXECUTABLE | am.AMDGPU_PTE_FRAG(align.bit_length() - 13)
    if lv != am.AMDGPU_VM_PTB: flags |= am.AMDGPU_PDE_PTE_GFX12 if gfx12 else am.AMDGPU_PDE_PTE * (not gfx9 or lv != am.AMDGPU_VM_PDB0)
    elif gfx12: flags |= am.AMDGPU_PTE_IS_PTE
  elif gfx9: flags |= {am.AMDGPU_VM_PDB1: am.AMDGPU_PDE_BFS(0x9), am.AMDGPU_VM_PDB0: am.AMDGPU_PTE_TF}.get(lv, 0)
  return flags | (paddr + (0 if system else paddr_base))

def gmc_map_msg1(iface:Any, paddr:int) -> int: # msg1 in memory of the host: where a gpu that boots sees it. The GB of the bus it is in is one entry
  mem, pte = iface.bars[0].host.view(fmt='Q'), functools.partial(gmc_pte, iface.arch, iface.state.paddr_base)
  mem[(HOST >> 39) + ROOT_PT // 8] = pte(am.AMDGPU_VM_PDB2, PSP_MSG1, table=True)
  mem[PSP_MSG1 // 8] = pte(am.AMDGPU_VM_PDB1, paddr - paddr % (1 << 30), align=1 << 30, system=True, uncached=True)
  return HOST + paddr % (1 << 30)

# the address space never changes: all of the vram, cached and uncached, then a window for memory of the host
VRAM, HOST, HOST_SIZE = (0x200000000000, 0x300000000000), 0x400000000000, 32 << 30

@uopfunc
def gmc_init_tables(s:UOp, arch:str, host_size:int=HOST_SIZE) -> UOp: # the tables of gmc_init_pages, where every boot has them: the window is empty
  mem, pte = vram_for(s).bitcast(dtypes.uint64), functools.partial(gmc_pte, arch, s.cfield(State.paddr_base).load())
  gbs, mbs, pdb0 = ceildiv(host_size, 1 << 30), host_size >> 21, PAGE_TABLES + 3 * 0x1000
  for start, size in ((PAGE_TABLES, (3 + gbs) * 0x1000), (HOST_PTES, mbs * 0x1000)):
    s = s.after(UOp.ccall(libc.memset, mem.after(s).index(start // 8), 0, UOp.const(size, dtypes.uint64)))

  vram_gbs = ((s.cfield(State.vram_size).load() + (1 << 30) - 1) >> 30).cast(dtypes.int)
  for part, uncached in enumerate((False, True)):
    gb = UOp.range(vram_gbs, next(UOp.unique_num), dtype=dtypes.int)
    entry = pte(am.AMDGPU_VM_PDB1, gb.cast(dtypes.uint64) << 30, align=1 << 30, uncached=uncached)
    s = s.after(mem.after(s).index(PAGE_TABLES // 8 + part * 512 + gb).store(entry).end(gb))

  # a table of the window is 512 entries: of 2MB for each of its GBs, of 4KB for each of its 2MBs
  for lv, at, count, below in ((am.AMDGPU_VM_PDB1, PAGE_TABLES + 2 * 0x1000, gbs, pdb0), (am.AMDGPU_VM_PDB0, pdb0, mbs, HOST_PTES)):
    i = UOp.range(count, next(UOp.unique_num), dtype=dtypes.int)
    s = s.after(mem.after(s).index(at // 8 + i).store(pte(lv, i.cast(dtypes.uint64) * 0x1000 + below, table=True)).end(i))
  for part, va in enumerate((*VRAM, HOST)):
    root = pte(am.AMDGPU_VM_PDB2, UOp.const(PAGE_TABLES + part * 0x1000, dtypes.uint64), table=True)
    s = s.after(mem.after(s).index(ROOT_PT // 8 + (va >> 39)).store(root))
  return mem_store(s, vram_for(s), VRAM_USED // 4, 0).sink() # none of the vram is used

def gmc_vram(state:State, arch:str) -> TLSFAllocator: # the vram after boot memory and the tmr, less what the gpu keeps at its end
  phys = TLSFAllocator(state.vram_size - ((384 << 20) if arch.startswith("gfx9") else (64 << 20)) - TMR, base=TMR, block_size=0x1000)
  if not arch.startswith("gfx12"): assert phys.alloc(state.tmr_size, am.PSP_TMR_ALIGNMENT) == TMR
  return phys

def gmc_init_pages(iface:Any) -> tuple[TLSFAllocator, int]: # the free vram, and where the entries of the window are: one for each 4KB, in a row
  state, mem, pte = iface.state, iface.bars[0].host, functools.partial(gmc_pte, iface.arch, iface.state.paddr_base)
  phys = gmc_vram(state, iface.arch)

  # a table is 512 entries: of 1GB for each part of the address space, of 2MB for each GB of the window, of 4KB for each 2MB of it
  gbs, mbs, vram_gbs = ceildiv(iface.host_size, 1 << 30), iface.host_size >> 21, ceildiv(state.vram_size, 1 << 30)
  tables = phys.alloc((3 + gbs + mbs) * 0x1000)
  pdb0, ptb = tables + 3 * 0x1000, tables + (3 + gbs) * 0x1000
  parts = [[pte(am.AMDGPU_VM_PDB1, i << 30, align=1 << 30, uncached=uncached) for i in range(vram_gbs)] for uncached in (False, True)]
  parts += [[pte(am.AMDGPU_VM_PDB1, pdb0 + i * 0x1000, table=True) for i in range(gbs)]]
  words = array.array('Q', [x for part in parts for x in part + [0] * (512 - len(part))])
  words.extend([pte(am.AMDGPU_VM_PDB0, ptb + i * 0x1000, table=True) for i in range(mbs)] + [0] * (gbs * 512 - mbs))
  mem[tables:ptb + mbs * 0x1000] = words.tobytes() + bytes(mbs * 0x1000)
  for i, va in enumerate((*VRAM, HOST)): mem.view(ROOT_PT, 0x1000, fmt='Q')[va >> 39] = pte(am.AMDGPU_VM_PDB2, tables + i * 0x1000, table=True)
  return phys, ptb

# **** smu

@uopfunc
def smu_send_msg(s:UOp, arch:str, msg:int, param:UOp|int=0, timeout_ms=10000, err="smu message timeout", debug=False) -> UOp:
  resp, arg, msg_reg = [getattr(MP1, f"regMP1_SMN_C2PMSG_{i}") for i in ((54, 53, 75) if debug else (90, 82, 66))]
  s = WREG32(s, resp, 0)
  s = WREG32(s, arg, param)
  s = WREG32(s, msg_reg, msg)
  return wait_reg(s, resp, 0xffffffff, 1, timeout_ms=timeout_ms, err=err and f"{err} {msg:#x}").sink()

def smu_read(s:UOp, arch:str, msg:int, param:UOp|int) -> tuple[UOp, UOp]: # send a message, read the answer
  return RREG32(s.after(smu_send_msg(s, arch, msg, param)), MP1.regMP1_SMN_C2PMSG_82)

@uopfunc
def smu_query(s:UOp, arch:str, msg:int) -> UOp: # State.ret is the param, then the answer
  s, val = smu_read(s, arch, msg, s.cfield(State.ret).load().cast(dtypes.uint32))
  return s.after(s.cfield(State.ret).store(val.cast(dtypes.uint64))).sink()

@uopfunc
def smu_init_hw(s:UOp, arch:str) -> UOp:
  smu, table = smu_for(arch), s.cfield(State.mc_base).load() + SMU_TABLE
  s = s.after(smu_send_msg(s, arch, smu.PPSMC_MSG_SetDriverDramAddrHigh, hi32(table).cast(dtypes.uint32)))
  s = s.after(smu_send_msg(s, arch, smu.PPSMC_MSG_SetDriverDramAddrLow, lo32(table).cast(dtypes.uint32)))
  return smu_send_msg(s, arch, smu.PPSMC_MSG_EnableAllSmuFeatures).sink()

@uopfunc
def smu_mode1_reset(s:UOp, arch:str) -> UOp:
  if arch.startswith("gfx9"): return smu_send_msg(s, arch, smu_for(arch).PPSMC_MSG_GfxDriverReset, 1).sink()
  return smu_send_msg(s, arch, __DEBUGSMC_MSG_Mode1Reset:=2, debug=True).sink()

@uopfunc
def smu_set_soft_freq(s:UOp, arch:str, clk:int, lo:UOp|int, hi:UOp|int) -> UOp:
  s = s.after(smu_send_msg(s, arch, smu_for(arch).PPSMC_MSG_SetSoftMinByFreq, (clk << 16) | lo, timeout_ms=20, err=""))
  return (s if arch.startswith("gfx9") else smu_send_msg(s, arch, smu_for(arch).PPSMC_MSG_SetSoftMaxByFreq, (clk << 16) | hi)).sink()

@uopfunc
def smu_set_dpm_level(s:UOp, arch:str, clk:int, idx:UOp) -> UOp: # pin a clock to the frequency of a dpm level
  s, freq = smu_read(s, arch, smu_for(arch).PPSMC_MSG_GetDpmFreqByIndex, (clk << 16) | idx)
  return smu_set_soft_freq(s, arch, clk, freq & 0x7fffffff, freq & 0x7fffffff).sink()

@uopfunc
def smu_set_clocks(s:UOp, arch:str, level:int|None) -> UOp: # None: any frequency, a negative level counts from the top
  smu = smu_for(arch)
  for clk in [smu.PPCLK_UCLK, smu.PPCLK_FCLK, smu.PPCLK_SOCCLK] + ([smu.PPCLK_GFXCLK] if not arch.startswith("gfx9") else []):
    if level is None:
      s = s.after(smu_set_soft_freq(s, arch, clk, 0, 0xffff))
      continue
    s, levels = smu_read(s, arch, smu.PPSMC_MSG_GetDpmFreqByIndex, (clk << 16) | 0xff)
    idx = (levels & 0x7fffffff) + level if level < 0 else UOp.const(level, dtypes.uint32)
    s = UOp.cond((levels & 0x7fffffff).ne(0), lambda s: smu_set_dpm_level(s, arch, clk, idx), s)
  return s.sink()

@uopfunc
def smu_set_power_limit(s:UOp, arch:str, watts:float) -> UOp:
  return smu_send_msg(s, arch, smu_for(arch).PPSMC_MSG_SetPptLimit, max(int(round(watts)), 1)).sink()

def smu_aca_read_banks(iface:Any, ue:bool) -> list[list[int]]: # 16 registers of each bank, a register is two dwords
  if not hasattr(smu:=smu_for(iface.arch), 'PPSMC_MSG_QueryValidMcaCount'): return []
  count_msg, dump_msg = (smu.PPSMC_MSG_QueryValidMcaCount, smu.PPSMC_MSG_McaBankDumpDW) if ue else \
                        (smu.PPSMC_MSG_QueryValidMcaCeCount, smu.PPSMC_MSG_McaBankCeDumpDW)
  def query(msg:int, param:int) -> int:
    iface.state.ret = param
    iface.run(smu_query, msg)
    return iface.state.ret
  dwords = [[query(dump_msg, (bank << 16) | off) for off in range(0, 16 * 8, 4)] for bank in range(query(count_msg, 0))]
  return [[lo | (hi << 32) for lo, hi in zip(bank[0::2], bank[1::2])] for bank in dwords]

# **** gfx

@uopfunc
def gfx_init_hw(s:UOp, arch:str) -> UOp:
  gc = ip_for(arch, "gc")

  # Wait for RLC autoload to complete, then init the gc hub
  def autoload(s:UOp) -> tuple[UOp, UOp]:
    s, cp_stat = RREG32(s, gc.regCP_STAT)
    if arch.startswith("gfx9"): return s, cp_stat.eq(0)
    s, bootload = RREG32(s, gc.regRLC_RLCS_BOOTLOAD_STATUS)
    return s, cp_stat.eq(0) | (bootload & gc.regRLC_RLCS_BOOTLOAD_STATUS.fields_mask('bootload_complete')).eq(0)
  s = wait_cond(s, autoload, err="rlc autoload timeout")
  s = s.after(gmc_init_hw(s, arch, "gc"))

  # A partial boot resets the mec, a full boot sets up the gc and starts it
  partial = s.cfield(State.partial).load().ne(0)
  s = UOp.cond(partial, lambda s: gfx_reset_mec(s, arch), s)
  return UOp.cond(partial.logical_not(), lambda s: gfx_init_gc(s, arch), s).sink()

@uopfunc
def gfx_init_gc(s:UOp, arch:str) -> UOp:
  s, gcs, soc = s.after(gfx_config_mec(s, arch)), ips_for(arch, "gc"), import_soc(VERSIONS[arch]["gc"])

  # NOTE: Golden reg for gfx11. No values for this reg provided. The kernel just ors 0x20000000 to this reg.
  for gc in gcs:
    s, tcp_cntl = RREG32(s, gcs[0].regTCP_CNTL)
    s = WREG32(s, gc.regTCP_CNTL, tcp_cntl | 0x20000000)

  # Start the rlc
  for gc in gcs: s = WREG32(s, gc.regRLC_CNTL, 0x1)
  for gc in gcs: s = WREG32_FIELD(s, gc.regRLC_SRM_CNTL, srm_enable=1, auto_incr_addr=1)
  for gc in gcs: s = WREG32(s, gc.regRLC_SPM_MC_CNTL, 0xf)
  if not arch.startswith("gfx9"):
    s = s.after(soc_doorbell_enable(s, arch, port=0, awid=0x3, awaddr_31_28_value=0x3))
    s = s.after(soc_doorbell_enable(s, arch, port=3, awid=0x6, awaddr_31_28_value=0x3))

  for xcc, gc in enumerate(gcs):
    if arch.startswith("gfx9"):
      s = WREG32(s, gc.regGB_ADDR_CONFIG, 0x2a114042) # Golden value for mi300/mi350
      s = WREG32_FIELD(s, gc.regTCP_UTCL1_CNTL2, spare=1)
    s = WREG32_FIELD(s, gc.regGRBM_CNTL, read_timeout=0xff)

    # Apertures of every vmid: LDS 0x10000000'00000000 (4GB), Scratch 0x20000000'00000000 (4GB)
    for vmid in range(16):
      s = WREG32(s, gc.regGRBM_GFX_CNTL, vmid=vmid)
      s = WREG32(s, gc.regSH_MEM_CONFIG, **({'retry_disable':1} if arch.startswith("gfx9") else {'initial_inst_prefetch':3}),
        **({'f8_mode':1} if arch == "gfx942" else {}), address_mode=soc.SH_MEM_ADDRESS_MODE_64, alignment_mode=soc.SH_MEM_ALIGNMENT_MODE_UNALIGNED)
      s = WREG32(s, gc.regSH_MEM_BASES, shared_base=0x1, private_base=0x2)
    s = WREG32(s, gc.regGRBM_GFX_CNTL)

    # Doorbells of the mec
    s = WREG32(s, gc.regCP_MEC_DOORBELL_RANGE_LOWER, 0x100 * xcc)
    s = WREG32(s, gc.regCP_MEC_DOORBELL_RANGE_UPPER, 0x100 * xcc + 0xf8)

  # Start the mec, then set 1 partition on bare metal
  s = s.after(gfx_enable_mec(s, arch))
  if not arch.startswith("gfx9"): return s.sink()
  cmd = am.struct_psp_gfx_cmd_resp(cmd_id=am.GFX_CMD_ID_SRIOV_SPATIAL_PART)
  cmd.cmd.cmd_spatial_part.mode = 1
  return psp_ring_submit(s, arch, cmd).sink()

@uopfunc
def gfx_reset_mec(s:UOp, arch:str) -> UOp:
  s = s.after(gfx_dequeue_hqds(s, arch))

  # Soft reset the cp, gfx12+ uses mec_pipe0_reset
  if not arch.startswith("gfx12"):
    s = s.after(gfx_rlc_safe_mode(s, arch, enter=True))
    for gc in ips_for(arch, "gc"): s = WREG32(s, gc.regGRBM_SOFT_RESET, soft_reset_cp=1, soft_reset_cpc=1)
    s = sleep(s, 0.05)
    for gc in ips_for(arch, "gc"): s = WREG32(s, gc.regGRBM_SOFT_RESET, 0x0)
    s = s.after(gfx_rlc_safe_mode(s, arch, enter=False))
  s = s.after(gfx_config_mec(s, arch))
  return gfx_enable_mec(s, arch).sink()

@uopfunc
def gfx_setup_ring(s:UOp, arch:str, ring_addr:int, ring_size:int, rptr_addr:int, wptr_addr:int, eop_addr:int, eop_size:int, idx:int) -> UOp:
  gcs, pipe, queue, doorbell = ips_for(arch, "gc"), idx // 4, idx % 4, am.AMDGPU_NAVI10_DOORBELL_MEC_RING0
  mqd_t = {"gfx9": am.struct_v9_mqd, "gfx11": am.struct_v11_compute_mqd, "gfx12": am.struct_v12_compute_mqd}[arch[:-2]]
  for xcc, gc in enumerate(gcs):
    s = WREG32(s, gc.regGRBM_GFX_CNTL, meid=1, pipeid=pipe, queueid=queue)

    # The mqd of the queue, in vram and in the hqd registers
    mqd = mqd_t(header=0xC0310800, cp_hqd_pipe_priority=0x2, cp_hqd_queue_priority=0xf, cp_hqd_quantum=0x111,
      cp_hqd_persistent_state=gc.regCP_HQD_PERSISTENT_STATE.encode(preload_size=0x55, preload_req=1),
      cp_hqd_pq_base_lo=lo32(ring_addr>>8), cp_hqd_pq_base_hi=hi32(ring_addr>>8),
      cp_hqd_pq_rptr_report_addr_lo=lo32(rptr_addr), cp_hqd_pq_rptr_report_addr_hi=hi32(rptr_addr),
      cp_hqd_pq_wptr_poll_addr_lo=lo32(wptr_addr), cp_hqd_pq_wptr_poll_addr_hi=hi32(wptr_addr),
      cp_hqd_pq_doorbell_control=gc.regCP_HQD_PQ_DOORBELL_CONTROL.encode(doorbell_offset=doorbell*2, doorbell_en=1),
      cp_hqd_pq_control=gc.regCP_HQD_PQ_CONTROL.encode(rptr_block_size=5, unord_dispatch=0, queue_size=(ring_size//4).bit_length()-2),
      cp_hqd_ib_control=gc.regCP_HQD_IB_CONTROL.encode(min_ib_avail_size=0x3), cp_hqd_hq_status0=0x20004000,
      cp_mqd_control=gc.regCP_MQD_CONTROL.encode(priv_state=1), cp_hqd_vmid=0,
      cp_hqd_eop_base_addr_lo=lo32(eop_addr>>8), cp_hqd_eop_base_addr_hi=hi32(eop_addr>>8),
      cp_hqd_eop_control=gc.regCP_HQD_EOP_CONTROL.encode(eop_size=(eop_size//4).bit_length()-2),
      **({'compute_tg_chunk_size':1, 'compute_current_logic_xcc_id':xcc, 'cp_mqd_stride_size':0x1000} if arch.startswith("gfx9") else {}))
    for se in range(4 if arch.startswith("gfx9") else 8): setattr(mqd, f'compute_static_thread_mgmt_se{se}', 0xffffffff)
    mqd_paddr = MQDS + 0x1000 * (len(gcs) * queue + xcc)
    mqd_mc = s.cfield(State.mc_base).load() + mqd_paddr
    s = mem_copy(s, vram_for(s), mqd_paddr, bytes(mqd), [(mqd_t.cp_mqd_base_addr_lo.offset, mqd_mc)])
    words, first = memoryview(bytes(mqd)).cast('I')[0x80:], gc.regCP_MQD_BASE_ADDR
    for i in range(gc.regCP_HQD_PQ_WPTR_HI.offset + 1 - first.offset):
      reg = replace(first, offset=first.offset + i)
      s = WREG32(s, reg, [lo32(mqd_mc), hi32(mqd_mc)][i] if i < 2 else words[i])

    # Activate it
    s = WREG32(s, gc.regCP_HQD_ACTIVE, 0x1)
    s = s.after(gmc_flush_hdp(s, arch))
    s = WREG32(s, gc.regGRBM_GFX_CNTL)
  return s.sink()

@uopfunc
def gfx_set_clockgating_state(s:UOp, arch:str) -> UOp:
  gfx9 = arch.startswith("gfx9")
  if arch == "gfx1100": s = WREG32(s, ip_for(arch, "mmhub").regMM_ATC_L2_MISC_CG, enable=1, mem_ls_enable=1)
  s = s.after(gfx_rlc_safe_mode(s, arch, enter=True))
  for gc in ips_for(arch, "gc"):
    s = WREG32_FIELD(s, gc.regRLC_CGCG_CGLS_CTRL, cgcg_gfx_idle_threshold=0x36, cgcg_en=1, cgls_rep_compansat_delay=0xf, cgls_en=1)
    s = WREG32_FIELD(s, gc.regCP_RB_WPTR_POLL_CNTL, poll_frequency=0x100, idle_poll_count=0x90)
    s = WREG32_FIELD(s, gc.regCP_INT_CNTL, cntx_busy_int_enable=1, cntx_empty_int_enable=1, cmp_busy_int_enable=1)
    if not gfx9:
      s = WREG32_FIELD(s, gc.regSDMA0_RLC_CGCG_CTRL, cgcg_int_enable=1)
      s = WREG32_FIELD(s, gc.regSDMA1_RLC_CGCG_CTRL, cgcg_int_enable=1)
    feats = {'gfxip_mgls_override':0, 'gfxip_rep_fgcg_override':0} if gfx9 else {'perfmon_clock_state':1, 'gfxip_repeater_fgcg_override':0}
    s = WREG32_FIELD(s, gc.regRLC_CGTT_MGCG_OVERRIDE, **feats, gfxip_fgcg_override=0, grbm_cgtt_sclk_override=0,
      rlc_cgtt_sclk_override=0, gfxip_mgcg_override=0, gfxip_cgls_override=0, gfxip_cgcg_override=0)
  return gfx_rlc_safe_mode(s, arch, enter=False).sink()

@uopfunc
def gfx_rlc_safe_mode(s:UOp, arch:str, enter:bool) -> UOp:
  for gc in ips_for(arch, "gc"):
    s = WREG32(s, gc.regRLC_SAFE_MODE, message=int(enter), cmd=1)
    if enter: s = wait_reg(s, gc.regRLC_SAFE_MODE, 0x1, 0, err="rlc safe mode timeout")
  return s.sink()

@uopfunc
def gfx_enable_mec(s:UOp, arch:str) -> UOp:
  for gc in ips_for(arch, "gc"):
    if arch.startswith("gfx9"): s = WREG32(s, gc.regCP_MEC_CNTL, 0x0)
    else: s = WREG32_FIELD(s, gc.regCP_MEC_RS64_CNTL, mec_pipe0_reset=0, mec_pipe0_active=1, mec_halt=0)
  return sleep(s, 0.05).sink() # Wait for MEC to be ready

@uopfunc
def gfx_halt_engines(s:UOp, arch:str) -> UOp:
  for gc in ips_for(arch, "gc"):
    if arch.startswith("gfx9"): s = WREG32_FIELD(s, gc.regCP_MEC_CNTL, mec_me1_halt=1, mec_me2_halt=1)
    else: s = WREG32_FIELD(s, gc.regCP_MEC_RS64_CNTL, mec_halt=1)
  return s.sink()

@uopfunc
def gfx_config_mec(s:UOp, arch:str) -> UOp:
  if arch.startswith("gfx9"):
    for gc in ips_for(arch, "gc"):
      s = WREG32_FIELD(s, gc.regCP_MEC_CNTL, mec_invalidate_icache=1, mec_me1_pipe0_reset=1, mec_me2_pipe0_reset=1, mec_me1_halt=1,
                       mec_me2_halt=1)
    return s.sink()

  # The engines with a program counter to set: name, control register, engine register, me
  gc, engines = ip_for(arch, "gc"), [("PFP", "ME", "PFP", 0), ("ME", "ME", "ME", 0)] if arch.startswith("gfx12") else []
  for name, cntl, eng, me in [*engines, ("MEC", "MEC_RS64", "MEC_RS64", 1)]:
    hdr, cntl_reg, start = fw_gfx(arch, name)[1], getattr(gc, f"regCP_{cntl}_CNTL"), f"regCP_{eng}_PRGRM_CNTR_START"
    s = WREG32(s, gc.regGRBM_GFX_CNTL, meid=me)
    s = WREG32_PAIR(s, getattr(gc, start), getattr(gc, f"{start}_HI"), (hdr.ucode_start_addr_hi << 32 | hdr.ucode_start_addr_lo) >> 2)
    s = WREG32(s, gc.regGRBM_GFX_CNTL)
    for reset in (1, 0): s = WREG32_FIELD(s, cntl_reg, **{f"{name.lower()}_pipe0_reset": reset})
  return s.sink()

@uopfunc
def gfx_dequeue_hqd(s:UOp, arch:str, xcc:int) -> UOp:
  gc = ips_for(arch, "gc")[xcc]
  s = WREG32(s, gc.regCP_HQD_DEQUEUE_REQUEST, 0x2) # 1 - DRAIN_PIPE; 2 - RESET_WAVES
  s = WREG32(s, gc.regSPI_COMPUTE_QUEUE_RESET, 0x1)

  # the kernel tolerates a timeout too; a wedged wave of a faulted gpu can survive RESET_WAVES
  timeout_ms = s.cfield(State.fault).load().eq(0).where(UOp.const(10000, dtypes.uint32), UOp.const(100, dtypes.uint32))
  return wait_reg(s, gc.regCP_HQD_ACTIVE, 0x1, 0, timeout_ms=timeout_ms).sink()

@uopfunc
def gfx_dequeue_hqds(s:UOp, arch:str) -> UOp:
  for queue in range(2):
    for xcc, gc in enumerate(ips_for(arch, "gc")):
      s = WREG32(s, gc.regGRBM_GFX_CNTL, meid=1, queueid=queue)
      s, active = RREG32(s, gc.regCP_HQD_ACTIVE)
      s = UOp.cond(active & 1, lambda s: gfx_dequeue_hqd(s, arch, xcc), s)
  return WREG32(s, ip_for(arch, "gc").regGRBM_GFX_CNTL).sink()

# **** ih

@uopfunc
def ih_init_hw(s:UOp, arch:str) -> UOp:
  ih = ip_for(arch, "osssys")
  for ring, wptr, suf in IH_RINGS:
    ring_mc = s.cfield(State.mc_base).load() + ring
    s = WREG32_PAIR(s, getattr(ih, f"regIH_RB_BASE{suf}"), getattr(ih, f"regIH_RB_BASE_HI{suf}"), ring_mc >> 8)
    s = WREG32(s, getattr(ih, f"regIH_RB_CNTL{suf}"), mc_space=4, wptr_overflow_clear=1, rb_size=((IH_RING_SIZE//4)-1).bit_length(),
      mc_snoop=1, mc_ro=0, mc_vmid=0, **({'rb_full_drain_enable': 1} if suf else {'wptr_overflow_enable': 1, 'rptr_rearm': 1}))
    if not suf: s = WREG32_PAIR(s, ih.regIH_RB_WPTR_ADDR_LO, ih.regIH_RB_WPTR_ADDR_HI, s.cfield(State.mc_base).load() + wptr)
    s = WREG32(s, getattr(ih, f"regIH_RB_WPTR{suf}"), 0)
    s = WREG32(s, getattr(ih, f"regIH_RB_RPTR{suf}"), 0)
    s = WREG32(s, getattr(ih, f"regIH_DOORBELL_RPTR{suf}"), enable=0)

  if not arch.startswith("gfx9"):
    s = WREG32_FIELD(s, ih.regIH_STORM_CLIENT_LIST_CNTL, client18_is_storm_client=1)
    s = WREG32_FIELD(s, ih.regIH_INT_FLOOD_CNTL, flood_cntl_enable=1)
    s = WREG32_FIELD(s, ih.regIH_MSI_STORM_CTRL, delay=3)

  # toggle interrupts
  s = WREG32_FIELD(s, ih.regIH_RB_CNTL, rb_enable=1, enable_intr=1)
  return WREG32_FIELD(s, ih.regIH_RB_CNTL_RING1, rb_enable=1).sink()

@uopfunc
def ih_drain(s:UOp, arch:str) -> UOp: # what is new in the ring, the last page fault and the fatal errors go to the state, the gpu forgets them
  ih, gc, bif_reg = ip_for(arch, "osssys"), ip_for(arch, "gc"), ip_for(arch, "nbio").regBIF_BX0_BIF_DOORBELL_INT_CNTL
  s, rptr = RREG32(s, ih.regIH_RB_RPTR)
  s, wptr = RREG32(s, ih.regIH_RB_WPTR)
  wptr_fields = ih.regIH_RB_WPTR.decode(wptr)
  s = WREG32(s, ih.regIH_RB_RPTR, wptr_fields['offset'] % (IH_RING_SIZE // 4))

  # Clear an overflow
  def clear_overflow(s:UOp) -> UOp:
    s = WREG32_FIELD(s, ih.regIH_RB_WPTR, rb_overflow=0)
    for clear in (1, 0): s = WREG32_FIELD(s, ih.regIH_RB_CNTL, wptr_overflow_clear=clear)
    return s
  s = UOp.cond(wptr_fields['rb_overflow'].ne(0), clear_overflow, s)

  # The page fault
  s, status = RREG32(s, gmc_pf_status_reg(arch))
  s, addr_lo = RREG32(s, gc.regGCVM_L2_PROTECTION_FAULT_ADDR_LO32)
  s, addr_hi = RREG32(s, gc.regGCVM_L2_PROTECTION_FAULT_ADDR_HI32)
  s = UOp.cond(status.ne(0), lambda s: WREG32_FIELD(s, gc.regGCVM_L2_PROTECTION_FAULT_CNTL, clear_protection_fault_status_addr=1), s)

  # Fatal hardware errors
  s, bif = RREG32(s, bif_reg)
  cntlr, athub = [bif_reg.decode(bif)[f"ras_{name}_interrupt_status"] for name in ("cntlr", "athub_err_event")]
  clear = (cntlr << bif_reg.fields["ras_cntlr_interrupt_clear"][0]) | (athub << bif_reg.fields["ras_athub_err_event_interrupt_clear"][0])
  s = UOp.cond(clear.ne(0), lambda s: WREG32(s, bif_reg, clear), s)

  fields = [(State.ih_rptr, rptr), (State.ih_wptr, wptr_fields['offset']), (State.pf_status, status), (State.ras, cntlr | athub << 1)]
  s = s.after(*[s.cfield(field).store(val.cast(dtypes.uint64)) for field, val in fields])
  return s.after(s.cfield(State.pf_addr).store((addr_hi.cast(dtypes.uint64) << 32 | addr_lo) << 12)).sink()

@functools.cache
def ih_sources(arch:str) -> dict[int, dict[int, str]]: # the names of the sources of interrupts, by client
  def srcs(pref:str, ver:int) -> dict[int, str]:
    return {getattr(am, k): k[off+9:] for k in dir(am) if k.startswith(f'{pref}_{ver}') and (off:=k.find('__SRCID__')) != -1}
  if not arch.startswith("gfx9"): return {k: srcs('GFX', VERSIONS[arch]["gc"][0]) for k in (am.SOC21_IH_CLIENTID_GRBM_CP, am.SOC21_IH_CLIENTID_GFX)}
  gfx_clients = [am.SOC15_IH_CLIENTID_GRBM_CP, *[getattr(am, f'SOC15_IH_CLIENTID_SE{i}SH') for i in range(4)]]
  return {**{k: srcs('GFX', 9) for k in gfx_clients}, **{getattr(am, f'SOC15_IH_CLIENTID_SDMA{i}'): srcs('SDMA0', 4) for i in range(8)}}

def ih_interrupt_handler(iface:Any) -> list[str]: # print what the gpu interrupted for, and mark a fault. iface runs the programs of its gpu
  iface.run(ih_drain)
  report = list[str]()
  state, rptr, ring = iface.state, iface.state.ih_rptr, iface.bars[0].host.view(IH_RINGS[0][0], IH_RING_SIZE, fmt='I')
  clients = am.enum_soc21_ih_clientid if (soc21:=not iface.arch.startswith("gfx9")) else am.enum_soc15_ih_clientid
  while rptr != state.ih_wptr:
    entry = [ring[(rptr + i) % (IH_RING_SIZE // 4)] for i in range(8)]
    rptr = (rptr + 8) % (IH_RING_SIZE // 4)
    client, src, ring_id, vmid, vmid_type, pasid, node = \
      [getattr(am, f'SOC15_{n}_FROM_IH_ENTRY')(entry) for n in ['CLIENT_ID', 'SOURCE_ID', 'RING_ID', 'VMID', 'VMID_TYPE', 'PASID', 'NODEID']]
    ctx = [getattr(am, f'SOC15_CONTEXT_ID{i}_FROM_IH_ENTRY')(entry) for i in range(4)]
    src_name = ih_sources(iface.arch).get(client, {}).get(src, '')
    if src_name in {"SDMA_TRAP", "CP_EOP_INTR"}: continue
    report.append(f"IH ({rptr:#x}/{state.ih_wptr:#x}) client={clients.get(client)} src={src_name}({src}) "
                  f"ring={ring_id} vmid={vmid}({vmid_type}) pasid={pasid} node={node} ctx=[{', '.join(f'{x:#x}' for x in ctx)}]")
    if src_name == "SQ_INTERRUPT_ID":
      enc_type = getbits(ctx[1], 6, 7) if soc21 else getbits(ctx[0], 26, 27)
      err_type = getbits(ctx[0], 21, 24) if soc21 else getbits((ctx[0] & 0xfff) | ((ctx[0]>>16) & 0xf000) | ((ctx[1]<<16) & 0xff0000), 20, 23)
      err_info = f" ({['EDC_FUE', 'ILLEGAL_INST', 'MEMVIOL', 'EDC_FED'][err_type]})" if enc_type == 2 else ""
      report.append(f"sq_intr: {['auto', 'wave', 'error'][enc_type]}{err_info}")
      state.fault |= enc_type == 2
    else: state.fault = 1
  if state.pf_status:
    report.append(f"GCVM_L2_PROTECTION_FAULT_STATUS: {gmc_pf_status_reg(iface.arch).decode(state.pf_status)} {state.pf_addr:#x}")

  # Fatal hardware errors: dump the aca banks
  if state.ras:
    report.append(f"fatal hardware error detected: {'RAS_CNTLR ' * (state.ras & 1)}{'RAS_ATHUB_ERR_EVENT' * (state.ras >> 1)}")
    hwid_names = {v:k.removesuffix('_HWID') for k,v in vars(am).items() if k.endswith('_HWID') and isinstance(v, int)}
    for regs in smu_aca_read_banks(iface, ue=True) + smu_aca_read_banks(iface, ue=False):
      acatyp = 'Uncorrectable' if (regs[1] >> 61) & 1 and (regs[1] >> 57) & 1 else 'Correctable'
      hwname = f'{hwid_names.get((regs[5] >> 32) & 0xFFF, "")} ({(regs[5] >> 32) & 0xFFF:#03x})'
      report.append(f"{acatyp} ACA: {hwname} mcatype={(regs[5] >> 48) & 0xFFFF:#06x} regs=[{', '.join(f'{x:#x}' for x in regs)}]")
    state.fault = 1
  for msg in report: print(f"am {iface.name}: {msg}")
  return report

# **** sdma

def sdma_reg(arch:str, name:str, idx:int) -> AMDReg: # a register of an engine: an instance of the sdma block on mi3xx, a part of the gc on navi
  if arch.startswith("gfx9"): return getattr(ips_for(arch, "sdma")[idx], f"regSDMA_{name}")
  return getattr(ip_for(arch, "gc"), f"regSDMA{idx}_{name}")

@uopfunc
def sdma_init_hw(s:UOp, arch:str) -> UOp:
  gfx12 = arch.startswith("gfx12")
  for idx in range(len(ips_for(arch, "sdma"))):
    if not arch.startswith("gfx9"):
      s = WREG32_FIELD(s, sdma_reg(arch, "WATCHDOG_CNTL", idx), queue_hang_count=100) # 10s, 100ms per unit
      s = WREG32_FIELD(s, sdma_reg(arch, "UTCL1_CNTL", idx), resp_mode=3, redo_delay=9)
      s = WREG32_FIELD(s, sdma_reg(arch, "UTCL1_PAGE", idx), rd_l2_policy=2, wr_l2_policy=3, # rd=noa, wr=bypass
                       **({} if gfx12 else {'llc_noalloc':1}))
      s = WREG32_FIELD(s, sdma_reg(arch, "MCU_CNTL" if gfx12 else "F32_CNTL", idx), halt=0, **{"reset" if gfx12 else "th1_reset": 0})
    s = WREG32_FIELD(s, sdma_reg(arch, "CNTL", idx), trap_enable=1, **({'utc_l1_enable':1} if arch.startswith("gfx9") else {}))

  # Doorbells of the engines, in every aid on mi3xx
  doorbell = am.AMDGPU_NAVI10_DOORBELL_sDMA_ENGINE0 * 2
  if not arch.startswith("gfx9"): return soc_doorbell_enable(s, arch, port=2, awid=0xe, awaddr_31_28_value=0x3, offset=doorbell, size=20 * 2).sink()
  for idx in range(len(ips_for(arch, "sdma"))):
    port, awid, awaddr = [(1, 0xe, 0x1), (2, 0x8, 0x2), (5, 0x9, 0x8), (6, 0xa, 0x9)][idx % 4]
    entry = getattr(ip_for(arch, "nbio"), f"regDOORBELL0_CTRL_ENTRY_{idx + 1}")
    s = WREG32(s, entry, **{f"bif_doorbell{idx + 1}_range_size_entry": 20, f"bif_doorbell{idx + 1}_range_offset_entry": doorbell + idx * 20})
    s = s.after(soc_doorbell_enable(s, arch, port=port, awid=awid, awaddr_31_28_value=awaddr, offset=awid, size=4, aid=idx // 4))
  return s.sink()

def sdma_halt_engines(s:UOp, arch:str) -> UOp:
  if arch.startswith("gfx9"): return s
  for idx in range(len(ips_for(arch, "sdma"))):
    s = WREG32_FIELD(s, sdma_reg(arch, "MCU_CNTL" if arch.startswith("gfx12") else "F32_CNTL", idx), halt=1)
  return s

@uopfunc
def sdma_fini_hw(s:UOp, arch:str) -> UOp:
  queue, soft_reset = "GFX" if arch.startswith("gfx9") else "QUEUE0", ip_for(arch, "gc").regGRBM_SOFT_RESET
  for idx in range(len(ips_for(arch, "sdma"))):
    for name, field in [("RB_CNTL", "rb_enable"), ("IB_CNTL", "ib_enable"), ("DOORBELL", "enable"), ("DOORBELL_OFFSET", "offset")]:
      s = WREG32_FIELD(s, sdma_reg(arch, f"{queue}_{name}", idx), **{field: 0})
  if arch.startswith("gfx9"): return s.sink()
  s = WREG32(s, soft_reset, soft_reset_sdma0=1, soft_reset_sdma1=1)
  return WREG32(sleep(s, 0.01), soft_reset, 0x0).sink()

@uopfunc
def sdma_setup_ring(s:UOp, arch:str, ring_addr:int, ring_size:int, rptr_addr:int, wptr_addr:int, idx:int) -> UOp:
  queue, doorbell = "GFX" if arch.startswith("gfx9") else "QUEUE0", am.AMDGPU_NAVI10_DOORBELL_sDMA_ENGINE0 + idx * 0xA
  def reg(name:str) -> AMDReg: return sdma_reg(arch, f"{queue}_{name}", idx)

  s = s.after(gmc_flush_hdp(s, arch)) # it polls the write pointer, which is in vram
  s = WREG32(s, reg("MINOR_PTR_UPDATE"), 0x1)
  for name, val in [("RB_RPTR", 0), ("RB_WPTR", 0), ("RB_BASE", ring_addr >> 8)]: s = WREG32_PAIR(s, reg(name), reg(f"{name}_HI"), val)
  for name, val in [("RB_RPTR_ADDR", rptr_addr), ("RB_WPTR_POLL_ADDR", wptr_addr)]:
    s = WREG32_PAIR(s, reg(f"{name}_LO"), reg(f"{name}_HI"), val)
  s = WREG32_FIELD(s, reg("DOORBELL_OFFSET"), offset=doorbell * 2)
  s = WREG32_FIELD(s, reg("DOORBELL"), enable=1)
  s = WREG32(s, reg("MINOR_PTR_UPDATE"), 0x0)
  poll = {"gfx1100": {'f32_wptr_poll_enable':1}, "gfx942": {}, "gfx950": {}}.get(arch, {'mcu_wptr_poll_enable':1})
  s = WREG32(s, reg("RB_CNTL"), **poll, rb_vmid=0, rptr_writeback_enable=1, rptr_writeback_timer=4, rb_enable=1, rb_priv=1,
             rb_size=(ring_size//4).bit_length()-1)
  return WREG32_FIELD(s, reg("IB_CNTL"), ib_enable=1).sink()

# **** psp

PSP_CMD_BODY = am.struct_psp_gfx_cmd_resp.cmd.offset

def psp_reg(arch:str, idx:int) -> AMDReg: return getattr(ip_for(arch, "mp"), f"reg{'MPASP' if arch.startswith('gfx12') else 'MP0'}_SMN_C2PMSG_{idx}")

def psp_sos_alive(s:UOp, arch:str) -> tuple[UOp, UOp]:
  s, sos = RREG32(s, psp_reg(arch, 81))
  return s, sos.ne(0)

def psp_ring_submit(s:UOp, arch:str, cmd:am.struct_psp_gfx_cmd_resp, rows=()) -> UOp: # rows: words of cmd the program fills in
  # The command, and its frame in the ring at the wptr
  s, prev_wptr = RREG32(s, psp_reg(arch, 67))
  frame_t, mc_base = cast(Any, am.struct_psp_gfx_rb_frame), s.cfield(State.mc_base).load()
  s = mem_copy(s, vram_for(s), PSP_CMD, bytes(cmd), rows)
  s = mem_copy(s, vram_for(s), PSP_RING + prev_wptr.cast(dtypes.int64) * 4, bytes(frame_t()), [(frame_t.cmd_buf_addr_lo.offset, mc_base + PSP_CMD),
    (frame_t.fence_addr_lo.offset, mc_base + PSP_FENCE), (frame_t.fence_value.offset, prev_wptr + 1)])

  # Move the wptr, wait for the fence
  s = WREG32(s, psp_reg(arch, 67), prev_wptr + ctypes.sizeof(frame_t) // 4)
  s = wait_cond(s, lambda s: mem_load(s, vram_for(s), PSP_FENCE // 4), value=prev_wptr + 1, err="sos ring not responding")
  status = PSP_CMD + am.struct_psp_gfx_cmd_resp.resp.offset + cast(Any, am.struct_psp_gfx_resp).status.offset
  return wait_cond(s, lambda s: mem_load(s, vram_for(s), status // 4), value=0, timeout_ms=0, err=f"psp command {cmd.cmd_id:#x} failed")

def psp_init_blocks(arch:str) -> list[tuple]:
  # The bootloader takes the components of the sos from msg1, then the ring is created
  spl_key = am.PSP_FW_TYPE_PSP_SPL if arch.startswith("gfx12") else am.PSP_FW_TYPE_PSP_KDB
  components = [(am.PSP_FW_TYPE_PSP_KDB, am.PSP_BL__LOAD_KEY_DATABASE), (spl_key, am.PSP_BL__LOAD_TOS_SPL_TABLE),
    (am.PSP_FW_TYPE_PSP_SYS_DRV, am.PSP_BL__LOAD_SYSDRV), (am.PSP_FW_TYPE_PSP_SOC_DRV, am.PSP_BL__LOAD_SOCDRV),
    (am.PSP_FW_TYPE_PSP_INTF_DRV, am.PSP_BL__LOAD_INTFDRV), (am.PSP_FW_TYPE_PSP_DBG_DRV, am.PSP_BL__LOAD_DBGDRV),
    (am.PSP_FW_TYPE_PSP_RAS_DRV, am.PSP_BL__LOAD_RASDRV), (am.PSP_FW_TYPE_PSP_SOS, am.PSP_BL__LOAD_SOSDRV)]
  sos = fw_sos(arch)
  blocks:list[tuple] = [x for fw_type, compid in components if fw_type in sos for x in ((psp_prep_msg1, sos[fw_type]), (psp_load_sos, compid))]
  blocks += [(psp_init_ring,)]

  # The toc gives the tmr size, SMU fw should be loaded before TMR
  if (toc:=sos.get(am.PSP_FW_TYPE_PSP_TOC)) is not None: blocks += [(psp_prep_msg1, toc), (psp_load_toc, len(toc))]
  if not arch.startswith("gfx9"): blocks += [(psp_prep_msg1, smu:=fw_smu(arch)), (psp_load_ip_fw, am.GFX_FW_TYPE_SMU, len(smu))]
  if not arch.startswith("gfx12"): blocks += [(psp_setup_tmr,)]

  # Firmware of the other blocks, then the rlc starts with it
  blocks += [x for fw_types, blob in fw_ips(arch) for fw_type in fw_types for x in ((psp_prep_msg1, blob), (psp_load_ip_fw, fw_type, len(blob)))]
  if arch.startswith("gfx9"): blocks += [(psp_prep_msg1, rl:=sos[am.PSP_FW_TYPE_PSP_RL]), (psp_load_ip_fw, am.GFX_FW_TYPE_REG_LIST, len(rl))]
  else: blocks += [(psp_autoload_rlc,)]

  # A number is an arg of its command: one function, whatever it loads
  return [(fn, *[UOp.const(arg, dtypes.uint32) if isinstance(arg, int) else arg for arg in args]) for fn, *args in blocks]

@uopfunc
def psp_init_ring(s:UOp, arch:str) -> UOp:
  s = mem_copy(s, vram_for(s), PSP_FENCE, bytes(am.PSP_FENCE_BUFFER_SIZE))
  s = wait_cond(s, lambda s: psp_sos_alive(s, arch), err="sos failed to start")
  return psp_ring_create(s, arch).sink()

@uopfunc
def psp_autoload_rlc(s:UOp, arch:str) -> UOp:
  return psp_ring_submit(s, arch, am.struct_psp_gfx_cmd_resp(cmd_id=am.GFX_CMD_ID_AUTOLOAD_RLC)).sink()

@uopfunc
def psp_wait_for_bootloader(s:UOp, arch:str) -> UOp:
  return wait_reg(s, psp_reg(arch, 35), 0x80000000, 0x80000000, err="psp bootloader not ready").sink()

@uopfunc
def psp_prep_msg1(s:UOp, arch:str, data:memoryview) -> UOp: # only the copy, from the host: one that cannot reach msg1 moves it its own way
  assert len(data) <= am.PSP_1_MEG, f"msg1 buffer is too small {len(data):#x} > {am.PSP_1_MEG:#x}"
  # HACK: apple's memcpy requires 16-bytes alignment
  return mem_copy(s, vram_for(s), PSP_MSG1, pad_bytes(bytes(data) + b'\x00' * 4, 16), host=True).sink()

@uopfunc
def psp_load_sos(s:UOp, arch:str, compid:UOp) -> UOp: # the bootloader takes a component from msg1, unless the sos runs
  def load(s:UOp) -> UOp:
    s = s.after(gmc_flush_hdp(s, arch), psp_wait_for_bootloader(s, arch))
    s = WREG32(s, psp_reg(arch, 36), s.cfield(State.msg1).load() >> 20)
    s = WREG32(s, psp_reg(arch, 35), compid)
    return UOp.cond(compid.ne(am.PSP_BL__LOAD_SOSDRV), lambda s: s.after(psp_wait_for_bootloader(s, arch)), s)
  s, alive = psp_sos_alive(s, arch)
  return UOp.cond(alive.logical_not(), load, s).sink()

@uopfunc
def psp_ring_create(s:UOp, arch:str) -> UOp:
  # If the ring is already created, destroy it. There might be handshake issue with hardware which needs delay
  s, ring = RREG32(s, psp_reg(arch, 71))
  s = UOp.cond(ring.ne(0), lambda s: sleep(WREG32(s, psp_reg(arch, 64), am.GFX_CTRL_CMD_ID_DESTROY_RINGS), 0.02), s)

  # Wait until the sOS is ready, then create the ring
  s = wait_reg(s, psp_reg(arch, 64), 0x80000000, 0x80000000, err="sos not ready")
  s = WREG32_PAIR(s, psp_reg(arch, 69), psp_reg(arch, 70), s.cfield(State.mc_base).load() + PSP_RING)
  s = WREG32(s, psp_reg(arch, 71), PSP_RING_SIZE)
  s = sleep(WREG32(s, psp_reg(arch, 64), am.PSP_RING_TYPE__KM << 16), 0.02)
  return wait_reg(s, psp_reg(arch, 64), 0x8000FFFF, 0x80000000, err="sos ring not created").sink()

@uopfunc
def psp_load_ip_fw(s:UOp, arch:str, fw_type:UOp, size:UOp) -> UOp: # of what is in msg1
  cmd, ip_fw_t = am.struct_psp_gfx_cmd_resp(cmd_id=am.GFX_CMD_ID_LOAD_IP_FW), cast(Any, am.struct_psp_gfx_cmd_load_ip_fw)
  rows = [(0, s.cfield(State.msg1).load()), (ip_fw_t.fw_size.offset, size), (ip_fw_t.fw_type.offset, fw_type)]
  return psp_ring_submit(s.after(gmc_flush_hdp(s, arch)), arch, cmd, [(PSP_CMD_BODY + off, val) for off, val in rows]).sink()

@uopfunc
def psp_load_toc(s:UOp, arch:str, size:UOp) -> UOp: # TMR is the size the toc asks for
  cmd, toc_t = am.struct_psp_gfx_cmd_resp(cmd_id=am.GFX_CMD_ID_LOAD_TOC), cast(Any, am.struct_psp_gfx_cmd_load_toc)
  rows = [(PSP_CMD_BODY, s.cfield(State.msg1).load()), (PSP_CMD_BODY + toc_t.toc_size.offset, size)]
  s = psp_ring_submit(s.after(gmc_flush_hdp(s, arch)), arch, cmd, rows)
  s, tmr_size = mem_load(s, vram_for(s), (PSP_CMD + am.struct_psp_gfx_cmd_resp.resp.offset + cast(Any, am.struct_psp_gfx_resp).tmr_size.offset) // 4)
  return s.after(s.cfield(State.tmr_size).store(tmr_size.cast(dtypes.uint64))).sink()

@uopfunc
def psp_setup_tmr(s:UOp, arch:str) -> UOp:
  cmd, tmr_t = am.struct_psp_gfx_cmd_resp(cmd_id=am.GFX_CMD_ID_SETUP_TMR), cast(Any, am.struct_psp_gfx_cmd_setup_tmr)
  cmd.cmd.cmd_setup_tmr.bitfield.virt_phy_addr = 1
  if arch.startswith("gfx9"): return psp_ring_submit(s, arch, cmd).sink() # no toc, no tmr of ours
  mc_base, paddr_base, tmr_size = [s.cfield(field).load() for field in (State.mc_base, State.paddr_base, State.tmr_size)]
  return psp_ring_submit(s, arch, cmd, [(PSP_CMD_BODY + tmr_t.buf_phy_addr_lo.offset, mc_base + TMR),
    (PSP_CMD_BODY + tmr_t.system_phy_addr_lo.offset, paddr_base + TMR), (PSP_CMD_BODY + tmr_t.buf_size.offset, tmr_size.cast(dtypes.uint32))]).sink()
