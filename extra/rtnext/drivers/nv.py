from __future__ import annotations
import array, ctypes, functools, itertools, struct, time
from dataclasses import dataclass, replace
from typing import Any, Iterator
from tinygrad.uop.ops import UOp, uopfunc
from tinygrad.dtype import dtypes
from tinygrad.device import Buffer, host_of
from tinygrad.helpers import DEBUG, ceildiv, fetch, getenv, hi32, lo32, round_down, round_up
from tinygrad.runtime.autogen import pci, nv, nv_570 as nv_gpu, nv_regs
from tinygrad.runtime.support.elf import elf_loader
from tinygrad.runtime.support.memory import TLSFAllocator
from extra.rtnext.support.system import ErrorState, mem_load, mem_store, sleep, wait_cond, pci_cfg, pci_reset, host_paddrs

# **** gpus: a chip is the template of the programs, all of it is known when they are compiled

PCI_IDS = {0x22: "ga102", 0x24: "ga102", 0x25: "ga102", 0x26: "ad102", 0x27: "ad102", 0x28: "ad102", # by the high byte of the device id
           0x2b: "gb202", 0x2c: "gb202", 0x2d: "gb202", 0x2f: "gb202"}

# the classes of a chip: channel, compute, copy, decoder
CLASSES = {
  "ga102": (nv_gpu.AMPERE_CHANNEL_GPFIFO_A, nv_gpu.AMPERE_COMPUTE_B, nv_gpu.AMPERE_DMA_COPY_B, None),
  "ad102": (nv_gpu.AMPERE_CHANNEL_GPFIFO_A, nv_gpu.ADA_COMPUTE_A, nv_gpu.AMPERE_DMA_COPY_B, nv_gpu.NVC9B0_VIDEO_DECODER),
  "gb202": (nv_gpu.BLACKWELL_CHANNEL_GPFIFO_A, nv_gpu.BLACKWELL_COMPUTE_B, nv_gpu.BLACKWELL_DMA_COPY_B, nv_gpu.NVCFB0_VIDEO_DECODER)}

# mmu: the version, the entries of the root table, the shift of each table above the 512MB entries
MMU = {"ga102": (2, 4, (47, 38)), "ad102": (2, 4, (47, 38)), "gb202": (3, 2, (56, 47, 38))}

@dataclass(frozen=True)
class NVReg:
  base:int
  off:Any # a function of the index for an array
  fields:dict[str, tuple[int, int]]

  def __getitem__(self, idx:int) -> NVReg: return replace(self, off=self.off(idx))
  def with_base(self, base:int) -> NVReg: return replace(self, base=base + self.base)
  def encode(self, **fields) -> int: return functools.reduce(int.__or__, (value << self.fields[name][0] for name, value in fields.items()), 0)
  def mask(self, *names) -> int: return self.encode(**{name: (2 << (self.fields[name][1] - self.fields[name][0])) - 1 for name in names})

# the registers of a chip: a later header overrides the ones before it
COMMON_REGS = (nv_regs.nv_ref.regs, nv_regs.dev_gc6_island.ga102, nv_regs.dev_gsp.ga102, nv_regs.dev_fb.tu102, nv_regs.dev_vm.tu102,
               nv_regs.dev_bus.tu102, nv_regs.dev_mmu.tu102)
FALCON_REGS = (nv_regs.dev_falcon_v4.ga102, nv_regs.dev_riscv_pri.ga102, nv_regs.dev_fbif_v4.ga102, nv_regs.dev_falcon_second_pri.ga102,
               nv_regs.dev_sec_pri.ga102)
FSP_REGS = (nv_regs.dev_therm.gb202, nv_regs.dev_mmu.gh100, nv_regs.dev_falcon_v4.gh100, nv_regs.dev_vm.gh100, nv_regs.dev_fsp_pri.gh100)
REGS = {chip: {name: NVReg(*row) if isinstance(row, tuple) else row for header in (*COMMON_REGS, *headers) for name, row in header.items()}
        for chip, headers in (("ga102", FALCON_REGS), ("ad102", FALCON_REGS), ("gb202", FSP_REGS))}

# **** state: what the programs know only when they run. python reads it too

class State(ErrorState):
  _fields_ = [(name, ctypes.c_uint64) for name in ("cfg", "wpr2", "vram_size", "feat")] + [("pci_hdr", ctypes.c_uint32 * 16)]

# what the programs link to: the state of a gpu, and its registers
def state_for(host:str) -> UOp: return UOp.extern((ctypes.sizeof(State),), dtypes.uint8, host, "nv_state")
def mmio_for(s:UOp) -> UOp: return (m:=UOp.extern((1 << 22,), dtypes.uint32, s.device, "nv_mmio")).replace(arg=replace(m.arg, volatile=True))

# **** boot and finalization

@uopfunc
def nv_probe(s:UOp, chip:str) -> UOp: # a gpu that was not finalized has its wpr2 up, only a reset takes it down
  s, wpr2 = RREG32(s, REGS[chip]["NV_PFB_PRI_MMU_WPR2_ADDR_HI"])
  return s.after(s.cfield(State.wpr2).store(wpr2.cast(dtypes.uint64))).sink()

@uopfunc
def nv_init_state(s:UOp, chip:str) -> UOp:
  regs, cfg = REGS[chip], s.cfield(State.cfg).load()
  s, cmd = pci_cfg(s, cfg, pci.PCI_COMMAND, 2)
  s, _ = pci_cfg(s, cfg, pci.PCI_COMMAND, 2, cmd | pci.PCI_COMMAND_MASTER)
  if chip == "gb202": s = wait_cond(s, lambda s: RREG32(s, regs["NV_THERM_I2CS_SCRATCH"]), value=0xff, err="gpu is not ready after the reset")
  else: # the boot progress is readable once its mask says so
    s = wait_reg(s, regs["NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_PRIV_LEVEL_MASK"], "gpu is not up after the reset", read_protection_level0=1)
    s = wait_cond(s, lambda s: RREG32(s, regs["NV_PGC6_AON_SECURE_SCRATCH_GROUP_05"][0]), 0xff, 0xff, err="gpu is not ready after the reset")

  # Vram, and the header of the pci device: the gsp wants to know its ids and bars
  s, vram_mb = RREG32(s, regs["NV_PGC6_AON_SECURE_SCRATCH_GROUP_42"])
  s = s.after(s.cfield(State.vram_size).store(vram_mb.cast(dtypes.uint64) << 20))
  for i in range(16):
    s, word = pci_cfg(s, s.cfield(State.cfg).load(), i * 4, 4)
    s = mem_store(s, s.bitcast(dtypes.uint32), State.pci_hdr.offset // 4 + i, word)
  return s.sink()

def nv_init(iface:Any):
  iface.run(nv_probe)
  if iface.state.wpr2:
    pci_reset(iface.name)
    time.sleep(0.1) # until the device can respond again
  iface.run(nv_init_state)
  iface.vram, iface.host_ptes = mmu_init_pages(iface)
  iface.run(mmu_invalidate) # without a reset, the mmu still has the pages of the process before this one

  bars = struct.unpack_from("<IQQ", iface.state.pci_hdr, pci.PCI_BASE_ADDRESS_0) # bar 0 is 32 bit, bar 1 and bar 3 are 64 bit
  iface.bar_addrs = [addr & pci.PCI_BASE_ADDRESS_MEM_MASK for addr in bars]
  iface.handles, iface.rpc_seq, iface.chan_runlists, iface.fault = itertools.count(0xcf000000), itertools.count(), {}, False

  # The gsp reads its system info and registry from the queue when it starts, bar 1 is ours again when it is done
  iface.libos_args, wpr_meta = gsp_init_libos_args(iface), gsp_init_wpr_meta(iface)
  gsp_send_system_info(iface)
  if iface.chip == "gb202": iface.run(fsp_boot_gsp, fsp_cot_payload(iface, iface.libos_args, wpr_meta))
  else:
    speed_override = getenv("NV_OVERRIDE", 1) and (iface.state.pci_hdr[0] >> 16) in {0x2203,0x2204,0x2206,0x220a,0x2216,0x2684}
    fwsec, booter = falcon_fwsec_image(iface), falcon_booter_image(iface)
    iface.run(falcon_init_gsp, fwsec, speed_override)
    if needs_mid_reset:=speed_override and iface.state.feat != 0xffffffff: falcon_override_wpr_meta(iface, wpr_meta)
    iface.run(falcon_boot_gsp, booter, iface.libos_args, wpr_meta, needs_mid_reset, speed_override)
    if needs_mid_reset: return nv_init(iface)
  gsp_wait_resp(iface, nv.NV_VGPU_MSG_EVENT_GSP_INIT_DONE)
  iface.run(gsp_unblock_bar1)
  gsp_init_golden_image(iface)
  gsp_rm_alloc(iface, 0, nv_gpu.NV01_ROOT, nv_gpu.NV0000_ALLOC_PARAMETERS(), ROOT)

def nv_fini(iface:Any):
  params = nv.struct_NVOS00_PARAMETERS_v03_00(hRoot=ROOT, hObjectParent=ROOT, hObjectOld=ROOT)
  unloading = nv.rpc_unloading_guest_driver_v(bInPMTransition=0, bGc6Entering=0, newLevel=1 << 6) # fast unload
  gsp_rpc(iface, nv.NV_VGPU_MSG_FUNCTION_FREE, bytes(nv.rpc_free_v(params=params)))
  gsp_rpc(iface, nv.NV_VGPU_MSG_FUNCTION_UNLOADING_GUEST_DRIVER, bytes(unloading))

# **** access

def RREG32(s:UOp, reg:NVReg) -> tuple[UOp, UOp]: return mem_load(s, mmio_for(s), (reg.base + reg.off) // 4)

def WREG32(s:UOp, reg:NVReg, val:UOp|int=0, **fields) -> UOp: return mem_store(s, mmio_for(s), (reg.base + reg.off) // 4, val | reg.encode(**fields))

def WREG32_FIELD(s:UOp, reg:NVReg, **fields) -> UOp:
  s, val = RREG32(s, reg)
  return WREG32(s, reg, val & (~reg.mask(*fields) & 0xffffffff), **fields)

def WREG32_PAIR(s:UOp, lo:NVReg, hi:NVReg, val:UOp|int) -> UOp: return WREG32(WREG32(s, lo, lo32(val)), hi, hi32(val))

def wait_reg(s:UOp, reg:NVReg, err:str, timeout_ms=10000, **fields) -> UOp:
  return wait_cond(s, lambda s: RREG32(s, reg), reg.mask(*fields), reg.encode(**fields), timeout_ms, err)

# **** firmware and boot memory

FW_HASHES = {
  "ga102-gsp": "eb92d12eef04eafac12e31f50ebef097aa236cb389ac651496f8f12e38d1aadd",
  "ga102-bootloader": "82428f532240727e95bb3083fbaaba9b2cc7b937314323f2d546ce7245f27fad",
  "ad102-bootloader": "65ab2e6b6e0fca95365c4deac79a34582abcfeb15b6ae234138f22e7183118a8",
  "gb202-bootloader": "e5e505fb453bcd618a4966464aa601e97a1ced2b1d450cab5bcb69e4043dc7f2",
  "ga102-booter_load": "4497e3eff7e95c774b8a569d17b27c08c9650158d10b229d2be81cdcad9a085b",
  "ad102-booter_load": "8b293e19b637c5e22c87a2428d1c71bb13e0904e8a88ac6b3c6c1f2679c6e37a",
  "gb202-fmc": "e0950cdd16fe7045adbce11543f5b6d13146fca89e78158a9ab07d28dcbe576a"}

def nv_fw(name:str) -> bytes:
  url = f"https://github.com/tinygrad/open-gpu-kernel-modules/releases/download/firmware-570.190/{name}-570.190.bin"
  return fetch(url, subdir="fw", sha256=FW_HASHES[name]).read_bytes()

def vram_init(iface:Any, data:bytes, align=0x1000) -> int: # memory of the driver, it is never freed
  paddr = iface.vram.alloc(round_up(len(data), 0x1000), align)
  iface.bars[1].host[paddr:paddr + len(data)] = data
  return paddr

# **** mmu

# the address space never changes, one table of 512MB entries has all of it: the memory of the gsp, a window for memory of the host,
# all of the vram, all of the vram uncached. The tables above it have one entry each
GSP_RESERVED, HOST, HOST_SIZE, VRAM, VRAM_UNCACHED = 64 << 30, 96 << 30, 32 << 30, 128 << 30, 192 << 30

@uopfunc
def mmu_invalidate(s:UOp, chip:str) -> UOp:
  return WREG32(s, REGS[chip]["NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE"], all_va=1, all_pdb=1, sys_membar=1, trigger=1).sink()

def mmu_pte(chip:str, paddr:int, table=False, dual=False, system=False, uncached=False) -> int: # dual: 16 bytes, for big and small pages
  regs, ver, small = REGS[chip], MMU[chip][0], "_small" if dual else ""
  if not table:
    cache = {"pcf" if ver == 3 else "vol": int(uncached)}
    return regs[f"NV_MMU_VER{ver}_PTE"].encode(valid=1, address_sys=paddr >> 12, aperture=2 if system else 0, kind=6, **cache)
  fields = {f"address{small}": paddr >> 12, f"pcf{small}": 0b10} if ver == 3 else {f"address{small}_sys": paddr >> 12, "no_ats": 1}
  return regs[f"NV_MMU_VER{ver}_{'DUAL_' if dual else ''}PDE"].encode(**{f"aperture{small}": 1}, **fields)

def mmu_init_pages(iface:Any) -> tuple[TLSFAllocator, int]: # the free vram, and where the entries of the window are: one for each 4KB, in a row
  chip, upper, vram_size = iface.chip, len(MMU[iface.chip][2]), iface.state.vram_size
  huge, duals = upper * 512, (upper + 1) * 0x1000
  ptb = duals + (HOST_SIZE >> 29) * 0x1000
  end = ptb + (HOST_SIZE >> 21) * 0x1000

  # the first entry of each upper table, then the 512MB entries: tables of the window and pages of the vram
  entries = {i * 512: mmu_pte(chip, (i + 1) * 0x1000, table=True) for i in range(upper)}
  entries |= {huge + (HOST >> 29) + i: mmu_pte(chip, duals + i * 0x1000, table=True) for i in range(HOST_SIZE >> 29)}
  for page in range(0, vram_size, 512 << 20):
    entries[huge + ((VRAM + page) >> 29)] = mmu_pte(chip, page)
    entries[huge + ((VRAM_UNCACHED + page) >> 29)] = mmu_pte(chip, page, uncached=True)
  words = array.array('Q', [entries.get(i, 0) for i in range(duals // 8)]).tobytes()

  # the 2MB and 4KB entries of the window
  words += b"".join(mmu_pte(chip, table, table=True, dual=True).to_bytes(16, "little") for table in range(ptb, end, 0x1000))
  iface.bars[1].host[0:end] = words.ljust(end, b"\0")
  return TLSFAllocator(vram_size - (64 << 20) - end, base=end, block_size=0x1000), ptb # the tail is for the falcons

# **** falcon: the cores that start the gsp of ga102 and ad102. A register of a falcon is at the base of the falcon

GSP, SEC2 = 0x110000, 0x840000

@uopfunc
def falcon_reset(s:UOp, chip:str, base:int, riscv=False) -> UOp:
  regs = REGS[chip]
  engine = regs["NV_PGSP_FALCON_ENGINE" if base == GSP else "NV_PSEC_FALCON_ENGINE"]
  hwcfg2, bcr = regs["NV_PFALCON_FALCON_HWCFG2"].with_base(base), regs["NV_PRISCV_RISCV_BCR_CTRL"].with_base(base)
  s = sleep(WREG32(s, engine, reset=1), 0.1)
  s = WREG32(s, engine, reset=0)
  s = wait_reg(s, hwcfg2, "Scrubbing not completed", mem_scrubbing=0)
  if riscv: return WREG32(s, bcr, core_select=1, valid=0, brfetch=1).sink()

  # A falcon with a riscv core has to be told which of the two runs
  def select_falcon(s:UOp) -> UOp:
    s = WREG32(s, bcr, core_select=0)
    s = wait_reg(s, bcr, "RISCV core not booted", valid=1)
    s, chip_id = RREG32(s, regs["NV_PMC_BOOT_0"])
    return WREG32(s, regs["NV_PFALCON_FALCON_RM"].with_base(base), chip_id)
  s, cfg = RREG32(s, hwcfg2)
  s = UOp.cond((cfg & hwcfg2.mask("riscv")).ne(0), select_falcon, s)

  # Its dma goes to physical addresses, without a context
  s = WREG32_FIELD(s, regs["NV_PFALCON_FBIF_CTL"].with_base(base), allow_phys_no_ctx=1)
  return WREG32(s, regs["NV_PFALCON_FALCON_DMACTL"].with_base(base), 0x0).sink()

def falcon_start_cpu(s:UOp, chip:str, base:int) -> UOp: # through the alias when it is on
  cpuctl, alias = REGS[chip]["NV_PFALCON_FALCON_CPUCTL"].with_base(base), base + REGS[chip]["NV_PFALCON_FALCON_CPUCTL_ALIAS"]
  s, val = RREG32(s, cpuctl)
  aliased = (val & cpuctl.mask("alias_en")).ne(0)
  s = UOp.cond(aliased, lambda s: mem_store(s, mmio_for(s), alias // 4, cpuctl.encode(startcpu=1)), s)
  return UOp.cond(aliased.logical_not(), lambda s: WREG32(s, cpuctl, startcpu=1), s)

@uopfunc
def falcon_dma(s:UOp, chip:str, base:int, paddr:UOp, vaddr:UOp, code:int) -> UOp: # 256 bytes of the image, to the code or the data
  regs = REGS[chip]
  cmd = regs["NV_PFALCON_FALCON_DMATRFCMD"].with_base(base)
  s = wait_reg(s, cmd, "DMA does not progress", full=0)
  s = WREG32(s, regs["NV_PFALCON_FALCON_DMATRFMOFFS"].with_base(base), paddr)
  s = WREG32(s, regs["NV_PFALCON_FALCON_DMATRFFBOFFS"].with_base(base), vaddr)
  return WREG32(s, cmd, size=regs["NV_PFALCON_FALCON_DMATRFCMD_SIZE_256B"], imem=code, sec=code).sink()

@uopfunc
def falcon_execute_hs(s:UOp, chip:str, base:int, image:int, imem:tuple, dmem:tuple, brom:tuple, mailbox:int|None=None,
                      wait_for_feat:bool=False) -> UOp:
  regs = REGS[chip]
  s = s.after(falcon_reset(s, chip, base))
  # target=0 is FB (not in published headers)
  s = WREG32_FIELD(s, regs["NV_PFALCON_FBIF_TRANSCFG"].with_base(base)[0], target=0, mem_type=regs["NV_PFALCON_FBIF_TRANSCFG_MEM_TYPE_PHYSICAL"])

  cmd = regs["NV_PFALCON_FALCON_DMATRFCMD"].with_base(base)
  dma_base, dma_base1 = regs["NV_PFALCON_FALCON_DMATRFBASE"].with_base(base), regs["NV_PFALCON_FALCON_DMATRFBASE1"].with_base(base)
  for code, (off, paddr, vaddr, size) in ((1, imem), (0, dmem)):
    s = wait_reg(s, cmd, "DMA does not progress", full=0)
    s = WREG32_PAIR(s, dma_base, dma_base1, (image + off - vaddr) >> 8)
    chunk = UOp.range(ceildiv(size, 256), next(UOp.unique_num), dtype=dtypes.uint32)
    s = s.after(falcon_dma(s.after(chunk), chip, base, chunk * 256 + paddr, chunk * 256 + vaddr, code).end(chunk))
    s = wait_reg(s, cmd, "DMA does not complete", idle=1)

  # What the boot rom checks the signature with, and where the code starts
  pkc_off, engine_id, ucode_id = brom
  s = WREG32(s, regs["NV_PFALCON2_FALCON_BROM_PARAADDR"].with_base(base)[0], pkc_off)
  s = WREG32(s, regs["NV_PFALCON2_FALCON_BROM_ENGIDMASK"].with_base(base), engine_id)
  s = WREG32(s, regs["NV_PFALCON2_FALCON_BROM_CURR_UCODE_ID"].with_base(base), ucode_id)
  s = WREG32(s, regs["NV_PFALCON2_FALCON_MOD_SEL"].with_base(base), algo=regs["NV_PFALCON2_FALCON_MOD_SEL_ALGO_RSA3K"])
  s = WREG32(s, regs["NV_PFALCON_FALCON_BOOTVEC"].with_base(base), imem[2])
  mailbox0, mailbox1 = regs["NV_PFALCON_FALCON_MAILBOX0"].with_base(base), regs["NV_PFALCON_FALCON_MAILBOX1"].with_base(base)
  if mailbox is not None: s = WREG32_PAIR(s, mailbox0, mailbox1, mailbox)

  s = falcon_start_cpu(s, chip, base)
  if wait_for_feat: return wait_cond(s, lambda s: mem_load(s, mmio_for(s), 0x823804 // 4), value=0xffffffff, err="Firmware did not complete").sink()
  return wait_reg(s, regs["NV_PFALCON_FALCON_CPUCTL"].with_base(base), "not halted", halted=1).sink()

@uopfunc
def falcon_init_gsp(s:UOp, chip:str, fwsec:tuple, speed_override:bool) -> UOp:
  # The fwsec sets up the wpr2
  regs = REGS[chip]
  s = s.after(falcon_execute_hs(s, chip, GSP, *fwsec))
  s, wpr2 = RREG32(s, regs["NV_PFB_PRI_MMU_WPR2_ADDR_HI"])
  s = wait_cond(s, lambda s: (s, wpr2.ne(0)), timeout_ms=0, err="WPR2 is not initialized")
  if speed_override:
    s, feat = mem_load(s, mmio_for(s), 0x823804 // 4)
    s = s.after(s.cfield(State.feat).store(feat.cast(dtypes.uint64)))
  return s.sink()

@uopfunc
def falcon_boot_gsp(s:UOp, chip:str, booter:tuple, libos_args:int, wpr_meta:int, needs_mid_reset:bool, speed_override:bool) -> UOp:
  # The booter, on sec2, loads the gsp there and starts it
  regs = REGS[chip]
  s = s.after(falcon_reset(s, chip, GSP, riscv=True))
  s = WREG32_PAIR(s, regs["NV_PGSP_FALCON_MAILBOX0"], regs["NV_PGSP_FALCON_MAILBOX1"], libos_args)
  s = s.after(falcon_execute_hs(s, chip, SEC2, *booter, mailbox=wpr_meta, wait_for_feat=needs_mid_reset and chip == "ga102"))
  if needs_mid_reset: return s.sink()
  s = wait_cond(s, lambda s: RREG32(s, regs["NV_PFALCON_FALCON_MAILBOX0"].with_base(SEC2)), value=0, timeout_ms=0, err="Booter failed to execute")

  if speed_override:
    feat_regs = {0x82381c:0x88888888, 0x823820:0x8}
    for off, val in feat_regs.items(): s = mem_store(s, mmio_for(s), off // 4, val)
    for off, val in feat_regs.items():
      s = wait_cond(s, lambda s, off=off: mem_load(s, mmio_for(s), off // 4), value=val, timeout_ms=0, err="FEAT not latched")
    if chip == "ad102":
      s = wait_cond(s, lambda s: mem_load(s, mmio_for(s), 0x823818 // 4), mask=0x07ffffff, value=0, timeout_ms=0, err="FEAT not latched")

  s = WREG32(s, regs["NV_PFALCON_FALCON_OS"].with_base(GSP), 0x0)
  return wait_reg(s, regs["NV_PRISCV_RISCV_CPUCTL"].with_base(GSP), "GSP Core is not active", timeout_ms=0, active_stat=1).sink()

@uopfunc
def falcon_resume_gsp(s:UOp, chip:str, libos_args:int) -> UOp: # the gsp asks for it: sec2 starts the riscv core again
  regs = REGS[chip]
  s = s.after(falcon_reset(s, chip, GSP, riscv=True))
  s = WREG32_PAIR(s, regs["NV_PGSP_FALCON_MAILBOX0"], regs["NV_PGSP_FALCON_MAILBOX1"], libos_args)
  s = falcon_start_cpu(s, chip, SEC2)
  s = wait_reg(s, regs["NV_PGC6_BSI_SECURE_SCRATCH_14"], "SEC2 didn't hand off", boot_stage_3_handoff=1)
  mailbox = regs["NV_PFALCON_FALCON_MAILBOX0"].with_base(SEC2)
  return wait_cond(s, lambda s: RREG32(s, mailbox), value=0, timeout_ms=0, err="Falcon SEC2 failed to execute").sink()

# imem and dmem are the code and the data of an image: where they are in it, their physical and virtual address in the falcon, the size
def falcon_fwsec_image(iface:Any) -> tuple: # the firmware in the vbios that sets up the wpr2, with its command
  vbios, off, base_size = array.array('I', iface.bars[0].host.view(0x300000, 0x100000, fmt='I')[:]).tobytes(), 0, 0

  # The images of the vbios are in a row. The pointers count from the extension as if it was right after the base image
  while True:
    pci_data = off + struct.unpack_from("<H", vbios, off + nv.OFFSETOF_PCI_EXP_ROM_PCI_DATA_STRUCT_PTR)[0]
    code_type = vbios[pci_data + nv.OFFSETOF_PCI_DATA_STRUCT_CODE_TYPE]
    if code_type == nv.NV_BCRT_HASH_INFO_BASE_CODE_TYPE_VBIOS_EXT: break
    size = struct.unpack_from("<H", vbios, pci_data + nv.OFFSETOF_PCI_DATA_STRUCT_IMAGE_LEN)[0] * nv.PCI_ROM_IMAGE_BLOCK_SIZE
    if code_type == nv.NV_BCRT_HASH_INFO_BASE_CODE_TYPE_VBIOS_BASE: base_size = size
    off += size
  rom = off - base_size

  # The table of the falcon firmwares is one of the bit tokens
  bit = nv.BIT_HEADER_V1_00.from_buffer_copy(vbios, bit_off:=0x1b0)
  assert bit.Signature == 0x00544942, f"Invalid BIT header signature {bit.Signature:#x}"
  tokens = [nv.BIT_TOKEN_V1_00.from_buffer_copy(vbios, bit_off + bit.HeaderSize + i * bit.TokenSize) for i in range(bit.TokenEntries)]
  data_ptr = [token.DataPtr & 0xffff for token in tokens if token.TokenId == nv.BIT_TOKEN_FALCON_DATA and token.DataVersion == 2][-1]
  table = rom + nv.BIT_DATA_FALCON_DATA_V2.from_buffer_copy(vbios, data_ptr).FalconUcodeTablePtr
  hdr = nv.FALCON_UCODE_TABLE_HDR_V1.from_buffer_copy(vbios, table)
  ucodes = [nv.FALCON_UCODE_TABLE_ENTRY_V1.from_buffer_copy(vbios, table + hdr.HeaderSize + i * hdr.EntrySize) for i in range(hdr.EntryCount)]
  desc_off = rom + [ucode.DescPtr for ucode in ucodes if ucode.ApplicationID == nv.FALCON_UCODE_ENTRY_APPID_FWSEC_PROD][-1]

  # The descriptor, its signatures, then the image: the code and the data
  desc = nv.FALCON_UCODE_DESC_V3.from_buffer_copy(vbios, desc_off)
  image_off, data = desc_off + (desc.Hdr.vDesc >> 16), desc.IMEMLoadSize
  image = bytearray(vbios[image_off:image_off + round_up(desc.StoredSize, 256)])
  interfaces = nv.FALCON_APPLICATION_INTERFACE_HEADER_V1.from_buffer_copy(image, first:=data + desc.InterfaceOffset)
  entries = (nv.FALCON_APPLICATION_INTERFACE_ENTRY_V1 * interfaces.entryCount).from_buffer_copy(image, first + ctypes.sizeof(interfaces))
  mapper_off = [entry.dmemOffset for entry in entries if entry.id == nv.FALCON_APPLICATION_INTERFACE_ENTRY_ID_DMEMMAPPER][-1]

  # Patch the command (set up the frts region, 1MB before the last MB of the vram) and the last signature in
  read_vbios = nv.FWSECLIC_READ_VBIOS_DESC(version=0x1, size=ctypes.sizeof(nv.FWSECLIC_READ_VBIOS_DESC), flags=2)
  frts = nv.FWSECLIC_FRTS_REGION_DESC(version=0x1, size=ctypes.sizeof(nv.FWSECLIC_FRTS_REGION_DESC), frtsRegionSize=0x100, frtsRegionMediaType=2)
  frts.frtsRegionOffset4K = (iface.state.vram_size - 0x200000) >> 12
  cmd = bytes(nv.FWSECLIC_FRTS_CMD(readVbiosDesc=read_vbios, frtsRegionDesc=frts))
  mapper = nv.FALCON_APPLICATION_INTERFACE_DMEM_MAPPER_V3.from_buffer(image, data + mapper_off)
  mapper.init_cmd = 0x15
  image[(cmd_off:=data + mapper.cmd_in_buffer_offset):cmd_off + len(cmd)] = cmd
  image[(sig_off:=data + desc.PKCDataOffset):sig_off + 0x180] = vbios[image_off - 0x180:image_off]
  imem, dmem = (0, desc.IMEMPhysBase, desc.IMEMVirtBase, desc.IMEMLoadSize), (data, desc.DMEMPhysBase, 0, desc.DMEMLoadSize)
  return vram_init(iface, image), imem, dmem, (desc.PKCDataOffset, desc.EngineIdMask, desc.UcodeId)

def falcon_override_wpr_meta(iface:Any, wpr_meta:int):
  # unlock FEAT registers
  code = ([0xffffffff, 0x19c, 0xd44, 0x19c, 0x19c, 0x19c, 0x823804, 0x19c, 0x1fce, 0x19c, 0x19c, 0x0, 0x19c, 0x1101, 0x84c8, 0x8e18, 0x19c,
           0x84c8, 0x0, 0x19c, 0x1fce, 0x19c, 0x19c, 0xffbc, 0x19c, 0x5789, 0x19c, 0x19c, 0x19c, 0xd44, 0x19c, 0x19c, 0x19c, 0x3, 0x19c, 0x1fce,
           0x19c, 0x19c, 0x19c, 0x19c, 0xd52, 0x81ee, 0x19c, 0x19c, 0x19c, 0x19c] if iface.chip == "ga102" else
          [0xfffff0ff, 0x19c, 0x21b2, 0x19c, 0x19c, 0x19c, 0x1fa7cc, 0x19c, 0x33fc, 0x19c, 0x19c, 0xffffffff, 0x19c, 0x256f, 0x7a02, 0x9a0148,
           0x19c, 0x33fc, 0x19c, 0x19c, 0xffffffff, 0x19c, 0x256f, 0x7a02, 0x1fa7c4, 0x19c, 0x33fc, 0x19c, 0x19c, 0xffffffff, 0x19c, 0x256f,
           0x7a02, 0x823804, 0x19c, 0x33fc, 0x19c, 0x19c, 0x67b00001, 0x19c, 0x256f, 0x7a02, 0x19c, 0x19c, 0x31b5, 0x771e])
  desc = array.array('I', [7 if i == 0x1100 else 0x19c for i in range(0, 0xf948, 4)] + code).tobytes()
  desc_paddr = vram_init(iface, desc)

  meta_off, meta_size = wpr_meta - iface.bar_addrs[1], ctypes.sizeof(nv.GspFwWprMeta)
  meta = nv.GspFwWprMeta.from_buffer_copy(bytes(iface.bars[1].host[meta_off:meta_off + meta_size]))
  meta.sysmemAddrOfSignature, meta.sizeOfSignature = iface.bar_addrs[1] + desc_paddr, len(desc)
  iface.bars[1].host[meta_off:meta_off + meta_size] = bytes(meta)

def falcon_booter_image(iface:Any) -> tuple: # the firmware that loads the gsp, with its signature
  hdr = nv.struct_nvfw_bin_hdr.from_buffer_copy(fw:=nv_fw(f"{iface.chip}-booter_load"))
  hs = nv.struct_nvfw_hs_header_v2.from_buffer_copy(fw, hdr.header_offset)
  load = nv.struct_nvfw_hs_load_header_v2.from_buffer_copy(fw, hs.header_offset)
  app = nv.struct_nvfw_hs_load_header_v2_app.from_buffer_copy(fw, hs.header_offset + ctypes.sizeof(load))
  patch_loc, patch_sig, num_sig = [struct.unpack_from("<I", fw, off)[0] for off in (hs.patch_loc, hs.patch_sig, hs.num_sig)]

  image, sig, sig_size = bytearray(fw[hdr.data_offset:hdr.data_offset + hdr.data_size]), hs.sig_prod_offset + patch_sig, hs.sig_prod_size // num_sig
  image[patch_loc:patch_loc + sig_size] = fw[sig:sig + sig_size]
  imem, dmem = (app.offset, 0, app.offset, app.size), (load.os_data_offset, 0, 0, load.os_data_size)
  return vram_init(iface, image), imem, dmem, (0x10, 1, 3)

# **** fsp

@uopfunc
def fsp_boot_gsp(s:UOp, chip:str, payload:bytes) -> UOp:
  # All single-packets go to seid 0
  regs, msg = REGS[chip], struct.pack("II", (1 << 31) | (1 << 30), 0x7e | (0x10de << 8) | (nv.NVDM_TYPE_COT << 24)) + payload
  s = WREG32(s, regs["NV_PFSP_EMEMC"][0], aincw=1)
  for word in memoryview(msg).cast('I'): s = WREG32(s, regs["NV_PFSP_EMEMD"][0], word)
  s = WREG32(s, regs["NV_PFSP_QUEUE_TAIL"][0], len(msg) - 4)
  s = WREG32(s, regs["NV_PFSP_QUEUE_HEAD"][0], 0)

  def responded(s:UOp) -> tuple[UOp, UOp]:
    s, head = RREG32(s, regs["NV_PFSP_MSGQ_HEAD"][0])
    s, tail = RREG32(s, regs["NV_PFSP_MSGQ_TAIL"][0])
    return s, head.ne(tail)
  s = wait_cond(s, responded, err="fsp did not respond to the message")
  s, head = RREG32(WREG32(s, regs["NV_PFSP_EMEMC"][0], aincr=1), regs["NV_PFSP_MSGQ_HEAD"][0])
  s = WREG32(s, regs["NV_PFSP_MSGQ_TAIL"][0], head)
  return wait_reg(s, regs["NV_PFALCON_FALCON_HWCFG2"].with_base(GSP), "gsp is locked down", riscv_br_priv_lockdown=0).sink()

def fsp_cot_payload(iface:Any, libos_args:int, wpr_meta:int) -> bytes: # the fmc, the firmware that starts the gsp, and what it gets
  bar1, sections = iface.bar_addrs[1], {sh.name: sh.content for sh in elf_loader(nv_fw(f"{iface.chip}-fmc"))[1]}
  boot_args = nv.GSP_ACR_BOOT_GSP_RM_PARAMS(gspRmDescOffset=wpr_meta, target=nv.GSP_DMA_TARGET_COHERENT_SYSTEM, bIsGspRmBoot=True)
  boot_args.gspRmDescSize = ctypes.sizeof(nv.GspFwWprMeta)
  rm_args = nv.GSP_RM_PARAMS(bootArgsOffset=libos_args, target=nv.GSP_DMA_TARGET_COHERENT_SYSTEM)
  fmc_args = vram_init(iface, bytes(nv.GSP_FMC_BOOT_PARAMS(bootGspRmParams=boot_args, gspRmParams=rm_args)))
  cot = nv.NVDM_PAYLOAD_COT(version=0x2, size=ctypes.sizeof(nv.NVDM_PAYLOAD_COT), frtsVidmemOffset=0x1c00000, frtsVidmemSize=0x100000)
  cot.gspBootArgsSysmemOffset, cot.gspFmcSysmemOffset = bar1 + fmc_args, bar1 + vram_init(iface, sections["image"])
  for field, name in [(cot.hash384, "hash"), (cot.signature, "signature"), (cot.publicKey, "publickey")]:
    ctypes.memmove(field, sections[name], len(sections[name]))
  return bytes(cot)

# **** gsp

# memory of the host: a page of page addresses, the queue of commands, the queue of messages. A queue is a page of headers and 63 pages of entries,
# the read pointer of a queue is in the headers of the other one
ROOT, PRIV_ROOT, QUEUE_SIZE = 0xc1000000, 0xc1e00004, 0x40000
CMDQ, MSGQ, RPC_SIZE = 0x1000, 0x1000 + QUEUE_SIZE, 0x1000 + 2 * QUEUE_SIZE
WRITE_PTR, READ_PTR, QUEUE_PAGES = nv.msgqTxHeader.writePtr.offset, ctypes.sizeof(nv.msgqTxHeader), QUEUE_SIZE // 0x1000 - 1

@uopfunc
def gsp_kick(s:UOp, chip:str) -> UOp: return WREG32(s.after(s.barrier()), REGS[chip]["NV_PGSP_QUEUE_HEAD"][0], 0).sink()

@uopfunc
def gsp_unblock_bar1(s:UOp, chip:str) -> UOp: # bar 1 is the physical vram
  s = WREG32(s, REGS[chip]["NV_PBUS_BAR1_BLOCK"], mode=0, target=0, ptr=0)
  if chip == "gb202": s = WREG32(s, REGS[chip]["NV_VIRTUAL_FUNCTION_PRIV_FUNC_BAR1_BLOCK_LOW_ADDR"], mode=0, target=0, ptr=0)
  return s.sink()

@uopfunc
def gsp_poll_reg(s:UOp, chip:str, addr:int, mask:int, value:int) -> UOp: # on its own: the sequence has a hundred of the same
  err = f"Register {addr:#x} not equal to {value:#x} after polling"
  return wait_cond(s, lambda s: mem_load(s, mmio_for(s), addr // 4), mask, value, err=err).sink()

@uopfunc
def gsp_run_cpu_seq(s:UOp, chip:str, cmds:tuple[int, ...], libos_args:int) -> UOp: # what the gsp asks for while it boots
  words = iter(cmds)
  for op in words:
    args = [next(words) for _ in range((2, 3, 5, 1, 2, 0, 0, 0, 0)[op])]
    if op == 0x0: s = mem_store(s, mmio_for(s), args[0] // 4, args[1]) # reg write
    elif op == 0x1: # reg modify
      s, val = mem_load(s, mmio_for(s), args[0] // 4)
      s = mem_store(s, mmio_for(s), args[0] // 4, (val & (~args[2] & 0xffffffff)) | (args[1] & args[2]))
    elif op == 0x2: s = s.after(gsp_poll_reg(s, chip, *args[:3]))
    elif op == 0x3: s = sleep(s, args[0] / 1e6) # delay us
    elif op == 0x5: s = s.after(falcon_reset(s, chip, GSP))
    elif op == 0x6: s = falcon_start_cpu(s, chip, GSP)
    elif op == 0x7: s = wait_reg(s, REGS[chip]["NV_PFALCON_FALCON_CPUCTL"].with_base(GSP), "not halted", halted=1)
    elif op == 0x8: s = s.after(falcon_resume_gsp(s, chip, libos_args))
  return s.sink()

def gsp_send(iface:Any, func:int, msg:bytes):
  max_size = 16 * 0x1000 - ctypes.sizeof(nv.GSP_MSG_QUEUE_ELEMENT) - ctypes.sizeof(nv.rpc_message_header_v)
  msg, rest, seq = msg[:max_size], msg[max_size:], next(iface.rpc_seq)
  queue, write_ptr = iface.rpc.host.view(CMDQ + 0x1000, QUEUE_SIZE - 0x1000), iface.rpc.host.view(CMDQ + WRITE_PTR, 4, fmt='I')
  header = nv.rpc_message_header_v(header_version=3 << 24, signature=nv.NV_VGPU_MSG_SIGNATURE_VALID, function=func, sequence=seq)
  header.length = ctypes.sizeof(header) + len(msg)
  header.rpc_result = header.rpc_result_private = nv.NV_VGPU_MSG_RESULT_RPC_PENDING

  elem = nv.GSP_MSG_QUEUE_ELEMENT(elemCount=ceildiv(ctypes.sizeof(nv.GSP_MSG_QUEUE_ELEMENT) + header.length, 0x1000), seqNum=seq)
  record = (bytes(header) + msg).ljust(elem.elemCount * 0x1000 - ctypes.sizeof(elem), b"\0")
  checksum = functools.reduce(int.__xor__, array.array('Q', bytes(elem) + record))
  elem.checkSum = hi32(checksum) ^ lo32(checksum)

  pages = bytes(elem) + record
  for i in range(elem.elemCount):
    queue[(page:=(write_ptr[0] + i) % QUEUE_PAGES * 0x1000):page + 0x1000] = pages[i * 0x1000:(i + 1) * 0x1000]
  write_ptr[0] = (write_ptr[0] + elem.elemCount) % QUEUE_PAGES
  iface.run(gsp_kick)
  if rest: gsp_send(iface, nv.NV_VGPU_MSG_FUNCTION_CONTINUATION_RECORD, rest)

def gsp_read_msgs(iface:Any) -> Iterator[tuple[int, bytes]]:
  queue, read_ptr = iface.rpc.host.view(MSGQ + 0x1000, QUEUE_SIZE - 0x1000), iface.rpc.host.view(CMDQ + READ_PTR, 4, fmt='I')
  while read_ptr[0] != iface.rpc.host.view(MSGQ + WRITE_PTR, 4, fmt='I')[0]:
    record = bytes(queue[(off:=read_ptr[0] * 0x1000):]) + bytes(queue[:off]) # a record may wrap
    elem = nv.GSP_MSG_QUEUE_ELEMENT.from_buffer_copy(record)
    header = nv.rpc_message_header_v.from_buffer_copy(record, elem_size:=ctypes.sizeof(elem))
    msg = record[elem_size + ctypes.sizeof(header):elem_size + header.length]
    read_ptr[0] = (read_ptr[0] + elem.elemCount) % QUEUE_PAGES

    name = nv.rpc_fns.get(header.function, nv.rpc_events.get(header.function, f"ev:{header.function:x}"))
    if DEBUG >= 3: print(f"nv {iface.name}: in RPC: {name}, res:{header.rpc_result:#x}")
    if header.function == nv.NV_VGPU_MSG_EVENT_GSP_RUN_CPU_SEQUENCER:
      seq = nv.rpc_run_cpu_sequencer_v17_00.from_buffer_copy(msg)
      iface.run(gsp_run_cpu_seq, struct.unpack_from(f"{seq.cmdIndex}I", msg, ctypes.sizeof(seq)), iface.libos_args)
    if header.function == nv.NV_VGPU_MSG_EVENT_OS_ERROR_LOG: print(f"nv {iface.name}: GSP LOG: {msg[12:].rstrip(bytes(1)).decode('utf-8')}")
    if header.function in (nv.NV_VGPU_MSG_EVENT_OS_ERROR_LOG, nv.NV_VGPU_MSG_EVENT_MMU_FAULT_QUEUED): iface.fault = True
    if header.rpc_result != 0: raise RuntimeError(f"RPC call {name} failed with result {header.rpc_result}")
    yield header.function, msg

def gsp_wait_resp(iface:Any, func:int) -> bytes:
  start = time.perf_counter()
  while time.perf_counter() - start < 10:
    for msg_func, msg in gsp_read_msgs(iface):
      if msg_func == func: return msg
  raise RuntimeError(f"Timeout waiting for RPC response for command {func}")

def gsp_rpc(iface:Any, func:int, msg:bytes) -> bytes:
  gsp_send(iface, func, msg)
  return gsp_wait_resp(iface, func)

def gsp_rm_alloc(iface:Any, parent:int, clss:int, params:Any=None, client:int=PRIV_ROOT) -> int:
  gpfifo_class, compute_class, _, viddec_class = CLASSES[iface.chip]
  if clss == gpfifo_class:
    instance, methods = vram_init(iface, bytes(0x1000)), vram_init(iface, bytes(0x5000))
    params.ramfcMem = nv_gpu.NV_MEMORY_DESC_PARAMS(base=instance, size=0x200, addressSpace=2)
    params.instanceMem = nv_gpu.NV_MEMORY_DESC_PARAMS(base=instance, size=0x1000, addressSpace=2)
    params.mthdbufMem = nv_gpu.NV_MEMORY_DESC_PARAMS(base=methods, size=0x5000, addressSpace=2)
    if client == ROOT:
      params.errorNotifierMem = nv_gpu.NV_MEMORY_DESC_PARAMS(size=0xecc)
      params.userdMem = nv_gpu.NV_MEMORY_DESC_PARAMS(base=params.hUserdMemory[0] + params.userdOffset[0], size=0x400, addressSpace=2)

  data = bytes(params) if params is not None else b""
  args = nv.rpc_gsp_rm_alloc_v(hClient=client, hParent=parent, hObject=(obj:=next(iface.handles)), hClass=clss, paramsSize=len(data))
  gsp_rpc(iface, nv.NV_VGPU_MSG_FUNCTION_GSP_RM_ALLOC, bytes(args) + data)

  if clss == nv_gpu.NV01_DEVICE_0: iface.device = obj
  if clss == nv_gpu.NV20_SUBDEVICE_0: iface.subdevice = obj
  if clss == gpfifo_class: # the decoders are 10 engines later in the info
    engine = params.engineType + 10 if params.engineType >= nv_gpu.NV2080_ENGINE_TYPE_NVDEC0 else params.engineType
    iface.chan_runlists[obj] = iface.runlists.get(engine, 0)
  if clss == nv_gpu.FERMI_VASPACE_A and client == ROOT: # its page tables are ours, the flags are all channels
    page_directory = nv.struct_NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS_v1E_05(numEntries=MMU[iface.chip][1], flags=0x8, hVASpace=obj)
    page_directory.physAddress, page_directory.pasid, page_directory.subDeviceId = 0, 0xffffffff, 1
    args = nv.rpc_set_page_directory_v(hClient=client, hDevice=parent, pasid=0xffffffff, params=page_directory)
    gsp_rpc(iface, nv.NV_VGPU_MSG_FUNCTION_SET_PAGE_DIRECTORY, bytes(args))
  if clss in (compute_class, viddec_class) and client == ROOT:
    sizes, engine = (iface.grctx_sizes, 0x1) if clss == compute_class else ({0: 0x1000}, nv_gpu.NV2080_ENGINE_TYPE_NVDEC0)
    bufs = {idx: (vram_init(iface, bytes(size)), size) for idx, size in sizes.items()}
    gsp_promote_ctx(iface, parent, bufs, phys=bufs, virt=(), client=client, engine=engine)
    gsp_promote_ctx(iface, parent, bufs, phys=(), virt=bufs, client=client, engine=engine)
  return obj

def gsp_alloc_memory(iface:Any, paddr:int, size:int, flags:int, client:int) -> int:
  pages = array.array('Q', range(first:=(iface.bar_addrs[1] + paddr) >> 12, first + (size >> 12)))
  args = nv.rpc_alloc_memory_v(hClient=client, hDevice=iface.device, hMemory=(obj:=next(iface.handles)), hClass=nv_gpu.NV01_MEMORY_LIST_SYSTEM)
  args.flags, args.format, args.length, args.pageCount = flags, 6, size, len(pages)
  args.pteDesc.idr, args.pteDesc.length = nv.NV_VGPU_PTEDESC_IDR_NONE, len(pages) & 0xffff
  gsp_rpc(iface, nv.NV_VGPU_MSG_FUNCTION_ALLOC_MEMORY, bytes(args) + pages.tobytes())
  return obj

def gsp_rm_control(iface:Any, obj:int, cmd:int, params:Any=None, client:int=PRIV_ROOT, extra:tuple[Buffer, ...]=()) -> Any:
  if cmd == nv_gpu.NVB0CC_CTRL_CMD_POWER_REQUEST_FEATURES:
    permissions = nv_gpu.NVB0CC_CTRL_INTERNAL_PERMISSIONS_INIT_PARAMS(bAdminProfilingPermitted=1, bDevProfilingPermitted=1, bCtxProfilingPermitted=1)
    permissions.bVideoMemoryProfilingPermitted = permissions.bSysMemoryProfilingPermitted = 1
    gsp_rm_control(iface, obj, nv_gpu.NVB0CC_CTRL_CMD_INTERNAL_PERMISSIONS_INIT, permissions, client)
  if cmd == nv_gpu.NVB0CC_CTRL_CMD_ALLOC_PMA_STREAM:
    flags = nv_gpu.NVOS02_FLAGS_PHYSICALITY_NONCONTIGUOUS << 4 | nv_gpu.NVOS02_FLAGS_MAPPING_NO_MAP << 30
    read_only = nv_gpu.NVOS02_FLAGS_ALLOC_USER_READ_ONLY_YES << 21
    params.hMemPmaBuffer = gsp_alloc_memory(iface, extra[0].meta.hMemory, extra[0].nbytes, flags, client)
    params.hMemPmaBytesAvailable = gsp_alloc_memory(iface, extra[1].meta.hMemory, extra[1].nbytes, flags | read_only, client)

  data = bytes(params) if params is not None else b""
  args = nv.rpc_gsp_rm_control_v(hClient=client, hObject=obj, cmd=cmd, paramsSize=len(data))
  resp = gsp_rpc(iface, nv.NV_VGPU_MSG_FUNCTION_GSP_RM_CONTROL, bytes(args) + data)
  res = type(params).from_buffer_copy(resp[ctypes.sizeof(args):]) if params is not None else None

  # NOTE: gsp only fills in the channel id, the runlist id (and, on gb20x, the doorbell enable bit) are added by the driver.
  if cmd == nv_gpu.NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN:
    res.workSubmitToken |= iface.chan_runlists[obj] << 16
    if iface.chip == "gb202": res.workSubmitToken |= 1 << 30
  return res

def gsp_promote_ctx(iface:Any, channel:int, bufs:dict[int, tuple[int, int]], phys, virt, client:int=PRIV_ROOT, engine:int=0x1):
  params = nv_gpu.NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS(entryCount=len(bufs), engineType=engine, hChanClient=client, hObject=channel)
  for entry, (idx, (paddr, size)) in zip(params.promoteEntry, bufs.items()):
    entry.bufferId = idx
    if idx in phys: entry.bInitialize, entry.gpuPhysAddr, entry.size, entry.physAttr, entry.bNonmapped = 1, paddr, size, 0x4, idx not in virt
    if idx in virt: entry.gpuVirtAddr = VRAM + paddr
  gsp_rm_control(iface, iface.subdevice, nv_gpu.NV2080_CTRL_CMD_GPU_PROMOTE_CTX, params, client)

def gsp_init_libos_args(iface:Any) -> int:
  # The pages of the queues, and the header of the commands
  iface.rpc = Buffer(host_of(), RPC_SIZE, initial_value=bytes(RPC_SIZE))
  pages = host_paddrs(iface.rpc._buf, RPC_SIZE)
  iface.rpc.host.view(0, len(pages) * 8, fmt='Q')[:] = array.array('Q', pages)
  header = nv.msgqTxHeader(size=QUEUE_SIZE, entryOff=0x1000, msgSize=0x1000, msgCount=QUEUE_PAGES, flags=1, rxHdrOff=READ_PTR)
  iface.rpc.host[CMDQ:CMDQ + READ_PTR] = bytes(header)
  queue_args = nv.MESSAGE_QUEUE_INIT_ARGUMENTS(sharedMemPhysAddr=pages[0], pageTableEntryCount=len(pages), cmdQueueOffset=CMDQ, statQueueOffset=MSGQ)
  rm_args = vram_init(iface, bytes(nv.GSP_ARGUMENTS_CACHED(bDmemStack=True, messageQueueInitArguments=queue_args)))

  logs, kind, loc = vram_init(iface, bytes(2 << 20)), nv.LIBOS_MEMORY_REGION_CONTIGUOUS, nv.LIBOS_MEMORY_REGION_LOC_SYSMEM
  regions = [(name, logs + i * 0x10000, 0x10000) for i, name in enumerate([b"LOGINIT", b"LOGINTR", b"LOGRM", b"LOGMNOC", b"LOGKRNL"])]
  args = b""
  for name, paddr, size in [*regions, (b"RMARGS", rm_args, 0x1000)]:
    args += bytes(nv.LibosMemoryRegionInitArgument(kind=kind, loc=loc, id8=int.from_bytes(name, 'big'), pa=iface.bar_addrs[1] + paddr, size=size))
  return iface.bar_addrs[1] + vram_init(iface, args)

def gsp_init_wpr_meta(iface:Any) -> int:
  bar1, vram_size, sections = iface.bar_addrs[1], iface.state.vram_size, {sh.name: sh.content for sh in elf_loader(nv_fw("ga102-gsp"))[1]}
  meta = nv.GspFwWprMeta(magic=nv.GSP_FW_WPR_META_MAGIC, revision=nv.GSP_FW_WPR_META_REVISION, sizeOfSignature=0x1000, frtsSize=0x100000)
  meta.sysmemAddrOfSignature = bar1 + vram_init(iface, sections[f".fwsignature_{iface.chip[:4]}x"])

  # Radix3: three levels of page addresses, then the image. The pages of a level are in a row, after the level above it
  npages = [ceildiv(len(image:=sections[".fwimage"]), 0x1000)]
  for _ in range(3): npages.insert(0, ceildiv(npages[0], 512))
  radix3, levels = iface.vram.alloc(sum(npages) * 0x1000), b""
  for count in npages[1:]:
    first = bar1 + radix3 + round_up(len(levels) + count * 8, 0x1000)
    levels += array.array('Q', range(first, first + count * 0x1000, 0x1000)).tobytes().ljust(round_up(count * 8, 0x1000), b"\0")
  iface.bars[1].host[radix3:radix3 + len(levels) + len(image)] = levels + image
  meta.sysmemAddrOfRadix3Elf, meta.sizeOfRadix3Elf = bar1 + radix3, len(image)

  hdr = nv.struct_nvfw_bin_hdr.from_buffer_copy(fw:=nv_fw(f"{iface.chip}-bootloader"))
  desc, bootloader = nv.RM_RISCV_UCODE_DESC.from_buffer_copy(fw, hdr.header_offset), fw[hdr.data_offset:hdr.data_offset + hdr.data_size]
  meta.sysmemAddrOfBootloader, meta.sizeOfBootloader = bar1 + vram_init(iface, bootloader), len(bootloader)
  meta.bootloaderCodeOffset, meta.bootloaderDataOffset = desc.monitorCodeOffset, desc.monitorDataOffset
  meta.bootloaderManifestOffset = desc.manifestOffset

  # The fsp places the parts of the wpr itself, the booter is told where they are: one below the other, from the end of the vram
  if iface.chip == "gb202":
    meta.vgaWorkspaceSize, meta.pmuReservedSize, meta.nonWprHeapSize, meta.gspFwHeapSize = 0x20000, 0x1820000, 0x230000, 0x8700000
  else:
    meta.fbSize, meta.vgaWorkspaceSize, meta.nonWprHeapSize, meta.gspFwHeapSize = vram_size, 0x100000, 0x100000, 0x8100000
    meta.vgaWorkspaceOffset = meta.gspFwWprEnd = vram_size - meta.vgaWorkspaceSize
    meta.frtsOffset = meta.vgaWorkspaceOffset - meta.frtsSize
    meta.bootBinOffset = meta.frtsOffset - len(bootloader)
    meta.gspFwOffset = round_down(meta.bootBinOffset - len(image), 0x10000)
    meta.gspFwHeapOffset = round_down(meta.gspFwOffset - meta.gspFwHeapSize, 0x100000)
    meta.gspFwWprStart = round_down(meta.gspFwHeapOffset - 0x1000, 0x100000)
    meta.nonWprHeapOffset = meta.gspFwRsvdStart = meta.gspFwWprStart - meta.nonWprHeapSize
  return bar1 + vram_init(iface, bytes(meta))

def gsp_send_system_info(iface:Any):
  (bar0, bar1, bar3), hdr = iface.bar_addrs, iface.state.pci_hdr
  _, bus, slot = iface.name.split(":") # like 0000:01:00.0
  dev, fn = slot.split(".")
  info = nv.GspSystemInfo(gpuPhysAddr=bar0, gpuPhysFbAddr=bar1, gpuPhysInstAddr=bar3, bIsPassthru=1, maxUserVa=0x7ffffffff000)
  info.PCIDeviceID, info.PCISubDeviceID, info.PCIRevisionID = hdr[0], hdr[pci.PCI_SUBSYSTEM_VENDOR_ID // 4], hdr[pci.PCI_REVISION_ID // 4] & 0xff
  info.nvDomainBusDeviceFunc = (int(bus, 16) << 8) | (int(dev, 16) << 3) | int(fn, 16)
  info.pciConfigMirrorBase, info.pciConfigMirrorSize = 0x92000 if iface.chip == "gb202" else 0x88000, 0x1000
  gsp_send(iface, nv.NV_VGPU_MSG_FUNCTION_GSP_SET_SYSTEM_INFO, bytes(info))

  # The registry: its entries, then their names
  entries, names, names_off = b"", b"", ctypes.sizeof(nv.PACKED_REGISTRY_TABLE) + 2 * ctypes.sizeof(nv.PACKED_REGISTRY_ENTRY)
  for name in (b"RMForcePcieConfigSave\0", b"RMSecBusResetEnable\0"):
    entries += bytes(nv.PACKED_REGISTRY_ENTRY(nameOffset=names_off + len(names), type=nv.REGISTRY_TABLE_ENTRY_TYPE_DWORD, data=1, length=4))
    names += name
  header = nv.PACKED_REGISTRY_TABLE(size=names_off + len(names), numEntries=2)
  gsp_send(iface, nv.NV_VGPU_MSG_FUNCTION_SET_REGISTRY, bytes(header) + entries + names)

def gsp_init_golden_image(iface:Any):
  gsp_rm_alloc(iface, 0x0, nv_gpu.NV01_ROOT, nv_gpu.NV0000_ALLOC_PARAMETERS())
  device = gsp_rm_alloc(iface, PRIV_ROOT, nv_gpu.NV01_DEVICE_0, nv_gpu.NV0080_ALLOC_PARAMETERS(hClientShare=PRIV_ROOT))
  subdevice = gsp_rm_alloc(iface, device, nv_gpu.NV20_SUBDEVICE_0, nv_gpu.NV2080_ALLOC_PARAMETERS())
  vaspace = gsp_rm_alloc(iface, device, nv_gpu.FERMI_VASPACE_A, nv_gpu.NV_VASPACE_ALLOCATION_PARAMETERS())

  info = gsp_rm_control(iface, subdevice, nv_gpu.NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE, nv_gpu.NV2080_CTRL_FIFO_GET_DEVICE_INFO_TABLE_PARAMS())
  iface.runlists = {info.entries[i].engineData[2]: info.entries[i].engineData[3] for i in range(info.numEntries)}

  # The gsp gets the tables of our address space for its reserved memory
  _, root_entries, shifts = MMU[iface.chip]
  pdes = nv_gpu.struct_NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS(pageSize=512 << 20, numLevelsToCopy=3)
  pdes.virtAddrLo, pdes.virtAddrHi = GSP_RESERVED, GSP_RESERVED + (512 << 20) - 1
  for i, (level, shift) in enumerate(zip(pdes.levels, (*shifts, 29))):
    level.physAddress, level.size, level.pageShift, level.aperture = i * 0x1000, 0x1000 if i else root_entries * 8, shift, 1
  gsp_rm_control(iface, vaspace, nv_gpu.NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES, pdes)

  # A channel, its userd is after the 32 entries of the ring
  ring = vram_init(iface, bytes(0x1000))
  userd = nv_gpu.NV_MEMORY_DESC_PARAMS(base=ring + 0x100, size=0x20, addressSpace=2)
  channel_params = nv_gpu.NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS(gpFifoOffset=VRAM + ring, gpFifoEntries=32, engineType=0x1, cid=3)
  channel_params.hVASpace, channel_params.userdOffset[0], channel_params.userdMem = vaspace, 0x100, userd
  channel_params.internalFlags, channel_params.flags = 0x1a, 0x200320
  channel = gsp_rm_alloc(iface, device, CLASSES[iface.chip][0], channel_params)

  # The buffers of the graphics context by id, and where their sizes are. The channels of the user have 0, 1 and 2, buffer 1 is a patch buffer too
  params = nv_gpu.NV2080_CTRL_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO_PARAMS()
  info = gsp_rm_control(iface, subdevice, nv_gpu.NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO, params)
  bufs = {}
  for idx, info_idx in {0: 0, 2: 16, 3: 17, 4: 18, 5: 19, 6: 20, 9: 23, 10: 24, 11: 24}.items():
    buf = info.engineContextBuffersInfo[0].engine[info_idx]
    align = 2 << 20 if idx == 5 else buf.alignment
    size = round_up(buf.size + (0x40000 if idx == 0 else 0), align)
    bufs[idx] = (vram_init(iface, bytes(size), align), size)
  iface.grctx_sizes = {0: bufs[0][1], 1: bufs[2][1], 2: bufs[2][1]}
  gsp_promote_ctx(iface, channel, bufs, phys=(0, 2, 9, 10, 11), virt=(0, 2, 3, 4, 5, 6, 9, 11))
  for clss in CLASSES[iface.chip][1:3]: gsp_rm_alloc(iface, channel, clss)
