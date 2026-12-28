from __future__ import annotations
import array, ctypes, functools, itertools, struct
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterator
from tinygrad.uop.ops import UOp, uopfunc
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.helpers import DEBUG, ceildiv, fetch, getbits, hi32, lo32, round_up
from tinygrad.runtime.autogen import pci, nv, nv_570 as nv_gpu, nv_regs
from tinygrad.runtime.support import c
from tinygrad.runtime.support.elf import elf_loader
from tinygrad.runtime.support.memory import TLSFAllocator
from tinygrad.codegen.hcq2 import get_time_ms
from extra.rtnext.support.system import mem_load, mem_store, mem_copy, sleep, pci_cfg, pci_reset, host_paddrs

# **** gpus: a chip is the template of the programs, all of it is known when they are compiled

PCI_IDS = {0x2b: "gb202", 0x2c: "gb202", 0x2d: "gb202", 0x2f: "gb202"} # by the high byte of the device id
CLASSES = {"gb202": (nv_gpu.BLACKWELL_CHANNEL_GPFIFO_A, nv_gpu.BLACKWELL_COMPUTE_B, nv_gpu.BLACKWELL_DMA_COPY_B, nv_gpu.NVCFB0_VIDEO_DECODER)}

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

# what the programs link to: the state of a gpu, its registers, and the queues of the rpcs
def state_for(host:str) -> UOp: return UOp.extern((ctypes.sizeof(State),), dtypes.uint8, host, "nv_state")
def mmio_for(s:UOp) -> UOp: return (m:=UOp.extern((1 << 22,), dtypes.uint32, s.device, "nv_mmio")).replace(arg=replace(m.arg, volatile=True))
def rpc_for(s:UOp) -> UOp: return (m:=UOp.extern((RPC_SIZE // 4,), dtypes.uint32, s.device, "nv_rpc")).replace(arg=replace(m.arg, volatile=True))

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
  iface.vram, iface.host_ptes = mmu_init_pages(iface)
  iface.run(mmu_invalidate) # without a reset, the mmu still has the pages of the process before this one

  iface.handles, iface.rpc_seq, iface.chan_runlists = itertools.count(0xcf000000), itertools.count(), {}

  # The gsp reads its system info and registry from the queue when it starts, bar 1 is ours again when it is done
  libos_args, wpr_meta = gsp_init_libos_args(iface), gsp_init_wpr_meta(iface)
  gsp_send_system_info(iface)
  iface.run(fsp_boot_gsp, fsp_cot_payload(iface, libos_args, wpr_meta))
  gsp_wait_resp(iface, nv.NV_VGPU_MSG_EVENT_GSP_INIT_DONE)
  iface.run(gsp_unblock_bar1)
  gsp_init_golden_image(iface)
  gsp_rm_alloc(iface, 0, nv_gpu.NV01_ROOT, nv_gpu.NV0000_ALLOC_PARAMETERS())

def nv_fini(iface:Any):
  params = nv.struct_NVOS00_PARAMETERS_v03_00(hRoot=ROOT, hObjectParent=ROOT, hObjectOld=ROOT)
  unloading = nv.rpc_unloading_guest_driver_v(bInPMTransition=0, bGc6Entering=0, newLevel=(__GPU_STATE_FLAGS_FAST_UNLOAD:=1 << 6))
  gsp_rpc(iface, nv.NV_VGPU_MSG_FUNCTION_FREE, bytes(nv.rpc_free_v(params=params)))
  gsp_rpc(iface, nv.NV_VGPU_MSG_FUNCTION_UNLOADING_GUEST_DRIVER, bytes(unloading))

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

# **** firmware and boot memory

def nv_fw(name:str, sha256:str) -> bytes:
  url = f"https://github.com/tinygrad/open-gpu-kernel-modules/releases/download/firmware-570.190/{name}"
  return fetch(url, subdir="fw", sha256=sha256).read_bytes()

def vram_init(iface:Any, data:bytes, align=0x1000) -> int: # memory of the driver, it is never freed
  paddr = iface.vram.alloc(round_up(len(data), 0x1000), align)
  iface.bars[1].host[paddr:paddr + len(data)] = data
  return paddr

# **** mmu

# the address space never changes, all of it is below 1TB: semaphores reach only 40 bits. 256GB each: the memory of the gsp,
# all of the vram, all of the vram uncached, then a window for memory of the host
GSP_RESERVED, VRAM, HOST, HOST_SIZE = 0x1000000000, (1 << 38, 2 << 38), 3 << 38, 32 << 30
LEVELS = {"gb202": ((56, 2), (47, 512), (38, 512), (29, 512))} # the upper tables: what an entry is for, and the entries. Table i is at i * 4KB

@functools.cache # it runs on every unmap of host memory
@uopfunc
def mmu_invalidate(s:UOp, chip:str) -> UOp:
  reg = regs_for(chip)["NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE"]
  s = WREG32(s, reg, all_va=1, all_pdb=1, sys_membar=1, trigger=1)
  return wait_reg(s, reg, reg.mask("trigger"), 0, err="mmu invalidate timeout").sink()

def mmu_pte(chip:str, paddr:int, table=False, dual=False, system=False, uncached=False) -> int: # dual: 16 bytes, for big and small pages
  regs, small = regs_for(chip), "_small" if dual else ""
  if not table: return regs["NV_MMU_VER3_PTE"].encode(valid=1, address_sys=paddr >> 12, aperture=2 if system else 0, kind=6, pcf=int(uncached))
  pde = regs["NV_MMU_VER3_DUAL_PDE" if dual else "NV_MMU_VER3_PDE"]
  return pde.encode(is_pte=0, **{f"aperture{small}": 1, f"address{small}": paddr >> 12, f"pcf{small}": 0b10})

def mmu_init_pages(iface:Any) -> tuple[TLSFAllocator, int]: # the free vram, and where the entries of the window are: one for each 4KB, in a row
  pte, upper, dual_cnt = functools.partial(mmu_pte, iface.chip), len(LEVELS[iface.chip]) - 1, HOST_SIZE >> 21
  pages, duals, ptb = range(0, iface.state.vram_size, 512 << 20), (upper + 4) * 0x1000, (upper + 4 + dual_cnt // 256) * 0x1000

  # one table for each level above the parts, then the 512MB entries of each part, then the 2MB and 4KB entries of the window
  tables = [[pte((i + 1) * 0x1000, table=True)] for i in range(upper - 1)] + [[pte((upper + i) * 0x1000, table=True) for i in range(4)]]
  tables += [[], [pte(page) for page in pages], [pte(page, uncached=True) for page in pages]]
  tables += [[pte(duals + i * 0x1000, table=True) for i in range(dual_cnt // 256)]]
  words = array.array('Q', [x for table in tables for x in table + [0] * (512 - len(table))]).tobytes()
  words += b"".join(pte(ptb + i * 0x1000, table=True, dual=True).to_bytes(16, "little") for i in range(dual_cnt))
  iface.bars[1].host[0:(size:=ptb + dual_cnt * 0x1000)] = words + bytes(dual_cnt * 0x1000)
  return TLSFAllocator(iface.state.vram_size - (64 << 20) - size, base=size, block_size=0x1000), ptb # the tail is for the falcons

# **** fsp

@uopfunc
def fsp_boot_gsp(s:UOp, chip:str, payload:bytes) -> UOp:
  # All single-packets go to seid 0
  regs, msg = regs_for(chip), struct.pack("II", (1 << 31) | (1 << 30), 0x7e | (0x10de << 8) | (nv.NVDM_TYPE_COT << 24)) + payload
  s = WREG32(s, regs["NV_PFSP_EMEMC"][0], aincw=1)
  for word in memoryview(msg).cast('I'): s = WREG32(s, regs["NV_PFSP_EMEMD"][0], word)
  s = WREG32(s, regs["NV_PFSP_QUEUE_TAIL"][0], len(msg) - 4)
  s = WREG32(s, regs["NV_PFSP_QUEUE_HEAD"][0], 0)

  # Waiting for a response
  def responded(s:UOp) -> tuple[UOp, UOp]:
    s, head = RREG32(s, regs["NV_PFSP_MSGQ_HEAD"][0])
    s, tail = RREG32(s, regs["NV_PFSP_MSGQ_TAIL"][0])
    return s, head.ne(tail)
  s = wait_cond(s, responded, err="fsp did not respond to the message")
  s, head = RREG32(WREG32(s, regs["NV_PFSP_EMEMC"][0], aincr=1), regs["NV_PFSP_MSGQ_HEAD"][0])
  s = WREG32(s, regs["NV_PFSP_MSGQ_TAIL"][0], head)
  hwcfg2 = regs["NV_PFALCON_FALCON_HWCFG2"].with_base(0x110000)
  return wait_reg(s, hwcfg2, hwcfg2.mask("riscv_br_priv_lockdown"), 0, err="gsp is locked down").sink()

def fsp_cot_payload(iface:Any, libos_args:int, wpr_meta:int) -> bytes: # the fmc, the firmware that starts the gsp, and what it gets
  bar1, fw = iface.state.bar1, nv_fw(f"{iface.chip}-fmc-570.190.bin", "e0950cdd16fe7045adbce11543f5b6d13146fca89e78158a9ab07d28dcbe576a")
  sections = {sh.name: sh.content for sh in elf_loader(fw)[1]}
  boot_args = nv.GSP_ACR_BOOT_GSP_RM_PARAMS(gspRmDescOffset=bar1 + wpr_meta, gspRmDescSize=ctypes.sizeof(nv.GspFwWprMeta),
    target=nv.GSP_DMA_TARGET_COHERENT_SYSTEM, bIsGspRmBoot=True)
  rm_args = nv.GSP_RM_PARAMS(bootArgsOffset=bar1 + libos_args, target=nv.GSP_DMA_TARGET_COHERENT_SYSTEM)
  fmc_args = vram_init(iface, bytes(nv.GSP_FMC_BOOT_PARAMS(bootGspRmParams=boot_args, gspRmParams=rm_args)))
  cot = nv.NVDM_PAYLOAD_COT(version=0x2, size=ctypes.sizeof(nv.NVDM_PAYLOAD_COT), frtsVidmemOffset=0x1c00000, frtsVidmemSize=0x100000,
    gspBootArgsSysmemOffset=bar1 + fmc_args, gspFmcSysmemOffset=bar1 + vram_init(iface, sections["image"]))
  for field, name in [(cot.hash384, "hash"), (cot.signature, "signature"), (cot.publicKey, "publickey")]:
    ctypes.memmove(field, sections[name], len(sections[name]))
  return bytes(cot)

# **** gsp

# memory of the host: a page of page addresses, the queue of commands, the queue of messages. A queue is a page of headers and 63 pages of entries,
# the read pointer of a queue is in the headers of the other one
ROOT, PRIV_ROOT, QUEUE_SIZE = 0xc1000000, 0xc1e00004, 0x40000
CMDQ, MSGQ, RPC_SIZE = 0x1000, 0x1000 + QUEUE_SIZE, 0x1000 + 2 * QUEUE_SIZE
WRITE_PTR, READ_PTR, QUEUE_PAGES = nv.msgqTxHeader.writePtr.offset, ctypes.sizeof(nv.msgqTxHeader), QUEUE_SIZE // 0x1000 - 1

@functools.cache # it runs on every rpc
@uopfunc
def gsp_kick(s:UOp, chip:str) -> UOp: return WREG32(s.after(s.barrier()), regs_for(chip)["NV_PGSP_QUEUE_HEAD"][0], 0).sink()

@functools.cache
@uopfunc
def gsp_wait_msg(s:UOp, chip:str) -> UOp:
  s, read_ptr = mem_load(s, rpc_for(s), (CMDQ + READ_PTR) // 4)
  def unread(s:UOp) -> tuple[UOp, UOp]:
    s, write_ptr = mem_load(s, rpc_for(s), (MSGQ + WRITE_PTR) // 4)
    return s, write_ptr.ne(read_ptr)
  return wait_cond(s, unread, err="gsp did not respond").sink()

@uopfunc
def gsp_unblock_bar1(s:UOp, chip:str) -> UOp: # bar 1 is the physical vram
  s = WREG32(s, regs_for(chip)["NV_PBUS_BAR1_BLOCK"], mode=0, target=0, ptr=0)
  return WREG32(s, regs_for(chip)["NV_VIRTUAL_FUNCTION_PRIV_FUNC_BAR1_BLOCK_LOW_ADDR"], mode=0, target=0, ptr=0).sink()

def gsp_send(iface:Any, func:int, msg:bytes): # a long message is continued in the next records
  queue, write_ptr = iface.rpc.host.view(CMDQ + 0x1000, QUEUE_SIZE - 0x1000), iface.rpc.host.view(CMDQ + WRITE_PTR, 4, fmt='I')
  elem_size, hdr_size = ctypes.sizeof(nv.GSP_MSG_QUEUE_ELEMENT), ctypes.sizeof(nv.rpc_message_header_v)
  for off in range(0, len(msg), max_payload:=0x10000 - elem_size - hdr_size):
    data = msg[off:off + max_payload]
    header = nv.rpc_message_header_v(signature=nv.NV_VGPU_MSG_SIGNATURE_VALID, rpc_result=nv.NV_VGPU_MSG_RESULT_RPC_PENDING,
      rpc_result_private=nv.NV_VGPU_MSG_RESULT_RPC_PENDING, header_version=(3 << 24), length=hdr_size + len(data),
      function=func if off == 0 else nv.NV_VGPU_MSG_FUNCTION_CONTINUATION_RECORD)
    elem = nv.GSP_MSG_QUEUE_ELEMENT(elemCount=ceildiv(elem_size + hdr_size + len(data), 0x1000), seqNum=next(iface.rpc_seq))
    record = bytes(header) + data
    checksum = functools.reduce(int.__xor__, array.array('Q', (bytes(elem) + record).ljust(round_up(elem_size + len(record), 8), b"\0")))
    elem.checkSum = hi32(checksum) ^ lo32(checksum)

    pages = (bytes(elem) + record).ljust(elem.elemCount * 0x1000, b"\0")
    for i in range(elem.elemCount):
      queue[(page:=(write_ptr[0] + i) % QUEUE_PAGES * 0x1000):page + 0x1000] = pages[i * 0x1000:(i + 1) * 0x1000]
    write_ptr[0] = (write_ptr[0] + elem.elemCount) % QUEUE_PAGES
    iface.run(gsp_kick)

def gsp_read_msgs(iface:Any) -> Iterator[tuple[int, bytes]]:
  queue, read_ptr = iface.rpc.host.view(MSGQ + 0x1000, QUEUE_SIZE - 0x1000), iface.rpc.host.view(CMDQ + READ_PTR, 4, fmt='I')
  while read_ptr[0] != iface.rpc.host.view(MSGQ + WRITE_PTR, 4, fmt='I')[0]:
    elem = nv.GSP_MSG_QUEUE_ELEMENT.from_buffer_copy(queue[(off:=read_ptr[0] * 0x1000):off + ctypes.sizeof(nv.GSP_MSG_QUEUE_ELEMENT)])
    pages = [(read_ptr[0] + i) % QUEUE_PAGES * 0x1000 for i in range(elem.elemCount)]
    record = b"".join(queue[page:page + 0x1000] for page in pages)[ctypes.sizeof(elem):]
    header = nv.rpc_message_header_v.from_buffer_copy(record)
    msg = record[ctypes.sizeof(header):header.length]
    read_ptr[0] = (read_ptr[0] + elem.elemCount) % QUEUE_PAGES

    name = nv.rpc_fns.get(header.function, nv.rpc_events.get(header.function, f"ev:{header.function:x}"))
    if DEBUG >= 3: print(f"nv {iface.name}: in RPC: {name}, res:{header.rpc_result:#x}")
    if header.function == nv.NV_VGPU_MSG_EVENT_OS_ERROR_LOG: print(f"nv {iface.name}: GSP LOG: {msg[12:].rstrip(bytes(1)).decode('utf-8')}")
    iface.state.fault |= header.function in {nv.NV_VGPU_MSG_EVENT_OS_ERROR_LOG, nv.NV_VGPU_MSG_EVENT_MMU_FAULT_QUEUED}
    if header.rpc_result != 0: raise RuntimeError(f"RPC call {name} failed with result {header.rpc_result}")
    yield header.function, msg

def gsp_wait_resp(iface:Any, func:int) -> bytes:
  while True:
    iface.run(gsp_wait_msg)
    for msg_func, msg in gsp_read_msgs(iface):
      if msg_func == func: return msg

def gsp_rpc(iface:Any, func:int, msg:bytes) -> bytes:
  gsp_send(iface, func, msg)
  return gsp_wait_resp(iface, func)

def gsp_rm_alloc(iface:Any, parent:int, clss:int, params:Any=None, client:int=ROOT) -> int:
  gpfifo_class, compute_class, _, viddec_class = CLASSES[iface.chip]
  if clss == gpfifo_class:
    desc, instance = functools.partial(nv_gpu.NV_MEMORY_DESC_PARAMS, addressSpace=2), vram_init(iface, bytes(0x1000))
    params.ramfcMem, params.instanceMem = desc(base=instance, size=0x200), desc(base=instance, size=0x1000)
    params.mthdbufMem = desc(base=vram_init(iface, bytes(0x5000)), size=0x5000)
    if client == ROOT: # userd is after the ring
      params.errorNotifierMem = nv_gpu.NV_MEMORY_DESC_PARAMS(size=0xecc)
      params.userdMem = desc(base=params.gpFifoOffset % VRAM[0] + params.gpFifoEntries * 8, size=0x400)

  data = bytes(params) if params is not None else b""
  args = nv.rpc_gsp_rm_alloc_v(hClient=client, hParent=parent, hObject=(obj:=next(iface.handles)), hClass=clss, paramsSize=len(data))
  gsp_rpc(iface, nv.NV_VGPU_MSG_FUNCTION_GSP_RM_ALLOC, bytes(args) + data)

  if clss == nv_gpu.NV20_SUBDEVICE_0: iface.subdevice = obj
  if clss == gpfifo_class: # the decoders are 10 engines later in the info
    iface.chan_runlists[obj] = iface.runlists.get((engine:=params.engineType) + 10 * (engine >= nv_gpu.NV2080_ENGINE_TYPE_NVDEC0), 0)
  if clss == nv_gpu.FERMI_VASPACE_A and client == ROOT: # its page tables are ours, the flags are all channels
    page_directory = nv.struct_NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS_v1E_05(physAddress=0, numEntries=LEVELS[iface.chip][0][1], flags=0x8,
      hVASpace=obj, pasid=0xffffffff, subDeviceId=1)
    page_directory_args = nv.rpc_set_page_directory_v(hClient=client, hDevice=parent, pasid=0xffffffff, params=page_directory)
    gsp_rpc(iface, nv.NV_VGPU_MSG_FUNCTION_SET_PAGE_DIRECTORY, bytes(page_directory_args))
  if clss in (compute_class, viddec_class) and client == ROOT:
    sizes, engine = (iface.grctx_sizes, 0x1) if clss == compute_class else ({0: 0x1000}, nv_gpu.NV2080_ENGINE_TYPE_NVDEC0)
    bufs = {idx: (vram_init(iface, bytes(size)), size) for idx, size in sizes.items()}
    gsp_promote_ctx(iface, parent, bufs, phys=bufs, virt=(), engine=engine)
    gsp_promote_ctx(iface, parent, bufs, phys=(), virt=bufs, engine=engine)
  return obj

def gsp_rm_control(iface:Any, obj:int, cmd:int, params:Any=None, client:int=ROOT) -> Any:
  data = bytes(params) if params is not None else b""
  args = nv.rpc_gsp_rm_control_v(hClient=client, hObject=obj, cmd=cmd, paramsSize=len(data))
  resp = gsp_rpc(iface, nv.NV_VGPU_MSG_FUNCTION_GSP_RM_CONTROL, bytes(args) + data)
  res = type(params).from_buffer_copy(resp[ctypes.sizeof(args):]) if params is not None else None

  # NOTE: gsp only fills in the channel id, the runlist id (and, on gb20x, the doorbell enable bit) are added by the driver.
  if cmd == nv_gpu.NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN: res.workSubmitToken |= (iface.chan_runlists[obj] << 16) | (1 << 30)
  return res

def gsp_promote_ctx(iface:Any, channel:int, bufs:dict[int, tuple[int, int]], phys, virt, client:int=ROOT, engine:int=0x1):
  params = nv_gpu.NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS(entryCount=len(bufs), engineType=engine, hChanClient=client, hObject=channel)
  for i, (idx, (paddr, size)) in enumerate(bufs.items()):
    entry = dict(bInitialize=1, gpuPhysAddr=paddr, size=size, physAttr=0x4, bNonmapped=idx not in virt) if idx in phys else {}
    if idx in virt: entry["gpuVirtAddr"] = VRAM[0] + paddr
    params.promoteEntry[i] = nv_gpu.NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ENTRY(bufferId=idx, **entry)
  gsp_rm_control(iface, iface.subdevice, nv_gpu.NV2080_CTRL_CMD_GPU_PROMOTE_CTX, params, client)

def gsp_init_libos_args(iface:Any) -> int:
  # The pages of the queues, and the header of the commands
  pages = host_paddrs(iface.rpc._buf, RPC_SIZE)
  iface.rpc.host.view(0, len(pages) * 8, fmt='Q')[:] = array.array('Q', pages)
  iface.rpc.host[CMDQ:CMDQ + READ_PTR] = bytes(nv.msgqTxHeader(size=QUEUE_SIZE, entryOff=0x1000, msgSize=0x1000, msgCount=QUEUE_PAGES, flags=1,
    rxHdrOff=READ_PTR))
  queue_args = nv.MESSAGE_QUEUE_INIT_ARGUMENTS(sharedMemPhysAddr=pages[0], pageTableEntryCount=len(pages), cmdQueueOffset=CMDQ, statQueueOffset=MSGQ)
  rm_args = vram_init(iface, bytes(nv.GSP_ARGUMENTS_CACHED(bDmemStack=True, messageQueueInitArguments=queue_args)))

  # The logs of the gsp, and the arguments of its rm
  logs = vram_init(iface, bytes(2 << 20))
  regions = [(f"LOG{name}", logs + i * 0x10000, 0x10000) for i, name in enumerate(["INIT", "INTR", "RM", "MNOC", "KRNL"])]
  return vram_init(iface, b"".join(bytes(nv.LibosMemoryRegionInitArgument(kind=nv.LIBOS_MEMORY_REGION_CONTIGUOUS,
    loc=nv.LIBOS_MEMORY_REGION_LOC_SYSMEM, size=size, id8=int.from_bytes(name.encode(), 'big'), pa=iface.state.bar1 + paddr))
    for name, paddr, size in [*regions, ("RMARGS", rm_args, 0x1000)]))

def gsp_init_wpr_meta(iface:Any) -> int:
  bar1, fw = iface.state.bar1, nv_fw("ga102-gsp-570.190.bin", "eb92d12eef04eafac12e31f50ebef097aa236cb389ac651496f8f12e38d1aadd")
  sections = {sh.name: sh.content for sh in elf_loader(fw)[1]}
  signature, image = vram_init(iface, sections[f".fwsignature_{iface.chip[:4]}x"]), sections[".fwimage"]

  # Radix3: three levels of page addresses, then the image
  npages = [ceildiv(len(image), 0x1000)]
  for _ in range(3): npages.insert(0, ceildiv(npages[0], 512))
  radix3, first = iface.vram.alloc(sum(npages) * 0x1000), 0
  for level, count in enumerate(npages[1:]):
    first += npages[level]
    addrs = array.array('Q', [bar1 + radix3 + (first + i) * 0x1000 for i in range(count)]).tobytes()
    iface.bars[1].host[(off:=radix3 + (first - npages[level]) * 0x1000):off + len(addrs)] = addrs
  iface.bars[1].host[(off:=radix3 + first * 0x1000):off + len(image)] = image

  fw = nv_fw(f"{iface.chip}-bootloader-570.190.bin", "e5e505fb453bcd618a4966464aa601e97a1ced2b1d450cab5bcb69e4043dc7f2")
  hdr = nv.struct_nvfw_bin_hdr.from_buffer_copy(fw)
  desc, bootloader = nv.RM_RISCV_UCODE_DESC.from_buffer_copy(fw, hdr.header_offset), fw[hdr.data_offset:hdr.data_offset + hdr.data_size]
  return vram_init(iface, bytes(nv.GspFwWprMeta(magic=nv.GSP_FW_WPR_META_MAGIC, revision=nv.GSP_FW_WPR_META_REVISION,
    sizeOfBootloader=len(bootloader), sysmemAddrOfBootloader=bar1 + vram_init(iface, bootloader), bootloaderCodeOffset=desc.monitorCodeOffset,
    bootloaderDataOffset=desc.monitorDataOffset, bootloaderManifestOffset=desc.manifestOffset, sizeOfRadix3Elf=len(image),
    sysmemAddrOfRadix3Elf=bar1 + radix3, sizeOfSignature=0x1000, sysmemAddrOfSignature=bar1 + signature, vgaWorkspaceSize=0x20000,
    pmuReservedSize=0x1820000, nonWprHeapSize=0x230000, gspFwHeapSize=0x8700000, frtsSize=0x100000)))

def gsp_send_system_info(iface:Any):
  state, (bus, dev, fn) = iface.state, [int(x, 16) for x in iface.name[5:].replace(".", ":").split(":")]
  gsp_send(iface, nv.NV_VGPU_MSG_FUNCTION_GSP_SET_SYSTEM_INFO, bytes(nv.GspSystemInfo(gpuPhysAddr=state.bar0, gpuPhysFbAddr=state.bar1,
    gpuPhysInstAddr=state.bar3, pciConfigMirrorBase=0x92000, pciConfigMirrorSize=0x1000, nvDomainBusDeviceFunc=(bus << 8) | (dev << 3) | fn,
    bIsPassthru=1, PCIDeviceID=state.ids, PCISubDeviceID=state.subsystem_ids, PCIRevisionID=state.revision, maxUserVa=0x7ffffffff000)))

  registry, entries, names = {'RMForcePcieConfigSave': 0x1, 'RMSecBusResetEnable': 0x1}, b"", b""
  names_off = ctypes.sizeof(nv.PACKED_REGISTRY_TABLE) + ctypes.sizeof(nv.PACKED_REGISTRY_ENTRY) * len(registry)
  for name, val in registry.items():
    entries += bytes(nv.PACKED_REGISTRY_ENTRY(nameOffset=names_off + len(names), type=nv.REGISTRY_TABLE_ENTRY_TYPE_DWORD, data=val, length=4))
    names += name.encode() + b"\0"
  header = nv.PACKED_REGISTRY_TABLE(size=names_off + len(names), numEntries=len(registry))
  gsp_send(iface, nv.NV_VGPU_MSG_FUNCTION_SET_REGISTRY, bytes(header) + entries + names)

def gsp_init_golden_image(iface:Any):
  alloc, control = [functools.partial(fn, iface, client=PRIV_ROOT) for fn in (gsp_rm_alloc, gsp_rm_control)]
  alloc(0x0, nv_gpu.NV01_ROOT, nv_gpu.NV0000_ALLOC_PARAMETERS())
  device = alloc(PRIV_ROOT, nv_gpu.NV01_DEVICE_0, nv_gpu.NV0080_ALLOC_PARAMETERS(hClientShare=PRIV_ROOT))
  subdevice = alloc(device, nv_gpu.NV20_SUBDEVICE_0, nv_gpu.NV2080_ALLOC_PARAMETERS())
  vaspace = alloc(device, nv_gpu.FERMI_VASPACE_A, nv_gpu.NV_VASPACE_ALLOCATION_PARAMETERS())

  info = control(subdevice, nv_gpu.NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE, nv_gpu.NV2080_CTRL_FIFO_GET_DEVICE_INFO_TABLE_PARAMS())
  iface.runlists = {info.entries[i].engineData[2]: info.entries[i].engineData[3] for i in range(info.numEntries)}

  # The gsp gets the tables of our address space for its reserved memory
  pdes = nv_gpu.struct_NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS(pageSize=512 << 20, numLevelsToCopy=3,
    virtAddrLo=GSP_RESERVED, virtAddrHi=GSP_RESERVED + (512 << 20) - 1)
  for i, (shift, entries) in enumerate(LEVELS[iface.chip]):
    pdes.levels[i] = nv_gpu.struct_NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS_level(physAddress=i * 0x1000, size=entries * 8,
      pageShift=shift, aperture=1)
  control(vaspace, nv_gpu.NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES, pdes)

  # A channel, its userd is after the 32 entries of the ring
  ring = vram_init(iface, bytes(0x1000))
  userd = nv_gpu.NV_MEMORY_DESC_PARAMS(base=ring + 0x100, size=0x20, addressSpace=2)
  channel_params = nv_gpu.NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS(gpFifoOffset=VRAM[0] + ring, gpFifoEntries=32, engineType=0x1, cid=3,
    hVASpace=vaspace, userdOffset=(ctypes.c_uint64*8)(0x100), userdMem=userd, internalFlags=0x1a, flags=0x200320)
  channel = alloc(device, CLASSES[iface.chip][0], channel_params)

  # The buffers of the graphics context by id, and where their sizes are. The channels of the user have 0, 1 and 2, buffer 1 is a patch buffer too
  info = control(subdevice, nv_gpu.NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO,
    nv_gpu.NV2080_CTRL_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO_PARAMS()).engineContextBuffersInfo[0].engine
  bufs = {}
  for idx, info_idx in {0: 0, 2: 16, 3: 17, 4: 18, 5: 19, 6: 20, 9: 23, 10: 24, 11: 24}.items():
    align = 2 << 20 if idx == 5 else info[info_idx].alignment
    size = round_up(info[info_idx].size + (0x40000 if idx == 0 else 0), align)
    bufs[idx] = (vram_init(iface, bytes(size), align), size)
  iface.grctx_sizes = {0: bufs[0][1], 1: bufs[2][1], 2: bufs[2][1]}
  gsp_promote_ctx(iface, channel, bufs, phys=(0, 2, 9, 10, 11), virt=(0, 2, 3, 4, 5, 6, 9, 11), client=PRIV_ROOT)
  for clss in CLASSES[iface.chip][1:3]: alloc(channel, clss)
