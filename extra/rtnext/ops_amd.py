from __future__ import annotations
import array, functools, os, select
from tinygrad.uop.ops import UOp, uopfunc
from tinygrad.dtype import dtypes
from tinygrad.device import Buffer, BufferSpec, BufferStorage, Allocator, Compiled, Device, DevIface, host_of
from tinygrad.helpers import DEV, getenv, pad_bytes, round_up, to_name
from tinygrad.codegen.hcq2 import make_submit, queue_param
from tinygrad.renderer.cstyle import HIPRenderer, HIPCCRenderer
from tinygrad.renderer.llvmir import AMDLLVMRenderer
from tinygrad.runtime.autogen import libc, libusb
from tinygrad.runtime.autogen.am import am
from tinygrad.runtime.support.memory import TLSFAllocator, MMIOInterface
from tinygrad.runtime.support.system import pci_list, pci_dev_open, pci_lockf, pci_bars, pci_setup, mem_copy
from tinygrad.runtime.support.system import host_paddrs, host_unmap, bus_addr, filter_visible_devices
from tinygrad.runtime.ops_asm24 import usb_host, usb_mem, usb_open
from tinygrad.runtime.drivers.am import PCI_IDS, VERSIONS, State, am_init, am_boot, am_setup_queues, am_fini, am_recover
from tinygrad.runtime.drivers.am import am_init_state, am_init_blocks, psp_prep_msg1, vram_for
from tinygrad.runtime.drivers.am import ih_interrupt_handler, gmc_init_tables, gmc_flush_tlb, gmc_vram, gmc_pte
from tinygrad.runtime.drivers.am import VRAM, HOST, HOST_SIZE, HOST_PTES, VRAM_USED, SDMA_RINGS, RINGS, RING_SIZE, QUEUE_PTRS, ROOT_PT, PSP_MSG1
from extra.rtnext.queue_amd import CUS, AMDProfiler, QueueState, xccs_for

# *** memory

class AMDAllocator(Allocator['AMDDevice']):
  @functools.cached_property
  def window(self) -> TLSFAllocator: return TLSFAllocator(self.dev.host_size - 0x1000, base=HOST + 0x1000, block_size=0x1000) # of host memory
  @functools.cached_property
  def vram(self) -> TLSFAllocator: return gmc_vram(self.dev.state, self.dev.arch) # of a gpu that booted

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    paddr = self.vram.alloc(size:=round_up(size, 0x1000))
    self.dev.vram_used[0] += size // 0x1000
    cpu_access = options.host or options.cpu_access or not self.dev.props["copy"]
    return BufferStorage(VRAM[options.uncached] + paddr, paddr, self.dev.bars[0].host.view(paddr, size) if cpu_access else None)

  def _free(self, storage:BufferStorage, options:BufferSpec):
    self.dev.synchronize()
    self.dev.vram_used[0] -= self.vram.blocks[storage.meta - self.vram.base][0] // 0x1000
    self.vram.free(storage.meta)

  def _map(self, buf:Buffer) -> BufferStorage: # host memory, where the cpu has it, or memory of another gpu
    peer, size, system = Device[buf.device], round_up(buf.nbytes, 0x1000), True
    if buf._buf % 0x1000: raise RuntimeError("Host mapping requires a page-aligned address")
    if isinstance(peer, AMDDevice): # its vram: over xgmi in a hive, else system memory
      start, system = buf.meta + (peer.state.paddr_base if peer.state.hive else bus_addr(peer.bars[0])), not peer.state.hive
      paddrs = list(range(start, start + size, 0x1000))
    elif buf.device == self.dev.props.get("host"): paddrs = list(range(buf._buf, buf._buf + size, 0x1000)) # its controller is on the bus
    elif isinstance(buf.meta, int): paddrs = list(range(bar:=bus_addr(buf), bar + size, 0x1000)) # a bar of pci_open
    else: paddrs = host_paddrs(buf._buf, size)
    flags = gmc_pte(self.dev.arch, 0, am.AMDGPU_VM_PTB, 0, system=system, uncached=True, snooped=True)
    ptes = array.array('Q', [paddr | flags for paddr in paddrs])
    self.write_ptes(va:=self.window.alloc(len(ptes) * 0x1000), ptes)
    return BufferStorage(va, (len(ptes), None if isinstance(buf.meta, int) else paddrs[0]))

  def _unmap(self, mapping:BufferStorage):
    pages, paddr = mapping.meta
    self.write_ptes(mapping.buf, array.array('Q', bytes(pages * 8)))
    self.dev.run(gmc_flush_tlb)
    if paddr is not None: host_unmap(paddr, pages * 0x1000)
    self.window.free(mapping.buf)

  def write_ptes(self, va:int, ptes:array.array): # one write, whatever the size
    self.dev.bars[0].host.view(HOST_PTES + (va - HOST) // 0x1000 * 8, len(ptes) * 8, fmt='Q')[:] = ptes

# *** state

class DevState(State):
  _fields_ = [("queues", QueueState * (1 + SDMA_RINGS))] # compute, then the sdma engines

# *** pci

@functools.cache
def pci_dev_cnt() -> int: # a row gets what a program cannot find out: which gpu it is
  gpus = filter_visible_devices(pci_list(0x1002, tuple(PCI_IDS)), "AMD")
  for row, (name, pci_id) in zip(AMDDevice.states, gpus): row.name, row.ids = name.encode(), pci_id << 16 | 0x1002
  return len(gpus)

@uopfunc
def pci_export_queues(s:UOp, arch:str) -> UOp:
  bars = s.cfield(DevState.bars).bitcast(dtypes.uint64).reshape((6, 3))
  vram, doorbells = [bars.index(bar, 0).load() for bar in (0, 2)]
  for i in range(1 + SDMA_RINGS):
    queue = s.cfield(DevState.queues).reshape((1 + SDMA_RINGS, -1))[i]
    ring, write_ptr = vram + RINGS + i * RING_SIZE, vram + QUEUE_PTRS + i * 16 + 8
    doorbell = doorbells + 8 * (am.AMDGPU_NAVI10_DOORBELL_sDMA_ENGINE0 + (i - 1) * 0xA if i else am.AMDGPU_NAVI10_DOORBELL_MEC_RING0)
    row = [(QueueState.ring, ring), (QueueState.write_ptr, write_ptr), (QueueState.doorbell, doorbell), (QueueState.put_value, 0)]
    s = s.after(*[queue.cfield(field).store(val) for field, val in row])
  return s.sink()

@uopfunc
def pci_init_gpu(s:UOp, arch:str) -> UOp: # one program: from a pci device to a gpu
  s = s.after(pci_dev_open(s, "am", 0, "bus")) # no flr on amd
  s = s.after(am_init(s, arch, [(am_boot,), (gmc_init_tables,), (am_setup_queues,), (pci_export_queues,)]))
  return pci_lockf(s, os.F_ULOCK).sink()

@uopfunc
def pci_reset_gpu(s:UOp, arch:str) -> UOp: return am_init(s, arch, [(am_recover,), (am_setup_queues,), (pci_export_queues,)]).sink()

# *** usb: a gpu behind a controller, its programs run on the 8051 in there

USB_HOST_SIZE = 2 << 20 # only the memory of the controller is mapped

@functools.cache
def usb_dev_cnt() -> int: # a controller has one gpu
  try: node = Device["ASM24"].device
  except RuntimeError: return 0
  row, (bars, pci_id) = AMDDevice.states[0], usb_open(node, bus:=4)
  row.name, row.ids, row.cfg = node.encode(), pci_id << 16 | 0x1002, bus # the fd of its config space is its bus
  for i, bar in bars.items(): row.bars[i][:] = bar._buf, bar.options.external_ptr, bar.nbytes
  return 1

@uopfunc
def usb_map_msg1(s:UOp, arch:str) -> UOp: # msg1 is the sram of the controller: the GB of the bus it is in is one entry
  mem, pte = vram_for(s).bitcast(dtypes.uint64), functools.partial(gmc_pte, arch, s.cfield(State.paddr_base).load())
  sram, table = usb_mem(s.device, "sram").getaddr(s.device), UOp.const(PSP_MSG1, dtypes.uint64)
  entry = pte(am.AMDGPU_VM_PDB1, sram - sram % (1 << 30), align=1 << 30, system=True, uncached=True)
  s = s.after(mem.after(s).index(ROOT_PT // 8 + (HOST >> 39)).store(pte(am.AMDGPU_VM_PDB2, table, table=True)))
  s = s.after(mem.after(s).index(PSP_MSG1 // 8).store(entry))
  return s.after(s.cfield(State.msg1).store(sram % (1 << 30) + HOST)).sink()

@uopfunc
def usb_init_gpu(s:UOp, arch:str) -> UOp: # one program of this machine: it loads a block into the 8051 and runs it, then the next
  node, blocks, kept = s.device, am_init_blocks(arch, False), len(am_init_blocks(arch, True))
  def run(s:UOp, call:UOp) -> UOp: return s.after(make_submit(call, q=queue_param(node, "COMPUTE:0"), deps=(s,)))
  def run_blocks(s:UOp, name:str, blocks:list[tuple]) -> UOp:
    for i, (fn, *args) in enumerate(blocks):
      if fn is not psp_prep_msg1: s = run(s, am_init(s.without_after, arch, [(fn, *args)], name=f"{name}_{i}"))
      else: s = mem_copy(s, usb_mem(node, "sram"), 0, pad_bytes(bytes(args[0]) + bytes(4), 16), host=True) # the host fills it
    return s

  def full(s:UOp) -> UOp: # a reset takes the bars, and ends the copies of a killed process
    s = run_blocks(s, "usb_reset", blocks[:1])
    handle = usb_host(node, "usb_control").after(s).cfield(libusb.struct_libusb_transfer.dev_handle).load()
    s = s.after(UOp.ccall(libusb.libusb_set_interface_alt_setting, handle, 0, 0))
    s = run(run(s, pci_setup(usb_mem(node, "pci_state"), 4)), usb_map_msg1(s.without_after, arch))
    return run_blocks(s, "usb_full", blocks[1:-kept])

  s = run_blocks(s, "usb_state", [(am_init_state,)])
  here = UOp.alloc((1,), dtypes.uint64, device=host_of(), name="partial")
  partial = here.after(UOp.ccall(libc.memcpy, here.after(s).index(0), s.cfield(State.partial), UOp.const(8, dtypes.uint64))).index(0).load()
  s = UOp.cond(partial.eq(0), full, s)
  tables, queues = (gmc_init_tables, USB_HOST_SIZE), [(am_setup_queues,), (pci_export_queues,)]
  return run_blocks(s, "usb_kept", [*blocks[-kept:], tables, *queues]).sink()

# *** device

class AMDDevice(Compiled):
  renderers = [HIPRenderer, AMDLLVMRenderer, HIPCCRenderer]
  timestamp_divider, sleep_timeout_ms = 100.0, 200 # the clock of the gpu ticks 100 times a us
  states = (DevState * 16)()
  ifaces = {"PCI": DevIface(pci_dev_cnt, pci_init_gpu, am_fini, pci_reset_gpu), "USB": DevIface(usb_dev_cnt, usb_init_gpu, am_fini, None)}

  def __init__(self, device:str=""):
    self.iface, self.report = self._select_iface(device), list[str]()
    usb, self.can_recover = self.interface == "USB", self.iface.reset is not None
    self.host_size = USB_HOST_SIZE if usb else HOST_SIZE
    self.state.force_reset, self.state.sdma = getenv("AM_RESET", 0) == 1, not usb and not getenv("AMD_DISABLE_SDMA")
    self.name, arch = self.state.name.decode(), DEV.target("AMD").arch or PCI_IDS[self.state.ids >> 16] # ih_interrupt_handler prints the name
    super().__init__(device, AMDAllocator(self), None, arch, CUS.get(arch, {}) | {"copy": self.state.sdma} | ({"host": self.name} if usb else {}))
    self.target = VERSIONS[arch]["gc"]

    if usb: # the 8051 has no room for the large data of its programs: it is where the first sdma ring would be
      node, self.vram = Device[self.name], TLSFAllocator(RING_SIZE, base=RINGS + RING_SIZE)
      node.allocator.gpu, self.error_state = self, node.error_state

    waves = (32 * self.props["cu"] // (self.props["se"] if not arch.startswith("gfx9") else 1)) & 0xfff
    Compiled.link_bufs |= {to_name(self.device, "waves"): waves, to_name(self.device, "scratch"): lambda b: self.scratch_buffer(b.max_numel())}
    Compiled.link_bufs |= {to_name(self.device, "xcc_barrier_prog"): lambda b: self.xcc_barrier_prog}
    self.prof = AMDProfiler(self.device)

  @functools.cached_property
  def bars(self) -> dict[int, Buffer]: # of a gpu that booted
    if self.interface == "PCI": return pci_bars(self.state)
    return {i: Buffer(self.name, size, options=BufferSpec(external_ptr=start)) for i, (addr, start, size) in enumerate(self.state.bars) if addr}
  @functools.cached_property
  def vram_used(self) -> MMIOInterface|list[int]: # in pages, am_smi reads it
    return self.bars[0].host.view(VRAM_USED, 4, fmt='I') if self.interface == "PCI" else [0]

  def is_am(self) -> bool: return True

  def on_sleep(self):
    if self.state.irq:
      (poller:=select.poll()).register(self.state.irq, select.POLLIN)
      if poller.poll(self.sleep_timeout_ms): os.read(self.state.irq, 8)
    self.report = ih_interrupt_handler(self)
    if self.state.fault: raise RuntimeError("Device is in error state")

  def on_device_hang(self): # the engines start over, with the queues they had
    if not self.can_recover: return # synchronize raises what failed
    report, self.report = self.report + ih_interrupt_handler(self), []
    self.run(self.iface.reset)
    if xccs_for(self.device) > 1: self.xcc_barrier_prog.host.view(fmt='I')[0] = 0
    for tl in (x.timeline.host.view(fmt='Q') for x in (self, Device[host_of(self.device)])): tl[0] = tl[1] # the host waits on this device too
    self.error_state.host.view(fmt='q')[0] = 0
    raise RuntimeError("\n".join(["Device hang detected", *report]))

  def finalize(self):
    super().finalize()
    ih_interrupt_handler(self)
    self.run(self.iface.fini)

  @functools.cached_property
  def xcc_barrier_prog(self) -> Buffer: # a count, and at 256 the program: a wave flushes its l2, counts in and spins until all xccs did
    from tinygrad.runtime.autogen.amd.cdna import ins
    from tinygrad.renderer.amd.dsl import v, s
    enter = [ins.buffer_wbl2(sc0=1, sc1=1), ins.s_waitcnt(0x0f70), ins.v_mov_b32_e32(v[0], 0), ins.v_mov_b32_e32(v[1], 1)]
    enter += [ins.global_atomic_add(vdst=v[1], addr=v[0], data=v[1], saddr=s[0:1], sc0=1, sc1=1), ins.buffer_inv(sc0=1, sc1=1), ins.s_waitcnt(0x0f70)]
    # the count leaves the block of xccs it was in once every xcc counted in
    spin = [ins.global_load_dword(vdst=v[2], addr=v[0], saddr=s[0:1], sc0=1, sc1=1), ins.s_waitcnt(0x0f70), ins.v_xor_b32_e32(v[2], v[2], v[1])]
    spin += [ins.v_cmp_gt_u32_e32(xccs_for(self.device), v[2]), ins.s_cbranch_vccnz(-6 & 0xffff), ins.s_endpgm()]
    image = bytes(256) + b"".join(i.to_bytes() for i in enter + spin)
    return Buffer(self.device, 0x1000, options=BufferSpec(nolru=True, cpu_access=True), initial_value=image.ljust(0x1000, b"\0"))

  def scratch_buffer(self, private_segment_size:int) -> Buffer: # one for every kernel: it grows to the largest private segment
    if getattr(self, "scratch_psize", 0) < (psize:=max(private_segment_size, 128)):
      size_per_thread = round_up(psize, (256 if not self.arch.startswith("gfx9") else 1024) // 64) # a wave is 64 lanes
      size = size_per_thread * 64 * 32 * self.props["cu"] * xccs_for(self.device)
      self.scratch, self.scratch_psize = Buffer(self.device, size, options=BufferSpec(nolru=True), preallocate=True), psize
    return self.scratch

  def collect_prof(self):
    self.prof.collect()
    super().collect_prof()
