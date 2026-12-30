from __future__ import annotations
from typing import Callable
import array, ctypes, fcntl, functools, os, select
from dataclasses import dataclass
from tinygrad.uop.ops import Ops, UOp, uopfunc
from tinygrad.dtype import dtypes
from tinygrad.device import Buffer, BufferSpec, BufferStorage, Allocator, Compiled, Device, DevIface, host_of
from tinygrad.helpers import DEV, getenv, round_up, pluralize, to_name
from tinygrad.engine.realize import exec_kernel, ExecContext
from tinygrad.renderer.cstyle import HIPRenderer, HIPCCRenderer
from tinygrad.renderer.llvmir import AMDLLVMRenderer
from tinygrad.runtime.autogen import hsa
from tinygrad.runtime.autogen.am import am
from tinygrad.runtime.support.memory import TLSFAllocator, MMIOInterface
from tinygrad.runtime.support.system import flock_acquire, pci_list, pci_open, host_paddrs, host_unmap, host_link, bus_addr, filter_visible_devices
from tinygrad.runtime.support.system import ErrorState, PCIDevState, pci_open_sysfs, pci_bars
from tinygrad.runtime.support.queue_amd import RING_SIZE, CUS, AMDProfiler, xccs_for
from tinygrad.runtime.drivers.am import PCI_IDS, VERSIONS, State, am_boot, am_fini, am_recover, gmc_flush_tlb, gfx_setup_ring, sdma_setup_ring
from tinygrad.runtime.drivers.am import ih_interrupt_handler, gmc_init_tables, gmc_vram, gmc_pte, VRAM, HOST, HOST_SIZE, HOST_PTES, VRAM_USED

# *** memory

class AMDAllocator(Allocator['AMDDevice']):

  def __init__(self, dev:AMDDevice):
    super().__init__(dev)
    self.window = TLSFAllocator(HOST_SIZE - 0x1000, base=HOST + 0x1000, block_size=0x1000)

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

# *** pci

def pci_dev_cnt(states:Buffer) -> int: # a row of the states gets what a program cannot find out: which gpu it is
  gpus = filter_visible_devices(pci_list(0x1002, tuple(PCI_IDS)), "AMD")
  for i, (name, pci_id) in enumerate(gpus):
    row = State.from_address(states.host.addr + i * ctypes.sizeof(State))
    row.name, row.ids, row.force_reset = name.encode(), pci_id << 16 | 0x1002, getenv("AM_RESET", 0) == 1
  return len(gpus)

@uopfunc
def pci_init_gpu(s:UOp, arch:str) -> UOp: # one program: from a pci device to a gpu
  s = UOp.cond(s.cfield(PCIDevState.cfg).load().eq(0), lambda s: s.after(pci_open_sysfs(s, 0)), s) # vfio has it open
  return UOp.cond(s.cfield(ErrorState.err).load().eq(0), lambda s: gmc_init_tables(s.after(am_boot(s, arch)), arch), s).sink()

PCIIface = DevIface(pci_init_gpu, am_fini, am_recover)

# *** device

IFACES = {"PCI": (pci_dev_cnt, PCIIface)}

@functools.cache # a flush of the tlb runs on every unmap of host memory
@uopfunc
def gpus(states:UOp, fn:Callable[..., UOp], ids:tuple[int, ...], arch:str, args:tuple) -> UOp: # a gpu is a row of the states
  i = UOp.range(len(ids), next(UOp.unique_num), dtype=dtypes.int)
  start = UOp(Ops.BINARY, arg=bytes(ids)).index(i).load().cast(dtypes.int) * ctypes.sizeof(State)
  return fn(states.shrink(((start, start + ctypes.sizeof(State)),)), arch, *args).end(i).sink()

def run_gpus(states:Buffer, fn:Callable[..., UOp], ids:list[int], *args): # one program runs fn for each of the gpus
  rows = [State.from_address(states.host.addr + i * ctypes.sizeof(State)) for i in ids]
  arch = DEV.target("AMD").arch or PCI_IDS[rows[0].ids >> 16]
  linear = host_link(gpus(UOp.extern((states.nbytes,), dtypes.uint8, host_of(), "am_states"), fn, tuple(ids), arch, args))
  exec_kernel(ExecContext(), call:=linear.src[0].without_after, call.src[0], device=host_of()) # run_linear waits for the host: also for a stuck gpu
  for row in rows:
    err, row.err = row.err, 0
    if err: raise RuntimeError(f"am {row.name.decode()}: {row.err_msg.decode()}")

def init_gpus(states:Buffer, dev:DevIface, ids:list[int]):
  rows = [State.from_address(states.host.addr + i * ctypes.sizeof(State)) for i in ids]
  locks = [flock_acquire(f"am_{row.name.decode()}.lock") for row in rows]
  for lock in locks: fcntl.lockf(lock, fcntl.LOCK_EX) # am_smi does not read a gpu that boots
  for row in rows: # vfio is not a program yet
    if os.path.exists(f"/sys/bus/pci/devices/{(name:=row.name.decode())}/iommu_group"): pci_open(name, row, 0, "bus")
  run_gpus(states, dev.init, ids)
  for lock in locks: fcntl.lockf(lock, fcntl.LOCK_UN)
def fini_gpus(states:Buffer, dev:DevIface, ids:list[int]): run_gpus(states, dev.fini, ids)
def reset_gpus(states:Buffer, dev:DevIface, ids:list[int]): run_gpus(states, dev.reset, ids)

@dataclass(frozen=True)
class AMDQueue: ring:Buffer; write_ptr:Buffer; doorbell:Buffer; put_value:Buffer; params:tuple # noqa: E702

class AMDDevice(Compiled):
  renderers = [HIPRenderer, AMDLLVMRenderer, HIPCCRenderer]
  timestamp_divider, sleep_timeout_ms, can_recover, host_size = 100.0, 200, True, HOST_SIZE # the clock of the gpu ticks 100 times a us
  allocator:AMDAllocator
  states:Buffer # of the type: its gpus are of one interface and one arch
  interface:str
  gpu:DevIface
  gpu_cnt:int

  def __init__(self, device:str=""):
    if not hasattr(AMDDevice, "states"):
      states, wanted = Buffer(host_of(), size:=16 * ctypes.sizeof(State), initial_value=bytes(size)), DEV.target("AMD").interface.removeprefix("MOCK")
      found = ((name, iface, cnt) for name, (dev_cnt, iface) in IFACES.items() if wanted in ("", name) and (cnt:=dev_cnt(states)))
      if (first:=next(found, None)) is None: raise RuntimeError("no AMD gpu found")
      AMDDevice.states, (AMDDevice.interface, AMDDevice.gpu, AMDDevice.gpu_cnt) = states, first
      Compiled.link_bufs[to_name(host_of(), "am_states")] = states

    self.id, self.queues, self.report = int(device.split(":")[1]) if ":" in device else 0, dict[str, AMDQueue](), list[str]()
    if self.id >= AMDDevice.gpu_cnt: raise RuntimeError(f"AMD:{self.id} does not exist ({pluralize('device', AMDDevice.gpu_cnt)} available)")
    self.state = State.from_address(AMDDevice.states.host.addr + self.id * ctypes.sizeof(State))
    self.name, arch = self.state.name.decode(), DEV.target("AMD").arch or PCI_IDS[self.state.ids >> 16]
    props = CUS.get(arch, {}) | {"copy": int(not getenv("AMD_DISABLE_SDMA"))}
    boot = [functools.partial(fn, AMDDevice.states, AMDDevice.gpu) for fn in (init_gpus, fini_gpus, reset_gpus)]
    super().__init__(device, AMDAllocator(self), None, arch, props, DevIface(*boot))
    self.target = VERSIONS[arch]["gc"]

    # the ring and its pointers are made when a program first links them
    names, queues = ("ring", "write_ptr", "doorbell", "put_value"), ("COMPUTE:0", *[f"COPY:{i}" for i in range(8)])
    Compiled.link_bufs |= {to_name(self.device, n, q): lambda b, n=n, q=q: getattr(self.queue(q), n) for q in queues for n in names}
    waves = (32 * self.props["cu"] // (self.props["se"] if not arch.startswith("gfx9") else 1)) & 0xfff
    Compiled.link_bufs |= {to_name(self.device, "waves"): waves, to_name(self.device, "scratch"): lambda b: self.scratch_buffer(b.max_numel())}
    Compiled.link_bufs |= {to_name(self.device, "xcc_barrier_prog"): lambda b: self.xcc_barrier_prog}
    self.prof = AMDProfiler(self.device)

  @functools.cached_property
  def bars(self) -> dict[int, Buffer]: return pci_bars(self.state) # of a gpu that booted
  @functools.cached_property
  def vram_used(self) -> MMIOInterface: return self.bars[0].host.view(VRAM_USED, 4, fmt='I') # in pages, am_smi reads it

  def count(self) -> int: return AMDDevice.gpu_cnt
  def is_am(self) -> bool: return True
  def run(self, fn:Callable[..., UOp], *args): run_gpus(AMDDevice.states, fn, [self.id], *args) # a program of am, on this gpu

  def on_sleep(self):
    if self.state.irq:
      (poller:=select.poll()).register(self.state.irq, select.POLLIN)
      if poller.poll(self.sleep_timeout_ms): os.read(self.state.irq, 8)
    self.report = ih_interrupt_handler(self)
    if self.state.fault: raise RuntimeError("Device is in error state")

  def on_device_hang(self): # the engines start over, with the queues they had
    report, self.report = self.report + ih_interrupt_handler(self), []
    self.iface.reset([self.id])
    for q in self.queues.values():
      q.put_value.host[:] = q.write_ptr.host[:] = bytes(8)
      self.setup_ring(*q.params)
    if xccs_for(self.device) > 1: self.xcc_barrier_prog.host.view(fmt='I')[0] = 0
    for tl in (x.timeline.host.view(fmt='Q') for x in (self, Device[host_of(self.device)])): tl[0] = tl[1] # the host waits on this device too
    self.error_state.host.view(fmt='q')[0] = 0
    raise RuntimeError("\n".join(["Device hang detected", *report]))

  def finalize(self):
    super().finalize()
    ih_interrupt_handler(self)
    self.iface.fini([self.id])

  def queue(self, name:str) -> AMDQueue:
    if name in self.queues: return self.queues[name]
    rptr, wptr = (getattr(hsa.amd_queue_t, f"{x}_dispatch_id").offset for x in ("read", "write"))
    spec = BufferSpec(uncached=True, cpu_access=True)
    ring = Buffer(host_of(), RING_SIZE, options=spec, preallocate=True)
    gart = Buffer(host_of(), 0x100, options=spec, initial_value=bytes(0x100))
    eop = Buffer(self.device, 0x1000, preallocate=True, allocator=self.allocator) if name.startswith("COMPUTE") else None
    doorbell = self.setup_ring(*(params:=(ring, gart, rptr, wptr, eop, int(name.split(":")[1]))))
    put_value = Buffer(host_of(), 8, initial_value=bytes(8))
    self.queues[name] = AMDQueue(ring, gart.view(8, wptr).ensure_allocated(), doorbell, put_value, params)
    return self.queues[name]

  def setup_ring(self, ring:Buffer, gart:Buffer, rptr:int, wptr:int, eop:Buffer|None, idx:int) -> Buffer: # its doorbell. sdma has no eop
    ring_va, gart_va = ring.get_buf(self.device), gart.get_buf(self.device)
    args = (ring_va, ring.nbytes, gart_va + rptr, gart_va + wptr)
    if eop is None: self.run(sdma_setup_ring, *args, idx)
    else: self.run(gfx_setup_ring, *args, eop._buf, eop.nbytes, idx)
    doorbell = am.AMDGPU_NAVI10_DOORBELL_sDMA_ENGINE0 + idx * 0xA if eop is None else am.AMDGPU_NAVI10_DOORBELL_MEC_RING0
    return self.bars[2].view(8, doorbell * 8).ensure_allocated()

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
