from __future__ import annotations
import array, atexit, contextlib, ctypes, errno, fcntl, functools, itertools, mmap, os, select
from dataclasses import replace
from typing import Any, cast
from tinygrad.uop.ops import Ops, UOp, uopfunc
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.device import Buffer, BufferSpec, BufferStorage, Allocator, Compiled, Device, DevIface, host_of
from tinygrad.helpers import DEV, getenv, pad_bytes, round_up, temp, to_name
from tinygrad.codegen.hcq2 import make_submit, queue_param
from tinygrad.renderer.cstyle import HIPRenderer, HIPCCRenderer
from tinygrad.renderer.llvmir import AMDLLVMRenderer
from tinygrad.runtime.autogen import amdgpu_drm, kfd, libc, libusb
from tinygrad.runtime.autogen.am import am
from tinygrad.runtime.support.c import ioctl_cmd
from tinygrad.runtime.support.memory import TLSFAllocator, MMIOInterface
from tinygrad.runtime.support.system import FileIOInterface, MAP_FIXED, MAP_NORESERVE, wait_cond, write_sysfs, mem_copy, filter_visible_devices
from tinygrad.runtime.support.system import pci_list, pci_dev_open, pci_lockf, pci_bars, pci_setup, host_paddrs, host_unmap, bus_addr
from tinygrad.runtime.ops_asm24 import ASM24Device, usb_host, usb_mem, usb_open
from tinygrad.runtime.drivers.am import PCI_IDS, VERSIONS, State, ips_for, am_init, am_boot, am_setup_queues, am_fini, am_recover
from tinygrad.runtime.drivers.am import am_init_state, am_init_blocks, psp_prep_msg1, vram_for
from tinygrad.runtime.drivers.am import ih_interrupt_handler, gmc_init_tables, gmc_flush_tlb, gmc_vram, gmc_pte
from tinygrad.runtime.drivers.am import VRAM, HOST, HOST_SIZE, HOST_PTES, VRAM_USED, SDMA_RINGS, RINGS, RING_SIZE, QUEUE_PTRS, ROOT_PT, PSP_MSG1
from tinygrad.runtime.support.queue_amd import SQTT, PMC, ProfileSQTTEvent, ProfilePMCEvent, PMCSample # noqa: F401 # saved profiles name them here
from tinygrad.runtime.support.queue_amd import CUS, AMDProfiler, QueueState, xccs_for, pmc_on, sqtt_on
if getenv("IOCTL"): import extra.hip_gpu_driver.hip_ioctl  # noqa: F401 # pylint: disable=unused-import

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
  _fields_ = [("queues", QueueState * (1 + SDMA_RINGS)), ("kfd", ctypes.c_int32), ("drm", ctypes.c_int32)] + \
             [(name, ctypes.c_uint32) for name in ("gpu_id", "render_minor", "xccs", "queue_priority", "ctl_stack_size", "ctx_save_restore_size")] + \
             [("cwsr_size", ctypes.c_uint64), ("events", kfd.struct_kfd_event_data * 3)] # queues: compute, then the sdma engines

# *** kfd: the kernel boots the gpu, maps its memory and makes its queues

KFD_MEM = kfd.KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | kfd.KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | kfd.KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
KFD_VRAM = KFD_MEM | kfd.KFD_IOC_ALLOC_MEM_FLAGS_VRAM
KFD_UNCACHED = KFD_MEM | kfd.KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | kfd.KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
KFD_GTT = KFD_UNCACHED | kfd.KFD_IOC_ALLOC_MEM_FLAGS_GTT | kfd.KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC

kfd_event_page = (ctypes.c_uint64 * 1)() # its handle: a process has one, for all its gpus
Compiled.link_bufs["kfd_event_page"] = lambda b: Buffer(host_of(), 8, memoryview(kfd_event_page))

@functools.cache
def kfd_nodes() -> list[dict[str, int]]: # the gpus of the kernel: the properties of each, and its shader engines and cus in an xcc
  nodes, path = [], "/sys/devices/virtual/kfd/kfd/topology/nodes"
  for i in sorted(FileIOInterface(path).listdir(), key=int) if FileIOInterface.exists("/dev/kfd") else []:
    with contextlib.suppress(OSError): # the gpu may be of another container
      node = {"num_xcc": 1, "gpu_id": int(FileIOInterface(f"{path}/{i}/gpu_id").read())}
      node |= {(prop:=line.split())[0]: int(prop[1]) for line in FileIOInterface(f"{path}/{i}/properties").read().splitlines()}
      if node["gpu_id"] == 0: continue # a cpu
      node["se"] = node["array_count"] // node["simd_arrays_per_engine"] // node["num_xcc"]
      node["cu"] = node["simd_count"] // node["simd_per_cu"] // node["num_xcc"]
      nodes.append(node)
  return filter_visible_devices(nodes, "AMD")

@functools.cache
def kfd_dev_cnt() -> int: # a row gets which gpu it is, and what its queues need
  for row, node in zip(AMDDevice.states, kfd_nodes()):
    row.gpu_id, row.render_minor, row.xccs = node["gpu_id"], node["drm_render_minor"], node["num_xcc"]
    row.queue_priority = getenv("AMD_KFD_QUEUE_PRIORITY", 7)

    # https://gitlab.freedesktop.org/agd5f/linux/-/blob/a1fc9f584c4aaf8bc1ebfa459fc57a3f26a290d8/drivers/gpu/drm/amd/amdkfd/kfd_queue.c#L391
    cu, target, gfx9 = node["cu"], node["gfx_target_version"], node["gfx_target_version"] < 100000
    waves = min(cu * 40, node["se"] * row.xccs * 512) if gfx9 else cu * node["max_waves_per_simd"] * node["simd_per_cu"]
    vgprs = 0x60000 if target in {110000, 110001, 110501, 120000, 120001} else 0x80000 if gfx9 else 0x40000
    lds, sgprs, hwregs = node["lds_size_in_kb"] << 10 if target // 100 == 905 else 0x10000, 0x4000, 0x1000
    row.ctl_stack_size = round_up((8 if gfx9 else 12) * waves + 48, mmap.PAGESIZE)
    row.ctx_save_restore_size = round_up((vgprs + sgprs + lds + hwregs) * cu, mmap.PAGESIZE) + row.ctl_stack_size
    row.cwsr_size = round_up((row.ctx_save_restore_size + round_up(waves * 32, 64)) * row.xccs, mmap.PAGESIZE)
  return len(kfd_nodes())

def kfd_props(node:dict[str, int]) -> dict[str, Any]: # what the compiler has to know
  ips = f"/sys/class/drm/renderD{node['drm_render_minor']}/device/ip_discovery/die/0"
  vers = [[FileIOInterface(f"{ips}/{ip}/0/{part}").read().strip() for part in ("major", "minor", "revision")] for ip in (am.GC_HWID, am.NBIF_HWID)]

  drm, info = FileIOInterface(f"/dev/dri/renderD{node['drm_render_minor']}", os.O_RDWR), amdgpu_drm.struct_drm_amdgpu_info_device()
  amdgpu_drm.DRM_IOCTL_AMDGPU_INFO(drm, query=amdgpu_drm.AMDGPU_INFO_DEV_INFO, return_pointer=ctypes.addressof(info), return_size=ctypes.sizeof(info))
  wgps = itertools.product(range(node["se"]), range(2), range(node["cu_per_simd_array"] // 2))
  wgp_mask = sum(((info.cu_bitmap[se % 4][sa + (se // 4) * 2] >> (2 * wgp)) & 0x3 == 0x3) << i for i, (se, sa, wgp) in enumerate(wgps))
  props = {"gc": ".".join(vers[0]), "nbio": ".".join(vers[1]), "se": node["se"], "cu": node["cu"], "cu_per_sa": node["cu_per_simd_array"]}
  return props | {"xccs": node["num_xcc"], "doorbells": node["num_xcc"], "lds": node["lds_size_in_kb"], "wgp_mask": wgp_mask, "copy_queues": 1}

def kfd_ioctl(s:UOp, ioctl:functools.partial, outs:tuple[str, ...]=(), err:str="", **fields:UOp|int) -> list[UOp]: # the kernel fills in outs
  fd, struct_t = s.cfield(DevState.kfd).load().cast(dtypes.int32), ioctl.args[3]
  words = [UOp.const(0, dtypes.uint64)] * (struct_t.SIZE // 8)
  for field, val in ((getattr(struct_t, name), val) for name, val in fields.items()):
    words[field.offset // 8] |= UOp.const(val, dtypes.uint64) << field.offset % 8 * 8
  args = UOp.placeholder((len(words),), dtypes.uint64, addrspace=AddrSpace.REG)
  args = args.after(*[args.after(s).index(i).store(word) for i, word in enumerate(words)])
  rc = UOp.ccall(libc.dll.ioctl, fd, UOp.const(ioctl_cmd(ioctl), dtypes.uint32), args.index(0))
  s = wait_cond(s.after(rc), lambda s: (s, rc.eq(0)), timeout_ms=0, err=err or f"{struct_t.__name__[len('struct_kfd_'):-len('_args')]} failed")
  got = [(args.after(s).index(field.offset // 8).load() >> field.offset % 8 * 8, field.size) for field in (getattr(struct_t, name) for name in outs)]
  return [s] + [word.cast({4: dtypes.uint32, 8: dtypes.uint64}[size]) for word, size in got]

def kfd_map(s:UOp, handle:UOp) -> UOp:
  gpus = UOp.placeholder((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  addr = UOp.ccall(libc.memset, gpus.after(s).index(0), 0, UOp.const(4, dtypes.uint64)) # it returns where the memory is
  s = s.after(gpus.after(addr).index(0).store(s.cfield(DevState.gpu_id).load()))
  return kfd_ioctl(s, kfd.AMDKFD_IOC_MAP_MEMORY_TO_GPU, handle=handle, device_ids_array_ptr=addr, n_devices=1)[0]

def kfd_mmap(s:UOp, addr:UOp|int, size:UOp|int, prot:int, flags:int, fd:UOp|int, offset:UOp|int) -> UOp:
  size, offset = UOp.const(size, dtypes.uint64), UOp.const(offset, dtypes.int64)
  return UOp.ccall(libc.mmap, UOp.const(addr, dtypes.uint64).after(s), size, prot, flags, fd, offset)

def kfd_alloc(s:UOp, size:UOp|int, flags:int) -> tuple[UOp, UOp, UOp]: # memory at one address here and on the gpu, and its handle
  gpu_id, drm = s.cfield(DevState.gpu_id).load(), s.cfield(DevState.drm).load().cast(dtypes.int32)
  va = kfd_mmap(s, 0, size, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | MAP_NORESERVE, -1, 0)
  s, handle, offset = kfd_ioctl(s, kfd.AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, ("handle", "mmap_offset"), va_addr=va, size=size, gpu_id=gpu_id, flags=flags)
  mapped = kfd_mmap(s, va, size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED | MAP_FIXED, drm, offset)
  return kfd_map(s.after(mapped), handle), va, handle

@uopfunc
def kfd_make_events(s:UOp, arch:str) -> UOp:
  page, fd = UOp.extern((1,), dtypes.uint64, s.device, "kfd_event_page"), s.cfield(DevState.kfd).load().cast(dtypes.int32)
  def make_page(s:UOp) -> UOp:
    s, _, handle = kfd_alloc(s, 0x8000, KFD_GTT)
    s = kfd_ioctl(s, kfd.AMDKFD_IOC_CREATE_EVENT, event_page_offset=handle)[0]
    return s.after(page.after(s).index(0).store(handle))
  s = s.after(UOp.ccall(libc.dll.flock, fd, fcntl.LOCK_EX)) # the first of the gpus that boot at once makes the page
  s = UOp.cond(page.after(s).index(0).load().eq(0), make_page, s)
  s = s.after(UOp.ccall(libc.dll.flock, fd.after(s), fcntl.LOCK_UN))
  s = kfd_map(s, page.after(s).index(0).load())

  for i, kind in enumerate((kfd.KFD_IOC_EVENT_SIGNAL, kfd.KFD_IOC_EVENT_MEMORY, kfd.KFD_IOC_EVENT_HW_EXCEPTION)):
    s, event_id = kfd_ioctl(s, kfd.AMDKFD_IOC_CREATE_EVENT, ("event_id",), event_type=kind, auto_reset=int(kind == kfd.KFD_IOC_EVENT_SIGNAL))
    s = s.after(s.cfield(DevState.events).reshape((3, -1))[i].cfield(kfd.struct_kfd_event_data.event_id).store(event_id))
  return s.sink()

@uopfunc
def kfd_make_queue(s:UOp, arch:str, i:int) -> UOp: # compute has a queue on every xcc: their ring is the same, their doorbells are in a row
  s, ring, _ = kfd_alloc(s, RING_SIZE, KFD_GTT)
  s, ptrs, _ = kfd_alloc(s, 0x1000, KFD_GTT) # the write pointer, then the read pointer of each xcc
  args:dict[str, UOp|int] = dict(ring_base_address=ring, ring_size=RING_SIZE, write_pointer_address=ptrs)
  args |= {name: s.cfield(getattr(DevState, name)).load() for name in ("gpu_id", "queue_priority")}
  if i == 0:
    s, eop, _ = kfd_alloc(s, 0x1000, KFD_VRAM)
    s, cwsr, _ = kfd_alloc(s, s.cfield(DevState.cwsr_size).load(), KFD_VRAM)
    args |= dict(eop_buffer_address=eop, eop_buffer_size=0x1000, ctx_save_restore_address=cwsr)
    args |= {name: s.cfield(getattr(DevState, name)).load() for name in ("ctx_save_restore_size", "ctl_stack_size")}
    kind, xccs, err = kfd.KFD_IOC_QUEUE_TYPE_COMPUTE, s.cfield(DevState.xccs).load(), ""
  else: kind, xccs, err = kfd.KFD_IOC_QUEUE_TYPE_SDMA, UOp.const(1), "no sdma queue is left, use AMD_DISABLE_SDMA=1"

  state = s.cfield(DevState.queues).reshape((1 + SDMA_RINGS, -1))[i]
  slot = (xcc:=UOp.range(xccs.cast(dtypes.int), next(UOp.unique_num), dtype=dtypes.int)).cast(dtypes.uint64) * 8
  args |= dict(queue_type=kind, queue_percentage=kfd.KFD_MAX_QUEUE_PERCENTAGE | xcc << 8, read_pointer_address=ptrs + 8 + slot)
  made, doorbell = kfd_ioctl(s.after(xcc), kfd.AMDKFD_IOC_CREATE_QUEUE, ("doorbell_offset",), err, **args)
  s = s.after(UOp(Ops.NOOP).after(state.after(made).cfield(QueueState.doorbell).store(doorbell - slot)).end(xcc))

  # the doorbells of a process are two pages of /dev/kfd
  offset, fd = state.after(s).cfield(QueueState.doorbell).load(), s.cfield(DevState.kfd).load().cast(dtypes.int32)
  page = kfd_mmap(s, 0, 0x2000, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, fd, offset & ~0x1fff)
  row = [(QueueState.ring, ring), (QueueState.write_ptr, ptrs), (QueueState.doorbell, page + (offset & 0x1fff)), (QueueState.put_value, 0)]
  return s.after(*[state.after(page).cfield(field).store(val) for field, val in row]).sink()

@uopfunc
def kfd_init_gpu(s:UOp, arch:str) -> UOp: # one program: from a gpu of the kernel to its queues
  path = UOp.placeholder((32,), dtypes.uint8, addrspace=AddrSpace.REG)
  minor, fmt = s.cfield(DevState.render_minor).load(), UOp(Ops.BINARY, arg=b"/dev/dri/renderD%d\0")
  named = UOp.ccall(libc.dll.sprintf, path.after(s).index(0), fmt.index(0), minor)
  files = [UOp(Ops.BINARY, arg=b"/dev/kfd\0").index(0), path.after(named).index(0)]
  fds = [UOp.ccall(libc.dll.open, file, os.O_RDWR | os.O_CLOEXEC) for file in files]
  s = s.after(*[s.cfield(field).store(fd.cast(dtypes.uint32)) for field, fd in zip((DevState.kfd, DevState.drm), fds)])
  s = wait_cond(s, lambda s: (s, (fds[0] >= 0) & (fds[1] >= 0)), timeout_ms=0, err="/dev/kfd or its render node does not open")

  s, major, minor = kfd_ioctl(s, kfd.AMDKFD_IOC_GET_VERSION, ("major_version", "minor_version"))
  s = kfd_ioctl(s, kfd.AMDKFD_IOC_ACQUIRE_VM, drm_fd=s.cfield(DevState.drm).load(), gpu_id=s.cfield(DevState.gpu_id).load())[0]
  s = UOp.cond((major << 16 | minor) >= (1 << 16 | 14), lambda s: kfd_ioctl(s, kfd.AMDKFD_IOC_RUNTIME_ENABLE, mode_mask=0)[0], s)
  s = s.after(kfd_make_events(s, arch))
  s = s.after(kfd_make_queue(s, arch, 0))
  return UOp.cond(s.cfield(DevState.sdma).load().ne(0), lambda s: s.after(kfd_make_queue(s, arch, 1)), s).sink()

class KFDAllocator(Allocator['AMDDevice']):
  @functools.cached_property
  def kfd(self) -> FileIOInterface: return FileIOInterface(fd=self.dev.state.kfd) # of a gpu that booted
  @functools.cached_property
  def drm(self) -> FileIOInterface: return FileIOInterface(fd=self.dev.state.drm)

  def _alloc(self, size:int, options:BufferSpec, cpu_addr:int|None=None) -> BufferStorage: # cpu_addr: the memory is there already
    cpu_access, userptr = options.host or options.cpu_access or not self.dev.props["copy"], options.host and not options.uncached
    flags = KFD_UNCACHED if options.uncached or cpu_addr else KFD_MEM
    if options.uncached: flags |= kfd.KFD_IOC_ALLOC_MEM_FLAGS_GTT
    else: flags |= kfd.KFD_IOC_ALLOC_MEM_FLAGS_USERPTR if userptr else kfd.KFD_IOC_ALLOC_MEM_FLAGS_VRAM
    if cpu_access: flags |= kfd.KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC

    prot, kind = (mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED) if userptr else (0, mmap.MAP_PRIVATE | MAP_NORESERVE)
    addr = cpu_addr or FileIOInterface.anon_mmap(0, size, prot, kind | mmap.MAP_ANONYMOUS, 0)
    args = dict(va_addr=addr, size=size, gpu_id=self.dev.state.gpu_id, flags=flags, mmap_offset=addr if userptr else 0)
    try: mem = kfd.AMDKFD_IOC_ALLOC_MEMORY_OF_GPU(self.kfd, **args)
    except OSError as e:
      hint = ". Ensure the resizable BAR option is enabled on your system" if e.errno == errno.EINVAL and cpu_access and not userptr else ""
      raise MemoryError(f"Cannot allocate {size} bytes{hint}") from e
    if not userptr: self.drm.mmap(addr, mem.size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED | MAP_FIXED, mem.mmap_offset)
    self.gpu_map(kfd.AMDKFD_IOC_MAP_MEMORY_TO_GPU, mem.handle)
    return BufferStorage(addr, mem, MMIOInterface(addr, mem.size, fmt='B') if cpu_access else None)

  def _free(self, storage:BufferStorage, options:BufferSpec):
    self.dev.synchronize()
    self.gpu_map(kfd.AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, storage.meta.handle)
    FileIOInterface.munmap(storage.buf, storage.meta.size)
    kfd.AMDKFD_IOC_FREE_MEMORY_OF_GPU(self.kfd, handle=storage.meta.handle)

  def _map(self, buf:Buffer) -> BufferStorage: # host memory gets a handle of this gpu, memory of another gpu has one
    if isinstance(Device[buf.device], AMDDevice):
      self.gpu_map(kfd.AMDKFD_IOC_MAP_MEMORY_TO_GPU, buf.meta.handle)
      return BufferStorage(buf._buf, (buf.meta.handle, False))
    if buf._buf % 0x1000: raise RuntimeError("Host mapping requires a page-aligned address")
    return replace(mem:=self._alloc(buf.nbytes, BufferSpec(host=True), buf._buf), meta=(mem.meta.handle, True))

  def _unmap(self, mapping:BufferStorage):
    handle, owned = mapping.meta
    self.gpu_map(kfd.AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, handle)
    if owned: kfd.AMDKFD_IOC_FREE_MEMORY_OF_GPU(self.kfd, handle=handle)

  def gpu_map(self, ioctl:functools.partial, handle:int):
    gpus = (ctypes.c_uint32 * 1)(self.dev.state.gpu_id)
    assert ioctl(self.kfd, handle=handle, device_ids_array_ptr=ctypes.addressof(gpus), n_devices=1).n_success == 1

def kfd_wait_events(dev:AMDDevice, timeout_ms:int) -> list[str]: # what the gpu faulted with
  events, fd = dev.state.events, cast(KFDAllocator, dev.allocator).kfd
  kfd.AMDKFD_IOC_WAIT_EVENTS(fd, events_ptr=ctypes.addressof(events), num_events=3, wait_for_all=0, timeout=timeout_ms)
  def _str(st): return ' '.join(f'{k[0]}={getattr(st, k[0])}' for k in st._real_fields_)
  mem, hw = events[1].memory_exception_data, events[2].hw_exception_data
  report = [f"MMU fault: 0x{mem.va:X} | {_str(mem.failure)}"] if mem.gpu_id else []
  if hw.gpu_id: report += [f"HW fault: {_str(hw)}"]
  dev.state.fault = len(report) > 0
  return report

def kfd_require_profile_mode(node:dict[str, int]): # pmc and sqtt need a stable power state
  power = f"/sys/class/drm/renderD{node['drm_render_minor']}/device/power_dpm_force_performance_level"
  atexit.register(write_sysfs, power, FileIOInterface(power).read().strip(), "Failed to restore the power state")
  write_sysfs(power, "profile_standard", "PMC/SQTT requires a stable power state")

# *** pci

@functools.cache
def pci_dev_cnt() -> int: # a row gets what a program cannot find out: which gpu it is
  gpus = filter_visible_devices(pci_list(0x1002, tuple(PCI_IDS)), "AMD")
  for row, (name, pci_id) in zip(AMDDevice.states, gpus):
    row.name, row.ids, row.lock_path = name.encode(), pci_id << 16 | 0x1002, temp(f"am_{name}.lock").encode()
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
  return s.after(s.cfield(State.msg1).store(sram % (1 << 30) | HOST)).sink() # sdcc loses a sum with a multiple of 1 << 32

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
  ifaces = {"KFD": DevIface(kfd_dev_cnt, kfd_init_gpu, None, None), "PCI": DevIface(pci_dev_cnt, pci_init_gpu, am_fini, pci_reset_gpu),
            "USB": DevIface(usb_dev_cnt, usb_init_gpu, am_fini, None)}

  def __init__(self, device:str=""):
    self.iface, self.report = self._select_iface(device), list[str]()
    usb, self.can_recover, self.name = self.interface == "USB", self.iface.reset is not None, self.state.name.decode()
    self.state.force_reset, self.state.sdma = getenv("AM_RESET", 0) == 1, not usb and not getenv("AMD_DISABLE_SDMA")
    self.state.power_limit = max(round(watts), 1) if (watts:=getenv("AM_POWER_LIMIT", 0.0)) > 0 else 0
    self.state.clocks = ("high", "auto", "low").index(getenv("AM_PERF_LEVEL", "auto" if watts > 0 else "high"))
    self.host_size = USB_HOST_SIZE if usb else HOST_SIZE
    allocator:Allocator = KFDAllocator(self) if self.interface == "KFD" else AMDAllocator(self)

    if self.interface == "KFD":
      version, props = (node:=kfd_nodes()[self.id])["gfx_target_version"], kfd_props(node)
      self.target = (version // 10000, version // 100 % 100, version % 100)
      arch = DEV.target("AMD").arch or "gfx%d%x%x" % self.target
      assert self.target in ((9,4,2), (9,5,0)) or self.target[0] in (11, 12), f"Unsupported arch: {arch}, only RDNA3+ and CDNA3+"
      if (pmc_on() or sqtt_on()) and self.target[0] != 9: kfd_require_profile_mode(node)
    else:
      arch = DEV.target("AMD").arch or PCI_IDS[self.state.ids >> 16]
      self.target, props = VERSIONS[arch]["gc"], {"copy_queues": min(len(ips_for(arch, "sdma")), SDMA_RINGS)}
      if usb: props["host"] = self.name
    super().__init__(device, allocator, None, arch, CUS.get(arch, {}) | props | {"copy": self.state.sdma})

    if usb: # the 8051 has no room for the large data of its programs: it is where the first sdma ring would be
      controller, self.vram = cast(ASM24Device, Device[self.name]), TLSFAllocator(RING_SIZE, base=RINGS + RING_SIZE)
      controller.allocator.gpu, self.error_state = self, controller.error_state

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

  def is_am(self) -> bool: return self.interface != "KFD"

  def on_sleep(self):
    if self.state.irq:
      (poller:=select.poll()).register(self.state.irq, select.POLLIN)
      if poller.poll(self.sleep_timeout_ms): os.read(self.state.irq, 8)
    self.report = ih_interrupt_handler(self) if self.is_am() else kfd_wait_events(self, self.sleep_timeout_ms)
    if self.state.fault: raise RuntimeError("Device is in error state")

  def on_device_hang(self): # the engines start over, with the queues they had
    if self.interface == "KFD": raise RuntimeError("\n".join(["Device hang detected", *kfd_wait_events(self, 1)]))
    if not self.can_recover: return # a usb gpu: synchronize raises what failed
    report, self.report = self.report + ih_interrupt_handler(self), []
    self.run(self.iface.reset)
    if xccs_for(self.device) > 1: self.xcc_barrier_prog.host.view(fmt='I')[0] = 0
    for tl in (x.timeline.host.view(fmt='Q') for x in (self, Device[host_of(self.device)])): tl[0] = tl[1] # the host waits on this device too
    self.error_state.host.view(fmt='q')[0] = 0
    raise RuntimeError("\n".join(["Device hang detected", *report]))

  def finalize(self):
    super().finalize()
    if not self.is_am(): return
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
