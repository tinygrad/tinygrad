from __future__ import annotations
from typing import Any, Callable, cast
import os, array, ctypes, struct, functools, mmap, errno, contextlib, itertools, atexit, select, fcntl
from dataclasses import dataclass, replace
from tinygrad.codegen.hcq2 import to_name
from tinygrad.uop.ops import UOp, uopfunc
from tinygrad.engine.realize import run_linear, exec_kernel, ExecContext
from tinygrad.device import BufferStorage, BufferSpec, Buffer, Device, Allocator, Compiled, host_of
from tinygrad.dtype import dtypes
from tinygrad.helpers import DEV, getenv, round_up, colored, pluralize, pad_bytes
from tinygrad.renderer.cstyle import HIPRenderer, HIPCCRenderer
from tinygrad.renderer.llvmir import AMDLLVMRenderer
from tinygrad.runtime.autogen import kfd, hsa, amdgpu_drm, libusb
from tinygrad.runtime.autogen.am import am
from tinygrad.runtime.support.memory import TLSFAllocator, MMIOInterface
from tinygrad.runtime.support.system import FileIOInterface, MAP_FIXED, MAP_NORESERVE, mem_copy
from tinygrad.runtime.support.system import flock_acquire, pci_list, pci_open, host_paddrs, host_unmap, host_link, bus_addr, filter_visible_devices
from tinygrad.runtime.support.queue_amd import SQTT, PMC, SQTT_ITRACE_SE_MASK, RING_SIZE, CUS, ProfileSQTTEvent, ProfilePMCEvent, PMCSample # noqa: F401
from tinygrad.runtime.support.queue_amd import gc_for, xccs_for, se_for, pmc_on, sqtt_on, prof_slots, pmc_schedule
from tinygrad.runtime.ops_asm24 import ASM24Device, usb_open, usb_mem
from tinygrad.runtime.drivers.am import PCI_IDS, State, state_for, am_init, am_fini, gmc_flush_tlb, gfx_setup_ring, sdma_setup_ring
from tinygrad.runtime.drivers.am import am_init_state, am_init_blocks, am_reset, am_recover, psp_prep_msg1, VERSIONS
from tinygrad.runtime.drivers.am import ih_interrupt_handler, gmc_init_pages, gmc_map_msg1, gmc_pte, VRAM, HOST, HOST_SIZE, VRAM_USED
if getenv("IOCTL"): import extra.hip_gpu_driver.hip_ioctl  # noqa: F401 # pylint: disable=unused-import

# *****************
# the gpu of the kernel's amdgpu: the kernel boots it, maps its memory and makes its queues

class KFDAllocator(Allocator['AMDDevice']):
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    return self.dev.iface.alloc(size, host=options.host, uncached=options.uncached, cpu_access=options.cpu_access or not self.dev.props["copy"])

  def _free(self, storage:BufferStorage, options:BufferSpec):
    self.dev.synchronize()
    self.dev.iface.free(storage)
  def _map(self, buf:Buffer) -> BufferStorage: return self.dev.iface.map(buf)
  def _unmap(self, mapping:BufferStorage): self.dev.iface.unmap(mapping)

class KFDIface:
  kfd:FileIOInterface|None = None
  event_page:Buffer
  gpus:list[FileIOInterface] = []
  count:int = 0
  can_recover = False

  def _is_usable_gpu(self, gpu_id):
    with contextlib.suppress(OSError): return int(gpu_id.read()) != 0
    return False

  def __init__(self, dev, device_id):
    self.dev = dev

    kfd_topo_path = "/sys/devices/virtual/kfd/kfd/topology/nodes"

    # Initialize KFD interface during first run
    if KFDIface.kfd is None:
      KFDIface.kfd = FileIOInterface("/dev/kfd", os.O_RDWR)
      gpus = [g for g in FileIOInterface(kfd_topo_path).listdir() if self._is_usable_gpu(FileIOInterface(f"{kfd_topo_path}/{g}/gpu_id"))]
      KFDIface.gpus = filter_visible_devices(sorted(gpus, key=lambda x: int(x.split('/')[-1])), "AMD")
      KFDIface.count = len(KFDIface.gpus)

    if device_id >= len(KFDIface.gpus): raise RuntimeError(f"No device found for {device_id}. Requesting more devices than the system has?")

    self.gpu_id = int(FileIOInterface(f"{kfd_topo_path}/{KFDIface.gpus[device_id]}/gpu_id").read())
    self.props = {(p:=l.split())[0]: int(p[1]) for l in FileIOInterface(f"{kfd_topo_path}/{KFDIface.gpus[device_id]}/properties").read().splitlines()}
    self.dev_sysfs_path = f"/sys/class/drm/renderD{self.props['drm_render_minor']}/device"
    ip_base = f"{self.dev_sysfs_path}/ip_discovery/die/0"
    id2ip = {am.GC_HWID: am.GC_HWIP, am.SDMA0_HWID: am.SDMA0_HWIP, am.NBIF_HWID: am.NBIF_HWIP}
    ip_hw = [(id2ip[int(hwid)], int(hwid)) for hwid in FileIOInterface(ip_base).listdir() if hwid.isnumeric() and int(hwid) in id2ip]
    self.ip_versions = {ip:tuple(int(FileIOInterface(f'{ip_base}/{hw}/0/{part}').read()) for part in ['major','minor','revision']) for ip,hw in ip_hw}
    self.drm_fd = FileIOInterface(f"/dev/dri/renderD{self.props['drm_render_minor']}", os.O_RDWR)

    self.kfd_ver = ((ver_st:=kfd.AMDKFD_IOC_GET_VERSION(KFDIface.kfd)).major_version, ver_st.minor_version)
    kfd.AMDKFD_IOC_ACQUIRE_VM(KFDIface.kfd, drm_fd=self.drm_fd.fd, gpu_id=self.gpu_id)
    if self.kfd_ver >= (1,14): kfd.AMDKFD_IOC_RUNTIME_ENABLE(KFDIface.kfd, mode_mask=0)

    self.target:tuple[int, ...] = ((trgt:=self.props['gfx_target_version']) // 10000, (trgt // 100) % 100, trgt % 100)
    self.arch = "gfx%d%x%x" % self.target
    assert (self.target in ((9,4,2),(9,5,0))) or self.target[0] in (11, 12), f"Unsupported arch: {self.arch}, only RDNA3+ and CDNA3+"

    self.xccs = self.props.get('num_xcc', 1)
    self.se_cnt = self.props['array_count'] // self.props['simd_arrays_per_engine'] // self.xccs
    self.cu_cnt = self.props['simd_count'] // self.props['simd_per_cu'] // self.xccs
    self.waves_per_cu = self.props['max_waves_per_simd'] * self.props['simd_per_cu']
    self.wave_cnt = (self.cu_cnt * self.waves_per_cu) if self.target[0] != 9 else min(self.cu_cnt * 40, self.se_cnt * self.xccs * 512)

    gc, nbio = ("%d.%d.%d" % self.ip_versions[ip] for ip in (am.GC_HWIP, am.NBIF_HWIP))
    wgps = itertools.product(range(self.se_cnt), range(2), range(self.props['cu_per_simd_array'] // 2))
    wgp_mask = sum(1 << i for i, (se, sa, wgp) in enumerate(wgps) if self.is_wgp_active(0, se, sa, wgp))
    self.target_props = {"gc": gc, "nbio": nbio, "xccs": self.xccs, "se": self.se_cnt, "cu": self.cu_cnt, "doorbells": self.xccs,
                         "cu_per_sa": self.props['cu_per_simd_array'], "lds": self.props['lds_size_in_kb'], "wgp_mask": wgp_mask}
    if pmc_on() or sqtt_on(): self.require_profile_mode()

  @property
  def copy(self) -> int: # the kernel may have no sdma queue left
    if getenv("AMD_DISABLE_SDMA"): return 0
    with contextlib.suppress(OSError):
      self.dev.queue("COPY:0")
      return 1
    return 0

  def alloc(self, size:int, host=False, uncached=False, cpu_access=False, contiguous=False, cpu_addr=None) -> BufferStorage:
    flags = kfd.KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | kfd.KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | kfd.KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE

    if uncached: flags |= kfd.KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | kfd.KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED | kfd.KFD_IOC_ALLOC_MEM_FLAGS_GTT
    else: flags |= (kfd.KFD_IOC_ALLOC_MEM_FLAGS_USERPTR if host else kfd.KFD_IOC_ALLOC_MEM_FLAGS_VRAM)

    # Make mapped cpu address to be uncachable
    if cpu_addr is not None: flags |= kfd.KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | kfd.KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED

    if cpu_access or host: flags |= kfd.KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC

    if flags & kfd.KFD_IOC_ALLOC_MEM_FLAGS_USERPTR:
      buf = addr = cpu_addr or FileIOInterface.anon_mmap(0, size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED | mmap.MAP_ANONYMOUS, 0)
    else: buf, addr = 0, FileIOInterface.anon_mmap(0, size, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | MAP_NORESERVE, 0)

    try: mem = kfd.AMDKFD_IOC_ALLOC_MEMORY_OF_GPU(self.kfd, va_addr=addr, size=size, gpu_id=self.gpu_id, flags=flags, mmap_offset=buf)
    except OSError as e:
      if e.errno == errno.EINVAL and (flags & kfd.KFD_IOC_ALLOC_MEM_FLAGS_VRAM) and cpu_access:
        raise MemoryError("Cannot allocate host-visible VRAM. Ensure the resizable BAR option is enabled on your system.") from e
      if e.errno == errno.ENOMEM: raise MemoryError(f"Cannot allocate {size} bytes: no memory is available.") from e
      raise

    if not (flags & kfd.KFD_IOC_ALLOC_MEM_FLAGS_USERPTR):
      buf = self.drm_fd.mmap(mem.va_addr, mem.size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED | MAP_FIXED, mem.mmap_offset)
      assert addr == buf == mem.va_addr

    self._map_handle(mem.handle)
    return BufferStorage(mem.va_addr, mem, MMIOInterface(mem.va_addr, mem.size, fmt='B') if cpu_access or host else None)

  def free(self, storage:BufferStorage):
    self._unmap_handle(storage.meta.handle)
    if storage.buf: FileIOInterface.munmap(storage.buf, storage.meta.size)
    kfd.AMDKFD_IOC_FREE_MEMORY_OF_GPU(self.kfd, handle=storage.meta.handle)

  def unmap(self, mapping:BufferStorage):
    handle, owned = mapping.meta
    self._unmap_handle(handle)
    if owned: kfd.AMDKFD_IOC_FREE_MEMORY_OF_GPU(self.kfd, handle=handle)

  def map(self, buf:Buffer) -> BufferStorage:
    if buf.device.split(":")[0] in {"CPU", "PYTHON", "NPY"}:
      if buf._buf % 0x1000: raise RuntimeError("Host mapping requires a page-aligned address")
      return replace(mem:=self.alloc(buf.nbytes, host=True, cpu_addr=buf._buf), meta=(mem.meta.handle, True))
    self._map_handle(buf.meta.handle)
    return BufferStorage(buf._buf, (buf.meta.handle, False))

  def _map_handle(self, handle):
    gpus = (ctypes.c_int32 * 1)(self.gpu_id)
    stm = kfd.AMDKFD_IOC_MAP_MEMORY_TO_GPU(self.kfd, handle=handle, device_ids_array_ptr=ctypes.addressof(gpus), n_devices=1)
    assert stm.n_success == 1

  def _unmap_handle(self, handle):
    gpus = (ctypes.c_int32 * 1)(self.gpu_id)
    stm = kfd.AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU(self.kfd, handle=handle, device_ids_array_ptr=ctypes.addressof(gpus), n_devices=1)
    assert stm.n_success == 1

  def create_queue(self, ring:Buffer, gart:Buffer, rptr:int, wptr:int, eop_buffer:Buffer|None, idx:int) -> Buffer:
    if not hasattr(self, 'queue_event_arr'):
      if not hasattr(KFDIface, 'event_page'):
        KFDIface.event_page = Buffer(self.dev.device, 0x8000, options=BufferSpec(uncached=True), preallocate=True, allocator=self.dev.allocator)
        kfd.AMDKFD_IOC_CREATE_EVENT(KFDIface.kfd, event_page_offset=KFDIface.event_page.meta.handle)
      else: self._map_handle(KFDIface.event_page.meta.handle)
      self.queue_event_arr = (kfd.struct_kfd_event_data * 3)(*[kfd.struct_kfd_event_data(event_id=kfd.AMDKFD_IOC_CREATE_EVENT(
        KFDIface.kfd, event_type=t, auto_reset=int(t == kfd.KFD_IOC_EVENT_SIGNAL)).event_id)
        for t in (kfd.KFD_IOC_EVENT_SIGNAL, kfd.KFD_IOC_EVENT_MEMORY, kfd.KFD_IOC_EVENT_HW_EXCEPTION)])

    queue_type, ctl_stack_size, ctx_save_restore_size, cwsr_buffer = kfd.KFD_IOC_QUEUE_TYPE_SDMA, 0, 0, None
    if eop_buffer is not None:
      # https://gitlab.freedesktop.org/agd5f/linux/-/blob/a1fc9f584c4aaf8bc1ebfa459fc57a3f26a290d8/drivers/gpu/drm/amd/amdkfd/kfd_queue.c#L391
      sgrp_size_per_cu, hwreg_size_per_cu = 0x4000, 0x1000
      lds_size_per_cu = self.props["lds_size_in_kb"] << 10 if self.target[:2] == (9,5) else 0x10000
      vgpr_size_per_cu = 0x60000 if self.target in {(11,0,0), (11,0,1), (11,5,1), (12,0,0), (12,0,1)} else 0x80000 if self.target[0] == 9 else 0x40000
      wg_data_size = round_up((vgpr_size_per_cu + sgrp_size_per_cu + lds_size_per_cu + hwreg_size_per_cu) * self.cu_cnt, mmap.PAGESIZE)
      ctl_stack_size = round_up((12 if self.target[0] != 9 else 8) * self.wave_cnt + 8 + 40, mmap.PAGESIZE)
      queue_type, ctx_save_restore_size = kfd.KFD_IOC_QUEUE_TYPE_COMPUTE, wg_data_size + ctl_stack_size
      cwsr_buffer_size = round_up((ctx_save_restore_size + round_up(self.wave_cnt * 32, 64)) * self.xccs, mmap.PAGESIZE)
      self.cwsr_buffer = cwsr_buffer = Buffer(self.dev.device, cwsr_buffer_size, preallocate=True, allocator=self.dev.allocator)

    # a pm4 compute queue runs on one xcc: each xcc gets its queue on the same ring, their doorbells are in a row
    xccs = self.xccs if queue_type == kfd.KFD_IOC_QUEUE_TYPE_COMPUTE else 1
    queues = [kfd.AMDKFD_IOC_CREATE_QUEUE(KFDIface.kfd, ring_base_address=ring._buf, ring_size=ring.nbytes, gpu_id=self.gpu_id,
      queue_type=queue_type, queue_percentage=kfd.KFD_MAX_QUEUE_PERCENTAGE|(xcc_id<<8), queue_priority=getenv("AMD_KFD_QUEUE_PRIORITY", 7),
      eop_buffer_address=eop_buffer._buf if eop_buffer else 0, eop_buffer_size=eop_buffer.nbytes if eop_buffer else 0,
      ctl_stack_size=ctl_stack_size, ctx_save_restore_address=cwsr_buffer._buf if cwsr_buffer else 0, ctx_save_restore_size=ctx_save_restore_size,
      write_pointer_address=gart._buf+wptr, read_pointer_address=gart._buf+rptr+8*xcc_id) for xcc_id in range(xccs)]

    if not hasattr(self, 'doorbells'):
      self.doorbells_base = queues[0].doorbell_offset & (~0x1fff) # doorbell is two pages
      self.doorbells = cast(FileIOInterface, KFDIface.kfd).mmap(0, 0x2000, mmap.PROT_READ|mmap.PROT_WRITE, mmap.MAP_SHARED, self.doorbells_base)

    return Buffer("CPU", 8 * xccs,
      options=BufferSpec(external_ptr=self.doorbells + queues[0].doorbell_offset - self.doorbells_base), preallocate=True)

  def sleep(self, tm:int):
    kfd.AMDKFD_IOC_WAIT_EVENTS(KFDIface.kfd, events_ptr=ctypes.addressof(self.queue_event_arr), num_events=3, wait_for_all=0, timeout=tm)
    if self.queue_event_arr[1].memory_exception_data.gpu_id or self.queue_event_arr[2].hw_exception_data.gpu_id: self.on_device_hang()

  def on_device_hang(self):
    def _str(st): return ' '.join(f'{k[0]}={getattr(st, k[0])}' for k in st._real_fields_)

    # try to collect fault info if not already set from sleep().
    if not self.queue_event_arr[1].memory_exception_data.gpu_id and not self.queue_event_arr[2].hw_exception_data.gpu_id:
      with contextlib.suppress(RuntimeError): self.sleep(tm=1)

    report = []
    if self.queue_event_arr[1].memory_exception_data.gpu_id:
      report += [f"MMU fault: 0x{self.queue_event_arr[1].memory_exception_data.va:X} | {_str(self.queue_event_arr[1].memory_exception_data.failure)}"]
    if self.queue_event_arr[2].hw_exception_data.gpu_id: report += [f"HW fault: {_str(self.queue_event_arr[2].hw_exception_data)}"]

    raise RuntimeError("\n".join(report))

  def require_profile_mode(self, can_set_mode=True):
    if self.target[0] == 9: return
    fn = f'{self.dev_sysfs_path}/power_dpm_force_performance_level'
    if (perflevel:=FileIOInterface(fn).read().strip()) != 'profile_standard':
      if can_set_mode:
        atexit.register(lambda: os.system(f"echo '{perflevel}' | sudo tee {fn} > /dev/null"))
        os.system(f"echo 'profile_standard' | sudo tee {fn} > /dev/null")
        self.require_profile_mode(can_set_mode=False)
      else:
        raise RuntimeError("PMC/SQTT requires stable power state: run `amd-smi set -l stable_std` for KFD iface")

  @functools.cached_property
  def drm_dev_info(self) -> amdgpu_drm.struct_drm_amdgpu_info_device:
    amdgpu_drm.DRM_IOCTL_AMDGPU_INFO(self.drm_fd, query=amdgpu_drm.AMDGPU_INFO_DEV_INFO,
      return_pointer=ctypes.addressof(inf:=amdgpu_drm.struct_drm_amdgpu_info_device()), return_size=ctypes.sizeof(inf))
    return inf
  def is_wgp_active(self, xcc, se, sa, wgp) -> bool: return ((self.drm_dev_info.cu_bitmap[se % 4][sa + (se // 4) * 2] >> (2 * wgp)) & 0x3) == 0x3

# *****************
# the gpu of a pci device: am boots it, python and the programs of am share its state

class PCIIface:
  host_size, copy, can_recover = HOST_SIZE, int(not getenv("AMD_DISABLE_SDMA")), True
  host_paddrs, host_unmap = staticmethod(host_paddrs), staticmethod(host_unmap)
  target_props:dict[str, Any] = {} # its arch says it all
  vram_used:Any

  def __init__(self, dev:AMDDevice, dev_id:int):
    self.dev, self.report = dev, list[str]()
    gpus = filter_visible_devices(pci_list(0x1002, tuple(PCI_IDS)), "AMD")
    if dev_id >= len(gpus): raise RuntimeError(f"AMD:{dev_id} does not exist ({pluralize('device', len(gpus))} available)")
    self.count, (self.name, pci_id) = len(gpus), gpus[dev_id]
    self.arch, self.host_dev = DEV.target("AMD").arch or PCI_IDS[pci_id], Device.canonicalize(f"{host_of()}:{dev_id}")

    # the memory of the gpu, and its state: python and the programs share it
    fcntl.lockf(lock_fd:=flock_acquire(f"am_{self.name}.lock"), fcntl.LOCK_EX) # am_smi does not read a gpu that boots
    state = Buffer(host_of(), sz:=ctypes.sizeof(State), initial_value=bytes(sz))
    self.state = State.from_address(state.host.addr)
    self.bars = pci_open(self.name, self.state, 0, "bus") # no flr on amd

    # what the programs link to
    Compiled.link_bufs[to_name(self.host_dev, "am_state")] = state

    # boot
    self.state.force_reset = getenv("AM_RESET", 0) == 1
    self.run(am_init_state)
    self.run(am_init, am_init_blocks(self.arch, bool(self.state.partial)))
    self.vram_used = self.bars[0].host.view(VRAM_USED, 4, fmt='I') # in pages, am_smi reads it
    self.vram_used[0] = 0
    fcntl.lockf(lock_fd, fcntl.LOCK_UN)

  def run(self, fn:Callable[..., UOp], *args): # a program of am, on this gpu
    linear = host_link(fn(state_for(self.host_dev), self.arch, *args))
    exec_kernel(ExecContext(), call:=linear.src[0].without_after, call.src[0], device=host_of()) # run_linear waits for the host: also for a stuck gpu
    err, self.state.err = self.state.err, 0
    if err: raise RuntimeError(f"am {self.name}: {self.state.err_msg.decode()}")

  def create_queue(self, ring:Buffer, gart:Buffer, rptr:int, wptr:int, eop:Buffer|None, idx:int) -> Buffer: # its doorbell. sdma has no eop
    ring_va, gart_va = ring.get_buf(self.dev.device), gart.get_buf(self.dev.device)
    args = (ring_va, ring.nbytes, gart_va + rptr, gart_va + wptr)
    if eop is None: self.run(sdma_setup_ring, *args, idx)
    else: self.run(gfx_setup_ring, *args, eop._buf, eop.nbytes, idx)
    doorbell = am.AMDGPU_NAVI10_DOORBELL_sDMA_ENGINE0 + idx * 0xA if eop is None else am.AMDGPU_NAVI10_DOORBELL_MEC_RING0
    return self.bars[2].view(8, doorbell * 8).ensure_allocated()

  def p2p_paddrs(self, paddr:int, size:int) -> tuple[list[int], bool]: # its vram, for another gpu: over xgmi in a hive, else system memory
    start = paddr + (self.state.paddr_base if self.state.hive else bus_addr(self.bars[0]))
    return list(range(start, start + size, 0x1000)), not self.state.hive

  def sleep(self, timeout:int):
    if self.state.irq:
      (poller:=select.poll()).register(self.state.irq, select.POLLIN)
      if poller.poll(timeout): os.read(self.state.irq, 8)
    self.report = ih_interrupt_handler(self)
    if self.state.fault: raise RuntimeError("Device is in error state")

  def on_device_hang(self): # the engines start over, with the queues they had
    report, self.report = self.report + ih_interrupt_handler(self), []
    self.run(am_recover)
    for q in self.dev.queues.values():
      q.put_value.host[:] = q.write_ptr.host[:] = bytes(8)
      self.create_queue(*q.params)
    if xccs_for(self.dev.device) > 1: self.dev.xcc_barrier_prog.host.view(fmt='I')[0] = 0
    for tl in (x.timeline.host.view(fmt='Q') for x in (self.dev, Device[host_of(self.dev.device)])): tl[0] = tl[1] # the host waits on this device too
    self.dev.error_state.host.view(fmt='q')[0] = 0
    raise RuntimeError("\n".join(["Device hang detected", *report]))

  def device_fini(self):
    ih_interrupt_handler(self)
    self.run(am_fini)

# the gpu behind a usb controller: am runs on the 8051, a block at a time

@uopfunc
def usb_prep_msg1(s:UOp, arch:str, data:memoryview) -> UOp: # msg1 is the sram of the 8051: vram is far from it, the host fills its sram fast
  return mem_copy(s, usb_mem(s.device, "sram", dtypes.uint32), 0, pad_bytes(bytes(data) + b'\x00' * 4, 16), host=True).sink()

class USBIface(PCIIface):
  host_size, copy, can_recover = 2 << 20, 0, False # kernels copy, its sdma is not used

  def host_paddrs(self, addr:int, size:int) -> list[int]: return list(range(addr, addr + size, 0x1000))
  def host_unmap(self, paddr:int, size:int): pass

  def __init__(self, dev:AMDDevice, dev_id:int):
    self.dev, self.count, self.host = dev, 1, Device.canonicalize(f"ASM24:{dev_id}")
    self.name, node = self.host, cast(ASM24Device, Device[self.host])
    self.bars, pci_id = usb_open(self.host, cfg:=4) # the fd of its config space is its bus
    dev.error_state = node.error_state
    self.arch = DEV.target("AMD").arch or PCI_IDS[pci_id]

    self.state = State.from_buffer(bytearray(sz:=ctypes.sizeof(State)))
    sram = cast(Buffer, Compiled.link_bufs[to_name(self.host, "sram")]).ensure_allocated()
    for i, bar in self.bars.items(): self.state.bars[i] = bar._buf
    self.node_state = cast(Buffer, Compiled.link_bufs.setdefault(to_name(self.host, "am_state"), Buffer(self.host, sz))) # programs stay linked to it

    # the 8051 has no room for the large data of its programs: it is in vram, past what a boot uses
    self.state.cfg, self.state.force_reset = cfg, getenv("AM_RESET", 0) == 1
    self.vram, node.allocator.gpu = TLSFAllocator(16 << 20, base=256 << 20), self
    self.vram_used = [0]
    self.run(am_init_state)
    blocks = am_init_blocks(self.arch, bool(self.state.partial))
    # all are built before one compiles: that moves the numbers of the loops, and their cache keys
    blocks = [(usb_prep_msg1, *args) if init_hw is psp_prep_msg1 else (init_hw, *args) for init_hw, *args in blocks]
    steps = [(init_hw, init_hw(state_for(self.host), self.arch, *args)) for init_hw, *args in blocks]
    for init_hw, program in steps:
      self.run_program(program)
      if init_hw is am_reset: # a reset takes the bars, and ends the copies of a killed process
        libusb.libusb_set_interface_alt_setting(node.handle, 0, 0)
        usb_open(self.host, cfg)
        self.state.msg1 = gmc_map_msg1(self, sram._buf)

  def on_device_hang(self): pass # synchronize raises what failed

  def run(self, fn:Callable[..., UOp], *args): self.run_program(fn(state_for(self.host), self.arch, *args))

  def run_program(self, program:UOp):
    self.node_state.host[:] = bytes(self.state)
    run_linear(host_link(program), update_stats=False)
    ctypes.memmove(ctypes.addressof(self.state), self.node_state.host[:], ctypes.sizeof(State))
    err, self.state.err = self.state.err, 0
    if err: raise RuntimeError(f"am {self.name}: {self.state.err_msg.decode()}")

# *****************
# the device: its memory is planned here

class AMDAllocator(Allocator['AMDDevice']):
  def __init__(self, dev:AMDDevice):
    super().__init__(dev)
    dev.iface.vram, self.host_ptes = gmc_init_pages(dev.iface)
    self.window = TLSFAllocator(dev.iface.host_size - 0x1000, base=HOST + 0x1000, block_size=0x1000)

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    paddr = self.dev.iface.vram.alloc(size:=round_up(size, 0x1000))
    self.dev.iface.vram_used[0] += size // 0x1000
    cpu_access = options.host or options.cpu_access or not self.dev.props["copy"]
    return BufferStorage(VRAM[options.uncached] + paddr, paddr, self.dev.iface.bars[0].host.view(paddr, size) if cpu_access else None)

  def _free(self, storage:BufferStorage, options:BufferSpec):
    self.dev.synchronize()
    vram = self.dev.iface.vram
    self.dev.iface.vram_used[0] -= vram.blocks[storage.meta - vram.base][0] // 0x1000
    vram.free(storage.meta)

  def _map(self, buf:Buffer) -> BufferStorage: # host memory, where the cpu has it, or memory of another gpu
    iface, peer, size, system = self.dev.iface, Device[buf.device], round_up(buf.nbytes, 0x1000), True
    if buf._buf % 0x1000: raise RuntimeError("Host mapping requires a page-aligned address")
    if isinstance(peer, AMDDevice): paddrs, system = peer.iface.p2p_paddrs(buf.meta, size)
    elif isinstance(buf.meta, int): paddrs = list(range(bar:=bus_addr(buf), bar + size, 0x1000)) # a bar of pci_open
    else: paddrs = iface.host_paddrs(buf._buf, size)
    flags = gmc_pte(iface.arch, 0, am.AMDGPU_VM_PTB, 0, system=system, uncached=True, snooped=True)
    ptes = array.array('Q', [paddr | flags for paddr in paddrs])
    self.write_ptes(va:=self.window.alloc(len(ptes) * 0x1000), ptes)
    return BufferStorage(va, (len(ptes), None if isinstance(buf.meta, int) else paddrs[0]))

  def _unmap(self, mapping:BufferStorage):
    pages, paddr = mapping.meta
    self.write_ptes(mapping.buf, array.array('Q', bytes(pages * 8)))
    self.dev.iface.run(gmc_flush_tlb)
    if paddr is not None: self.dev.iface.host_unmap(paddr, pages * 0x1000)
    self.window.free(mapping.buf)

  def write_ptes(self, va:int, ptes:array.array): # one write, whatever the size
    self.dev.iface.bars[0].host.view(self.host_ptes + (va - HOST) // 0x1000 * 8, len(ptes) * 8, fmt='Q')[:] = ptes

@dataclass(frozen=True)
class AMDQueue: ring:Buffer; write_ptr:Buffer; doorbell:Buffer; put_value:Buffer; params:tuple # noqa: E702

def _mock(iface, name=None): return type(name or f"MOCK{iface.__name__}", (iface,), {})

class AMDDevice(Compiled):
  renderers = [HIPRenderer, AMDLLVMRenderer, HIPCCRenderer]
  ifaces = [KFDIface, PCIIface, USBIface, _mock(KFDIface, "MOCKIface"), _mock(KFDIface), _mock(PCIIface), _mock(USBIface)]
  timestamp_divider = 100.0  # AMD GPU clock: ticks/us
  sleep_timeout_ms = 200

  def is_am(self) -> bool: return isinstance(self.iface, PCIIface)

  def __init__(self, device:str=""):
    self.iface = self._select_iface(device)
    self.can_recover, self.queues = self.iface.can_recover, dict[str, AMDQueue]()
    allocator = KFDAllocator(self) if isinstance(self.iface, KFDIface) else AMDAllocator(self)
    super().__init__(device, allocator, None, arch=(arch:=self.iface.arch), props=CUS.get(arch, {}) | self.iface.target_props | {"copy": 0})
    self.props["copy"] = self.iface.copy # queue setup allocates buffers that check it
    self.target = self.iface.target if isinstance(self.iface, KFDIface) else VERSIONS[arch]["gc"]

    # the ring and its pointers are made when a program first links them
    names, queues = ("ring", "write_ptr", "doorbell", "put_value"), ("COMPUTE:0", *[f"COPY:{i}" for i in range(8)])
    Compiled.link_bufs |= {to_name(self.device, n, q): lambda b, n=n, q=q: getattr(self.queue(q), n) for q in queues for n in names}
    waves = (32 * self.props["cu"] // (self.props["se"] if not arch.startswith("gfx9") else 1)) & 0xfff
    Compiled.link_bufs |= {to_name(self.device, "waves"): waves, to_name(self.device, "scratch"): lambda b: self.scratch_buffer(b.max_numel())}
    Compiled.link_bufs |= {to_name(self.device, "xcc_barrier_prog"): lambda b: self.xcc_barrier_prog}

    self.pmc_enabled, self.sqtt_enabled, self.prof_slots, self.prof_read = pmc_on(), sqtt_on(), prof_slots(), 0
    self.sqtt_win = (getenv("SQTT_BUFFER_SIZE", 256) << 20) // self.prof_slots # mb, per shader engine
    Compiled.link_bufs |= {to_name(self.device, n): lambda b, n=n: getattr(self, n) for n in ("prof_log", "pmc_buf", "sqtt_buf", "sqtt_wptrs")}

  def on_device_hang(self): self.iface.on_device_hang()

  def queue(self, name:str) -> AMDQueue:
    if name in self.queues: return self.queues[name]
    rptr, wptr = (getattr(hsa.amd_queue_t, f"{x}_dispatch_id").offset for x in ("read", "write"))
    spec = BufferSpec(uncached=True, cpu_access=True)
    ring_dev, allocator = (self.device, self.allocator) if isinstance(self.iface, (KFDIface, USBIface)) else (host_of(), None)
    ring = Buffer(ring_dev, RING_SIZE, options=spec, preallocate=True, allocator=allocator)
    gart = Buffer(ring_dev, 0x100, options=spec, initial_value=bytes(0x100), allocator=allocator)
    eop = Buffer(self.device, 0x1000, preallocate=True, allocator=self.allocator) if name.startswith("COMPUTE") else None
    doorbell = self.iface.create_queue(*(params:=(ring, gart, rptr, wptr, eop, int(name.split(":")[1]))))
    put_value = Buffer(self.props.get("host", host_of()), 8, initial_value=bytes(8))
    self.queues[name] = AMDQueue(ring, gart.view(8, wptr).ensure_allocated(), doorbell, put_value, params)
    return self.queues[name]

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

  def _prof_buffer(self, size:int, dtype, uncached:bool=True) -> Buffer:
    spec = BufferSpec(nolru=True, uncached=uncached, cpu_access=True)
    return Buffer(self.device, nbytes:=size * dtype.itemsize, options=spec, initial_value=bytes(nbytes))

  @functools.cached_property
  def prof_log(self) -> Buffer: return self._prof_buffer(1 + self.prof_slots, dtypes.uint64)
  @functools.cached_property
  def pmc_sched(self) -> list[PMCSample]: return [smp for smp, _, _ in pmc_schedule(self.device)]
  @property
  def pmc_size(self) -> int: return self.pmc_sched[-1].off + self.pmc_sched[-1].size
  @functools.cached_property
  def pmc_buf(self) -> Buffer: return self._prof_buffer(self.pmc_size * self.prof_slots, dtypes.uint8)
  @functools.cached_property
  def sqtt_ses(self) -> int: return se_for(self.device) * xccs_for(self.device)
  @functools.cached_property
  def sqtt_buf(self) -> Buffer: return self._prof_buffer(self.sqtt_win * self.prof_slots * self.sqtt_ses, dtypes.uint8, uncached=False)
  @functools.cached_property
  def sqtt_wptrs(self) -> Buffer: return self._prof_buffer(self.prof_slots * self.sqtt_ses, dtypes.uint32)

  def sqtt_trace(self, slot:int, se:int) -> bytes:
    off, gc = (se * self.prof_slots + slot) * self.sqtt_win, gc_for(self.device)
    wptr = (self.sqtt_wptrs.host.view(fmt='I')[slot * self.sqtt_ses + se] & 0x1FFFFFFF) * 32
    if gc.version[:2] == (11, 0): wptr -= (((self.sqtt_buf._buf + off) // 32) & 0x1FFFFFFF) * 32
    assert 0 <= wptr <= self.sqtt_win, f"{wptr} > {self.sqtt_win}, should never happen"
    if wptr >= self.sqtt_win - 32: # the wptr stops at the last dword when the window overflows
      print(colored(f"{self.device}: Warning: SQTT buffer is full (SE {se})! Increase SQTT buffer with SQTT_BUFFER_SIZE=X (in MB)", "yellow"))
    blob = bytes(self.sqtt_buf.host.view(fmt='B')[off:off + wptr])
    return (struct.pack('<Q', 0x11 | (4 << 13) | (0xf << 16) | (se << 24)) + blob) if gc.version[0] == 9 else blob

  def collect_prof(self):
    if self.pmc_enabled or self.sqtt_enabled:
      log = self.prof_log.host.view(fmt='Q')
      if (lost:=log[0] - self.prof_read - self.prof_slots) > 0:
        print(colored(f"{self.device}: Warning: {lost} kernel profiles were overwritten: synchronize more often or raise PROF_SLOTS", "yellow"))
      for k in range(max(self.prof_read, log[0] - self.prof_slots), log[0]):
        slot, tag = k % self.prof_slots, log[1 + k % self.prof_slots]
        if self.pmc_enabled:
          blob = bytes(self.pmc_buf.host.view(fmt='B')[slot * self.pmc_size:(slot + 1) * self.pmc_size])
          Compiled.profile_events.append(ProfilePMCEvent(self.device, tag, self.pmc_sched, blob, k))
        for se in range(self.sqtt_ses if self.sqtt_enabled else 0):
          itrace = bool((SQTT_ITRACE_SE_MASK.value >> se) & 1)
          Compiled.profile_events.append(ProfileSQTTEvent(self.device, tag, se, self.sqtt_trace(slot, se), itrace, k))
      self.prof_read = log[0]
    super().collect_prof()
