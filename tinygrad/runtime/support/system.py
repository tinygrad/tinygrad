from __future__ import annotations
import os, mmap, array, ctypes, fcntl, contextlib, functools, struct, pathlib, dataclasses
from typing import Callable, cast
from tinygrad.uop.ops import Ops, UOp, KernelInfo, uopfunc
from tinygrad.dtype import dtypes, AddrSpace, DType
from tinygrad.device import Buffer, BufferSpec, BufferStorage, Compiled, host_of
from tinygrad.helpers import DEV, round_up, to_tuple, temp, getenv, pluralize
from tinygrad.codegen.hcq2 import patch, make_submit, queue_param, get_time_ms
from tinygrad.codegen.compile import compile_linear
from tinygrad.engine.realize import link_linear
from tinygrad.renderer import Estimates
from tinygrad.runtime.autogen import libc, pci, vfio
from tinygrad.runtime.support import c
from tinygrad.runtime.support.memory import MMIOInterface, TLSFAllocator

class FileIOInterface:
  def __init__(self, path:str="", flags:int=os.O_RDONLY, fd:int|None=None):
    self.path:str = path
    self.fd:int = fd or os.open(path, flags)
  def __del__(self):
    if hasattr(self, 'fd'): os.close(self.fd)
  def ioctl(self, request, arg): return fcntl.ioctl(self.fd, request, arg)
  def mmap(self, start, sz, prot, flags, offset): return FileIOInterface._mmap(start, sz, prot, flags, self.fd, offset)
  def read(self, size=None, binary=False, offset=None):
    if offset is not None: return os.pread(self.fd, size, offset)
    with open(self.fd, "rb" if binary else "r", closefd=False) as file: return file.read(size)
  def write(self, content, binary=False, offset=None):
    if offset is not None: return os.pwrite(self.fd, content, offset)
    with open(self.fd, "wb" if binary else "w", closefd=False) as file: file.write(content)
  def listdir(self): return os.listdir(self.path)
  def seek(self, offset): os.lseek(self.fd, offset, os.SEEK_SET)
  @staticmethod
  def _mmap(start, sz, prot, flags, fd, offset):
    x = libc.mmap(start, sz, prot, flags, fd, offset)
    if x == 0xffffffffffffffff: raise OSError(f"Failed to mmap {sz} bytes at {hex(start)}: {os.strerror(ctypes.get_errno())}")
    return x
  @staticmethod
  def anon_mmap(start, sz, prot, flags, offset): return FileIOInterface._mmap(start, sz, prot, flags, -1, offset)
  @staticmethod
  def munmap(buf, sz): return libc.munmap(buf, sz)
  @staticmethod
  def exists(path): return os.path.exists(path)
  @staticmethod
  def readlink(path): return os.readlink(path)
  @staticmethod
  def eventfd(initval, flags=None): return FileIOInterface(fd=os.eventfd(initval, flags))

MAP_FIXED, MAP_NORESERVE = 0x10, 0x400

def write_sysfs(path:str, value:str, msg:str, expected:str|None=None):
  if FileIOInterface(path, os.O_RDONLY).read().splitlines()[0] != (expected or value):
    os.system(cmd:=f"sudo sh -c 'echo {value} > {path}'")
    if FileIOInterface(path, os.O_RDONLY).read().splitlines()[0] != (expected or value): raise RuntimeError(f"{msg}. Please run {cmd} manually.")

@dataclasses.dataclass
class PCIAllocationMeta: has_cpu_mapping:bool; hMemory:int=0 # noqa: E702

# *** uops helpers

def mem_load(s:UOp, mem:UOp, i:UOp|int) -> tuple[UOp, UOp]: return s.after(val:=mem.after(s).index(i).load()), val
def mem_store(s:UOp, mem:UOp, i:UOp|int, val:UOp|int) -> UOp: return s.after(mem.after(s).index(i).store(UOp.const(val, dtypes.uint32)))

def mem_copy(s:UOp, mem:UOp, addr:UOp|int, data:bytes, rows=(), host=False) -> UOp: # rows: words the program fills in, there. host: data is here
  src = patch(UOp.alloc((n:=round_up(len(data), 4),), dtypes.uint8, device=host_of() if host else s.device, name="data"), (), data.ljust(n, b'\0'))
  copied = UOp.ccall(libc.memcpy, mem.after(s).index(addr // 4), src.index(0), UOp.const(n, dtypes.uint64))
  return s.after(patch(mem.bitcast(dtypes.uint8).after(copied), [(addr + off, val) for off, val in rows]))

def sleep(s:UOp, secs:float) -> UOp: return s.after(UOp.ccall(libc.usleep, UOp.const(int(secs * 1e6), dtypes.uint32).after(s)))

# *** errors

class ErrorState(c.Struct):
  _fields_ = [("err", ctypes.c_uint64), ("err_msg", ctypes.c_char * 64)]

def wait_cond(s:UOp, cb:Callable, mask=0xffffffff, value:UOp|int|bool=True, timeout_ms=10000, err="") -> UOp: # may time out without err
  start, miss = get_time_ms(s), UOp.placeholder((1,), dtypes.bool, addrspace=AddrSpace.REG)
  loop = UOp.loop(next(UOp.unique_num), s, start)
  read, val = cb(s.after(loop))
  polled = miss.after(read).index(0).store((val if val.dtype is dtypes.bool else val & mask) != value)
  alive = s.after(polled).cfield(ErrorState.err).load().eq(0) & (get_time_ms(polled) - start < timeout_ms)
  s = s.after(polled.backedge(loop, miss.after(polled).index(0).load() & alive))
  if not err: return s

  # The first error stays, the waits after it do not wait
  failed = miss.after(s).index(0).load() & s.cfield(ErrorState.err).load().eq(0)
  words = memoryview(err.encode().ljust(ErrorState.err_msg.size, b"\0")).cast("I")
  def fail(s:UOp) -> UOp:
    msg = s.cfield(ErrorState.err_msg).bitcast(dtypes.uint32)
    return s.after(s.cfield(ErrorState.err).store(1), *[msg.index(i).store(word) for i, word in enumerate(words)])
  return UOp.cond(failed, fail, s)

# *** vfio: with the iommu on, a bus address is an iova of the container that the gpus of this process are in

vfio_fds = (ctypes.c_int32 * 1024)() # the open files of /dev/vfio, python's and the programs': the iommu groups by number, the container is last
Compiled.link_bufs["vfio_fds"] = lambda b: Buffer(host_of(), 4096, memoryview(vfio_fds))
vfio_iova = TLSFAllocator(12 << 40, base=4 << 40, block_size=0x1000)

def vfio_open(pcibus:str) -> int: # the fd of a device of vfio-pci
  if not vfio_fds[group:=int(os.path.basename(os.readlink(f"/sys/bus/pci/devices/{pcibus}/iommu_group")))]:
    for dev in os.listdir(f"/sys/kernel/iommu_groups/{group}/devices"): # no other driver may be in the group
      if os.path.exists(driver:=f"/sys/bus/pci/devices/{dev}/driver") and not os.readlink(driver).endswith(("/vfio-pci", "/pcieport")):
        with open(f"{driver}/unbind", "w") as file: file.write(dev)
    for i, name in ((-1, "vfio"), (group, str(group))):
      if not vfio_fds[i]: vfio_fds[i] = os.open(f"/dev/vfio/{name}", os.O_RDWR)
    vfio.VFIO_GROUP_SET_CONTAINER(vfio_fds[group], ctypes.c_int(vfio_fds[-1]))
    with contextlib.suppress(OSError): vfio.VFIO_SET_IOMMU(vfio_fds[-1], vfio.VFIO_TYPE1v2_IOMMU) # works only once for the container
  return vfio.VFIO_GROUP_GET_DEVICE_FD(vfio_fds[group], ctypes.create_string_buffer(pcibus.encode()))

def vfio_map(vaddr:int, size:int, align:int=1) -> int:
  iova, flags = vfio_iova.alloc(size, align), vfio.VFIO_DMA_MAP_FLAG_READ | vfio.VFIO_DMA_MAP_FLAG_WRITE
  dma_map = vfio.struct_vfio_iommu_type1_dma_map(argsz=32, flags=flags, vaddr=vaddr, iova=iova, size=size)
  vfio.VFIO_IOMMU_MAP_DMA(vfio_fds[-1], dma_map)
  return iova

# *** pci

class PCIDevState(ErrorState): # the config space is at cfg_off of the file cfg. vfio is its device and irq its eventfd, reset the file of sysfs, or 0
  _fields_ = cast(list, [(name, ctypes.c_uint64) for name in ("cfg", "cfg_off", "vfio", "irq", "reset")] +
                        [("bars", ctypes.c_uint64 * 3 * 6)] + # of a bar: its address here, its address on the bus, its size
                        [("name", ctypes.c_char * 16), ("ids", ctypes.c_uint32), ("lock", ctypes.c_int32)]) # where it is on the bus, what it is

def pci_bar(s:UOp, bar:int, dtype:DType, numel:int, name:str) -> UOp: # memory of the device, at the address its state has: read once
  addr = s.without_after.cfield(PCIDevState.bars).bitcast(dtypes.uint64).reshape((6, 3)).index(bar, 0).load()
  return UOp.param(0, dtype, numel, name=name, volatile=True).replace(op=Ops.REFPARAM, src=(UOp.const(numel), addr))

def pci_list(vendor:int, devices:tuple[int, ...]) -> list[tuple[str, int]]: # a row is bus and devfn, then vendor and device
  rows = [line.split() for line in pathlib.Path("/proc/bus/pci/devices").read_text().splitlines()]
  found = [(int(row[0], 16), device) for row in rows if int(row[1][:4], 16) == vendor and (device:=int(row[1][4:], 16)) in devices]
  return sorted((f"0000:{x >> 8:02x}:{(x >> 3) & 0x1f:02x}.{x & 7}", device) for x, device in found)

def filter_visible_devices(devs, device):
  assert (v:=getenv("HCQ_VISIBLE_DEVICES", "")) == "", f"HCQ_VISIBLE_DEVICES={v} is deprecated, use DEV={DEV.target(device, indices=v)} instead"
  if '-' in (idstr:=DEV.target(device).indices)[1:]: ids = list(range(int(idstr.split('-')[0]), int(idstr.split('-')[1])+1))
  else: ids = [int(x) for x in idstr.split(',') if x.strip()]
  assert all(x < len(devs) for x in ids), f"invalid visibility filter: {ids} ({pluralize('device', len(devs))} available)"
  return [devs[x] for x in ids] if ids else devs

def flock_acquire(name:str) -> int: # the process holds it until it exits
  os.umask(0) # Set umask to 0 to allow creating files with 0666 permissions

  # Avoid O_CREAT because we don't want to re-create/replace an existing file (triggers extra perms checks) when opening as non-owner.
  if os.path.exists(lock_name:=temp(name)): lock_fd = os.open(lock_name, os.O_RDWR)
  else: lock_fd = os.open(lock_name, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o666)

  try: fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except OSError: raise RuntimeError(f"Failed to acquire lock file {name}. `sudo lsof {lock_name}` may help identify the process holding the lock.")

  return lock_fd

def pci_open(pcibus:str, state:PCIDevState, vram_bar:int, reset_method:str="") -> dict[int, Buffer]: # its bars: meta is the address on the bus
  sysfs = f"/sys/bus/pci/devices/{pcibus}"
  if (iommu:=os.path.exists(f"{sysfs}/iommu_group")) and not os.path.exists("/sys/module/vfio_pci"):
    raise RuntimeError("IOMMU is on: run `sudo modprobe vfio-pci disable_idle_d3=1`")

  # sysfs gives a device to its user: no driver on it, no functions next to it, enabled. With the iommu on, vfio-pci gives it
  steps = [("driver/unbind", pcibus), *[(f"../{pcibus[:-1]}{fn}/remove", "1") for fn in range(1, 8)]]
  steps = [(path, value) for path, value in steps if os.path.exists(f"{sysfs}/{path}")]
  if not iommu: steps += [("enable", "1")]
  elif os.path.exists(f"/sys/bus/pci/drivers/vfio-pci/{pcibus}"): steps = [] # it has the device already: no root needed
  else: steps += [("driver_override", "vfio-pci"), ("subsystem/drivers_probe", pcibus), *[("reset_method", reset_method)] * bool(reset_method)]
  for path, value in steps:
    with open(f"{sysfs}/{path}", "w") as file: file.write(value)
  with contextlib.suppress(OSError):
    sizes = int((resize:=pathlib.Path(f"{sysfs}/resource{vram_bar}_resize")).read_text(), 16)
    resize.write_text(str(sizes.bit_length() - 1))
  if iommu:
    state.vfio, state.irq = vfio_open(pcibus), os.eventfd(0)
    state.cfg, state.cfg_off = state.vfio, vfio.VFIO_PCI_CONFIG_REGION_INDEX << 40 # VFIO_PCI_OFFSET_SHIFT is 40
    irqs = vfio.struct_vfio_irq_set(index=vfio.VFIO_PCI_MSI_IRQ_INDEX, flags=vfio.VFIO_IRQ_SET_DATA_EVENTFD | vfio.VFIO_IRQ_SET_ACTION_TRIGGER,
                                    argsz=ctypes.sizeof(vfio.struct_vfio_irq_set) + 4, count=1)
    vfio.VFIO_DEVICE_SET_IRQS(state.vfio, bytes(irqs) + struct.pack("i", state.irq))
  else:
    state.cfg = os.open(f"{sysfs}/config", os.O_RDWR | os.O_SYNC)
    if os.path.exists(f"{sysfs}/reset"): state.reset = os.open(f"{sysfs}/reset", os.O_WRONLY)
    # the locked pages it is given stay where they are
    if (knob:=pathlib.Path("/proc/sys/vm/compact_unevictable_allowed")).read_text().strip() != "0": os.system(cmd:=f"sudo sh -c 'echo 0 > {knob}'")
    if knob.read_text().strip() != "0": raise RuntimeError(f"Failed to disable migration of locked pages. Please run {cmd} manually.")

  # start, end and flags of each bar are a row of resource
  rows = [[int(x, 16) for x in line.split()] for line in pathlib.Path(f"{sysfs}/resource").read_text().splitlines()[:6]]
  for i, (start, end, flags) in enumerate(rows):
    if not flags & 0x200: continue # io ports
    fd, off = (state.vfio, i << 40) if iommu else (os.open(f"{sysfs}/resource{i}", os.O_RDWR | os.O_SYNC), 0)
    state.bars[i][:] = libc.mmap(0, size:=end - start + 1, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, fd, off), start, size
  return pci_bars(state)

def pci_bars(state:PCIDevState) -> dict[int, Buffer]: # the bars an open mapped
  return {i: Buffer(host_of(), size, BufferStorage(addr, start, MMIOInterface(addr, size)), options=BufferSpec(external_ptr=addr, nolru=True))
          for i, (addr, start, size) in enumerate(state.bars) if addr}

@functools.cache
def bus_addr(bar:Buffer) -> int: # an iova is mapped on first use: slow for a large bar
  return vfio_map(bar._buf, bar.nbytes, bar.nbytes) if vfio_fds[-1] else bar.meta

@uopfunc
def do_fd_read(word:UOp, fd:UOp|int, off:UOp|int, size:int) -> UOp:
  word = word.index(0).set(0)
  return UOp.ccall(libc.pread, UOp.const(fd, dtypes.int32), word.index(0), UOp.const(size, dtypes.uint64), UOp.const(off, dtypes.int64)).sink()
def fd_read(s:UOp, fd:UOp|int, off:UOp|int, size:int) -> tuple[UOp, UOp]:
  word = UOp.placeholder((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  return s.after(val:=word.after(do_fd_read(word.after(s), fd, off, size)).index(0).load()), val

@uopfunc
def fd_write(s:UOp, fd:UOp|int, off:UOp|int, size:int, val:UOp|int) -> UOp:
  word = UOp.placeholder((1,), dtypes.uint32, addrspace=AddrSpace.REG).after(s).index(0).set(UOp.const(val, dtypes.uint32))
  return UOp.ccall(libc.pwrite, UOp.const(fd, dtypes.int32), word.index(0), UOp.const(size, dtypes.uint64), UOp.const(off, dtypes.int64)).sink()

def cfg_read(s:UOp, off:UOp|int, size:int) -> tuple[UOp, UOp]:
  return fd_read(s, s.cfield(PCIDevState.cfg).load(), s.cfield(PCIDevState.cfg_off).load() + off, size)

@uopfunc
def cfg_write(s:UOp, off:UOp|int, size:int, val:UOp|int) -> UOp:
  return s.after(fd_write(s, s.cfield(PCIDevState.cfg).load(), s.cfield(PCIDevState.cfg_off).load() + off, size, val)).sink()

def vfio_ioctl(fd:UOp, request:Callable, arg:UOp|int) -> UOp: # a request of vfio is a number: it has no direction and no size
  _, base, nr, _ = cast(functools.partial, request).args
  return UOp.ccall(libc.dll.ioctl, fd, UOp.const(base << 8 | nr, dtypes.uint32), arg if isinstance(arg, UOp) else UOp.const(arg, dtypes.uint64))

@uopfunc
def pci_reset(s:UOp) -> UOp:
  vfio_dev, reset = s.cfield(PCIDevState.vfio).load().cast(dtypes.int32), s.cfield(PCIDevState.reset).load()
  s = UOp.cond(vfio_dev.ne(0), lambda s: s.after(vfio_ioctl(vfio_dev.after(s), vfio.VFIO_DEVICE_RESET, 0)), s)
  return UOp.cond(reset.ne(0), lambda s: s.after(fd_write(s, reset, 0, 1, ord("1"))), s).sink()

def sysfs_write(s:UOp, dev:UOp, path:str, data:UOp, size:int) -> UOp: # a file that is not there is not written
  fd = UOp.ccall(libc.dll.openat, dev.after(s), UOp(Ops.BINARY, arg=path.encode() + b"\0").index(0), os.O_WRONLY)
  return s.after(UOp.ccall(libc.close, fd.after(UOp.ccall(libc.write, fd, data, UOp.const(size, dtypes.uint64)))))

def pci_map_bar(s:UOp, i:int, fd:UOp, off:UOp|int, size:UOp) -> UOp: # a bar that is memory is mapped here. Its address on the bus is in the config
  addr = UOp.ccall(libc.mmap, UOp.const(0, dtypes.uint64), size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, fd, UOp.const(off, dtypes.int64))
  def mapped(s:UOp) -> UOp:
    s, low = cfg_read(s, pci.PCI_BASE_ADDRESS_0 + i * 4, 4)
    s, high = cfg_read(s, pci.PCI_BASE_ADDRESS_0 + i * 4 + 4, 4) if i < 5 else (s, UOp.const(0, dtypes.uint32))
    wide = (low & pci.PCI_BASE_ADDRESS_MEM_TYPE_64).ne(0)
    on_bus = (low & ~0xf).cast(dtypes.uint64) | wide.where(high.cast(dtypes.uint64) << 32, 0)
    bars = s.cfield(PCIDevState.bars).bitcast(dtypes.uint64).reshape((6, 3))
    return s.after(*[bars.index(i, j).store(val) for j, val in enumerate((addr, on_bus, size))])
  return UOp.cond(addr.ne(0xffffffffffffffff), mapped, s)

libc.dll.fdopendir.restype = libc.dll.readdir.restype = ctypes.c_void_p # they return pointers

def pci_lockf(s:UOp, cmd:int) -> UOp: # am_smi does not read a gpu that boots
  return s.after(UOp.ccall(libc.dll.lockf, s.cfield(PCIDevState.lock).load().cast(dtypes.int32), cmd, UOp.const(0, dtypes.int64)))

@uopfunc
def pci_dev_open(s:UOp, driver:str, vram_bar:int, reset_method:str="") -> UOp: # the process holds the lock of a device until it exits
  lock_name = temp(f"{driver}_%s.lock").encode() + b"\0"
  path = UOp.placeholder((len(lock_name) + 16,), dtypes.uint8, addrspace=AddrSpace.REG)
  named = UOp.ccall(libc.dll.sprintf, path.after(s).index(0), UOp(Ops.BINARY, arg=lock_name).index(0), s.cfield(PCIDevState.name).index(0))
  umask = UOp.ccall(libc.dll.umask, UOp.const(0, dtypes.uint32).after(named)) # every user can open the file
  made = UOp.ccall(libc.close, UOp.ccall(libc.dll.open, path.after(umask).index(0), os.O_CREAT | os.O_EXCL, 0o666))
  lock = UOp.ccall(libc.dll.open, path.after(made).index(0), os.O_RDWR | os.O_CLOEXEC)
  s = s.after(s.cfield(PCIDevState.lock).store(lock.cast(dtypes.uint32)))
  locked = UOp.ccall(libc.dll.flock, lock.after(s), fcntl.LOCK_EX | fcntl.LOCK_NB).eq(0)
  s = wait_cond(s, lambda s: (s, locked), timeout_ms=0, err=f"another process has it, `sudo lsof | grep {driver}_` finds it")
  return UOp.cond(s.cfield(PCIDevState.err).load().eq(0), lambda s: s.after(pci_dev_take(s, vram_bar, reset_method)), s).sink()

@uopfunc
def pci_dev_take(s:UOp, vram_bar:int, reset_method:str) -> UOp: # a device is given to its user: by sysfs, or by vfio-pci with the iommu on
  s = pci_lockf(s, os.F_LOCK)
  name, one = s.cfield(PCIDevState.name).index(0), UOp(Ops.BINARY, arg=b"1").index(0)
  bus = UOp.ccall(libc.dll.open, UOp(Ops.BINARY, arg=b"/sys/bus/pci/devices\0").index(0), os.O_RDONLY)
  dev = UOp.ccall(libc.dll.openat, bus, name, os.O_RDONLY)
  vfio_pci, pcieport = (UOp.ccall(libc.dll.open, UOp(Ops.BINARY, arg=f"/sys/bus/pci/drivers/{x}\0".encode()).index(0), os.O_RDONLY)
                        for x in ("vfio-pci", "pcieport"))
  iommu = UOp.ccall(libc.faccessat, dev, UOp(Ops.BINARY, arg=b"iommu_group\0").index(0), os.F_OK, 0).eq(0)
  taken = iommu & UOp.ccall(libc.faccessat, vfio_pci, name, os.F_OK, 0).eq(0) # vfio-pci has the device already: no root needed
  by_vfio, by_sysfs = iommu & (vfio_pci >= 0), iommu.logical_not()
  s = wait_cond(s, lambda s: (s, by_vfio | by_sysfs), timeout_ms=0, err="IOMMU is on: run `sudo modprobe vfio-pci disable_idle_d3=1`")

  def release(s:UOp) -> UOp: # no driver on it, no functions next to it
    s = sysfs_write(s, dev, "driver/unbind", name, 12)
    fn = UOp.range(7, next(UOp.unique_num), dtype=dtypes.int)
    sibling = UOp.placeholder((16,), dtypes.uint8, addrspace=AddrSpace.REG)
    copied = UOp.ccall(libc.memcpy, sibling.after(s, fn).index(0), name, UOp.const(16, dtypes.uint64))
    named = sibling.after(copied).index(11).store((fn + ord("1")).cast(dtypes.uint8)) # its function is the last character
    removed = sysfs_write(s.after(named), UOp.ccall(libc.dll.openat, bus, sibling.after(named).index(0), os.O_RDONLY), "remove", one, 1)
    return s.after(UOp(Ops.NOOP).after(removed).end(fn))
  s = UOp.cond(by_sysfs | (by_vfio & taken.logical_not()), release, s)
  s = UOp.cond(by_sysfs, lambda s: sysfs_write(s, dev, "enable", one, 1), s)

  def bind(s:UOp) -> UOp:
    s = sysfs_write(s, dev, "driver_override", UOp(Ops.BINARY, arg=b"vfio-pci").index(0), 8)
    s = sysfs_write(s, dev, "subsystem/drivers_probe", name, 12)
    return sysfs_write(s, dev, "reset_method", UOp(Ops.BINARY, arg=reset_method.encode()).index(0), len(reset_method)) if reset_method else s
  s = UOp.cond(by_vfio & taken.logical_not(), bind, s)

  # a resizable bar gets its largest size: the file has the sizes it can be, 1 MB << bit
  text = UOp.placeholder((32,), dtypes.uint8, addrspace=AddrSpace.REG)
  resize = UOp.ccall(libc.dll.openat, dev.after(s), UOp(Ops.BINARY, arg=f"resource{vram_bar}_resize\0".encode()).index(0), os.O_RDWR)
  read = UOp.ccall(libc.read, resize, text.after(UOp.ccall(libc.memset, text.index(0), 0, UOp.const(32, dtypes.uint64))).index(0),
                   UOp.const(31, dtypes.uint64))
  sizes = UOp.ccall(libc.dll.strtol, text.after(read).index(0), UOp.const(0, dtypes.uint64), 16)
  largest = ((sizes >> (bit:=UOp.range(31, next(UOp.unique_num), dtype=dtypes.int))) & 1).ne(0).where(bit, 0).reduce(bit, arg=Ops.MAX)
  s = s.after(UOp.ccall(libc.close, resize.after(UOp.ccall(libc.dll.dprintf, resize, UOp(Ops.BINARY, arg=b"%d\0").index(0), largest))))

  def open_vfio(s:UOp) -> UOp: # its iommu group joins the container of this process, then vfio-pci gives the device
    fds, link = UOp.extern((1024,), dtypes.int32, s.device, "vfio_fds"), UOp.placeholder((64,), dtypes.uint8, addrspace=AddrSpace.REG)
    devs = UOp.ccall(libc.dll.open, UOp(Ops.BINARY, arg=b"/dev/vfio\0").index(0).after(s), os.O_RDONLY)
    zeroed = UOp.ccall(libc.memset, link.after(s).index(0), 0, UOp.const(64, dtypes.uint64))
    read = UOp.ccall(libc.readlinkat, dev, UOp(Ops.BINARY, arg=b"iommu_group\0").index(0), link.after(zeroed).index(0), UOp.const(63, dtypes.uint64))
    number = UOp.ccall(libc.strrchr, link.after(read).index(0), ord("/")) + 1 # the name of a group
    group = UOp.ccall(libc.dll.strtol, number, UOp.const(0, dtypes.uint64), 10)

    def join(s:UOp) -> UOp: # no other driver may be in the group
      members = UOp.ccall(libc.dll.openat, dev.after(s), UOp(Ops.BINARY, arg=b"iommu_group/devices\0").index(0), os.O_RDONLY)
      listing, more = UOp.ccall(libc.dll.fdopendir, members), UOp.placeholder((1,), dtypes.bool, addrspace=AddrSpace.REG)
      loop = UOp.loop(next(UOp.unique_num), s)
      entry = UOp.ccall(libc.dll.readdir, listing.after(loop))
      def unbind(s:UOp) -> UOp:
        member = UOp.ccall(libc.dll.openat, members.after(s), entry + 19, os.O_RDONLY) # the name is at 19 of a dirent
        bound = UOp.ccall(libc.faccessat, member, UOp(Ops.BINARY, arg=b"driver\0").index(0), os.F_OK, 0).eq(0)
        allowed = [UOp.ccall(libc.faccessat, driver.after(s), entry + 19, os.F_OK, 0).eq(0) for driver in (vfio_pci, pcieport)]
        return UOp.cond(bound & (allowed[0] | allowed[1]).logical_not(), lambda s: sysfs_write(s, member, "driver/unbind", entry + 19, 12), s)
      listed = more.after(UOp.cond(entry.ne(0), unbind, s.after(loop))).index(0).store(entry.ne(0))
      s = s.after(listed.backedge(loop, more.after(listed).index(0).load()))

      def contain(s:UOp) -> UOp: # the first group opens the container
        return s.after(fds.after(s).index(1023).store(UOp.ccall(libc.dll.openat, devs.after(s), UOp(Ops.BINARY, arg=b"vfio\0").index(0), os.O_RDWR)))
      s = UOp.cond(fds.after(s).index(1023).load().eq(0), contain, s)
      s = s.after(fds.after(s).index(group).store(UOp.ccall(libc.dll.openat, devs.after(s), number, os.O_RDWR)))
      joined = vfio_ioctl(fds.after(s).index(group).load(), vfio.VFIO_GROUP_SET_CONTAINER, fds.after(s).index(1023))
      return s.after(vfio_ioctl(fds.after(joined).index(1023).load(), vfio.VFIO_SET_IOMMU, vfio.VFIO_TYPE1v2_IOMMU)) # once for the container
    s = s.after(UOp.ccall(libc.dll.flock, devs, fcntl.LOCK_EX)) # the devices that boot at once share the groups and the container
    s = UOp.cond(fds.after(s).index(group).load().eq(0), join, s)
    s = s.after(UOp.ccall(libc.dll.flock, devs.after(s), fcntl.LOCK_UN))

    device = vfio_ioctl(fds.after(s).index(group).load(), vfio.VFIO_GROUP_GET_DEVICE_FD, name)
    irq = UOp.ccall(libc.dll.eventfd, UOp.const(0, dtypes.uint32).after(device), 0)
    s = s.after(*[s.cfield(field).store(device.cast(dtypes.uint64)) for field in (PCIDevState.vfio, PCIDevState.cfg)])
    s = s.after(s.cfield(PCIDevState.cfg_off).store(UOp.const(vfio.VFIO_PCI_CONFIG_REGION_INDEX << 40, dtypes.uint64))) # VFIO_PCI_OFFSET_SHIFT is 40
    s = s.after(s.cfield(PCIDevState.irq).store(irq.cast(dtypes.uint64)))
    s = wait_cond(s, lambda s: (s, s.cfield(PCIDevState.cfg).load().cast(dtypes.int64) >= 0), timeout_ms=0, err="vfio-pci does not give the device")

    # its interrupt is an event of the eventfd
    irqs = vfio.struct_vfio_irq_set(index=vfio.VFIO_PCI_MSI_IRQ_INDEX, flags=vfio.VFIO_IRQ_SET_DATA_EVENTFD | vfio.VFIO_IRQ_SET_ACTION_TRIGGER,
                                    argsz=ctypes.sizeof(vfio.struct_vfio_irq_set) + 4, count=1)
    words = UOp.placeholder((6,), dtypes.uint32, addrspace=AddrSpace.REG)
    filled = [words.after(s).index(i).store(word) for i, word in enumerate((*memoryview(bytes(irqs)).cast("I"), irq.cast(dtypes.uint32)))]
    s = s.after(vfio_ioctl(device, vfio.VFIO_DEVICE_SET_IRQS, words.after(*filled).index(0)))

    # a bar is a region of the device: its index goes in, its size and its offset in the file come out
    region = UOp.placeholder((4,), dtypes.uint64, addrspace=AddrSpace.REG)
    for i in range(6):
      asked = [region.after(s).index(j).store(UOp.const(word, dtypes.uint64)) for j, word in enumerate((vfio.struct_vfio_region_info.SIZE, i, 0, 0))]
      got = vfio_ioctl(device, vfio.VFIO_DEVICE_GET_REGION_INFO, region.after(*asked).index(0))
      s = pci_map_bar(s.after(got), i, device, region.after(got).index(3).load(), region.after(got).index(2).load())
    return s
  s = UOp.cond(by_vfio, open_vfio, s)

  def open_sysfs(s:UOp) -> UOp:
    cfg = UOp.ccall(libc.dll.openat, dev.after(s), UOp(Ops.BINARY, arg=b"config\0").index(0), os.O_RDWR | os.O_SYNC)
    reset = UOp.ccall(libc.dll.openat, dev.after(s), UOp(Ops.BINARY, arg=b"reset\0").index(0), os.O_WRONLY)
    s = s.after(s.cfield(PCIDevState.cfg).store(cfg.cast(dtypes.uint64)))
    s = s.after(s.cfield(PCIDevState.reset).store((reset < 0).where(0, reset).cast(dtypes.uint64)))
    s = wait_cond(s, lambda s: (s, s.cfield(PCIDevState.cfg).load().cast(dtypes.int64) >= 0), timeout_ms=0, err="its config in sysfs does not open")

    # the locked pages it is given stay where they are
    knob, char = "/proc/sys/vm/compact_unevictable_allowed", UOp.placeholder((1,), dtypes.uint8, addrspace=AddrSpace.REG)
    def moves(s:UOp) -> tuple[UOp, UOp]:
      fd = UOp.ccall(libc.dll.open, UOp(Ops.BINARY, arg=knob.encode() + b"\0").index(0).after(s), os.O_RDONLY)
      closed = UOp.ccall(libc.close, fd.after(UOp.ccall(libc.read, fd, char.after(s).index(0), UOp.const(1, dtypes.uint64))))
      return s.after(val:=char.after(closed).index(0).load()), val.ne(ord("0"))
    s, moving = moves(s)
    fix = UOp(Ops.BINARY, arg=f"sudo sh -c 'echo 0 > {knob}'\0".encode()).index(0)
    s = UOp.cond(moving, lambda s: s.after(UOp.ccall(libc.dll.system, fix.after(s))), s)
    s = wait_cond(s, moves, value=False, timeout_ms=0, err="run `sudo sysctl vm.compact_unevictable_allowed=0`")

    for i in range(6): # the size of a file of sysfs is the size of its bar
      fd = UOp.ccall(libc.dll.openat, dev.after(s), UOp(Ops.BINARY, arg=f"resource{i}\0".encode()).index(0), os.O_RDWR | os.O_SYNC)
      s = pci_map_bar(s, i, fd, 0, UOp.ccall(libc.lseek, fd, UOp.const(0, dtypes.int64), os.SEEK_END).cast(dtypes.uint64))
    return s
  return UOp.cond(by_sysfs, open_sysfs, s).sink()

class PCIState(c.Struct): # bars: address, and what it reads after all ones
  _fields_ = [("bars", ctypes.c_uint64 * 2 * 6)] + [(name, ctypes.c_uint32) for name in ("ids", "cap", "bar")]

@uopfunc
def pci_setup(state:UOp, bus:int) -> UOp:
  # The bridges pass on memory from 256 MB, and prefetchable memory from 32 GB
  enable = pci.PCI_COMMAND_IO | pci.PCI_COMMAND_MEMORY | pci.PCI_COMMAND_MASTER
  bridge = UOp.range(bus, next(UOp.unique_num), dtype=dtypes.int)
  buses = (bridge.cast(dtypes.uint32) + 1) * 256 + (bus << 16)
  s = state.after(bridge)
  for off, size, val in ((pci.PCI_PRIMARY_BUS, 4, buses), (pci.PCI_MEMORY_BASE, 4, 0xffff1000), (pci.PCI_PREF_MEMORY_BASE, 4, 0xffff0000),
                         (pci.PCI_PREF_BASE_UPPER32, 4, 8), (pci.PCI_PREF_LIMIT_UPPER32, 4, 0xffffffff), (pci.PCI_COMMAND, 1, enable)):
    s = s.after(fd_write(s, bridge, off, size, val))
  state = state.after(UOp(Ops.NOOP).after(s).end(bridge))

  # A resizable bar gets its largest size, before the bars get their addresses
  loop = UOp.loop(next(UOp.unique_num), state.cfield(PCIState.cap).set(0x100))
  s, hdr = fd_read(state.after(loop), bus, cap:=state.after(loop).cfield(PCIState.cap).load(), 4)
  def resize(s:UOp) -> UOp:
    s, sizes = fd_read(s, bus, cap + pci.PCI_REBAR_CAP, 4)
    s, ctrl = fd_read(s, bus, cap + pci.PCI_REBAR_CTRL, 4)
    size = (i:=UOp.range(28, next(UOp.unique_num), dtype=dtypes.int)).cast(dtypes.uint32) # bit 4 + size: it can be 1 MB << size
    largest = ((sizes >> (size + 4)) & 1).ne(0).where(size, 0).reduce(i, arg=Ops.MAX)
    ctrl = (ctrl & ~pci.PCI_REBAR_CTRL_BAR_SIZE) | (largest << pci.PCI_REBAR_CTRL_BAR_SHIFT)
    return s.after(fd_write(s, bus, cap + pci.PCI_REBAR_CTRL, 4, ctrl))
  s = UOp.cond(pci.PCI_EXT_CAP_ID(hdr).eq(pci.PCI_EXT_CAP_ID_REBAR), resize, s)
  following = hdr.eq(0xffffffff).where(0, pci.PCI_EXT_CAP_NEXT(hdr))
  state = state.after(s.cfield(PCIState.cap).store(following).backedge(loop, following.ne(0)))

  # A bar has a window of its own: 64 GB if it is prefetchable, else 256 MB
  loop = UOp.loop(next(UOp.unique_num), state.cfield(PCIState.bar).set(0))
  i = state.after(loop).cfield(PCIState.bar).load()
  s, bar = fd_read(state.after(loop), bus, i * 4 + pci.PCI_BASE_ADDRESS_0, 4)
  wide, pref = [(bar & flag).ne(0) for flag in (pci.PCI_BASE_ADDRESS_MEM_TYPE_64, pci.PCI_BASE_ADDRESS_MEM_PREFETCH)]
  def assign(s:UOp, half:int, addr:UOp) -> UOp:
    reg = (i + half) * 4 + pci.PCI_BASE_ADDRESS_0
    s, mask = fd_read(s.after(fd_write(s, bus, reg, 4, 0xffffffff)), bus, reg, 4)
    s = s.after(fd_write(s, bus, reg, 4, addr))
    return mem_store(mem_store(s, s, i * 4 + half, addr), s, i * 4 + half + 2, mask)
  s = assign(s, 0, pref.where(0, (i + 1) << 28))
  s = UOp.cond(wide, lambda s: assign(s, 1, pref.where((i + 1) << 4, 0)), s)
  following = i + 1 + wide.cast(dtypes.uint32) # the upper half of a wide bar is not a bar
  state = state.after(s.cfield(PCIState.bar).store(following).backedge(loop, following < 6))

  s, ids = fd_read(state.after(fd_write(state, bus, pci.PCI_COMMAND, 1, enable)), bus, pci.PCI_VENDOR_ID, 4)
  return s.cfield(PCIState.ids).set(ids).sink()

# *** host

def host_paddrs(vaddr:int, size:int) -> list[int]: # where the pages of this machine's memory are, from now on
  if libc.mlock(vaddr, size): raise RuntimeError(f"Failed to lock memory at {vaddr:#x} with size {size:#x}")
  if vfio_fds[-1]: return list(range(iova:=vfio_map(vaddr, size), iova + size, 0x1000))
  with open("/proc/self/pagemap", "rb") as pagemap:
    pagemap.seek(vaddr // 0x1000 * 8)
    return [(x & ((1 << 55) - 1)) * 0x1000 for x in array.array('Q', pagemap.read(size // 0x1000 * 8))]

def host_unmap(paddr:int, size:int): # what host_paddrs gave to the gpu
  if not vfio_fds[-1]: return
  vfio.VFIO_IOMMU_UNMAP_DMA(vfio_fds[-1], vfio.struct_vfio_iommu_type1_dma_unmap(argsz=24, iova=paddr, size=size))
  vfio_iova.free(paddr)

def host_link(fn:UOp) -> UOp: # a call of a uopfunc, on the host whose memory it uses: this one, if some of it is here
  call = UOp.sink(fn, arg=KernelInfo(f"run_{fn.body.arg.name}", optimized=True)).call()
  if (host:=to_tuple(call.device)[0]).split(":")[0] != host_of() and host_of() not in {u.device for u in call.toposort(enter_calls=True)}:
    submit = make_submit(call, q=queue_param(host, "COMPUTE:0"), deps=())
    call = UOp.sink(submit, arg=KernelInfo(f"submit_{fn.body.arg.name}", estimates=Estimates(), optimized=True)).call()
  return link_linear(compile_linear(UOp(Ops.LINEAR, src=(call,)), beam=0, cache=True, profile=False))

if DEV.interface.startswith("MOCK"): from test.mockgpu.mockgpu import MockFileIOInterface as FileIOInterface  # noqa: F401 # pylint: disable=unused-import
if DEV.interface.startswith("MOCK"): from test.mockgpu.am.amdriver import pci_list, pci_open, host_paddrs # noqa: F401,F811
