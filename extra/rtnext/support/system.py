from __future__ import annotations
import os, mmap, array, ctypes, fcntl
from typing import Callable
from tinygrad.uop.ops import Ops, UOp, KernelInfo, uopfunc
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.device import Buffer, BufferSpec, BufferStorage, host_of
from tinygrad.helpers import DEV, round_up, to_tuple, temp, getenv, pluralize
from tinygrad.codegen.hcq2 import patch, make_submit, queue_param, get_time_ms
from tinygrad.codegen.compile import compile_linear
from tinygrad.engine.realize import link_linear
from tinygrad.renderer import Estimates
from tinygrad.runtime.autogen import libc, pci
from tinygrad.runtime.support import c
from tinygrad.runtime.support.memory import MMIOInterface

# *** uops helpers

def mem_load(s:UOp, mem:UOp, i:UOp|int) -> tuple[UOp, UOp]: return s.after(val:=mem.after(s).index(i).load()), val
def mem_store(s:UOp, mem:UOp, i:UOp|int, val:UOp|int) -> UOp: return s.after(mem.after(s).index(i).store(UOp.const(val, dtypes.uint32)))

def mem_copy(s:UOp, mem:UOp, addr:UOp|int, data:bytes, rows=()) -> UOp: # rows: words of data the program fills in
  src = patch(UOp.alloc((n:=round_up(len(data), 4),), dtypes.uint8, device=s.device, name="data"), rows, data.ljust(n, b'\0'))
  return s.after(UOp.ccall(libc.memcpy, mem.after(s).index(addr // 4), src.index(0), UOp.const(n, dtypes.uint64)))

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
  words, at = memoryview(err.encode().ljust(ErrorState.err_msg.size, b"\0")).cast("I"), ErrorState.err_msg.offset // 4
  def fail(s:UOp) -> UOp:
    return s.after(s.cfield(ErrorState.err).store(1), *[s.bitcast(dtypes.uint32).index(at + i).store(word) for i, word in enumerate(words)])
  return UOp.cond(failed, fail, s)

# *** pci

def pci_list(vendor:int, devices:tuple[int, ...]) -> list[tuple[str, int]]: # a row is bus and devfn, then vendor and device
  rows = [line.split() for line in open("/proc/bus/pci/devices").read().splitlines()]
  found = [(int(row[0], 16), device) for row in rows if int(row[1][:4], 16) == vendor and (device:=int(row[1][4:], 16)) in devices]
  return [(f"0000:{x >> 8:02x}:{(x >> 3) & 0x1f:02x}.{x & 7}", device) for x, device in found]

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

def pci_open(pcibus:str) -> tuple[int, dict[int, Buffer]]: # the fd of its config space, and its bars: meta is the address on the bus
  # sysfs gives a device to its user: no driver on it, no functions next to it, enabled
  sysfs = f"/sys/bus/pci/devices/{pcibus}"
  for path, value in [("driver/unbind", pcibus), *[(f"../{pcibus[:-1]}{fn}/remove", "1") for fn in range(1, 8)], ("enable", "1")]:
    if os.path.exists(f"{sysfs}/{path}"): open(f"{sysfs}/{path}", "w").write(value)
  # the locked pages it is given stay where they are
  if open(knob:="/proc/sys/vm/compact_unevictable_allowed").read().strip() != "0": os.system(cmd:=f"sudo sh -c 'echo 0 > {knob}'")
  if open(knob).read().strip() != "0": raise RuntimeError(f"Failed to disable migration of locked pages. Please run {cmd} manually.")

  # start, end and flags of each bar are a row of resource
  bars, rows = {}, [[int(x, 16) for x in line.split()] for line in open(f"{sysfs}/resource").read().splitlines()[:6]]
  for i, (start, end, flags) in enumerate(rows):
    if not flags & 0x200: continue # io ports
    fd, size = os.open(f"{sysfs}/resource{i}", os.O_RDWR | os.O_SYNC), end - start + 1
    addr = libc.mmap(0, size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, fd, 0)
    bars[i] = Buffer(host_of(), size, BufferStorage(addr, start, MMIOInterface(addr, size)), options=BufferSpec(external_ptr=addr, nolru=True))
  return os.open(f"{sysfs}/config", os.O_RDWR | os.O_SYNC), bars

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

@uopfunc
def pci_reset(s:UOp, fd:UOp|int) -> UOp: return s.after(fd_write(s, fd, 0, 1, ord("1"))).sink()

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
  with open("/proc/self/pagemap", "rb") as pagemap:
    pagemap.seek(vaddr // 0x1000 * 8)
    return [(x & ((1 << 55) - 1)) * 0x1000 for x in array.array('Q', pagemap.read(size // 0x1000 * 8))]

def host_link(fn:UOp) -> UOp: # a call of a uopfunc, on the host whose memory it uses
  call = UOp.sink(fn, arg=KernelInfo(f"run_{fn.body.arg.name}", optimized=True)).call()
  if (host:=to_tuple(call.device)[0]).split(":")[0] != host_of():
    submit = make_submit(call, q=queue_param(host, "COMPUTE:0"), deps=())
    call = UOp.sink(submit, arg=KernelInfo(f"submit_{fn.body.arg.name}", estimates=Estimates(), optimized=True)).call()
  return link_linear(compile_linear(UOp(Ops.LINEAR, src=(call,)), beam=0, cache=True, profile=False))

if DEV.interface.startswith("MOCK"): from test.mockgpu.am.amdriver import pci_list, pci_open, host_paddrs # noqa: F401,F811
