from __future__ import annotations
import os, mmap, array, ctypes
from typing import Callable
from tinygrad.uop.ops import Ops, UOp, KernelInfo, uopfunc
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.device import Buffer, BufferSpec, host_of
from tinygrad.helpers import round_up
from tinygrad.codegen.hcq2 import patch
from tinygrad.codegen.compile import compile_linear
from tinygrad.engine.realize import link_linear, run_linear
from tinygrad.runtime.autogen import libc, pci
from tinygrad.runtime.support import c

# *** uops helpers

def mem_load(s:UOp, mem:UOp, i:UOp|int) -> tuple[UOp, UOp]: return s.after(val:=mem.after(s).index(i).load()), val
def mem_store(s:UOp, mem:UOp, i:UOp|int, val:UOp|int) -> UOp: return s.after(mem.after(s).index(i).store(UOp.const(val, dtypes.uint32)))

def mem_fields(s:UOp, mem:UOp, *fields) -> UOp: # fields of the struct in mem, and their values
  return s.after(*[(at:=mem.after(s).cfield(field)).store(UOp.const(val, at.dtype)) for field, val in fields])

def mem_copy(s:UOp, mem:UOp, addr:UOp|int, data:bytes, rows=()) -> UOp: # rows: words of data the program fills in
  src = patch(UOp.alloc((n:=round_up(len(data), 4),), dtypes.uint8, device=s.device, name="data"), rows, data.ljust(n, b'\0'))
  return s.after(UOp.ccall(libc.memcpy, mem.after(s).index(addr // 4), src.index(0), UOp.const(n, dtypes.uint64)))

def sleep(s:UOp, secs:float) -> UOp: return s.after(UOp.ccall(libc.usleep, UOp.const(int(secs * 1e6), dtypes.uint32).after(s)))

def do_while(s:UOp, step:Callable[[UOp], UOp], cond:Callable[[UOp], UOp]) -> UOp:
  loop = UOp.loop(next(UOp.unique_num), s)
  body = UOp(Ops.NOOP).after(state:=step(s.after(loop)))
  return s.after(body.backedge(loop, cond(state)))

# *** pci

def pci_list(vendor:int, devices:tuple[int, ...]) -> list[tuple[str, int]]: # a row is bus and devfn, then vendor and device
  rows = [line.split() for line in open("/proc/bus/pci/devices").read().splitlines()]
  found = [(int(row[0], 16), device) for row in rows if int(row[1][:4], 16) == vendor and (device:=int(row[1][4:], 16)) in devices]
  return [(f"0000:{x >> 8:02x}:{(x >> 3) & 0x1f:02x}.{x & 7}", device) for x, device in found]

def pci_open(pcibus:str) -> tuple[int, dict[int, Buffer]]: # the fd of its config space, and its bars
  # sysfs gives a device to its user: no driver on it, no functions next to it, enabled
  sysfs = f"/sys/bus/pci/devices/{pcibus}"
  for path, value in [("driver/unbind", pcibus), *[(f"../{pcibus[:-1]}{fn}/remove", "1") for fn in range(1, 8)], ("enable", "1")]:
    if os.path.exists(f"{sysfs}/{path}"): open(f"{sysfs}/{path}", "w").write(value)
  open("/proc/sys/vm/compact_unevictable_allowed", "w").write("0") # the locked pages it is given stay where they are

  # start, end and flags of each bar are a row of resource
  bars, rows = {}, [[int(x, 16) for x in line.split()] for line in open(f"{sysfs}/resource").read().splitlines()[:6]]
  for i, (start, end, flags) in enumerate(rows):
    if not flags & 0x200: continue # io ports
    fd, size = os.open(f"{sysfs}/resource{i}", os.O_RDWR | os.O_SYNC), end - start + 1
    addr = libc.mmap(0, size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, fd, 0)
    bars[i] = Buffer(host_of(), size, options=BufferSpec(external_ptr=addr, nolru=True), preallocate=True)
  return os.open(f"{sysfs}/config", os.O_RDWR | os.O_SYNC), bars

def pci_read(s:UOp, fd:UOp|int, off:UOp|int, size:int) -> tuple[UOp, UOp]: # a word of a config space
  fd, size, off = UOp.const(fd, dtypes.int32), UOp.const(size, dtypes.uint64), UOp.const(off, dtypes.int64)
  word = UOp.placeholder((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  s = s.after(UOp.ccall(libc.pread, fd, word.after(word.after(s).index(0).store(0)).index(0), size, off))
  return s, word.after(s).index(0).load()

def pci_write(s:UOp, fd:UOp|int, off:UOp|int, size:int, val:UOp|int) -> UOp:
  fd, size, off = UOp.const(fd, dtypes.int32), UOp.const(size, dtypes.uint64), UOp.const(off, dtypes.int64)
  word = UOp.placeholder((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  return s.after(UOp.ccall(libc.pwrite, fd, word.after(word.after(s).index(0).store(UOp.const(val, dtypes.uint32))).index(0), size, off))

class PCIState(c.Struct): # where the programs are, and the next free 2 MB of both windows. then what they found: address and size of each bar
  _fields_ = [(name, ctypes.c_uint32) for name in ("cap", "size", "bar", "ids", "free", "free_pref")] + [("bars", ctypes.c_uint64 * 2 * 6)]

@uopfunc
def pci_setup(s:UOp, bus:int) -> UOp:
  # The bridges pass on memory from 256 MB, and prefetchable memory from 32 GB
  enable = pci.PCI_COMMAND_IO | pci.PCI_COMMAND_MEMORY | pci.PCI_COMMAND_MASTER
  bridge = UOp.range(bus, next(UOp.unique_num), dtype=dtypes.int)
  b = pci_write(s.after(bridge), bridge, pci.PCI_PRIMARY_BUS, 4, (bridge.cast(dtypes.uint32) + 1) * 256 + (bus << 16))
  b = pci_write(b, bridge, pci.PCI_MEMORY_BASE, 4, 0xffff1000)
  b = pci_write(b, bridge, pci.PCI_PREF_MEMORY_BASE, 4, 0xffff0000)
  b = pci_write(b, bridge, pci.PCI_PREF_BASE_UPPER32, 4, 8)
  b = pci_write(b, bridge, pci.PCI_PREF_LIMIT_UPPER32, 4, 0xffffffff)
  b = pci_write(b, bridge, pci.PCI_COMMAND, 1, enable)
  s = s.after(UOp(Ops.NOOP).after(b).end(bridge))

  # A resizable bar gets its largest size, before the bars get their addresses
  s = mem_fields(s, s, (PCIState.cap, 0x100))
  s = do_while(s, lambda s: s.after(pci_setup_cap(s, bus)), lambda s: s.cfield(PCIState.cap).load().ne(0))

  # The bars are one after the other in both windows
  s = mem_fields(s, s, (PCIState.bar, 0), (PCIState.free, (256 << 20) >> 21), (PCIState.free_pref, (32 << 30) >> 21))
  s = do_while(s, lambda s: s.after(pci_setup_bar(s, bus)), lambda s: s.cfield(PCIState.bar).load() < 6)

  s = pci_write(s, bus, pci.PCI_COMMAND, 1, enable)
  s, ids = pci_read(s, bus, pci.PCI_VENDOR_ID, 4)
  return mem_fields(s, s, (PCIState.ids, ids)).sink()

@uopfunc
def pci_setup_cap(s:UOp, bus:int) -> UOp:
  s, hdr = pci_read(s, bus, cap:=s.cfield(PCIState.cap).load(), 4)
  def resize(s:UOp) -> UOp:
    s, sizes = pci_read(s, bus, cap + pci.PCI_REBAR_CAP, 4)
    s = mem_fields(s, s, (PCIState.size, 0))
    i = UOp.range(28, next(UOp.unique_num), dtype=dtypes.uint32) # bit 4 + i: it can be 1 MB << i
    best = ((sizes >> (i + 4)) & 1).ne(0).where(i, s.after(i).cfield(PCIState.size).load())
    s = s.after(s.cfield(PCIState.size).store(best).end(i))
    s, ctrl = pci_read(s, bus, cap + pci.PCI_REBAR_CTRL, 4)
    size = s.cfield(PCIState.size).load() << pci.PCI_REBAR_CTRL_BAR_SHIFT
    return pci_write(s, bus, cap + pci.PCI_REBAR_CTRL, 4, (ctrl & (~pci.PCI_REBAR_CTRL_BAR_SIZE & 0xffffffff)) | size)
  s = UOp.cond(pci.PCI_EXT_CAP_ID(hdr).eq(pci.PCI_EXT_CAP_ID_REBAR), resize, s)
  return mem_fields(s, s, (PCIState.cap, hdr.eq(0xffffffff).where(0, pci.PCI_EXT_CAP_NEXT(hdr)))).sink()

@uopfunc
def pci_setup_bar(s:UOp, bus:int) -> UOp:
  i = s.cfield(PCIState.bar).load()
  s, bar = pci_read(s, bus, reg:=i * 4 + pci.PCI_BASE_ADDRESS_0, 4)
  is_mem = (bar & pci.PCI_BASE_ADDRESS_SPACE).eq(pci.PCI_BASE_ADDRESS_SPACE_MEMORY)
  wide, pref = is_mem & (bar & pci.PCI_BASE_ADDRESS_MEM_TYPE_64).ne(0), (bar & pci.PCI_BASE_ADDRESS_MEM_PREFETCH) >> 3

  def assign(s:UOp) -> UOp: # in two words: 64 bits are costly on the 8051
    # The bits of its size do not take ones
    s = pci_write(s, bus, reg, 4, 0xffffffff)
    s, lo = pci_read(s, bus, reg, 4)
    s = UOp.cond(wide, lambda s: pci_write(s, bus, reg + 4, 4, 0xffffffff), s)
    s, hi = pci_read(s, bus, reg + 4, 4)
    size_lo = ((lo & 0xfffffff0) ^ 0xffffffff) + 1
    size_hi = wide.where((hi ^ 0xffffffff) + size_lo.eq(0).cast(dtypes.uint32), 0)

    # Its address is the next free one of its window, in units of 2 MB
    s, addr = mem_load(s, s, PCIState.free.offset // 4 + pref)
    s = pci_write(s, bus, reg, 4, addr << 21)
    s = UOp.cond(wide, lambda s: pci_write(s, bus, reg + 4, 4, addr >> 11), s)
    s = mem_store(s, s, PCIState.free.offset // 4 + pref, addr + (size_hi << 11) + (size_lo >> 21) + (size_lo & 0x1fffff).ne(0).cast(dtypes.uint32))
    for j, word in enumerate((addr << 21, addr >> 11, size_lo, size_hi)): s = mem_store(s, s, PCIState.bars.offset // 4 + i * 4 + j, word)
    return s
  s = UOp.cond(is_mem, assign, s)
  return mem_fields(s, s, (PCIState.bar, i + 1 + wide.cast(dtypes.uint32))).sink() # the upper half of a wide bar is not a bar

# *** host

def host_paddrs(vaddr:int, size:int) -> list[int]: # where the pages of this machine's memory are, from now on
  if libc.mlock(vaddr, size): raise RuntimeError(f"Failed to lock memory at {vaddr:#x} with size {size:#x}")
  with open("/proc/self/pagemap", "rb") as pagemap:
    pagemap.seek(vaddr // 0x1000 * 8)
    return [(x & ((1 << 55) - 1)) * 0x1000 for x in array.array('Q', pagemap.read(size // 0x1000 * 8))]

def host_link(name:str, body:UOp) -> UOp: # it runs on the host whose memory it uses
  call = UOp.sink(body, arg=KernelInfo(f"run_{name}", optimized=True)).call()
  return link_linear(compile_linear(UOp(Ops.LINEAR, src=(call,)), beam=0, cache=True))

def host_run(name:str, body:UOp): run_linear(host_link(name, body), update_stats=False)
