from __future__ import annotations
import os, mmap, array, functools
from tinygrad.uop.ops import Ops, UOp, KernelInfo, graph_rewrite, uopfunc
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.device import Buffer, BufferSpec, Compiled, host_of
from tinygrad.helpers import round_up
from tinygrad.codegen.hcq2 import patch, submit_on
from tinygrad.codegen.compile import compile_linear
from tinygrad.engine.realize import link_linear, run_linear
from tinygrad.renderer import Estimates
from tinygrad.runtime.autogen import libc, pci

# *** uops helpers

def mem_load(s:UOp, mem:UOp, i:UOp|int) -> tuple[UOp, UOp]: return s.after(val:=mem.after(s).index(i).load()), val
def mem_store(s:UOp, mem:UOp, i:UOp|int, val:UOp|int) -> UOp: return s.after(mem.after(s).index(i).store(UOp.const(val, dtypes.uint32)))

def mem_copy(s:UOp, mem:UOp, addr:UOp|int, data:bytes, rows=()) -> UOp: # rows: words of data the program fills in
  src = patch(UOp.alloc((n:=round_up(len(data), 4),), dtypes.uint8, device=s.device, name="data"), rows, data.ljust(n, b'\0'))
  return s.after(UOp.ccall(libc.memcpy, mem.after(s).index(addr // 4), src.index(0), UOp.const(n, dtypes.uint64)))

def sleep(s:UOp, secs:float) -> UOp: return s.after(UOp.ccall(libc.usleep, UOp.const(int(secs * 1e6), dtypes.uint32).after(s)))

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

def pci_cfg(s:UOp, fd:UOp|int, off:UOp|int, size:int, val:UOp|int|None=None) -> tuple[UOp, UOp]: # a word of a config space: reads, or writes val
  word = UOp.placeholder((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  word = word.after(word.after(s).index(0).store(UOp.const(0 if val is None else val, dtypes.uint32)))
  fn = libc.pread if val is None else libc.pwrite
  s = s.after(UOp.ccall(fn, UOp.const(fd, dtypes.int32), word.index(0), UOp.const(size, dtypes.uint64), UOp.const(off, dtypes.int64)))
  return s, word.after(s).index(0).load()

@uopfunc
def pci_setup(s:UOp, bus:int) -> UOp: # s: address and size of each bar, 2 words each, then the ids
  # the bridges: memory from 256 MB, prefetchable memory from 32 GB
  bridge, on = UOp.range(bus, next(UOp.unique_num), dtype=dtypes.int), pci.PCI_COMMAND_IO | pci.PCI_COMMAND_MEMORY | pci.PCI_COMMAND_MASTER
  windows = ((pci.PCI_PRIMARY_BUS, 4, (bridge.cast(dtypes.uint32) + 1) * 256 + (bus << 16)), (pci.PCI_MEMORY_BASE, 4, 0xffff1000),
             (pci.PCI_PREF_MEMORY_BASE, 4, 0xffff0000), (pci.PCI_PREF_BASE_UPPER32, 4, 8), (pci.PCI_PREF_LIMIT_UPPER32, 4, 0xffffffff))
  b = s.after(bridge)
  for off, size, val in (*windows, (pci.PCI_COMMAND, 1, on)): b = pci_cfg(b, bridge, off, size, val)[0]
  s = s.after(UOp(Ops.NOOP).after(b).end(bridge))

  # a resizable bar gets its largest size
  cap = UOp.placeholder((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  walk = UOp.loop(next(UOp.unique_num), cap.after(s).index(0).store(0x100))
  c, hdr = pci_cfg(s.after(walk), bus, at:=cap.after(walk).index(0).load(), 4)
  def resize(c:UOp) -> UOp:
    c, sizes = pci_cfg(c, bus, at + 4, 4)
    c, ctrl = pci_cfg(c, bus, at + 8, 4)
    top = functools.reduce(UOp.__add__, [(sizes >> (5 + i)).ne(0).cast(dtypes.uint32) for i in range(27)])
    return pci_cfg(c, bus, at + 8, 4, (ctrl & 0xffffe0ff) | (top << 8))[0]
  c = UOp.cond((hdr & 0xffff).eq(pci.PCI_EXT_CAP_ID_REBAR), resize, c)
  moved = cap.after(c).index(0).store(hdr.eq(0xffffffff).where(0, (hdr >> 20) & 0xffc))
  s = s.after(moved.backedge(walk, cap.after(moved).index(0).load().ne(0)))

  # the bars, in units of 2 MB. The upper half of a wide bar is not a bar
  space, skip = UOp.placeholder((2,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.placeholder((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  s = s.after(space.after(s).index(0).store((256 << 20) >> 21), space.after(s).index(1).store((32 << 30) >> 21), skip.after(s).index(0).store(0))
  i = UOp.range(6, next(UOp.unique_num), dtype=dtypes.int)
  b, bar = pci_cfg(s.after(i), bus, reg:=i * 4 + pci.PCI_BASE_ADDRESS_0, 4)
  pref, wide = ((bar & pci.PCI_BASE_ADDRESS_MEM_PREFETCH) >> 3).cast(dtypes.int), (bar & pci.PCI_BASE_ADDRESS_MEM_TYPE_64).ne(0)
  is_bar = (bar & pci.PCI_BASE_ADDRESS_SPACE).eq(pci.PCI_BASE_ADDRESS_SPACE_MEMORY) & skip.after(b).index(0).load().eq(0)
  def assign(b:UOp) -> UOp: # in two words: 64 bits are costly on the 8051
    b, lo = pci_cfg(pci_cfg(b, bus, reg, 4, 0xffffffff)[0], bus, reg, 4)
    b, hi = pci_cfg(UOp.cond(wide, lambda b: pci_cfg(b, bus, reg + 4, 4, 0xffffffff)[0], b), bus, reg + 4, 4)
    size_lo = ((lo & 0xfffffff0) ^ 0xffffffff) + 1
    size_hi = wide.where((hi ^ 0xffffffff) + size_lo.eq(0).cast(dtypes.uint32), 0)

    addr = space.after(b).index(pref).load()
    b = pci_cfg(b, bus, reg, 4, addr << 21)[0]
    b = UOp.cond(wide, lambda b: pci_cfg(b, bus, reg + 4, 4, addr >> 11)[0], b)
    b = b.after(*[b.index(i * 4 + j).store(word) for j, word in enumerate((addr << 21, addr >> 11, size_lo, size_hi))])
    return b.after(space.after(b).index(pref).store(addr + (size_hi << 11) + (size_lo >> 21) + (size_lo & 0x1fffff).ne(0).cast(dtypes.uint32)))
  b = UOp.cond(is_bar, assign, b)
  s = s.after(skip.after(b).index(0).store((is_bar & wide).cast(dtypes.uint32)).end(i))

  s, ids = pci_cfg(pci_cfg(s, bus, pci.PCI_COMMAND, 1, on)[0], bus, pci.PCI_VENDOR_ID, 4)
  return s.after(s.index(24).store(ids)).sink()

# *** host

def host_paddrs(vaddr:int, size:int) -> list[int]: # where the pages of this machine's memory are, from now on
  if libc.mlock(vaddr, size): raise RuntimeError(f"Failed to lock memory at {vaddr:#x} with size {size:#x}")
  with open("/proc/self/pagemap", "rb") as pagemap:
    pagemap.seek(vaddr // 0x1000 * 8)
    return [(x & ((1 << 55) - 1)) * 0x1000 for x in array.array('Q', pagemap.read(size // 0x1000 * 8))]

def host_link(host:str, name:str, body:UOp) -> UOp: # another host gets it as a submit of this machine
  call = UOp.sink(body, arg=KernelInfo(f"run_{name}", optimized=True)).call()
  if host.split(":")[0] != host_of():
    submit = graph_rewrite(submit_on(call, host, "COMPUTE:0"), Compiled.pm_encode, name="encode")
    call = UOp.sink(submit, arg=KernelInfo(f"node_{name}", estimates=Estimates(), optimized=True)).call()
  return link_linear(compile_linear(UOp(Ops.LINEAR, src=(call,)), beam=0, cache=True))

def host_run(host:str, name:str, body:UOp): run_linear(host_link(host, name, body), update_stats=False)
