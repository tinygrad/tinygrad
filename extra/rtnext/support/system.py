from __future__ import annotations
import os, mmap, array, ctypes
from tinygrad.uop.ops import Ops, UOp, KernelInfo, graph_rewrite, uopfunc
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.device import Buffer, BufferSpec, Compiled, host_of
from tinygrad.helpers import round_up, ceildiv, to_tuple
from tinygrad.codegen.hcq2 import patch, submit_on
from tinygrad.codegen.compile import compile_linear
from tinygrad.engine.realize import link_linear, run_linear
from tinygrad.renderer import Estimates
from tinygrad.runtime.autogen import libc, pci
from tinygrad.runtime.support import c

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

def pci_cfg(s:UOp, fd:UOp|int, off:UOp|int, size:int, val:UOp|int|None=None) -> tuple[UOp, UOp]:
  word = UOp.placeholder((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  word = word.after(s).index(0).set(UOp.const(0 if val is None else val, dtypes.uint32))
  fn = libc.pread if val is None else libc.pwrite
  s = s.after(UOp.ccall(fn, UOp.const(fd, dtypes.int32), word.index(0), UOp.const(size, dtypes.uint64), UOp.const(off, dtypes.int64)))
  return s, word.after(s).index(0).load()

class PCIState(c.Struct): # bars: address and size
  _fields_ = [("bars", ctypes.c_uint64 * 2 * 6)] + [(name, ctypes.c_uint32) for name in ("ids", "cap", "bar", "free", "free_pref")]

@uopfunc
def pci_setup(state:UOp, bus:int) -> UOp:
  # The bridges pass on memory from 256 MB, and prefetchable memory from 32 GB
  enable = pci.PCI_COMMAND_IO | pci.PCI_COMMAND_MEMORY | pci.PCI_COMMAND_MASTER
  bridge = UOp.range(bus, next(UOp.unique_num), dtype=dtypes.int)
  buses = (bridge.cast(dtypes.uint32) + 1) * 256 + (bus << 16)
  s = state.after(bridge)
  for off, size, val in ((pci.PCI_PRIMARY_BUS, 4, buses), (pci.PCI_MEMORY_BASE, 4, 0xffff1000), (pci.PCI_PREF_MEMORY_BASE, 4, 0xffff0000),
                         (pci.PCI_PREF_BASE_UPPER32, 4, 8), (pci.PCI_PREF_LIMIT_UPPER32, 4, 0xffffffff), (pci.PCI_COMMAND, 1, enable)):
    s, _ = pci_cfg(s, bridge, off, size, val)
  state = state.after(UOp(Ops.NOOP).after(s).end(bridge))

  # A resizable bar gets its largest size, before the bars get their addresses
  state = state.cfield(PCIState.cap).set(0x100)
  loop = UOp.loop(next(UOp.unique_num), state)
  s, hdr = pci_cfg(state.after(loop), bus, cap:=state.after(loop).cfield(PCIState.cap).load(), 4)
  def resize(s:UOp) -> UOp:
    s, sizes = pci_cfg(s, bus, cap + pci.PCI_REBAR_CAP, 4)
    s, ctrl = pci_cfg(s, bus, cap + pci.PCI_REBAR_CTRL, 4)
    size = (i:=UOp.range(28, next(UOp.unique_num), dtype=dtypes.int)).cast(dtypes.uint32) # bit 4 + size: it can be 1 MB << size
    largest = ((sizes >> (size + 4)) & 1).ne(0).where(size, 0).reduce(i, arg=Ops.MAX)
    ctrl = (ctrl & ~pci.PCI_REBAR_CTRL_BAR_SIZE) | (largest << pci.PCI_REBAR_CTRL_BAR_SHIFT)
    return pci_cfg(s, bus, cap + pci.PCI_REBAR_CTRL, 4, ctrl)[0]
  s = UOp.cond(pci.PCI_EXT_CAP_ID(hdr).eq(pci.PCI_EXT_CAP_ID_REBAR), resize, s)
  following = hdr.eq(0xffffffff).where(0, pci.PCI_EXT_CAP_NEXT(hdr))
  state = state.after(s.cfield(PCIState.cap).store(following).backedge(loop, following.ne(0)))

  # The bars are one after the other in both windows, in units of 2 MB
  state = state.cfield(PCIState.bar).set(0).cfield(PCIState.free).set((256 << 20) >> 21).cfield(PCIState.free_pref).set((32 << 30) >> 21)
  loop = UOp.loop(next(UOp.unique_num), state)
  i = state.after(loop).cfield(PCIState.bar).load()
  s, bar = pci_cfg(state.after(loop), bus, reg:=i * 4 + pci.PCI_BASE_ADDRESS_0, 4)
  is_mem = (bar & pci.PCI_BASE_ADDRESS_SPACE).eq(pci.PCI_BASE_ADDRESS_SPACE_MEMORY)
  wide, pref = is_mem & (bar & pci.PCI_BASE_ADDRESS_MEM_TYPE_64).ne(0), (bar & pci.PCI_BASE_ADDRESS_MEM_PREFETCH) >> 3
  def assign(s:UOp) -> UOp: # in two words: 64 bits are costly on the 8051
    s, lo = pci_cfg(pci_cfg(s, bus, reg, 4, 0xffffffff)[0], bus, reg, 4)
    s = UOp.cond(wide, lambda s: pci_cfg(s, bus, reg + 4, 4, 0xffffffff)[0], s)
    s, hi = pci_cfg(s, bus, reg + 4, 4)
    size_lo = ((lo & 0xfffffff0) ^ 0xffffffff) + 1
    size_hi = wide.where((hi ^ 0xffffffff) + size_lo.eq(0).cast(dtypes.uint32), 0)

    s, addr = mem_load(s, s, free:=PCIState.free.offset // 4 + pref)
    s, _ = pci_cfg(s, bus, reg, 4, addr << 21)
    s = UOp.cond(wide, lambda s: pci_cfg(s, bus, reg + 4, 4, addr >> 11)[0], s)
    for j, word in enumerate((addr << 21, addr >> 11, size_lo, size_hi)): s = mem_store(s, s, i * 4 + j, word)
    return mem_store(s, s, free, addr + (size_hi << 11) + ceildiv(size_lo, 1 << 21))
  following = i + 1 + wide.cast(dtypes.uint32) # the upper half of a wide bar is not a bar
  state = state.after(UOp.cond(is_mem, assign, s).cfield(PCIState.bar).store(following).backedge(loop, following < 6))

  s, ids = pci_cfg(pci_cfg(state, bus, pci.PCI_COMMAND, 1, enable)[0], bus, pci.PCI_VENDOR_ID, 4)
  return s.cfield(PCIState.ids).set(ids).sink()

# *** host

def host_paddrs(vaddr:int, size:int) -> list[int]: # where the pages of this machine's memory are, from now on
  if libc.mlock(vaddr, size): raise RuntimeError(f"Failed to lock memory at {vaddr:#x} with size {size:#x}")
  with open("/proc/self/pagemap", "rb") as pagemap:
    pagemap.seek(vaddr // 0x1000 * 8)
    return [(x & ((1 << 55) - 1)) * 0x1000 for x in array.array('Q', pagemap.read(size // 0x1000 * 8))]

def host_link(name:str, body:UOp) -> UOp: # it runs on the host whose memory it uses
  call = UOp.sink(body, arg=KernelInfo(f"run_{name}", optimized=True)).call()
  if (host:=to_tuple(call.device)[0]).split(":")[0] != host_of():
    submit = graph_rewrite(submit_on(call, host, "COMPUTE:0"), Compiled.pm_encode, name="encode")
    call = UOp.sink(submit, arg=KernelInfo(f"submit_{name}", estimates=Estimates(), optimized=True)).call()
  return link_linear(compile_linear(UOp(Ops.LINEAR, src=(call,)), beam=0, cache=True))

def host_run(name:str, body:UOp): run_linear(host_link(name, body), update_stats=False)
