from __future__ import annotations
import os, mmap, array
from tinygrad.uop.ops import UOp
from tinygrad.dtype import dtypes
from tinygrad.device import Buffer, BufferSpec, host_of
from tinygrad.helpers import round_up
from tinygrad.codegen.hcq2 import ccall, patch
from tinygrad.runtime.autogen import libc

# *** for the programs of a driver: s is the state, what they do is after it

def mem_load(s:UOp, mem:UOp, i:UOp|int) -> tuple[UOp, UOp]: return s.after(val:=mem.after(s).index(i).load()), val
def mem_store(s:UOp, mem:UOp, i:UOp|int, val:UOp|int) -> UOp: return s.after(mem.after(s).index(i).store(UOp.const(val, dtypes.uint32)))

def mem_copy(s:UOp, mem:UOp, addr:UOp|int, data:bytes, rows=()) -> UOp: # rows: words of data the program fills in
  src = patch(UOp.alloc((n:=round_up(len(data), 4),), dtypes.uint8, device=s.device, name="data"), rows, data.ljust(n, b'\0'))
  return s.after(ccall(libc.memcpy, mem.after(s).index(addr // 4), src.index(0), UOp.const(n, dtypes.uint64)))

def sleep(s:UOp, secs:float) -> UOp: return s.after(ccall(libc.usleep, UOp.const(int(secs * 1e6), dtypes.uint32).after(s)))

# *** the pci devices of this machine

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

# *** the memory of this machine

def host_paddrs(vaddr:int, size:int) -> list[int]: # where the pages of this machine's memory are, from now on
  if libc.mlock(vaddr, size): raise RuntimeError(f"Failed to lock memory at {vaddr:#x} with size {size:#x}")
  with open("/proc/self/pagemap", "rb") as pagemap:
    pagemap.seek(vaddr // 0x1000 * 8)
    return [(x & ((1 << 55) - 1)) * 0x1000 for x in array.array('Q', pagemap.read(size // 0x1000 * 8))]
