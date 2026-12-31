# mypy: ignore-errors
from __future__ import annotations
import ctypes, struct
from dataclasses import replace
from tinygrad.device import Buffer, Compiled, Device, HostAllocator
from tinygrad.dtype import dtypes
from tinygrad.helpers import mv_address, to_name
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo
from tinygrad.renderer import Estimates
from tinygrad.renderer.llvmir import CPULLVMRenderer
from tinygrad.runtime.autogen import libc
from tinygrad.runtime.ops_asm24 import ASM24_MEM_SEGS, SRAM_SIZE, HALF, GO, USBMMIOInterface, HOST, usb_memcpy
from test.mockgpu.am.amdriver import PCI_VENDOR, PCI_DEVICE
from test.mockgpu.mockgpu import mock_callback, hook_reg, kick_gpus
from test.mockgpu.usb import _mock_usb_state as state

# *** the usb controller of rtnext: its programs run on the cpu

state.gpu.host_dma = False # rtnext maps what the gpu uses

class ASM24Allocator(HostAllocator):
  def _alloc(self, size:int, options): # an address on the bus is of a bar
    if options.external_ptr is not None:
      bars = {0x10: state.gpu.vram_addr, 0x18: state._doorbell_addr, 0x24: state.driver._bar5_addr}
      options = replace(options, external_ptr=bars[state._find_bar(options.external_ptr, size)[0]])
    return super()._alloc(size, options)
  def _view(self, addr:int, size:int) -> USBMMIOInterface: return USBMMIOInterface(self.dev, addr, size)

def access(self, write:bool, addr:int, data:memoryview): # what python reads and writes
  ctypes.memmove(*((addr, mv_address(data)) if write else (mv_address(data), addr)), len(data))
USBMMIOInterface.access = access

class ASM24Renderer(CPULLVMRenderer): packed_args = False # a submit on the cpu calls it

class ASM24Device(Compiled):
  renderers, handle = [ASM24Renderer], None

  def __init__(self, device:str=""):
    super().__init__(device, ASM24Allocator(self), None, arch=Device["CPU"].arch)
    bufs = {name: Buffer(self.device, size) for name, (size, _) in ASM24_MEM_SEGS.items()}
    bufs["words"] = bufs["sys"].view(ASM24_MEM_SEGS["words"][0], GO)
    bufs["usb_control"] = Buffer("CPU", HOST["usb_control"])
    Compiled.link_bufs |= {to_name(self.device, name): buf for name, buf in bufs.items()}

# *** config space

state._get_cfg(4, 0, 0)[:4] = struct.pack("<HH", PCI_VENDOR, PCI_DEVICE)

def mockgpu_pread(bus:int, ptr:int, n:int, off:int): ctypes.memmove(ptr, bytes(state._get_cfg(bus, 0, 0)[off:off + n]), n)
def mockgpu_pwrite(bus:int, ptr:int, n:int, off:int): state._cfg_write(bus, 0, 0, off, int.from_bytes(ctypes.string_at(ptr, n), "little"), n)
for fn in (mockgpu_pread, mockgpu_pwrite):
  setattr(libc.dll, fn.__name__, mock_callback(fn, argtypes=(ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64)))

Compiled.pm_lower["ASM24"] = PatternMatcher([
  (UPat.native(name).call(allow_any_len=True, name="call"), lambda call: UOp.native(f"mockgpu_{call.body.arg.code}").call(*call.src[1:]))
  for name in ("pread", "pwrite")] + [(p, f) for p, f in Compiled.pm_lower["CPU"].patterns if f in (hook_reg, kick_gpus)])

# *** copies: the kernels of rtnext wait for the host, which moves on when they call progress

def copy_windows(out:bool, ptr:int, n:int):
  sram, words = Compiled.link_bufs["asm24_sram"]._buf, (ctypes.c_uint32 * 2).from_address(Compiled.link_bufs["asm24_words"]._buf)
  for i, off in enumerate(range(0, n, win:=SRAM_SIZE if out else HALF)):
    staged, size = sram + off % SRAM_SIZE, min(win, n - off)
    if not out: ctypes.memmove(staged, ptr + off, size)
    words[0] = i + 1
    while words[1] != i + 1: yield False
    words[1] = 0
    if out: ctypes.memmove(ptr + off, staged, size)

def mockgpu_usb_copy(out:int, ptr:int, n:int):
  state.driver.copies.append(copy_windows(bool(out), ptr, n))
  (mmu:=state.gpu.mmu).invalidate(state.gpu.mmio.gfx.get_pt_base(), state.gpu.mmio.gfx.get_va_base()) # a map needs no flush
  for va, (pa, size, is_sys) in mmu.tlb.items(): # kernels use the addresses of the gpu
    if is_sys: libc.mremap(pa, 0, size, libc.MREMAP_MAYMOVE | libc.MREMAP_FIXED, ctypes.c_void_p(va))
libc.dll.mockgpu_usb_copy = mock_callback(mockgpu_usb_copy, argtypes=(ctypes.c_uint64,) * 3)

def usb_copy_submit(s:UOp, q:UOp, dst:UOp, src:UOp) -> UOp:
  host = dst if (out:=src.device == q.device) else src
  args = (UOp.const(int(out), dtypes.uint64).after(*s.src[1:]), host.getaddr("CPU"), UOp.const(host.nbytes(), dtypes.uint64))
  return UOp.native("mockgpu_usb_copy").call(*args)

Compiled.pm_encode = PatternMatcher([
  (UPat.sink(UPat(Ops.PROGRAM).call(allow_any_len=True, name="call"), arg=KernelInfo("asm24_compute_submit")).call(UPat(name="q")),
   lambda call, q: call.replace(src=(call.src[0], call.src[1].after(*q.src[1:]), *call.src[2:]))),
  (UPat.sink(UPat(Ops.STORE).call(UPat(name="dst"), UPat(name="src")), arg=KernelInfo("asm24_copy_submit")).call(UPat(name="q"))
   .after(allow_any_len=True, name="s"), usb_copy_submit)]) + PatternMatcher([(p, f) for p, f in Compiled.pm_encode.patterns if f is not usb_memcpy])

# *** a submit rings on the controller, the gpu runs at its end on the cpu, when the copies are there

SUBMIT = KernelInfo("hcq_submit", estimates=Estimates(), optimized=True)

def run_gpu(s:UOp) -> UOp:
  progress = UOp.native("mockgpu_progress").call(UOp.const(0, dtypes.uint64).after(*s.src))
  return progress.sink(arg=replace(SUBMIT, name="hcq_submit_cpu"))

Compiled.pm_lower["ASM24"] += PatternMatcher([(UPat.sink(arg=SUBMIT, name="s"), lambda s: s.replace(arg=replace(SUBMIT, name="hcq_submit_asm24")))])
Compiled.pm_lower["CPU"] += PatternMatcher([(UPat.sink(arg=SUBMIT, name="s"), run_gpu), # there is no usb to set up
  (UPat.native("libusb_set_interface_alt_setting").call(allow_any_len=True), lambda: UOp(Ops.NOOP))])
