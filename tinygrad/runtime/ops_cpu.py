from __future__ import annotations
import platform, ctypes, struct, json
from typing import Any
from tinygrad.helpers import OSX, unwrap, data64_le, cpu_profile, DEV, select_first_inited, to_name
from tinygrad.device import Compiled, Program, HostAllocator, BufferSpec, renderer_name, host_of
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo
from tinygrad.dtype import dtypes
from tinygrad.renderer import TinyELF
from tinygrad.runtime.support.c import DLL
from tinygrad.renderer.cstyle import ClangRenderer, TCCRenderer
from tinygrad.renderer.llvmir import CPULLVMRenderer
from tinygrad.renderer.nir import LVPRenderer
from tinygrad.renderer.x86 import X86Renderer
from tinygrad.runtime.support.elf import jit_loader
from tinygrad.runtime.support.system import RemotePCIDevice, RemoteCmd, REMOTE_REQ
from tinygrad.runtime.autogen import libc
from tinygrad.codegen.hcq2 import ccall, patch, layout_args, get_call_kernel_args
from tinygrad.engine.realize import get_runtime
from tinygrad.codegen.compile import lower_and_compile, lower_call

class CPUProgram(Program['CPUDevice']):
  rt_lib, libm = DLL('rt', 'System' if OSX else 'gcc_s'), DLL('m', 'm')

  def _load(self, lib, base=0): return lib if lib[:4] != libc.ELFMAG.encode() else jit_loader(lib, base=base, link_libs=list(DLL._loaded_.values()),
                                                                                              link_syms={n:p.buf.buf for n,p in self.links.items()})

  def __init__(self, dev:CPUDevice, obj:TinyELF, links:dict[str,CPUProgram]):
    self.dev, self.name, self.signature, self.profile_key, self.links = dev, obj.name, obj.signature, obj.profile_key, links
    self.emulator:Any = None
    self.lvp = obj.target.renderer == "LVP"
    self.packer = struct.Struct(''.join(unwrap(dt.fmt) for _, dt in TinyELF.iter_sig(self.signature)))
    if dev.remote is not None:
      link_ids = json.dumps({n:p.fxn for n,p in links.items()}).encode()
      self.fxn:Any = dev.remote.rpc(RemoteCmd.LOAD_PROG, len(obj.lib), len(link_ids), payload=obj.lib + link_ids)[0]
    else:
      self.buf = dev.allocator.alloc(len(obj.lib), BufferSpec(nolru=True))
      loaded = self._load(obj.lib, self.buf.buf)
      unwrap(self.buf.host)[:len(loaded)] = loaded
      if DEV.target("CPU").interface == "MOCK":
        from test.device.cpu.emu import X86Machine
        self.emulator = X86Machine(loaded, self.buf.buf)

      # RWX pages are unrepresentable on apple silicon (https://blog.svenpeter.dev/posts/m1_sprr_gxf/), so flip the written pages to R-X
      libc.mprotect(ctypes.c_void_p(self.buf.buf), len(obj.lib), libc.PROT_READ | libc.PROT_EXEC)

      # __clear_cache isn't a normal libc function, but a compiler support routine found in libgcc_s for gcc and compiler-rt for clang.
      # libgcc_s comes as shared library but compiler-rt is only a bunch of static library archives which we can't directly load, but fortunately
      # it somehow found its way into libSystem on macos (likely because it used __builtin_clear_cache) and libgcc_s is ~always present on linux
      # Using ["name"] instead of .name because otherwise name is getting mangled: https://docs.python.org/3.12/reference/expressions.html#index-5
      if 'rt' in DLL._loaded_: CPUProgram.rt_lib["__clear_cache"](ctypes.c_void_p(self.buf.buf), ctypes.c_void_p(self.buf.buf + len(loaded)))
      else:
        # msync should be a universal POSIX way to do this
        libc.msync(ctypes.c_void_p(self.buf.buf), len(loaded), libc.MS_SYNC | libc.MS_INVALIDATE)

      self.fxn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(self.buf.buf)

  def __call__(self, *args:int, global_size:tuple[int,int,int]=(1,1,1), local_size:tuple[int,int,int]=(1,1,1),
               wait:bool=False, timeout:int|None=None) -> float|None:
    hdr = 12 if self.lvp else 0
    kernargs = ctypes.create_string_buffer(hdr + len(args) * 8)
    if self.lvp: struct.pack_into('<3I', kernargs, 0, *data64_le(ctypes.addressof(kernargs) + hdr), len(args) * 2)
    self.packer.pack_into(kernargs, hdr, *args)
    with cpu_profile(self.name, self.dev.device, profile_key=self.profile_key) as prof:
      if self.emulator is not None: self.emulator.run_abi(ctypes.addressof(kernargs))
      else: self.fxn(kernargs)
    return float(unwrap(prof.en) - prof.st) * 1e-6 if wait else None

def node_submit(s:UOp, q:UOp) -> UOp:
  lowered = lower_and_compile(UOp(Ops.LINEAR, src=(unwrap(lower_call(s.body.src[0])),))).src[0]
  call, link_patches = lowered.without_after, lowered.src[1:] if lowered.op is Ops.AFTER else ()
  pad = -struct.calcsize(REMOTE_REQ) % 8
  args = layout_args(get_call_kernel_args(call, call.body, (q.device,)), hdr:=pad + struct.calcsize(REMOTE_REQ))
  size = max([o + w.dtype.itemsize for o, w in args], default=hdr)
  req = UOp.alloc((size,), dtypes.uint8, device=host_of(q.device), name="exec_prog").after(*link_patches)
  blob = (bytes(pad) + struct.pack(REMOTE_REQ, RemoteCmd.EXEC_PROG, 0, 0, 0, size - hdr, 0)).ljust(size, b"\0")
  req = patch(req, [(pad + struct.calcsize('<BII'), UOp(Ops.GETADDR, src=(call.body,), arg=q.device)), *args], blob)
  return ccall(libc.write, UOp.extern((), dtypes.int32, None, to_name(q.device, "sock")), req.index(pad), UOp.const(size - pad, dtypes.uint64)).sink()
Compiled.pm_encode += PatternMatcher([(UPat.sink(arg=KernelInfo("cpu_compute_submit")).call(UPat(name="q"), name="s"), node_submit)])

class CPUDevice(Compiled):
  renderers = [ClangRenderer, CPULLVMRenderer, LVPRenderer, X86Renderer, TCCRenderer]

  def __init__(self, device:str=""):
    self.remote = None
    if len(parts:=device.split(':')) == 3:
      self.remote = RemotePCIDevice("CPU", f"remote:{device[4:]}:0", RemotePCIDevice.connect(parts[1], int(parts[2])))
      Compiled.link_bufs |= {to_name(device, "sock"): self.remote.sock.fileno()}
      Compiled.pm_link += PatternMatcher([(UPat(Ops.GETADDR, src=(UPat(Ops.PROGRAM, name="prg"),), name="g"),
                                           lambda g, prg, d=device: UOp.const(get_runtime(d, prg).fxn, dtypes.uint64) if g.arg == d else None)])
    arch = {'amd64':'x86_64', 'aarch64':'arm64'}.get(m:=platform.machine().lower(), m)+",native"
    host = select_first_inited([TCCRenderer, CPULLVMRenderer, ClangRenderer], "no host renderer", None, DEV.target("CPU", arch=arch))
    super().__init__(device, HostAllocator(self), CPUProgram, arch=arch, props={"copy": 0, "hcq": renderer_name(type(host), "CPU")})

  def synchronize(self, timeout:int|None=None):
    if self.remote is not None: self.remote.rpc(RemoteCmd.PING)
    super().synchronize(timeout)
