import ctypes, mmap, os, pathlib, signal, struct, subprocess
from dataclasses import replace
from tinygrad.helpers import DEBUG
from tinygrad.device import BufferStorage, Compiled, MMIOInterface
from tinygrad.uop.ops import PatternMatcher, UPat
from tinygrad.runtime.ops_dsp import DSPCompiler, remote_arg
from tinygrad.runtime.autogen import libc, qcom_dsp

# qemu runs a batch as a program, dsp.c is linked into it. the heap is a file that both map
class MOCKIface:
  count, base = 1, 0x60000000 # qemu has its stack at 0x40000000

  def __init__(self, dev, device_id:int): self.rpc_fd = os.memfd_create("heap") # the RPC maps the heap

  def alloc(self, size:int) -> BufferStorage:
    if (offset:=os.fstat(self.rpc_fd).st_size) + size > 2 << 30: raise MemoryError("the DSP can map about 2 GB")
    os.truncate(self.rpc_fd, offset + size)
    host_addr = libc.mmap(0, size, mmap.PROT_READ|mmap.PROT_WRITE, mmap.MAP_SHARED, self.rpc_fd, offset)
    return BufferStorage(self.base + offset, None, MMIOInterface(host_addr, size))

  def open_lib(self, objs:tuple[bytes, ...]) -> int:
    src = remote_arg + "\n" + pathlib.Path(__file__).with_name("dsp.c").read_text()
    lib = (c:=DSPCompiler()).link([c.compile_cached(src), *objs], "-static")
    os.pwrite(handle:=os.memfd_create("prg"), lib, 0)
    return handle

  def close_lib(self, handle:int): os.close(handle)

@ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint64)
def mock_ioctl(heap_fd:int, cmd:int, req:int) -> int: # the RPC that runs a batch
  # the driver doesn't survive a signal in a call
  if signal.valid_signals() - signal.pthread_sigmask(signal.SIG_BLOCK, ()) - {signal.SIGKILL, signal.SIGSTOP}: return -1
  inv = qcom_dsp.struct_fastrpc_ioctl_invoke.from_address(req)
  args = inv.pra[0].buf
  heap = struct.pack("3Q", heap_fd, MOCKIface.base, os.fstat(heap_fd).st_size)
  # a shell, as an exception would give an undefined result
  return subprocess.run(f"qemu-hexagon-static {'-strace' * (DEBUG >= 5)} /proc/self/fd/{inv.handle}", shell=True,
                        input=heap + ctypes.string_at(args.pv, args.len), pass_fds=[heap_fd, inv.handle]).returncode
setattr(libc.dll, "mockdsp_ioctl", mock_ioctl)
Compiled.pm_lower["CPU"] += PatternMatcher([(UPat.native("ioctl", name="n"), lambda n: n.replace(arg=replace(n.arg, code="mockdsp_ioctl")))])
