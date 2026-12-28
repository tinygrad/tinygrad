import mmap, os, pathlib, struct, subprocess
from tinygrad.helpers import DEBUG
from tinygrad.device import BufferStorage, MMIOInterface
from tinygrad.runtime.ops_dsp import DSPCompiler
from tinygrad.runtime.autogen import libc

# qemu runs a kernel as a program, dsp.c is linked into it. the heap is a file that both map
class MOCKIface:
  count, base = 1, 0x60000000 # qemu has its stack at 0x40000000

  def __init__(self, dev, device_id:int): self.heap_fd = os.memfd_create("heap")

  def alloc(self, size:int) -> BufferStorage:
    if (offset:=os.fstat(self.heap_fd).st_size) + size > 2 << 30: raise MemoryError("the DSP can map about 2 GB")
    os.truncate(self.heap_fd, offset + size)
    host_addr = libc.mmap(0, size, mmap.PROT_READ|mmap.PROT_WRITE, mmap.MAP_SHARED, self.heap_fd, offset)
    return BufferStorage(self.base + offset, None, MMIOInterface(host_addr, size))

  def link(self, entry:str, obj:bytes) -> bytes:
    src = entry + pathlib.Path(__file__).with_name("dsp.c").read_text()
    return (c:=DSPCompiler()).link([c.compile_cached(src), obj], "-static")

  def exec_lib(self, lib:bytes, args:bytes) -> int:
    heap = struct.pack("3Q", self.heap_fd, self.base, os.fstat(self.heap_fd).st_size)
    with open(os.memfd_create("prg"), "wb", buffering=0) as prg:
      prg.write(lib)
      ret = subprocess.run(["qemu-hexagon-static", *(["-strace"] if DEBUG >= 5 else []), f"/proc/self/fd/{prg.fileno()}"],
                           input=heap + args, pass_fds=[self.heap_fd, prg.fileno()], stdout=subprocess.PIPE, check=True)
    return struct.unpack("Q", ret.stdout)[0]
