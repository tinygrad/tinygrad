from __future__ import annotations
import ctypes, os, mmap, tempfile, pathlib, array, threading, contextlib, struct, signal, time
from tinygrad.device import BufferStorage, MMIOInterface, BufferSpec, Compiled, Allocator, Program
from tinygrad.renderer import TinyELF
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.uop.ops import Ops
from tinygrad.helpers import getenv, round_up, mv_address, to_mv, cpu_objdump, system, diskcache, Target, unwrap
from tinygrad.renderer.cstyle import ClangRenderer
from tinygrad.runtime.support.memory import TLSFAllocator
from tinygrad.runtime.support.compiler_cpu import ClangCompiler
from tinygrad.runtime.autogen import libc, qcom_dsp
if getenv("IOCTL"): import extra.dsp.run # noqa: F401 # pylint: disable=unused-import

remote_arg = 'typedef union { struct { void *pv; unsigned int len; } buf; struct { int fd; unsigned int offset; } dma; } remote_arg;'

class DSPRenderer(ClangRenderer):
  packed_args = False
  type_map = { **ClangRenderer.type_map, dtypes.uint64: "unsigned long long", dtypes.int64: "long long" }
  code_for_op = {k:v for k,v in ClangRenderer.code_for_op.items() if k != Ops.SQRT}

  def __init__(self, target:Target): self.target, self.compiler = target, DSPCompiler()

  def supported_dtypes(self): return super().supported_dtypes() - {dtypes.half}

# a kernel's library has this too, an RPC calls it and it calls the kernel
def entry_src(name:str, signature:tuple) -> str:
  types = [DSPRenderer.type_map[dt] if a is AddrSpace.ALU else "void*" for _,a,dt,_ in signature]
  args = [f"*({t}*)(pra[0].buf.pv+{i*8})" for i,t in enumerate(types)]
  return remote_arg + f'''
struct dcvs_v2_req {{ int type; int _pad; _Bool dcvs_enable; char dcvs_option; _Bool set_latency; int latency; _Bool set_dcvs_params; short _pad2;
  char target_corner; char min_corner; char max_corner; int _pad3[3]; }};
int HAP_power_set(void*, void*);
int qurt_mem_cache_cleaninvall(void);
unsigned long long HAP_perf_get_time_us(void);
__attribute__((visibility("hidden"))) void {name}({', '.join(types) or 'void'});
int entry(unsigned long long handle, unsigned int sc, remote_arg* pra) {{
  if (sc >> 24 == 2) {{
    struct dcvs_v2_req req = {{.type=7, .dcvs_enable=0, .set_latency=1, .latency=100, .set_dcvs_params=1, .target_corner = 6 /* TURBO */}};
    HAP_power_set((void*)handle, (void*)&req);
    // the caches aren't coherent with the CPU. before the kernel too, a prefetch of the last one can end after its flush
    qurt_mem_cache_cleaninvall();
    unsigned long long start = HAP_perf_get_time_us();
    {name}({', '.join(args)});
    *(unsigned long long*)pra[1].buf.pv = HAP_perf_get_time_us() - start;
    qurt_mem_cache_cleaninvall();
  }}
  return 0;
}}
'''

# a library that maps memory, it stays mapped when this closes
map_src = remote_arg + '''
void* HAP_mmap(void *addr, int len, int prot, int flags, int fd, long offset);
int entry(unsigned long long handle, unsigned int sc, remote_arg* pra) {
  if ((sc>>24) == 2) *(unsigned long long*)pra[1].buf.pv = (unsigned int)HAP_mmap(0, *(int*)pra[0].buf.pv, 3, 0, pra[2].dma.fd, 0);
  return 0; }'''

def rpc_sc(method=0, ins=0, outs=0, fds=0): return (method << 24) | (ins << 16) | (outs << 8) | fds
def rpc_prep_args(ins=None, outs=None, in_fds=None):
  ins, outs, in_fds = ins or list(), outs or list(), in_fds or list()

  pra = (qcom_dsp.union_remote_arg * (len(ins) + len(outs) + len(in_fds)))()
  fds = (ctypes.c_int32 * (len(ins) + len(outs) + len(in_fds)))(*([-1] * (len(ins) + len(outs))), *in_fds)
  attrs = (ctypes.c_uint32 * (len(ins) + len(outs) + len(in_fds)))(*([0] * (len(ins) + len(outs))), *([1] * (len(in_fds))))

  for i, mv in enumerate(ins + outs): pra[i].buf.pv, pra[i].buf.len = ctypes.c_void_p(mv_address(mv) if mv.nbytes > 0 else 0), mv.nbytes
  return pra, fds, attrs, (ins, outs)

class DSPProgram(Program['DSPDevice']):
  def __init__(self, dev:DSPDevice, obj:TinyELF, links=None):
    self.dev, self.signature = dev, obj.signature
    self.lib = dev.iface.link(entry_src(obj.name, obj.signature), obj.lib)

  def __call__(self, *args, global_size:tuple[int,int,int]=(1,1,1), local_size:tuple[int,int,int]=(1,1,1), wait=False, **kw):
    data = b"".join(struct.pack(unwrap(dt.fmt) if a is AddrSpace.ALU else 'Q', x).ljust(8, b'\0') for x,(_,a,dt,_) in zip(args, self.signature))
    return self.dev.iface.exec_lib(self.lib, data) / 1e6

class DSPAllocator(Allocator['DSPDevice']):
  lru = False # freed memory goes back to its chunk
  def __init__(self, dev:DSPDevice):
    super().__init__(dev)
    # the DSP hangs after a few hundred maps, so buffers share chunks. they stay mapped, also when they are empty
    self.chunks:list[tuple[TLSFAllocator, MMIOInterface]] = []
    self.freed:list[BufferStorage] = []

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    while self.freed: (storage:=self.freed.pop()).meta.free(storage.buf)
    for chunk in self.chunks:
      with contextlib.suppress(MemoryError): return self._suballoc(*chunk, size)
    mem = self.dev.iface.alloc(sz:=round_up(size + size // 16, 16 << 20)) # TLSF looks for up to 1/16 more
    self.chunks.append(chunk:=(TLSFAllocator(sz, base=mem.buf), mem.host))
    return self._suballoc(*chunk, size)

  def _suballoc(self, heap:TLSFAllocator, host:MMIOInterface, size:int) -> BufferStorage:
    addr = heap.alloc(size, align=128) # vectors that aren't aligned are slow
    return BufferStorage(addr, heap, host.view(addr - heap.base, size))

  # only a list append, the garbage collector can call this in the middle of an alloc
  def _free(self, storage:BufferStorage, options:BufferSpec): self.freed.append(storage)

@diskcache
def link_objs(cmd:str, objs:list[bytes]) -> bytes:
  with tempfile.TemporaryDirectory() as d:
    for i, obj in enumerate(objs): pathlib.Path(d, f"{i}.o").write_bytes(obj)
    system(f"{cmd} -o {d}/lib {' '.join(f'{d}/{i}.o' for i in range(len(objs)))}")
    return pathlib.Path(d, "lib").read_bytes()

class DSPCompiler(ClangCompiler):
  def __init__(self):
    # the DSP has 15768 bytes of stack at entry, 14336 leaves room for its frame. qemu has more
    super().__init__(["hexagon", "hexagonv65", "hvx=v65", "hvx-length=128b"],
                     extra_options=["-Wall", "-Werror", "-Wframe-larger-than=14336", "-fno-stack-protector"])

  # the DSP loader counts a segment's pages from its size alone, so code has to start on a page
  # https://github.com/llvm/llvm-project/issues/157597
  def link(self, objs:list[bytes], args:str="-shared -Wl,-z,separate-code,-z,max-page-size=4096") -> bytes:
    return link_objs(f"{self.cmd[0]} --target=hexagon {' '.join(self.args)} {args} -fuse-ld=lld -nostdlib", objs)

  def disassemble(self, lib:bytes): return cpu_objdump(lib, "llvm-objdump")

MAX_LIBS = 100 # the DSP hangs at about 240 open libraries + mapped chunks, at most 120 chunks fit

class FastRPCIface:
  count = 1

  def __init__(self, dev:DSPDevice, device_id:int):
    self.libs = dict[bytes, int]() # open libraries, least recently used first
    self.ion_fd, self.rpc_fd = os.open('/dev/ion', os.O_RDONLY), os.open('/dev/adsprpc-smd', os.O_RDONLY | os.O_NONBLOCK)
    shell = pathlib.Path('/dsp/cdsp/fastrpc_shell_3').read_bytes()
    shell_fd, shell_addr = self.ion_alloc(sz:=round_up(len(shell), 0x1000))
    ctypes.memmove(shell_addr, shell, len(shell))
    qcom_dsp.FASTRPC_IOCTL_GETINFO(self.rpc_fd, 3)
    qcom_dsp.FASTRPC_IOCTL_CONTROL(self.rpc_fd, req=0x3)
    qcom_dsp.FASTRPC_IOCTL_INIT(self.rpc_fd, flags=0x1, file=shell_addr, filelen=sz, filefd=shell_fd)
    qcom_dsp.FASTRPC_IOCTL_INVOKE(self.rpc_fd, handle=3, sc=rpc_sc(method=3, ins=0, outs=0))
    RPCListener(self).start()

  def link(self, entry:str, obj:bytes) -> bytes: return (c:=DSPCompiler()).link([c.compile_cached(entry), obj])

  def ion_alloc(self, size:int) -> tuple[int, int]:
    b = qcom_dsp.ION_IOC_ALLOC(self.ion_fd, len=size, align=0x200, heap_id_mask=1<<qcom_dsp.ION_SYSTEM_HEAP_ID, flags=qcom_dsp.ION_FLAG_CACHED)
    fd = qcom_dsp.ION_IOC_SHARE(self.ion_fd, handle=b.handle).fd
    qcom_dsp.ION_IOC_FREE(self.ion_fd, handle=b.handle) # the fd keeps the memory
    return fd, libc.mmap(0, size, mmap.PROT_READ|mmap.PROT_WRITE, mmap.MAP_SHARED, fd, 0)

  def alloc(self, size:int) -> BufferStorage:
    fd, host_addr = self.ion_alloc(size)
    try:
      addr = self.exec_lib((c:=DSPCompiler()).link([c.compile_cached(map_src)]), struct.pack("I", size), fds=(fd,))
      if addr in (0, 0xffffffff): raise RuntimeError(f"can't map {size} bytes on the DSP")
    except Exception:
      libc.munmap(host_addr, size)
      os.close(fd)
      raise
    return BufferStorage(addr, None, MMIOInterface(host_addr, size))

  def get_lib(self, lib:bytes) -> int:
    if (handle:=self.libs.pop(lib, None)) is None:
      if len(self.libs) == MAX_LIBS: self.close_lib(self.libs.pop(next(iter(self.libs))))
      handle = self.open_lib(lib)
    self.libs[lib] = handle
    return handle

  def open_lib(self, lib):
    self.binded_lib, self.binded_lib_off = lib, 0
    # the DSP knows a library by its name, opening the name of one that is still open gives that one
    fp = f"file:///tinylib{hash(lib)}?entry&_modver=1.0&_dom=cdsp\0"
    pra, _, _, _ = rpc_prep_args(ins=[memoryview(array.array('I', [len(fp), 0xff])), memoryview(bytearray(fp.encode()))],
                                 outs=[o1:=memoryview(bytearray(0x8)), o2:=memoryview(bytearray(0xff))])
    qcom_dsp.FASTRPC_IOCTL_INVOKE(self.rpc_fd, handle=0, sc=rpc_sc(method=0, ins=2, outs=2), pra=pra)
    if o1.cast('i')[1] < 0: raise RuntimeError(f"Cannot open lib: {o2.tobytes().split(bytes(1))[0].decode()}")
    return o1.cast('I')[0]

  def close_lib(self, handle):
    pra, _, _, _ = rpc_prep_args(ins=[memoryview(array.array('I', [handle, 0xff]))], outs=[memoryview(bytearray(0x8)), memoryview(bytearray(0xff))])
    qcom_dsp.FASTRPC_IOCTL_INVOKE(self.rpc_fd, handle=0, sc=rpc_sc(method=1, ins=1, outs=2), pra=pra)

  def exec_lib(self, lib:bytes, args:bytes, fds:tuple[int, ...]=()) -> int: # the library's output, a kernel gives its time in us
    pra, in_fds, attrs, _ = rpc_prep_args(ins=[memoryview(bytearray(args))], outs=[ret:=memoryview(bytearray(8)).cast('Q')], in_fds=fds)
    # signals wait for the end, the driver would finish an interrupted call later, into memory that is freed by then
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, signal.Signals)
    try:
      inv = qcom_dsp.struct_fastrpc_ioctl_invoke(handle=self.get_lib(lib), sc=rpc_sc(method=2, ins=1, outs=1, fds=len(fds)), pra=pra)
      qcom_dsp.FASTRPC_IOCTL_INVOKE_ATTRS(self.rpc_fd, fds=in_fds, attrs=attrs, inv=inv)
    except OSError as e: raise RuntimeError("DSP call failed") from e # BEAM skips a kernel with a RuntimeError
    finally: signal.pthread_sigmask(signal.SIG_SETMASK, mask)
    return ret[0]

class RPCListener(threading.Thread):
  def __init__(self, iface:FastRPCIface):
    super().__init__()
    self.iface, self.daemon = iface, True

  def run(self):
    # Setup initial request arguments.
    context, status, TINYFD = 0, 0xffffffff, 0xffff
    req_args, _, _, _ = rpc_prep_args(ins=[msg_send:=memoryview(bytearray(0x10)).cast('I'), out_buf:=memoryview(bytearray(0x10000)).cast('I')],
                                      outs=[msg_recv:=memoryview(bytearray(0x10)).cast('I'), in_buf:=memoryview(bytearray(0x10000)).cast('I')])
    req_args[1].buf.len = 0

    while True:
      # Update message request and send it.
      msg_send[:] = array.array('I', [context, status, req_args[1].buf.len, in_buf.nbytes])

      try: qcom_dsp.FASTRPC_IOCTL_INVOKE(self.iface.rpc_fd, handle=0x3, sc=0x04020200, pra=req_args)
      except OSError:
        time.sleep(.01) # if the connection is gone this never ends
        continue

      context, inbufs, outbufs = msg_recv[0], ((sc:=msg_recv[2]) >> 16) & 0xff, (msg_recv[2] >> 8) & 0xff

      in_ptr, out_ptr, objs = mv_address(in_buf), mv_address(out_buf), []
      for i in range(inbufs + outbufs):
        obj_ptr = round_up(in_ptr + 4, 8) if i < inbufs else round_up(out_ptr + 4, 8)
        objs.append(to_mv(obj_ptr, obj_size:=to_mv(in_ptr, 4).cast('I')[0]))
        if i < inbufs: in_ptr = obj_ptr + obj_size
        else:
          to_mv(out_ptr, 4).cast('I')[0] = obj_size
          out_ptr = obj_ptr + obj_size
          in_ptr += 4

      in_args, out_args = objs[:inbufs], objs[inbufs:]
      req_args[1].buf.len = out_ptr - mv_address(out_buf)

      status = 0 # reset status, will set if error
      if sc == 0x20200: pass # greating
      elif sc == 0x13050100: # open
        try: out_args[0].cast('I')[0] = TINYFD if (name:=in_args[3].tobytes()[:-1].decode()).startswith("tinylib") else os.open(name, os.O_RDONLY)
        except OSError: out_args[0].cast('i')[0] = -1 # not an error status: this DSP waits forever after any, even with no outputs
      elif sc == 0x3010000:
        if (fd:=in_args[0].cast('I')[0]) != TINYFD: os.close(fd)
      elif sc == 0x9010000: # seek
        if (fd:=in_args[0].cast('I')[0]) == TINYFD:
          assert in_args[0].cast('I')[2] == qcom_dsp.APPS_STD_SEEK_SET, "Supported only SEEK_SET"
          res, self.iface.binded_lib_off = 0, in_args[0].cast('I')[1]
        else: res = os.lseek(fd, in_args[0].cast('I')[1], in_args[0].cast('I')[2])
        status = 0 if res >= 0 else res
      elif sc == 0x4010200: # read
        if (fd:=in_args[0].cast('I')[0]) == TINYFD:
          buf = self.iface.binded_lib[self.iface.binded_lib_off:self.iface.binded_lib_off+in_args[0].cast('I')[1]]
          self.iface.binded_lib_off += len(buf)
        else: buf = os.read(fd, in_args[0].cast('I')[1])
        out_args[1][:len(buf)] = buf
        out_args[0].cast('I')[0:2] = array.array('I', [len(buf), int(len(buf) == 0)])
      elif sc == 0x1f020100: # stat
        stat = os.stat(in_args[1].tobytes()[:-1].decode())
        out_stat = qcom_dsp.struct_apps_std_STAT.from_address(mv_address(out_args[0]))
        for f in out_stat._real_fields_: out_stat.__setattr__(f[0], int(getattr(stat, f"st_{f[0]}", 0)))
      elif sc == 0x2010100: # mmap
        st = qcom_dsp.FASTRPC_IOCTL_MMAP(self.iface.rpc_fd, fd=-1, flags=in_args[0].cast('I')[2], vaddrin=0, size=in_args[0].cast('Q')[3])
        out_args[0].cast('Q')[0:2] = array.array('Q', [0, st.vaddrout])
      else: raise RuntimeError(f"Unknown op: {sc=:X}")

def MOCKIface(dev:DSPDevice, device_id:int):
  from test.mockgpu.dsp import MOCKIface
  return MOCKIface(dev, device_id)

class DSPDevice(Compiled):
  renderers = [DSPRenderer]
  ifaces = [FastRPCIface, MOCKIface]

  def __init__(self, device:str=""):
    self.iface = self._select_iface(device)
    super().__init__(device, DSPAllocator(self), DSPProgram)
