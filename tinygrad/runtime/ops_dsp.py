from __future__ import annotations
import ctypes, functools, os, mmap, tempfile, pathlib, array, threading, contextlib, signal, time, weakref
from dataclasses import replace
from tinygrad.device import Buffer, BufferStorage, MMIOInterface, BufferSpec, Compiled, Allocator, host_of
from tinygrad.renderer import TinyELF, tc
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo, uopfunc
from tinygrad.codegen.hcq2 import cstruct, patch, get_call_kernel_args
from tinygrad.helpers import getenv, round_up, mv_address, to_mv, cpu_objdump, system, diskcache, Target, to_name
from tinygrad.renderer.cstyle import ClangRenderer
from tinygrad.runtime.support.c import ioctl_cmd
from tinygrad.runtime.support.memory import TLSFAllocator
from tinygrad.runtime.support.compiler_cpu import ClangCompiler
from tinygrad.runtime.autogen import libc, qcom_dsp
if getenv("IOCTL"): import extra.dsp.run # noqa: F401 # pylint: disable=unused-import

remote_arg = 'typedef union { struct { void *pv; unsigned int len; } buf; struct { int fd; unsigned int offset; } dma; } remote_arg;'

L2_SIZE = 1 << 20 # inferred from times on the chip

def prefetch(x:UOp, r:UOp) -> UOp|None:
  # the DSP fetches nothing ahead by itself, so each step of an outermost loop asks for the memory of the next step
  if x.ranges or any(s.op is Ops.CALL for s in x.src[0].src): return None # not outermost, or already done
  # the last load of each buffer, if its index doesn't depend on memory
  loads = {i.src[0]: i.src[1] for u in x.toposort() if u.op is Ops.LOAD and
           not (i:=u.src[0]).op_in_backward_slice_with_self(Ops.LOAD, Ops.STORE)}
  fetches, size = [], 0
  for b, idx in loads.items():
    first = idx.substitute({q: q.const_like(0) for q in idx.ranges if q is not r})
    # how far the inner loops go below (a flip) and above the first load, without the range of variables
    base, step = [i.substitute({r: r.const_like(0)}).simplify() for i in (first, idx)]
    below, above = step.vmin - base.vmin, step.vmax - base.vmax
    size += (span:=(above - below)*b.dtype.itemsize)
    lines = (span + 8192) // 128 # 8 KB is memory latency (.6 us) * bandwidth (13 GB/s)
    # the start has to be mapped, and a padded load can be outside of the buffer
    start = first.substitute({r: (r + 1).minimum(r.src[0] - 1)}, walk=True) + below
    start = start.maximum(0).minimum(min(b.max_numel() - 1, idx.dtype.max))
    fetches.append(UOp.native(f"__builtin_HEXAGON_Y5_l2fetch({{0}}, {128<<32 | 128<<16 | lines}ll);", fmt=True).call(b.index(start)))
  # if this step and the next don't fit in the cache, a fetch pushes out what is in use
  if 2*size > L2_SIZE: return None
  return UOp.group(x.src[0], *fetches).end(r)

def render_narrow_stack(ctx, x:UOp) -> str|None:
  # clang 20 can be wrong when a 32-bit word repeats in a vector of 8 or 16 bit lanes, it splats only the low lane of the word. it splats words right,
  # so build the vector from words. TODO: clang 23 has the fix
  if len(set(x.src)) == len(x.src) and all(y.op is Ops.INDEX for y in x.src): return None # a shuffle, like a flip
  bits = x.dtype.bitsize
  # a word is made with shifts, clang 20 is wrong for vectors of 4 bytes from comparisons
  words = ["|".join(f"((unsigned)({ctx[y]})&{2**bits-1})<<{i*bits}" for i,y in enumerate(w)) for w in zip(*[iter(x.src)]*(32//bits), strict=True)]
  return f"({ctx.render_type(x)})(unsigned __attribute__((vector_size({x.nbytes()})))){{{','.join(words)}}}"

class DSPRenderer(ClangRenderer):
  packed_args = False
  tensor_cores = tc.hexagon
  extra_matcher = PatternMatcher([(UPat().end(UPat(Ops.RANGE, name="r"), name="x"), prefetch)]) + ClangRenderer.extra_matcher
  string_rewrite = PatternMatcher([
    # vdmpy adds the products too, but saturates
    (UPat(Ops.WMMA, name="x"), lambda ctx,x:
      f"({{ __auto_type p = __builtin_HEXAGON_V6_vmpyh_128B({ctx[x.src[1]]}, __builtin_bit_cast(int, {ctx[x.src[0]]})); "
      f"{ctx[x.src[2]]} + __builtin_HEXAGON_V6_lo_128B(p) + __builtin_HEXAGON_V6_hi_128B(p); }})"),
    (UPat(Ops.STACK, dtypes.int8s+dtypes.int16s, name="x"), render_narrow_stack),
  ]) + ClangRenderer.string_rewrite
  type_map = { **ClangRenderer.type_map, dtypes.uint64: "unsigned long long", dtypes.int64: "long long" }
  code_for_op = {k:v for k,v in ClangRenderer.code_for_op.items() if k != Ops.SQRT}

  def __init__(self, target:Target): self.target, self.compiler = target, DSPCompiler()

  def supported_dtypes(self): return super().supported_dtypes() - {dtypes.half}

# linked into each batch's library: an RPC calls entry, entry calls the kernels
def entry_src(calls:list[str]) -> str:
  return remote_arg + f'''
struct dcvs_v2_req {{ int type; int _pad; _Bool dcvs_enable; char dcvs_option; _Bool set_latency; int latency; _Bool set_dcvs_params; short _pad2;
  char target_corner; char min_corner; char max_corner; int _pad3[3]; }};
int HAP_power_set(void*, void*);
int qurt_mem_cache_cleaninvall(void);
typedef unsigned long long u64;
u64 HAP_perf_get_time_us(void);
int entry(unsigned long long handle, unsigned int sc, remote_arg* pra) {{
  if (sc >> 24 == 2) {{
    struct dcvs_v2_req req = {{.type=7, .dcvs_enable=0, .set_latency=1, .latency=100, .set_dcvs_params=1, .target_corner = 6 /* TURBO */}};
    HAP_power_set((void*)handle, (void*)&req);
    // the caches aren't coherent with the CPU. before the batch too, a prefetch of the last one can end after its flush
    qurt_mem_cache_cleaninvall();
    {' '.join(calls)}
    qurt_mem_cache_cleaninvall();
  }}
  return 0;
}}
'''

# a library that maps memory
map_src = remote_arg + '''
void* HAP_mmap(void *addr, int len, int prot, int flags, int fd, long offset);
int entry(unsigned long long handle, unsigned int sc, remote_arg* pra) {
  if ((sc>>24) == 2) *(unsigned long long*)pra[1].buf.pv = (unsigned int)HAP_mmap(0, *(int*)pra[0].buf.pv, 3, 0, pra[2].dma.fd, 0);
  return 0; }'''

def rpc_sc(method=0, ins=0, outs=0, fds=0): return (method << 24) | (ins << 16) | (outs << 8) | fds
def rpc_prep_args(bufs:list[memoryview], nfds=0): # only has the addresses of bufs, the caller holds them until the call ends
  pra = (qcom_dsp.union_remote_arg * (len(bufs) + nfds))()
  for i, mv in enumerate(bufs): pra[i].buf.pv, pra[i].buf.len = ctypes.c_void_p(mv_address(mv)), mv.nbytes
  return pra

# ***** queue *****

@uopfunc
def dsp_rpc(req:UOp, err:UOp, fd:UOp) -> UOp: # runs a batch, with signals blocked like FastRPCIface.rpc
  cmd = UOp.const(ioctl_cmd(qcom_dsp.FASTRPC_IOCTL_INVOKE), dtypes.uint32)
  mask = UOp.placeholder((16,), dtypes.uint64, addrspace=AddrSpace.REG).index(0) # a sigset_t has 128 bytes
  mask = mask.after(UOp.ccall(libc.dll.pthread_sigmask, signal.SIG_BLOCK, UOp(Ops.BINARY, arg=b"\xff" * 128).index(0), mask))
  ret = UOp.ccall(libc.dll.ioctl, fd, cmd, req.after(mask).index(0))
  # the first error stays
  return UOp.sink(err.index(UOp.const(0).valid(err.index(0).load().eq(0))).store(ret.cast(err.dtype)),
                  UOp.ccall(libc.dll.pthread_sigmask, signal.SIG_SETMASK, mask.after(ret), UOp.const(0, dtypes.uint64)))

def dsp_compute_submit(s:UOp, q:UOp) -> UOp:
  devs, args, calls, objs = (q.device,), list[tuple[int, UOp]](), list[str](), dict[str, TinyELF]()
  def arg(w:UOp, ctype:str) -> str: # 8 bytes each
    args.append((8 * len(args), w if dtypes.is_float(w.dtype) else w.cast(dtypes.uint64)))
    return f"*({ctype}*)(pra[0].buf.pv+{args[-1][0]})"

  *cmds, signal_store = s.without_after.body.src
  for u in cmds: # the DSP runs them in order
    if u.op is Ops.CALL and u.body.op is Ops.PROGRAM:
      name = (obj:=TinyELF.from_program(u.body)).name
      if objs.setdefault(name, obj) != obj: # kernels can share a name, a library can't have it twice
        name = f"kernel_{u.body.key.hex()}"
        objs[name] = replace(obj, lib=DSPCompiler().compile_cached(f"#pragma redefine_extname {obj.name} {name}\n{u.body.src[2].arg}"))
      types = [DSPRenderer.type_map[dt] if a is AddrSpace.ALU else "void*" for _,a,dt,_ in obj.signature]
      vals = [arg(w, t) for w, t in zip(get_call_kernel_args(u, u.body, devs), types)]
      calls.append(f'__attribute__((visibility("hidden"))) void {name}({", ".join(types) or "void"}); {name}({", ".join(vals)});')
    elif u.op is Ops.CALL and u.body is UOp.native("timestamp"): calls.append(f"({arg(u.src[1].getaddr(devs), 'u64*')})[1] = HAP_perf_get_time_us();")

  lib = UOp(Ops.LINEAR, src=tuple(UOp(Ops.BINARY, arg=o) for o in (DSPCompiler().compile_cached(entry_src(calls)), *[o.lib for o in objs.values()])))
  handle = (h:=UOp.alloc((1,), dtypes.uint32, device=q.device, name="program")).after(h.store(lib)).index(0).load()
  kernargs = patch(UOp.alloc((8 * len(args),), dtypes.uint8, device=host_of(), name="kernargs").after(*s.src[1:]), args)
  pra = cstruct(qcom_dsp.struct_remote_buf, pv=kernargs.storage_base.getaddr(host_of()), len=kernargs.max_numel())
  req = cstruct(qcom_dsp.struct_fastrpc_ioctl_invoke, handle=handle, sc=rpc_sc(method=2, ins=1), pra=pra.getaddr(host_of()))
  err = UOp.extern((1,), dtypes.int64, host_of(), to_name(q.device, "error"))
  fd = UOp.extern((), dtypes.int32, None, to_name(q.device, "fd"))
  # the RPC returns when the batch is done, so the host signals
  timeline, value = signal_store.src
  return timeline.src[0].after(dsp_rpc(req.after(kernargs), err, fd)).index(0).store(value)

Compiled.pm_encode += PatternMatcher([
  (UPat.sink(arg=KernelInfo("dsp_compute_submit")).call(UPat(name="q")).after(allow_any_len=True, name="s"), dsp_compute_submit)])

# ***** device *****

class DSPAllocator(Allocator['DSPDevice']):
  lru = False # freed memory goes back to its chunk
  def __init__(self, dev:DSPDevice):
    super().__init__(dev)
    # the DSP hangs after a few hundred maps, so buffers share chunks. they stay mapped, also when they are empty
    self.chunks:list[tuple[TLSFAllocator, MMIOInterface]] = []
    self.freed:list[BufferStorage] = []

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    assert options.external_ptr is None, "the DSP can't use an external pointer"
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
    # hexagon-vector-combine miscompiles vector (a*b) >> c. if a and b have 16 bits, it keeps only 16 bits of the result
    super().__init__(["hexagon", "hexagonv65", "hvx=v65", "hvx-length=128b"],
                     extra_options=["-Wall", "-Werror", "-Wframe-larger-than=14336", "-fno-stack-protector",
                                    "-mllvm", "-hexagon-vector-combine=0"])

  # the DSP loader counts a segment's pages from its size alone, so code has to start on a page
  # https://github.com/llvm/llvm-project/issues/157597
  def link(self, objs:list[bytes], args:str="-shared -Wl,-z,separate-code,-z,max-page-size=4096") -> bytes:
    return link_objs(f"{self.cmd[0]} --target=hexagon {' '.join(self.args)} {args} -fuse-ld=lld -nostdlib", objs)

  def disassemble(self, lib:bytes): return cpu_objdump(lib, "llvm-objdump")

MAX_LIBS = 100 # the DSP hangs at about 240 open libraries + mapped chunks, at most 120 chunks fit. a live batch keeps its library open

class FastRPCIface:
  count = 1

  def __init__(self, dev:DSPDevice, device_id:int):
    self.ion_fd, self.rpc_fd = os.open('/dev/ion', os.O_RDONLY), os.open('/dev/adsprpc-smd', os.O_RDONLY | os.O_NONBLOCK)
    shell = pathlib.Path('/dsp/cdsp/fastrpc_shell_3').read_bytes()
    shell_fd, shell_addr = self.ion_alloc(sz:=round_up(len(shell), 0x1000))
    ctypes.memmove(shell_addr, shell, len(shell))
    qcom_dsp.FASTRPC_IOCTL_GETINFO(self.rpc_fd, 3)
    qcom_dsp.FASTRPC_IOCTL_CONTROL(self.rpc_fd, req=0x3)
    qcom_dsp.FASTRPC_IOCTL_INIT(self.rpc_fd, flags=0x1, file=shell_addr, filelen=sz, filefd=shell_fd)
    qcom_dsp.FASTRPC_IOCTL_INVOKE(self.rpc_fd, handle=3, sc=rpc_sc(method=3, ins=0, outs=0))
    threading.Thread(target=self.listen, daemon=True).start()

  def ion_alloc(self, size:int) -> tuple[int, int]:
    b = qcom_dsp.ION_IOC_ALLOC(self.ion_fd, len=size, align=0x200, heap_id_mask=1<<qcom_dsp.ION_SYSTEM_HEAP_ID, flags=qcom_dsp.ION_FLAG_CACHED)
    fd = qcom_dsp.ION_IOC_SHARE(self.ion_fd, handle=b.handle).fd
    qcom_dsp.ION_IOC_FREE(self.ion_fd, handle=b.handle) # the fd keeps the memory
    return fd, libc.mmap(0, size, mmap.PROT_READ|mmap.PROT_WRITE, mmap.MAP_SHARED, fd, 0)

  def alloc(self, size:int) -> BufferStorage:
    fd, host_addr = self.ion_alloc(size)
    try: addr = self.map(fd, size)
    except Exception:
      libc.munmap(host_addr, size)
      os.close(fd)
      raise
    return BufferStorage(addr, None, MMIOInterface(host_addr, size))

  @functools.cached_property
  def map_lib(self) -> int: return self.open_lib((DSPCompiler().compile_cached(map_src),))

  def rpc(self, handle:int, method:int, ins:list[memoryview], outs:list[memoryview], fds:tuple[int, ...]=()):
    pra = rpc_prep_args(bufs:=ins + outs, len(fds))
    inv = qcom_dsp.struct_fastrpc_ioctl_invoke(handle=handle, sc=rpc_sc(method, len(ins), len(outs), len(fds)), pra=pra)
    pra_fds, attrs = (ctypes.c_int32 * len(pra))(*[-1] * len(bufs), *fds), (ctypes.c_uint32 * len(pra))(*[0] * len(bufs), *[1] * len(fds))
    # signals wait for the end, the driver would finish an interrupted call later, into memory that is freed by then
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, signal.valid_signals())
    try: qcom_dsp.FASTRPC_IOCTL_INVOKE_ATTRS(self.rpc_fd, fds=pra_fds, attrs=attrs, inv=inv)
    except OSError as e: raise RuntimeError("DSP call failed") from e # BEAM skips a kernel with a RuntimeError
    finally: signal.pthread_sigmask(signal.SIG_SETMASK, mask)

  def open_lib(self, objs:tuple[bytes, ...]) -> int:
    self.lib = DSPCompiler().link(list(objs)) # the listener serves it
    # the DSP knows a library by its name, opening the name of one that is still open gives that one
    fp = f"file:///tinylib{hash(self.lib)}?entry&_modver=1.0&_dom=cdsp\0"
    self.rpc(0, 0, [memoryview(array.array('I', [len(fp), 0xff])), memoryview(bytearray(fp.encode()))],
             [ret:=memoryview(bytearray(8)), err:=memoryview(bytearray(0xff))])
    if ret.cast('i')[1] < 0: raise RuntimeError(f"Cannot open lib: {err.tobytes().split(bytes(1))[0].decode()}")
    return ret.cast('I')[0]

  def close_lib(self, handle:int):
    self.rpc(0, 1, [memoryview(array.array('I', [handle, 0xff]))], [memoryview(bytearray(8)), memoryview(bytearray(0xff))])

  def map(self, fd:int, size:int) -> int: # the address on the DSP
    self.rpc(self.map_lib, 2, [memoryview(array.array('I', [size]))], [addr:=memoryview(bytearray(8)).cast('Q')], (fd,))
    if addr[0] in (0, 0xffffffff): raise RuntimeError(f"can't map {size} bytes on the DSP")
    return addr[0]

  def listen(self):
    # Setup initial request arguments.
    context, status = 0, 0xffffffff
    req_args = rpc_prep_args([msg_send:=memoryview(bytearray(0x10)).cast('I'), out_buf:=memoryview(bytearray(0x10000)).cast('I'),
                              msg_recv:=memoryview(bytearray(0x10)).cast('I'), in_buf:=memoryview(bytearray(0x10000)).cast('I')])
    req_args[1].buf.len = 0

    while True:
      # Update message request and send it.
      msg_send[:] = array.array('I', [context, status, req_args[1].buf.len, in_buf.nbytes])

      try: qcom_dsp.FASTRPC_IOCTL_INVOKE(self.rpc_fd, handle=0x3, sc=0x04020200, pra=req_args)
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

      status = 0
      if sc == 0x20200: pass # greeting
      elif sc == 0x13050100: # open
        name = in_args[3].tobytes()[:-1].decode()
        try:
          if name.startswith("tinylib"): os.pwrite(fd:=os.memfd_create(name), self.lib, 0)
          else: fd = os.open(name, os.O_RDONLY)
        except OSError: fd = -1 # not an error status: this DSP waits forever after any, even with no outputs
        out_args[0].cast('i')[0] = fd
      elif sc == 0x3010000: os.close(in_args[0].cast('I')[0])
      elif sc == 0x9010000: os.lseek(*in_args[0].cast('i')[:3])
      elif sc == 0x4010200: # read
        buf = os.read(*in_args[0].cast('I')[:2])
        out_args[1][:len(buf)] = buf
        out_args[0].cast('I')[0:2] = array.array('I', [len(buf), int(len(buf) == 0)])
      elif sc == 0x1f020100: # stat
        stat = os.stat(in_args[1].tobytes()[:-1].decode())
        out_stat = qcom_dsp.struct_apps_std_STAT.from_address(mv_address(out_args[0]))
        for f in out_stat._real_fields_: out_stat.__setattr__(f[0], int(getattr(stat, f"st_{f[0]}", 0)))
      elif sc == 0x2010100: # mmap
        st = qcom_dsp.FASTRPC_IOCTL_MMAP(self.rpc_fd, fd=-1, flags=in_args[0].cast('I')[2], vaddrin=0, size=in_args[0].cast('Q')[3])
        out_args[0].cast('Q')[0:2] = array.array('Q', [0, st.vaddrout])
      else: raise RuntimeError(f"Unknown op: {sc=:X}")

def MOCKIface(dev:DSPDevice, device_id:int):
  from test.mockgpu.dsp import MOCKIface
  return MOCKIface(dev, device_id)

class DSPDevice(Compiled):
  renderers = [DSPRenderer]
  ifaces = [FastRPCIface, MOCKIface]
  timestamp_divider = 1.0 # us

  def __init__(self, device:str=""):
    self.iface = self._select_iface(device)
    super().__init__(device, DSPAllocator(self), None)
    self.libs = dict[tuple[bytes, ...], int]() # the open libraries by their objects, the last used one is at the end
    self.batches = weakref.WeakKeyDictionary[Buffer, tuple[bytes, ...]]() # each live batch's handle buffer, its library stays open
    Compiled.link_bufs |= {to_name(device, "fd"): self.iface.rpc_fd, to_name(device, "error"): lambda b: self.error_state}
    Compiled.pm_link += PatternMatcher([
      (UPat(Ops.BUFFER, name="b").store(UPat(Ops.LINEAR, name="objs")), lambda b, objs, d=self: d.load(b.buffer, tuple(o.arg for o in objs.src)))])

  def load(self, buf:Buffer, objs:tuple[bytes, ...]) -> UOp|None: # open a batch's library, its handle goes to buf
    if buf.device != self.device: return None
    if (handle:=self.libs.pop(objs, None)) is None:
      if len(self.libs) == MAX_LIBS:
        unused = next((l for l in self.libs if l not in self.batches.values()), None)
        if unused is None: raise RuntimeError(f"{MAX_LIBS} batches are in use")
        self.iface.close_lib(self.libs.pop(unused))
      handle = self.iface.open_lib(objs)
    self.libs[objs], self.batches[buf] = handle, objs
    buf.host.view(fmt='I')[0] = handle
    return UOp(Ops.NOOP)

  def on_device_hang(self): pass # synchronize raises what failed
