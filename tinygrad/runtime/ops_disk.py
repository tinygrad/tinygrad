import os, sys, mmap, io, ctypes, contextlib, pathlib, functools, collections, struct
from dataclasses import replace
from typing import cast
from tinygrad.helpers import OSX, mv_address, flatten, to_tuple, unwrap, ceildiv
from tinygrad.device import BufferStorage, MMIOInterface, Compiled, Allocator, Buffer, BufferSpec, Device, host_of
from tinygrad.device import is_iface_usb
from tinygrad.dtype import dtypes
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, ParamArg, uopfunc
from tinygrad.codegen.hcq2 import ccall, patch, poll, copy_bytes
with contextlib.suppress(ImportError):
  import fcntl, _posixshmem
  from tinygrad.runtime.autogen import io_uring, libc

class DiskDevice(Compiled):
  def synchronize(self, timeout:int|None=None): pass

  def __init__(self, device:str):
    self.size: int|None = None
    self.fd: int|None = None
    self.refcount, self.info = 0, Buffer(host_of(), 16, options=BufferSpec(nolru=True)) # info: [fd, mmap address] for batch reads
    super().__init__(device, DiskAllocator(self), None)
  def _might_open(self, size:int):
    assert self.size is None or size <= self.size, f"can't reopen Disk tensor with larger size, opened with {self.size}, tried to open with {size}"
    if self.size is not None:
      self.refcount += 1
      return
    filename = self.device[len("disk:"):]

    if filename.startswith("shm:"):
      fd = _posixshmem.shm_open("/"+filename[4:].lstrip("/"), os.O_RDWR, 0o600)
      self.mem = mmap.mmap(fd, size, mmap.MAP_SHARED | MAP_POPULATE | MAP_LOCKED)
      os.close(fd)
    else:
      try: self.fd, rdonly = os.open(filename, os.O_RDWR|os.O_CREAT), False
      except OSError: self.fd, rdonly = os.open(filename, os.O_RDONLY), True
      if (o_direct:=getattr(os, "O_DIRECT", 0)):
        with contextlib.suppress(OSError): fcntl.fcntl(self.fd, fcntl.F_SETFL, fcntl.fcntl(self.fd, fcntl.F_GETFL) | o_direct)
      if not pathlib.Path(filename).is_block_device() and os.fstat(self.fd).st_size < size: os.ftruncate(self.fd, size)
      self.mem = mmap.mmap(self.fd, size, access=mmap.ACCESS_COPY if rdonly else mmap.ACCESS_DEFAULT)
      self.info.host.view()[:16] = struct.pack("2Q", self.fd, mv_address(memoryview(self.mem)))
    self.size = size
    if hasattr(self.mem, 'madvise') and (hp := getattr(mmap, "MADV_HUGEPAGE", None)) is not None:
      with contextlib.suppress(OSError): self.mem.madvise(hp) # some systems have transparent_hugepage disabled
    self.refcount += 1
  def _might_close(self):
    self.refcount -= 1
    if self.refcount == 0:
      if self.fd is not None: os.close(self.fd)
      try: self.mem.close()
      except BufferError: pass
      self.size = None

class DiskBuffer:
  def __init__(self, device:DiskDevice, size:int, offset=0):
    self.device, self.size, self.offset = device, size, offset
  def __repr__(self): return f"<DiskBuffer size={self.size} offset={self.offset}>"
  def _buf(self) -> memoryview:
    assert hasattr(self.device, "mem"), f"DiskBuffer wasn't opened: {self.device.device}"
    return memoryview(self.device.mem)[self.offset:self.offset+self.size]

MAP_LOCKED, MAP_POPULATE = 0 if OSX else 0x2000, getattr(mmap, "MAP_POPULATE", 0 if OSX else 0x008000)
class DiskAllocator(Allocator):
  lru = False
  def _alloc(self, size:int, options) -> BufferStorage:
    self.dev._might_open(size)
    return BufferStorage(opaque:=DiskBuffer(self.dev, size), None, MMIOInterface(mv_address(opaque._buf()), size))

  def _free(self, storage:BufferStorage, options): self.dev._might_close()
  def _as_buffer(self, src:DiskBuffer): return src._buf()
  def _copyin(self, dest:DiskBuffer, src:memoryview): dest._buf()[:] = src
  def _copyout(self, dest:memoryview, src:DiskBuffer):
    if OSX and self.dev.fd is not None:
      # OSX doesn't seem great at mmap, this is faster
      with io.FileIO(self.dev.fd, "a+b", closefd=False) as fo:
        fo.seek(src.offset)
        bytes_read = 0
        while (n := fo.readinto(dest[bytes_read:])) is not None and n > 0: bytes_read += n
    else:
      dest[:] = src._buf()

  def _offset(self, buf:DiskBuffer, size:int, offset:int): return DiskBuffer(buf.device, size, offset)

# *****************
# UOps implementation

CHUNK_SZ, READ_SZ, SLOTS, RING_ENTRIES = 64 << 20, 1 << 20, 2, 256
SLOT_SZ, STAGE_SZ = CHUNK_SZ + 4096, 4096 + SLOTS * (CHUNK_SZ + 4096) # +4096: reads are page aligned. stage: a page of ready flags, then the slots

@uopfunc
def disk_read(srcs:UOp, fd:UOp, rings:UOp, sqes:UOp) -> UOp: # srcs: [mmap address, bytes, file info, stage, first slot] per copy
  p = unwrap(uring())[1]
  srcs, rings, sqes = (b.replace(arg=replace(b.arg, volatile=True, device=None)) for b in (srcs, rings, sqes))

  # for each copy
  row = (copy:=UOp.range(srcs.max_numel() // 5, 0, dtype=dtypes.uint64)) * 5
  src_va, nbytes, file_va, stage_va, first = (srcs.index(row + i).load() for i in range(5))
  file, ready = (UOp(Ops.REFPARAM, src=(UOp.const(n), addr), arg=ParamArg(0, dtypes.uint64, volatile=True))
                 for n, addr in ((2, file_va), (SLOTS, stage_va)))

  # for each chunk: wait for the gpu to free this slot
  slot = (first + (chunk:=UOp.range(ceildiv(nbytes, CHUNK_SZ), 1, dtype=dtypes.uint64))) % SLOTS
  free = (busy:=ready.after(loop:=UOp.loop(3))[slot]).backedge(loop, busy.ne(0))
  pos = src_va + chunk * CHUNK_SZ - file[1]
  span = (pos % 4096 + (nbytes - chunk * CHUNK_SZ).minimum(CHUNK_SZ) + 4095) // 4096 * 4096

  # for each read: queues READ_SZ of the chunk's pages. an sqe is 8 words: fd << 32 | flags << 8 | opcode, file offset, address, bytes
  tail, read = rings.after(free)[p.sq_off.tail // 4].cast(dtypes.uint64), UOp.range(nreads:=ceildiv(span, READ_SZ), 2, dtype=dtypes.uint64)
  sqe = [file[0] << 32 | io_uring.IOSQE_ASYNC << 8 | io_uring.IORING_OP_READ, pos - pos % 4096 + read * READ_SZ,
         stage_va + 4096 + slot * SLOT_SZ + read * READ_SZ, (span - read * READ_SZ).minimum(READ_SZ)]
  queued = UOp.group(*[sqes[(tail + read) % RING_ENTRIES * 8 + j].store(v) for j, v in enumerate(sqe)]).end(read)

  # submits the reads, waits for all, marks the chunk read
  to_submit = nreads.cast(dtypes.int).after(rings.after(queued)[p.sq_off.tail // 4].store((tail + nreads).cast(dtypes.uint32)))
  done = ccall(libc.syscall, io_uring.NR_io_uring_enter, fd.index(0).load(), to_submit, to_submit, io_uring.IORING_ENTER_GETEVENTS, 0, 0)
  reaped = rings.after(done)[p.cq_off.head // 4].store(rings.after(done)[p.cq_off.tail // 4])
  return ready.after(reaped)[slot].store(1).end(chunk).end(copy).sink()

# *****************
# 2. rewriter

def is_disk_read(c:UOp) -> bool:
  dev, src = [to_tuple(b.device)[0] for b in c.src[1:3]] if c.op is Ops.CALL and c.body.op is Ops.STORE else ("", "")
  return src.startswith("DISK:") and not src.startswith("DISK:shm:") and not dev.startswith("NULL") and bool(uring()) \
    and bool(Device.target_for(dev).get("copy", 1)) and not is_iface_usb(dev)

def disk_queue_encoder(s:UOp) -> UOp:
  lin = s.without_after.body
  fd = UOp.extern((1,), dtypes.int32, host_of(), "uring_fd") # the ring is this process', its fd links too
  rings = UOp.extern((unwrap(uring())[2].nbytes // 4,), dtypes.uint32, host_of(), "uring_rings")
  sqes = UOp.extern((8 * RING_ENTRIES,), dtypes.uint64, host_of(), "uring_sqes")

  # The host interleaves devices, but must assign slots in the same order as each device's copy queue.
  # [mmap address, bytes, file info, stage, first slot] per copy in a table: an arg each would hit ctypes' 1024 limit
  words, chunks = list[UOp](), collections.Counter[str]()
  for c in lin.src:
    dev, src = Device.canonicalize(to_tuple(c.src[1].device)[0]), c.src[2]
    file = UOp.extern((2,), dtypes.uint64, to_tuple(src.device)[0], "disk_info")
    stage = UOp.extern((STAGE_SZ,), dtypes.uint8, dev, "disk_stage")
    words += [src.getaddr(host_of()), UOp.const(src.nbytes(), dtypes.uint64), file.getaddr(host_of()), stage.getaddr(host_of()),
              UOp.const(chunks[dev] % SLOTS, dtypes.uint64)]
    chunks[dev] += ceildiv(src.nbytes(), CHUNK_SZ)
  table = UOp.alloc((8 * len(words),), dtypes.uint8, device=host_of())
  srcs = patch(table, [(8 * i, w) for i, w in enumerate(words)]).bitcast(dtypes.uint64)
  return disk_read(srcs.after(*s.src[1:]), fd, rings, sqes)

def disk_copy_rewriter(s:UOp) -> UOp|None:
  call, lin = s.without_after, s.without_after.body
  if not (copies:=[(i, c) for i, c in enumerate(lin.src) if is_disk_read(c)]): return None

  # [slot 0 ready, slot 1 ready, ...] at the start of the gpu's stage
  dev = call.src[1].device
  ready = UOp.extern((STAGE_SZ,), dtypes.uint8, dev, "disk_stage")[:SLOTS * 8].bitcast(dtypes.uint64)

  chunk_idx, gpu_ops = 0, collections.defaultdict[int, list[UOp]](list)
  for i, c in copies:
    nbytes, slots = c.src[2].nbytes(), ready.getaddr(dev) + 4096 + c.src[2].getaddr(host_of()) % 4096
    for offset in range(0, nbytes, CHUNK_SZ):
      slot, dst, nb = chunk_idx % SLOTS, c.src[1].getaddr() + offset, min(CHUNK_SZ, nbytes - offset)
      gpu_ops[i] += [poll(ready[slot:], UOp.const(1, dtypes.uint64)), copy_bytes(dst, slots + slot * SLOT_SZ, nb), ready[slot:].index(0).store(0)]
      chunk_idx += 1
  return call.replace(src=(lin.replace(src=tuple(flatten(gpu_ops.get(i, [c]) for i, c in enumerate(lin.src)))), call.src[1])).after(*s.src[1:])

pm_disk_encode = PatternMatcher([
  (UPat.sink().call(UPat(Ops.PARAM, name="q")).after(allow_any_len=True, name="s"),
   lambda s, q: disk_queue_encoder(s) if q.arg.name == "DISK_READ:0" else None),
  (UPat.sink().call(UPat(Ops.PARAM)).after(allow_any_len=True, name="s"), disk_copy_rewriter),
])
Compiled.pm_encode = pm_disk_encode + Compiled.pm_encode

# *****************
# 3. bufferize

def shared(fd:int, at:int, n:int) -> Buffer: # n bytes of memory the kernel shares at offset at
  return Buffer(host_of(), n, options=BufferSpec(external_ptr=libc.mmap(0, n, mmap.PROT_READ|mmap.PROT_WRITE, mmap.MAP_SHARED, fd, at)))

@functools.cache
def uring() -> tuple[int, io_uring.struct_io_uring_params, Buffer, Buffer]|None: # fd, offsets, the rings (heads, tails, cqes), the sqes
  if sys.platform != "linux" or hasattr(sys, "getandroidapilevel"): return None
  p = io_uring.struct_io_uring_params(flags=io_uring.IORING_SETUP_NO_SQARRAY)
  if (fd:=libc.syscall(io_uring.NR_io_uring_setup, RING_ENTRIES, ctypes.byref(p))) < 0: return None
  return fd, p, shared(fd, io_uring.IORING_OFF_SQ_RING, p.cq_off.cqes + 16 * p.cq_entries), shared(fd, io_uring.IORING_OFF_SQES, 64 * RING_ENTRIES)

@functools.cache
def _stage(dev) -> Buffer: return Buffer(host_of(dev), STAGE_SZ, options=BufferSpec(cpu_access=True), initial_value=bytes(STAGE_SZ))

@functools.cache
def _uring_fd() -> Buffer: return Buffer(host_of(), 4, initial_value=struct.pack("i", unwrap(uring())[0]))

Compiled.link_bufs |= {"disk_info": lambda b: cast(DiskDevice, Device[b.device]).info, "disk_stage": lambda b: _stage(b.device),
                       "uring_fd": lambda b: _uring_fd(), "uring_rings": lambda b: unwrap(uring())[2], "uring_sqes": lambda b: unwrap(uring())[3]}
