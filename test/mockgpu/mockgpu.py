import ctypes, time, os, builtins, fcntl, typing, traceback, sys, importlib, threading, dataclasses
from tinygrad.helpers import DEV, dedup, to_mv, to_tuple, round_up, getenv
from tinygrad.device import Compiled, host_of
from tinygrad.dtype import dtypes
from tinygrad.uop.ops import sint, UOp, UPat, Ops, PatternMatcher, KernelInfo
from tinygrad.runtime.support.system import FileIOInterface, PCIDevState
from tinygrad.runtime.autogen import libc
from test.mockgpu.nv.nvdriver import NVDriver
from test.mockgpu.amd.amddriver import AMDDriver
from test.mockgpu.am.amdriver import AMDriver, AMUSBDriver, PCIBUS, pci_open as mock_pci_open
start = time.perf_counter()

drivers = [cls() for t in DEV.value if (cls:={"MOCKPCI+AMD": AMDriver, "MOCKKFD+AMD": AMDDriver, "MOCK+AMD": AMDDriver, "MOCKUSB+AMD": AMUSBDriver,
                                              "MOCK+NV": NVDriver}.get(f"{t.interface}+{t.device}"))]
tracked_fds: dict[int, typing.Any] = {}

def mock_callback(fn, restype=None, argtypes=(ctypes.c_uint64,)):
  @ctypes.CFUNCTYPE(restype, *argtypes)
  def callback(*args):
    try: return fn(*args)
    except BaseException:
      # ctypes cannot propagate exceptions to the compiled submit/wait loop. Don't leave it waiting on a failed queue.
      try:
        traceback.print_exc()
        sys.stderr.flush()
      finally: os._exit(1)
  return callback

@mock_callback
def mockgpu_doorbell(addr:int): # compiled stores aren't tracked, so the submits report their doorbells
  for st,en,_,wcb in [x for d in drivers for x in d.tracked_addresses]:
    if st <= addr < en: wcb(None, addr - st)
setattr(libc.dll, "mockgpu_doorbell", mockgpu_doorbell)

mocked = {t.device for t in DEV.value if t.interface.startswith("MOCK")}
def hook_doorbells(s:UOp) -> UOp|None:
  hooks = tuple(UOp.native("mockgpu_doorbell").call(b.getaddr(host_of(d)).after(c)) for c in s.toposort() if c.op is Ops.CALL
                for b in c.src[1:] if b.op is Ops.EXTERN and "doorbell" in str(b.arg.name) and (d:=to_tuple(b.device)[0]).split(":")[0] in mocked)
  hooks += tuple(UOp.native("mockgpu_doorbell").call(b.src[1].after(st)) for st in s.toposort() if st.op is Ops.STORE
                 for b in [st.buf_uop] if b.op is Ops.REFPARAM and b.arg.name == "doorbell") # of rtnext
  return None if all(h in s.src for h in hooks) else s.replace(src=tuple(dedup(s.src + hooks)))
Compiled.pm_lower["CPU"] += PatternMatcher([(UPat(Ops.SINK, name="s"), hook_doorbells)])

def mockgpu_reg(addr:int, val:int|None=None): # compiled programs read and write registers the way python does
  regs, i = next((to_mv(st, en - st).cast('I'), (addr - st) // 4) for d in drivers for st,en,*_ in d.tracked_addresses if st <= addr < en)
  if val is None: return regs[i]
  regs[i] = val
setattr(libc.dll, "mockgpu_read_reg", mock_callback(mockgpu_reg, ctypes.c_uint32))
setattr(libc.dll, "mockgpu_write_reg", mock_callback(mockgpu_reg, argtypes=(ctypes.c_uint64, ctypes.c_uint32)))

def hook_reg(regs:UOp, i:UOp, val:UOp|None=None) -> UOp|None:
  if (bar:=regs.without_after).op is not Ops.REFPARAM or bar.arg.name != "am_mmio": return None
  addr = (bar.src[1] + i.cast(dtypes.uint64) * 4).after(*(regs.src[1:] if regs.op is Ops.AFTER else ()))
  if val is None: return UOp.native("mockgpu_read_reg", dtype=dtypes.uint32).call(addr)
  return UOp.native("mockgpu_write_reg").call(addr, val)
Compiled.pm_lower["CPU"] += PatternMatcher([(UPat.var("regs").index(UPat.var("i")).load(), hook_reg),
                                            (UPat.var("regs").index(UPat.var("i")).store(UPat.var("val")), hook_reg)])

@mock_callback
def mockgpu_pci_open(state:int): mock_pci_open(PCIBUS, PCIDevState.from_address(state), 0) # the files of the mock are python's
setattr(libc.dll, "mockgpu_pci_open", mockgpu_pci_open)
Compiled.pm_lower["CPU"] += PatternMatcher([(UPat(Ops.CALL, src=(UPat(Ops.SINK, name="fn"), UPat.var("s"))), lambda fn, s:
  UOp.native("mockgpu_pci_open").call(s.index(0)) if fn.arg.name == "pci_dev_open" else None)])

# compiled programs open, map and control the files of the mock the way python does. Those of several gpus boot at once
files_lock, flock = threading.Lock(), threading.Lock()
def mock_open(path:bytes, flags:int) -> int:
  with files_lock: return -1 if (fd:=_open(path.decode(), flags)) is None else fd
def mock_ioctl(fd:int, request:int, arg:int) -> int:
  with files_lock: return tracked_fds[fd].ioctl(fd, request, arg) if fd in tracked_fds else libc.dll.ioctl(fd, request, ctypes.c_void_p(arg))
def mock_mmap(start:int, sz:int, prot:int, flags:int, fd:int, offset:int) -> int:
  return tracked_fds[fd].mmap(start, sz, prot, flags, fd, offset) if fd in tracked_fds else libc.mmap(start, sz, prot, flags, fd, offset)
def mock_flock(fd:int, op:int) -> int:
  if fd not in tracked_fds: return libc.dll.flock(fd, op)
  if op == fcntl.LOCK_UN: flock.release()
  else: flock.acquire()
  return 0
mocked_libc = {"open": (mock_open, ctypes.c_int, (ctypes.c_char_p, ctypes.c_int)), "flock": (mock_flock, ctypes.c_int, (ctypes.c_int,) * 2),
               "ioctl": (mock_ioctl, ctypes.c_int, (ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64)),
               "mmap": (mock_mmap, ctypes.c_uint64, (ctypes.c_uint64,) * 2 + (ctypes.c_int,) * 3 + (ctypes.c_int64,))}
for name, (fn, restype, argtypes) in mocked_libc.items(): setattr(libc.dll, f"mockgpu_{name}", mock_callback(fn, restype, argtypes))
Compiled.pm_lower["CPU"] += PatternMatcher([(UPat(Ops.NATIVE, name="fn"), lambda fn:
  fn.replace(arg=dataclasses.replace(fn.arg, code=f"mockgpu_{fn.arg.code}")) if fn.arg.code in mocked_libc else None)])

@mock_callback
def mockgpu_progress(_:int): # compiled spin loops wait on the gpus, which run only when called
  for d in drivers: d.progress()
  if (mock_cuda:=sys.modules.get("test.mockgpu.cuda.cuda")) is not None: mock_cuda.run_streams()
setattr(libc.dll, "mockgpu_progress", mockgpu_progress)

def kick_gpus(body:UOp, loop:UOp, cond:UOp) -> UOp|None: # each iteration of a spin loop runs the gpus
  kick = UOp.native("mockgpu_progress").call(UOp.const(0, dtypes.uint64).after(body))
  return None if kick in cond.src else body.backedge(loop, cond.after(kick))
Compiled.pm_lower["CPU"] += PatternMatcher([(UPat(Ops.BACKEDGE, src=(UPat(name="body"), UPat(name="loop"), UPat(name="cond"))), kick_gpus)])

# this links AMD emulator's kernel back to the original kernel
QUEUE_AMD = "extra.rtnext.queue_amd" if getenv("RTNEXT") else "tinygrad.runtime.support.queue_amd"
if getenv("RTNEXT"): sys.modules["tinygrad.runtime.support.queue_amd"] = importlib.import_module(QUEUE_AMD) # tests take its events from ops_amd
def emit_kernel_info(ctx, call:UOp, prg:UOp) -> list[sint]:
  queue_amd = importlib.import_module(QUEUE_AMD)
  from tinygrad.viz.serve import get_elf_section
  name = prg.src[0].arg.name.encode() + b"\x00"
  text = get_elf_section(prg.src[3].arg, ".text").header
  text_size = text.sh_addr + text.sh_size - queue_amd._amd_program_image(ctx.devs[0], prg.src[3].arg)[0].entry_point_offset
  nop = queue_amd.pkt3(queue_amd.pm4.PACKET3_NOP, *memoryview(name.ljust(round_up(len(name), 4), b"\x00")).cast("I"), text_size)
  return nop + queue_amd.mec_exec(ctx, call, prg)
def mock_amd_compute_submit(s:UOp, q:UOp) -> UOp:
  queue_amd = importlib.import_module(QUEUE_AMD)
  pm_mock_pm4 = PatternMatcher([(UPat(Ops.CALL, src=(UPat(Ops.PROGRAM, name="prg"),), name="call", allow_any_len=True), emit_kernel_info)])
  mock_renderer = type("MockMECRenderer", (queue_amd.MECRenderer,), {"isel_matcher": pm_mock_pm4 + queue_amd.MECRenderer.isel_matcher})
  return queue_amd.amd_compute_submit(s, q, mock_renderer)
if "AMD" in mocked:
  Compiled.pm_encode = PatternMatcher([(UPat.sink(arg=KernelInfo("amd_compute_submit")).call(UPat(name="q")).after(allow_any_len=True, name="s"),
                                        mock_amd_compute_submit)]) + Compiled.pm_encode

original_memoryview = builtins.memoryview
class TrackedMemoryView:
  def __init__(self, data, rcb, wcb):
    self.mv = original_memoryview(data)
    self.rcb, self.wcb = rcb, wcb

  def __getitem__(self, index):
    self.rcb(self.mv, index)
    return self.mv[index]

  def __setitem__(self, index, value):
    self.mv[index] = value
    self.wcb(self.mv, index)

  def cast(self, new_type, **kwargs):
    self.mv = self.mv.cast('B').cast(new_type, **kwargs)
    return self

  def __buffer__(self, flags): return self.mv.__buffer__(flags)
  @property
  def nbytes(self): return self.mv.nbytes
  def __len__(self): return len(self.mv)
  def __repr__(self): return repr(self.mv)

def _memoryview(cls, mem):
  if isinstance(mem, int) or isinstance(mem, ctypes.Array):
    addr = ctypes.addressof(mem) if isinstance(mem, ctypes.Array) else mem
    for d in drivers:
      for st,en,rcb,wcb in d.tracked_addresses:
        if st <= addr < en: return TrackedMemoryView(mem, rcb, wcb)
  return original_memoryview(mem)
class _MockMemoryviewMeta(type):
  def __instancecheck__(cls, instance): return isinstance(instance, (original_memoryview, TrackedMemoryView))
builtins.memoryview = _MockMemoryviewMeta("memoryview", (), {'__new__': _memoryview}) # type: ignore

def _open(path, flags):
  for d in drivers:
    for x in d.tracked_files:
      if path == x.path:
        virtfd = d.open(path, flags, 0o777, x)
        tracked_fds[virtfd.fd] = virtfd
        return virtfd.fd
  return os.open(path, flags, 0o777) if os.path.exists(path) else None

class MockFileIOInterface(FileIOInterface):
  def __init__(self, path:str="", flags:int=os.O_RDONLY, fd:int|None=None):
    self.path = path
    self.fd = fd or _open(path, flags)

  def __del__(self):
    if self.fd in tracked_fds:
      tracked_fds[self.fd].close(self.fd)
      tracked_fds.pop(self.fd)
    elif self.fd is not None: os.close(self.fd)

  def ioctl(self, request, arg):
    if self.fd in tracked_fds:
      return tracked_fds[self.fd].ioctl(self.fd, request, ctypes.addressof(arg))
    return fcntl.ioctl(self.fd, request, arg)

  def mmap(self, start, sz, prot, flags, offset):
    if self.fd in tracked_fds:
      return tracked_fds[self.fd].mmap(start, sz, prot, flags, self.fd, offset)
    return libc.mmap(start, sz, prot, flags, self.fd, offset)

  def read(self, size=None, binary=False, offset=None):
    if self.fd in tracked_fds:
      if offset is not None: tracked_fds[self.fd].seek(offset)
      return tracked_fds[self.fd].read_contents(size)
    if binary: raise NotImplementedError()
    with open(self.fd, "rb" if binary else "r", closefd=False) as file:
      if file.tell() >= os.fstat(self.fd).st_size: file.seek(0)
      return file.read(size)

  def listdir(self):
    if self.fd in tracked_fds:
      return tracked_fds[self.fd].list_contents()
    return os.listdir(self.path)

  def write(self, content, binary=False, offset=None):
    if self.fd in tracked_fds:
      if offset is not None: tracked_fds[self.fd].seek(offset)
      return tracked_fds[self.fd].write_contents(content)
    raise NotImplementedError()
  def seek(self, offset):
    if self.fd in tracked_fds:
      tracked_fds[self.fd].seek(offset)
    else:
      os.lseek(self.fd, offset, os.SEEK_CUR)
  @staticmethod
  def anon_mmap(start, sz, prot, flags, offset):
    return FileIOInterface._mmap(start, sz, prot, flags & ~0x4a000, -1, offset)  # strip MAP_LOCKED|MAP_POPULATE|MAP_HUGETLB
  @staticmethod
  def exists(path): return _open(path, os.O_RDONLY) is not None
  @staticmethod
  def readlink(path): raise NotImplementedError()
  @staticmethod
  def eventfd(initval, flags=None): NotImplementedError()
