from __future__ import annotations
import array, ctypes, functools, glob, os, pathlib
from tinygrad.device import Allocator, Buffer, BufferSpec, BufferStorage, Compiled, Device, host_of
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import ceildiv, round_up, to_tuple, flatten, pluralize
from tinygrad.runtime.autogen import nvme
from tinygrad.codegen.hcq2 import to_name
from tinygrad.engine.realize import run_linear
from tinygrad.uop.ops import KernelInfo, Ops, PatternMatcher, UOp, UPat
from extra.rtnext.support.system import flock_acquire, pci_list, pci_open, host_paddrs, host_unmap, host_link, bus_addr, filter_visible_devices
from extra.rtnext.drivers.nvme import PCI_IDS, ENTRIES, ID_CTRL, ID_NS, State, state_for, nvme_init, nvme_create_queue

class PCIIface:
  def __init__(self, dev:NVMEDevice, dev_id:int):
    drives = filter_visible_devices(pci_list(0x15b7, PCI_IDS), "NVME")
    if dev_id >= len(drives): raise RuntimeError(f"NVME:{dev_id} does not exist ({pluralize('device', len(drives))} available)")
    self.count, (self.name, _), self.host_dev = len(drives), drives[dev_id], Device.canonicalize(f"{host_of()}:{dev_id}")

    # make sure the drive isn't mounted or used by md/lvm
    mounted = {line.split()[0] for line in pathlib.Path("/proc/mounts").read_text().splitlines()}
    for b in [b for b in glob.glob("/sys/class/block/*") if f"/{self.name}/" in os.path.realpath(b)]:
      assert f"/dev/{os.path.basename(b)}" not in mounted and not os.listdir(f"{b}/holders"), f"{self.name} is in use by the system: {b}"

    # the state of the drive and its memory: python and the programs share them
    flock_acquire(f"nvme_{self.name}.lock")
    state, mem = [Buffer(host_of(), size, initial_value=bytes(size)) for size in (ctypes.sizeof(State), 0x4000)]
    self.state = State.from_address(state.host.addr)
    self.bars = pci_open(self.name, self.state, 0)
    self.state.sq, self.state.cq, self.state.id_ctrl, self.state.id_ns = host_paddrs(mem._buf, 0x4000)
    Compiled.link_bufs |= {to_name(self.host_dev, n): b for n, b in (("nvme_state", state), ("nvme_mmio", self.bars[0]), ("nvme_mem", mem))}

    # boot
    self.run(nvme_init)
    ctrl = nvme.struct_nvme_id_ctrl.from_address(mem.host.addr + ID_CTRL)
    ns = nvme.struct_nvme_id_ns.from_address(mem.host.addr + ID_NS)
    self.max_xfer = 0x1000 << min(ctrl.mdts or 8, 8) # a read is at most prp1 and a 256 entry list
    self.lba_shift = ns.lbaf[ns.flbas & 0xf].ds
    self.size = ns.nsze << self.lba_shift

  def run(self, fn, *args):
    run_linear(host_link(fn(state_for(self.host_dev), *args)), update_stats=False)
    err, self.state.err = self.state.err, 0
    if err: raise RuntimeError(f"nvme {self.name}: {self.state.err_msg.decode()}")

  def create_queue(self, qid:int) -> dict[str, Buffer]: # a page each: sq, cq, and the commands its reader has sent
    mem = Buffer(host_of(), 0x3000, initial_value=bytes(0x3000))
    self.state.sq, self.state.cq = host_paddrs(mem._buf, 0x2000)
    self.run(nvme_create_queue, qid)
    sq_db, cq_db = [self.bars[0].view(4, nvme.NVME_REG_DBS + (2 * qid + i) * self.state.db_stride) for i in range(2)]
    return {"sq": mem.view(0x1000, 0), "cq": mem.view(0x1000, 0x1000), "seq": mem.view(8, 0x2000), "sq_db": sq_db, "cq_db": cq_db}

class NVMEAllocator(Allocator['NVMEDevice']):
  lru = False
  def __init__(self, dev:NVMEDevice):
    super().__init__(dev)
    self.prp_tables:dict[int, tuple[Buffer, int]] = {}

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage: return BufferStorage(0)

  def _map(self, buf:Buffer) -> BufferStorage: # the prp table of a gpu's buffer, where the gpu has it: its vram is on the bus
    first = bus_addr(Device[buf.device].iface.bars[0]) + buf.meta
    pages = list(range(first, first + round_up(buf.nbytes, 0x1000), 0x1000))

    # a row for each page: the page, and where the prp list of the pages after it is. then the lists
    rows = round_up(16 * len(pages), 0x1000)
    table = Buffer(host_of(), rows + ceildiv(len(pages) + 1, 256) * 0x1000, preallocate=True)
    lists = (table_pages:=host_paddrs(table._buf, table.nbytes))[rows // 0x1000:]
    for j in range(len(lists)):
      chunk = pages[256 * j:256 * j + 512] # list pages overlap, so a prp list never crosses a page and needs no chaining
      table.host.view(rows + j * 0x1000, 8 * len(chunk), fmt='Q')[:] = array.array('Q', chunk)
    entries = flatten((page, lists[(p + 1) // 256] + (p + 1) % 256 * 8) for p, page in enumerate(pages))
    table.host.view(0, 8 * len(entries), fmt='Q')[:] = array.array('Q', entries)

    # Root the table until _unmap; cyclic GC can finalize a Buffer held only by cached storage's metadata.
    self.prp_tables[addr:=table.get_buf(buf.device)] = (table, table_pages[0])
    return BufferStorage(addr)

  def _unmap(self, storage:BufferStorage):
    table, paddr = self.prp_tables.pop(storage.buf)
    host_unmap(paddr, table.nbytes)
    table.deallocate()

class NVMEDevice(Compiled):
  ifaces = [PCIIface]

  def __init__(self, device:str):
    self.iface = self.nvme = self._select_iface(device)
    super().__init__(device, NVMEAllocator(self), None, props={"max_xfer": self.nvme.max_xfer, "lba_shift": self.nvme.lba_shift})
    Compiled.link_bufs |= {to_name(device, f"gpu{i}", n): lambda b, i=i, n=n: self.gpu_queue(i)[n] for i in range(16)
                           for n in ("sq", "cq", "seq", "sq_db", "cq_db")}
  def synchronize(self, timeout:int|None=None): pass

  @functools.cache
  def gpu_queue(self, gpu:int) -> dict[str, Buffer]: return self.iface.create_queue(gpu + 1)

# *****************
# UOps implementation

@functools.cache
def nvme_read(max_xfer:int, lba_shift:int, gpu:str) -> UOp:
  sq, cq = UOp.param(1, dtypes.u64, 0x1000 // 8, gpu, volatile=True), UOp.param(2, dtypes.u32, 0x1000 // 4, gpu, volatile=True)
  seq, prps = UOp.param(3, dtypes.u64, 1, gpu), UOp.param(6, dtypes.u64, 1 << 30, gpu)
  sq_db, cq_db = (UOp.param(i, dtypes.u32, 1, gpu, volatile=True) for i in (4, 5))
  lba0, nbytes = (UOp.param(i, dtypes.u64, addrspace=AddrSpace.ALU) for i in (7, 8))

  w = UOp.range(ceildiv(nbytes, (ENTRIES - 1) * max_xfer), 0, dtype=dtypes.u64)
  start, wave_off = seq.after(w).index(0).load(), w * ((ENTRIES - 1) * max_xfer)
  n = ceildiv(nbytes - wave_off, max_xfer).minimum(ENTRIES - 1)

  j = UOp.range(n, 1, dtype=dtypes.u64)
  slot, off = (start + j) % ENTRIES, wave_off + j * max_xfer
  nb, row = (nbytes - off).minimum(max_xfer), off // 0x1000 * 2
  prp2 = prps.index((row + 2 - (nb > 0x2000).cast(dtypes.u64)).valid(nb > 0x1000)).load()
  sqe = ((slot + 1) << 16 | nvme.nvme_cmd_read | 1 << 32, 0, 0, prps.index(row).load(), prp2, lba0 + (off >> lba_shift), (nb >> lba_shift) - 1, 0)
  filled = UOp.group(*[sq.index(slot * 8 + k).store(v) for k, v in enumerate(sqe)]).end(j)

  last, tail = (start + n - 1) % ENTRIES * 4 + 3, ((start + n) % ENTRIES).cast(dtypes.u32)
  rung = sq_db.after(cq.after(filled).index(last).store(0).barrier(arg="system")).index(0).store(tail)
  dw3 = cq.after(rung, loop:=UOp.loop(2)).index(last).load()
  acked = cq_db.after(dw3.backedge(loop, dw3.eq(0)).barrier(arg="system")).index(0).store(tail)
  return seq.after(acked.barrier(arg="system")).index(0).store(start + n).end(w).sink(arg=KernelInfo(f"nvme_read_{max_xfer}", opts_to_apply=()))

def nvme_copy(dst:UOp, src:UOp) -> UOp|None:
  if not (drive:=to_tuple(src.device)[0]).startswith("NVME"): return None
  gpu = to_tuple(dst.device)[0]
  slot = f"gpu{gpu.split(':')[1] if ':' in gpu else 0}"
  max_xfer, lba_shift = (t:=Device.target_for(drive)).get("max_xfer", 128 << 10), t.get("lba_shift", 9)
  (dbase, doff), soff = dst.buffer_view, src.buffer_view[1]
  assert doff % 0x1000 == 0 and (soff | src.nbytes()) % (1 << lba_shift) == 0, \
    f"{drive} reads whole blocks of {1 << lba_shift} bytes into page aligned memory, not {src.nbytes()} bytes at {soff} to {doff}"
  def mem(name:str, size:int, dtype) -> UOp: return UOp.extern((size,), dtype, drive, to_name(slot, name))
  prps, lba0 = dbase.getaddr(drive) + doff // 0x1000 * 16, src.getaddr(drive) >> lba_shift
  return nvme_read(max_xfer, lba_shift, gpu).call(dst, mem("sq", 0x1000 // 8, dtypes.u64), mem("cq", 0x1000 // 4, dtypes.u32),
    mem("seq", 1, dtypes.u64), mem("sq_db", 1, dtypes.u32), mem("cq_db", 1, dtypes.u32), prps, lba0, UOp.const(src.nbytes(), dtypes.u64))
Compiled.pm_prep = PatternMatcher([(UPat(Ops.STORE).call(UPat(name="dst"), UPat(name="src")), nvme_copy)]) + Compiled.pm_prep
