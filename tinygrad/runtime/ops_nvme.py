from __future__ import annotations
import functools, os, glob, pathlib, struct
from typing import cast
from tinygrad.device import Allocator, Buffer, BufferSpec, BufferStorage, Compiled, Device
from tinygrad.dtype import AddrSpace as DTypeAddrSpace, dtypes
from tinygrad.helpers import ceildiv, round_up, to_tuple, flatten, wait_cond
from tinygrad.runtime.autogen import nvme, pci
from tinygrad.codegen.hcq2 import to_name, unwrap_view
from tinygrad.runtime.support.memory import AddrSpace, MemoryManager, MMIOInterface
from tinygrad.runtime.support.system import PCIDevice, PCIIfaceBase, System, filter_visible_devices
from tinygrad.uop.ops import KernelInfo, Ops, PatternMatcher, UOp, UPat

NVME_IDS = (0x15b7, ((0xffff, (0x5030, 0x5050)),), 0x01) # vendor, (mask, device ids), base class
SQE, CQE, ENTRIES = 1 << nvme.NVME_NVM_IOSQES, 1 << nvme.NVME_NVM_IOCQES, 0x1000 >> nvme.NVME_NVM_IOSQES # a queue is one page, no iommu needed

class NVMEQueue:
  def __init__(self, dev:NVMEDev, qid:int):
    self.dev, self.qid, self.tail, self.phase = dev, qid, 0, 1
    (self.sq, (self.sq_addr,)), (self.cq, (self.cq_addr,)) = dev.pci_dev.alloc_sysmem(0x1000), dev.pci_dev.alloc_sysmem(0x1000)
    self.sq_db, self.cq_db = nvme.NVME_REG_DBS + 2 * qid * dev.db_stride, nvme.NVME_REG_DBS + (2 * qid + 1) * dev.db_stride

  def submit(self, opcode:int, nsid:int=0, prp1:int=0, cdw10:int=0, cdw11:int=0):
    slot, self.tail = self.tail, (self.tail + 1) % ENTRIES
    self.sq[slot * SQE:(slot + 1) * SQE] = struct.pack("<IIQQQQII16x", opcode | slot << 16, nsid, 0, 0, prp1, 0, cdw10, cdw11)
    System.memory_barrier()
    self.dev.regs[self.sq_db // 4] = self.tail
    wait_cond(lambda: self.cq.view(slot * CQE + 12, 4, fmt='I')[0] >> 16 & 1, value=self.phase, msg=f"nvme queue {self.qid}")
    if (dw3:=self.cq.view(slot * CQE + 12, 4, fmt='I')[0]) >> 17:
      raise RuntimeError(f"nvme {self.dev.pci_dev.pcibus}: queue {self.qid} command {opcode:#x} failed, status {dw3 >> 17:#x}")
    self.phase ^= int(self.tail == 0)
    self.dev.regs[self.cq_db // 4] = self.tail

class NVMEDev:
  def __init__(self, pci_dev:PCIDevice):
    self.pci_dev = pci_dev
    pci_dev.write_config(pci.PCI_COMMAND, pci_dev.read_config(pci.PCI_COMMAND, 2) | pci.PCI_COMMAND_MEMORY | pci.PCI_COMMAND_MASTER, 2)
    self.regs = pci_dev.map_bar(0, fmt='I')
    cap = self.regs[nvme.NVME_REG_CAP // 4] | self.regs[nvme.NVME_REG_CAP // 4 + 1] << 32
    self.db_stride, timeout_ms = 4 << (cap >> 32 & 0xf), (cap >> 24 & 0xff) * 500

    self.regs[nvme.NVME_REG_CC // 4] = 0
    wait_cond(lambda: self.regs[nvme.NVME_REG_CSTS // 4] & nvme.NVME_CSTS_RDY, value=0, timeout_ms=timeout_ms, msg="nvme disable")
    self.admin_q = NVMEQueue(self, 0)
    self.regs[nvme.NVME_REG_AQA // 4] = (ENTRIES - 1) << 16 | (ENTRIES - 1)
    for reg, addr in ((nvme.NVME_REG_ASQ, self.admin_q.sq_addr), (nvme.NVME_REG_ACQ, self.admin_q.cq_addr)):
      self.regs[reg // 4], self.regs[reg // 4 + 1] = addr & 0xffffffff, addr >> 32
    self.regs[nvme.NVME_REG_CC // 4] = nvme.NVME_CC_IOCQES | nvme.NVME_CC_IOSQES | nvme.NVME_CC_CSS_NVM | nvme.NVME_CC_ENABLE
    wait_cond(lambda: self.regs[nvme.NVME_REG_CSTS // 4] & nvme.NVME_CSTS_RDY, value=1, timeout_ms=timeout_ms, msg="nvme enable")

    ident, (ident_addr,) = pci_dev.alloc_sysmem(0x1000)
    self.admin_q.submit(nvme.nvme_admin_identify, 0, ident_addr, 1)
    self.max_xfer = 0x1000 << min(ident[77] or 8, 8) # at most prp1 and a 256 entry list
    self.admin_q.submit(nvme.nvme_admin_identify, 1, ident_addr, 0)
    self.lba_shift = ident[128 + 4 * (ident[26] & 0xf) + 2]
    self.size = struct.unpack_from("<Q", bytes(ident[0:8]))[0] << self.lba_shift
    self.admin_q.submit(nvme.nvme_admin_set_features, 0, 0, nvme.NVME_FEAT_NUM_QUEUES, 0xfffe << 16 | 0xfffe)
    self.queues:list[NVMEQueue] = []

  def new_queue(self) -> NVMEQueue:
    self.queues.append(q:=NVMEQueue(self, len(self.queues) + 1))
    self.admin_q.submit(nvme.nvme_admin_create_cq, 0, q.cq_addr, (ENTRIES - 1) << 16 | q.qid, 1)
    self.admin_q.submit(nvme.nvme_admin_create_sq, 0, q.sq_addr, (ENTRIES - 1) << 16 | q.qid, q.qid << 16 | 1)
    return q

def prp_table(dev:NVMEDev, pages:list[int]) -> tuple[MMIOInterface, list[int]]:
  lists, list_addrs = dev.pci_dev.alloc_sysmem(ceildiv(len(pages) + 1, 256) * 0x1000)
  for j in range(len(list_addrs)):
    chunk = pages[256 * j:256 * j + 512] # list pages overlap, so a prp list never crosses a page and needs no chaining
    lists[j * 0x1000:j * 0x1000 + 8 * len(chunk)] = struct.pack(f"<{len(chunk)}Q", *chunk)
  table, table_addrs = dev.pci_dev.alloc_sysmem(round_up(16 * len(pages), 0x1000))
  # each page and a pointer to the prp list of the pages after it
  entries = flatten((page, list_addrs[(p + 1) // 256] + (p + 1) % 256 * 8) for p, page in enumerate(pages))
  table[:8 * len(entries)] = struct.pack(f"<{len(entries)}Q", *entries)
  return table, table_addrs

class PCIIface(PCIIfaceBase):
  def __init__(self, dev:NVMEDevice, index:int):
    # make sure the drive isn't mounted or used by md/lvm
    pcibus = filter_visible_devices(System.list_devices(*NVME_IDS), "NVME")[index][1]
    mounted = {line.split()[0] for line in pathlib.Path("/proc/mounts").read_text().splitlines()}
    for b in [b for b in glob.glob("/sys/class/block/*") if f"/{pcibus}/" in os.path.realpath(b)]:
      assert f"/dev/{os.path.basename(b)}" not in mounted and not os.listdir(f"{b}/holders"), f"{dev.device} ({pcibus}) is in use by the system: {b}"
    super().__init__(dev, index, *NVME_IDS[:2], vram_bar=0, va_start=MemoryManager.va_allocator.base, va_size=MemoryManager.va_allocator.size,
                     dev_impl_t=NVMEDev, base_class=NVME_IDS[2])

class NVMEAllocator(Allocator['NVMEDevice']):
  lru = False
  def __init__(self, dev:NVMEDevice):
    super().__init__(dev)
    self.prp_tables:dict[int, Buffer] = {}
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage: return BufferStorage(0)
  def _offset(self, buf:int, size:int, offset:int) -> int: return buf + offset
  def _map(self, buf:Buffer) -> BufferStorage:
    iface = getattr(Device[buf.device], "iface", None)
    if not isinstance(iface, PCIIfaceBase) or iface.peer_group != self.dev.peer_group: raise RuntimeError(f"NVME can't reach {buf.device}")
    mapping = buf.meta.mapping
    paddrs = mapping.paddrs if mapping.aspace is AddrSpace.SYS else PCIIfaceBase.p2p_paddrs(iface, mapping.paddrs)[0]
    table = self.dev.iface.buffer(*prp_table(self.dev.nvme, [p + off for p, size in paddrs for off in range(0, size, 0x1000)]))
    # Root the table until _unmap; cyclic GC can finalize a Buffer held only by cached storage's metadata.
    self.prp_tables[addr:=table.get_buf(buf.device)] = table
    return BufferStorage(addr)
  def _unmap(self, storage:BufferStorage): self.prp_tables.pop(storage.buf).deallocate()

class NVMEDevice(Compiled):
  ifaces = [PCIIface]

  def __init__(self, device:str):
    self.iface = self._select_iface(device)
    self.nvme = cast(NVMEDev, self.iface.dev_impl)
    super().__init__(device, NVMEAllocator(self), None, props={"max_xfer": self.nvme.max_xfer, "lba_shift": self.nvme.lba_shift})
    Compiled.link_bufs |= {to_name(device, f"gpu{i}", n): lambda b, i=i, n=n: self.gpu_queue(i)[n] for i in range(16)
                           for n in ("sq", "cq", "seq", "sq_db", "cq_db")}
  def synchronize(self, timeout:int|None=None): pass

  def prp_table(self, buf:Buffer) -> Buffer: return cast(NVMEAllocator, self.allocator).prp_tables[buf.get_buf(self.device)]

  @functools.cache
  def gpu_queue(self, gpu:int, qid:int=0) -> dict[str, Buffer]:
    q, (seq, seq_addrs), bar0 = self.nvme.new_queue(), self.nvme.pci_dev.alloc_sysmem(0x1000), self.iface.pci_dev.bar_info(0)[0]
    regs = self.iface.buffer(self.nvme.regs, [bar0 + o for o in range(0, self.nvme.regs.nbytes, 0x1000)], snooped=False)
    return {"sq": self.iface.buffer(q.sq, [q.sq_addr]), "cq": self.iface.buffer(q.cq, [q.cq_addr]),
            "seq": self.iface.buffer(seq.view(0, 8), seq_addrs), "sq_db": regs.view(4, q.sq_db), "cq_db": regs.view(4, q.cq_db)}

# *****************
# UOps implementation

@functools.cache
def nvme_read_ast(max_xfer:int, lba_shift:int, dev:str) -> UOp:
  # Pure-UOp NVMe read kernel: loops over waves of up to (ENTRIES - 1) commands, rings sq_db, polls CQ, rings cq_db.
  # Slot 0 (dst) is unused in the body; it anchors get_enqueue_devs -> dev and DepsTracker.
  u32, u64 = dtypes.uint32, dtypes.uint64
  sq = UOp.param(1, u64, 0x1000 // 8, dev, volatile=True)
  cq = UOp.param(2, u32, 0x1000 // 4, dev, volatile=True)
  seq = UOp.param(3, u64, 1, dev)
  sq_db = UOp.param(4, u32, 1, dev, volatile=True)
  cq_db = UOp.param(5, u32, 1, dev, volatile=True)
  prp = UOp.param(6, u64, 1 << 30, dev)
  lba0 = UOp.param(7, u64, addrspace=DTypeAddrSpace.ALU)
  nbytes = UOp.param(8, u64, addrspace=DTypeAddrSpace.ALU)
  def sys_fence(x:UOp) -> UOp: return UOp(Ops.BARRIER, src=(x,), arg="system")

  cap = (ENTRIES - 1) * max_xfer
  n_waves = ((nbytes + (cap - 1)) // cap).cast(dtypes.int32)
  w = UOp.range(n_waves, 0)
  start = seq.after(w).index(0).load()
  off_w = w.cast(u64) * cap
  rem_w = (nbytes - off_w).minimum(UOp.const(cap, u64))
  n = ((rem_w + (max_xfer - 1)) // max_xfer).cast(dtypes.int32)

  # Fill n SQEs (8 little-endian uint64 stores each, NSID=1, opcode=nvme_cmd_read)
  j = UOp.range(n, 1)
  slot = ((start + j.cast(u64)) % ENTRIES).cast(dtypes.int32)
  off = off_w + j.cast(u64) * max_xfer
  nb = (rem_w - j.cast(u64) * max_xfer).minimum(UOp.const(max_xfer, u64))
  p = ((off >> 12) * 2).cast(dtypes.int32)
  p1 = prp.index(p).load()
  p2 = (nb > 4096).where(prp.index(p + (nb > 8192).where(1, (nb > 4096).where(2, 0))).load(), UOp.const(0, u64))
  cid = ((slot.cast(u64) + 1) << 16) | nvme.nvme_cmd_read | (1 << 32)
  words = (cid, UOp.const(0, u64), UOp.const(0, u64), p1, p2, lba0 + (off >> lba_shift), (nb >> lba_shift) - 1, UOp.const(0, u64))
  writes = UOp.group(*(sq.index(slot * 8 + k).store(v) for k, v in enumerate(words))).end(j)

  # Clear last CQE DW3, fence SQEs to system memory, ring sq_db
  last_slot = ((start + n.cast(u64) - 1) % ENTRIES).cast(dtypes.int32)
  tail = ((start + n.cast(u64)) % ENTRIES).cast(u32)
  clr = cq.after(writes).index(last_slot * 4 + 3).store(UOp.const(0, u32))
  ring = sq_db.after(sys_fence(clr)).index(0).store(tail)

  # Poll last CQE DW3 until nonzero (cid is 1..64), ring cq_db, advance seq
  loop = UOp.range(UOp(Ops.NOOP).after(ring), 2, dtype=dtypes.void)
  dw3 = cq.after(loop).index(last_slot * 4 + 3).load()
  waited = dw3.backedge(loop, dw3.eq(0))
  ack = cq_db.after(sys_fence(waited)).index(0).store(tail)
  done = seq.after(sys_fence(ack)).index(0).store(start + n.cast(u64)).end(w)
  return UOp.sink(done, arg=KernelInfo(name=f"nvme_read_{max_xfer}_{lba_shift}", opts_to_apply=()))

def nvme_copy(call:UOp, dst:UOp, src:UOp) -> UOp|None:
  if not (drive:=to_tuple(src.device)[0]).startswith("NVME"): return None
  gpu = to_tuple(dst.device)[0]
  slot = f"gpu{gpu.split(':')[1] if ':' in gpu else 0}"
  max_xfer, lba_shift = (t:=Device.target_for(drive)).get("max_xfer", 128 << 10), t.get("lba_shift", 9)
  (dbase, doff), soff = unwrap_view(dst), unwrap_view(src)[1]
  assert doff % 0x1000 == 0 and (soff | src.nbytes()) % (1 << lba_shift) == 0, \
    f"{drive} reads whole blocks of {1 << lba_shift} bytes into page aligned memory, not {src.nbytes()} bytes at {soff} to {doff}"
  def mem(name:str, size:int, dtype=dtypes.uint8) -> UOp: return UOp.extern((size,), dtype, drive, to_name(slot, name))
  sq, cq = mem("sq", 0x1000 // 8, dtypes.uint64), mem("cq", 0x1000 // 4, dtypes.uint32)
  seq, sq_db, cq_db = mem("seq", 1, dtypes.uint64), mem("sq_db", 1, dtypes.uint32), mem("cq_db", 1, dtypes.uint32)
  prps = dbase.getaddr(drive) + doff // 0x1000 * 16
  lba0, nbytes = src.getaddr(drive) >> lba_shift, UOp.const(src.nbytes(), dtypes.uint64)
  k = nvme_read_ast(max_xfer, lba_shift, gpu).call(dst, sq, cq, seq, sq_db, cq_db, prps, lba0, nbytes)
  mb = UOp.native("memory_barrier").call(dst, seq)
  return UOp(Ops.LINEAR, src=(mb, k, mb))

Compiled.pm_prep = PatternMatcher([(UPat(Ops.CALL, src=(UPat(Ops.STORE), UPat(name="dst"), UPat(name="src")),
                                         name="call", allow_any_len=True), nvme_copy)]) + Compiled.pm_prep
