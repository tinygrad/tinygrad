# WIP: minimal Intel Arc Pro B70 runtime over Chestnut ASM2464 USB.
# This is a bring-your-own-zebin proof of concept, not yet wired into ops_intel.
# b70.py - minimal runtime for the Intel Arc Pro B70 behind the chestnut ASM2464 USB dock (no Intel driver, no GuC).
# Assumes PCIe topology + BARs are set up (enum.py, switch_buses.py, bars.py): BAR0 @ 32 GB, BAR2 (VRAM) @ 64 GB.
# Bring-up facts: XE2_BRINGUP_NOTES.md (BMG walks a 5-level PPGTT; execlist submit on CCS0 works without GuC).
import struct, time
from tinygrad.runtime.support.usb import CustomASM24Controller
from tinygrad.runtime.support.intel_b70_bringup import open_usb3

BAR0, BAR2 = 32 << 30, 64 << 30
VRAM_SIZE = 32 << 30
VRAM_USABLE = VRAM_SIZE - (8 << 20)  # top 8 MiB of BAR2 is hardware-reserved
CCS0 = 0x1A000
GSM = 8 << 20  # GGTT PTEs at BAR0 + 8 MB
PAGE = 4096


def XE2_PAT(np_, comp, clos, l3, l4, coh):
  return (np_ << 10) | (comp << 9) | (clos << 6) | (l3 << 4) | (l4 << 2) | coh


PAT_TABLE = {
  0: (0, 0, 0, 0, 3, 0),
  1: (0, 0, 0, 0, 3, 2),
  2: (0, 0, 0, 0, 3, 3),
  3: (0, 0, 0, 3, 3, 0),
  4: (0, 0, 0, 3, 0, 2),
  5: (0, 0, 0, 3, 3, 2),
  6: (1, 0, 0, 1, 3, 0),
  7: (0, 0, 0, 3, 0, 3),
  8: (0, 0, 0, 3, 0, 0),
  9: (0, 1, 0, 0, 3, 0),
  10: (0, 1, 0, 3, 0, 0),
  11: (1, 1, 0, 1, 3, 0),
  12: (0, 1, 0, 3, 3, 0),
  13: (0, 0, 0, 0, 0, 0),
  14: (0, 1, 0, 0, 0, 0),
  15: (1, 1, 0, 1, 1, 0),
  20: (0, 0, 1, 0, 3, 0),
  21: (0, 1, 1, 0, 3, 0),
  22: (0, 0, 1, 0, 3, 2),
  23: (0, 0, 1, 0, 3, 3),
  24: (0, 0, 2, 0, 3, 0),
  25: (0, 1, 2, 0, 3, 0),
  26: (0, 0, 2, 0, 3, 2),
  27: (0, 0, 2, 0, 3, 3),
  28: (0, 0, 3, 0, 3, 0),
  29: (0, 1, 3, 0, 3, 0),
  30: (0, 0, 3, 0, 3, 2),
  31: (0, 0, 3, 0, 3, 3),
}
MOCS_TABLE = {0: 0x00C, 1: 0x10C, 2: 0x130, 3: 0x13C, 4: 0x100}


class B70:
  def __init__(self):
    self.u = CustomASM24Controller(open_usb3())
    self.vram_next = 1 << 30  # simple bump allocator in VRAM (first GB left alone)
    self.ggtt_next = 16 << 20  # GGTT allocations from 16 MB (WOPCM below 4 MB, keep clear)
    self.ctx_id = 0

  # *** raw access ***
  def rd(self, off):
    return struct.unpack("<I", bytes(self.u.pcie_mem_read(BAR0 + off, 4)))[0]

  def wr(self, off, v):
    self.u.pcie_mem_write(BAR0 + off, struct.pack("<I", v & 0xFFFFFFFF))

  def vwrite(self, addr, data):
    data = bytes(data) + bytes((-len(data)) % 4)
    self.u.pcie_mem_write(BAR2 + addr, data)

  def vread(self, addr, n):
    return bytes(self.u.pcie_mem_read(BAR2 + addr, (n + 3) & ~3))[:n]

  # *** GT bring-up ***
  def forcewake(self):
    for req, ack in ((0xA188, 0xDFC), (0xA278, 0xD84)):
      self.wr(req, 0x00010001)
      t = time.time()
      while not self.rd(ack) & 1:
        if time.time() - t > 2:
          raise RuntimeError(f"forcewake ack {ack:#x} timeout")

  def gt_reset(self):
    self.wr(0x941C, 1)
    t = time.time()  # GDRST = GRDOM_FULL, hardware clears it when done
    while self.rd(0x941C) & 1:
      if time.time() - t > 5:
        raise RuntimeError("GDRST GRDOM_FULL did not clear")
    return time.time() - t

  def gt_init(self):
    self.forcewake()
    t = time.time()
    while self.rd(0xFD0) & 1 != 1:  # STEER_SEMAPHORE (multicast writes below)
      if time.time() - t > 1:
        raise RuntimeError("steer semaphore")
    for i in range(32):
      self.wr(0x4800 + 4 * i if i < 8 else 0x4848 + 4 * (i - 8), XE2_PAT(*PAT_TABLE[i]) if i in PAT_TABLE else 0)
    self.wr(0x47FC, XE2_PAT(0, 0, 0, 0, 3, 3))
    self.wr(0x4820, XE2_PAT(0, 0, 0, 0, 3, 0))
    for i in range(16):
      self.wr(0x4000 + 4 * i, MOCS_TABLE.get(i, MOCS_TABLE[4]))
    self.wr(0xFD0, 1)
    self.wr(0x14800, 0x00010001)
    self.wr(0x14804, 0x0FFF0000)  # RCU_MODE CCS enable, CCS_MODE all -> ccs0
    self.wr(CCS0 + 0xC4, (0x3F3E << 16) | 0x610)
    self.wr(CCS0 + 0x98, 0xFFFFFFFF)
    self.wr(CCS0 + 0x29C, 0x00080008)
    self.wr(CCS0 + 0xD4, 0xC080C080)
    ok = (self.rd(0x14800) & 1) and self.rd(0x4808) == 0xF and self.rd(CCS0 + 0xC4) & 0x3F3E == 0x610
    if not ok:
      raise RuntimeError("GT init read-back failed")

  def topology(self):
    """Fused GT config (xe_gt_topology.c): DSS = geometry | compute fuse masks, EU mask per DSS (Xe2: one bit = one SIMD16
    EU), 8 hardware threads per EU. 'threads' is the CFE_STATE MaximumNumberofThreads bound for the whole GT."""
    dss = 0
    for i, r in enumerate((0x913C, 0x9150, 0x9154)):
      dss |= self.rd(r) << (32 * i)
    for i, r in enumerate((0x9144, 0x9148, 0x914C)):
      dss |= self.rd(r) << (32 * i)
    eu = self.rd(0x9134) & 0xFFFF
    n_dss, n_eu = bin(dss).count("1"), bin(eu).count("1")
    return dict(dss_mask=dss, eu_mask=eu, dss=n_dss, eus_per_dss=n_eu, threads=n_dss * n_eu * 8)

  # *** memory ***
  def valloc(self, size, align=PAGE):
    a = (self.vram_next + align - 1) & ~(align - 1)
    if a + size > VRAM_USABLE:
      raise MemoryError(f"VRAM exhausted: {a + size:#x} > {VRAM_USABLE:#x}")
    self.vram_next = a + size
    return a

  def ggtt_map(self, vram, size, pat=3):
    ga = self.ggtt_next
    npg = (size + PAGE - 1) // PAGE
    self.ggtt_next += npg * PAGE
    ptes = b"".join(struct.pack("<Q", (vram + i * PAGE) | 1 | 2 | ((pat & 1) << 52) | ((pat >> 1 & 1) << 53)) for i in range(npg))
    self.u.pcie_mem_write(BAR0 + GSM + (ga >> 12) * 8, ptes)
    self.rd(0x1901F8)
    self.wr(0xCF80, 1 << 6)
    self.wr(0xCF7C, 1)  # GGTT TLB invalidate
    return ga


class VM:
  """5-level PPGTT (BMG), page tables in VRAM, 4 KB pages, PAT index 3 (UC)."""

  UC = (1 << 3) | (1 << 4)

  def __init__(self, dev):
    self.dev, self.tables = dev, {}
    self.root = self._table(4, 0)

  def _table(self, level, key):
    a = self.dev.valloc(PAGE)
    self.dev.vwrite(a, bytes(PAGE))
    self.tables[(level, key)] = a
    return a

  def map(self, va, vram, size, sysmem=False):
    leaves = {}  # leaf table -> {index: pte}; written as contiguous runs
    for i in range(0, size, PAGE):
      v, parent = va + i, self.root
      for level in (4, 3, 2, 1):
        idx = (v >> (12 + 9 * level)) & 511
        key = v >> (12 + 9 * level)
        if (level - 1, key) not in self.tables:
          child = self._table(level - 1, key)
          self.dev.vwrite(parent + idx * 8, struct.pack("<Q", child | 1 | 2 | self.UC))
        parent = self.tables[(level - 1, key)]
      leaves.setdefault(parent, {})[(v >> 12) & 511] = (vram + i) | 1 | 2 | self.UC | (0 if sysmem else 1 << 11)
    for table, ents in leaves.items():
      idx, s = sorted(ents), 0
      for j in range(1, len(idx) + 1):
        if j == len(idx) or idx[j] != idx[j - 1] + 1:
          self.dev.vwrite(table + idx[s] * 8, struct.pack(f"<{j - s}Q", *(ents[k] for k in idx[s:j])))
          s = j

  @property
  def descriptor(self):
    return self.root | 1 | 2 | self.UC


class Context:
  """One CCS0 execlist context: 16 KB ring + PPHWSP + 8 KB register state + WA page (GGTT-mapped)."""

  def __init__(self, dev, vm):
    self.dev, self.vm = dev, vm
    self.vram = dev.valloc(0x8000)
    self.hwsp = dev.valloc(PAGE)
    self.fence = dev.valloc(PAGE)
    dev.vwrite(self.vram, bytes(0x8000))
    dev.vwrite(self.hwsp, bytes(PAGE))
    dev.vwrite(self.fence, bytes(PAGE))
    self.ggtt = dev.ggtt_map(self.vram, 0x8000)
    self.hwsp_g = dev.ggtt_map(self.hwsp, PAGE)
    self.fence_g = dev.ggtt_map(self.fence, PAGE)
    self.seq = 0

  def submit(self, batch_va, timeout=5.0):
    dev = self.dev
    self.seq += 1
    dev.ctx_id += 1
    ring = [0x04000001, 0x18800101, batch_va & 0xFFFFFFFF, batch_va >> 32, 0x00000000, 0x10400002, self.fence_g, 0, self.seq, 0x00000000, 0x00000000]
    regs = [0] * 256

    def lri(at, count, offsets):
      regs[at] = 0x11000000 | (1 << 19) | (1 << 12) | (2 * count - 1)
      for k, o in enumerate(offsets):
        regs[at + 1 + 2 * k] = CCS0 + o

    lri(0x01, 15, [0x244, 0x34, 0x30, 0x38, 0x3C, 0x168, 0x140, 0x110, 0x1C0, 0x1C4, 0x1C8, 0x180, 0x2B4, 0x120, 0x124])
    lri(0x21, 9, [0x3A8, 0x3AC, 0x108, 0x284, 0x280, 0x27C, 0x278, 0x274, 0x270])
    regs[0x34] = 0x05000001
    root = self.vm.descriptor
    regs[0x03], regs[0x05], regs[0x07], regs[0x09], regs[0x0B] = 0x00090009, 0, len(ring) * 4, self.ggtt, 0x3001
    regs[0x2F], regs[0x31], regs[0x33] = 1, root >> 32, root & 0xFFFFFFFF
    dev.vwrite(self.vram + 0x5000, struct.pack("<256I", *regs))
    dev.vwrite(self.vram, struct.pack(f"<{len(ring)}I", *ring))
    dev.vwrite(self.vram + 0x7000, struct.pack("<I", 0x05000000))
    dev.wr(CCS0 + 0x80, self.hwsp_g)
    dev.rd(CCS0 + 0x80)
    desc = (self.ggtt + 0x4000) | 1 | (3 << 3) | (1 << 8) | (dev.ctx_id << 39)
    dev.wr(CCS0 + 0x510, desc & 0xFFFFFFFF)
    dev.wr(CCS0 + 0x514, desc >> 32)
    dev.wr(CCS0 + 0x550, 1)
    t = time.time()
    while struct.unpack("<I", dev.vread(self.fence, 4))[0] != self.seq:
      if time.time() - t > timeout:
        raise RuntimeError(
          f"submit timeout: HEAD {dev.rd(CCS0 + 0x34):#x} TAIL {dev.rd(CCS0 + 0x30):#x} IPEHR {dev.rd(CCS0 + 0x68):#x} EIR {dev.rd(CCS0 + 0xB0):#x}"
        )
    return time.time() - t


class Buffer:
  def __init__(self, va, vram, size):
    self.va, self.vram, self.size = va, vram, size


class Runtime:
  """Device + 5-level VM + one CCS0 context; VA bump allocators (low < 4 GB for indirect payloads, high for the rest);
  loads zebin kernels and launches them with batches packed from Mesa genxml (zebin.Kernel.batch)."""

  LOW, HIGH = 0x8000_0000, 0x10_0000_0000

  def __init__(self, dev=None, reset=True):
    self.dev = dev or B70()
    if reset:
      self.dev.gt_reset()
      self.dev.gt_init()
    self.topo = self.dev.topology()
    self.max_threads = self.topo["threads"]
    if not 0 < self.max_threads < 1 << 16:
      raise RuntimeError(f"implausible GT topology {self.topo}")
    self.vm = VM(self.dev)
    self.ctx = Context(self.dev, self.vm)
    self.va = {True: self.LOW, False: self.HIGH}
    self.bb, self.ind = self.alloc(PAGE), self.alloc(PAGE, low=True)

  def alloc(self, size, low=False):
    size = (size + PAGE - 1) & ~(PAGE - 1)
    va = self.va[low]
    self.va[low] += size
    if low and self.va[low] > 1 << 32:
      raise MemoryError("low VA window (< 4 GB) exhausted")
    b = Buffer(va, self.dev.valloc(size), size)
    self.vm.map(b.va, b.vram, size)
    return b

  def write(self, buf, data, off=0):
    self.dev.vwrite(buf.vram + off, data)

  def read(self, buf, n, off=0):
    return self.dev.vread(buf.vram + off, n)

  def load(self, path, name):
    from tinygrad.runtime.support.intel_b70_zebin import Kernel

    k = Kernel(path, name)
    k.code = self.alloc(len(k.isa) + 64)
    self.write(k.code, k.isa + bytes(64))
    return k

  def launch(self, k, groups, local, args, timeout=5.0):
    """Run kernel k over groups (x, y, z) of local (x, y, z) items; args: pointer VAs / scalars / bytes. Returns fence time."""
    ct = k.cross_thread(groups, local, args)
    batch, ind = k.batch(k.code.va, groups, local, ct, self.ind.va, self.max_threads)
    if ind:
      self.write(self.ind, ind)
    self.write(self.bb, struct.pack(f"<{len(batch)}I", *batch))
    return self.ctx.submit(self.bb.va, timeout)


def zebin_text(path, name):
  """Extract .text.<name> machine code bytes from an ocloc zebin ELF."""
  import struct

  with open(path, "rb") as f:
    elf = f.read()
  shoff = struct.unpack_from("<Q", elf, 0x28)[0]
  shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3A)
  secs = [struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize) for i in range(shnum)]
  st = secs[shstrndx]

  def nm(s):
    return elf[st[4] + s[0] : elf.index(0, st[4] + s[0])].decode()

  sec = next(x for x in secs if nm(x) == f".text.{name}")
  return elf[sec[4] : sec[4] + sec[5]]
