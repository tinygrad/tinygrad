from __future__ import annotations
import ctypes, struct, tempfile, pathlib, re, functools
from dataclasses import replace
from tinygrad.helpers import unwrap, flatten, to_tuple, to_name, round_up, ceildiv, mv_address, system
from tinygrad.dtype import dtypes, DType, AddrSpace
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo, AxisType, uopfunc
from tinygrad.device import Device, Compiled, Allocator, Buffer, BufferSpec, BufferStorage, host_of, is_iface_usb
from tinygrad.codegen.hcq2 import patch, layout_args, get_call_kernel_args, get_enqueue_dev, get_time_ms, lower_call, submit_on
from tinygrad.codegen import to_program
from tinygrad.renderer import Compiler
from tinygrad.renderer.cstyle import CStyleLanguage, base_rewrite
from tinygrad.runtime.autogen import libusb, libc
from tinygrad.runtime.support import c
from tinygrad.runtime.support.memory import BumpAllocator, TLSFAllocator, MMIOInterface
from tinygrad.engine.realize import LinkCtx, resolve_extern, run_linear
from extra.rtnext.support.system import PCIState, pci_setup, host_link, host_run

Device.get_class(host_of()) # the host's rules register first: these go in front of them

# *** libusb

def check(status:int) -> int:
  if status < 0: raise RuntimeError(f"libusb error {status}: {ctypes.string_at(libusb.libusb_strerror(status)).decode()}")
  return status

# *** firmware

READ, LOAD, RUN = 0xE4C0, 0xF440, 0xF540 # request and type of a control transfer
CTRL, ARGS, FAR_SIZE = 512, 0x5E00, 0x1000 # CTRL: bytes of a control transfer

# *** 1. copies: vram <-> sram

SRAM_SIZE, HALF, GO = 0x80000, 0x40000, 0x800 # GO: in sys, the xdata 0xA000 of the 8051

MEM = {"args": (20, ARGS), "words": (12, 0xA000 + GO), "pci_state": (ctypes.sizeof(PCIState), None), "sram": (SRAM_SIZE, 0x200000),
       "sys": (0x3000, 0x820000)} # bytes and address

def usb_mem(node:str, name:str, dt:DType=dtypes.uint32) -> UOp: return UOp.extern((MEM[name][0] // dt.itemsize,), dt, node, name)

def usb_copy_kernel(dev:str, out:bool) -> UOp:
  vram, sram = UOp.param(0, dtypes.uint8, 1 << 40, dev), UOp.param(1, dtypes.uint8, SRAM_SIZE, dev)
  sys = UOp.param(2, dtypes.uint32, MEM["sys"][0] // 4, dev, volatile=True)
  size = UOp.param(3, dtypes.uint64, addrspace=AddrSpace.ALU)

  win = SRAM_SIZE if out else HALF
  n = UOp.range(ceildiv(size, win), 1, dtype=dtypes.uint64)
  lane = UOp.range(1024, 0, AxisType.LOCAL)
  first = lane.eq(0)
  nbytes, start = (size - n * win).minimum(win), n * win % SRAM_SIZE

  loop = UOp.loop(2)
  go = sys.after(n, loop).index(UOp.const(GO // 4).valid(first)).load()
  ready = go.backedge(loop, first & go.ne((n + 1).cast(dtypes.uint32))).barrier(arg="system").barrier()

  def move(dt:DType, off:UOp, dep:UOp) -> UOp:
    inside = off + dt.itemsize <= nbytes
    gpu, staged = [b.bitcast(dt).after(dep).index(((at + off) // dt.itemsize).valid(inside)) for b, at in ((vram, n * win), (sram, start))]
    return staged.store(gpu.load()) if out else gpu.store(staged.load())
  j = UOp.range(ceildiv(nbytes, 8 * 1024), 3, dtype=dtypes.uint64)
  words = move(dtypes.uint64, (j * 1024 + lane) * 8, ready).end(j)
  done = move(dtypes.uint8, nbytes // 8 * 8 + lane, words).barrier(arg="system").barrier()

  rows = [(0x200C, UOp.const(0))] * out + [(GO, UOp.const(0)), (GO + 4, n + 1)]
  for off, val in rows:
    done = sys.after(done).index(UOp.const(off // 4).valid(first)).store(val.cast(dtypes.uint32)).barrier(arg="system")
  return done.barrier().end(n, lane).sink(arg=KernelInfo("usb_copyout" if out else "usb_copyin", opts_to_apply=()))

def usb_copy(call:UOp, dst:UOp, src:UOp) -> UOp|None:
  if not is_iface_usb(dev:=unwrap(get_enqueue_dev(call))): return None
  if dst.device == src.device:
    to, frm = [UOp.param(i, dtypes.uint8, dst.nbytes(), dev) for i in range(2)]
    i = UOp.range(dst.nbytes(), 0, AxisType.WEAK)
    return call.replace(src=(to.index(i).store(frm.index(i).load()).end(i).sink(arg=KernelInfo()), dst, src))

  out, node, nbytes = Device.canonicalize(to_tuple(src.device)[0]) == dev, host_of(dev), UOp.const(dst.nbytes(), dtypes.uint64)
  vram, host = (src, dst) if out else (dst, src)
  submit = submit_on(usb_accept(node).call(usb_host(node, "usb_link"), host.getaddr(host_of()), nbytes, UOp.const(out)), node, "COPY:0")
  sram, sys = usb_mem(node, "sram", dtypes.uint8), usb_mem(node, "sys")
  return usb_copy_kernel(dev, out).call(vram.bitcast(dtypes.uint8), sram, sys, nbytes, submit)
Compiled.pm_prep = PatternMatcher([(UPat(Ops.STORE).call(UPat(name="dst"), UPat(name="src"), name="call"), usb_copy)]) + Compiled.pm_prep

# *** usb lib

XDATA = UOp.param(0, dtypes.uint8, 0x10000, volatile=True).replace(op=Ops.REFPARAM, src=(UOp.const(0x10000), UOp.const(0, dtypes.uint64)))

def xdata_set(s:UOp, *rows:tuple[int, UOp|int]) -> UOp:
  for reg, val in rows: s = s.after(XDATA.after(s).index(reg).store(UOp.const(val, dtypes.uint8)))
  return s

@uopfunc
def sram_arm(sectors:UOp, slots:UOp, start:UOp) -> UOp: # for a bulk transfer
  rows:list[tuple[int, UOp|int]] = [(0xC42A, 0), (0xC422, 2), (0xC423, 0), (0xC414, start | 0x80), (0xC415, start + slots),
                                    (0xC426, (sectors >> 8) & 0x7f), (0xC427, sectors), (0xC412, 3 - (sectors >> 15)), (0xC429, start)]
  return UOp.cond(sectors.ne(0), lambda s: xdata_set(s, *rows), sectors).sink()

@uopfunc
def timer_ms(ms:UOp) -> UOp: # timer 0 runs a ms at a time, a poll counts the one that ran ou
  def clock(s:UOp) -> UOp: return XDATA.bitcast(dtypes.uint32).after(s).index((0xA000 + GO + 8) // 4)
  def tick(s:UOp) -> UOp:
    s = xdata_set(s, (0xCC11, 4), (0xCC11, 2), (0xCC10, XDATA.after(s).index(0xCC10).load() & 0xf8 | 4), (0xCC12, 0), (0xCC13, 2), (0xCC11, 1))
    return s.after(clock(s).store(clock(s).load() + 1))
  s = UOp.cond((XDATA.after(ms).index(0xCC11).load() & 3).ne(1), tick, ms)
  return ms.index(0).store(clock(s).load().cast(dtypes.uint64)).sink()

@uopfunc
def timer_sleep(ms:UOp) -> UOp:
  loop = UOp.loop(next(UOp.unique_num), start:=get_time_ms(ms))
  return (now:=get_time_ms(loop)).backedge(loop, now - start < ms.cast(dtypes.uint64)).sink()

@uopfunc
def near_copy(dst:UOp, src:UOp, n:UOp) -> UOp:
  i = UOp.range(n.cast(dtypes.uint16), next(UOp.unique_num), dtype=dtypes.uint16)
  return dst.bitcast(dtypes.uint8).index(i).store(src.bitcast(dtypes.uint8).index(i).load()).end(i).sink()

@uopfunc
def tlp_move(dst:UOp, src:UOp, n:UOp) -> UOp: # of whole dwords, 256 bytes at a time
  off = 256 * (i:=UOp.range(ceildiv(n, 256), next(UOp.unique_num), dtype=dtypes.uint32))
  block, size = UOp.placeholder((64,), dtypes.uint32, addrspace=AddrSpace.REG), (n - off).minimum(256).cast(dtypes.uint64)
  read = UOp.native("tlp_fetch").call(src + off.cast(dtypes.uint64), block.after(i).index(0), size)
  return UOp.native("tlp_copy").call(dst + off.cast(dtypes.uint64), block.after(read).index(0), size).end(i).sink()

@uopfunc
def tlp_request(fmt:UOp, addr:UOp, addr_hi:UOp, word:UOp, n:UOp) -> UOp: # n bytes of a dword, a read that fails is all ones
  skip, shift = addr.cast(dtypes.uint8) & 3, (addr & 3) * 8
  s = xdata_set(word, (0xB210, fmt), (0xB217, ((UOp.const(1, dtypes.uint8) << n) - 1) << skip))
  for reg, val in ((0xB218, addr & ~3), (0xB21C, addr_hi), (0xB220, word.index(0).load().cast(dtypes.uint32) << shift)):
    s = xdata_set(s, *[(reg + i, val >> (24 - 8 * i)) for i in range(4)])

  loop = UOp.loop(next(UOp.unique_num), begin:=get_time_ms(xdata_set(s, (0xB296, 7), (0xB254, 0x0F))))
  status = XDATA.after(loop).index(0xB296).load() & 3
  s = s.after(status.backedge(loop, status.eq(0) & fmt.ne(0x60) & (get_time_ms(status) - begin < 100))) # 0x60: no answer comes
  val = sum(XDATA.after(s).index(0xB220 + i).load().cast(dtypes.uint32) << (24 - 8 * i) for i in range(4))
  val = (XDATA.after(s).index(0xB296).load() & 3).eq(2).where(val, 0xffffffff)
  val = (val >> shift) & (UOp.const(0xffffffff, dtypes.uint32) >> (32 - n.cast(dtypes.uint32) * 8))
  return UOp.cond((fmt & 0x40).eq(0), lambda s: s.after(word.after(s).index(0).store(val.cast(word.dtype))), s).sink()

def tlp_access(dev:str, write:bool) -> UOp: # the program of usb_memory: below 64 KB is xdata, a read starts at a whole dword
  addr, n = [XDATA.bitcast(dtypes.uint64).index(ARGS // 8 + i).load() for i in range(2)]
  n, skip, near = n.cast(dtypes.uint16), addr.cast(dtypes.uint16) & 3, addr < 0x10000
  data, at = XDATA.index(ARGS + 16 + (0 if write else skip)), XDATA.index(addr.cast(dtypes.uint16))
  s = n.after(near_copy(at if write else data, data if write else at, near.where(n, 0)))
  if write: # whole dwords, then bytes
    whole = (near | skip.ne(0)).where(0, n & 0xfffc)
    i = whole + UOp.range(near.where(0, n - whole), next(UOp.unique_num), dtype=dtypes.uint16)
    lo, hi = (addr + i).cast(dtypes.uint32), (addr >> 32).cast(dtypes.uint32)
    s = s.after(UOp.native("tlp_copy").call(addr.after(s), data, whole.cast(dtypes.uint64)))
    s = s.after(tlp_request(UOp.const(0x60, dtypes.uint8).after(s), lo, hi, XDATA.index(ARGS + 16 + i), UOp.const(1, dtypes.uint8)).end(*i.ranges))
  else:
    s = s.after(UOp.native("tlp_fetch").call(addr.after(s) - skip, XDATA.index(ARGS + 16), near.where(0, skip + n).cast(dtypes.uint64)))
  call = UOp.sink(s, arg=KernelInfo("tlp_write" if write else "tlp_read", optimized=True)).call()
  return UOp(Ops.GETADDR, src=(to_program(unwrap(lower_call(call, dev)).without_after.body, Device.renderer_for(dev, True)),), arg=dev)

# *** 2. gpu -> 8051

def on_pcie(b:UOp) -> bool:
  if (p:=b.storage_base).device is None: return False
  if not (dev:=to_tuple(p.device)[0]).startswith("ASM24"): return is_iface_usb(dev)
  return p.max_numel() * p.dtype.itemsize >= FAR_SIZE if p.op is Ops.ALLOC else p.arg.volatile

def tlp_addr(b:UOp, idx:UOp) -> UOp:
  dev = to_tuple(b.device)[0]
  return b.getaddr(dev if dev.startswith("ASM24") else host_of(dev)) + idx.cast(dtypes.uint64) * b.dtype.itemsize

def link_extern(b:UOp) -> UOp: # its symbol is near memory, or a cell with the address of far memory
  symbol = UOp.native(f"L_{b.device.replace(':', '_')}__{b.arg.name}", dtype=dtypes.uint64, fmt=True).call(inline=True)
  return b.replace(op=Ops.REFPARAM, src=(b.src[0], symbol))

def link_address(g:UOp) -> UOp|None:
  b, offset = g.src[0].buffer_view
  if b.op is not Ops.EXTERN: return None
  return UOp.native(f"(*(__xdata unsigned long long*){{}}+{offset}ull)", dtype=dtypes.uint64, fmt=True).call(link_extern(b), inline=True)

Compiled.pm_lower["ASM24"] = PatternMatcher([
  (UPat.sink(arg=KernelInfo("do_get_time_ms")).call(UPat.var("ms")), lambda ms: timer_ms(ms)),
  (UPat(Ops.INDEX, dtypes.uint64, name="now") - UPat(Ops.INDEX, dtypes.uint64, name="start") < UPat.var("ms"), lambda now, start, ms:
   now.cast(dtypes.uint32) - start.cast(dtypes.uint32) < ms.cast(dtypes.uint32)), # 64 bits of time do not fit the stack
  (UPat.native("usleep").call(UPat.var("us")), lambda us: timer_sleep(UOp.const(ceildiv(us.without_after.val, 1000), dtypes.uint32).after(us))),
  (UPat(Ops.NATIVE, name="fn").call(UPat.var("bus"), UPat.var("word"), UPat.var("n"), UPat.var("off")), lambda fn, bus, word, n, off:
   tlp_request(bus.ne(0).cast(dtypes.uint8) + {"pread": 0x04, "pwrite": 0x44}[fn.arg.code], bus.cast(dtypes.uint32) << 24 | off.cast(dtypes.uint32),
               UOp.const(0, dtypes.uint32), word, n.cast(dtypes.uint8)) if fn.arg.code in ("pread", "pwrite") else None),
  (UPat(Ops.EXTERN, name="b"), lambda b: None if on_pcie(b) else link_extern(b)),
  (UPat(Ops.GETADDR, name="g"), link_address),
  (UPat.native("memcpy").call(UPat.var("dst").index(UPat.var("i")), UPat.var("src").index(UPat.var("j")), UPat.var("n")), lambda dst, i, src, j, n:
   tlp_move(tlp_addr(dst, i), tlp_addr(src, j), n.cast(dtypes.uint32)) if on_pcie(dst) and on_pcie(src) else None),
  (UPat.native("memcpy").call(UPat.var("dst").index(UPat.var("i")), UPat.var("src"), UPat.var("n")), lambda dst, i, src, n:
   UOp.native("tlp_copy").call(tlp_addr(dst, i), src, n) if on_pcie(dst) else near_copy(dst.index(i), src, n)),
  (UPat.var("b").index(UPat(Ops.STACK, name="idxs")).store(UPat(Ops.STACK, name="vals")), lambda b, idxs, vals:
   UOp.group(*[b.index(idx).store(val) for idx, val in zip(idxs.src, vals.src)]) if on_pcie(b) else None),
  (UPat.var("b").index(UPat.var("idx")).store(UPat.var("val")), lambda b, idx, val:
   UOp.native(f"tlp_w{b.dtype.itemsize}").call(tlp_addr(b, idx), val) if on_pcie(b) else None),
  (UPat.var("b").index(UPat.var("idx")).load(), lambda b, idx:
   UOp.native(f"tlp_r{b.dtype.itemsize}", dtype=b.dtype).call(tlp_addr(b, idx)) if on_pcie(b) else None),
])

# *** sdcc

class SDCCCompiler(Compiler):
  def compile(self, src:str) -> bytes:
    # The stack is 155 bytes, no pass may spill
    flags = "-mmcs51 --model-large --stack-auto --xstack --std-c11 --nogcse --noinvariant --noinduction -Dinline="
    with tempfile.TemporaryDirectory() as d:
      pathlib.Path(d, "p.c").write_text(src)
      system(f"sdcc {flags} -c p.c -o p.rel", cwd=d)
      return pathlib.Path(d, "p.rel").read_bytes()

class SDCCRenderer(CStyleLanguage): # an int is 16 bits
  packed_args, supports_float4, compiler, inline_prefix = True, False, SDCCCompiler("compile_mcs51"), " "
  type_map = {**CStyleLanguage.type_map, dtypes.bool: "_Bool", dtypes.i32: "long", dtypes.u32: "unsigned long",
              dtypes.i64: "long long", dtypes.u64: "unsigned long long"}
  string_rewrite = PatternMatcher([ # a pointer is 2 bytes
    (UPat(Ops.REFPARAM, src=(UPat(), UPat(Ops.LOAD, name="v")), name="x"), lambda ctx,x,v: f"(({ctx.param_type(x)})*(__xdata unsigned*)&{ctx[v]})"),
    (UPat(Ops.BINARY, name="x"), lambda ctx,x: # nothing runs the initializers of a loaded program
     f"static unsigned char {ctx[x]}[{len(x.arg)}]; for (int i = 0; i < {len(x.arg)}; i++) "
     f'{ctx[x]}[i] = "' + "".join(f"\\x{b:02x}" for b in x.arg) + '"[i];'),
    (UPat.var("x") * UPat.cvar("y").or_casted(), lambda ctx,x,y: # a shift, there is no multiplication of a long
     f"(-({ctx[x]}*{-y.val % (1 << 32)}ul))" if x.dtype in (dtypes.i32, dtypes.u32) and y.val % (1 << 32) >> 31 else None),
  ]) + base_rewrite
  def _render_dtype(self, *args, **kwargs) -> str:
    return f"__xdata {rendered}" if (rendered:=super()._render_dtype(*args, **kwargs)).endswith("*") else rendered
  def render_buffer(self, x:UOp): return f"static {super().render_buffer(x)}"
  def _render(self, uops:list[UOp]): # wide values are static: they do not fit the stack
    name, kernel, bufs = super()._render(uops)
    half = "(__xdata unsigned long*)"
    halves = rf"static \1 \2; {{ __xdata unsigned long* p = {half}\3; ({half}&\2)[0] = p[0]; ({half}&\2)[1] = p[1]; }}"
    kernel = [re.sub(r"\b((?:unsigned )?long long) (\w+) = \(\*(\(.*\))\);$", halves, line) for line in kernel]
    return name, [re.sub(r"^(\s*)(for \()?((?:unsigned )?long(?: long)?) (\w+) = ", r"\1static \3 \4; \2\4 = ", line) for line in kernel], bufs
  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None) -> str:
    symbols = {u.src[1].body.arg.code for u in uops if u.op is Ops.REFPARAM and u.src[1].op is Ops.CALL}
    externs = [f"extern __xdata unsigned char {sym}[];" for sym in sorted(symbols)]
    natives = {u.body.arg.code: u for u in uops if u.op is Ops.CALL and u.body.op is Ops.NATIVE and not u.body.arg.fmt}
    externs += [f"extern {self.render_dtype(u.dtype)} {fn}({', '.join(map(self.render_type, u.src[1:]))});" for fn, u in natives.items()]
    return super().render_kernel(function_name, kernel, bufs, uops, externs + [x for x in prefix or [] if not x.startswith("extern")])

# *** programs

def usb_symbols(dev:ASM24Device, prg:UOp) -> dict[str, int]:
  linked = [u for u in prg.toposort(enter_calls=True) if u.op is Ops.REFPARAM and u.src[1].op is Ops.CALL]
  externs = {u.src[1].body.arg.code: u.replace(op=Ops.EXTERN, src=u.src[:1]) for u in linked}
  addrs = {sym: resolve_extern(LinkCtx([]), b).getaddr(dev.device).val for sym, b in externs.items()}

  far = {sym: addrs[sym] for sym, b in externs.items() if on_pcie(b)}
  dev.cells |= {addr: Buffer(dev.device, 8, initial_value=struct.pack('<Q', addr)) for addr in far.values() if addr not in dev.cells}

  return {**dev.calls, **addrs, **{sym: dev.cells[addr]._buf for sym, addr in far.items()}}

def usb_image(dev:ASM24Device, prg:UOp) -> Buffer:
  if (obj:=prg.src[3].arg) in dev.images: return dev.images[obj]
  rel, symbols = obj.decode(), usb_symbols(dev, prg)
  sizes = {name: int(size, 16) for name, size in re.findall(r"^A (\w+) size (\w+)", rel, re.M)}
  externs = {i: symbols[name[1:]] for i, (name, kind) in enumerate(re.findall(r"^S (\S+) (Def|Ref)", rel, re.M)) if kind == "Ref"}
  if sizes["XSEG"] > 0x1C00: raise RuntimeError(f"{sizes['XSEG']} bytes of static data, {0x1C00} fit")

  code = bytearray(round_up(sizes["CSEG"] + sizes["CONST"], CTRL))
  addr = dev.code.alloc(len(code)) # it starts over when it is full: programs share blocks
  areas, bases = list(sizes), {"CSEG": addr, "CONST": addr + sizes["CSEG"], "XSEG": 0x4000, "BIT_BANK": 0x21}

  for text, area, relocs in re.findall(r"^T (.. .. .. .+)\nR 00 00 (.. ..)(.*)$", rel, re.M):
    line = bytearray.fromhex(text) # the offset in 3 bytes, then the code
    for escape, *fields in reversed(re.findall(r" (?:F(.) )?(..) (..) (.. ..)", relocs)): # from the last: a byte is 3 before it is linked
      mode, at, index = (int(field.replace(" ", ""), 16) for field in (escape + fields[0], *fields[1:]))
      end = at + (3 if mode & 0x100 else 2)
      value = int.from_bytes(line[at:end], "big") + (externs[index] if mode & 2 else bases[areas[index]])
      hi, lo = value >> 8 & 0xFF, value & 0xFF
      line[at:end] = {0: (hi, lo), 0x101: (lo,), 0x181: (hi,), 0x509: ((lo - 0x20) * 8 + (hi & 7),)}[mode & ~0x22] # word, low, high, bit
    start = bases[areas[int(area.replace(" ", ""), 16)]] - addr + int.from_bytes(line[:3], "big")
    code[start:start + len(line) - 3] = line[3:]

  entry = addr + int(re.findall(r"S _\w+ Def(\w+)", rel)[0], 16)
  image = struct.pack('<3Q', len(code), addr, entry) + code
  return dev.images.setdefault(obj, Buffer(host_of(), len(image), initial_value=image))

def link_program(g:UOp, prg:UOp) -> UOp|None:
  if not g.arg.startswith("ASM24"): return None
  return UOp.const(usb_image(Device[g.arg], prg).host.addr, dtypes.uint64)
Compiled.pm_link = PatternMatcher([(UPat(Ops.PROGRAM, name="prg").f(Ops.GETADDR, name="g"), link_program)]) + Compiled.pm_link

# *** 3. 8051 -> host

# usb_link: the image in each block of code ram. block 0 is the firmware: its word is the error
HOST = {"usb_run": 64, "usb_bulk": 64, "usb_request": CTRL + 8, "usb_stage": SRAM_SIZE, "usb_link": 0x10000 // CTRL * 8}

def usb_host(dev:str, name:str) -> UOp: return UOp.extern((HOST[name],), dtypes.uint8, host_of(), to_name(dev, name))

@uopfunc
def usb_start(link:UOp, dev:str, name:str, endpoint:int, data:UOp, n:UOp) -> UOp:
  t = libusb.struct_libusb_transfer
  def submit(link:UOp) -> UOp:
    xfer = usb_host(dev, name).after(link).cfield(t.endpoint).set(endpoint).cfield(t.buffer).set(data).cfield(t.length).set(n.cast(dtypes.uint32))
    rc = UOp.ccall(libusb.libusb_submit_transfer, xfer.index(0))
    return link.after(xfer.after(rc).cfield(t.status).store((rc < 0).where(1, 0xff).cast(dtypes.uint32)))
  return UOp.cond(link.bitcast(dtypes.uint64).index(0).load().eq(0) & n.ne(0), submit, link).sink()

@uopfunc
def usb_wait(link:UOp, dev:str) -> UOp:
  run, bulk = [(xfer:=usb_host(dev, name)).replace(arg=replace(xfer.arg, volatile=True)) for name in ("usb_run", "usb_bulk")]
  status = libusb.struct_libusb_transfer.status

  loop = UOp.loop(next(UOp.unique_num), link)
  now = UOp(Ops.BINARY, arg=bytes(16)).index(0)
  events = UOp.ccall(libusb.libusb_handle_events_timeout, UOp.const(0, dtypes.uint64), now.after(loop))
  look = UOp.range(4000, next(UOp.unique_num)) # a loop of only system calls lets the cpu clock down
  looked = UOp(Ops.NOOP).after(run.after(events, look).cfield(status).load()).end(look)

  err = run.after(looked).cfield(status).load() | bulk.after(looked).cfield(status).load() # 0xff: one is in flight
  seen = link.after(looked).bitcast(dtypes.uint64).index(0).store(err.cast(dtypes.uint64))
  return link.after(seen.backedge(loop, err.eq(0xff))).sink()

def usb_request(link:UOp, dev:str, request:int, value:UOp|int, index:UOp|int, data:UOp, n:UOp) -> UOp:
  setup = UOp.const(value, dtypes.uint64) << 16 | UOp.const(index, dtypes.uint64) << 32 | n << 48 | request
  buf = usb_host(dev, "usb_request").after(link)
  link = link.after(buf.bitcast(dtypes.uint64).index(0).store(setup), UOp.ccall(libc.memcpy, buf.index(8), data, n))
  return usb_start(link, dev, "usb_run", 0, buf.without_after.getaddr(host_of()), n + 8)

@uopfunc
def usb_memory(link:UOp, dev:str, write:bool, addr:UOp, ptr:UOp, n:UOp) -> UOp: # addr: xdata, or behind the pcie
  most = CTRL - 32 # its address and size go with it
  i = UOp.range(ceildiv(n, most), next(UOp.unique_num), dtype=dtypes.uint64)
  off = i * most
  size = (n - off).minimum(most)

  req = UOp.placeholder((CTRL // 8,), dtypes.uint64, addrspace=AddrSpace.REG).after(link, i).index(0).set(addr + off).index(1).set(size)
  if write: req = req.after(UOp.ccall(libc.memcpy, req.index(2), ptr + off, size))
  done = usb_wait(link.after(usb_run(link.after(i), dev, tlp_access(dev, write), req, size + 16)), dev)

  # What it read is in its args
  if not write:
    done = usb_wait(link.after(usb_request(link.after(done), dev, READ, (addr & 3) + ARGS + 16, 0, ptr + off, size)), dev)
    done = UOp.ccall(libc.memcpy, ptr + off, usb_host(dev, "usb_request").after(done).index(8), size)
  return UOp(Ops.NOOP).after(done).end(i).sink()

@uopfunc
def usb_run(link:UOp, dev:str, image:UOp, req:UOp, n:UOp, at:UOp|int=ARGS) -> UOp:
  head = UOp.param(0, dtypes.uint64, 3).replace(op=Ops.REFPARAM, src=(UOp.const(3), image))
  nbytes, addr, entry = [head.index(i).load() for i in range(3)]

  off = CTRL * (block:=UOp.range(nbytes // CTRL, next(UOp.unique_num), dtype=dtypes.uint64))
  owner = link.after(block).bitcast(dtypes.uint64).index((addr + off) // CTRL)
  def load(link:UOp) -> UOp:
    link = link.after(owner.store(image))
    return usb_wait(link.after(usb_request(link, dev, LOAD, addr + off, 1, image + 24 + off, UOp.const(CTRL, dtypes.uint64))), dev)
  link = link.after(UOp(Ops.NOOP).after(UOp.cond(owner.load().ne(image), load, link.after(block))).end(block))
  return usb_request(link, dev, RUN, entry, at, req.index(0), n).sink()

def usb_exec(link:UOp, image:UOp, req:UOp) -> UOp:
  dev, n, at = image.arg, UOp.const(req.max_numel(), dtypes.uint64), ARGS
  if req.max_numel() > CTRL:
    at = UOp.alloc((req.max_numel(),), dtypes.uint8, device=dev, name="usb_args").getaddr(dev)
    link, n = link.after(usb_memory(link, dev, True, at, req.getaddr(host_of()), n)), UOp.const(0, dtypes.uint64)
  return usb_wait(link.after(usb_run(link, dev, image, req, n, at)), dev)

def usb_accept(dev:str) -> UOp: # bit 15 of the sectors is a copy to the host
  args, s = usb_mem(dev, "args"), usb_mem(dev, "words")
  go, chunks, sectors, start, following = [args.index(i).load() for i in range(5)]

  s = s.index(0).set(go)
  loop = UOp.loop(next(UOp.unique_num), begin:=get_time_ms(s))
  done = s.after(loop).index(1).load()
  s = s.after(done.backedge(loop, done.ne(chunks) & (get_time_ms(done) - begin < 40000)))

  slots = ceildiv(sectors & 0x7fff, 32) # of 16 KB
  s = s.after(sram_arm(sectors.cast(dtypes.uint16).after(s), slots.cast(dtypes.uint8).after(s), start.cast(dtypes.uint8).after(s)))
  return s.index(1).set(0).index(0).set(following).sink(arg=KernelInfo("usb_accept", optimized=True))

def usb_turn(link:UOp, dev:str, accept:UOp, endpoint:int, ptr:UOp, size:UOp, chunks, sectors, go=0, start=0, following=0) -> UOp:
  req = UOp.placeholder((5,), dtypes.uint32, addrspace=AddrSpace.REG).after(link)
  req = req.after(*[req.index(i).store(UOp.const(arg, dtypes.uint32)) for i, arg in enumerate((go, chunks, sectors, start, following))])
  link = link.after(usb_run(link, dev, accept, req, UOp.const(req.nbytes(), dtypes.uint64))) # a bulk in flight holds up a run
  return usb_wait(link.after(usb_start(link, dev, "usb_bulk", endpoint, ptr, size)), dev)

@uopfunc
def usb_copyin(link:UOp, dev:str, accept:UOp, ptr:UOp, n:UOp) -> UOp: # a turn sends a half and starts the gpu on the one before
  i = UOp.range(ceildiv(n, HALF) + 2, next(UOp.unique_num), dtype=dtypes.uint64)
  sent = i - i.minimum(1)
  before, start, end = ((x * HALF).minimum(n) for x in (sent, i, i + 1))
  sectors, slot = ceildiv(end - start, 512), (i & 1) * HALF // 0x4000
  return usb_turn(link.after(i), dev, accept, 0x02, ptr + before, start - before, go=sent, chunks=sent, sectors=sectors, start=slot).end(i).sink()

@uopfunc
def usb_copyout(link:UOp, dev:str, accept:UOp, ptr:UOp, n:UOp) -> UOp: # a turn starts the gpu on a window and takes it
  i = UOp.range(ceildiv(n, SRAM_SIZE) + 1, next(UOp.unique_num), dtype=dtypes.uint64)
  start, end = ((x * SRAM_SIZE).minimum(n) for x in (i, i + 1))
  sectors, stage = ceildiv(end - start, 512), usb_host(dev, "usb_stage").getaddr(host_of())
  turn = usb_turn(link.after(i), dev, accept, 0x81, stage, sectors * 512, chunks=i, sectors=sectors.ne(0).where(sectors | 0x8000, 0), following=i + 1)
  return UOp(Ops.NOOP).after(UOp.ccall(libc.memcpy, ptr + start, stage.after(turn), end - start)).end(i).sink()

def usb_take_copies(call:UOp) -> UOp|None: # the last arg of a copy kernel is for this machine
  lines = flatten(u.src for u in call.body.toposort(enter_calls=True) if u.op is Ops.SINK)
  copies = [c.src[-1] for c in lines if c.op is Ops.CALL and c.body.op is Ops.PROGRAM and c.src[-1].op is Ops.CALL]
  return call.replace(src=(call.body, *copies)) if copies else None

def usb_submit(call:UOp, q:UOp) -> UOp:
  rows = layout_args(get_call_kernel_args(call, call.body, (q.device,)))
  size = max((o + w.dtype.itemsize for o, w in rows), default=1)
  req = patch(UOp.alloc((size,), dtypes.uint8, device=host_of(q.device), name="usb_args"), rows, bytes(size))
  ran = UOp.native("usb_exec").call(usb_host(q.device, "usb_link"), UOp(Ops.GETADDR, src=(call.body,), arg=q.device), req)
  for copy in [a for a in call.src[1:] if a.op is Ops.CALL]: ran = copy.replace(src=(copy.body, copy.src[1].after(ran), *copy.src[2:]))
  return ran

Compiled.pm_encode += PatternMatcher([
  (UPat.sink().call(name="call"), usb_take_copies),
  (UPat.sink(UPat(Ops.PROGRAM).call(allow_any_len=True, name="call"), arg=KernelInfo("asm24_compute_submit")).call(UPat(name="q")), usb_submit),
  (UPat.sink(UPat(Ops.CALL, name="call"), arg=KernelInfo("asm24_run_submit")).call(UPat(name="q")),
   lambda call, q: submit_on(call, q.device, "COMPUTE:0")),
  (UPat.sink(UPat(Ops.PROGRAM, name="accept").call(allow_any_len=True, name="call"), arg=KernelInfo("asm24_copy_submit")).call(UPat(name="q")),
   lambda accept, call, q: UOp.native("usb_copy").call(call.src[1], UOp(Ops.GETADDR, src=(accept,), arg=q.device), *call.src[2:])),
])
Compiled.pm_lower["CPU"] += PatternMatcher([
  (UPat.native("usb_exec").call(UPat.var("link"), UPat.var("image"), UPat.var("req")), usb_exec),
  (UPat.native("usb_copy").call(UPat.var("link"), UPat.var("accept"), UPat.var("ptr"), UPat.var("n"), UPat.cvar("out")),
   lambda link, accept, ptr, n, out: (usb_copyout if out.val else usb_copyin)(link, accept.arg, accept, ptr, n)),
])

# *** memory

class USBMMIOInterface(MMIOInterface):
  def __init__(self, dev:ASM24Device, addr:int, nbytes:int, fmt='B'): # pylint: disable=super-init-not-called
    self.dev, self.addr, self.nbytes, self.fmt, self.el_sz = dev, addr, nbytes, fmt, struct.calcsize(fmt)

  def access(self, memory:UOp, start:int, data:memoryview):
    run_linear(memory, {"addr": self.addr + start * self.el_sz, "ptr": mv_address(data), "n": len(data)}, update_stats=False)
    if self.dev.error_state.host.view(fmt='Q')[0]: raise RuntimeError(f"{self.dev.device}: a usb transfer failed")

  def __getitem__(self, k):
    st, en, _ = (k if isinstance(k, slice) else slice(k, k + 1)).indices(len(self))
    self.access(self.dev.memory[False], st, data:=memoryview(bytearray((en - st) * self.el_sz)))
    vals = bytes(data) if self.fmt == 'B' else data.cast(self.fmt).tolist()
    return vals if isinstance(k, slice) else vals[0]

  def __setitem__(self, k, v):
    st, vals = (k.start or 0, v) if isinstance(k, slice) else (k, [v])
    self.access(self.dev.memory[True], st, memoryview(bytearray(vals if self.fmt == 'B' else struct.pack(f'<{len(vals)}{self.fmt}', *vals))))

  def view(self, offset:int=0, size:int|None=None, fmt=None) -> USBMMIOInterface:
    return USBMMIOInterface(self.dev, self.addr + offset, (self.nbytes - offset) if size is None else size, fmt or self.fmt)

# *** device

class ASM24Device(Compiled):
  renderers = [SDCCRenderer]

  def __init__(self, device:str=""):
    check(libusb.libusb_init(None))
    if not (handle:=libusb.libusb_open_device_with_vid_pid(None, 0x3801, 0x0001)): raise RuntimeError("no usb controller")
    check(libusb.libusb_set_configuration(handle, 1))
    check(libusb.libusb_claim_interface(handle, 0))
    super().__init__(device, ASM24Allocator(self), None, arch="mcs51")

    self.code = BumpAllocator(0xC000, base=0x4000)
    self.images, self.cells = dict[bytes, Buffer](), dict[int, Buffer]()

    check(libusb.libusb_control_transfer(handle, *READ.to_bytes(2, "little"), 0x20, 1, data:=(ctypes.c_ubyte * 18)(), 18, 1000))
    self.calls = dict(zip(("tlp_r4", "tlp_r8", "tlp_w4", "tlp_w8", "tlp_copy", "tlp_fetch", "spx", "bpx", "bp"), struct.unpack(">9H", data)))

    bufs = {name: Buffer(self.device, n, options=BufferSpec(external_ptr=at)) for name, (n, at) in MEM.items()}
    bufs |= {name: Buffer(host_of(), HOST[name], initial_value=bytes(HOST[name])) for name in ("usb_request", "usb_stage", "usb_link")}
    for name, kind in (("usb_run", libusb.LIBUSB_TRANSFER_TYPE_CONTROL), ("usb_bulk", libusb.LIBUSB_TRANSFER_TYPE_BULK)):
      xfer = libusb.libusb_alloc_transfer(0).contents
      xfer.dev_handle, xfer.type, xfer.timeout, xfer.flags = handle, kind, 30000, libusb.LIBUSB_TRANSFER_SHORT_NOT_OK
      bufs[name] = Buffer(host_of(), ctypes.sizeof(xfer), options=BufferSpec(external_ptr=ctypes.addressof(xfer)))
    Compiled.link_bufs |= {to_name(self.device, name): owned for name, owned in bufs.items()}
    self.error_state = bufs["usb_link"].view(8, 0)

  @functools.cached_property
  def memory(self) -> list[UOp]: # to read, to write
    link, args = usb_host(self.device, "usb_link"), [UOp.variable(name, 0, 1 << 48, dtypes.uint64) for name in ("addr", "ptr", "n")]
    memory = [host_link("usb_memory", usb_memory(link, self.device, write, *args)) for write in (False, True)]
    self.code = BumpAllocator(self.code.size - self.code.ptr, base=self.code.base + self.code.ptr) # these two stay loaded
    return memory

class ASM24Allocator(Allocator[ASM24Device]):
  def __init__(self, dev:ASM24Device):
    super().__init__(dev)
    self.xdata, self.gpu = TLSFAllocator(0x3000, base=0x1000), None

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    pool, base = (self.xdata, 0) if size < FAR_SIZE or options.external_ptr else (self.gpu.vram, self.gpu.bars[0]._buf)
    addr = options.external_ptr or base + pool.alloc(round_up(size, pool.block_size))
    return BufferStorage(addr, (pool, base), USBMMIOInterface(self.dev, addr, size))

  def _free(self, storage:BufferStorage, options:BufferSpec): storage.meta[0].free(storage.buf - storage.meta[1])
  def _map(self, buf:Buffer) -> BufferStorage: return BufferStorage(buf.host.addr)
  def _offset(self, buf:int, size:int, offset:int) -> int: return buf + offset

def usb_open(node:str, bus:int) -> tuple[dict[int, Buffer], int]:
  words, found = [Compiled.link_bufs[to_name(node, name)] for name in ("words", "pci_state")]
  for buf in (words, found): buf.host[:] = bytes(buf.nbytes)
  host_run("pci_setup", pci_setup(usb_mem(node, "pci_state"), bus))
  state = PCIState.from_buffer_copy(found.host[:])
  masks = [mask & ~0xf for _, mask in state.bars]
  return {i: Buffer(node, mask & -mask, options=BufferSpec(external_ptr=state.bars[i][0])) for i, mask in enumerate(masks) if mask}, state.ids >> 16
