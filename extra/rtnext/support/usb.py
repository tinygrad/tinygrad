from __future__ import annotations
import ctypes, struct, tempfile, pathlib, re
from dataclasses import replace
from tinygrad.helpers import unwrap, to_tuple, to_name, round_up, ceildiv, mv_address, system
from tinygrad.dtype import dtypes, DType, AddrSpace
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo, AxisType, uopfunc
from tinygrad.device import Device, Compiled, Allocator, Buffer, BufferSpec, BufferStorage, host_of, is_iface_usb
from tinygrad.codegen.hcq2 import patch, layout_args, get_call_kernel_args, get_enqueue_dev, get_time_ms, submit_on, copy_bytes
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

def usb_list() -> list:
  check(libusb.libusb_init(None))
  count = check(libusb.libusb_get_device_list(None, devs:=ctypes.POINTER(ctypes.POINTER(libusb.struct_libusb_device))()))
  descs = [c.init_c_var(libusb.struct_libusb_device_descriptor, lambda x: check(libusb.libusb_get_device_descriptor(dev, x))) for dev in devs[:count]]
  return [dev for dev, desc in zip(devs[:count], descs) if (desc.idVendor, desc.idProduct) == (0x3801, 0x0001)]

# *** firmware

READ, LOAD, RUN = 0xE4C0, 0xF440, 0xF540 # request and type of a control transfer
CODE, PAGE = 0x4000, 1024
ARGS, FAR_SIZE = 0x5E00, 0x1000

# *** 1. copies: vram <-> sram

SRAM_SIZE, HALF, SLOT = 0x80000, 0x40000, 0x4000
GO, READY = 0x800, 0x200C # in sys, the xdata 0xA000 of the 8051

MEM = {"args": (20, ARGS), "words": (8, 0xA000 + GO), "pci_state": (ctypes.sizeof(PCIState), None), "sram": (SRAM_SIZE, 0x200000),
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

  rows = [(READY, UOp.const(0))] * out + [(GO, UOp.const(0)), (GO + 4, n + 1)]
  for off, val in rows:
    done = sys.after(done).index(UOp.const(off // 4).valid(first)).store(val.cast(dtypes.uint32)).barrier(arg="system")
  return done.barrier().end(n, lane).sink(arg=KernelInfo("usb_copyout" if out else "usb_copyin", opts_to_apply=()))

def usb_copy(call:UOp, dst:UOp, src:UOp) -> UOp|None:
  if not is_iface_usb(dev:=unwrap(get_enqueue_dev(call))): return None
  if dst.device == src.device:
    to, frm = [UOp.param(i, dtypes.uint8, dst.nbytes(), dev) for i in range(2)]
    i = UOp.range(dst.nbytes(), 0, AxisType.WEAK)
    return call.replace(src=(to.index(i).store(frm.index(i).load()).end(i).sink(arg=KernelInfo()), dst, src))

  out, node, nbytes = Device.canonicalize(to_tuple(src.device)[0]) == dev, host_of(dev), dst.nbytes()
  sram, sys = usb_mem(node, "sram", dtypes.uint8), usb_mem(node, "sys")
  kernel = usb_copy_kernel(dev, out).call((src if out else dst).bitcast(dtypes.uint8), sram, sys, UOp.const(nbytes, dtypes.uint64))
  return UOp(Ops.LINEAR, src=(kernel, copy_bytes(dst, sram, nbytes) if out else copy_bytes(sram, src, nbytes)))
Compiled.pm_prep = PatternMatcher([(UPat(Ops.STORE).call(UPat(name="dst"), UPat(name="src"), name="call"), usb_copy)]) + Compiled.pm_prep

# *** 2. gpu -> 8051

def on_pcie(b:UOp) -> bool:
  if (p:=b.storage_base).device is None: return False
  if not (dev:=to_tuple(p.device)[0]).startswith("ASM24"): return is_iface_usb(dev)
  return p.max_numel() * p.dtype.itemsize >= FAR_SIZE if p.op is Ops.ALLOC else p.arg.volatile

def tlp_addr(b:UOp, idx:UOp) -> UOp:
  dev = to_tuple(b.device)[0]
  return b.getaddr(dev if dev.startswith("ASM24") else host_of(dev)) + idx.cast(dtypes.uint64) * b.dtype.itemsize

def link_args(call:UOp) -> UOp|None: # an arg costs the 8051 stack and code
  args = {i: a.without_after for i, a in enumerate(call.src[1:]) if a.storage_base.op in (Ops.REFPARAM, Ops.EXTERN)}
  params = {u: args[u.arg.slot] for u in call.body.toposort() if u.op is Ops.PARAM and u.arg.slot in args}
  return call.replace(src=(call.body.substitute(params), *call.src[1:])) if params else None

def link_extern(b:UOp) -> UOp: # its symbol is near memory, or a cell with the address of far memory
  symbol = UOp.native(f"L_{b.device.replace(':', '_')}__{b.arg.name}", dtype=dtypes.uint64, fmt=True).call(inline=True)
  return b.replace(op=Ops.REFPARAM, src=(b.src[0], symbol))

def link_address(g:UOp) -> UOp|None:
  b, offset = g.src[0].buffer_view
  if b.op is not Ops.EXTERN: return None
  return UOp.native(f"(*(__xdata unsigned long long*){{}}+{offset}ull)", dtype=dtypes.uint64, fmt=True).call(link_extern(b), inline=True)

Compiled.pm_lower["ASM24"] = PatternMatcher([
  (UPat.sink(arg=KernelInfo("do_get_time_ms")).call(UPat.var("ms")), lambda ms: UOp.native("do_get_time_ms").call(ms.index(0))),
  (UPat(Ops.CALL, src=(UPat(Ops.SINK),), allow_any_len=True, name="call"), link_args),
  (UPat(Ops.EXTERN, name="b"), lambda b: None if on_pcie(b) else link_extern(b)),
  (UPat(Ops.GETADDR, name="g"), link_address),
  (UPat.native("memcpy").call(UPat.var("dst").index(UPat.var("i")), UPat.var("src").index(UPat.var("j")), UPat.var("n")), lambda dst, i, src, j, n:
   UOp.native("tlp_move").call(tlp_addr(dst, i), tlp_addr(src, j), n) if on_pcie(dst) and on_pcie(src) else None),
  (UPat.native("memcpy").call(UPat.var("dst").index(UPat.var("i")), UPat.var("src"), UPat.var("n")), lambda dst, i, src, n:
   UOp.native("tlp_copy").call(tlp_addr(dst, i), src, n) if on_pcie(dst) else None),
  (UPat.var("b").index(UPat(Ops.STACK, name="idxs")).store(UPat(Ops.STACK, name="vals")), lambda b, idxs, vals:
   UOp.group(*[b.index(idx).store(val) for idx, val in zip(idxs.src, vals.src)]) if on_pcie(b) else None),
  (UPat.var("b").index(UPat.var("idx")).store(UPat.var("val")), lambda b, idx, val:
   UOp.native(f"tlp_w{b.dtype.itemsize}").call(tlp_addr(b, idx), val) if on_pcie(b) else None),
  (UPat.var("b").index(UPat.var("idx")).load(), lambda b, idx:
   UOp.native(f"tlp_r{b.dtype.itemsize}", dtype=b.dtype).call(tlp_addr(b, idx)) if on_pcie(b) else None),
])

# *** sdcc: the stack is 190 bytes, no pass may spill

SDCC = "sdcc -mmcs51 --model-large --stack-auto --xstack --opt-code-size --std-c11 --nogcse --noinvariant --noinduction -Dinline="

class SDCCCompiler(Compiler):
  def compile(self, src:str) -> bytes:
    with tempfile.TemporaryDirectory() as d:
      pathlib.Path(d, "p.c").write_text(src)
      system(f"{SDCC} -c p.c -o p.rel", cwd=d)
      return pathlib.Path(d, "p.rel").read_bytes()

class SDCCRenderer(CStyleLanguage): # an int is 16 bits
  packed_args, supports_float4, compiler, inline_prefix = True, False, SDCCCompiler(f"compile_{SDCC}"), " "
  type_map = {**CStyleLanguage.type_map, dtypes.bool: "_Bool", dtypes.i32: "long", dtypes.u32: "unsigned long",
              dtypes.i64: "long long", dtypes.u64: "unsigned long long"}
  string_rewrite = PatternMatcher([ # a pointer is 2 bytes
    (UPat(Ops.REFPARAM, src=(UPat(), UPat(Ops.LOAD, name="v")), name="x"), lambda ctx,x,v: f"(({ctx.param_type(x)})*(__xdata unsigned*)&{ctx[v]})"),
    (UPat(Ops.BINARY, name="x"), lambda ctx,x: # nothing runs the initializers of a loaded program
     f"static unsigned char {ctx[x]}[{len(x.arg)}]; for (int i = 0; i < {len(x.arg)}; i++) "
     f'{ctx[x]}[i] = "' + "".join(f"\\x{b:02x}" for b in x.arg) + '"[i];'),
  ]) + base_rewrite
  def _render_dtype(self, *args, **kwargs) -> str:
    return f"__xdata {rendered}" if (rendered:=super()._render_dtype(*args, **kwargs)).endswith("*") else rendered
  def render_buffer(self, x:UOp): return f"static {super().render_buffer(x)}"
  def _render(self, uops:list[UOp]): # wide values are static: they do not fit the stack
    name, kernel, bufs = super()._render(uops)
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

def link_object(obj:bytes, addr:int, symbols:dict[str, int]) -> bytes:
  rel = obj.decode()
  sizes = {name: int(size, 16) for name, size in re.findall(r"^A (\w+) size (\w+)", rel, re.M)}
  externs = {i: symbols[name[1:]] for i, (name, kind) in enumerate(re.findall(r"^S (\S+) (Def|Ref)", rel, re.M)) if kind == "Ref"}
  if sizes["XSEG"] > 0x1C00: raise RuntimeError(f"{sizes['XSEG']} bytes of static data, {0x1C00} fit")

  areas, bases = list(sizes), {"CSEG": addr, "CONST": addr + sizes["CSEG"], "XSEG": 0x4000, "BIT_BANK": 0x21}
  code = bytearray(sizes["CSEG"] + sizes["CONST"])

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
  return bytes(code)

def usb_image(dev:ASM24Device, prg:UOp) -> Buffer:
  if (key:=(dev.generation, obj:=prg.src[3].arg)) in dev.images: return dev.images[key]
  rel, symbols = obj.decode(), usb_symbols(dev, prg)

  size = round_up(sum(int(area, 16) for area in re.findall(r"^A \w+ size (\w+) flags 20", rel, re.M)), PAGE)
  addr = dev.code.alloc(size)
  dev.generation += addr == CODE # it started over
  entry = addr + int(re.findall(r"S _\w+ Def(\w+)", rel)[0], 16)

  image = struct.pack('<4Q', dev.generation, size, addr, entry) + link_object(obj, addr, symbols).ljust(size, b"\0")
  return dev.images.setdefault((dev.generation, obj), Buffer(host_of(), len(image), initial_value=image))

def link_program(g:UOp, prg:UOp) -> UOp|None:
  if not g.arg.startswith("ASM24"): return None
  return UOp.const(usb_image(Device[g.arg], prg).host.addr, dtypes.uint64)
Compiled.pm_link = PatternMatcher([(UPat(Ops.PROGRAM, name="prg").f(Ops.GETADDR, name="g"), link_program)]) + Compiled.pm_link

# *** 3. 8051 -> host

class Link(c.Struct): # what the 8051 has loaded: a bit for each PAGE
  _fields_ = [(name, ctypes.c_uint64) for name in ("err", "generation", "loaded")]

CTRL, MOVE = 512, 496 # bytes of a control transfer, and of a tlp_read or tlp_write in it

def usb_host(dev:str, name:str, size:int) -> UOp: return UOp.extern((size,), dtypes.uint8, host_of(), to_name(dev, name))

@uopfunc
def usb_start(link:UOp, dev:str, name:str, endpoint:int, data:UOp, n:UOp) -> UOp:
  t, size = libusb.struct_libusb_transfer, n.cast(dtypes.uint32)
  def submit(link:UOp) -> UOp:
    xfer = usb_host(dev, name, size=ctypes.sizeof(t)).after(link).cfield(t.endpoint).set(endpoint).cfield(t.buffer).set(data).cfield(t.length).set(size)
    rc = UOp.ccall(libusb.libusb_submit_transfer, xfer.index(0))
    return link.after(xfer.after(rc).cfield(t.status).store((rc < 0).where(1, 0xff).cast(dtypes.uint32)))
  return UOp.cond(link.cfield(Link.err).load().eq(0) & n.ne(0), submit, link).sink()

@uopfunc
def usb_wait(link:UOp, dev:str) -> UOp:
  t = libusb.struct_libusb_transfer
  run, bulk = [(xfer:=usb_host(dev, name, size=ctypes.sizeof(t))).replace(arg=replace(xfer.arg, volatile=True)) for name in ("usb_run", "usb_bulk")]

  loop = UOp.loop(next(UOp.unique_num), link)
  now = UOp(Ops.BINARY, arg=bytes(16)).index(0)
  events = UOp.ccall(libusb.libusb_handle_events_timeout, UOp.const(0, dtypes.uint64), now.after(loop))
  look = UOp.range(4000, next(UOp.unique_num)) # a loop of only system calls lets the cpu clock down
  looked = UOp(Ops.NOOP).after(run.after(events, look).cfield(t.status).load()).end(look)

  err = run.after(looked).cfield(t.status).load() | bulk.after(looked).cfield(t.status).load() # 0xff: one is in flight
  seen = link.after(looked).cfield(Link.err).store(err.cast(dtypes.uint64))
  return link.after(seen.backedge(loop, err.eq(0xff))).sink()

def usb_request(link:UOp, dev:str, request:int, value:UOp|int, index:UOp|int, data:UOp, n:UOp) -> UOp:
  setup = UOp.const(value, dtypes.uint64) << 16 | UOp.const(index, dtypes.uint64) << 32 | n << 48 | request
  buf = usb_host(dev, "usb_request", size=CTRL + 8).after(link)
  link = link.after(buf.bitcast(dtypes.uint64).index(0).store(setup), UOp.ccall(libc.memcpy, buf.index(8), data, n))
  return usb_start(link, dev, "usb_run", 0, buf.without_after.getaddr(host_of()), n + 8)

@uopfunc
def usb_memory(link:UOp, dev:str, write:bool, addr:UOp, ptr:UOp, n:UOp) -> UOp: # addr: xdata, or behind the pcie
  i = UOp.range(ceildiv(n, MOVE), next(UOp.unique_num), dtype=dtypes.uint64)
  off = i * MOVE
  size = (n - off).minimum(MOVE)

  req = UOp.placeholder((CTRL // 8,), dtypes.uint64, addrspace=AddrSpace.REG).after(link, i).index(0).set(addr + off).index(1).set(size)
  if write: req = req.after(UOp.ccall(libc.memcpy, req.index(2), ptr + off, size))
  fn = UOp.extern((), dtypes.uint64, None, to_name(dev, "tlp_write" if write else "tlp_read"))
  done = usb_wait(link.after(usb_request(link.after(i), dev, RUN, fn, ARGS, req.index(0), size + 16)), dev)

  # What it read is in its args
  if not write:
    done = usb_wait(link.after(usb_request(link.after(done), dev, READ, ARGS + 16, 0, ptr + off, size)), dev)
    done = UOp.ccall(libc.memcpy, ptr + off, usb_host(dev, "usb_request", size=CTRL + 8).after(done).index(8), size)
  return UOp(Ops.NOOP).after(done).end(i).sink()

@uopfunc
def usb_run(link:UOp, dev:str, image:UOp, req:UOp, n:UOp, at:UOp|int=ARGS) -> UOp:
  head = UOp.param(0, dtypes.uint64, 4).replace(op=Ops.REFPARAM, src=(UOp.const(4), image))
  generation, nbytes, addr, entry = [head.index(i).load() for i in range(4)]

  bit = UOp.const(1, dtypes.uint64) << (addr - CODE) // PAGE
  loaded = link.cfield(Link.generation).load().eq(generation).where(link.cfield(Link.loaded).load(), 0)
  def load(link:UOp) -> UOp:
    off = CTRL * (block:=UOp.range(nbytes // CTRL, next(UOp.unique_num), dtype=dtypes.uint64))
    sent = usb_request(link.after(block), dev, LOAD, addr + off, 1, image + 32 + off, UOp.const(CTRL, dtypes.uint64))
    return link.after(usb_wait(link.after(sent), dev).end(block))
  link = UOp.cond((loaded & bit).eq(0), load, link)
  link = link.cfield(Link.generation).set(generation).cfield(Link.loaded).set(loaded | bit)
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

  slots = ceildiv(sectors & 0x7fff, SLOT // 512)
  s = s.after(UOp.native("sram_arm").call(sectors.cast(dtypes.uint16).after(s), slots.cast(dtypes.uint8).after(s), start.cast(dtypes.uint8).after(s)))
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
  sectors, slot = ceildiv(end - start, 512), (i & 1) * HALF // SLOT
  return usb_turn(link.after(i), dev, accept, 0x02, ptr + before, start - before, go=sent, chunks=sent, sectors=sectors, start=slot).end(i).sink()

@uopfunc
def usb_copyout(link:UOp, dev:str, accept:UOp, ptr:UOp, n:UOp) -> UOp: # a turn starts the gpu on a window and takes it
  i = UOp.range(ceildiv(n, SRAM_SIZE) + 1, next(UOp.unique_num), dtype=dtypes.uint64)
  start, end = ((x * SRAM_SIZE).minimum(n) for x in (i, i + 1))
  sectors, stage = ceildiv(end - start, 512), usb_host(dev, "usb_stage", size=SRAM_SIZE).getaddr(host_of())
  turn = usb_turn(link.after(i), dev, accept, 0x81, stage, sectors * 512, chunks=i, sectors=sectors.ne(0).where(sectors | 0x8000, 0), following=i + 1)
  return UOp(Ops.NOOP).after(UOp.ccall(libc.memcpy, ptr + start, stage.after(turn), end - start)).end(i).sink()

def usb_submit(call:UOp, q:UOp) -> UOp:
  rows = layout_args(get_call_kernel_args(call, call.body, (q.device,)))
  size = max((o + w.dtype.itemsize for o, w in rows), default=1)
  req = patch(UOp.alloc((size,), dtypes.uint8, device=host_of(q.device), name="usb_args"), rows, bytes(size))
  return UOp.native("usb_exec").call(usb_host(q.device, "usb_link", size=ctypes.sizeof(Link)), UOp(Ops.GETADDR, src=(call.body,), arg=q.device), req)

def usb_copy_submit(s:UOp, dst:UOp, src:UOp, q:UOp) -> UOp:
  out, host = (True, dst) if src.device == q.device else (False, src)
  link, accept = usb_host(q.device, "usb_link", size=ctypes.sizeof(Link)), submit_on(usb_accept(q.device).call(), q.device, q.arg.name)
  return UOp.native("usb_copy").call(link.after(*s.src[1:]), accept, host.getaddr(host_of()), UOp.const(host.nbytes(), dtypes.uint64), UOp.const(out))

Compiled.pm_encode += PatternMatcher([
  (UPat.sink(UPat(Ops.PROGRAM).call(allow_any_len=True, name="call"), arg=KernelInfo("asm24_compute_submit")).call(UPat(name="q")), usb_submit),
  (UPat.sink(UPat(Ops.STORE).call(UPat(name="dst"), UPat(name="src")), arg=KernelInfo("asm24_copy_submit")).call(UPat(name="q"))
   .after(allow_any_len=True, name="s"), usb_copy_submit),
  # the program that accepts a copy -> its address
  (UPat.sink(UPat(Ops.PROGRAM, name="accept").call(), arg=KernelInfo("asm24_copy_submit")).call(UPat(name="q")),
   lambda accept, q: UOp(Ops.GETADDR, src=(accept,), arg=q.device)),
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
    self.access(self.dev.mem_read, st, data:=memoryview(bytearray((en - st) * self.el_sz)))
    vals = bytes(data) if self.fmt == 'B' else data.cast(self.fmt).tolist()
    return vals if isinstance(k, slice) else vals[0]

  def __setitem__(self, k, v):
    st, vals = (k.start or 0, v) if isinstance(k, slice) else (k, [v])
    self.access(self.dev.mem_write, st, memoryview(bytearray(vals if self.fmt == 'B' else struct.pack(f'<{len(vals)}{self.fmt}', *vals))))

  def view(self, offset:int=0, size:int|None=None, fmt=None) -> USBMMIOInterface:
    return USBMMIOInterface(self.dev, self.addr + offset, (self.nbytes - offset) if size is None else size, fmt or self.fmt)

# *** device

class ASM24Device(Compiled):
  renderers = [SDCCRenderer]

  def __init__(self, device:str=""):
    dev = usb_list()[int(device.split(":")[1]) if ":" in device else 0]
    handle = c.init_c_var(c.POINTER[libusb.struct_libusb_device_handle], lambda x: check(libusb.libusb_open(dev, x)))
    if check(libusb.libusb_kernel_driver_active(handle, 0)): check(libusb.libusb_detach_kernel_driver(handle, 0))
    check(libusb.libusb_set_configuration(handle, 1))
    check(libusb.libusb_claim_interface(handle, 0))
    super().__init__(device, ASM24Allocator(self), None, arch="mcs51")

    self.code, self.generation = BumpAllocator(0x10000 - CODE, base=CODE), 0
    self.images, self.cells = dict[tuple, Buffer](), dict[int, Buffer]()

    check(libusb.libusb_control_transfer(handle, *READ.to_bytes(2, "little"), 0x2100, 1, data:=(ctypes.c_ubyte * CTRL)(), CTRL, 1000))
    text = bytes(data)[:bytes(data).index(0)] # the calls of the firmware, as flags of the linker
    self.calls = {name: int(addr, 16) for name, addr in re.findall(r"-Wl-g_(\w+)=(\w+)", text.decode())}

    bufs = {name: Buffer(self.device, n, options=BufferSpec(external_ptr=at)) for name, (n, at) in MEM.items()}
    sizes = (("usb_request", CTRL + 8), ("usb_stage", SRAM_SIZE), ("usb_link", ctypes.sizeof(Link)))
    bufs |= {name: Buffer(host_of(), size, initial_value=bytes(size)) for name, size in sizes}
    for name, kind in (("usb_run", libusb.LIBUSB_TRANSFER_TYPE_CONTROL), ("usb_bulk", libusb.LIBUSB_TRANSFER_TYPE_BULK)):
      xfer = libusb.libusb_alloc_transfer(0).contents
      xfer.dev_handle, xfer.type, xfer.timeout, xfer.flags = handle, kind, 30000, libusb.LIBUSB_TRANSFER_SHORT_NOT_OK
      bufs[name] = Buffer(host_of(), ctypes.sizeof(xfer), options=BufferSpec(external_ptr=ctypes.addressof(xfer)))
    Compiled.link_bufs |= {to_name(self.device, name): owned for name, owned in {**self.calls, **bufs}.items()}
    self.error_state = bufs["usb_link"].view(8, 0)

    link = usb_host(self.device, "usb_link", size=ctypes.sizeof(Link))
    args = [UOp.variable(name, 0, 1 << 48, dtypes.uint64) for name in ("addr", "ptr", "n")]
    self.mem_read, self.mem_write = [host_link("usb_memory", usb_memory(link, self.device, write, *args)) for write in (False, True)]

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
  return {i: Buffer(node, size, options=BufferSpec(external_ptr=addr)) for i, (addr, size) in enumerate(state.bars) if size}, state.ids >> 16
