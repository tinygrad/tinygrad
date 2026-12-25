from __future__ import annotations
import ctypes, struct, tempfile, pathlib, re
from dataclasses import replace
from tinygrad.helpers import diskcache, unwrap, to_tuple, to_name, round_up, ceildiv, mv_address, system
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
from extra.rtnext.support.system import PCIState, pci_setup, mem_fields, do_while, host_link, host_run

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

READ, LOAD, RUN = (0xC0, 0xE4), (0x40, 0xF4), (0x40, 0xF5) # type and request of a control transfer
FLAGS, CODE, CODE_END = 0x2100, 0x4000, 0x10000
BUFS, DATA, STACK, ARGS = 0x1000, 0x4000, 0x5C00, 0x5E00
FAR_SIZE = 0x1000

# *** 1. copies: vram <-> sram

SRAM_SIZE, HALF, SLOT = 0x80000, 0x40000, 0x4000
GO, DONE, READY = 0x800, 0x804, 0x200C # in usb_sys, the xdata 0xA000 of the 8051

def usb_copy_kernel(dev:str, out:bool) -> UOp:
  vram, sram = UOp.param(0, dtypes.uint8, 1 << 40, dev), UOp.param(1, dtypes.uint8, SRAM_SIZE, dev)
  sys = UOp.param(2, dtypes.uint32, 0x3000 // 4, dev, volatile=True)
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
    gpu = vram.bitcast(dt).after(dep).index(((n * win + off) // dt.itemsize).valid(inside))
    staged = sram.bitcast(dt).after(dep).index(((start + off) // dt.itemsize).valid(inside))
    return staged.store(gpu.load()) if out else gpu.store(staged.load())
  j = UOp.range(ceildiv(nbytes, 8 * 1024), 3, dtype=dtypes.uint64)
  words = move(dtypes.uint64, (j * 1024 + lane) * 8, ready).end(j)
  done = move(dtypes.uint8, nbytes // 8 * 8 + lane, words).barrier(arg="system").barrier()

  rows = [(READY, UOp.const(0))] * out + [(GO, UOp.const(0)), (DONE, n + 1)]
  for off, val in rows:
    done = sys.after(done).index(UOp.const(off // 4).valid(first)).store(val.cast(dtypes.uint32)).barrier(arg="system")
  return done.barrier().end(n, lane).sink(arg=KernelInfo("usb_copyout" if out else "usb_copyin", opts_to_apply=()))

def usb_copy(call:UOp, dst:UOp, src:UOp) -> UOp|None: # the gpu copies vram <-> sram, this machine sram <-> host
  if not is_iface_usb(dev:=unwrap(get_enqueue_dev(call))): return None
  out, node, nbytes = Device.canonicalize(to_tuple(src.device)[0]) == dev, host_of(dev), dst.nbytes()
  sram, sys = UOp.extern((SRAM_SIZE,), dtypes.uint8, node, "usb_sram"), UOp.extern((0x3000 // 4,), dtypes.uint32, node, "usb_sys")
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
LINK = f"--nostdlib --xram-loc {DATA:#x} --xram-size {STACK - DATA:#x} --data-loc 0x43 --iram-size 0x80 -Wl-bBSEG=2"

@diskcache
def sdcc(files:tuple[tuple[str, bytes], ...], flags:str, out:str) -> bytes:
  with tempfile.TemporaryDirectory() as d:
    for name, data in files: pathlib.Path(d, name).write_bytes(data)
    log = system(f"{SDCC} {flags}", cwd=d)
    if "?ASlink" in log: raise RuntimeError(f"sdcc failed: {log}")
    return pathlib.Path(d, out).read_bytes()

class SDCCCompiler(Compiler):
  def compile(self, src:str) -> bytes: return sdcc((("p.c", src.encode()),), "-c p.c -o p.rel", "p.rel")

class SDCCRenderer(CStyleLanguage): # an int is 16 bits
  packed_args, supports_float4, compiler, inline_prefix = True, False, SDCCCompiler(), " "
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

def usb_symbols(dev:ASM24Device, prg:UOp) -> dict[str, int]: # what the object references -> its address
  linked = [u for u in prg.toposort(enter_calls=True) if u.op is Ops.REFPARAM and u.src[1].op is Ops.CALL]
  externs = {u.src[1].body.arg.code: u.replace(op=Ops.EXTERN, src=u.src[:1]) for u in linked}
  addrs = {sym: resolve_extern(LinkCtx([]), b).getaddr(dev.device).val for sym, b in externs.items()}

  far = {sym: addrs[sym] for sym, b in externs.items() if on_pcie(b)}
  dev.cells |= {addr: Buffer(dev.device, 8, initial_value=struct.pack('<Q', addr)) for addr in far.values() if addr not in dev.cells}

  symbols = {**dev.calls, **addrs, **{sym: dev.cells[addr]._buf for sym, addr in far.items()}}
  return {sym: symbols[sym] for sym in re.findall(r"S _(\w+) Ref", prg.src[3].arg.decode())} # an unused one fails the link

def usb_image(dev:ASM24Device, prg:UOp) -> Buffer: # where it goes and its entry, then the code
  if (key:=(dev.generation, obj:=prg.src[3].arg)) in dev.images: return dev.images[key]
  rel = obj.decode()
  symbols = " ".join(f"-Wl-g_{sym}={addr:#x}" for sym, addr in usb_symbols(dev, prg).items())

  size = round_up(sum(int(area, 16) for area in re.findall(r"^A \w+ size (\w+) flags 20", rel, re.M)), 1024)
  addr = dev.code.alloc(size)
  dev.generation += addr == CODE # it started over
  entry = addr + int(re.findall(r"S _\w+ Def(\w+)", rel)[0], 16)

  ihx = sdcc((("p.rel", obj), ("p.lst", b'')), f"{LINK} --code-loc {addr:#x} {symbols} p.rel -o p.ihx", "p.ihx") # it wants a .lst
  code = b"".join(bytes.fromhex(line[9:-2]) for line in ihx.decode().splitlines() if line[7:9] == "00")
  image = struct.pack('<4Q', dev.generation, size, addr, entry) + code.ljust(size, b"\0")
  return dev.images.setdefault((dev.generation, obj), Buffer(host_of(), len(image), initial_value=image))

def link_program(g:UOp, prg:UOp) -> UOp|None:
  if not g.arg.startswith("ASM24"): return None
  image = usb_image(Device[g.arg], prg)
  return UOp.const(image.host.addr, dtypes.uint64)
Compiled.pm_link = PatternMatcher([(UPat(Ops.PROGRAM, name="prg").f(Ops.GETADDR, name="g"), link_program)]) + Compiled.pm_link

# *** 3. 8051 -> host

class Link(c.Struct): # what the 8051 has loaded: a bit for each 1 KB of code
  _fields_ = [(name, ctypes.c_uint64) for name in ("err", "generation", "loaded")]

class Move(c.Struct): # the args of tlp_read and tlp_write
  _fields_ = [("addr", ctypes.c_uint64), ("size", ctypes.c_uint64), ("data", ctypes.c_ubyte * 496)]

class Words(c.Struct): # at GO and DONE
  _fields_ = [(name, ctypes.c_uint32) for name in ("go", "done")]

class Accept(c.Struct): # the args of usb_accept: bit 15 of the sectors is a copy to the host
  _fields_ = [(name, ctypes.c_uint32) for name in ("go", "chunks", "sectors", "start", "following")]

HOST = {"usb_run": ((16,), dtypes.uint32), "usb_bulk": ((16,), dtypes.uint32), "usb_request": ((520,), dtypes.uint8),
        "usb_stage": ((SRAM_SIZE,), dtypes.uint8), "usb_link": ((ctypes.sizeof(Link) // 8,), dtypes.uint64)}

def usb_host(dev:str, name:str) -> UOp: return UOp.extern(*HOST[name], host_of(), to_name(dev, name))

@uopfunc
def usb_start(link:UOp, dev:str, name:str, endpoint:int, data:UOp, n:UOp) -> UOp:
  xfer, t = usb_host(dev, name), libusb.struct_libusb_transfer
  def submit(link:UOp) -> UOp:
    link = mem_fields(link, xfer, (t.endpoint, endpoint), (t.buffer, data), (t.length, n))
    rc = UOp.ccall(libusb.libusb_submit_transfer, xfer.after(link).index(0))
    return mem_fields(link, xfer, (t.status, (rc < 0).where(UOp.const(1, dtypes.uint32), UOp.const(0xff, dtypes.uint32))))
  return UOp.cond(link.cfield(Link.err).load().eq(0) & n.ne(0), submit, link).sink()

@uopfunc
def usb_wait(link:UOp, dev:str) -> UOp: # for both transfers
  run, bulk = [(xfer:=usb_host(dev, name)).replace(arg=replace(xfer.arg, volatile=True)) for name in ("usb_run", "usb_bulk")]
  t = libusb.struct_libusb_transfer

  def poll(link:UOp) -> UOp:
    now = UOp(Ops.BINARY, arg=bytes(16)).index(0)
    link = link.after(UOp.ccall(libusb.libusb_handle_events_timeout, UOp.const(0, dtypes.uint64), now.after(link)))
    look = UOp.range(4000, next(UOp.unique_num)) # a loop of only system calls lets the cpu clock down
    return link.after(UOp(Ops.NOOP).after(run.after(link, look).cfield(t.status).load()).end(look))
  link = do_while(link, poll, lambda link: run.after(link).cfield(t.status).load().eq(0xff) | bulk.after(link).cfield(t.status).load().eq(0xff))

  run, bulk = run.after(link), bulk.after(link)
  short = bulk.cfield(t.length).load().ne(bulk.cfield(t.actual_length).load())
  failed = run.cfield(t.status).load() | bulk.cfield(t.status).load() | short.cast(dtypes.uint32)
  return link.after(link.cfield(Link.err).store(failed.cast(dtypes.uint64))).sink()

def usb_start_request(link:UOp, dev:str, request:tuple[int, int], value:UOp|int, index:UOp|int, data:UOp, n:UOp) -> UOp:
  buf, t = usb_host(dev, "usb_request"), libusb.struct_libusb_control_setup
  link = mem_fields(link, buf, (t.bmRequestType, request[0]), (t.bRequest, request[1]), (t.wValue, value), (t.wIndex, index), (t.wLength, n))
  link = link.after(UOp.ccall(libc.memcpy, buf.after(link).index(t.SIZE), data, n))
  return link.after(usb_start(link, dev, "usb_run", 0, buf.getaddr(host_of()), n + t.SIZE))

@uopfunc
def usb_memory(link:UOp, dev:str, write:bool, addr:UOp, ptr:UOp, n:UOp) -> UOp: # addr: xdata, or behind the pcie
  i = UOp.range(ceildiv(n, Move.data.size), next(UOp.unique_num), dtype=dtypes.uint64)
  off = i * Move.data.size
  size = (n - off).minimum(Move.data.size)

  s, req = link.after(i), UOp.placeholder((ctypes.sizeof(Move) // 8,), dtypes.uint64, addrspace=AddrSpace.REG)
  s = mem_fields(s, req, (Move.addr, addr + off), (Move.size, size))
  if write: s = s.after(UOp.ccall(libc.memcpy, req.after(s).index(Move.data.offset // 8), ptr + off, size))
  fn = UOp.extern((), dtypes.uint64, None, to_name(dev, "tlp_write" if write else "tlp_read"))
  s = usb_start_request(s, dev, RUN, fn, ARGS, req.after(s).index(0), size + Move.data.offset)
  s = s.after(usb_wait(s, dev))

  # What it read is in its args
  if not write:
    s = usb_start_request(s, dev, READ, ARGS + Move.data.offset, 0, ptr + off, size)
    s = s.after(usb_wait(s, dev))
    s = s.after(UOp.ccall(libc.memcpy, ptr + off, usb_host(dev, "usb_request").after(s).index(libusb.struct_libusb_control_setup.SIZE), size))
  return link.after(UOp(Ops.NOOP).after(s).end(i)).sink()

@uopfunc
def usb_start_exec(link:UOp, dev:str, image:UOp, req:UOp, n:UOp, at:UOp|int=ARGS) -> UOp:
  head = UOp.placeholder((4,), dtypes.uint64, addrspace=AddrSpace.REG)
  head = head.after(UOp.ccall(libc.memcpy, head.after(link).index(0), image, 32))
  generation, size, addr, entry = [head.index(i).load() for i in range(4)]

  # The code is sent once in a generation
  bit = UOp.const(1, dtypes.uint64) << (addr - CODE) // 1024
  loaded = link.cfield(Link.generation).load().eq(generation).where(link.cfield(Link.loaded).load(), 0)
  def load(link:UOp) -> UOp:
    off = 512 * (block:=UOp.range(size // 512, next(UOp.unique_num), dtype=dtypes.uint64))
    s = usb_start_request(link.after(block), dev, LOAD, addr + off, 1, image + 32 + off, UOp.const(512, dtypes.uint64))
    return link.after(usb_wait(s, dev).end(block))
  link = UOp.cond((loaded & bit).eq(0), load, link)
  link = mem_fields(link, link, (Link.generation, generation), (Link.loaded, loaded | bit))

  return usb_start_request(link, dev, RUN, entry, at, req.index(0), n).sink()

def usb_exec(link:UOp, image:UOp, req:UOp) -> UOp:
  dev, n, at = image.arg, UOp.const(req.max_numel(), dtypes.uint64), ARGS
  if req.max_numel() > 512:
    at = UOp.alloc((req.max_numel(),), dtypes.uint8, device=dev, name="usb_args").getaddr(dev)
    link, n = link.after(usb_memory(link, dev, True, at, req.getaddr(host_of()), n)), UOp.const(0, dtypes.uint64)
  return usb_wait(link.after(usb_start_exec(link, dev, image, req, n, at)), dev)

def usb_accept(dev:str) -> UOp:
  args, s = [UOp.extern((ctypes.sizeof(t) // 4,), dtypes.uint32, dev, name) for t, name in ((Accept, "args"), (Words, "words"))]
  go, chunks, sectors, start, following = [args.cfield(getattr(Accept, name)).load() for name, _ in Accept._fields_]

  # The gpu starts, and is done with the chunks before this one
  s = mem_fields(s, s, (Words.go, go))
  begin = get_time_ms(s)
  s = do_while(s, lambda s: s, lambda s: s.cfield(Words.done).load().ne(chunks) & (get_time_ms(s) - begin < 40000))

  slots = ceildiv(sectors & 0x7fff, SLOT // 512)
  s = s.after(UOp.native("sram_arm").call(sectors.cast(dtypes.uint16).after(s), slots.cast(dtypes.uint8).after(s), start.cast(dtypes.uint8).after(s)))
  s = mem_fields(s, s, (Words.done, 0))
  return mem_fields(s, s, (Words.go, following)).sink(arg=KernelInfo("usb_accept", optimized=True))

def usb_turn(link:UOp, dev:str, accept:UOp, endpoint:int, data:UOp, n:UOp, **args) -> UOp: # a bulk in flight holds up a run
  req = UOp.placeholder((ctypes.sizeof(Accept) // 4,), dtypes.uint32, addrspace=AddrSpace.REG)
  link = mem_fields(link, req, *[(getattr(Accept, name), val) for name, val in args.items()])
  link = link.after(usb_start_exec(link, dev, accept, req.after(link), UOp.const(ctypes.sizeof(Accept), dtypes.uint64)))
  link = link.after(usb_start(link, dev, "usb_bulk", endpoint, data, n))
  return link.after(usb_wait(link, dev))

@uopfunc
def usb_copyin(link:UOp, dev:str, accept:UOp, ptr:UOp, n:UOp) -> UOp: # a turn sends a half and starts the gpu on the one before
  i = UOp.range(ceildiv(n, HALF) + 2, next(UOp.unique_num), dtype=dtypes.uint64)
  sent = i - i.minimum(1)
  before, start, end = ((x * HALF).minimum(n) for x in (sent, i, i + 1))
  s = usb_turn(link.after(i), dev, accept, 0x02, ptr + before, start - before,
               go=sent, chunks=sent, sectors=ceildiv(end - start, 512), start=(i & 1) * HALF // SLOT, following=0)
  return link.after(UOp(Ops.NOOP).after(s).end(i)).sink()

@uopfunc
def usb_copyout(link:UOp, dev:str, accept:UOp, ptr:UOp, n:UOp) -> UOp: # a turn starts the gpu on a window and takes it
  i = UOp.range(ceildiv(n, SRAM_SIZE) + 1, next(UOp.unique_num), dtype=dtypes.uint64)
  start, end = ((x * SRAM_SIZE).minimum(n) for x in (i, i + 1))
  sectors, stage = ceildiv(end - start, 512), usb_host(dev, "usb_stage").getaddr(host_of())
  s = usb_turn(link.after(i), dev, accept, 0x81, stage, sectors * 512,
               go=0, chunks=i, sectors=sectors.ne(0).where(sectors | 0x8000, 0), start=0, following=i + 1)
  s = s.after(UOp.ccall(libc.memcpy, ptr + start, stage.after(s), end - start))
  return link.after(UOp(Ops.NOOP).after(s).end(i)).sink()

def usb_submit(call:UOp, q:UOp) -> UOp:
  rows = layout_args(get_call_kernel_args(call, call.body, (q.device,)))
  size = max((o + w.dtype.itemsize for o, w in rows), default=1)
  req = patch(UOp.alloc((size,), dtypes.uint8, device=host_of(q.device), name="usb_args"), rows, bytes(size))
  return UOp.native("usb_exec").call(usb_host(q.device, "usb_link"), UOp(Ops.GETADDR, src=(call.body,), arg=q.device), req)

def usb_copy_submit(s:UOp, dst:UOp, src:UOp, q:UOp) -> UOp: # by the side that is the sram
  shim, host = ("usb_copyout", dst) if src.device == q.device else ("usb_copyin", src)
  link, accept = usb_host(q.device, "usb_link").after(*s.src[1:]), submit_on(usb_accept(q.device).call(), q.device, q.arg.name)
  return UOp.native(shim).call(link, accept, host.getaddr(host_of()), UOp.const(host.nbytes(), dtypes.uint64))

Compiled.pm_encode += PatternMatcher([
  # a program -> usb_exec
  (UPat.sink(UPat(Ops.PROGRAM).call(allow_any_len=True, name="call"), arg=KernelInfo("asm24_compute_submit")).call(UPat(name="q")), usb_submit),
  # a copy with the sram -> usb_copyin or usb_copyout
  (UPat.sink(UPat(Ops.STORE).call(UPat(name="dst"), UPat(name="src")), arg=KernelInfo("asm24_copy_submit")).call(UPat(name="q"))
   .after(allow_any_len=True, name="s"), usb_copy_submit),
  # the program that accepts a copy -> its address
  (UPat.sink(UPat(Ops.PROGRAM, name="accept").call(), arg=KernelInfo("asm24_copy_submit")).call(UPat(name="q")),
   lambda accept, q: UOp(Ops.GETADDR, src=(accept,), arg=q.device)),
])
Compiled.pm_lower["CPU"] += PatternMatcher([
  (UPat.native("usb_exec").call(UPat.var("link"), UPat.var("image"), UPat.var("req")), usb_exec),
  (UPat.native("usb_copyin").call(UPat.var("link"), UPat.var("accept"), UPat.var("ptr"), UPat.var("n")),
   lambda link, accept, ptr, n: usb_copyin(link, accept.arg, accept, ptr, n)),
  (UPat.native("usb_copyout").call(UPat.var("link"), UPat.var("accept"), UPat.var("ptr"), UPat.var("n")),
   lambda link, accept, ptr, n: usb_copyout(link, accept.arg, accept, ptr, n)),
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

    self.code, self.generation = BumpAllocator(CODE_END - CODE, base=CODE), 0
    self.images, self.cells = dict[tuple, Buffer](), dict[int, Buffer]()

    text = b"" # the calls of the firmware, as flags of the linker
    while b"\0" not in text:
      check(libusb.libusb_control_transfer(handle, *READ, FLAGS + len(text), 1, data:=(ctypes.c_ubyte * 64)(), 64, 1000))
      text += bytes(data)
    self.calls = {name: int(addr, 16) for name, addr in re.findall(r"-Wl-g_(\w+)=(\w+)", text.split(b"\0")[0].decode())}

    # what the programs link to: its memory, this machine's, and the transfers
    mem = {"args": (ctypes.sizeof(Accept), ARGS), "words": (ctypes.sizeof(Words), 0xA000 + GO), "pci_state": (ctypes.sizeof(PCIState), None),
           "usb_sram": (SRAM_SIZE, 0x200000), "usb_sys": (0x3000, 0x820000)}
    host = {name: usb_host(self.device, name).nbytes() for name in ("usb_request", "usb_stage", "usb_link")}
    bufs = {name: Buffer(self.device, n, options=BufferSpec(external_ptr=at)) for name, (n, at) in mem.items()}
    bufs |= {name: Buffer(host_of(), n, initial_value=bytes(n)) for name, n in host.items()}
    for name, kind in (("usb_run", libusb.LIBUSB_TRANSFER_TYPE_CONTROL), ("usb_bulk", libusb.LIBUSB_TRANSFER_TYPE_BULK)):
      xfer = libusb.libusb_alloc_transfer(0).contents
      xfer.dev_handle, xfer.type, xfer.timeout = handle, kind, 30000
      bufs[name] = Buffer(host_of(), ctypes.sizeof(xfer), options=BufferSpec(external_ptr=ctypes.addressof(xfer)))
    Compiled.link_bufs |= {to_name(self.device, name): owned for name, owned in {**self.calls, **bufs}.items()}
    self.error_state = bufs["usb_link"].view(8, 0)

    link, args = usb_host(self.device, "usb_link"), [UOp.variable(name, 0, 1 << 48, dtypes.uint64) for name in ("addr", "ptr", "n")]
    self.mem_read = host_link("mem_read", usb_memory(link, self.device, False, *args))
    self.mem_write = host_link("mem_write", usb_memory(link, self.device, True, *args))

class ASM24Allocator(Allocator[ASM24Device]):
  def __init__(self, dev:ASM24Device):
    super().__init__(dev)
    self.xdata, self.far, self.vram = TLSFAllocator(DATA - BUFS, base=BUFS), None, 0

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    pool, base = (self.xdata, 0) if size < FAR_SIZE else (self.far, self.vram)
    addr = options.external_ptr or base + pool.alloc(round_up(size, pool.block_size))
    return BufferStorage(addr, (pool, base), USBMMIOInterface(self.dev, addr, size))

  def _free(self, storage:BufferStorage, options:BufferSpec): storage.meta[0].free(storage.buf - storage.meta[1])
  def _map(self, buf:Buffer) -> BufferStorage: return BufferStorage(buf.host.addr)
  def _offset(self, buf:int, size:int, offset:int) -> int: return buf + offset

def usb_open(node:str, bus:int) -> tuple[dict[int, Buffer], int]: # its bars, and the device id
  Compiled.link_bufs[to_name(node, "words")].host[:] = bytes(ctypes.sizeof(Words))
  buf = Compiled.link_bufs[to_name(node, "pci_state")]
  buf.host[:] = bytes(buf.nbytes)
  host_run("pci_setup", pci_setup(UOp.extern((ctypes.sizeof(PCIState) // 4,), dtypes.uint32, node, "pci_state"), bus))
  state = PCIState.from_buffer_copy(buf.host[:])
  return {i: Buffer(node, size, options=BufferSpec(external_ptr=addr)) for i, (addr, size) in enumerate(state.bars) if size}, state.ids >> 16
