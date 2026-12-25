from __future__ import annotations
import ctypes, struct, tempfile, pathlib, re
from dataclasses import replace
from tinygrad.helpers import DEBUG, diskcache, unwrap, to_tuple, to_name, round_up, ceildiv, mv_address, system
from tinygrad.dtype import dtypes, DType, AddrSpace
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo, AxisType, uopfunc
from tinygrad.device import Device, Compiled, Allocator, Buffer, BufferSpec, BufferStorage, host_of, is_iface_usb
from tinygrad.codegen.hcq2 import patch, layout_args, get_call_kernel_args, get_enqueue_dev, get_time_ms, submit_on, pm_lift_deps
from tinygrad.renderer import Compiler
from tinygrad.renderer.cstyle import CStyleLanguage, base_rewrite
from tinygrad.runtime.autogen import libusb, libc
from tinygrad.runtime.support import c
from tinygrad.runtime.support.memory import TLSFAllocator, MMIOInterface
from tinygrad.engine.realize import LinkCtx, resolve_extern, run_linear
from extra.rtnext.support.system import pci_setup, host_link, host_run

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

READ, LOAD, RUN = 0xE4C0, 0xF440, 0xF540
CODE, CODE_END = 0x4000, 0x10000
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

def usb_copy(call:UOp, dst:UOp, src:UOp) -> UOp|None: # the kernel waits for what this machine copies to and from the sram
  if not is_iface_usb(dev:=unwrap(get_enqueue_dev(call))): return None
  out = Device.canonicalize(to_tuple(src.device)[0]) == dev
  (vram, host), node = (src, dst) if out else (dst, src), host_of(dev)
  sram, sys = UOp.extern((SRAM_SIZE,), dtypes.uint8, node, "usb_sram"), UOp.extern((0x3000 // 4,), dtypes.uint32, node, "usb_sys")
  nbytes, ptr = UOp.const(host.nbytes(), dtypes.uint64), host.getaddr(host_of())
  submit = submit_on(usb_accept(node).call(ptr, nbytes), node, "COPYOUT:0" if out else "COPYIN:0")
  return usb_copy_kernel(dev, out).call(vram.bitcast(dtypes.uint8), sram, sys, nbytes, Compiled.pm_encode.rewrite(submit))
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

def link_symbol(b:UOp) -> UOp|None:
  if on_pcie(b): return None
  symbol = UOp.native(f"L_{b.device.replace(':', '_')}__{b.arg.name}", dtype=dtypes.uint64, fmt=True).call(inline=True)
  return b.replace(op=Ops.REFPARAM, src=(b.src[0], symbol))

def link_address(g:UOp) -> UOp|None:
  b, offset = g.src[0].buffer_view
  if b.op is not Ops.EXTERN or not str(g.arg).startswith("ASM24"): return None
  cell = f"(__xdata unsigned long long*)A_{b.device.replace(':', '_')}__{b.arg.name}"
  return UOp.native(f"(*{cell}+{offset}ull)", dtype=dtypes.uint64, fmt=True).call(inline=True)

Compiled.pm_lower["ASM24"] = pm_lift_deps + PatternMatcher([
  (UPat.sink(arg=KernelInfo("do_get_time_ms")).call(UPat.var("ms")), lambda ms: UOp.native("do_get_time_ms").call(ms.index(0))),
  (UPat(Ops.CALL, src=(UPat(Ops.SINK),), allow_any_len=True, name="call"), link_args),
  (UPat(Ops.EXTERN, name="b"), link_symbol),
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

@diskcache
def sdcc(files:tuple[tuple[str, bytes], ...], flags:str, out:tuple[str, ...]) -> tuple[bytes, ...]:
  with tempfile.TemporaryDirectory() as d:
    for name, data in files: pathlib.Path(d, name).write_bytes(data)
    log = system(f"{SDCC} {flags}", cwd=d)
    if "?ASlink" in log: raise RuntimeError(f"sdcc failed: {log}")
    return tuple(pathlib.Path(d, name).read_bytes() for name in out)

class SDCCCompiler(Compiler):
  def compile(self, src:str) -> bytes: return sdcc((("p.c", src.encode()),), "-c p.c -o p.rel", ("p.rel",))[0]

class SDCCRenderer(CStyleLanguage): # an int is 16 bits
  packed_args, supports_float4, compiler, inline_prefix = True, False, SDCCCompiler(), " "
  type_map = {**CStyleLanguage.type_map, dtypes.bool: "_Bool", dtypes.i32: "long", dtypes.u32: "unsigned long",
              dtypes.i64: "long long", dtypes.u64: "unsigned long long"}
  string_rewrite = PatternMatcher([ # a pointer is 2 bytes
    (UPat(Ops.CALL, src=(UPat(Ops.NATIVE, name="fn"),), allow_any_len=True, name="x"), lambda ctx,x,fn:
     None if fn.arg.fmt else f"{fn.arg.code}({', '.join(ctx[a] for a in x.src[1:])})" + (";" if x.dtype is dtypes.void else "")),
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
    externs = [f"extern __xdata unsigned char {sym}[];" for sym in sorted(set(re.findall(r"\b[LA]_\w+", "\n".join(kernel + (prefix or [])))))]
    natives = {u.body.arg.code: u for u in uops if u.op is Ops.CALL and u.body.op is Ops.NATIVE and not u.body.arg.fmt}
    externs += [f"extern {self.render_dtype(u.dtype)} {fn}({', '.join(map(self.render_type, u.src[1:]))});" for fn, u in natives.items()]
    return super().render_kernel(function_name, kernel, bufs, uops, externs + [x for x in prefix or [] if not x.startswith("extern")])

# *** programs

def usb_symbol(dev:ASM24Device, sym:str) -> int:
  if (fn:=Compiled.pm_link.rewrite(UOp(Ops.GETADDR, src=(UOp.native(sym),), arg="ASM24"))) is not None: return fn.val
  node, name = sym[2:].split("__")
  addr = resolve_extern(LinkCtx([]), UOp.extern((1,), dtypes.uint8, node.replace("_", ":"), name)).getaddr(dev.device).val
  if sym[0] == "L": return addr
  if addr not in dev.cells: dev.cells[addr] = Buffer(dev.device, 8, initial_value=struct.pack('<Q', addr))
  return dev.cells[addr]._buf

def usb_image(dev:ASM24Device, name:str, obj:bytes) -> Buffer:
  if (key:=(dev.generation, obj)) in dev.images: return dev.images[key]
  rel = obj.decode()
  symbols = [f"-Wl-g_{sym}={usb_symbol(dev, sym):#x}" for sym in sorted(set(re.findall(r"S _(\w+) Ref", rel)))] # an unused one fails the link

  code_size = round_up(sum(int(size, 16) for size in re.findall(r"^A \w+ size (\w+) flags 20", rel, re.M)), 1024)
  if dev.code + code_size > CODE_END: dev.code, dev.generation = CODE, dev.generation + 1
  memory = f"--code-loc {dev.code:#x} --code-size {CODE_END - dev.code:#x} --xram-loc {DATA:#x} --xram-size {STACK - DATA:#x}"
  flags = f"--nostdlib {memory} --data-loc 0x43 --iram-size 0x80 -Wl-bBSEG=2 {' '.join(symbols)} p.rel -o p.ihx"
  ihx, linker_map = sdcc((("p.rel", obj), ("p.lst", b'')), flags, ("p.ihx", "p.map")) # it wants a .lst
  entry = int(unwrap(re.search(rf"^C:\s+([0-9A-F]{{8}})\s+_{name}\s", linker_map.decode(), re.M)).group(1), 16)
  if DEBUG >= 2: print(f"8051: {name} is {code_size} bytes of code at {dev.code:#x}")

  image = bytearray(struct.pack('<4Q', dev.generation, code_size, dev.code, entry) + bytes(code_size))
  for line in ihx.decode().splitlines():
    if line[7:9] == "00": image[(off:=32 + int(line[3:7], 16) - dev.code):off + int(line[1:3], 16)] = bytes.fromhex(line[9:-2])
  dev.code += code_size
  return dev.images.setdefault((dev.generation, obj), Buffer(host_of(), len(image), initial_value=image))

Compiled.pm_link += PatternMatcher([
  (UPat.native("tlp_r4").f(Ops.GETADDR, arg="ASM24"), lambda:            UOp.const(0x2000, dtypes.uint64)),
  (UPat.native("tlp_r8").f(Ops.GETADDR, arg="ASM24"), lambda:            UOp.const(0x2003, dtypes.uint64)),
  (UPat.native("tlp_w4").f(Ops.GETADDR, arg="ASM24"), lambda:            UOp.const(0x2006, dtypes.uint64)),
  (UPat.native("tlp_w8").f(Ops.GETADDR, arg="ASM24"), lambda:            UOp.const(0x2009, dtypes.uint64)),
  (UPat.native("tlp_copy").f(Ops.GETADDR, arg="ASM24"), lambda:          UOp.const(0x200C, dtypes.uint64)),
  (UPat.native("tlp_move").f(Ops.GETADDR, arg="ASM24"), lambda:          UOp.const(0x200F, dtypes.uint64)),
  (UPat.native("memcpy").f(Ops.GETADDR, arg="ASM24"), lambda:            UOp.const(0x2012, dtypes.uint64)),
  (UPat.native("pread").f(Ops.GETADDR, arg="ASM24"), lambda:             UOp.const(0x2015, dtypes.uint64)),
  (UPat.native("pwrite").f(Ops.GETADDR, arg="ASM24"), lambda:            UOp.const(0x2018, dtypes.uint64)),
  (UPat.native("usleep").f(Ops.GETADDR, arg="ASM24"), lambda:            UOp.const(0x201B, dtypes.uint64)),
  (UPat.native("do_get_time_ms").f(Ops.GETADDR, arg="ASM24"), lambda:    UOp.const(0x201E, dtypes.uint64)),
  (UPat.native("sram_arm").f(Ops.GETADDR, arg="ASM24"), lambda:          UOp.const(0x2021, dtypes.uint64)),
  (UPat.native("tlp_read").f(Ops.GETADDR, arg="ASM24"), lambda:          UOp.const(0x2024, dtypes.uint64)),
  (UPat.native("tlp_write").f(Ops.GETADDR, arg="ASM24"), lambda:         UOp.const(0x2027, dtypes.uint64)),
  (UPat.native("__sdcc_xpush_regs").f(Ops.GETADDR, arg="ASM24"), lambda: UOp.const(0x202A, dtypes.uint64)),
  (UPat.native("__sdcc_xpop_regs").f(Ops.GETADDR, arg="ASM24"), lambda:  UOp.const(0x202D, dtypes.uint64)),
  (UPat.native("_mullong").f(Ops.GETADDR, arg="ASM24"), lambda:          UOp.const(0x2030, dtypes.uint64)),
  (UPat.native("spx").f(Ops.GETADDR, arg="ASM24"), lambda:               UOp.const(0x3D, dtypes.uint64)),
  (UPat.native("bpx").f(Ops.GETADDR, arg="ASM24"), lambda:               UOp.const(0x3E, dtypes.uint64)),
  (UPat.native("bp").f(Ops.GETADDR, arg="ASM24"), lambda:                UOp.const(0x3F, dtypes.uint64)),
])

def link_program(g:UOp, prg:UOp) -> UOp|None:
  if not g.arg.startswith("ASM24"): return None
  image = usb_image(Device[g.arg], prg.src[0].arg.function_name, prg.src[3].arg)
  return UOp.const(image.host.addr, dtypes.uint64)
Compiled.pm_link = PatternMatcher([(UPat(Ops.PROGRAM, name="prg").f(Ops.GETADDR, name="g"), link_program)]) + Compiled.pm_link

# *** 3. 8051 -> host

HOST = {"usb_run": ((16,), dtypes.uint32), "usb_bulk": ((16,), dtypes.uint32), "usb_request": ((520,), dtypes.uint8),
        "usb_stage": ((SRAM_SIZE,), dtypes.uint8), "usb_link": ((3,), dtypes.uint64)}

def usb_host(dev:str, name:str) -> UOp: return UOp.extern(*HOST[name], host_of(), to_name(dev, name))

@uopfunc
def usb_start(link:UOp, dev:str, name:str, endpoint:int, data:UOp, n:UOp) -> UOp:
  xfer, t = usb_host(dev, name), libusb.struct_libusb_transfer
  def submit(link:UOp) -> UOp:
    fields = [(xfer.after(link).cfield(field), val) for field, val in ((t.endpoint, endpoint), (t.buffer, data), (t.length, n))]
    filled = xfer.after(*[field.store(UOp.const(val, field.dtype)) for field, val in fields])
    rc = UOp.ccall(libusb.libusb_submit_transfer, filled.index(0))
    status = (rc < 0).where(UOp.const(1, dtypes.uint32), UOp.const(0xff, dtypes.uint32))
    return link.after(xfer.after(link).cfield(t.status).store(status))
  return UOp.cond(link.index(0).load().eq(0) & n.ne(0), submit, link).sink()

@uopfunc
def usb_wait(link:UOp, dev:str) -> UOp:
  run, bulk = [(xfer:=usb_host(dev, name)).replace(arg=replace(xfer.arg, volatile=True)) for name in ("usb_run", "usb_bulk")]
  t = libusb.struct_libusb_transfer

  loop = UOp.loop(next(UOp.unique_num), link)
  events = UOp.ccall(libusb.libusb_handle_events_timeout, UOp.const(0, dtypes.uint64), UOp(Ops.BINARY, arg=bytes(16)).index(0).after(loop))
  look = UOp.range(4000, next(UOp.unique_num)) # a loop of only system calls lets the cpu clock down
  looked = UOp(Ops.NOOP).after(run.after(events, look).cfield(t.status).load()).end(look)
  pending = [xfer.after(looked).cfield(t.status).load().eq(0xff) for xfer in (run, bulk)]
  over = events.backedge(loop, pending[0] | pending[1])

  run, bulk = run.after(over), bulk.after(over)
  short = bulk.cfield(t.length).load().ne(bulk.cfield(t.actual_length).load())
  failed = run.cfield(t.status).load() | bulk.cfield(t.status).load() | short.cast(dtypes.uint32)
  return link.after(over).index(0).store(failed.cast(dtypes.uint64)).sink()

def usb_start_request(link:UOp, dev:str, request:int, value:UOp|int, index:UOp|int, data:UOp, n:UOp) -> UOp:
  buf = usb_host(dev, "usb_request").after(link)
  setup = buf.bitcast(dtypes.uint64).index(0).store(UOp.const(request, dtypes.uint64) | value << 16 | index << 32 | n << 48)
  filled = UOp.ccall(libc.memcpy, buf.after(setup).index(8), data, n)
  return link.after(usb_start(link.after(filled), dev, "usb_run", 0, buf.getaddr(host_of()), n + 8))

@uopfunc
def usb_memory(link:UOp, dev:str, write:bool, addr:UOp, ptr:UOp, n:UOp) -> UOp: # addr: xdata, or behind the pcie
  off = 496 * (i:=UOp.range(ceildiv(n, 496), next(UOp.unique_num), dtype=dtypes.uint64))
  size = (n - off).minimum(496)

  req = UOp.placeholder((64,), dtypes.uint64, addrspace=AddrSpace.REG)
  req = req.after(req.after(i).index(0).store(addr + off), req.after(i).index(1).store(size))
  if write: req = req.after(UOp.ccall(libc.memcpy, req.index(2), ptr + off, size))
  fn = UOp(Ops.GETADDR, src=(UOp.native("tlp_write" if write else "tlp_read"),), arg="ASM24")
  step = usb_start_request(link.after(i), dev, RUN, fn, ARGS, req.index(0), size + 16)
  if not write:
    step = usb_start_request(step.after(usb_wait(step, dev)), dev, READ, ARGS + 16, 0, ptr + off, size)
    step = step.after(UOp.ccall(libc.memcpy, ptr + off, usb_host(dev, "usb_request").after(usb_wait(step, dev)).index(8), size))
  return link.after(usb_wait(step, dev).end(i)).sink()

@uopfunc
def usb_start_exec(link:UOp, dev:str, image:UOp, req:UOp, n:UOp, at:UOp|int=ARGS) -> UOp:
  head = UOp.placeholder((4,), dtypes.uint64, addrspace=AddrSpace.REG)
  read = UOp.ccall(libc.memcpy, head.after(link).index(0), image, 32)
  generation, nbytes, code, entry = (head.after(read).index(i).load() for i in range(4))

  bit = UOp.const(1, dtypes.uint64) << (code - CODE) // 1024
  loaded = link.index(1).load().eq(generation).where(link.index(2).load(), 0)
  def load(link:UOp) -> UOp:
    off = 512 * (block:=UOp.range(nbytes // 512, next(UOp.unique_num), dtype=dtypes.uint64))
    sent = usb_start_request(link.after(block), dev, LOAD, code + off, 1, image + 32 + off, UOp.const(512, dtypes.uint64))
    return link.after(usb_wait(sent, dev).end(block))
  link = UOp.cond((loaded & bit).eq(0), load, link)
  link = link.after(link.index(1).store(generation), link.index(2).store(loaded | bit))

  return usb_start_request(link, dev, RUN, entry, at, req.index(0), n).sink()

def usb_exec(link:UOp, image:UOp, req:UOp) -> UOp:
  dev, n, at = image.arg, UOp.const(req.max_numel(), dtypes.uint64), ARGS
  if req.max_numel() > 512:
    at = UOp.alloc((req.max_numel(),), dtypes.uint8, device=dev, name="usb_args").getaddr(dev)
    link, n = link.after(usb_memory(link, dev, True, at, req.getaddr(host_of()), n)), UOp.const(0, dtypes.uint64)
  return usb_wait(link.after(usb_start_exec(link, dev, image, req, n, at)), dev)

def usb_accept(dev:str) -> UOp: # bit 15 of the sectors: to the host
  args, words = UOp.extern((5,), dtypes.uint32, dev, "args"), UOp.extern((2,), dtypes.uint32, dev, "words")
  go, chunks, sectors, start, following = (args.index(i).load() for i in range(5))
  words = words.after(words.index(0).store(go))

  loop = UOp.loop(next(UOp.unique_num), words, begin:=get_time_ms(words))
  done = words.after(loop).index(1).load()
  waited = done.backedge(loop, done.ne(chunks) & (get_time_ms(done) - begin < 40000))

  arm = (sectors.cast(dtypes.uint16), ceildiv(sectors & 0x7fff, SLOT // 512).cast(dtypes.uint8), start.cast(dtypes.uint8))
  words = words.after(UOp.native("sram_arm").call(*[x.after(waited) for x in arm]))
  words = words.after(words.index(1).store(0))
  return words.index(0).store(following).sink(arg=KernelInfo("usb_accept", optimized=True))

def usb_turn(link:UOp, dev:str, accept:UOp, args:tuple[UOp|int, ...], endpoint:int, data:UOp, n:UOp) -> UOp: # a bulk in flight holds up a run
  req = UOp.placeholder((len(args),), dtypes.uint32, addrspace=AddrSpace.REG)
  req = req.after(*[req.after(link).index(i).store(UOp.const(arg, dtypes.uint32)) for i, arg in enumerate(args)])
  link = link.after(usb_start_exec(link, dev, accept, req, UOp.const(len(args) * 4, dtypes.uint64)))
  return usb_wait(link.after(usb_start(link, dev, "usb_bulk", endpoint, data, n)), dev)

@uopfunc
def usb_copyin(link:UOp, dev:str, accept:UOp, ptr:UOp, n:UOp) -> UOp:
  i = UOp.range(ceildiv(n, HALF) + 2, next(UOp.unique_num), dtype=dtypes.uint64)
  sent = i - i.minimum(1)
  before, start, end = ((x * HALF).minimum(n) for x in (sent, i, i + 1))

  args = (sent, sent, ceildiv(end - start, 512), (i & 1) * HALF // SLOT, 0)
  return link.after(usb_turn(link.after(i), dev, accept, args, 0x02, ptr + before, start - before).end(i)).sink()

@uopfunc
def usb_copyout(link:UOp, dev:str, accept:UOp, ptr:UOp, n:UOp) -> UOp:
  i = UOp.range(ceildiv(n, SRAM_SIZE) + 1, next(UOp.unique_num), dtype=dtypes.uint64)
  start, end = ((x * SRAM_SIZE).minimum(n) for x in (i, i + 1))
  sectors = ceildiv(end - start, 512)

  args, stage = (0, i, sectors.ne(0).where(sectors | 0x8000, 0), 0, i + 1), usb_host(dev, "usb_stage").getaddr(host_of())
  turn = usb_turn(link.after(i), dev, accept, args, 0x81, stage, sectors * 512)
  taken = UOp.ccall(libc.memcpy, ptr + start, stage.after(turn), end - start)
  return link.after(UOp(Ops.NOOP).after(taken).end(i)).sink()

def usb_take_copies(call:UOp) -> UOp|None: # this machine's half of a copy goes along with the call
  kernels = [u for u in call.body.toposort(enter_calls=True) if u.op is Ops.CALL and u.body.op is Ops.PROGRAM and u.src[-1].op is Ops.CALL]
  return call.replace(src=(call.body, *[u.src[-1] for u in kernels])) if kernels else None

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
  (UPat.sink(UPat(Ops.PROGRAM, name="accept").call(UPat.var("ptr"), UPat.var("n")), arg=KernelInfo("asm24_copyin_submit")).call(UPat(name="q")),
   lambda accept, ptr, n, q: UOp.native("usb_copyin").call(usb_host(q.device, "usb_link"), UOp(Ops.GETADDR, src=(accept,), arg=q.device), ptr, n)),
  (UPat.sink(UPat(Ops.PROGRAM, name="accept").call(UPat.var("ptr"), UPat.var("n")), arg=KernelInfo("asm24_copyout_submit")).call(UPat(name="q")),
   lambda accept, ptr, n, q: UOp.native("usb_copyout").call(usb_host(q.device, "usb_link"), UOp(Ops.GETADDR, src=(accept,), arg=q.device), ptr, n)),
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

    self.code, self.generation = CODE, 0
    self.images, self.cells = dict[tuple, Buffer](), dict[int, Buffer]()

    mem = {"args": (20, ARGS), "words": (8, 0xA000 + GO), "usb_sram": (SRAM_SIZE, 0x200000), "usb_sys": (0x3000, 0x820000), "pci_rows": (104, None)}
    Compiled.link_bufs |= {to_name(self.device, k): Buffer(self.device, n, options=BufferSpec(external_ptr=at)) for k, (n, at) in mem.items()}
    host = {k: Buffer(host_of(), n:=usb_host(self.device, k).nbytes(), initial_value=bytes(n)) for k in ("usb_request", "usb_stage", "usb_link")}
    Compiled.link_bufs |= {to_name(self.device, k): buf for k, buf in host.items()}
    self.error_state = host["usb_link"].view(8, 0)
    for name, kind in (("usb_run", libusb.LIBUSB_TRANSFER_TYPE_CONTROL), ("usb_bulk", libusb.LIBUSB_TRANSFER_TYPE_BULK)):
      xfer = libusb.libusb_alloc_transfer(0).contents
      xfer.dev_handle, xfer.type, xfer.timeout = handle, kind, 30000
      Compiled.link_bufs[to_name(self.device, name)] = Buffer(host_of(), ctypes.sizeof(xfer), options=BufferSpec(external_ptr=ctypes.addressof(xfer)))

    link, args = usb_host(self.device, "usb_link"), [UOp.variable(name, 0, 1 << 48, dtypes.uint64) for name in ("addr", "ptr", "n")]
    self.mem_read = host_link(host_of(), "mem_read", usb_memory(link, self.device, False, *args))
    self.mem_write = host_link(host_of(), "mem_write", usb_memory(link, self.device, True, *args))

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

def usb_open(node:str, bus:int) -> tuple[dict[int, Buffer], int]:
  rows = Compiled.link_bufs[to_name(node, "pci_rows")]
  rows.host[:] = bytes(104)
  host_run(node, "pci_setup", pci_setup(UOp.extern((26,), dtypes.uint32, node, "pci_rows"), bus))
  *words, ids = rows.host.view(fmt='Q')[:]
  bars = {i: Buffer(node, size, options=BufferSpec(external_ptr=addr)) for i, (addr, size) in enumerate(zip(words[::2], words[1::2])) if size}
  Compiled.link_bufs[to_name(node, "words")].host[:] = bytes(8)
  return bars, ids >> 16
