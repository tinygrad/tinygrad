from __future__ import annotations
import ctypes, struct, tempfile, pathlib, re, functools
from typing import cast
from dataclasses import replace
from tinygrad.helpers import DEV, unwrap, to_tuple, to_name, round_up, ceildiv, mv_address, system
from tinygrad.dtype import dtypes, DType, AddrSpace
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo, NativeInfo, AxisType, uopfunc
from tinygrad.device import Device, Compiled, Allocator, Buffer, BufferSpec, BufferStorage, host_of, is_iface_usb
from tinygrad.codegen.hcq2 import patch, copy_bytes, layout_args, get_call_kernel_args, get_enqueue_dev, get_time_ms, compile_on, submit_on
from tinygrad.renderer import Compiler
from tinygrad.renderer.cstyle import CStyleLanguage, base_rewrite
from tinygrad.runtime.autogen import libusb, libc
from tinygrad.runtime.support.memory import BumpAllocator, TLSFAllocator, MMIOInterface
from tinygrad.engine.realize import LinkCtx, resolve_extern, run_linear
from tinygrad.runtime.support.system import PCIState, pci_setup, host_link, mem_load, mem_store

Device.get_class(host_of()) # brings the stock usb rules: these go in front of them

# *** firmware

READ, LOAD, RUN = 0xE4C0, 0xF440, 0xF540 # request and type of a control transfer
CTRL, ARGS, FAR_SIZE = 512, 0x5E00, 0x1000 # bytes of a control transfer, where the args of a program are, memory from this size on is vram
GPU_BUS = 4 # behind the bridges

# *** 1. copies: vram <-> sram

SRAM_SIZE, HALF, GO = 0x80000, 0x40000, 0x800 # GO: in sys, the xdata 0xA000 of the 8051
ASM24_MEM_SEGS = {"args": (24, ARGS), "words": (12, 0xA000 + GO), "pci_state": (ctypes.sizeof(PCIState), None),
                  "sram": (SRAM_SIZE, 0x200000), "sys": (0x3000, 0x820000)}
def usb_mem(node:str, name:str, dt:DType=dtypes.uint32) -> UOp: return UOp.extern((ASM24_MEM_SEGS[name][0] // dt.itemsize,), dt, node, name)

def usb_create_copy_kernel(dev:str, out:bool) -> UOp:
  vram, sram = UOp.param(0, dtypes.uint8, 1 << 40, dev), UOp.param(1, dtypes.uint8, SRAM_SIZE, dev)
  sys = UOp.param(2, dtypes.uint32, ASM24_MEM_SEGS["sys"][0] // 4, dev, volatile=True)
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

  rows = [(0x200C, UOp.const(0))] * out + [(GO, UOp.const(0)), (GO + 4, n + 1)] # 0x200C: the sram can be sent
  for off, val in rows:
    done = sys.after(done).index(UOp.const(off // 4).valid(first)).store(val.cast(dtypes.uint32)).barrier(arg="system")
  return done.barrier().end(n, lane).sink(arg=KernelInfo("usb_copyout" if out else "usb_copyin", opts_to_apply=()))

def usb_split_copy(call:UOp, dst:UOp, src:UOp) -> UOp|None:
  if dst.device == src.device or not is_iface_usb(dev:=unwrap(get_enqueue_dev(call))): return None

  out, node, nbytes = Device.canonicalize(to_tuple(src.device)[0]) == dev, host_of(dev), dst.nbytes()
  sram, sys = usb_mem(node, "sram", dtypes.uint8), usb_mem(node, "sys")
  vram, copy = (src, copy_bytes(dst, sram, nbytes)) if out else (dst, copy_bytes(sram, src, nbytes))
  kernel = usb_create_copy_kernel(dev, out).call(vram.bitcast(dtypes.uint8), sram, sys, UOp.const(nbytes, dtypes.uint64))
  return UOp(Ops.LINEAR, src=(kernel, copy))
Compiled.pm_prep = PatternMatcher([(UPat(Ops.STORE).call(UPat(name="dst"), UPat(name="src"), name="call"), usb_split_copy)]) + Compiled.pm_prep

# *** usb lib

XDATA = UOp.param(0, dtypes.uint8, 0x10000, volatile=True).replace(op=Ops.REFPARAM, src=(UOp.const(0x10000), UOp.const(0, dtypes.uint64)))

def xdata_get(s:UOp, reg:int, size:int=1) -> UOp: # big endian
  vals = [XDATA.after(s).index(reg + i).load() for i in range(size)]
  return vals[0] if size == 1 else sum(val.cast(dtypes.uint32) << 8 * (size - 1 - i) for i, val in enumerate(vals))

def xdata_set(s:UOp, *rows:tuple[int, int, UOp|int]) -> UOp: # register, bytes and value, big endian
  for reg, size, val in rows:
    for i in range(size): s = s.after(XDATA.after(s).index(reg + i).store(UOp.const(val >> 8 * (size - 1 - i), dtypes.uint8)))
  return s

def fw_call(name:str, *args:UOp, dtype:DType=dtypes.void) -> UOp: # a function of the firmware
  return UOp.native(None, dtype=dtype).call(UOp.native(name, dtype=dtypes.uint64, fmt=True).call(inline=True), *args)

@uopfunc
def timer_ms(ms:UOp) -> UOp: # timer 0 runs a ms at a time, a poll counts the one that ran out
  words, clock = XDATA.bitcast(dtypes.uint32), (0xA000 + GO + 8) // 4
  def tick(s:UOp) -> UOp:
    s = xdata_set(s, (0xCC11, 1, 4), (0xCC11, 1, 2), (0xCC10, 1, xdata_get(s, 0xCC10) & 0xf8 | 4), (0xCC12, 2, 2), (0xCC11, 1, 1))
    s, now = mem_load(s, words, clock)
    return mem_store(s, words, clock, now + 1)
  s = UOp.cond((xdata_get(ms, 0xCC11) & 3).ne(1), tick, ms)
  return ms.index(0).store(mem_load(s, words, clock)[1]).sink()

@uopfunc
def timer_sleep(ms:UOp) -> UOp:
  loop = UOp.loop(next(UOp.unique_num), start:=get_time_ms(ms))
  return (now:=get_time_ms(loop)).backedge(loop, now - start < ms).sink()

@uopfunc
def tlp_memcpy(dst:UOp, src:UOp|None, n:UOp) -> UOp: # of whole dwords, zeros without a src
  i, j = UOp.range(ceildiv(n, 256), next(UOp.unique_num), dtype=dtypes.uint32), UOp.range(64, next(UOp.unique_num), dtype=dtypes.int)
  off, size = (i * 256).cast(dtypes.uint64), (i < n // 256).where(256, n % 256).cast(dtypes.uint16)
  block = UOp.placeholder((64,), dtypes.uint32, addrspace=AddrSpace.REG).after(i)
  block = block.after(block.index(j).store(0).end(j) if src is None else fw_call("tlp_read", src + off, block.index(0), size))
  return fw_call("tlp_write", dst + off, block.index(0), size).end(i).sink()

@uopfunc
def tlp_config(fmt:UOp, bus:UOp, word:UOp, n:UOp, off:UOp) -> UOp: # the first n bytes of a dword, a read that fails is all ones
  enabled, addr = (UOp.const(1, dtypes.uint8) << n.cast(dtypes.uint8)) - 1, bus.cast(dtypes.uint32) << 24 | off.cast(dtypes.uint32)
  s = xdata_set(word, (0xB210, 1, fmt + bus.ne(0).cast(dtypes.uint8)), (0xB217, 1, enabled), (0xB218, 4, addr), (0xB21C, 4, 0),
                      (0xB220, 4, word.index(0).load()), (0xB296, 1, 7), (0xB254, 1, 0x0F))

  loop = UOp.loop(next(UOp.unique_num), begin:=get_time_ms(s))
  status = xdata_get(loop, 0xB296) & 3
  s = s.after(status.backedge(loop, status.eq(0) & (get_time_ms(status) - begin < 100)))
  answered = (xdata_get(s, 0xB296) & 3).eq(2) & (xdata_get(s, 0xB22A) & 0xE0).eq(0)
  return word.after(s).index(0).store(answered.where(xdata_get(s, 0xB220, 4), 0xffffffff)).sink()

@uopfunc
def tlp_access(dev:str, write:bool, addr:UOp, n:UOp) -> UOp: # of gpu memory, the data is behind its args
  return fw_call("tlp_write" if write else "tlp_read", addr, usb_mem(dev, "args", dtypes.uint64).index(2), n.cast(dtypes.uint16)).sink()

# *** 2. gpu -> 8051

def on_pcie(b:UOp) -> bool:
  if (p:=b.buf_uop).device is None: return False
  return p.max_numel() * p.dtype.itemsize >= FAR_SIZE if (dev:=to_tuple(p.device)[0]).startswith("ASM24") else is_iface_usb(dev)

def tlp_addr(p:UOp) -> UOp: # of an index
  dev = to_tuple(p.device)[0]
  return p.src[0].getaddr(dev if dev.startswith("ASM24") else host_of(dev)) + p.src[1].cast(dtypes.uint64) * p.dtype.itemsize

def to_symbol(b:UOp) -> UOp: # its symbol is near memory, or a cell with the address of far memory
  symbol = UOp.native(to_name(b.device, b.arg.name), dtype=dtypes.uint64, fmt=True).call(inline=True)
  return b.replace(op=Ops.REFPARAM, src=(b.src[0], symbol))

def symbol_address(g:UOp) -> UOp|None:
  b, offset = g.src[0].buffer_view
  if b.op is Ops.REFPARAM: return b.src[1] + offset # a bar, at the address the state has
  if b.op is not Ops.EXTERN: return None
  return to_symbol(b).bitcast(dtypes.uint64).index(0).load() + offset

Compiled.pm_lower["ASM24"] = PatternMatcher([
  (UPat.sink(arg=KernelInfo("do_get_time_ms")).call(UPat.var("ms")), lambda ms: timer_ms(ms)),
  (UPat.native("usleep").call(UPat.var("us")), lambda us: timer_sleep(UOp.const(ceildiv(us.without_after.val, 1000), dtypes.uint32).after(us))),
  (UPat.native("pread").call(allow_any_len=True, name="call"), lambda call: tlp_config(UOp.const(0x04, dtypes.uint8), *call.src[1:])),
  (UPat.native("pwrite").call(allow_any_len=True, name="call"), lambda call: tlp_config(UOp.const(0x44, dtypes.uint8), *call.src[1:])),
  (UPat(Ops.EXTERN, name="b"), lambda b: None if on_pcie(b) else to_symbol(b)),
  (UPat(Ops.GETADDR, name="g"), symbol_address),
  (UPat.native("memcpy").call(UPat(Ops.INDEX, name="dst"), UPat.var("src"), UPat.var("n")), lambda dst, src, n:
   tlp_memcpy(tlp_addr(dst), tlp_addr(src), n.cast(dtypes.uint32)) if on_pcie(src) else
   fw_call("tlp_write", tlp_addr(dst), src, n.cast(dtypes.uint16))),
  (UPat.native("memset").call(UPat(Ops.INDEX, name="dst"), UPat.const(0).cast(), UPat.var("n")),
   lambda dst, n: tlp_memcpy(tlp_addr(dst), None, n.cast(dtypes.uint32))),
  (UPat.var("b").index(UPat(Ops.STACK, name="idxs")).store(UPat(Ops.STACK, name="vals")), lambda b, idxs, vals:
   UOp.group(*[b.index(idx).store(val) for idx, val in zip(idxs.src, vals.src)])),
  (UPat(Ops.INDEX, name="p").store(UPat(dtype=dtypes.uint64, name="v")), lambda p, v: # the low half first
   fw_call("tlp_write", tlp_addr(p), UOp.placeholder((1,), dtypes.uint64, addrspace=AddrSpace.REG).index(0).set(v).index(0),
           UOp.const(8, dtypes.uint16)) if on_pcie(p) else None),
  (UPat(Ops.INDEX, name="p").load(dtype=dtypes.uint64), lambda p: (val:=UOp.placeholder((1,), dtypes.uint64, addrspace=AddrSpace.REG)).after(
   fw_call("tlp_read", tlp_addr(p), val.index(0), UOp.const(8, dtypes.uint16))).index(0).load() if on_pcie(p) else None),
  (UPat(Ops.INDEX, name="p").store(UPat.var("v")), lambda p, v: fw_call(f"tlp_w{p.dtype.itemsize}", tlp_addr(p), v) if on_pcie(p) else None),
  (UPat(Ops.INDEX, name="p").load(), lambda p: fw_call(f"tlp_r{p.dtype.itemsize}", tlp_addr(p), dtype=p.dtype) if on_pcie(p) else None),
])

# *** sdcc

class SDCCCompiler(Compiler):
  def compile(self, src:str) -> bytes:
    # The stack is 155 bytes, no pass may spill
    flags = "-mmcs51 --model-large --stack-auto --xstack --std-c2x --nogcse --noinvariant -Dinline="
    with tempfile.TemporaryDirectory() as d:
      pathlib.Path(d, "p.c").write_text(src)
      system(f"sdcc {flags} -c p.c -o p.rel", cwd=d)
      return pathlib.Path(d, "p.rel").read_bytes()

class SDCCRenderer(CStyleLanguage): # an int is 16 bits
  packed_args, supports_float4, compiler, inline_prefix = True, False, SDCCCompiler("compile_sdcc"), " "
  type_map = {**CStyleLanguage.type_map, dtypes.i32: "long", dtypes.u32: "unsigned long", dtypes.i64: "long long", dtypes.u64: "unsigned long long"}
  string_rewrite = PatternMatcher([
    (UPat(Ops.RANGE, src=(UPat(dtype=dtypes.bool, name="c").cast().or_after(),)), lambda ctx,c: f"if ({ctx[c]}) {{"),
    (UPat(Ops.LOAD, dtypes.uint64, src=(UPat(Ops.INDEX, name="i"),), name="x"), lambda ctx,x,i: # by halves: 8 bytes do not fit the stack
     f"((__xdata unsigned long*){ctx[i]})[0]; ((__xdata unsigned long*)&{ctx[x]})[1] = ((__xdata unsigned long*){ctx[i]})[1]"
     if i.addrspace is AddrSpace.GLOBAL else None),
    (UPat(Ops.BINARY, name="x"), lambda ctx,x: # nothing runs the initializers of a loaded program
     f"static unsigned char {ctx[x]}[{len(x.arg)}]; for (int i = 0; i < {len(x.arg)}; i++) "
     f'{ctx[x]}[i] = "' + "".join(f"\\x{b:02x}" for b in x.arg) + '"[i];'),
    (UPat.var("x") * UPat.cvar("c").or_casted(), lambda ctx,x,c: # by shifts: a product is a call into the library of sdcc
     f"({'-' * (c.val < 0)}({'+'.join(f'({ctx[x]}<<{i})' for i in range(64) if abs(c.val) >> i & 1)}))"),
  ]) + base_rewrite
  def _render_dtype(self, *args, **kwargs) -> str:
    return f"__xdata {rendered}" if (rendered:=super()._render_dtype(*args, **kwargs)).endswith("*") else rendered
  def render_buffer(self, x:UOp): return f"static {super().render_buffer(x)}"
  def render_local(self, u:UOp, val:str) -> str: return f"static {self.render_type(u)} {self[u]}; {self[u]} = {val}" # the stack is small
  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None) -> str:
    linked = {f"extern __xdata unsigned char {u.src[1].body.arg.code}[];" for u in uops if u.op is Ops.REFPARAM and u.src[1].op is Ops.CALL}
    calls = {u.src[1].body.arg.code: u for u in uops if u.op is Ops.CALL and u.body.arg == NativeInfo(None)}
    externs = [f"extern {self.render_type(u)} {name}({', '.join(map(self.render_type, u.src[2:]))});" for name, u in calls.items()]
    return super().render_kernel(function_name, kernel, bufs, uops, sorted(linked) + externs + (prefix or []))

# *** programs

FW_SYMS = {"spx": 0x18, "bpx": 0x19, "bp": 0x1A, "tlp_r4": 0x20, "tlp_w4": 0x23, "tlp_write": 0x26, "tlp_read": 0x29} # fixed in its crt0.s

def link_symbols(dev:ASM24Device, prg:UOp) -> dict[str, int]:
  linked = {u.src[1].body.arg.code: u for u in prg.toposort(enter_calls=True) if u.op is Ops.REFPARAM and u.src[1].op is Ops.CALL}
  addrs = {sym: resolve_extern(LinkCtx([]), u.replace(op=Ops.EXTERN, src=u.src[:1])).getaddr(dev.device).val for sym, u in linked.items()}
  return FW_SYMS | {sym: dev.addr_cell(addr)._buf if addr >= 0x10000 else addr for sym, addr in addrs.items()}

def link_program(dev:ASM24Device, prg:UOp) -> Buffer:
  if (obj:=prg.src[3].arg) in dev.images: return dev.images[obj]
  rel, symbols = obj.decode(), link_symbols(dev, prg)
  sizes = {name: int(size, 16) for name, size in re.findall(r"^A (\w+) size (\w+)", rel, re.M)}
  externs = {i: symbols[name[1:]] for i, (name, kind) in enumerate(re.findall(r"^S (\S+) (Def|Ref)", rel, re.M)) if kind == "Ref"}

  code = bytearray(round_up(sizes["CSEG"] + sizes["CONST"], CTRL))
  if len(code) > dev.code_alloc.size: raise RuntimeError(f"{len(code)} bytes of code do not fit")
  addr = dev.code_alloc.alloc(len(code)) # code starts over when it is full
  areas, bases = list(sizes), {"CSEG": addr, "CONST": addr + sizes["CSEG"], "XSEG": 0x4000, "BIT_BANK": 0x21}

  for text, area, relocs in re.findall(r"^T (.. .. .. .+)\nR 00 00 (.. ..)(.*)$", rel, re.M):
    line = bytearray.fromhex(text) # the offset in 3 bytes, then the code
    for fields in reversed(re.findall(r" (F. ..|..) (..) (.. ..)", relocs)): # from the last: a byte is 3 before it is linked
      mode, at, index = (int(field.replace(" ", ""), 16) for field in fields)
      end = at + (3 if mode & 0x100 else 2)
      hi, lo = (int.from_bytes(line[at:end], "big") + (externs[index] if mode & 2 else bases[areas[index]]) & 0xFFFF).to_bytes(2, "big")
      line[at:end] = {0: (hi, lo), 0xF101: (lo,), 0xF181: (hi,), 0xF509: ((lo - 0x20) * 8 + (hi & 7),)}[mode & ~0x22] # word, low, high, bit
    start = bases[areas[int(area.replace(" ", ""), 16)]] - addr + int.from_bytes(line[:3], "big")
    code[start:start + len(line) - 3] = line[3:]

  image = struct.pack('<3Q', len(code), addr, addr + int(re.findall(r"S _\w+ Def(\w+)", rel)[0], 16)) + code
  return dev.images.setdefault(obj, Buffer(host_of(), len(image), initial_value=image))

Compiled.pm_link = PatternMatcher([(UPat(Ops.PROGRAM, name="prg").f(Ops.GETADDR, name="g"), lambda g, prg:
  UOp.const(link_program(cast(ASM24Device, Device[g.arg]), prg).host.addr, dtypes.uint64) if g.arg.startswith("ASM24") else None)]) + Compiled.pm_link

# *** 3. 8051 -> host

# usb_link: the image in each block of code ram. block 0 is the firmware: its word is the error
HOST = {"usb_control": 64, "usb_bulk": 64, "usb_control_data": CTRL + 8, "usb_args": CTRL, "usb_stage": SRAM_SIZE, "usb_link": 0x10000 // CTRL * 8}

def usb_host(dev:str, name:str) -> UOp: return UOp.extern((HOST[name],), dtypes.uint8, host_of(), to_name(dev, name))

@uopfunc
def usb_start_transfer(link:UOp, dev:str, name:str, endpoint:int, data:UOp, n:UOp) -> UOp:
  t = libusb.struct_libusb_transfer
  def submit(link:UOp) -> UOp:
    xfer = usb_host(dev, name).after(link).cfield(t.endpoint).set(endpoint).cfield(t.buffer).set(data).cfield(t.length).set(n.cast(dtypes.uint32))
    rc = UOp.ccall(libusb.libusb_submit_transfer, xfer.index(0))
    return link.after(xfer.after(rc).cfield(t.status).store((rc < 0).where(1, 0xff).cast(dtypes.uint32)))
  return UOp.cond(link.bitcast(dtypes.uint64).index(0).load().eq(0) & n.ne(0), submit, link).sink()

def usb_reset_link(s:UOp, dev:str) -> UOp: # ends the copies of a killed process
  handle = usb_host(dev, "usb_control").after(s).cfield(libusb.struct_libusb_transfer.dev_handle).load()
  return s.after(UOp.ccall(libusb.libusb_set_interface_alt_setting, handle, 0, 0))

@uopfunc
def usb_wait(link:UOp, dev:str) -> UOp:
  run, bulk = [(xfer:=usb_host(dev, name)).replace(arg=replace(xfer.arg, volatile=True)) for name in ("usb_control", "usb_bulk")]
  status = libusb.struct_libusb_transfer.status

  loop = UOp.loop(next(UOp.unique_num), link)
  now = UOp(Ops.BINARY, arg=bytes(16)).index(0)
  events = UOp.ccall(libusb.libusb_handle_events_timeout, 0, now.after(loop))
  look = UOp.range(4000, next(UOp.unique_num)) # a loop of only system calls lets the cpu clock down
  looked = UOp(Ops.NOOP).after(run.after(events, look).cfield(status).load()).end(look)

  err = run.after(looked).cfield(status).load() | bulk.after(looked).cfield(status).load() # 0xff: one is in flight
  seen = link.after(looked).bitcast(dtypes.uint64).index(0).store(err.cast(dtypes.uint64))
  return link.after(seen.backedge(loop, err.eq(0xff))).sink()

def usb_start_control(link:UOp, dev:str, request:int, value:UOp|int, index:UOp|int, data:UOp, n:UOp) -> UOp:
  setup = UOp.const(value, dtypes.uint64) << 16 | UOp.const(index, dtypes.uint64) << 32 | n << 48 | request
  buf = usb_host(dev, "usb_control_data").after(link)
  link = link.after(buf.bitcast(dtypes.uint64).index(0).store(setup), UOp.ccall(libc.memcpy, buf.index(8), data, n))
  return link.after(usb_start_transfer(link, dev, "usb_control", 0, buf.without_after.getaddr(host_of()), n + 8))

@uopfunc
def usb_mem_access(link:UOp, dev:str, write:bool, far:bool, addr:UOp, ptr:UOp, n:UOp) -> UOp: # far: behind the pcie, in whole dwords
  most = CTRL - 16 # its address and size go with it
  i = UOp.range(ceildiv(n, most), next(UOp.unique_num), dtype=dtypes.uint64)
  off = i * most
  at, size, done = addr + off, (n - off).minimum(most), link.after(i)

  if far:
    done = usb_wait(link.after(usb_call(done, dev, tlp_access(dev, write, at, size), usb_host(dev, "usb_args"), ptr + off, size)), dev)
    at = UOp.const(ARGS + 16, dtypes.uint64)

  if not far or not write: # what a program read is in its args
    done = usb_wait(usb_start_control(link.after(done), dev, LOAD if write else READ, at, 0, ptr + off, size), dev)
  if not write: done = UOp.ccall(libc.memcpy, ptr + off, usb_host(dev, "usb_control_data").after(done).index(8), size)
  return UOp(Ops.NOOP).after(done).end(i).sink()

@uopfunc
def usb_run_program(link:UOp, dev:str, image:UOp, req:UOp, n:UOp, at:UOp|int=ARGS) -> UOp:
  head = UOp.param(0, dtypes.uint64, 3).replace(op=Ops.REFPARAM, src=(UOp.const(3), image))
  nbytes, addr, entry = [head.index(i).load() for i in range(3)]

  off = CTRL * (block:=UOp.range(nbytes // CTRL, next(UOp.unique_num), dtype=dtypes.uint64))
  owner = link.after(block).bitcast(dtypes.uint64).index((addr + off) // CTRL)
  def load(link:UOp) -> UOp:
    link = usb_start_control(link.after(owner.store(image)), dev, LOAD, addr + off, 1, image + 24 + off, UOp.const(CTRL, dtypes.uint64))
    return usb_wait(link, dev)
  link = link.after(UOp(Ops.NOOP).after(UOp.cond(owner.load().ne(image), load, link.after(block))).end(block))
  return usb_start_control(link, dev, RUN, entry, at, req.index(0), n).sink()

def usb_call(link:UOp, dev:str, call:UOp, req:UOp, data:UOp|None=None, n:UOp|int=0) -> UOp: # on the 8051, req gets its args and the data
  rows = layout_args(call.src[1:])
  size = max((o + w.dtype.itemsize for o, w in rows), default=1)
  req = patch(req.after(link), rows)
  if data is not None: req = req.after(UOp.ccall(libc.memcpy, req.index(size), data, n))

  n, at = UOp.const(size + n, dtypes.uint64), ARGS
  if size > CTRL:
    at = UOp.alloc((size,), dtypes.uint8, device=dev, name="usb_args").getaddr(dev)
    link, n = link.after(usb_mem_access(link, dev, True, False, at, req.getaddr(host_of()), n)), UOp.const(0, dtypes.uint64)
  return usb_run_program(link, dev, UOp(Ops.GETADDR, src=(call.body,), arg=dev), req, n, at)

@functools.cache
@uopfunc
def usb_start_window(dev:str, chunks:UOp, sectors:UOp, start:UOp) -> UOp: # bit 15 of the sectors is a copy to the host
  s = usb_mem(dev, "words").index(0).set((sectors < 0x8000).where(chunks, 0))
  loop = UOp.loop(next(UOp.unique_num), begin:=get_time_ms(s))
  done = s.after(loop).index(1).load()
  s = s.after(done.backedge(loop, done.ne(chunks) & (get_time_ms(done) - begin < 40000)))

  slots = ceildiv(sectors & 0x7fff, 32) # of 16 KB
  rows = ((0xC42A, 1, 0), (0xC422, 2, 512), (0xC414, 1, start | 0x80), (0xC415, 1, start + slots), (0xC426, 2, sectors & 0x7fff),
          (0xC412, 1, 3 - (sectors >> 15)), (0xC429, 1, start))
  s = UOp.cond((sectors & 0x7fff).ne(0), lambda s: xdata_set(s, *rows), s)
  return s.index(1).set(0).index(0).set((sectors > 0x8000).where(chunks + 1, 0)).sink()

@uopfunc
def usb_copy_windows(link:UOp, dev:str, out:bool, ptr:UOp, n:UOp) -> UOp:
  # a turn of a copy out starts the gpu on a window and takes it, one of a copy in sends a half and starts the gpu on the one before
  win = SRAM_SIZE if out else HALF
  i = UOp.range(ceildiv(n, win) + (1 if out else 2), 0, dtype=dtypes.uint64)
  sent = i if out else i - i.minimum(1)
  before, start, end = ((x * win).minimum(n) for x in (sent, i, i + 1))
  sectors, stage = ceildiv(end - start, 512), usb_host(dev, "usb_stage").getaddr(host_of())

  args = [arg.cast(dtypes.uint32) for arg in (sent, sectors | 0x8000 * out, start % SRAM_SIZE // 0x4000)]
  link = link.after(usb_call(link.after(i), dev, usb_start_window(dev, *args), usb_host(dev, "usb_args"))) # a bulk in flight holds up a run

  endpoint, data, size = (0x81, stage, sectors * 512) if out else (0x02, ptr + before, start - before)
  done = usb_wait(link.after(usb_start_transfer(link, dev, "usb_bulk", endpoint, data, size)), dev)
  if out: done = UOp.ccall(libc.memcpy, ptr + start, stage.after(done), end - start)
  return UOp(Ops.NOOP).after(done).end(i).sink()

def usb_sparse(dst:UOp, src:UOp, blob:UOp, n:UOp) -> UOp|None: # a copy of zeros but for a few words keeps no data on the controller
  if not str(src.device).startswith("ASM24") or len(words:=[(i, w) for i, w in enumerate(memoryview(blob.arg).cast("I")) if w]) > 4: return None
  zeros = UOp.ccall(libc.memset, dst, 0, n)
  return UOp.group(zeros, *[dst.src[0].after(zeros).index(dst.src[1] + i).store(UOp.const(w, dtypes.uint32)) for i, w in words])

def usb_memcpy(dst:UOp, src:UOp, n:UOp) -> UOp|None: # between this machine and the controller
  devs = [to_tuple(b.device)[0] for b in (dst, src)]
  if (dev:=next((d for d in devs if str(d).startswith("ASM24")), None)) is None or host_of() not in devs: return None
  link = usb_host(dev, "usb_link").after(dst.src[0])
  if src.device == dev: return usb_mem_access(link, dev, False, False, tlp_addr(src), tlp_addr(dst), n)

  # the host fills the sram from its start: a window that no kernel waits for, then a bulk
  args = [UOp.const(0, dtypes.uint32), ceildiv(n, 512).cast(dtypes.uint32), UOp.const(0, dtypes.uint32)]
  req = UOp.alloc((16,), dtypes.uint8, device=host_of(), name="usb_args") # its args are written at link: every fill has its own
  armed = usb_wait(link.after(usb_call(link, dev, usb_start_window(dev, *args), req)), dev)
  return usb_wait(link.after(usb_start_transfer(link.after(armed), dev, "usb_bulk", 0x02, src.src[0].getaddr(host_of()), n)), dev)

def usb_submit(call:UOp, q:UOp) -> UOp:
  dev, link = q.device, usb_host(q.device, "usb_link").after(*q.src[1:])
  args = get_call_kernel_args(call, call.body, (dev,))
  req = UOp.alloc((max(len(args), 1) * 8,), dtypes.uint8, device=host_of(dev), name="usb_args")
  return usb_wait(link.after(usb_call(link, dev, call.body.call(*args), req)), dev)

def usb_copy_submit(s:UOp, q:UOp, dst:UOp, src:UOp) -> UOp: # in turns with its kernel, which runs already
  link, host = usb_host(q.device, "usb_link").after(*s.src[1:]), dst if (out:=src.device == q.device) else src
  return usb_copy_windows(link, q.device, out, host.getaddr(host_of()), UOp.const(host.nbytes(), dtypes.uint64))

Compiled.pm_encode += PatternMatcher([
  (UPat(Ops.SINK, name="fn").f(Ops.GETADDR, name="g"), lambda fn, g: # the address of a function is that of its program
   g.replace(src=(compile_on(fn.call(), g.arg)[0].body,))),
  (UPat.sink(arg=KernelInfo("asm24_compute_submit"), name="cmds").call(UPat(name="q")).after(allow_any_len=True, name="s"), # its queue waits
   lambda cmds, q, s: cmds.call(q.after(*s.src[1:]))),
  (UPat.sink(UPat(Ops.PROGRAM).call(allow_any_len=True, name="call"), arg=KernelInfo("asm24_compute_submit")).call(UPat(name="q")), usb_submit),
  (UPat.sink(UPat(Ops.SINK).call(allow_any_len=True, name="call"), arg=KernelInfo("asm24_compute_submit")).call(UPat(name="q")),
   lambda call, q: submit_on(call, q.device, "COMPUTE:0", q.src[1:])),
  (UPat.sink(UPat(Ops.STORE).call(UPat(name="dst"), UPat(name="src")), arg=KernelInfo("asm24_copy_submit")).call(UPat(name="q"))
   .after(allow_any_len=True, name="s"), usb_copy_submit),
  (UPat.native("memcpy").call(UPat(Ops.INDEX, name="dst"), UPat(Ops.ALLOC, name="src").after(UPat().store(UPat(Ops.BINARY, name="blob"))).index(
    UPat.const(0)), UPat.var("n")), usb_sparse),
  (UPat.native("memcpy").call(UPat(Ops.INDEX, name="dst"), UPat(Ops.INDEX, name="src"), UPat.var("n")), usb_memcpy),
])

# *** memory

@functools.cache
def link_mem_access(dev:str, write:bool, far:bool) -> UOp:
  args = [UOp.variable(name, 0, 1 << 48, dtypes.uint64) for name in ("addr", "ptr", "n")]
  return host_link(usb_mem_access(usb_host(dev, "usb_link"), dev, write, far, *args))

class USBMMIOInterface(MMIOInterface):
  def __init__(self, dev:ASM24Device, addr:int, nbytes:int, fmt='B'): # pylint: disable=super-init-not-called
    self.dev, self.addr, self.nbytes, self.fmt, self.el_sz = dev, addr, nbytes, fmt, struct.calcsize(fmt)

  def access(self, write:bool, addr:int, data:memoryview):
    run_linear(link_mem_access(self.dev.device, write, addr >= 0x10000), {"addr": addr, "ptr": mv_address(data), "n": len(data)}, update_stats=False)
    if self.dev.error_state.host.view(fmt='Q')[0]: raise RuntimeError(f"{self.dev.device}: a usb transfer failed")

  def __getitem__(self, k):
    st, en, _ = (k if isinstance(k, slice) else slice(k, k + 1)).indices(len(self))
    skip, n = (addr:=self.addr + st * self.el_sz) % 4, (en - st) * self.el_sz
    self.access(False, addr - skip, data:=memoryview(bytearray(round_up(skip + n, 4))))
    vals = bytes(data[skip:skip + n]) if self.fmt == 'B' else data[skip:skip + n].cast(self.fmt).tolist()
    return vals if isinstance(k, slice) else vals[0]

  def __setitem__(self, k, v):
    st, vals = (k.start or 0, v) if isinstance(k, slice) else (k, [v])
    data, skip = bytes(vals) if self.fmt == 'B' else struct.pack(f'<{len(vals)}{self.fmt}', *vals), (self.addr + st * self.el_sz) % 4
    whole = self.view(st * self.el_sz - skip, round_up(skip + len(data), 4), 'B')
    old = whole[:] if len(data) < len(whole) else b"" # the rest of its first and last dword stays
    self.access(True, whole.addr, memoryview(bytearray(old[:skip] + data + old[skip + len(data):])))

  def view(self, offset:int=0, size:int|None=None, fmt=None) -> USBMMIOInterface:
    return USBMMIOInterface(self.dev, self.addr + offset, (self.nbytes - offset) if size is None else size, fmt or self.fmt)

# *** device

class ASM24Device(Compiled):
  renderers = [SDCCRenderer]
  allocator:ASM24Allocator

  def __init__(self, device:str=""):
    libusb.libusb_init(None)
    if not (handle:=libusb.libusb_open_device_with_vid_pid(None, 0x3801, 0x0001)): raise RuntimeError("no usb controller")
    codes = [libusb.libusb_set_configuration(handle, 1), libusb.libusb_claim_interface(handle, 0),
             # a program of a killed process still runs: the clock at 0 ends its waits, a ret runs after it
             libusb.libusb_control_transfer(handle, *LOAD.to_bytes(2, "little"), 0xA000 + GO, 0, (ctypes.c_ubyte * 12)(), 12, 1000),
             libusb.libusb_control_transfer(handle, *LOAD.to_bytes(2, "little"), 0x3FFF, 1, (ctypes.c_ubyte * 1)(0x22), 1, 1000),
             libusb.libusb_control_transfer(handle, *RUN.to_bytes(2, "little"), 0x3FFF, ARGS, None, 0, 30000)]
    if (code:=min(codes)) < 0: raise RuntimeError(f"usb controller: {ctypes.string_at(libusb.libusb_strerror(code)).decode()}")
    super().__init__(device, ASM24Allocator(self), None, arch="mcs51", props={"copy": 0})

    self.handle = handle
    self.code_alloc = BumpAllocator(0xC000, base=0x4000)
    self.images = dict[bytes, Buffer]()

    bufs = {name: Buffer(self.device, n, options=BufferSpec(external_ptr=at)) for name, (n, at) in ASM24_MEM_SEGS.items()}
    bufs |= {name: Buffer(host_of(), n, initial_value=bytes(n)) for name, n in HOST.items()}
    for name, kind in (("usb_control", libusb.LIBUSB_TRANSFER_TYPE_CONTROL), ("usb_bulk", libusb.LIBUSB_TRANSFER_TYPE_BULK)):
      xfer = libusb.libusb_alloc_transfer(0).contents
      xfer.dev_handle, xfer.type, xfer.timeout, xfer.flags = handle, kind, 30000, libusb.LIBUSB_TRANSFER_SHORT_NOT_OK
      bufs[name] = Buffer(host_of(), ctypes.sizeof(xfer), options=BufferSpec(external_ptr=ctypes.addressof(xfer)))
    Compiled.link_bufs |= {to_name(self.device, name): owned for name, owned in bufs.items()}
    self.error_state = bufs["usb_link"].view(8, 0)

  @functools.cache
  def addr_cell(self, addr:int) -> Buffer: return Buffer(self.device, 8, initial_value=struct.pack('<Q', addr))

class ASM24Allocator(Allocator[ASM24Device]):
  vram:TLSFAllocator # of its gpu

  def __init__(self, dev:ASM24Device):
    super().__init__(dev)
    self.xdata = TLSFAllocator(0x3000, base=0x1000)

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    pool = self.xdata if size < FAR_SIZE or options.external_ptr else self.vram
    addr = options.external_ptr or pool.alloc(round_up(size, pool.block_size))
    return BufferStorage(addr, pool, USBMMIOInterface(self.dev, addr, size))

  def _free(self, storage:BufferStorage, options:BufferSpec): storage.meta.free(storage.buf)
  def _map(self, buf:Buffer) -> BufferStorage: return BufferStorage(buf.host.addr)

def usb_open(node:str) -> tuple[dict[int, Buffer], int]:
  words, found = [cast(Buffer, Compiled.link_bufs[to_name(node, name)]) for name in ("words", "pci_state")]
  for buf in (words, found): buf.host[:] = bytes(buf.nbytes)
  run_linear(host_link(pci_setup(usb_mem(node, "pci_state"), GPU_BUS)), update_stats=False)
  state = PCIState.from_buffer_copy(found.host[:])
  masks = [mask & ~0xf for _, mask in state.bars]
  return {i: Buffer(node, mask & -mask, options=BufferSpec(external_ptr=state.bars[i][0])) for i, mask in enumerate(masks) if mask}, state.ids >> 16

if DEV.interface == "MOCKUSB": from test.mockgpu.asm24 import ASM24Device # type: ignore[assignment] # noqa: F811
