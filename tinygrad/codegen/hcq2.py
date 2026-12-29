from typing import Any, Sequence
import itertools, ctypes, struct, time
from dataclasses import replace, dataclass
from collections import defaultdict, Counter
from tinygrad.helpers import dedup, flatten, unwrap, to_tuple, partition, to_name, VIZ, ALL2ALL, PROFILE, colored, size_to_str, prod, panic
from tinygrad.device import Device, BufferSpec, Compiled, HCQ_DEVS, HOST_DEVS, UVM_DEVS, ProfileProgramEvent, is_iface_usb, host_of, last_host
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo, graph_rewrite, uopfunc, sym_infer
from tinygrad.uop.ops import pm_renumber_slots, AxisType, BottomUpGate
from tinygrad.dtype import dtypes, AddrSpace, truncate
from tinygrad.renderer import Estimates, TinyELF, Renderer
from tinygrad.codegen import to_program
from tinygrad.runtime.support.c import Struct

# **** calls

@dataclass(frozen=True)
class HCQInfo:
  device:tuple[str, ...]

  kernels:tuple[tuple, ...] = () # (device, name, estimates, timestamp slots, profile key, input slots of the buffers, (outs, ins))
  estimates:Estimates = Estimates()
  def __add__(self, o:"HCQInfo"): return HCQInfo(self.device + o.device, self.kernels + o.kernels, (self.estimates + o.estimates).simplify())

def get_call_arg_uops(call:UOp) -> tuple[UOp, ...]: return tuple(s for s in call.src[1:] if s.addrspace is not AddrSpace.ALU)

def get_call_outs_ins(call:UOp) -> tuple[tuple[int, ...], tuple[int, ...]]:
  ast = call.body
  if call.arg.hcq is not None: return (), ()
  if ast.op is Ops.PROGRAM: return tuple(ast.arg.outs), tuple(ast.arg.ins)
  if ast.op is Ops.STORE: return (0,), (1,)
  if ast.op is Ops.NATIVE and ast.arg.code == "encdec": return (0,), tuple(range(1, len(get_call_arg_uops(call))))
  return (), ()

def get_call_name(call:UOp, var_vals:dict[str, int]|None=None) -> str:
  def _uop_sz_to_str(uop:UOp) -> str: return size_to_str(sym_infer(prod(uop.shape) * uop.dtype.itemsize, var_vals or {}))
  def _dev_str(uop:UOp) -> str: return ', '.join(d[:7] for d in to_tuple(uop.device))

  ast, args = call.body, get_call_arg_uops(call)
  if ast.op is Ops.PROGRAM: return ast.src[0].arg.name
  if ast.op is Ops.STORE: return colored(f"copy {_uop_sz_to_str(args[0]):>10}, {_dev_str(args[0]):>7s} <- {_dev_str(args[1]):7s}", "yellow")
  if ast.op is Ops.NATIVE and ast.arg.code == "encdec": return colored(f"enc/dec {_uop_sz_to_str(args[0])}", "yellow")
  raise NotImplementedError("get_call_name is not implemented")

def estimate_uop(call:UOp) -> Estimates:
  call = call.without_after
  if call.arg.hcq is not None: return call.arg.hcq.estimates
  if (ast:=call.body).op is Ops.PROGRAM and (est:=ast.src[0].arg.estimates): return Estimates(*map(call.bind_symbols, (est.ops, est.lds, est.mem)))
  if ast.op is Ops.STORE or (ast.op is Ops.NATIVE and ast.arg.code == "encdec"):
    return Estimates(lds=(nbytes:=prod(call.src[1].shape) * call.src[1].dtype.itemsize), mem=nbytes)
  return Estimates()

def get_enqueue_dev(call:UOp) -> str|None:
  if call.op is not Ops.CALL or call.arg.hcq is not None: return None
  if call.body.op not in (Ops.PROGRAM, Ops.STORE) and not (call.body.op is Ops.NATIVE and call.body.arg.code == "encdec"): return None
  # a copy pushes from its src if it can, a kernel runs on its first buffer's device
  bufs, able = (call.src[2:0:-1], HCQ_DEVS - UVM_DEVS) if call.body.op is Ops.STORE else (get_call_arg_uops(call)[:1], HCQ_DEVS)
  return next((d for b in bufs if (d:=Device.canonicalize(to_tuple(b.device)[0])).split(":")[0] in able), None)

def unwrap_lane(v:UOp) -> tuple[UOp, int|None, int]: # look through views and a lane select to (base, lane, byte offset)
  sel, off = v.buffer_view
  if sel.op is not Ops.MSELECT: return sel, None, off
  return (inner:=sel.src[0].buffer_view)[0], sel.arg, off + inner[1]

# **** commands

def timeline(dev:str) -> UOp: return UOp.extern((2,), dtypes.u64, dev, "timeline")
def timeline_value(dev:str) -> UOp: return timeline(dev).index(1).load()

def make_program(prg:UOp, size:int, device:str) -> UOp:
  slot = int.from_bytes(prg.key[:8], "little")
  if PROFILE: Compiled.profile_events.append(ProfileProgramEvent(device, prg.src[0].arg.function_name, prg.src[3].arg, slot, prg.key))
  return UOp.alloc((size,), dtypes.u8, slot, device=device, name="program")

def queue_param(dev:str, queue:str) -> UOp: return UOp.param(0, dtypes.u8, 1, dev, name=queue) # the queue instance: its device and name
def make_submit(*cmds:UOp, q:UOp, deps:tuple[UOp, ...]) -> UOp: # a submit calls its commands on a queue, after deps
  kind = to_name(Device.get_class(q.device).__name__[:-6], q.arg.name.split(":")[0], "submit") # nv_compute_submit: the backend matches the kind
  return UOp.sink(*cmds, arg=KernelInfo(kind)).call(q).after(*deps)

@uopfunc
def do_get_time_ms(ms:UOp) -> UOp:
  ts = UOp.placeholder((2,), dtypes.u64, addrspace=AddrSpace.REG)
  ts = ts.after(UOp.native("clock_gettime", dtype=dtypes.i32).call(UOp.const(time.CLOCK_MONOTONIC, dtypes.i32), ts.index(0)))
  return ms.index(0).store((ts[0] * 1000 + ts[1] // 1000000).cast(dtypes.u32)).sink()
def get_time_ms(dep:UOp) -> UOp: return (ms:=UOp.placeholder((1,), dtypes.u32, addrspace=AddrSpace.REG)).after(do_get_time_ms(ms.after(dep)))[0]

@uopfunc
def hcq_fence(slot:UOp, tl:UOp) -> UOp: # wait for the previous run of this schedule
  tl = tl.replace(arg=replace(tl.arg, volatile=True)) # make it volatile, since it's polled

  loop = UOp.loop(next(UOp.unique_num), start:=get_time_ms(target:=slot.index(0).load()))
  done = tl.after(target, loop).index(0).load()
  return done.backedge(loop, (done < target) & (get_time_ms(done) - start < int(Compiled.wait_timeout_ms))).sink()

def make_fence(slots:dict[str, UOp], num_queues:dict[str, int]) -> UOp:
  fences = [hcq_fence(patch(b, [], bytes(b.nbytes())).shrink(((i:=2 * num_queues[dev], i + 1),)), timeline(dev)) for dev, b in slots.items()]
  rearmed = [slots[dev].after(*fences).index(2 * i).store(0) for dev, n in num_queues.items() for i in range(n)]
  return UOp.group(*rearmed).barrier()

def announce(slots:dict[str, UOp], num_queues:dict[str, int], dep:UOp) -> list[UOp]: # bump the timeline and record it for the next run's fence
  bumped = [timeline(dev).after(dep).index(1).store(timeline_value(dev) + 1) for dev in slots]
  return bumped + [buf.after(dep).index(2 * num_queues[dev]).store(timeline_value(dev) + 1) for dev, buf in slots.items()]

def poll(buf:UOp, value:UOp) -> UOp:
  x = buf.after(loop:=UOp.loop(next(UOp.unique_num))).index(0).load()
  return x.backedge(loop, x < value)
def copy_bytes(dst:UOp, src:UOp, n:int) -> UOp: return UOp.param(0, dtypes.u8, n).store(UOp.param(1, dtypes.u8, n)).call(dst, src)

# **** patchers

def _is_link_patch(w:UOp) -> bool:
  if w.op is Ops.GETADDR: return unwrap_lane(w.src[0])[0].op is not Ops.PARAM # an input's is runtime
  if w.op is Ops.BUFFER: return w.addrspace is AddrSpace.GLOBAL # a register is written at runtime
  if w.op in {Ops.LOAD, Ops.CALL, Ops.PARAM}: return False
  if w.op is Ops.PROGRAM: return True
  return all(_is_link_patch(s) for s in set(w.src) if s.op is not Ops.CONST)

def patch(buf:UOp, rows:Sequence[tuple[int|UOp, UOp]], blob:bytes|None=None) -> UOp:
  # group into stacks based on dtype, alignment, is_link (rt/lt can't share a store) and ranges (a ranged offset is a loop)
  groups:dict[tuple, list[tuple[int|UOp, UOp]]] = defaultdict(list)
  for o, w in rows:
    phase, rngs = (o % w.dtype.itemsize, ()) if isinstance(o, int) else (o.vmin % w.dtype.itemsize, tuple(o.ranges))
    groups[(w.dtype, phase, _is_link_patch(w), rngs)].append((o, w))

  # a link patch writes the bare buffer after the blob, a runtime patch writes it after its deps
  dep = [buf.without_after.store(UOp(Ops.BINARY, arg=blob).bitcast(buf.dtype))] if blob is not None else []
  base, stores = buf.after(*dep), []
  for (dt, phase, link, rngs), grp in groups.items():
    view = (buf.without_after.after(*dep) if link else base)[phase:phase + (buf.max_numel() - phase) // dt.itemsize * dt.itemsize].bitcast(dt)
    offs = [UOp.const(i) if isinstance(i:=(o - phase) // dt.itemsize, int) else i for o, _ in grp]
    stores.append(view.index(UOp.stack(*offs)).store(UOp.stack(*[w for _, w in grp])).end(*rngs))
  return buf.after(*dep, *stores)

def get_call_kernel_args(call:UOp, prg:UOp, devs:tuple[str, ...]) -> list[UOp]:
  return [call.scalar_arg(p).ccast(p.dtype) if p.addrspace is AddrSpace.ALU else
          call.src[1+p.arg.slot].getaddr(devs) for p in prg.kernel_params]

def layout_args(args:Sequence[UOp|int], offset:int=0) -> list[tuple[int, UOp]]:
  words = [a if isinstance(a, UOp) else UOp.const(a, dtypes.u32) for a in args]
  return [(offset + o, w) for (o, _), w in zip(TinyELF.iter_sig(tuple((None, AddrSpace.ALU, w.dtype, ()) for w in words)), words)]

def pack_args(args:list[tuple[int, UOp]], size:int, base:bytes=b"") -> list[UOp]:
  words, end, base = [], 0, base.ljust(size, b"\0")
  for offset, arg in sorted(args, key=lambda x: x[0]):
    assert end <= offset <= size - arg.dtype.itemsize, f"args overlap or overrun at {offset}"
    words += [UOp(Ops.BINARY, arg=base[end:offset]), arg] if offset != end else [arg]
    end = offset + arg.dtype.itemsize
  return words + [UOp(Ops.BINARY, arg=base[end:])]

def cstruct(struct_t:type[Struct], **fields:UOp|int) -> UOp:
  rows = [((f:=getattr(struct_t, n)).offset, UOp.const(v, {d.itemsize: d for d in dtypes.uints}[f.size])) for n, v in fields.items()]
  buf = UOp.alloc((ctypes.sizeof(struct_t),), dtypes.u8, device=host_of(), name=struct_t.__name__)
  return patch(buf, rows, bytes(ctypes.sizeof(struct_t)))

# **** prep: unwrap multi, staging copies

def unwrap_call(call:UOp) -> UOp|None:
  if (n:=max([len(to_tuple(a.device)) for a in get_call_arg_uops(call)], default=1)) == 1: return None
  # each device gets its lane of the args, the device number is bound to it
  return UOp(Ops.LINEAR, src=tuple(call.replace(src=(call.body, *[a.bind(i) if a.is_variable and a.arg.name == "_device_num" else a.src[i]
                                                                   if a.op is Ops.MSTACK else a.mselect(i) if len(to_tuple(a.device)) > 1
                                                                   else a for a in call.src[1:]])) for i in range(n)))
pm_unwrap_multi = PatternMatcher([(UPat(Ops.CALL, name="call"), unwrap_call)])

def split_rdma(dst:UOp, src:UOp) -> UOp|None:
  devs = [to_tuple(b.device)[0] for b in (dst, src)]
  if host_of(devs[0]) == host_of(devs[1]): return None # not 2 nodes

  if not all(Device.target_for(d).interface.endswith("PCI") for d in devs): return None
  from tinygrad.runtime.ops_rdma import rdma_nic_for, rdma_copy
  if None in (nics:=[rdma_nic_for(Device[d], Device[min(devs)]) for d in devs]): return None
  pair = (min(devs), max(devs))
  return UOp(Ops.LINEAR, src=(rdma_copy(src, unwrap(nics[1]), pair, False), rdma_copy(dst, unwrap(nics[0]), pair, True)))

def stage_copy(call:UOp, dst:UOp, src:UOp) -> UOp|None:
  devs = [Device.canonicalize(to_tuple(b.device)[0]) for b in (dst, src)]
  if any(d.startswith("RDMA") for d in devs): return None # over the nic
  if not (device:=get_enqueue_dev(call)): return None

  from tinygrad.runtime.ops_disk import is_disk_read
  host, peer, iface = host_of(device), devs[device == devs[0]], (t:=Device.target_for(device)).interface or t.device
  if host.split(":")[0] not in HOST_DEVS: host = last_host(device) # a stage is in host memory
  reach = {"PYTHON", "NPY", "DISK"} if iface.endswith("USB") else {iface, "PYTHON"} | ({"DISK"} if is_disk_read(call) else set()) # ops_disk stages it
  if t.device != host and peer not in (device, host) and (host_of(peer) != host or ((o:=Device.target_for(peer)).interface or o.device) not in reach):
    stage = UOp.alloc(src.max_shape, src.dtype, device=host)
    return UOp(Ops.LINEAR, src=(stage.store_call(src), dst.store_call(stage)))

  for d in devs: Device.get_class(d)
  if (ret:=Compiled.pm_prep.rewrite(call)) is not None or t.get("copy", 1): return ret
  # A kernel runs on its first buffer's device. For a push, slot 0 must be the source, not the destination.
  push = device != devs[0]
  args = (src, dst) if push else (dst, src)
  out = UOp.param(1 if push else 0, dtypes.u8, dst.max_numel() * dst.dtype.itemsize, device=device)
  inp = UOp.param(0 if push else 1, dtypes.u8, sz:=src.max_numel() * src.dtype.itemsize, device=device)
  ast = out.index(r:=UOp.range(sz, 0, AxisType.WEAK)).store(inp.index(r).load()).end(r).sink(arg=KernelInfo())
  return call.replace(src=(ast, *args))

pm_insert_copy_staging = PatternMatcher([
  (UPat(Ops.CALL, src=(UPat(Ops.STORE), UPat(name="dst"), UPat(name="src")), allow_any_len=True), split_rdma),
  (UPat(Ops.CALL, src=(UPat(Ops.STORE), UPat(name="dst"), UPat(name="src")), name="call", allow_any_len=True), stage_copy),
])

# **** 1. enqueue

class DepsTracker:
  def __init__(self, queue_of:Sequence[Any]):
    self.queue_of = queue_of
    self.ranges:dict[tuple[UOp, int|None], list[tuple[int, int, bool, int]]] = defaultdict(list) # per (base, lane): (start, end, is_write, tag)

  def access_resources(self, accesses:Sequence[tuple[UOp, bool]], tag:int) -> list[int]: # (buffer, is_write) accesses -> earlier tags to wait on
    lanes = [(*unwrap_lane(b), b, is_write) for b, is_write in accesses]
    spans = [((base, lane), off, off + b.max_numel() * b.dtype.itemsize, is_write) for base, lane, off, b, is_write in lanes]

    # a write waits for the overlapping reads and writes, a read for the overlapping writes
    waits = [t for key, start, end, is_write in spans for lo, hi, was_write, t in self.ranges[key]
             if lo < end and start < hi and (is_write or was_write)]

    # a write owns its span: the earlier accesses keep only the parts outside it.
    for key, start, end, is_write in spans:
      if is_write:
        self.ranges[key] = [(lo, hi, w, t) for a, b, w, t in self.ranges[key] for lo, hi in ((a, min(b, start)), (max(a, end), b)) if lo < hi]
      else: self.ranges[key] = [r for r in self.ranges[key] if r[:3] != (start, end, False) or self.queue_of[r[3]] != self.queue_of[tag]]
      self.ranges[key].append((start, end, is_write, tag))
    return dedup(waits)

def enqueue(l:UOp, profile:bool) -> UOp: # the calls of a run become one call, it submits them without the host
  copies = [c for c in l.src if c.op is Ops.CALL and c.body.op is Ops.STORE]
  ring = sorted({Device.canonicalize(d) for c in copies for b in get_call_arg_uops(c) for d in to_tuple(b.device) if d.split(":")[0] in HCQ_DEVS})
  # TODO: handle max queue amt better
  num_copy = max(1, min(len(ring), 8 if {d.split(":")[0] for d in ring} == {"AMD"} else 1) if ALL2ALL >= 1 else 1)
  copy_of = {(dst, src): (i - j - 1) % len(ring) % num_copy for i, dst in enumerate(ring) for j, src in enumerate(ring)}

  def queue_for(c:UOp) -> str:
    if c.body.op is Ops.PROGRAM: return "COMPUTE:0"
    if c.body.op is Ops.NATIVE: return "ENCDEC:0"
    return f"COPY:{copy_of.get((Device.canonicalize(to_tuple(c.src[1].device)[0]), Device.canonicalize(to_tuple(c.src[2].device)[0])), 0)}"

  # a copy with the controller of a gpu goes in the run of the gpu
  # TODO: make that clean
  nodes = {h for c in l.src if (d:=get_enqueue_dev(c)) and (h:=host_of(d)).split(":")[0] not in HOST_DEVS}
  node_of = {c: b.device for c in copies for b in c.src[1:] if b.device in nodes}
  srcs:list[UOp] = []
  for host, grp in itertools.groupby(((c, get_enqueue_dev(c) or node_of.get(c)) for c in l.src), key=lambda e: e[1] and last_host(e[1])):
    if host is None: srcs += [c for c, _ in grp]
    else:
      run = [(c, unwrap(d)) for c, d in grp]
      groups = {d: (host_of(d), d if is_iface_usb(d) else (t:=Device.target_for(d)).interface or t.device) for d in dedup(d for _, d in run)}
      srcs.append(merge_run([[(c, d, queue_for(c)) for c, d in run if groups[d] == g] for g in dedup(groups.values())], profile))
  return l.replace(src=tuple(srcs))

# **** 2. merge

def merge_batch(batch:list[tuple[UOp, str, str]], profile:bool) -> UOp: # (call, device, queue) per call
  calls, queue_of = [c for c, _, _ in batch], [(dev, queue) for _, dev, queue in batch]
  tracker, deps = DepsTracker(queue_of), list[list[int]]()
  for tag, c in enumerate(calls):
    outs, ins = get_call_outs_ins(c)
    accesses = [(s, k in outs or k not in ins) for k, s in enumerate(c.src[1:]) if s.addrspace is not AddrSpace.ALU]
    deps.append(tracker.access_resources(accesses, tag))

  # the other devices whose memory a call touches: a usb gpu can't reach host memory
  reach = {dev: HCQ_DEVS if is_iface_usb(dev) else HCQ_DEVS | HOST_DEVS for dev, _ in dedup(queue_of)}
  arg_devs = [{Device.canonicalize(x) for b in get_call_arg_uops(c) for x in to_tuple(b.device)} for c in calls]
  touched = [{x for x in xs if x.split(":")[0] in reach[dev]} - {dev} for xs, (dev, _) in zip(arg_devs, queue_of)]

  # queues and devices in first-use order, a call's own device then the peers it touches: a peer may have no queue of its own
  tags = {q: [tag for tag, x in enumerate(queue_of) if x == q] for q in dedup(queue_of)}
  peers = {q: {dev for tag in ts for dev in touched[tag]} for q, ts in tags.items()}
  queues = {dev: [queue for d, queue in tags if d == dev] for dev in dedup([x for (d, _), t in zip(queue_of, touched) for x in [d, *sorted(t)]])}

  # a slot is [signal][timestamp], 16 bytes: the queue signals, the timeline, then two per call if profiling
  slots = {dev: UOp.alloc((2 * (len(qs) + 1 + (2 * len(calls) if profile else 0)),), dtypes.u64, device=dev,
                          spec=BufferSpec(host=True, uncached=True, cpu_access=True), name="slots") for dev, qs in queues.items()}
  def slot(dev:str, i:int) -> UOp: return slots[dev].shrink(((2 * i, 2 * i + 2),)) # not a slice: 10x the cost
  def signal(dev:str, queue:str) -> UOp: return slot(dev, queues[dev].index(queue))
  def stamps(dev:str, tag:int) -> tuple[int, ...]: return (st:=len(queues[dev]) + 1 + 2 * tag, st + 1) if profile else ()
  def waits(on:dict[tuple[str, str], int]) -> list[UOp]: return [poll(signal(*q), UOp.const(tag + 1, dtypes.u64)) for q, tag in on.items()]

  # another queue: wait for its latest dep
  call_waits = [{queue_of[t]: t for t in sorted(deps[tag]) if queue_of[t] != q} for tag, q in enumerate(queue_of)]

  # NV waits break QMD chaining, so a call on an NV compute queue that waits also waits for the previous launch there
  # TODO: can we handle that better for nv?
  prev = {tag: p for q, ts in tags.items() if q[0].split(":")[0] == "NV" and q[1].startswith("COMPUTE") for p, tag in itertools.pairwise(ts)}
  call_waits = [on | {queue_of[tag]: prev[tag]} if on and tag in prev else on for tag, on in enumerate(call_waits)]

  # a device's closer advances its timeline, after the last call of every other queue that touches its memory
  users = {dev: sorted(q for q, ps in peers.items() if dev == q[0] or dev in ps) for dev in queues}
  closers = {dev: users[dev][0] if dev.split(":")[0] in HOST_DEVS else (dev, qs[0] if len(qs) == 1 else "COMPUTE:0") for dev, qs in queues.items()}
  close_waits = {dev: {q: tags[q][-1] for q in users[dev] if q != closers[dev]} for dev in queues}
  signals = {tag for on in [*call_waits, *close_waits.values()] for tag in on.values()}

  # a queue starts behind the previous batch on its device and its peers
  lines:dict[tuple[str, str], list[UOp]] = {}
  for q in dedup(queue_of + list(closers.values())):
    lines[q] = [poll(timeline(d), timeline_value(d)) for d in [q[0], *sorted(peers.get(q, ()))]] if q in tags or not queues[q[0]] else []
    if lines[q]: lines[q].append(UOp(Ops.BARRIER, arg="system"))
  for q, ts in tags.items():
    barrier = 0
    for tag in ts:
      stamp = [UOp.native("timestamp").call(slot(q[0], i)) for i in stamps(q[0], tag)]
      if any(queue_of[t] == q and t >= barrier for t in deps[tag]): # same queue: a barrier, unless one since the dep covers it
        barrier = tag
        lines[q].append(UOp(Ops.BARRIER))
      if call_waits[tag]: lines[q] += waits(call_waits[tag]) + [UOp(Ops.BARRIER, arg="system")]
      lines[q] += stamp[:1] + [calls[tag]] + stamp[1:]
      if tag in signals: lines[q].append(signal(*q).index(0).store(UOp.const(tag + 1, dtypes.u64)))
  for dev in queues: lines[closers[dev]] += waits(close_waits[dev]) + [timeline(dev).index(0).store(timeline_value(dev) + 1)]

  # Submit all GPU queues before the host can block on a busy staging slot.
  # Keep reads in batch order: freeing a slot on one device can depend on a read on another.
  from tinygrad.runtime.ops_disk import is_disk_read
  if reads:=[c for c in calls if is_disk_read(c)]: lines[host_of(), "DISK_READ:0"] = reads

  # the host submits the queues one after another, behind the previous run of this batch
  fence = make_fence(slots, num_queues:={dev: len(qs) for dev, qs in queues.items()})
  submits:list[UOp] = []
  for q, cmds in lines.items(): submits.append(make_submit(*cmds, q=queue_param(*q), deps=(fence, *submits[-1:])))
  sink = UOp.sink(submits[-1], *announce(slots, num_queues, submits[-1]), arg=KernelInfo("hcq_submit", estimates=Estimates(), optimized=True))

  # per call metadata
  estimates = [estimate_uop(c) for c in calls]
  args = [[c.src[1 + g].storage_base for g in getattr(c.body.arg, "globals", range(len(c.src) - 1))] for c in calls]
  bufs = [tuple(b.arg.slot for b in a) if all(b.op in (Ops.PARAM, Ops.EXTERN) for b in a) else () for a in args]
  kerns = tuple(zip([dev for dev, _ in queue_of], map(get_call_name, calls), estimates,
                    [tuple(2 * s + 1 for s in stamps(dev, tag)) for tag, (dev, _) in enumerate(queue_of)],
                    [c.body.key if c.body.op is Ops.PROGRAM else None for c in calls], bufs, map(get_call_outs_ins, calls)))
  info = HCQInfo(tuple(queues), kernels=kerns,
                 estimates=Estimates(*[sum(x*n for x, n in Counter(t).items()) for t in zip(*[vars(e).values() for e in estimates])]).simplify())
  return sink.call(*(slots.values() if profile else ()), hcq=info)

def merge_run(run:list[list[tuple[UOp, str, str]]], profile:bool) -> UOp: # the batches of a run are one call: no batch waits alone
  run, copies = partition(run, lambda b: b[0][1].split(":")[0] in HCQ_DEVS)
  calls, bodies = [merge_batch(b, profile) for b in run], defaultdict[str, list[UOp]](list)
  for b, c in zip(run, calls): bodies[host_of(b[0][1])] += c.body.src

  # the body of a host is one call on that host, farthest first, until the host is this machine
  while (host:=next((h for h in bodies if h not in map(host_of, bodies)), None)) is not None:
    call = UOp.sink(*bodies.pop(host), arg=calls[0].body.arg).call()
    bodies[host_of(host)].append(submit_on(call, host, "COMPUTE:0"))

  # a copy of a controller moves in step with its kernel: it only waits for the submit
  for c, dev, queue in flatten(copies): bodies[host_of(dev)] = [make_submit(c, q=queue_param(dev, queue), deps=tuple(bodies[host_of(dev)]))]
  sink, info = UOp.sink(*bodies.popitem()[1], arg=calls[0].body.arg), sum([c.arg.hcq for c in calls[1:]], calls[0].arg.hcq)
  return calls[0].replace(src=(sink, *[a for c in calls for a in c.src[1:]]), arg=replace(calls[0].arg, hcq=info))

def sched_batches(l:UOp, profile:bool) -> UOp:
  l = enqueue(l, profile)
  if VIZ: graph_rewrite(l, PatternMatcher([]), name="View Queue Programs")
  return l

# **** 3. encode

class QueueRenderer(Renderer):
  isel_matcher: PatternMatcher
  def ctx(self, q:UOp) -> Any: return (q.device,)
  def select_line(self, u:UOp, ctx:Any) -> list[UOp|int]:
    if (words:=self.isel_matcher.rewrite(u, ctx)) is not None: return words
    if u.op in {Ops.PARAM, Ops.BARRIER}: return [] # nothing to start or flush
    raise RuntimeError(f"cannot lower {u.op} to queue words:\n{u.render_uir()}")
  def select(self, q:UOp, lines:tuple[UOp, ...]) -> list[UOp|int]:
    # the queue is the first line
    ctx = self.ctx(q)
    return [w for u in (q, *lines) for w in self.select_line(u, ctx)]

def encode_words(words:Sequence[UOp|int]) -> tuple[bytes, list[tuple[int, UOp]]]:
  blob, patches = bytearray(), list[tuple[int, UOp]]()
  for w in words:
    if isinstance(w, int): blob += struct.pack("I", truncate[dtypes.u32](w))
    else:
      # look through casts
      inner = w
      while inner.op is Ops.CAST: inner = inner.src[0]
      if inner.op is Ops.BINARY: blob += inner.arg
      elif inner.op is Ops.CONST: blob += struct.pack(unwrap(w.dtype.fmt), truncate[w.dtype](inner.val))
      else:
        patches.append((len(blob), w))
        blob += bytes(w.dtype.itemsize)
  return bytes(blob), patches

def loopify_patches(patches:Sequence[tuple[int, UOp]]) -> list[tuple[int|UOp, UOp]]: # loop over patches with the same value
  # aligned runtime words can loop
  loopable, rest = partition(patches, lambda p: p[0] % 4 == 0 and p[1].dtype.itemsize in (4, 8) and not _is_link_patch(p[1]))
  uses = {w: [o for o, _ in grp] for w, grp in itertools.groupby(sorted(loopable, key=lambda p: p[1].key), key=lambda p: p[1])}

  # a repeated word loops over a table of its offsets
  tables = {w: UOp(Ops.BINARY, arg=struct.pack(f"<{len(offs)}I", *offs)).bitcast(dtypes.u32) for w, offs in uses.items() if len(offs) > 1}
  looped = {w: table.index(UOp.range(len(uses[w]), next(UOp.unique_num))).load() for w, table in tables.items()}
  dwords = [(off + 4 * k, (w >> 32 * k).cast(dtypes.u32)) for w, off in looped.items() for k in range(w.dtype.itemsize // 4)]
  return rest + [(o, w) for o, w in loopable if w not in looped] + dwords

def assemble(s:UOp, renderer:type[QueueRenderer], device:str|None=None) -> UOp:
  # submit(lines) -> patched cmdbuf
  q, lines, deps = s.without_after.src[1], s.without_after.body.src, s.src[1:]
  blob, patches = encode_words(renderer(Device.target_for(q.device)).select(q, lines))
  cmdbuf = UOp.alloc((len(blob),), dtypes.u8, device=device or q.device, name=to_name("cmdbuf", q.arg.name)).after(*deps)
  stream = patch(cmdbuf, loopify_patches(patches), blob)

  # nested linears (like kernargs) merge into a buffer, patched before the stream
  lins = dedup([g.src[0] for g in UOp.sink(*[w for _, w in patches]).toposort() if g.op is Ops.GETADDR and g.src[0].op is Ops.LINEAR])
  if not lins: return stream

  nested, nested_patches, spans = bytearray(), list[tuple[int, UOp]](), dict[UOp, tuple[int, int]]()
  for lin in lins:
    nested += bytes(-len(nested) % 128) # each is 128 aligned in the buffer
    lin_blob, lin_patches = encode_words(lin.src)
    spans[lin] = (len(nested), len(nested) + len(lin_blob))
    nested_patches += [(len(nested) + o, w) for o, w in lin_patches]
    nested += lin_blob

  # a nested linear is its view of the buffer
  buf = UOp.alloc((len(nested),), dtypes.u8, device=q.device, name=to_name(lins[0].arg, q.arg.name))
  views = {lin: buf.shrink(((start, end),)) for lin, (start, end) in spans.items()}
  return stream.after(patch(buf.after(*deps), loopify_patches(nested_patches), bytes(nested))).substitute(views)

# **** 4. lift

def hoist_links(ctx:list[UOp], a:UOp) -> UOp|None:
  links, rest = partition(a.src[1:], lambda s: s.op is Ops.STORE and _is_link_patch(s))
  if not links: return None
  ctx.extend(links)
  return a.src[0].after(*rest)
pm_skip_links = PatternMatcher([(UPat((Ops.STORE, Ops.PROGRAM), name="u"), lambda u: panic(BottomUpGate) if _is_link_patch(u) else None)])
pm_hoist_links = PatternMatcher([(UPat(Ops.AFTER, name="a"), hoist_links)])

pm_lift_deps = PatternMatcher([
  # f(x.after(dep)) -> f(x).after(dep)
  (UPat((Ops.SHRINK, Ops.BITCAST, Ops.MSELECT, Ops.GETADDR), src=(UPat(Ops.AFTER, name="a"),), allow_any_len=True, name="u"),
   lambda a, u: u.replace(src=(a.src[0], *u.src[1:])).after(*a.src[1:])),

  # x.after(a).after(b) -> x.after(a, b)
  (UPat(Ops.AFTER, src=(UPat(Ops.AFTER, name="a"),), allow_any_len=True, name="u"), lambda a, u: a.src[0].after(*dedup([*a.src[1:], *u.src[1:]]))),
])

def _needs_arg(u:UOp) -> bool: # every address, Variable and input, a function's own params have names
  if u.op is Ops.PARAM: return u.is_variable or u.arg.name is None
  return u.op is Ops.GETADDR or (u.op in (Ops.BUFFER, Ops.ALLOC, Ops.EXTERN) and (u.addrspace is AddrSpace.GLOBAL or u.is_variable))

def add_arg(ctx:list[UOp], u:UOp) -> UOp|None:
  if not _needs_arg(u): return u.replace(arg=replace(u.arg, device=None)) if u.op is Ops.PARAM else None

  # an address is always a new arg, in terms of the args the caller passed
  own = {p: ctx[p.arg.slot].without_after for p in u.toposort() if p.op is Ops.PARAM and not _needs_arg(p)}
  slot = ctx.index(u) if u.op is not Ops.GETADDR and u in ctx else len(ctx)
  if slot == len(ctx): ctx.append(u.substitute(own, walk=True))

  if u.op is Ops.GETADDR or u.is_variable:
    return UOp.param(slot, u.commit_dtype(dtypes.i32), name=u.arg.name if u.is_variable else None, addrspace=AddrSpace.ALU).cast(u.dtype)
  name = f"{u.arg.name}_{slot}" if u.op in (Ops.ALLOC, Ops.EXTERN) and u.arg.name else None
  return UOp.param(slot, u.dtype, u.max_numel(), host_of(), name=name, volatile=u.arg.volatile)
pm_add_args = PatternMatcher([(UPat((Ops.PARAM, Ops.GETADDR, Ops.BUFFER, Ops.ALLOC, Ops.EXTERN), name="u"), add_arg)])

def lift(call:UOp) -> UOp: # callees are lifted already
  body = graph_rewrite(call.body, pm_renumber_slots, init_ctx=itertools.count, walk=True, name="renumber slots")
  body = graph_rewrite(body, pm_add_args, ctx=(args:=list(call.src[1:])), bottom_up=True, walk=True, name="lift args")
  return call.replace(src=(body, *args))
pm_lift = PatternMatcher([(UPat(Ops.CALL, src=(UPat(Ops.SINK),), allow_any_len=True, name="call"), lift)])

# **** 5. lower

def lower_call(call:UOp, device:str="CPU") -> UOp|None:
  # lower for the device that runs it, then every storage and address is an arg
  rules, lt_patches = pm_lift_deps + Compiled.pm_lower[device.split(":")[0]], list[UOp]()
  body = graph_rewrite(call.body, rules, ctx=lt_patches, bpm=pm_hoist_links, enter_calls=True, name=f"lower {device}")
  lifted = graph_rewrite(call.replace(src=(body, *call.src[1:])), pm_lift, walk=True, enter_calls=True, name="lift")

  if VIZ: graph_rewrite(UOp.sink(*dedup(lt_patches)), PatternMatcher([]), name="View Link-Time Patches")

  # link patches wait after the call
  return lifted.after(*dedup(lt_patches))

def compile_on(call:UOp, dev:str) -> tuple[UOp, tuple[UOp, ...]]: # the call of its program, and the link patches it waits for
  encoded = graph_rewrite(call, Compiled.pm_encode+pm_skip_links, bottom_up=True, enter_calls=True, name=f"encode {dev}")
  lowered = unwrap(lower_call(encoded, dev))
  fn, patches = lowered.without_after, lowered.src[1:] if lowered.op is Ops.AFTER else ()
  return to_program(fn.body, Device.renderer_for(dev, True)).call(*fn.src[1:]), patches

def submit_on(call:UOp, dev:str, queue:str) -> UOp: # another host gets a program
  program, patches = compile_on(call, dev)
  return make_submit(program, q=queue_param(dev, queue), deps=patches)
