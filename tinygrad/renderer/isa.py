import itertools
from enum import Enum
from typing import Any, Mapping
from tinygrad.dtype import dtypes, DType, AddrSpace
from tinygrad.uop.ops import UOp, Ops, GroupOp, PatternMatcher, UPat, graph_rewrite
from tinygrad.renderer import Renderer
from tinygrad.helpers import unwrap, round_up, all_same, dedup

def binary_ops(dtype:DType|tuple[DType, ...], instructions:Mapping[Ops, Enum]):
  return [(UPat(op, dtype, (UPat.var("a"), UPat.var("b"))), lambda a,b,ins=ins: a.ins(ins, b)) for op,ins in instructions.items()]

def unsupported(x:UOp): raise RuntimeError(f"no instruction for {x.op} on {x.dtype} with inputs {[s.dtype for s in x.src]}")

# an immediate has the width of its instruction, up to 32 bits
def small_imm(val:int, dtype:DType) -> UOp: return UOp.cconst(val, dtypes.i32 if dtype.itemsize > 4 else dtype)
def is_imm(x:UOp) -> bool: return x.op is Ops.CAST and x.src[0].op is Ops.CONST and x.dtype not in dtypes.floats

# a register is a REG BUFFER, a negative slot is virtual. the ones an ins defines are in the src of its NATIVE, more than one in an AFTER
def regs(u:UOp) -> tuple[UOp, ...]:
  if u.op is Ops.BUFFER and u.addrspace is AddrSpace.REG: return (u,)
  if u.op is not Ops.CALL or (src:=u.body.src[0]).op is Ops.PARAM: return ()
  return tuple(r.src[0] if r.op is Ops.CAST else r for r in (src.src if src.op is Ops.AFTER else (src,)))

def vdef(u:UOp) -> UOp|None:
  # a BITCAST or CAST that survives isel is no instruction, it reads the register of its source
  if u.op in {Ops.AFTER, Ops.BITCAST, Ops.CAST}: return vdef(u.src[0])
  return next(iter(regs(u)), None)

def rdef(u:UOp) -> UOp:
  return unwrap(r if (r:=vdef(u)) is not None and r.arg.slot >= 0 else None)

class LinearContext:
  def __init__(self, ren:'ISARenderer', uops:list[UOp]):
    self.ren, self.stack_size, self.slots = ren, 0, itertools.count(min([0]+[u.arg.slot for u in uops if u.op is Ops.BUFFER])-1, -1)
    self.choices: dict[UOp, tuple[UOp, ...]] = {} # the physical registers a virtual one can get
  def vreg(self, x:UOp, choices:tuple[UOp, ...]=()) -> UOp:
    self.choices[r:=UOp.placeholder((1,), x.dtype, next(self.slots), AddrSpace.REG)] = choices or self.ren.reg_class(x)
    return r
  def assign_spill_slot(self, r:UOp) -> int:
    offset = round_up(self.stack_size, r.nbytes())
    self.stack_size = offset + r.nbytes()
    return offset

  def add_frame(self, uops:list[UOp]) -> list[UOp]:
    ret = UOp.sink().ins(self.ren.ops.RET)
    used = {r for u in uops for r in regs(u)}
    slots = [(r, self.assign_spill_slot(r)) for r in self.ren.callee_saved if r in used]
    if not self.stack_size: return uops + [ret]
    enter, leave = self.ren.frame(self.stack_size)
    saved = [self.ren.spill(s, r) for r,s in slots]
    restored = [self.ren.fill(s, r) for r,s in slots]
    return [enter] + saved + uops + restored + [leave, ret]

# only a REG BUFFER with one element is a register, a larger one is memory whatever the shape it's viewed as
def in_register(addr:UOp) -> bool: return addr.addrspace is AddrSpace.REG and addr.buf_uop.max_numel() == 1

def scratch_buffer(ctx:itertools.count, x:UOp) -> UOp: return UOp.placeholder((x.max_numel(),), x.dtype, next(ctx), AddrSpace.LOCAL)

def gated_access(ctx:itertools.count, x:UOp):
  addr, val, gate = x.src
  local = scratch_buffer(ctx, addr)
  idx = local.index(UOp.cconst(0, dtypes.int))
  sel = gate.where(addr, idx)
  if x.op is Ops.STORE: return sel.store(val)
  return sel.after((idx if addr.max_numel() == 1 else local).store(val)).load()

def alloc_vregs(ctx:LinearContext, x:UOp) -> tuple[UOp, list[UOp]]:
  if not isinstance(x.body.arg.code, ctx.ren.ops): raise RuntimeError(f"can't call {x.body.arg.code}")
  # a compare lives only until the next flag write, so it is emitted at each reader
  if x.body.arg.code in ctx.ren.write_flags: return x, []
  before = [s for s in x.src_without_body if s.op is Ops.CALL and s.body.arg.code in ctx.ren.write_flags]
  # a STACK restricts the choice of physical registers for a definition
  defs = tuple(ctx.vreg(x, r.src) if r.op is Ops.STACK else r for r in regs(x))
  if not defs and x.dtype is not dtypes.void: defs = (ctx.vreg(x),)
  src = x.src[1]
  if x.body.arg.code in ctx.ren.two_address: before.append(src:=src.ins(ctx.ren.copy_op(x), regs=(defs[0],)))
  ret = src.ins(x.body.arg.code, *x.src[2:], dtype=x.dtype, regs=defs)
  return ret, before + [ret]

def alloc_buffer(ctx:LinearContext, x:UOp):
  if x.addrspace is AddrSpace.REG: return None
  nx, lst = alloc_vregs(ctx, addr:=ctx.ren.stack_address(ctx.stack_size))
  ctx.stack_size += round_up(x.max_numel()*x.dtype.itemsize, ctx.ren.vector_bytes or 1)
  return nx, [addr.src[1]] + lst

# a LABEL marks its src, the start of a loop its RANGE and the exit of a loop a distinct marker. a jump's first src is what its LABEL marks
# the loop body reads AFTER(index, RANGE), a void range has an explicit backedge
def lower_range(ctx:LinearContext, x:UOp) -> tuple[UOp, list[UOp]]:
  start = x.ins(ctx.ren.ops.LABEL, dtype=dtypes.void)
  if x.dtype is dtypes.void: return x, [x, start]
  idx = small_imm(0, x.dtype).ins(ctx.ren.ops.MOVi, dtype=x.dtype, regs=(ctx.vreg(x),))
  jump, test = ctx.ren.loop_exit(idx, x.src[0].without_after)
  return idx.after(x), [idx, x, start, test, start.ins(jump, test)]

def lower_end(ctx:LinearContext, x:UOp, c:UOp) -> tuple[UOp, list[UOp]]:
  inc = c.ins(ctx.ren.ops.ADDi, small_imm(1, c.dtype), regs=regs(c.src[0]))
  end = x.replace(src=(x.src[0], c.src[1]))
  jump = c.src[1].ins(ctx.ren.ops.JMP, dtype=dtypes.void)
  exit_label = c.src[1].ins(ctx.ren.ops.LABEL, dtype=dtypes.void).ins(ctx.ren.ops.LABEL)
  return end, [inc, end, jump, exit_label]

# a REG array lives in vector registers if all accesses cover whole, aligned ones, else in scratch space
def legalize_vectors(ctx:itertools.count, sink:UOp, width:int, split:PatternMatcher):
  addrs = [u for u in sink.toposort() if u.op in {Ops.INDEX, Ops.SHRINK} and u.addrspace is AddrSpace.REG and u.buf_uop.max_numel() > 1]
  subs: dict[UOp, UOp] = {}
  for b in dedup(a.buf_uop for a in addrs):
    n, uses = width//b.dtype.itemsize, [a for a in addrs if a.buf_uop is b]
    if all(a.op is Ops.SHRINK and (a.src[0] is b or a.src[0].op is Ops.AFTER and a.src[0].src[0] is b) and a.max_numel() == n and
           is_imm(a.src[1]) and a.src[1].val%n == 0 for a in uses):
      parts = [UOp.placeholder((n,), b.dtype, next(ctx), AddrSpace.REG) for _ in range(b.max_numel()//n)]
      for a in uses: subs[a] = parts[a.src[1].val//n].after(*a.src[0].src[1:])
    else: subs[b] = scratch_buffer(ctx, b)
  return graph_rewrite(sink.substitute(subs), split, ctx=width)

# a join keeps its flat shape until the next split or a narrowing cast
def halves(x:UOp):
  if x.op is Ops.RESHAPE: return x.src[0].src
  n = x.max_numel()//2
  if x.op is Ops.STACK: return UOp.stack(*x.src[:n]), UOp.stack(*x.src[n:])
  return tuple(UOp(Ops.SHRINK, src=(x, UOp.cconst(i, dtypes.int), UOp.cconst(n, dtypes.int))) for i in (0, n))

def split_vector(ctx:int, x:UOp):
  if x.addrspace is not AddrSpace.ALU or x.ndim != 1: return None
  if x.op is Ops.STACK and x.src[0].op is Ops.INDEX:
    v = x.src[0].src[0]
    if v.shape == x.shape and all(s is v.index(UOp.cconst(i, dtypes.int)) for i,s in enumerate(x.src)): return v
  if (x.src[0] if x.op in GroupOp.Comparison else x).nbytes() <= ctx: return None
  if x.max_numel()%2: unsupported(x)
  parts = halves(x) if x.op is Ops.STACK else tuple(x.replace(src=src) for src in zip(*map(halves, x.src), strict=True))
  return UOp.stack(*parts).reshape(x.shape)

pm_split = PatternMatcher([
  (UPat(GroupOp.ALU|{Ops.CAST, Ops.STACK}, name="x"), split_vector),
  (UPat(Ops.LOAD, src=(UPat(),), name="x"), split_vector),
  (UPat(Ops.INDEX, src=(UPat(Ops.RESHAPE, src=(UPat(Ops.STACK, name="v"), UPat())), UPat.cvar().cast(name="i"))),
   lambda v,i: v.src[i.val//(n:=v.src[0].max_numel())].index(UOp.cconst(i.val%n, i.dtype))),
])

def stack_scratch(ctx:itertools.count, x:UOp):
  if x.ndim != 1 or all_same(x.src): return None
  local = scratch_buffer(ctx, x)
  return local.after(*(local.index(UOp.cconst(i, dtypes.int)).store(s) for i,s in enumerate(x.src))).load()

def store_scratch(ctx:itertools.count, x:UOp, width:int):
  addr, val, *gate = x.src
  if not 1 < val.max_numel() < width//val.dtype.itemsize: return None
  local = scratch_buffer(ctx, val)
  src = local.after(local.store(val))
  idxs = (UOp.cconst(i, dtypes.int) for i in range(val.max_numel()))
  return UOp.group(*(addr.index(i).store(src.index(i).load(), *gate) for i in idxs))

# for a renderer with vector instructions of one width
def vector_matcher(width:int, shuffles:PatternMatcher=PatternMatcher([])):
  return PatternMatcher([
    (UPat(Ops.SINK, name="sink"), lambda ctx,sink,width=width,split=pm_split+shuffles: legalize_vectors(ctx, sink, width, split)),
    (UPat(Ops.STACK, dtypes.all, name="x"), stack_scratch),
    (UPat(Ops.STORE, src=(UPat(Ops.SHRINK),), name="x", allow_any_len=True), lambda ctx,x,width=width: store_scratch(ctx, x, width)),
  ])

class ISARenderer(Renderer):
  packed_args = True
  has_local = False
  global_max = (1, 0, 0)
  code_for_op = {x: lambda: None for x in (Ops.AND, Ops.OR, Ops.SHL, Ops.SHR, Ops.CMPLT, Ops.CMPNE, Ops.FDIV)}
  extra_matcher = PatternMatcher([
    # can't cast from float to int8/16 directly and vice versa
    (UPat.var("y", dtypes.floats).cast(dtypes.int8s+dtypes.int16s, name="x"), lambda y,x: y.cast(dtypes.int32).cast(x.dtype)),
    (UPat.var("y", (dtypes.bool,)+dtypes.int8s+dtypes.int16s).cast(dtypes.floats, name="x"), lambda y,x: y.cast(dtypes.int32).cast(x.dtype)),
    # a register has no address, so the gate selects the value. the index of an array can be out of bounds if the gate is false
    (UPat(Ops.INDEX, name="addr").load(UPat.var("alt"), UPat.var("gate")), lambda addr,alt,gate:
     gate.where(addr.load(), alt) if in_register(addr) else None),
    (UPat(Ops.INDEX, name="addr").store(UPat.var("val"), UPat.var("gate")), lambda addr,val,gate:
     addr.store(gate.where(val, addr.load())) if in_register(addr) else None),
  ])
  pre_isel_matcher = PatternMatcher([
    # a false gate redirects the access to scratch space
    (UPat((Ops.LOAD, Ops.STORE), src=(UPat((Ops.INDEX, Ops.SHRINK)), UPat(), UPat()), name="x"), gated_access),
    # a REG BUFFER becomes a virtual register, or scratch space if it has more than one element
    (UPat(Ops.BUFFER, name="x"), lambda ctx,x: UOp.placeholder(x.shape, x.dtype, next(ctx), AddrSpace.LOCAL if x.max_numel() > 1 else AddrSpace.REG)
     if x.addrspace is AddrSpace.REG and x.arg.slot >= 0 else None),
  ])
  # these run before the rules of the arch, ctx is the renderer
  isel_matcher = PatternMatcher([
    (UPat(Ops.PARAM), lambda ctx: ctx.args),
    (UPat(Ops.REFPARAM, name="x"), lambda x: x.src[1]),
    (UPat.var("a").load(), lambda ctx,a:
     buf.ins(ctx.copy_op(a)) if (buf:=a.src[0] if a.op is Ops.INDEX else a).addrspace is AddrSpace.REG else None),
    (UPat.var("a").store(UPat.var("val")), lambda ctx,a,val:
     UOp(Ops.NOOP).after(val.after(buf).ins(ctx.copy_op(val), regs=regs(buf.without_after)))
     if (buf:=a.src[0] if a.op is Ops.INDEX else a).addrspace is AddrSpace.REG else None),
  ])
  pre_regalloc_matcher = PatternMatcher([
    (UPat(Ops.BUFFER, name="x"), alloc_buffer),
    (UPat(Ops.CALL, name="x"), alloc_vregs),
    (UPat(Ops.RANGE, name="x"), lower_range),
    (UPat(Ops.END, src=(UPat(), UPat(Ops.AFTER, name="c")), name="x"), lower_end),
    (UPat(GroupOp.ALU|{Ops.LOAD, Ops.STORE, Ops.BACKEDGE, Ops.SPECIAL, Ops.WMMA}, name="x"), unsupported),
    (UPat(Ops.STACK, dtypes.all, name="x"), unsupported),
  ])

  ops: Any # the instructions, the shared rules use its LABEL, MOVi, ADDi, JMP and RET
  write_flags: set
  copies: set = set() # moves that disappear when both operands get the same register
  two_address: set # instructions whose first src is also the destination
  args: UOp # the register with the address of the packed args
  sp: UOp # the stack pointer
  callee_saved: tuple[UOp, ...]
  def copy_op(self, x:UOp) -> Any: raise NotImplementedError("arch specific") # the move for a value like x
  def loop_exit(self, idx:UOp, bound:UOp) -> tuple[Any, UOp]: raise NotImplementedError("arch specific") # the jump if not idx < bound, its compare
  def stack_address(self, offset:int) -> UOp: return self.sp.ins(self.ops.ADDi, small_imm(offset, self.sp.dtype))
  def frame(self, size:int) -> list[UOp]: return [self.sp.ins(self.ops.ADDi, small_imm(n, self.sp.dtype), regs=(self.sp,)) for n in (-size, size)]
  def reg_class(self, x:UOp) -> tuple[UOp, ...]: raise NotImplementedError("arch specific")
  def spill(self, spill_slot:int, x:UOp) -> UOp: raise NotImplementedError("arch specific")
  def fill(self, spill_slot:int, x:UOp) -> UOp: raise NotImplementedError("arch specific")

  # a jump is encoded with its displacement from the start of the jump as its operand. that can make it longer, so repeat until nothing moves
  def encode(self, x:UOp) -> bytes: raise NotImplementedError("arch specific")
  def asm(self, prg:UOp) -> bytes:
    uops, pos = prg.src[1].src, list[int]()
    labels = {u.src[1]:i for i,u in enumerate(uops) if u.body.arg.code is self.ops.LABEL}
    jumps = {i:labels[u.src[1]] for i,u in enumerate(uops) if u.src[1] in labels and u.body.arg.code is not self.ops.LABEL}
    code = [b"" if i in jumps or u.body.arg.code is self.ops.LABEL else self.encode(u) for i,u in enumerate(uops)]
    while pos != (pos:=list(itertools.accumulate(map(len, code), initial=0))):
      for i,t in jumps.items(): code[i] = self.encode(uops[i].replace(src=(uops[i].body, UOp.cconst(pos[t]-pos[i], dtypes.i32))))
    return b"".join(code)
