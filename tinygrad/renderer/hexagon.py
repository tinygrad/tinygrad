# flake8: noqa: E702
# allow semicolons to put multiple ops on one line
import struct
from enum import Enum
from tinygrad.helpers import round_up, round_down, all_same, dedup
from tinygrad.dtype import dtypes, AddrSpace, bitcast
from tinygrad.uop.ops import UOp, Ops, UPat, PatternMatcher, GroupOp
from tinygrad.renderer import tc
from tinygrad.renderer.isa import ISARenderer, LinearContext, alloc_vregs, vector_matcher, regs, vdef, rdef, binary_ops, is_imm, unsupported

# the shifts of the registers in a word, named like the operands in the manual
D, DS, ST, DST, XXST = (0,), (0, 16), (16, 8), (0, 16, 8), (0, 0, 16, 8)
DU, UV, DUV, XXUV = (0, 8), (8, 16), (0, 8, 16), (0, 0, 8, 16)

class H(Enum):
  # the opcode with its end-of-packet bits, the register shifts, then the mask and the alignment of an immediate
  # a label, the steps of a division and the second result of a register pair have no opcode
  LABEL = 0; FDIV = 1; VHIGH = 2
  # moves and casts
  MOV = 0x7060c000, DS; SXTB = 0x70a0c000, DS; SXTH = 0x70e0c000, DS; ZXTB = 0x7600dfe0, DS; ZXTH = 0x70c0c000, DS
  TOINT = 0x8b80c020, DS; TOFLOAT = 0x8b40c000, DS
  MOVi = 0x7800c000, D, 0xdf3fe0, 0; ADDi = 0xb000c000, DS, 0xfe03fe0, 0; COMBINEi = 0x7320e000, DS, 0x1fe0, 0
  # scalar arithmetic, the last operand of ADDASL is its shift
  ADD = 0xf300c000, DST; MPYI = 0xed00c000, DST; AND = 0xf100c000, DST; OR = 0xf120c000, DST; XOR = 0xf160c000, DST
  ASL = 0xc640c080, DST; ASR = 0xc640c000, DST; LSR = 0xc640c040, DST; COMBINE = 0xf3e0c000, DST; ADDASL = 0xc400c000, (0, 8, 16, 5)
  SFADD = 0xeb00c000, DST; SFMPY = 0xeb40c000, DST
  # the steps of a division, the scale is in p1
  RECIP = 0xebe0c0a0, DST; FIXUPN = 0xebc0c000, DST; FIXUPD = 0xebc0c020, DST
  FMA = 0xef00c0c0, XXST; FMS = 0xef00c0e0, XXST; FMASC = 0xef60c0a0, XXST
  # comparisons write p0, the rest reads it
  CMPEQ = 0xf200c000, ST; CMPGT = 0xf240c000, ST; CMPGTU = 0xf260c000, ST; SFCMPEQ = 0xc7e0c060, ST; SFCMPGT = 0xc7e0c080, ST
  TEST = 0x8500c000, (16,); MUX = 0xf400c000, DST; SET = 0x7a00c020, D; SETNE = 0x7a00e000, D
  # memory
  LDB = 0x9100c000, DS, 0x6003fe0, 0; LDUB = 0x9120c000, DS, 0x6003fe0, 0; LDW = 0x9180c000, DS, 0x6003fe0, 2
  LDH = 0x9140c000, DS, 0x6003fe0, 1; LDUH = 0x9160c000, DS, 0x6003fe0, 1
  STB = 0xa100c000, ST, 0x60020ff, 0; STH = 0xa140c000, ST, 0x60020ff, 1; STW = 0xa180c000, ST, 0x60020ff, 2
  VLDU = 0x2800c0e0, DS, 0x2700, 7; VSTU = 0x2820c0e0, (16, 0), 0x2700, 7
  L2FETCH = 0xa680c000, ST
  # vector moves
  VMOV = 0x1e03e0e0, DU; VSPLAT = 0x19a0c020, DS; VSPLATH = 0x19c0c020, DS; EXTRACT = 0x9200c020, DUV
  VUNPACK = 0x1e01c060, DU; VUNPACKB = 0x1e01c040, DU; VUNPACKUB = 0x1e01c000, DU; VUNPACKU = 0x1e01c020, DU; VPACKE = 0x1fc0c060, DUV
  VROR = 0x1960c020, DUV; VSHUFFH = 0x1e01c0e0, DU; VSHUFF = 0x1b00e060, (0, 8, 16, 19)
  # vector arithmetic
  VADD = 0x1c40c000, DUV; VADDH = 0x1fa0c0e0, DUV; VAND = 0x1c20c0a0, DUV; VOR = 0x1c20c0c0, DUV; VXOR = 0x1c20c0e0, DUV
  VASR = 0x1fa0c000, DUV; VLSR = 0x1fa0c020, DUV; VASL = 0x1fa0c080, DUV
  VASRH = 0x1fa0c060, DUV; VLSRH = 0x1fa0c040, DUV; VASLH = 0x1fa0c0a0, DUV
  VMPY = 0x1940c000, DUV; VMPYIH = 0x1c20c080, DUV; VMPYIEO = 0x1f60c000, DUV; VMPYIE = 0x1c20e0a0, XXUV
  # vector comparisons write q0, VMUX reads it
  VGT = 0x1f80c018, UV; VGTH = 0x1f80c014, UV; VGTU = 0x1f80c028, UV; VGTUH = 0x1f80c024, UV; VMUX = 0x1ee0e000, DUV
  # control flow
  JMP = 0x5800c000, (), 0x1ff3ffe, 2; JF = 0x5c20c000, (), 0xdf20fe, 2; RET = 0x529fc000, ()

def encode(op:H, *args:int) -> bytes:
  word, shifts, *field = op.value
  registers, prefix = list(args), b''
  if field:
    mask, scale = field
    imm = registers.pop()
    # vmemu can't take an extender, R28 holds the address of a distant spill
    if op in (H.VLDU, H.VSTU) and imm >= 1024:
      base = shifts.index(16)
      prefix = encode(H.ADDi, 28, registers[base], imm)
      registers[base], imm = 28, 0
    val, half = imm >> scale, 1 << (mask.bit_count()-1)
    if val << scale != imm or not -half <= val < half:
      if half < 32: raise ValueError(f"{op} immediate {imm} out of range")
      # the prefix holds the upper 26 bits and the instruction the low 6, unscaled
      prefix = struct.pack('<I', 0x4000 | (imm >> 6 & 0x3fff) | (imm >> 4 & 0xfff0000))
      val = imm & 63
    for i in range(32):
      if mask >> i & 1: word, val = word | (val & 1) << i, val >> 1
  for reg, shift in zip(registers, shifts, strict=True): word |= reg << shift
  return prefix + struct.pack('<I', word)

# ***** registers and dtypes *****

GPR = tuple(UOp.placeholder((1,), dtypes.uint32, i, AddrSpace.REG) for i in range(30))
ARGS, SP, FREE = GPR[0], GPR[29], GPR[:28]

HVX = tuple(UOp.placeholder((32,), dtypes.uint32, 32+i, AddrSpace.REG) for i in range(32))
PAIRS = UOp.stack(*HVX[::2]), UOp.stack(*HVX[1::2])

VINT = dtypes.int32s + dtypes.int16s
SCALAR = VINT + dtypes.int8s + (dtypes.float,)
LOAD = {dtypes.int16: H.LDH, dtypes.uint16: H.LDUH, dtypes.int8: H.LDB, dtypes.uint8: H.LDUB}
STORE = {1: H.STB, 2: H.STH, 4: H.STW}
# a register holds a narrow int extended to 32 bits
EXTEND = {dtypes.int16: H.SXTH, dtypes.uint16: H.ZXTH, dtypes.int8: H.SXTB, dtypes.uint8: H.ZXTB}

# ***** before instruction selection *****

# from 2**23 on every float is an integer
def trunc(x:UOp) -> UOp:
  sign = (bits:=x.bitcast(dtypes.uint)) & 0x80000000
  whole = x.cast(dtypes.int).cast(dtypes.float).bitcast(dtypes.uint) | sign
  return ((bits ^ sign) < 0x4b000000).where(whole.bitcast(dtypes.float), x)

L2_SIZE = 1 << 20 # inferred from times on the chip

def prefetch(ctx, x:UOp, r:UOp) -> UOp|None:
  # the DSP fetches nothing ahead by itself, so each step of an outermost loop asks for the memory of the next step
  if x.ranges or any(s.op is Ops.CALL for s in x.src[0].src): return None # not outermost, or already done
  # the last load of each buffer, if its index doesn't depend on memory
  loads = {i.src[0]: i.src[1] for u in x.toposort() if u.op is Ops.LOAD and
           not (i:=u.src[0]).op_in_backward_slice_with_self(Ops.LOAD, Ops.STORE)}
  fetches, size = [], 0
  for b, idx in loads.items():
    first = idx.substitute({q: q.const_like(0) for q in idx.ranges if q is not r})
    # how far the inner loops go below (a flip) and above the first load, without the range of variables
    base, step = [i.substitute({r: r.const_like(0)}).simplify() for i in (first, idx)]
    below, above = step.vmin - base.vmin, step.vmax - base.vmax
    size += (span:=(above - below)*b.dtype.itemsize)
    lines = (span + 8192) // 128 # 8 KB is memory latency (.6 us) * bandwidth (13 GB/s)
    # for a backward walk the extra lines go before the next step
    if first.vmin < base.vmin: below -= 8192//b.dtype.itemsize
    # the start has to be mapped, and a padded load can be outside of the buffer
    start = first.substitute({r: (r + 1).minimum(r.src[0] - 1)}, walk=True) + below
    start = start.maximum(0).minimum(min(b.max_numel() - 1, idx.dtype.max))
    fetches.append(ctx.l2fetch(b.index(start), lines))
  # if this step and the next don't fit in the cache, a fetch pushes out what is in use
  if 2*size > L2_SIZE: return None
  return UOp.group(x.src[0], *fetches).end(r)

pm_prefetch = PatternMatcher([(UPat().end(UPat(Ops.RANGE, name="r"), name="x"), prefetch)])

def split_offset(base:UOp, a:UOp, b:UOp):
  if base.addrspace is not AddrSpace.GLOBAL or is_imm(a): return None
  # the memory instruction takes a signed 11-bit offset in elements, the base shares the high bits
  hi = round_down(b.val+1024, 2048)
  if hi: base = base.index(UOp.cconst(hi, dtypes.int))
  return base.index(a).index(UOp.cconst(b.val-hi, dtypes.int))

def interleave(x:UOp):
  if x.ndim != 1 or x.nbytes() != 128 or not all(s.op is Ops.INDEX and is_imm(s.src[1]) for s in x.src): return None
  rows = dedup(s.src[0] for s in x.src)
  group = next((i for i,s in enumerate(x.src) if s.src[0] is not rows[0]), 1)
  # a full register holds a whole number of repeats, so both factors are powers of two
  stride = max(2, len(rows))*group
  starts = [s.src[1].val for s in x.src[:stride:group]]
  if x.src != tuple(rows[row%len(rows)].index(UOp.cconst(start + block + lane, dtypes.int)) for block in range(0, len(x.src)//stride*group, group)
                    for row,start in enumerate(starts) for lane in range(group)): return None
  rows = [r.ins(H.VROR, UOp.cconst(i*x.dtype.itemsize, dtypes.int)) if i else r for r,i in zip(rows, starts)]
  if len(rows) == 1:
    if x.dtype not in dtypes.int16s or set(starts) != {0,32}: return None
    return UOp.native(H.VSHUFFH, shape=x.shape, dtype=x.dtype).call(rows[0])
  # each shuffle inserts one row bit above the contiguous lanes
  shift = UOp.const(-x.dtype.itemsize*group).ins(H.MOVi, dtype=dtypes.int, regs=(UOp.stack(*GPR[:8]),))
  shuffle = UOp.native(H.VSHUFF, shape=x.shape, dtype=x.dtype)
  while (n:=len(rows)//2): rows = [shuffle.call(b, shift, a) for a,b in zip(rows[:n], rows[n:])]
  return rows[0]

# a scalar register holds the two factors of k, there is a vector of products for each
def wmma(a:UOp, b:UOp, acc:UOp, x:UOp):
  k0, k1 = a.src if a.op is Ops.STACK else [a.index(UOp.cconst(i, dtypes.int)) for i in range(2)]
  pair = b.ins(H.VMPY, k0.ins(H.COMBINE, k1, dtype=dtypes.int), dtype=x.dtype, regs=PAIRS)
  return UOp.native(H.VADD, shape=x.shape, dtype=x.dtype).call(acc.ins(H.VADD, pair), pair.ins(H.VHIGH))

# ***** instruction selection *****

# typed constants become moves, instruction fields use bare integer constants
def move_const(x:UOp):
  val = bitcast(x.val, dtypes.float, dtypes.int) if x.dtype is dtypes.float else dtypes.int.const(x.dtype.const(x.val))
  return UOp.const(val).ins(H.MOVi, dtype=x.dtype)

def lt(a:UOp, b:UOp) -> UOp:
  return b.ins(H.SFCMPGT if a.dtype is dtypes.float else H.CMPGTU if a.dtype in dtypes.uints else H.CMPGT, a, dtype=dtypes.void)

def memory(x:UOp):
  addr, *data = x.src
  if x.max_numel() > 1:
    if addr.nbytes() > 128 or (data and addr.nbytes() < 128 and addr.addrspace is not AddrSpace.LOCAL): unsupported(x)
    return addr.ins(H.VSTU if data else H.VLDU, *data, UOp.const(0), dtype=x.dtype)
  offset = 0
  if addr.op is Ops.INDEX and is_imm(idx:=addr.src[1]):
    addr, offset = addr.src[0], idx.val*addr.dtype.itemsize
  return addr.ins(STORE[data[0].dtype.itemsize] if data else LOAD.get(x.dtype, H.LDW), *data, UOp.const(offset), dtype=x.dtype)

VOPS = {Ops.ADD: (H.VADD, H.VADDH), Ops.SHL: (H.VASL, H.VASLH), Ops.SHR: (H.VASR, H.VASRH),
        Ops.XOR: (H.VXOR, H.VXOR), Ops.AND: (H.VAND, H.VAND), Ops.OR: (H.VOR, H.VOR)}

def vector(x:UOp):
  if x.max_numel() <= 1 or x.addrspace is not AddrSpace.ALU: return None
  # there is no float arithmetic on vectors, a splat only copies bits
  if x.dtype not in VINT and (x.op is not Ops.STACK or x.dtype is not dtypes.float) or x.nbytes() > 128: unsupported(x)
  a, half = x.src[0], x.dtype.itemsize == 2
  if x.op is Ops.STACK and all_same(x.src):
    if is_imm(a) and a.val == 0: return HVX[31].ins(H.VXOR, HVX[31], dtype=x.dtype)
    return a.ins(H.VSPLATH if half else H.VSPLAT)
  if x.op is Ops.CAST and a.dtype in VINT+dtypes.int8s:
    if a.dtype.itemsize == x.dtype.itemsize: return None
    if a.dtype.itemsize > x.dtype.itemsize:
      lo, hi = a.base.src if a.op is Ops.RESHAPE else (a, a)
      return hi.ins(H.VPACKE, lo, dtype=x.dtype)
    src, start = (a.src[0], a.src[1].val) if a.op is Ops.SHRINK else (a, 0)
    if x.dtype.itemsize != 2*a.dtype.itemsize or start not in (0, 128//x.dtype.itemsize): unsupported(a)
    unpack = (H.VUNPACKUB, H.VUNPACKU) if a.dtype in dtypes.uints else (H.VUNPACKB, H.VUNPACK)
    pair = src.ins(unpack[a.dtype.itemsize-1], dtype=x.dtype, regs=PAIRS)
    return pair.ins(H.VHIGH) if start else pair
  if x.op is Ops.WHERE and a.op is Ops.CMPLT and a.src[0].dtype in VINT and a.src[0].dtype.itemsize == x.dtype.itemsize:
    b, c = a.src
    gt = (H.VGTU, H.VGTUH) if b.dtype in dtypes.uints else (H.VGT, H.VGTH)
    return x.src[1].ins(H.VMUX, x.src[2], c.ins(gt[half], b, dtype=dtypes.void))
  if x.op is Ops.MUL: return a.ins(H.VMPYIH, x.src[1]) if half else a.ins(H.VMPYIEO, x.src[1]).ins(H.VMPYIE, *x.src)
  if x.op not in VOPS or x.src[1].dtype.itemsize != x.dtype.itemsize: unsupported(x)
  ops = (H.VLSR, H.VLSRH) if x.op is Ops.SHR and x.dtype in dtypes.uints else VOPS[x.op]
  return a.ins(ops[half], x.src[1])

def index(base:UOp, idx:UOp, x:UOp):
  if base.addrspace is AddrSpace.ALU:
    if x.op is not Ops.INDEX or not is_imm(idx): unsupported(x)
    word, offset = divmod(idx.val*x.dtype.itemsize, 4)
    lane = base.ins(H.EXTRACT, UOp.cconst(word*4, dtypes.int), dtype=x.dtype)
    if offset: lane = lane.ins(H.LSR, UOp.cconst(offset*8, dtypes.int))
    return lane.ins(EXTEND[x.dtype]) if x.dtype in EXTEND else lane
  shift = base.dtype.itemsize.bit_length()-1
  if idx.op is Ops.SHL and idx.dtype in dtypes.int32s and is_imm(n:=idx.src[1]) and 0 <= n.val < 8-shift:
    idx, shift = idx.src[0], shift+n.val
  return base.ins(H.ADDASL, idx, UOp.const(shift), dtype=dtypes.uint)

isel_matcher = PatternMatcher([
  (UPat(set(Ops) - {Ops.PARAM}, (dtypes.int64, dtypes.double), name="x"), unsupported),
  # only a packed address has 64 bits here, nothing computes with it
  (UPat(GroupOp.ALU | {Ops.RANGE, Ops.CAST}, dtypes.uint64, name="x"), unsupported),
]) + ISARenderer.isel_matcher + PatternMatcher([
  (UPat(GroupOp.ALU | {Ops.STACK, Ops.CAST}, name="x"), vector),
  (UPat((Ops.PARAM, Ops.REFPARAM), name="p").bitcast(), lambda p: p),
  (UPat.cvar().cast(name="x"), move_const),
  # packed addresses occupy uint64 slots, only the low word holds the DSP address
  (UPat((Ops.INDEX, Ops.SHRINK, Ops.AFTER, Ops.BUFFER)).load(dtype=SCALAR+(dtypes.uint64,), name="x"), memory),
  (UPat((Ops.INDEX, Ops.SHRINK, Ops.WHERE, Ops.BUFFER)).store(UPat(dtype=SCALAR), name="x"), memory),
  # the invariant part of an address belongs in the base register
  (UPat((Ops.SHRINK, Ops.INDEX), src=(UPat.var("base"), UPat.var("a", dtypes.int32s)+UPat.var("b")), allow_any_len=True), lambda base,a,b:
   base.index(a).index(b) if base.addrspace is AddrSpace.GLOBAL and not is_imm(a) and a.ranges.keys() < b.ranges.keys() else None),
  # an index not folded into a memory instruction computes the address, including both arms of a gated access
  (UPat((Ops.INDEX, Ops.SHRINK), src=(UPat.var("base"), UPat.var("idx")), name="x", allow_any_len=True), index),
  (UPat.var("a", dtypes.float).cast(dtypes.int), lambda a: a.ins(H.TOINT, dtype=dtypes.int)),
  (UPat.var("a", dtypes.int).cast(dtypes.float), lambda a: a.ins(H.TOFLOAT, dtype=dtypes.float)),
  (UPat((Ops.CAST, Ops.BITCAST), tuple(EXTEND), (UPat.var("a", dtypes.ints),), name="x"), lambda a,x:
   a.ins(EXTEND[x.dtype], dtype=x.dtype) if x.addrspace is AddrSpace.ALU and not x.shape and a.overflows(x.dtype) else None),
  # a cast that stays reads the register of its source, so it can't change the bits
  (UPat(Ops.CAST, (dtypes.bool, dtypes.float), name="x"), unsupported),
  (UPat.var(dtype=dtypes.float).cast(name="x"), unsupported),
  (UPat.var("a") < UPat.var("b"), lambda a,b: lt(a, b).ins(H.SET, dtype=dtypes.bool)),
  (UPat((Ops.CMPEQ, Ops.CMPNE), src=(UPat.var("a"), UPat.var("b")), name="x"), lambda a,b,x:
   a.ins(H.SFCMPEQ if a.dtype is dtypes.float else H.CMPEQ, b, dtype=dtypes.void).ins(H.SET if x.op is Ops.CMPEQ else H.SETNE, dtype=dtypes.bool)),
  (UPat.var("m").where(UPat.var("a"), UPat.var("b")), lambda m,a,b: a.ins(H.MUX, b, m.ins(H.TEST, dtype=dtypes.void))),
  *binary_ops(dtypes.float, {Ops.ADD: H.SFADD, Ops.MUL: H.SFMPY, Ops.FDIV: H.FDIV}),
  *binary_ops(dtypes.int32s, {Ops.ADD: H.ADD, Ops.MUL: H.MPYI, Ops.SHL: H.ASL}),
  *binary_ops(dtypes.ints + (dtypes.bool,), {Ops.AND: H.AND, Ops.OR: H.OR, Ops.XOR: H.XOR}),
  (UPat.var("a") >> UPat.var("b"), lambda a,b: a.ins(H.LSR if a.dtype in dtypes.uints else H.ASR, b)),
])

# ***** before register allocation *****

# correctly rounded, from an estimate of 1/b that is refined twice. the steps of two divisions can't mix, they share p1
def divide(ctx:LinearContext, a:UOp, b:UOp) -> tuple[UOp, list[UOp]]:
  lst: list[UOp] = []
  def emit(op:H, x:UOp, *src:UOp) -> UOp:
    ret, ins = alloc_vregs(ctx, x.ins(op, *src, dtype=dtypes.float))
    lst.extend(ins)
    return ret
  one, sign = emit(H.MOVi, UOp.const(0x3f800000)), emit(H.MOVi, UOp.const(-2**31))
  n, d, r = emit(H.FIXUPN, a, b), emit(H.FIXUPD, a, b), emit(H.RECIP, a, b)
  r = emit(H.FMA, r, emit(H.FMS, one, d, r), r)
  q = emit(H.FMA, emit(H.AND, n, sign), n, r)
  r = emit(H.FMA, r, emit(H.FMS, one, d, r), r)
  q = emit(H.FMA, q, emit(H.FMS, n, d, q), r)
  return emit(H.FMASC, q, emit(H.FMS, n, d, q), r), lst

def fetch_pair(ctx:LinearContext, base:UOp, desc:UOp):
  # the pair is formed immediately before its use so it stays together
  pair, ins = alloc_vregs(ctx, desc.ins(H.COMBINEi, UOp.const(128), regs=(UOp.stack(*FREE[::2]), UOp.stack(*FREE[1::2]))))
  fetch = base.ins(H.L2FETCH, pair, regs(pair)[1].cast(dtypes.void), dtype=dtypes.void)
  return fetch, ins+[fetch]

class HexagonRenderer(ISARenderer):
  device = "DSP"
  tensor_cores = tc.hexagon
  vector_dtypes, vector_bytes = VINT, 128
  extra_matcher = PatternMatcher([
    (UPat.var("x", dtypes.float).trunc(), trunc),
    # an op that can leave the range of a narrow int is done in int
    (UPat((Ops.ADD, Ops.MUL, Ops.SHL), tuple(EXTEND), name="x"), lambda x:
     x.replace(src=tuple(s.cast(dtypes.int) for s in x.src)).cast(x.dtype) if not x.shape else None),
  ]) + pm_prefetch + ISARenderer.extra_matcher
  pre_isel_matcher = PatternMatcher([
    (UPat(Ops.INDEX, src=(UPat.var("base"), UPat.var("a", dtypes.int32s)+UPat.cvar().cast(name="b"))), split_offset),
  ]) + vector_matcher(vector_bytes, PatternMatcher([
    (UPat(Ops.WMMA, src=(UPat.var("a"), UPat.var("b"), UPat.var("acc")), name="x"), wmma),
    (UPat(Ops.STACK, VINT+dtypes.int8s, name="x"), interleave),
  ])) + ISARenderer.pre_isel_matcher
  isel_matcher = isel_matcher
  pre_regalloc_matcher = PatternMatcher([
    (UPat.native(H.L2FETCH).call(UPat.var("base"), UPat.var("desc")), fetch_pair),
    (UPat.native(H.VSHUFF).call(UPat.var("b"), UPat.var("shift"), UPat.var("a")), lambda ctx,b,shift,a:
     alloc_vregs(ctx, b.ins(H.VSHUFF, shift, a, regs=PAIRS))),
    (UPat.native(H.VHIGH).call(UPat.var("pair")), lambda pair: (regs(pair)[1], [])),
    (UPat.native(H.FDIV).call(UPat.var("a"), UPat.var("b")), divide),
  ]) + ISARenderer.pre_regalloc_matcher
  ops, args, sp, callee_saved = H, ARGS, SP, GPR[16:28]
  write_flags = {H.TEST, H.CMPEQ, H.CMPGT, H.CMPGTU, H.SFCMPEQ, H.SFCMPGT, H.VGT, H.VGTH, H.VGTU, H.VGTUH}
  copies = {H.MOV, H.VMOV}
  two_address = {H.VMPYIE, H.FMA, H.FMS, H.FMASC}

  def loop_exit(self, idx:UOp, bound:UOp): return H.JF, lt(idx, bound)
  def frame(self, size:int):
    # the same limit as -Wframe-larger-than in DSPCompiler
    if size > 14336: raise RuntimeError(f"Hexagon stack frame too large ({size} bytes)")
    return super().frame(round_up(size, 8))

  def supported_dtypes(self): return {dtypes.bool, *SCALAR}
  # the descriptor is a register pair, this is its low half with 16 bits for each of width and line count, fetch_pair adds the stride
  def l2fetch(self, ptr:UOp, lines:int) -> UOp: return ptr.ins(H.L2FETCH, UOp.cconst(128<<16 | lines, dtypes.int), dtype=dtypes.void)
  def copy_op(self, x:UOp): return H.MOV if self.reg_class(x) is FREE else H.VMOV
  def reg_class(self, x:UOp):
    return HVX if x.max_numel() > 1 or x.op is Ops.CALL and x.body.arg.code.name.startswith("V") else FREE
  def spill(self, spill_slot:int, x:UOp): return SP.ins(H.VSTU if rdef(x) in HVX else H.STW, x, UOp.const(spill_slot), dtype=dtypes.void)
  def fill(self, spill_slot:int, x:UOp): return SP.ins(H.VLDU if rdef(x) in HVX else H.LDW, UOp.const(spill_slot), dtype=x.dtype, regs=(x,))
  def encode(self, x:UOp) -> bytes:
    # a predicate dependency has no register field
    args = [s for s in (x,) + x.src_without_body if s.dtype is not dtypes.void]
    return encode(x.body.arg.code, *(s.val if (r:=vdef(s)) is None else r.arg.slot & 31 for s in args))
