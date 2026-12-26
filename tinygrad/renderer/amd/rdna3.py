import struct, functools, itertools
from tinygrad.dtype import dtypes, DType, AddrSpace
from tinygrad.uop import FastEnum, auto, Ops, GroupOp
from tinygrad.uop.ops import UOp, UPat, PatternMatcher
from tinygrad.renderer import tc
from tinygrad.renderer.isa import ISARenderer, LinearContext, vreg, vdef, rdef, regs, cidx
from tinygrad.renderer.cstyle import create_non_native_float_pats, pm_manual_bf16_cast
from tinygrad.renderer.amd.dsl import Reg, FixedBitField, NULL, EXEC_LO, VCC_LO, src as ds
from tinygrad.renderer.amd.elf import assemble_linear
from tinygrad.codegen.decomp.transcendental import xexp2, xlog2
from tinygrad.runtime.autogen.amd.rdna3 import ins as i3
from tinygrad.helpers import Target, ceildiv, round_up, prod

_f16, _f32, _f64, _bf16, _b1, _vd = dtypes.float16, dtypes.float32, dtypes.float64, dtypes.bfloat16, dtypes.bool, dtypes.void
_i8, _u8, _i16, _u16 = dtypes.int8, dtypes.uint8, dtypes.int16, dtypes.uint16
_i32, _u32, _i64, _u64 = dtypes.int32, dtypes.uint32, dtypes.int64, dtypes.uint64
_SUB32, _I32S, _I64S, _FLTS, _ST, _ST2 = (_i8, _u8, _i16, _u16), dtypes.int32s, dtypes.int64s, dtypes.floats, 104, 105
_SRES, _var, _AR, _AL, _AG = frozenset({0, 1, 104, 105}), UPat.var, AddrSpace.REG, AddrSpace.LOCAL, AddrSpace.GLOBAL
def vpool(w:int, lim:int=252, v0:bool=False): return tuple(UOp.placeholder((w,), _u32, 256+i, _AR) for i in range(int(v0), max(int(v0), lim-w+1)))
def spool(w:int, ex=_SRES): return tuple(UOp.placeholder((w,), _u32, i, _AR) for i in range(0, 106, w) if not any(u in ex for u in range(i, i+w)))
def dreg(r:UOp) -> Reg: return ds[r.arg.slot:r.arg.slot+n-1] if (n:=r.max_numel())>1 else ds[r.arg.slot]
def preg(u:UOp) -> Reg: return dreg(rdef(u))
_F32I = {k: ds[240+i] for i, k in enumerate((0x3f000000, 0xbf000000, 0x3f800000, 0xbf800000, 0x40000000, 0xc0000000, 0x40800000, 0xc0800000))}
_F16I = {k: ds[240+i] for i, k in enumerate((0x3800, 0xb800, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x4400, 0xc400))}
_F16_OPS = {i3.v_add_f16_e64, i3.v_sub_f16_e64, i3.v_mul_f16_e64, i3.v_fma_f16, i3.v_sqrt_f16_e64, i3.v_trunc_f16_e64, i3.v_exp_f16_e64,
  i3.v_log_f16_e64, i3.v_cmp_lt_f16_e64, i3.v_cmp_eq_f16_e64, i3.v_cmp_neq_f16_e64, i3.v_cvt_f32_f16_e64}
_FMT = {_f16: ("<H", "<e"), _f32: ("<I", "<f"), _f64: ("<Q", "<d")}
def float_bits(v:float, dt:DType) -> int:
  if dt is not _bf16: return struct.unpack(_FMT[dt][0], struct.pack(_FMT[dt][1], float(v)))[0]
  return ((u>>16)|0x40) if ((u:=struct.unpack("<I", struct.pack("<f", float(v)))[0])&0x7FFFFFFF)>0x7F800000 else (((u+0x7FFF+((u>>16)&1))>>16)&0xFFFF)
def strip_exp(u:UOp) -> UOp:
  while u.op is Ops.EXPAND and u.src[1].vmax==1: u = u.src[0]
  return u
def imm_val(u:UOp): return u.src[0].val if (u:=strip_exp(u)).op is Ops.CAST else u.val
def imm_int(u:UOp) -> int: return int(imm_val(u))
def is_imm(u:UOp) -> bool: return (u:=strip_exp(u)).op is Ops.CONST or (u.op is Ops.CAST and u.src[0].op is Ops.CONST)
def bits32(u:UOp) -> int:
  if (dt:=u.dtype) is _b1 or dt in _FLTS: return (0xFFFFFFFF if imm_val(u) else 0) if dt is _b1 else float_bits(imm_val(u), dt)
  iv = imm_int(u)
  return ((iv&0xFF)-0x100 if dt is _i8 and iv&0x80 else (iv&0xFFFF)-0x10000 if dt is _i16 and iv&0x8000 else iv)&0xFFFFFFFF
def bits64(u:UOp) -> int: return float_bits(imm_val(u), u.dtype) if u.dtype in _FLTS else imm_int(u)&0xFFFFFFFFFFFFFFFF
def inl_map(dt:DType, f16:bool=False) -> dict: return _F16I if f16 and dt is _f16 else _F32I if dt is _f32 else {}
def is_inl(b:int, dt:DType=_u32, f16:bool=False) -> bool: return b<=64 or b>=0xFFFFFFF0 or b in inl_map(dt, f16)
def enc_imm(b:int, dt:DType=_u32, f16:bool=False):
  v = b&0xFFFFFFFF
  return v if v<=64 else v-0x100000000 if v>=0xFFFFFFF0 else inl_map(dt, f16).get(v, v)
def waitcnt(vm:int=0x3f, lg:int=0x3f, ex:int=7) -> int: return (min(vm, 0x3f)<<10)|(min(lg, 0x3f)<<4)|min(ex, 7)
def mem_tbl(pfx:str, ld:bool): return {w: ((getattr(i3, f"{pfx}_load_u{w*8}"), getattr(i3, f"{pfx}_load_i{w*8}")) if w<4 else
  (getattr(i3, f"{pfx}_load_b{w*8}"),)*2) if ld else getattr(i3, f"{pfx}_store_b{w*8}") for w in (1, 2, 4, 8, 12, 16)}
_GLD, _GST, _DLD, _DST, _SLD, _SST = (mem_tbl(p, l) for p in ("global", "ds", "scratch") for l in (True, False))
class RDNA3Ops(FastEnum):
  META = auto()
  LABEL = auto()
  INST = auto()
  BRANCH = auto()
  PARAM_LD = auto()
  LID_LD = auto()
  SMOV = auto()
  VMOV = auto()
  PACK = auto()
  EXTRACT = auto()
  ADDR = auto()
  SCR_BUF = auto()
  SCR_LD = auto()
  SCR_ST = auto()
  SOP = auto()
  VOP = auto()
  V2 = auto()
  ADD64 = auto()
  SUB64 = auto()
  MUL64 = auto()
  UDIVMOD64 = auto()
  FDIV = auto()
  WMMA = auto()
  LD = auto()
  ST = auto()
  GLOAD = auto()
  GSTORE = auto()
  IF_SAVE = auto()
  EXEC_SAVE = auto()
  RNG_CMP = auto()
  RNG_INC = auto()
_O = RDNA3Ops
_TWO, _DISJ = {_O.ADD64, _O.SUB64, _O.WMMA, _O.VMOV}, {_O.MUL64, _O.UDIVMOD64, _O.FDIV, _O.GLOAD, _O.GSTORE}
_SOPS = {_O.PARAM_LD, _O.SMOV, _O.SOP, _O.IF_SAVE, _O.EXEC_SAVE}
_SALU = {Ops.ADD, Ops.SUB, Ops.MUL, Ops.AND, Ops.OR, Ops.XOR, Ops.SHL, Ops.SHR, Ops.NEG, Ops.MULACC}
def emit_op(tg, *srcs:UOp, dtype:DType=_u32) -> UOp: return UOp.native(tg, dtype=dtype).call(*srcs)
def emit_inst(ins) -> UOp: return UOp.native((_O.INST, ins), dtype=_vd).call()
def emit_lbl(k:UOp) -> UOp: return UOp.native(_O.LABEL, dtype=_vd).call(k)
def emit_br(ctor, k:UOp) -> UOp: return UOp.native((_O.BRANCH, ctor), dtype=_vd).call(k)
def cconst(v, dt:DType=_u32) -> UOp: return UOp.cconst(v, dt)
def emit_alu(tg, fn, *srcs:UOp, dtype:DType=_u32) -> UOp: return UOp.native((tg, fn), dtype=dtype).call(*srcs)
def strip_after(u:UOp) -> UOp:
  while u.op is Ops.AFTER: u = u.src[0]
  return u
def extract_dw(u:UOp, w:int, dt:DType=_u32) -> UOp:
  if strip_after(u).op in (Ops.BUFFER, Ops.PARAM): return emit_op(_O.EXTRACT, u, cconst(w), dtype=dt)
  x = UOp(Ops.INDEX, (u, UOp.const(w, _i32)))
  return x if u.dtype==dt else x.bitcast(dt) if u.dtype.itemsize==dt.itemsize else x.cast(dt)
def pack2(lo:UOp, hi:UOp, dt:DType) -> UOp: return emit_op(_O.PACK, lo, hi, dtype=dt)
def unwrap_ptr(u:UOp) -> tuple[UOp, list[UOp]]:
  deps = list[UOp]()
  while u.op in (Ops.AFTER, Ops.BITCAST):
    if u.op is Ops.AFTER: deps.extend(u.src[1:])
    u = u.src[0]
  return u, deps
def is_uniform_rng(u:UOp) -> bool: return u.op is Ops.RANGE and u.dtype not in (_vd, *_I64S) and is_sval(strip_after(u.src[0]))
def is_sgpr(u:UOp) -> bool:
  if u.op in (Ops.CAST, Ops.BITCAST): return False if u.src[0].dtype is _b1 or u.dtype in _SUB32 else is_sgpr(u.src[0])
  if u.op is Ops.AFTER or cidx(u) is not None: return is_sgpr(u.src[0])
  if (u.dtype is _b1 and u.op is not Ops.BUFFER) or u.op is Ops.PARAM or (u.op is Ops.SPECIAL and u.arg.startswith("gidx")): return True
  if u.op is Ops.RANGE or (u.op in _SALU and u.dtype in _I32S): return is_uniform_rng(u) if u.op is Ops.RANGE else all(is_sval(s) for s in u.src)
  return u.op is Ops.CALL and (((c[0] if isinstance(c:=u.body.arg.code, tuple) else c) in _SOPS) or (bool(r:=regs(u)) and 0<=r[0].arg.slot<128))
def is_sval(u:UOp) -> bool: return is_imm(u) or is_sgpr(u)
def to_vgpr(u:UOp) -> UOp:
  if is_imm(u): return pack2(cconst((b:=bits64(u))&0xFFFFFFFF).ins(_O.VMOV), cconst(b>>32).ins(_O.VMOV), u.dtype) if u.dtype.itemsize==8 else cconst(
    bits32(u)).ins(_O.VMOV, dtype=u.dtype)
  return u if not is_sgpr(u) else pack2(extract_dw(u, 0).ins(_O.VMOV), extract_dw(u, 1).ins(_O.VMOV), u.dtype) if u.dtype.itemsize>4 else u.ins(
    _O.VMOV, dtype=u.dtype)
def to_sgpr_bool(u:UOp) -> UOp: return cconst(0xFFFFFFFF if imm_val(u) else 0).ins(_O.SMOV, dtype=_b1) if is_imm(u) else u
def vop2(fn, a:UOp, b:UOp, dt:DType, comm:bool=False, rev=None) -> UOp:
  if is_sval(b) and comm and not is_sval(a): a, b = b, a
  elif is_sval(b) and rev is not None and not is_sval(a):
    return emit_alu(_O.V2, rev, to_vgpr(b) if is_imm(b) and b.dtype.itemsize==8 else b, a, dtype=dt)
  elif is_sval(b): b = to_vgpr(b)
  return emit_alu(_O.V2, fn, to_vgpr(a) if is_imm(a) and a.dtype.itemsize==8 else a, b, dtype=dt)
def vop3(fn, *srcs:UOp, dtype:DType, tag=_O.VOP) -> UOp:
  out, sgs, f16k = list[UOp](), set[UOp](), fn in _F16_OPS
  for i, s in enumerate(srcs):
    if is_imm(s) and (s.dtype.itemsize==8 or not is_inl(bits32(s), s.dtype, f16k)): s = to_vgpr(s)
    elif is_sgpr(s) and len(sgs)>=2 and s not in sgs and fn is i3.v_cndmask_b32_e64 and i==2: out[0] = to_vgpr(out[0])
    elif is_sgpr(s) and len(sgs)>=2 and s not in sgs: s = to_vgpr(s)
    elif is_sgpr(s): sgs.add(s)
    out.append(s)
  return emit_alu(tag, fn, *out, dtype=dtype)
def sop2(fn, a:UOp, b:UOp, dt:DType=_b1) -> UOp:
  ni = is_imm(a) and is_imm(b) and not is_inl(bits32(a), a.dtype) and not is_inl(bits32(b), b.dtype)
  return emit_alu(_O.SOP, fn, a, b.ins(_O.SMOV, dtype=b.dtype) if ni else b, dtype=dt)
def svop2(sf, vf, a:UOp, b:UOp, dt:DType, comm:bool=False, rev=None, sw:bool=False) -> UOp:
  return sop2(sf, b if sw else a, a if sw else b, dt) if is_sval(a) and is_sval(b) else vop2(vf, a, b, dt, comm, rev)
def wide_dt(dt:DType) -> DType: return _i32 if dt in dtypes.sints else _u32
def narrow(u:UOp, dt:DType) -> UOp: return vop3(i3.v_bfe_i32, u, cconst(0), cconst(dt.itemsize*8), dtype=dt) if dt in (_i8, _i16) else (
  vop2(i3.v_and_b32_e32, cconst(0xFF if dt is _u8 else 0xFFFF), u, dt, True) if dt in _SUB32 else u)
# ***** extra_matcher *****
def f2l(s:UOp, dst:DType) -> UOp:
  def k(v, dt=dst): return UOp.const(v, dt)
  t = (x:=s.cast(_f64) if s.dtype is _f32 else s).trunc()
  hf = ((z:=t*k(2.0**-32, _f64))<(zt:=z.trunc())).where(zt-k(1.0, _f64), zt)
  res = ((hf.cast(_i32 if dst is _i64 else _u32).cast(dst)<<k(32))|(-hf).alu(Ops.MULACC, k(2.0**32, _f64), t).cast(_u32).cast(dst)).cast(dst)
  if dst is _u64: return x.alu(Ops.CMPNE, x).where(k(0), (x<k(0.0, _f64)).where(k(0), (x<k(2.0**64, _f64)).where(res, k(0xFFFFFFFFFFFFFFFF))))
  return x.alu(Ops.CMPNE, x).where(k(0), (k(-2.0**63, _f64)<x).where((x<k(2.0**63, _f64)).where(res, k(0x7FFFFFFFFFFFFFFF)), k(-(1<<63))))
def l2f(s:UOp, to32:bool) -> UOp:
  cp32 = UOp.const(2.0**32, _f64)
  if not to32: return (s>>UOp.const(32, s.dtype)).cast(wide_dt(s.dtype)).cast(_f64).alu(Ops.MULACC, cp32, s.cast(_u32).cast(_f64))
  sg, neg, u32z = s.dtype is _i64, s<UOp.const(0, s.dtype), UOp.const(0, _u32)
  lo, hi = (ax:=neg.where(UOp.const(0, _u64)-s.cast(_u64), s.cast(_u64)) if sg else s).cast(_u32), (ax>>UOp.const(32, _u64)).cast(_u32)
  st = (lo&UOp.const(0xFFFFF000, _u32))|(lo&UOp.const(0xFFF, _u32)).alu(Ops.CMPNE, u32z).where(UOp.const(0x1000, _u32), u32z)
  val = hi.cast(_f64).alu(Ops.MULACC, cp32, (hi<UOp.const(0x00200000, _u32)).where(lo, st).cast(_f64)).cast(_f32)
  return neg.where(-val, val) if sg else val
def sdivmod(a:UOp, b:UOp, md:bool) -> UOp:
  dt, ud = (_i64, _u64) if _i64 in (a.dtype, b.dtype) else (_i32, _u32)
  an, bn = a<UOp.const(0, dt), b<UOp.const(0, dt)
  aa, ba = an.where(UOp.const(0, ud)-a.cast(ud), a.cast(ud)), bn.where(UOp.const(0, ud)-b.cast(ud), b.cast(ud))
  return (an if md else (an^bn)).where(UOp.const(0, dt)-(r:=aa.alu(Ops.TRUNCMOD if md else Ops.TRUNCDIV, ba).cast(dt)), r)
def lower_cast(x:UOp) -> UOp|None:
  s, dst = x.src[0], x.dtype
  if s.op is Ops.CONST or s.dtype==dst: return None
  if _f16 in (s.dtype, dst) and (dst if s.dtype is _f16 else s.dtype) in (_f64, _bf16)+dtypes.ints: return s.cast(_f32).cast(dst)
  if s.dtype in (_f32, _f64) and dst in _I64S: return f2l(s, dst)
  if s.dtype in _I64S and dst in (_f64, _f32): return l2f(s, dst is _f32)
  if s.dtype in _SUB32 and dst in (_f32, _f64): return s.cast(wide_dt(s.dtype)).cast(dst)
  if dst in _SUB32 and s.dtype in (_f32, _f64): return s.cast(wide_dt(dst)).cast(dst)
  return s.cast(_u32).cast(dst) if s.dtype is _b1 and dst in (_f32, _f64) else None
extra_matcher = tc.pm_validate_wmma_rdna3 + create_non_native_float_pats((_bf16,)) + pm_manual_bf16_cast + PatternMatcher([
  (UPat(Ops.EXP2, _f64, (_var("d"),)), xexp2), (UPat(Ops.LOG2, _f64, (_var("d"),)), xlog2), (UPat(Ops.CAST, name="x"), lower_cast),
  (UPat(Ops.FDIV, _f16, (_var("a"), _var("b"))), lambda a, b: a.cast(_f32).alu(Ops.FDIV, b.cast(_f32)).cast(_f16)),
  (_var("x", _b1).alu(Ops.CMPNE, _var("y")), lambda x, y: x^y), (_var("x", _b1).alu(Ops.CMPEQ, _var("y")), lambda x, y: (x^y)^True),
  (_var("x", _b1)<_var("y"), lambda x, y: (x^True)&y),
  (UPat(_SALU|{Ops.TRUNCDIV, Ops.TRUNCMOD}, _SUB32, name="x"), lambda x: UOp(x.op, tuple(
    s.cast(wide_dt(x.dtype)) if s.dtype in _SUB32 or (s.dtype is _b1 and x.op is not Ops.WHERE) else s for s in x.src), x.arg).cast(x.dtype)),
  (UPat(GroupOp.Comparison, src=(UPat(dtype=_SUB32), UPat()), name="x"),
   lambda x: UOp(x.op, tuple(s.cast(wide_dt(x.src[0].dtype)) for s in x.src), x.arg)),
  (UPat(Ops.WHERE, _SUB32, name="x"), lambda x: x.src[0].where(x.src[1].cast(wide_dt(x.dtype)), x.src[2].cast(wide_dt(x.dtype))).cast(x.dtype)),
  (UPat(Ops.TRUNCDIV, (_i32, _i64), (_var("a"), _var("b"))), lambda a, b: sdivmod(a, b, False)),
  (UPat(Ops.TRUNCMOD, _i64, (_var("a"), _var("b"))), lambda a, b: sdivmod(a, b, True)),
  (UPat(Ops.TRUNCMOD, _I32S, (_var("x"), _var("y"))), lambda x, y: x-y*x.alu(Ops.TRUNCDIV, y)),
  (UPat(Ops.INDEX, name="a").load(_var("alt"), _var("g")), lambda a, alt, g: g.where(a.load(), alt) if a.src[0].addrspace is _AR else None),
  (UPat(Ops.INDEX, name="a").store(_var("v"), _var("g")), lambda a, v, g: a.store(g.where(v, a.load())) if a.src[0].addrspace is _AR else None)])
# ***** pre_isel_matcher *****
def scaled_off(i:UOp, sc:int, idt:DType) -> UOp:
  if is_imm(i): return cconst(imm_int(i)*sc, idt)
  bi = i.cast(idt)
  return bi if sc==1 else (bi<<cconst(sc.bit_length()-1, idt) if not (sc&(sc-1)) else bi*cconst(sc, idt))
def split_regbuf(ctx, x:UOp) -> UOp|None:
  topo, rep = list(x.toposort()), dict[UOp, UOp]()
  for rb in (u for u in topo if u.op is Ops.BUFFER and u.addrspace is _AR and u.max_numel()>1):
    sts = [u for u in topo if u.op is Ops.STORE and u.src[0].op is Ops.INDEX and u.src[0].src[0].without_after is rb]
    lds = [u for u in topo if u.op is Ops.LOAD and u.src[0].op is Ops.INDEX and u.src[0].src[0].without_after is rb]
    if not sts: continue
    n, dt, isz = rb.max_numel(), rb.dtype, rb.dtype.itemsize
    if any(not is_imm(u.src[0].src[1]) for u in sts+lds):
      rep[rb] = scr = UOp.native(_O.SCR_BUF, dtype=dt).call(cconst(n*isz, _i32), cconst(min(isz, 8), _i32))
      rep |= {u: emit_op(_O.SCR_LD, sd, bo, cconst(isz), cconst(int(dt in (_i8, _i16))), cconst(int(dt is _b1)), dtype=u.dtype) if u.op is Ops.LOAD
        else emit_op(_O.SCR_ST, sd, bo, u.src[1], cconst(isz), cconst(int(dt is _b1)), dtype=_vd) for u in sts+lds for sd, bo in (
        (scr.after(*u.src[0].src[0].src[1:]) if u.src[0].src[0].op is Ops.AFTER else scr, scaled_off(u.src[0].src[1], isz, _u32)),)}
      continue
    by_af: dict[UOp, list[tuple[UOp, int, UOp]]] = {}
    for u in sts: by_af.setdefault(u.src[0].src[0], []).append((u, imm_int(u.src[0].src[1]), u.src[1]))
    tiles, used, st_set, st_map = list[list[int]](), set[int](), set(sts), dict[UOp, UOp]()
    for items in by_af.values():
      grps: dict[UOp, list[tuple[int, int]]] = {}
      for _, idx, val in items:
        if (v:=val.src[0] if val.op is Ops.CAST and val.src[0].op is Ops.INDEX else val).op is Ops.INDEX and is_imm(v.src[1]) and (
          (s0:=v.src[0]).op is Ops.WMMA or (s0.op is Ops.STACK and any(e.op is Ops.INDEX and e.src[0].op is Ops.WMMA for e in s0.src))):
          grps.setdefault(s0, []).append((imm_int(v.src[1]), idx))
      for sp in (sorted(ps) for ps in grps.values()):
        if len(sp)==8 and [l for l, _ in sp]==list(range(8)) and not used.intersection(ixs:=[i for _, i in sp]) and all(
          len({i for _, i, _ in its if i in ixs}) in (0, 8) for its in by_af.values()): tiles, used = tiles+[ixs], used|set(ixs)
    bmap = {i: (tb, k, True) for ti in tiles for tb in (UOp.placeholder((8,), dt, next(ctx), _AR),) for k, i in enumerate(ti)} | {
      i: (UOp.placeholder((1,), dt, next(ctx), _AR), 0, False) for i in range(n) if i not in used}
    def dep(af, b): return b.after(*dict.fromkeys(ds_)) if af is not rb and af.op is Ops.AFTER and (ds_:=[d for s in af.src[1:] for d in (
      [st_map[s]] if s in st_map and st_map[s].src[0].without_after is b else ([] if s in st_set else [rep.get(s, s)]))]) else b
    for af, items in by_af.items():
      grp_b: dict[UOp, list[tuple[UOp, int, UOp, bool]]] = {}
      for st_u, idx, val in items: grp_b.setdefault((t:=bmap[idx])[0], []).append((st_u, t[1], val, t[2]))
      for b, lst in grp_b.items():
        lst.sort(key=lambda t: t[1])
        st_map |= {st_u: dep(af, b).store(UOp.stack(*[v for _, _, v, _ in lst]) if lst[0][3] else lst[0][2]) for st_u, _, _, _ in lst}
    rep |= st_map | {u: u.src[0].after(*dict.fromkeys(st_map.get(s, rep.get(s, s)) for s in u.src[1:])) for u in topo
      if u.op is Ops.AFTER and u.src[0].op is Ops.STACK and any(s in st_map for s in u.src[1:])} | {
      u: (dep(u.src[0].src[0], b).index(UOp.const(k, _i32)) if is_t else dep(u.src[0].src[0], b)).load()
      for u in lds for b, k, is_t in (bmap[imm_int(u.src[0].src[1])],)}
  return x.substitute(rep) if rep else None
def bounds(u:UOp) -> tuple[int, int]|None:
  nb = u.dtype.itemsize*8
  def ok(lo, hi): return (0<=lo and hi<(1<<nb)) if u.dtype in dtypes.uints else (-(1<<(nb-1))<=lo and hi<(1<<(nb-1)))
  if is_imm(u) and u.dtype in dtypes.ints: return (v:=imm_int(u)), v
  if u.op in (Ops.SPECIAL, Ops.RANGE) and u.src and isinstance(u.src[0].vmax, int): return 0, max(0, int(u.src[0].vmax)-int(u.op is Ops.RANGE))
  if u.op is Ops.CAST and u.dtype in dtypes.ints and u.src[0].dtype in dtypes.ints and (b:=bounds(u.src[0])): return b if ok(*b) else None
  if u.op is Ops.AND and len(u.src)==2 and is_imm(u.src[1]) and (m:=imm_int(u.src[1]))>=0: return 0, m
  if u.op is Ops.SHL:
    return (res if len(u.src)==2 and is_imm(u.src[1]) and 0<=(sh:=imm_int(u.src[1]))<nb and (b:=bounds(u.src[0])) and ok(*(res:=(b[0]<<sh, b[1]<<sh)))
      else None)
  elif u.op in (Ops.ADD, Ops.MUL, Ops.MULACC) and all(bounds(s) is not None for s in u.src):
    bs = [b for s in u.src if (b:=bounds(s)) is not None]
    ps = (bs[0][0]*bs[1][0], bs[0][0]*bs[1][1], bs[0][1]*bs[1][0], bs[0][1]*bs[1][1])
    res = (bs[0][0]+bs[1][0], bs[0][1]+bs[1][1]) if u.op is Ops.ADD else (min(ps)+(bs[2][0] if len(bs)>2 else 0),
      max(ps)+(bs[2][1] if len(bs)>2 else 0))
  else: return (u.vmin, u.vmax) if isinstance(u.vmin, int) and isinstance(u.vmax, int) else None
  return res if ok(*res) else None
def pre_addr(x:UOp) -> UOp|None:
  if (x.op is Ops.INDEX and len(x.src)!=2) or (x.src[1].op is Ops.CALL and x.src[1].body.arg.code is _O.ADDR): return None
  if (base:=unwrap_ptr(x.src[0])[0]).addrspace not in (_AG, _AL): return None
  is_ds, idx, sc, disp = base.addrspace is _AL, x.src[1], x.dtype.itemsize, 0
  nb = imm_int(x.src[2])*sc if x.op is Ops.SHRINK and len(x.src)==3 and is_imm(x.src[2]) else sc
  lo, hi = (0, 65535) if is_ds else (-4096, 4095)
  if is_imm(idx) and lo<=(v:=imm_int(idx)*sc)<=hi: idx, disp = cconst(0), v
  elif idx.op is Ops.ADD and (pair:=((idx.src[0], idx.src[1]) if is_imm(idx.src[1]) else (idx.src[1], idx.src[0]) if is_imm(idx.src[0]) else None)):
    other, c = pair[0], imm_int(pair[1])*sc
    if lo<=c<=hi: idx, disp = other, c
    elif not is_ds and c>hi and (b0:=bounds(other)) and b0[0]>=0 and b0[1]*sc+c+max(nb, 16)<=(1<<32):
      return x.replace(src=(x.src[0], emit_op(_O.ADDR, scaled_off(other, sc, _u32)+cconst(c&~4095, _u32), cconst(c&4095, _i32), cconst(1, _i32)))+
        x.src[2:])
  if is_imm(idx):
    v = imm_int(idx)*sc
    u32s, boff = 0<=v and v+max(nb, 16)<=(1<<32), cconst(v, _u32 if 0<=v and v+max(nb, 16)<=(1<<32) else _i64 if v<0 else _u64)
  else:
    bd = bounds(idx)
    u32s = bd is not None and bd[0]>=0 and bd[1]*sc+max(nb, 16)<=(1<<32)
    boff = scaled_off(idx, sc, _u32 if u32s else _i64)
  return x.replace(src=(x.src[0], emit_op(_O.ADDR, boff, cconst(disp, _i32), cconst(int(u32s), _i32), dtype=boff.dtype))+x.src[2:])
pre_isel_matcher = PatternMatcher([
  (UPat(Ops.BUFFER, name="x"), lambda ctx, x: UOp.placeholder(x.shape, x.dtype, next(ctx), _AR) if x.addrspace is _AR and x.arg.slot>=0 else None),
  (UPat((Ops.INDEX, Ops.SHRINK), name="x"), pre_addr), (UPat(Ops.SINK, name="x"), split_regbuf)])
# ***** memory & WMMA helpers *****
def mem_chunks(nb:int) -> list[tuple[int, int]]:
  out, off = list[tuple[int, int]](), 0
  while off<nb: out, off = out+[(off, sz:=next(s for s in (16, 12, 8, 4, 2, 1) if s<=nb-off))], off+sz
  return out
def vec_elems(u:UOp, n:int): return list(u.src[:n]) if u.op is Ops.STACK else [u]*n if u.max_numel()==1 else [u.index(i) for i in range(n)]
def slice_dw(pk:UOp, i:int, ndw:int) -> UOp: return extract_dw(pk, i) if ndw==1 else emit_op(_O.PACK, *[extract_dw(pk, i+k) for k in range(ndw)])
def unpack_raw(raw:UOp, n:int, dt:DType) -> UOp:
  if n==1: return vop3(i3.v_cmp_ne_u32_e64, raw, cconst(0), dtype=_b1, tag=_O.SOP) if dt is _b1 else raw.cast(dt) if raw.dtype is not dt else raw
  isz, ndw = dt.itemsize, ceildiv(n*dt.itemsize, 4)
  if isz==4: return UOp.stack(*[extract_dw(raw, i, dt) if ndw>1 else raw.bitcast(dt) for i in range(n)])
  if isz==8: return UOp.stack(*[pack2(extract_dw(raw, 2*i), extract_dw(raw, 2*i+1), dt) for i in range(n)])
  per, fn = 4//isz, i3.v_bfe_i32 if dt in (_i8, _i16) else i3.v_bfe_u32
  return UOp.stack(*[vop3(fn, extract_dw(raw, i//per) if ndw>1 else raw, cconst((i%per)*isz*8), cconst(isz*8), dtype=dt) for i in range(n)])
def strip_bc(u:UOp) -> UOp:
  while u.op is Ops.BITCAST or (u.op is Ops.CAST and u.src[0].dtype==u.dtype): u = u.src[0]
  return u
def dw_slice(u:UOp) -> tuple[UOp, int]|None:
  u = u.src[0] if (u:=strip_bc(u)).op is Ops.CAST and u.src[0].op is Ops.INDEX else u
  return (u.src[0], ci) if (ci:=cidx(u)) is not None else ((s[0], imm_int(s[1])) if u.op is Ops.CALL and
    u.body.arg.code is _O.EXTRACT and is_imm((s:=u.src_without_body)[1]) else None)
def reg_dwords(u:UOp) -> int:
  if (u:=strip_after(u)).op is Ops.BUFFER and u.addrspace is _AR: return u.max_numel()*(2 if u.dtype.itemsize==8 else 1)
  if u.op is not Ops.CALL: return 0
  t, s = c[0] if isinstance(c:=u.body.arg.code, tuple) else c, u.src_without_body
  return (8 if t is _O.WMMA else len(s) if t is _O.PACK else ceildiv(imm_int(s[2 if t is _O.LD else 5]), 4) if t in (_O.LD, _O.GLOAD) else
    2 if t in (_O.ADD64, _O.SUB64, _O.MUL64, _O.UDIVMOD64, _O.FDIV) and u.dtype.itemsize==8 else (2 if imm_int(s[1])==8 else 1)
    if t is _O.PARAM_LD else 0)
def pack_dws(dws:list[UOp]) -> UOp:
  if len(dws)>1 and all((s:=dw_slice(d)) is not None for d in dws) and len({s[0] for d in dws if (s:=dw_slice(d))})==1:
    if [s[1] for d in dws if (s:=dw_slice(d))]==list(range(len(dws))) and (s0:=dw_slice(dws[0])) is not None and reg_dwords(s0[0])==len(dws):
      return s0[0]
  return dws[0] if len(dws)==1 else emit_op(_O.PACK, *dws)
def bfe_match(u:UOp, bits:int) -> tuple[UOp, int]|None:
  return (s[0], imm_int(s[1])) if (u:=strip_bc(u)).op is Ops.CALL and u.body.arg.code in ((_O.VOP, i3.v_bfe_u32), (_O.VOP, i3.v_bfe_i32)) and (
    is_imm((s:=u.src_without_body)[1]) and is_imm(s[2]) and imm_int(s[2])==bits) else None
def is_zext(u:UOp, bits:int) -> bool:
  if (pu:=strip_bc(u)).op is Ops.LOAD and len(pu.src)==1 and pu.dtype in (_u8, _u16, _f16, _bf16) and pu.dtype.itemsize*8==bits: return True
  return pu.op is Ops.CALL and ((c:=pu.body.arg.code) in ((_O.VOP, i3.v_bfe_u32), (_O.V2, i3.v_and_b32_e32)) or (
    c is _O.LD and imm_int(pu.src_without_body[2])*8==bits and not imm_int(pu.src_without_body[4])))
def unpack_addr(addr:UOp) -> tuple[bool, UOp, UOp, int, bool]:
  deps, a = list[UOp](), addr
  while a.op is Ops.AFTER: deps, a = deps+list(a.src[1:]), a.src[0]
  hit = a.op in (Ops.INDEX, Ops.SHRINK) and a.src[1].op is Ops.CALL and a.src[1].body.arg.code is _O.ADDR
  base, bdeps = unwrap_ptr(a.src[0] if hit else a)
  off, disp, u32s = a.src[1].src_without_body if hit else (cconst(0), cconst(0), cconst(1))
  return base.addrspace is _AL, (base.after(*(deps+bdeps)) if deps or bdeps else base), off, imm_int(disp), bool(imm_val(u32s))
def addr_pair(is_ds:bool, base:UOp, off:UOp, disp:int, coff:int, u32s:bool) -> tuple[UOp, UOp, int]:
  ao = off if (0<=disp+coff<=65535 if is_ds else -4096<=disp+coff<=4095) else (
    emit_op(_O.ADD64, to_vgpr(off), to_vgpr(cconst(coff, _i64)), dtype=_i64) if off.dtype.itemsize==8 or (not is_ds and not u32s)
    else vop2(i3.v_add_nc_u32_e32, cconst(coff), to_vgpr(off), off.dtype, True))
  cd = disp+coff if ao is off else disp
  if is_ds: return base, extract_dw(to_vgpr(ao), 0) if ao.dtype.itemsize==8 else to_vgpr(ao), cd
  if u32s and is_sgpr(base) and ao.dtype.itemsize<8: return base, to_vgpr(ao), cd
  hi = vop2(i3.v_ashrrev_i32_e32, cconst(31), to_vgpr(ao), _i32) if ao.dtype in dtypes.sints else cconst(0).ins(_O.VMOV)
  return cconst(0), emit_op(_O.ADD64, to_vgpr(ao if ao.dtype.itemsize==8 else pack2(to_vgpr(ao), hi, _u64)),
    pack2(extract_dw(base, 0).ins(_O.VMOV), extract_dw(base, 1).ins(_O.VMOV), _u64), dtype=_u64), cd
def ld_raw(ld:UOp, dt:DType=_u32, is_s:bool=False, alt:UOp|None=None, gate:UOp|None=None) -> UOp|None:
  if ld.op is not Ops.LOAD or (alt is None and len(ld.src)!=1) or unwrap_ptr(ld.src[0])[0].addrspace not in (_AG, _AL): return None
  is_ds, bb, off, disp, u32s = unpack_addr(ld.src[0])
  n, cs, dws, di = ld.max_numel(), mem_chunks(ld.max_numel()*ld.dtype.itemsize), list[UOp](), 0
  apk = pack_elems(alt, n, ld.dtype) if alt is not None else None
  for coff, sz in cs:
    ndw, (ba, av, cd), od = ceildiv(sz, 4), addr_pair(is_ds, bb, off, disp, coff, u32s), dt if len(cs)==1 else _u32
    ap = alt if len(cs)==1 and n==1 and ndw==1 and alt is not None and is_imm(alt) and is_inl(bits32(alt), alt.dtype) else (
      to_vgpr(apk) if len(cs)==1 and apk is not None else slice_dw(apk, di, ndw) if apk is not None else cconst(0))
    r = emit_op(_O.GLOAD, ba, av, ap, to_sgpr_bool(gate), cconst(int(is_ds)), cconst(sz), cconst(cd), cconst(int(is_s)), dtype=od) if (
      gate is not None and apk is not None) else emit_op(_O.LD, ba, av, cconst(sz), cconst(cd), cconst(int(is_s)), cconst(int(is_ds)), dtype=od)
    if len(cs)==1: return r
    dws, di = dws+[extract_dw(r, k) if ndw>1 else r for k in range(ndw)], di+ndw
  return pack_dws(dws)
def pack_elems(val:UOp, n:int, dt:DType, mem:bool=True) -> UOp:
  es, isz = vec_elems(val, n), dt.itemsize
  if mem and dt is _b1: es = [cconst(int(bool(imm_val(e))), _u8) if is_imm(e) else vop3(i3.v_cndmask_b32_e64, cconst(0), cconst(1),
    to_sgpr_bool(e), dtype=_u8) for e in es]
  if n==1 and mem: return to_vgpr(es[0])
  if isz==8: return pack_dws([d for e in es for ev in (to_vgpr(e),) for d in (extract_dw(ev, 0), extract_dw(ev, 1))])
  if not mem or isz==4: return pack_dws([to_vgpr(e) for e in es])
  step, bits, mask, dws = 4//isz, isz*8, (1<<(isz*8))-1, list[UOp]()
  def zload(e):
    v = ld_raw(e) if e.op is Ops.LOAD and e.dtype in (_i8, _i16) and e.dtype.itemsize*8==bits else None
    return r if is_zext(r:=v if v is not None else to_vgpr(e), bits) else vop2(i3.v_and_b32_e32, cconst(mask), r, _u32)
  for i in range(0, n, step):
    bs = [bfe_match(es[i+k], bits) for k in range(step)] if i+step<=n else []
    if bs and all(b is not None for b in bs) and len({b[0] for b in bs if b})==1 and [b[1] for b in bs if b]==[k*bits for k in range(step)]:
      if bs[0] is not None: dws.append(bs[0][0])
    else: dws.append(functools.reduce(lambda a, k: vop3(i3.v_lshl_or_b32, zload(es[i+k]), cconst(k*bits), a, dtype=_u32),
      range(1, min(step, n-i)), zload(es[i])))
  return pack_dws(dws)
def split_reg_addr(addr:UOp) -> tuple[UOp, UOp|None]:
  base, bd = unwrap_ptr(addr)
  b0 = base.src[0] if base.op is Ops.INDEX else base
  return (b0.after(*bd) if bd else b0), (base.src[1] if base.op is Ops.INDEX else None)
def emit_ld(x:UOp, addr:UOp, alt:UOp|None=None, gate:UOp|None=None) -> UOp|None:
  if unwrap_ptr(addr)[0].addrspace is _AR:
    if alt is not None: return None
    rb, ri = split_reg_addr(addr)
    if ri is not None and is_imm(ri) and strip_after(rb).max_numel()>1:
      i = imm_int(ri)
      return pack2(extract_dw(rb, 2*i), extract_dw(rb, 2*i+1), x.dtype) if x.dtype.itemsize==8 else extract_dw(rb, i, x.dtype)
    return UOp.stack(*[extract_dw(rb, k, x.dtype) for k in range(x.max_numel())]) if x.max_numel()>1 else rb.ins(_O.VMOV, dtype=x.dtype)
  r = ld_raw(x, x.dtype if x.max_numel()==1 else _u32, x.dtype in (_i8, _i16), alt, gate)
  return unpack_raw(r, x.max_numel(), x.dtype) if r is not None else None
def emit_st(x:UOp, addr:UOp, val:UOp, gate:UOp|None=None) -> UOp|None:
  if unwrap_ptr(addr)[0].addrspace is _AR:
    if gate is not None: return None
    rb, n, es = (buf:=split_reg_addr(addr)[0]).without_after, val.max_numel(), vec_elems(val, val.max_numel())
    return UOp(Ops.NOOP).after((ims:=[cconst(bits32(e), e.dtype) for e in es])[0].after(buf).ins(_O.PACK, *ims[1:], dtype=val.dtype, regs=(rb,))
      if n>1 and all(is_imm(e) for e in es) else (pack_elems(val, n, val.dtype, False) if n>1 else to_vgpr(val)).after(buf).ins(_O.VMOV, regs=(rb,)))
  is_ds, bb, off, disp, u32s = unpack_addr(addr)
  nb, pk, sts, di = (n:=val.max_numel())*val.dtype.itemsize, pack_elems(val, n, val.dtype), [], 0
  for coff, sz in mem_chunks(nb):
    ndw, (ba, av, cd) = ceildiv(sz, 4), addr_pair(is_ds, bb, off, disp, coff, u32s)
    pt = pk if nb<=16 and ndw*4>=nb and di==0 and coff==0 else slice_dw(pk, di, ndw)
    sts.append(emit_op(_O.GSTORE, ba, av, pt, to_sgpr_bool(gate), cconst(int(is_ds)), cconst(sz), cconst(cd), dtype=_vd) if gate is not None else
      emit_op(_O.ST, ba, av, pt, cconst(sz), cconst(cd), cconst(int(is_ds)), dtype=_vd))
    di += ndw
  return sts[0] if len(sts)==1 else UOp.group(*sts)
def wmma_ab(u:UOp) -> UOp:
  n, isz, cache, dws, es = u.max_numel(), u.dtype.itemsize, dict[UOp, UOp|None](), list[UOp](), vec_elems(u, u.max_numel())
  if n>1 and isz<4 and n%(step:=4//isz)==0:
    for i in range(0, n, step):
      g = es[i:i+step]
      ks = [imm_int(e.src[1]) for e in g] if all(e.op is Ops.INDEX and is_imm(e.src[1]) for e in g) and len({e.src[0] for e in g})==1 else []
      if ks and ks[0]%step==0 and ks==list(range(ks[0], ks[0]+step)) and (ld:=g[0].src[0]).max_numel()*isz%4==0 and (
        raw:=cache.setdefault(ld, ld_raw(ld))) is not None: dws.append(raw if ld.max_numel()*isz==4 else extract_dw(raw, ks[0]//step))
      else: return pack_elems(u, n, u.dtype)
    return pack_dws(dws)
  return pack_elems(u, n, u.dtype)
def emit_wmma(x:UOp) -> UOp:
  a, b, c = (u.src[0] if u.op is Ops.BITCAST and u.src[0].op is Ops.STACK else u for u in x.src)
  do, tg = x.dtype, "iu8" if x.arg[1] is _i8 else "f16_f16" if x.dtype is _f16 else "f32_bf16" if x.arg[1] is _bf16 else "f32_f16"
  pe = [e.src[0].src[imm_int(e.src[1])] if e.op is Ops.INDEX and e.src[0].op is Ops.STACK and is_imm(e.src[1]) else e
    for e in (vec_elems(c, 16)[0::2] if do is _f16 else vec_elems(c, c.max_numel()))]
  cp = cconst(0) if all(is_imm(e) and bits32(e)==0 for e in pe) else (pe[0].src[0].src[0] if (
    all(e.op is Ops.LOAD and e.src[0].op is Ops.INDEX and is_imm(e.src[0].src[1]) for e in pe) and len({e.src[0].src[0] for e in pe})==1
    and [imm_int(e.src[0].src[1]) for e in pe]==list(range(len(pe)))
    and strip_after(pe[0].src[0].src[0]).addrspace is _AR and strip_after(pe[0].src[0].src[0]).max_numel()==len(pe))
    else pack_dws([to_vgpr(e) for e in pe]))
  res = emit_alu(_O.WMMA, tg, cp, wmma_ab(a), wmma_ab(b))
  return UOp.stack(*[u for k in range(8) for u in (extract_dw(res, k, _f16), cconst(0.0, _f16))]) if do is _f16 else unpack_raw(res, 8, do)
# ***** instruction selection *****
_CVT = {(_f32, _f64): i3.v_cvt_f64_f32_e32, (_f64, _f32): i3.v_cvt_f32_f64_e32, (_f32, _i32): i3.v_cvt_i32_f32_e32,
  (_f32, _u32): i3.v_cvt_u32_f32_e32, (_f64, _i32): i3.v_cvt_i32_f64_e32, (_f64, _u32): i3.v_cvt_u32_f64_e32,
  (_i32, _f32): i3.v_cvt_f32_i32_e32, (_u32, _f32): i3.v_cvt_f32_u32_e32, (_i32, _f64): i3.v_cvt_f64_i32_e32,
  (_u32, _f64): i3.v_cvt_f64_u32_e32, (_f16, _f32): i3.v_cvt_f32_f16_e64, (_f32, _f16): i3.v_cvt_f16_f32_e64}
_CMP = {dt: tuple(getattr(i3, f"v_cmp_{c}_{sfx}_e64") for c in (("lt", "eq", "neq") if dt in _FLTS else ("lt", "eq", "ne")))
  for dt, sfx in ((_f16, "f16"), (_f32, "f32"), (_f64, "f64"), (_i64, "i64"), (_u64, "u64"), (_i32, "i32"), (_u32, "u32"))}
_F64S = functools.partial(i3.v_add_f64, neg=2)
def isel_cast(x:UOp) -> UOp|None:
  s, dst, sdt = x.src[0], x.dtype, x.src[0].dtype
  if s.op is Ops.CONST or sdt==dst or (cidx(s) is not None and sdt.itemsize==8 and dst.itemsize==4): return None
  if dst is _b1: return (vop3(_CMP[sdt][2], to_vgpr(s) if sdt is _f64 else s, cconst(0.0, sdt), dtype=_b1, tag=_O.SOP) if sdt in (_f16, _f32, _f64)
    else vop3(i3.v_cmp_ne_u64_e64, to_vgpr(s), to_vgpr(cconst(0, _u64)), dtype=_b1, tag=_O.SOP) if sdt.itemsize==8
    else vop3(i3.v_cmp_ne_u32_e64, s, cconst(0), dtype=_b1, tag=_O.SOP))
  if sdt is _b1: return (pack2(vop3(i3.v_cndmask_b32_e64, cconst(0), cconst(1), to_sgpr_bool(s), dtype=_u32), cconst(0).ins(_O.VMOV), dst)
    if dst.itemsize==8 else vop3(i3.v_cndmask_b32_e64, cconst(0.0, dst) if dst in _FLTS else cconst(0),
      cconst(1.0, dst) if dst in _FLTS else cconst(1), to_sgpr_bool(s), dtype=dst))
  if (sdt, dst) in _CVT: return (vop3(_CVT[(sdt, dst)], s, dtype=dst) if _f16 in (sdt, dst)
    else emit_alu(_O.VOP, _CVT[(sdt, dst)], to_vgpr(s) if is_imm(s) and s.dtype.itemsize==8 or sdt is _f64 else s, dtype=dst))
  if sdt.itemsize==8 and dst.itemsize==8: return None
  if sdt.itemsize==8: return narrow(extract_dw(to_vgpr(s), 0, _u32), dst) if dst in _SUB32 else extract_dw(to_vgpr(s), 0, dst)
  if dst.itemsize==8:
    return pack2(v:=to_vgpr(s), vop2(i3.v_ashrrev_i32_e32, cconst(31), v, _i32) if sdt in dtypes.sints else cconst(0).ins(_O.VMOV), dst)
  return narrow(to_vgpr(s), dst) if dst in _SUB32 else None
def isel_bitcast(x:UOp) -> UOp|None:
  s, dst = x.src[0], x.dtype
  if x.addrspace in (_AG, _AL): return s
  if s.op is Ops.STACK: return s if s.max_numel()==x.max_numel() else None
  if dst is _b1: return vop3(i3.v_cmp_ne_u32_e64, narrow(to_vgpr(s), s.dtype), cconst(0), dtype=_b1, tag=_O.SOP)
  if s.dtype is _b1: return vop3(i3.v_cndmask_b32_e64, cconst(0), cconst(1), to_sgpr_bool(s), dtype=dst)
  if is_imm(s): return (to_vgpr(cconst(bits64(s), _u64)) if dst.itemsize==8 else cconst(bits32(s)).ins(_O.VMOV, dtype=dst)).cast(dst)
  return narrow(to_vgpr(s), dst) if dst in _SUB32 and s.dtype!=dst else None
def isel_neg(x:UOp) -> UOp:
  s, dt = x.src[0], x.dtype
  if dt in (_f16, _f32): return vop2(i3.v_xor_b32_e32, cconst(0x8000 if dt is _f16 else 0x80000000), to_vgpr(s), dt)
  if dt is _f64: return pack2(extract_dw(to_vgpr(s), 0), vop2(i3.v_xor_b32_e32, cconst(0x80000000), extract_dw(to_vgpr(s), 1), _u32), dt)
  return emit_op(_O.SUB64, to_vgpr(cconst(0, dt)), to_vgpr(s), dtype=dt) if dt.itemsize==8 else svop2(i3.s_sub_i32, i3.v_sub_nc_u32_e32,
    cconst(0), s, dt)
def isel_where(m:UOp, a:UOp, b:UOp) -> UOp:
  dt, ms = a.dtype, to_sgpr_bool(m)
  if dt is _b1: return sop2(i3.s_or_b32, sop2(i3.s_and_b32, ms, to_sgpr_bool(a)), sop2(i3.s_and_not1_b32, to_sgpr_bool(b), ms))
  if dt.itemsize!=8: return vop3(i3.v_cndmask_b32_e64, b, a, ms, dtype=dt)
  return pack2(vop3(i3.v_cndmask_b32_e64, extract_dw(bv:=to_vgpr(b), 0), extract_dw(av:=to_vgpr(a), 0), ms, dtype=_u32),
    vop3(i3.v_cndmask_b32_e64, extract_dw(bv, 1), extract_dw(av, 1), ms, dtype=_u32), dt)
def isel_cmp(x:UOp) -> UOp:
  dt = x.src[0].dtype
  fn = _CMP[dt if dt in _CMP else (_i32 if dt in dtypes.sints else _u32)][{Ops.CMPLT: 0, Ops.CMPEQ: 1, Ops.CMPNE: 2}[x.op]]
  return vop3(fn, to_vgpr(x.src[0]), to_vgpr(x.src[1]), dtype=_b1, tag=_O.SOP) if dt.itemsize==8 else (
    vop3(fn, x.src[0], x.src[1], dtype=_b1, tag=_O.SOP))
def isel_udiv(a:UOp, b:UOp) -> UOp:
  av, bv = to_vgpr(a), to_vgpr(b)
  r = emit_alu(_O.VOP, i3.v_cvt_u32_f32_e32, vop2(i3.v_mul_f32_e32, cconst(0x4f7ffffe), emit_alu(_O.VOP, i3.v_rcp_iflag_f32_e32,
    emit_alu(_O.VOP, i3.v_cvt_f32_u32_e32, bv, dtype=_f32), dtype=_f32), _f32), dtype=_u32)
  r = vop2(i3.v_add_nc_u32_e32, r, vop3(i3.v_mul_hi_u32, r, vop2(i3.v_sub_nc_u32_e32, cconst(0),
    vop3(i3.v_mul_lo_u32, bv, r, dtype=_u32), _u32), dtype=_u32), _u32)
  q, rem = (qh:=vop3(i3.v_mul_hi_u32, av, r, dtype=_u32)), vop2(i3.v_sub_nc_u32_e32, av, vop3(i3.v_mul_lo_u32, qh, bv, dtype=_u32), _u32)
  q1 = vop3(i3.v_cndmask_b32_e64, q, vop2(i3.v_add_nc_u32_e32, cconst(1), q, _u32), c:=vop3(i3.v_cmp_ge_u32_e64, rem, bv, dtype=_b1, tag=_O.SOP),
    dtype=_u32)
  r1 = vop3(i3.v_cndmask_b32_e64, rem, vop2(i3.v_sub_nc_u32_e32, rem, bv, _u32), c, dtype=_u32)
  return vop3(i3.v_cndmask_b32_e64, q1, vop2(i3.v_add_nc_u32_e32, cconst(1), q1, _u32), vop3(i3.v_cmp_ge_u32_e64, r1, bv, dtype=_b1, tag=_O.SOP),
    dtype=_u32)
def p2k(u:UOp) -> int|None: return v.bit_length()-1 if is_imm(u) and 0<(v:=imm_int(u))<=(1<<30) and not (v&(v-1)) else None
def isel_mul32(a:UOp, b:UOp) -> UOp:
  if (k:=p2k(b)) is not None: return svop2(i3.s_lshl_b32, i3.v_lshlrev_b32_e32, cconst(k), a, a.dtype, sw=True)
  if (k:=p2k(a)) is not None: return svop2(i3.s_lshl_b32, i3.v_lshlrev_b32_e32, cconst(k), b, a.dtype, sw=True)
  return sop2(i3.s_mul_i32, a, b, a.dtype) if is_sval(a) and is_sval(b) else vop3(i3.v_mul_lo_u32, a, b, dtype=a.dtype)
def isel_scr(x:UOp) -> UOp|None:
  c, s = x.body.arg.code, x.src_without_body
  if c is _O.SCR_LD and len(s)==5:
    raw = emit_op(_O.SCR_LD, s[0], to_vgpr(s[1]), s[2], s[3], dtype=_u32 if imm_val(s[4]) else x.dtype)
    return vop3(i3.v_cmp_ne_u32_e64, raw, cconst(0), dtype=_b1, tag=_O.SOP) if imm_val(s[4]) else raw
  if c is _O.SCR_ST and len(s)==5: return emit_op(_O.SCR_ST, s[0], to_vgpr(s[1]), vop3(i3.v_cndmask_b32_e64, cconst(0), cconst(1),
    to_sgpr_bool(s[2]), dtype=_u8) if imm_val(s[4]) else to_vgpr(s[2]), s[3], dtype=_vd)
  return None
_FS = (
  (_f16, ((Ops.ADD, i3.v_add_f16_e64), (Ops.SUB, i3.v_sub_f16_e64), (Ops.MUL, i3.v_mul_f16_e64)), i3.v_fma_f16, False,
    ((Ops.SQRT, i3.v_sqrt_f16_e64), (Ops.TRUNC, i3.v_trunc_f16_e64), (Ops.EXP2, i3.v_exp_f16_e64), (Ops.LOG2, i3.v_log_f16_e64)),
    lambda f, a, b: vop3(f, a, b, dtype=_f16), lambda f, a: vop3(f, a, dtype=_f16)),
  (_f32, ((Ops.ADD, (i3.v_add_f32_e32, True, None)), (Ops.SUB, (i3.v_sub_f32_e32, False, i3.v_subrev_f32_e32)),
    (Ops.MUL, (i3.v_mul_f32_e32, True, None))), i3.v_fma_f32, True,
    ((Ops.SQRT, i3.v_sqrt_f32_e32), (Ops.TRUNC, i3.v_trunc_f32_e32), (Ops.EXP2, i3.v_exp_f32_e32), (Ops.LOG2, i3.v_log_f32_e32)),
    lambda t, a, b: vop2(t[0], a, b, _f32, t[1], t[2]), lambda f, a: emit_alu(_O.VOP, f, a, dtype=_f32)),
  (_f64, ((Ops.ADD, i3.v_add_f64), (Ops.SUB, _F64S), (Ops.MUL, i3.v_mul_f64)), i3.v_fma_f64, True,
    ((Ops.SQRT, i3.v_sqrt_f64_e32), (Ops.TRUNC, i3.v_trunc_f64_e32)),
    lambda f, a, b: vop3(f, to_vgpr(a), to_vgpr(b), dtype=_f64), lambda f, a: emit_alu(_O.VOP, f, to_vgpr(a), dtype=_f64)))
isel_matcher = PatternMatcher([
  (UPat(Ops.CALL, name="x"), isel_scr), (UPat(Ops.WMMA, name="x"), emit_wmma), (UPat(Ops.CAST, name="x"), isel_cast),
  (UPat(Ops.BITCAST, name="x"), isel_bitcast),
  (UPat(Ops.INDEX, src=(UPat(Ops.STACK, name="st"), UPat.cvar("c").cast())), lambda st, c: st.src[int(c.val)]),
  (UPat(Ops.INDEX, src=(UPat(Ops.STACK, name="st"), UPat.cvar("c"))), lambda st, c: st.src[int(c.val)]),
  (UPat((Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE), name="x"), isel_cmp), (_var("m", _b1).where(_var("a"), _var("b")), isel_where),
  (UPat(Ops.NEG, name="x"), isel_neg),
  *[(UPat(op, _b1, (_var("a"), _var("b"))), lambda a, b, fn=fn: sop2(fn, to_sgpr_bool(a), to_sgpr_bool(b))) for op, fn in
    ((Ops.AND, i3.s_and_b32), (Ops.OR, i3.s_or_b32), (Ops.XOR, i3.s_xor_b32))],
  *[(UPat(op, dt, (_var("a"), _var("b"))), lambda a, b, fn=fn, m2=m2: m2(fn, a, b)) for dt, bo, _, _, _, m2, _ in _FS for op, fn in bo],
  *[(UPat(op, dt, (_var("a"),)), lambda a, fn=fn, m1=m1: m1(fn, a)) for dt, _, _, _, uo, _, m1 in _FS for op, fn in uo],
  *[(UPat(Ops.MULACC, dt, (_var("a"), _var("b"), _var("c"))), lambda a, b, c, dt=dt, fma=fma: vop3(fma,
    *([to_vgpr(v) for v in (a, b, c)] if dt is _f64 else (a, b, c)), dtype=dt)) for dt, _, fma, _, _, _, _ in _FS],
  *[(UPat(Ops.FDIV, dt, (_var("a"), _var("b"))), lambda a, b, dt=dt: emit_op(_O.FDIV, to_vgpr(a), to_vgpr(b), dtype=dt))
    for dt, _, _, div, _, _, _ in _FS if div],
  *[(UPat(op, _I64S, (_var("a"), _var("b"))), lambda a, b, tg=tg: emit_op(tg, to_vgpr(a), to_vgpr(b), dtype=a.dtype)) for op, tg in
    ((Ops.ADD, _O.ADD64), (Ops.SUB, _O.SUB64), (Ops.MUL, _O.MUL64))],
  (UPat(Ops.MULACC, _I64S, (_var("a"), _var("b"), _var("c"))), lambda a, b, c: emit_op(_O.ADD64,
    emit_op(_O.MUL64, to_vgpr(a), to_vgpr(b), dtype=a.dtype), to_vgpr(c), dtype=a.dtype)),
  *[(UPat(op, _u64, (_var("a"), _var("b"))), lambda a, b, md=md: emit_op(_O.UDIVMOD64, to_vgpr(a), to_vgpr(b), cconst(md), dtype=_u64)) for op, md in
    ((Ops.TRUNCDIV, 0), (Ops.TRUNCMOD, 1))],
  *[(UPat(op, dt, (_var("a"), _var("b"))), lambda a, b, fn=fn: vop3(fn, cconst(imm_int(b)&63) if is_imm(b) else
    (extract_dw(to_vgpr(b), 0) if b.dtype.itemsize==8 else b), to_vgpr(a), dtype=a.dtype)) for op, dt, fn in
    ((Ops.SHL, _I64S, i3.v_lshlrev_b64), (Ops.SHR, _u64, i3.v_lshrrev_b64), (Ops.SHR, _i64, i3.v_ashrrev_i64))],
  *[(UPat(op, _I64S, (_var("a"), _var("b"))), lambda a, b, fn=fn: pack2(vop2(fn, extract_dw(to_vgpr(a), 0), extract_dw(to_vgpr(b), 0), _u32, True),
    vop2(fn, extract_dw(to_vgpr(a), 1), extract_dw(to_vgpr(b), 1), _u32, True), a.dtype)) for op, fn in
    ((Ops.AND, i3.v_and_b32_e32), (Ops.OR, i3.v_or_b32_e32), (Ops.XOR, i3.v_xor_b32_e32))],
  ((_var("a", _I32S)*_var("c"))+_var("b"), lambda a, c, b: (sop2(i3.s_add_i32, sop2(i3.s_lshl_b32, a, cconst(k), a.dtype), b, a.dtype)
    if is_sval(a) and is_sval(b) else vop3(i3.v_lshl_add_u32, a, cconst(k), b, dtype=a.dtype)) if (k:=p2k(c)) else None),
  ((_var("a", _I32S)<<_var("c"))+_var("b"), lambda a, c, b: sop2(i3.s_add_i32, sop2(i3.s_lshl_b32, a, c, a.dtype), b, a.dtype)
    if is_sval(a) and is_sval(c) and is_sval(b) else vop3(i3.v_lshl_add_u32, a, c, b, dtype=a.dtype)),
  ((_var("a", _I32S)+_var("b"))+_var("c"), lambda a, b, c: vop3(i3.v_add3_u32, a, b, c, dtype=a.dtype)
    if not (is_sval(a) and is_sval(b) and is_sval(c)) else None),
  *[(UPat(op, _I32S, (_var("a"), _var("b"))), lambda a, b, sf=sf, vf=vf, cm=cm, rv=rv: svop2(sf, vf, a, b, a.dtype, cm, rv)) for op, sf, vf, cm, rv in
    ((Ops.ADD, i3.s_add_i32, i3.v_add_nc_u32_e32, True, None), (Ops.SUB, i3.s_sub_i32, i3.v_sub_nc_u32_e32, False, i3.v_subrev_nc_u32_e32),
     (Ops.AND, i3.s_and_b32, i3.v_and_b32_e32, True, None), (Ops.OR, i3.s_or_b32, i3.v_or_b32_e32, True, None),
     (Ops.XOR, i3.s_xor_b32, i3.v_xor_b32_e32, True, None))],
  (UPat(Ops.MUL, _I32S, (_var("a"), _var("b"))), isel_mul32), (UPat(Ops.TRUNCDIV, _u32, (_var("a"), _var("b"))), isel_udiv),
  (UPat(Ops.MULACC, _I32S, (_var("a"), _var("b"), _var("c"))), lambda a, b, c: svop2(i3.s_add_i32, i3.v_add_nc_u32_e32, isel_mul32(a, b),
    c, a.dtype, True)),
  *[(UPat(op, dt, (_var("a"), _var("b"))), lambda a, b, sf=sf, vf=vf: svop2(sf, vf, b, a, a.dtype, sw=True)) for op, dt, sf, vf in
    ((Ops.SHL, _I32S, i3.s_lshl_b32, i3.v_lshlrev_b32_e32), (Ops.SHR, _u32, i3.s_lshr_b32, i3.v_lshrrev_b32_e32),
     (Ops.SHR, _i32, i3.s_ashr_i32, i3.v_ashrrev_i32_e32))],
  (_var("addr").load(_var("alt"), _var("gate"), name="x"), emit_ld), (_var("addr").load(name="x"), emit_ld),
  (_var("addr").store(_var("val"), _var("gate"), name="x"), emit_st), (_var("addr").store(_var("val"), name="x"), emit_st)])
# ***** RDNA3 linear context & pre_regalloc_matcher *****
class RDNA3LinearContext(LinearContext):
  def __init__(self, ren:'RDNA3Renderer', uops:list[UOp]):
    super().__init__(ren, uops)
    self.lds_size, self.lds_offs, self.scr_offs = 0, dict[UOp, int](), dict[UOp, int]()
    self.param_offs, self.lbl_ids, self.rk, off = dict[int, tuple[int, DType]](), itertools.count(1), dict[tuple, tuple](), 0
    for u in uops:
      if u.op is Ops.BUFFER and u.addrspace is _AL and u not in self.lds_offs:
        self.lds_offs[u], self.lds_size = (lo:=round_up(self.lds_size, 16)), lo+u.max_numel()*u.dtype.itemsize
      elif u.op is Ops.CALL and u.body.arg.code is _O.SCR_BUF and u not in self.scr_offs:
        self.scr_offs[u], self.stack_size = (so:=round_up(self.stack_size, imm_int(u.src_without_body[1]))), so+int(
          imm_val(u.src_without_body[0]))
    self.gids = sorted({int(u.arg[-1]) for u in uops if u.op is Ops.SPECIAL and u.arg.startswith("gidx")})
    self.gid_mask, self.gid_regs = sum(1<<g for g in self.gids), {g: UOp.placeholder((1,), _u32, 2+i, _AR) for i, g in enumerate(self.gids)}
    self.lids, self.vpools = {int(u.arg[-1]) for u in uops if u.op is Ops.SPECIAL and u.arg.startswith("lidx")}, dict[int, tuple[UOp, ...]]()
    nw = max(1, ceildiv(prod([max(1, int(u.src[0].vmax)) for u in uops if u.op is Ops.SPECIAL and u.arg.startswith("lidx")]), 32))
    self.max_vgpr = min(256, ((1536 if ren.target.arch in ("gfx1100", "gfx1101", "gfx1151") else 1024)//max(1, ceildiv(nw, 2)))//8*8)
    self.vgpr_limit, self.sgpr_excl = self.max_vgpr-4, frozenset({0, 1, _ST, _ST2, *range(2, 2+len(self.gids))})
    self.sgpr_pool1, self.sgpr_pool2, self.sgpr_spills = spool(1, self.sgpr_excl), spool(2, self.sgpr_excl), 0
    for slot, p in sorted({u.arg.slot: u for u in uops if u.op is Ops.PARAM}.items()):
      dt = _u64 if p.addrspace is not AddrSpace.ALU else p.dtype
      self.param_offs[slot], off = ((po:=round_up(off, dt.itemsize)), dt), po+dt.itemsize
  def _cap(self, r:UOp) -> bool: return (not any(u in self.sgpr_excl for u in range(r.arg.slot, r.arg.slot+r.max_numel()))
    if r.arg.slot<128 else int(bool(self.lids))<=r.arg.slot-256 and r.arg.slot-256+r.max_numel()<=self.vgpr_limit)
  def reg_choices(self, u:UOp) -> dict[UOp, tuple[UOp, ...]]:
    return {v: tuple(r for r in rs if self._cap(r)) or rs for v, rs in super().reg_choices(u).items()}
  @staticmethod
  def _ndt(dt:DType) -> DType: return _i32 if dt is dtypes.weakint else _f32 if dt is dtypes.weakfloat else dt
  def vp(self, w:int): return self.vpools.setdefault(w, vpool(w, self.vgpr_limit, bool(self.lids)))
  def nv(self, dt:DType, w:int=1) -> UOp: return vreg(next(self.vregs), self._ndt(dt), self.vp(w))
  def ns(self, dt:DType, w:int=1) -> UOp: return vreg(next(self.vregs), self._ndt(dt), self.sgpr_pool1 if w==1 else self.sgpr_pool2)
  def is_divergent_range(self, rng:UOp) -> bool: return self.rk.get(rng.arg, ("u",))[0]!="u"
  def assign_spill_slot(self, r:UOp) -> int:
    w = r.max_numel()
    if r.arg.slot<128 and (idx:=self.sgpr_spills)+w<=96:
      self.sgpr_spills = idx+w
      return -((self.vgpr_limit<<8)|idx)-1
    if r.arg.slot<128: self.sgpr_spills += w
    off, self.stack_size = (so:=round_up(self.stack_size, min(w*4, 16))), so+w*4
    return -((1<<28)|((self.vgpr_limit+3)<<20)|off)-1 if r.arg.slot<128 else off
  def insert_linearized(self, uops:list[UOp]) -> list[UOp]:
    return [UOp.native(_O.META, dtype=_vd).call(cconst(self.stack_size, _i32), cconst(self.lds_size, _i32), cconst(self.gid_mask, _i32))]+uops
_NO_AL, _SG_O = {_O.META, _O.LABEL, _O.INST, _O.BRANCH, _O.ADDR, _O.SCR_BUF, _O.SCR_ST, _O.ST}, {_O.SOP, _O.SMOV, _O.GSTORE}
_ALLOC = {_O.WMMA: lambda c, s, dt: (c.nv(_u32, 8),), _O.PACK: lambda c, s, dt: (c.nv(_u32, len(s)),), _O.EXTRACT: lambda c, s, dt: (c.nv(dt),),
  _O.SCR_LD: lambda c, s, dt: (c.nv(dt, 2 if imm_int(s[2])==8 else 1),), _O.MUL64: lambda c, s, dt: (c.nv(dt, 2), c.nv(_u32)),
  _O.ADD64: lambda c, s, dt: (c.nv(dt, 2), c.ns(_u32)), _O.SUB64: lambda c, s, dt: (c.nv(dt, 2), c.ns(_u32)),
  _O.UDIVMOD64: lambda c, s, dt: (c.nv(dt, 2), c.nv(_u64, 2), c.ns(_u32), c.ns(_u32)),
  _O.FDIV: lambda c, s, dt: (*(c.nv(dt, 2 if dt is _f64 else 1) for _ in range(4)), c.ns(_u32)),
  _O.GLOAD: lambda c, s, dt: (c.nv(dt, ceildiv(imm_val(s[5]), 4)), c.ns(_u32)), _O.LD: lambda c, s, dt: (c.nv(dt, ceildiv(imm_val(s[2]), 4)),)}
def alloc_param(ctx:RDNA3LinearContext, x:UOp):
  off, dt = ctx.param_offs[x.arg.slot]
  return (nx:=cconst(off).ins(_O.PARAM_LD, cconst(dt.itemsize), cconst(int(dt in dtypes.sints)), cconst(int(dt is _b1)), dtype=x.dtype,
    regs=(ctx.ns(dt, 2 if dt.itemsize==8 else 1),))), [nx]
def alloc_call(ctx:RDNA3LinearContext, x:UOp):
  tag, defs, src = (c[0] if isinstance(c:=x.body.arg.code, tuple) else c), regs(x), x.src_without_body
  if tag in _NO_AL: return None
  he = any(d.op is Ops.AFTER or (d.op is Ops.BUFFER and d.addrspace is _AR) for d in defs)
  if tag in (_O.VOP, _O.V2, _O.VMOV, _O.PACK) and he:
    if not (len(defs)==1 and defs[0].op is Ops.BUFFER and defs[0].addrspace is _AR and defs[0].arg.slot<0): return None
    out = (vreg(defs[0].arg.slot, defs[0].dtype, ctx.vp(defs[0].max_numel()*(2 if defs[0].dtype.itemsize==8 else 1))),)
  elif tag in _ALLOC: out = _ALLOC[tag](ctx, src, x.dtype)
  elif tag in _SG_O: out = (ctx.ns(x.dtype),)
  elif tag in (_O.VOP, _O.V2, _O.VMOV): out = (ctx.nv(x.dtype, 2 if x.dtype.itemsize==8 else 1),)
  elif he or x.dtype is _vd: return None
  else: out = (ctx.nv(x.dtype),)
  return (ret:=src[0].ins(c, *src[1:], dtype=x.dtype, regs=out)), [ret]
def lower_rng(ctx:RDNA3LinearContext, x:UOp):
  lbl = cconst(next(ctx.lbl_ids), _i32)
  if x.dtype is _vd:
    ctx.rk[x.arg] = ("b", lbl, sv:=cconst(0).ins(_O.EXEC_SAVE, dtype=_u32, regs=(ctx.ns(_u32),)))
    return x, [sv, x, emit_lbl(lbl)]
  if is_uniform_rng(x):
    ctx.rk[x.arg] = ("u", lbl, None)
    return (ini:=cconst(0).ins(_O.SMOV, dtype=x.dtype, regs=(ctx.ns(x.dtype),))).after(x), [ini, x,
      ini.ins(_O.RNG_CMP, bd:=strip_after(x.src[0]), cconst(int(bd.vmin>0)), lbl, dtype=_vd), emit_lbl(lbl)]
  bd = strip_after(x.src[0])
  sv, bv = cconst(0).ins(_O.EXEC_SAVE, dtype=_u32, regs=(ctx.ns(_u32),)), (bd if is_imm(bd) else to_vgpr(bd))
  if x.dtype in _I64S:
    lo, hi = cconst(0).ins(_O.VMOV, regs=(ctx.nv(_u32),)), cconst(0).ins(_O.VMOV, regs=(ctx.nv(_u32),))
    ini, seq = lo.ins(_O.PACK, hi, dtype=x.dtype, regs=(ctx.nv(x.dtype, 2),)), [sv, lo, hi]
  else: ini, seq = cconst(0).ins(_O.VMOV, dtype=x.dtype, regs=(ctx.nv(x.dtype),)), [sv]
  ctx.rk[x.arg] = ("d", lbl, sv)
  return ini.after(x), ([] if bv is bd else [bv])+seq+[ini, x, emit_lbl(lbl), ini.ins(_O.RNG_CMP, bv, lbl, dtype=_vd)]
def lower_end(ctx:RDNA3LinearContext, x:UOp, c:UOp):
  ini, rng, (kd, _, aux) = c.src[0], c.src[1], ctx.rk[c.src[1].arg]
  e = x.replace(src=(x.src[0], rng) if kd=="u" else (x.src[0], rng, aux))
  return e, [ini.ins(_O.RNG_INC, strip_after(rng.src[0]), dtype=ini.dtype, regs=(regs(ini)[0],)) if kd=="u" else
    ini.ins(_O.RNG_INC, dtype=ini.dtype, regs=(regs(ini)[0],)), e]
pre_regalloc_matcher = PatternMatcher([
  (UPat(Ops.PARAM, name="x"), alloc_param), (UPat(Ops.CALL, name="x"), alloc_call),
  (UPat(Ops.SPECIAL, name="x"), lambda ctx, x: (ctx.gid_regs[int(x.arg[-1])].cast(ctx._ndt(x.dtype)), []) if x.arg.startswith("gidx")
    else ((UOp.placeholder((1,), ctx._ndt(x.dtype), 256, _AR).cast(ctx._ndt(x.dtype)), []) if x.arg=="lidx0" and ctx.lids=={0}
      else ((nx:=cconst(int(x.arg[-1])).ins(_O.LID_LD, dtype=ctx._ndt(x.dtype), regs=(ctx.nv(x.dtype),))), [nx]))),
  (UPat(Ops.BUFFER, name="x"), lambda ctx, x: (cconst(ctx.lds_offs[x]), []) if x.addrspace is _AL else None),
  (UPat(Ops.CALL, name="x"), lambda ctx, x: (cconst(ctx.scr_offs[x]), []) if x.body.arg.code is _O.SCR_BUF else None),
  (UPat(Ops.IF, name="x"), lambda ctx, x: ((nif:=x.replace(src=(sv:=to_sgpr_bool(x.src[0]).ins(_O.IF_SAVE, regs=(ctx.ns(_u32),)),
    cconst(next(ctx.lbl_ids), _i32))+x.src[1:])), [sv, nif])),
  (UPat(Ops.ENDIF, name="x"), lambda x: ((nx:=x.replace(src=(x.src[0].src[0], x.src[0], lbl:=x.src[0].src[1]))), [emit_lbl(lbl), nx])),
  (UPat(Ops.RANGE, name="x"), lower_rng), (UPat(Ops.END, src=(UPat(), UPat(Ops.AFTER, name="c")), name="x"), lower_end),
  (UPat(Ops.BACKEDGE, name="x"), lambda ctx, x: ((nx:=x.replace(src=(x.src[0], x.src[1], to_sgpr_bool(x.src[2]), ctx.rk[x.src[1].arg][2]))), [nx]))])
# ***** post_regalloc + waitcnt FIFO + branch resolution *****
def operand(u:UOp, f16:bool=False): return enc_imm(bits32(uu), uu.dtype, f16) if is_imm(uu:=strip_after(u)) else preg(u)
def emit_mov(dst:Reg, src, is_v:bool) -> list[UOp]:
  return [] if isinstance(src, Reg) and src==dst else [emit_inst((i3.v_mov_b32_e32 if is_v else i3.s_mov_b32)(dst, src))]
def emit_pack(dst_r:UOp, srcs:tuple[UOp, ...]) -> list[UOp]:
  d0, mv, im, out = dst_r.arg.slot, dict[int, int](), dict[int, int](), list[UOp]()
  for i, s in enumerate(srcs):
    if is_imm(su:=strip_after(s)): im[d0+i] = enc_imm(bits32(su), su.dtype)
    elif (sr:=rdef(s).arg.slot)!=d0+i: mv[d0+i] = sr
  while mv:
    if (rdy:=[d for d in mv if d not in mv.values()]): out += [emit_inst(i3.v_mov_b32_e32(ds[d], ds[mv.pop(d)])) for d in rdy]
    else:
      out.append(emit_inst(i3.v_swap_b32_e32(ds[d:=next(iter(mv))], ds[s_r:=mv.pop(d)])))
      mv = {k: (s_r if v==d else d if v==s_r else v) for k, v in mv.items() if not (k==s_r and v==d)}
  return out+[emit_inst(i3.v_mov_b32_e32(ds[d], iv)) for d, iv in im.items()]
def scr_saddr(off:int) -> tuple[Reg, int, list[UOp]]:
  return (NULL, off, []) if 0<=off<=4095 else (ds[_ST], 0, [emit_inst(i3.s_mov_b32(ds[_ST], off))])
def emit_ldst(ld:bool, is_ds:bool, nb:int, is_s:bool, data:Reg, base:UOp, addr_u:UOp, disp:int) -> list[UOp]:
  addr = preg(addr_u)
  if is_ds:
    off = imm_int(strip_after(base))+disp
    assert 0<=off<=65535, f"LDS offset out of range: {off}"
    return [emit_inst(_DLD[nb][int(is_s)](vdst=data, addr=addr, offset0=off&255, offset1=off>>8) if ld else
      _DST[nb](addr=addr, data0=data, offset0=off&255, offset1=off>>8))]
  sa = preg(base) if not is_imm(base) else NULL
  return [emit_inst(_GLD[nb][int(is_s)](vdst=data, addr=addr, saddr=sa, offset=disp&0x1FFF) if ld else
    _GST[nb](addr=addr, data=data, saddr=sa, offset=disp&0x1FFF))]
def emit_fdiv(defs:tuple[UOp, ...], a_u:UOp, b_u:UOp, is64:bool) -> list[UOp]:
  d, nm, dn, r, sv, a, b = (*map(dreg, defs[:5]), preg(a_u), preg(b_u))
  sc, rcp, fma, mul, fmas, fix = (i3.v_div_scale_f64, i3.v_rcp_f64_e32, i3.v_fma_f64, i3.v_mul_f64, i3.v_div_fmas_f64, i3.v_div_fixup_f64) if is64 \
    else (i3.v_div_scale_f32, i3.v_rcp_f32_e32, i3.v_fma_f32, i3.v_mul_f32_e32, i3.v_div_fmas_f32, i3.v_div_fixup_f32)
  return [*map(emit_inst, (sc(dn, sv, b, b, a), sc(nm, NULL, a, b, a), rcp(r, dn), fma(d, -dn, r, 1.0), fma(r, r, d, r),
    fma(d, -dn, r, 1.0), fma(r, r, d, r), mul(d, nm, r), fma(nm, -dn, d, nm), i3.s_mov_b32(VCC_LO, sv), fmas(d, nm, r, d), fix(d, d, b, a)))]
def emit_udiv64(defs:tuple[UOp, ...], a_u:UOp, b_u:UOp, md:bool, key:UOp) -> list[UOp]:
  q, r, scnt, sc, a, b, st, st2 = dreg(defs[int(md)]), dreg(defs[int(not md)]), dreg(defs[2]), dreg(defs[3]), preg(a_u), preg(b_u), \
    ds[_ST], ds[_ST2]
  ops = (i3.v_mov_b32_e32(q[0], a[0]), i3.v_mov_b32_e32(q[1], a[1]), i3.v_mov_b32_e32(r[0], 0), i3.v_mov_b32_e32(r[1], 0), i3.s_mov_b32(scnt, 64))
  lp = (i3.v_add_co_u32(q[0], sc, q[0], q[0]), i3.v_add_co_ci_u32(q[1], sc, q[1], q[1], sc), i3.v_add_co_ci_u32(r[0], sc, r[0], r[0], sc),
    i3.v_add_co_ci_u32(r[1], sc, r[1], r[1], sc), i3.v_cmp_ge_u64_e64(st, r, b), i3.s_or_b32(sc, sc, st), i3.s_and_saveexec_b32(st2, sc),
    i3.v_sub_co_u32(r[0], st, r[0], b[0]), i3.v_sub_co_ci_u32(r[1], NULL, r[1], b[1], st), i3.v_or_b32_e32(q[0], 1, q[0]),
    i3.s_mov_b32(EXEC_LO, st2), i3.s_add_i32(scnt, scnt, -1), i3.s_cmp_lg_u32(scnt, 0))
  return [*map(emit_inst, ops), emit_lbl(key), *map(emit_inst, lp), emit_br(i3.s_cbranch_scc1, key)]
_V2E64 = {getattr(i3, f"v_{n}_e32"): getattr(i3, f"v_{n}_e64") for n in ("add_nc_u32", "sub_nc_u32", "subrev_nc_u32", "and_b32", "or_b32",
  "xor_b32", "lshlrev_b32", "lshrrev_b32", "ashrrev_i32", "add_f32", "sub_f32", "subrev_f32", "mul_f32")}
_V2C = {i3.v_add_nc_u32_e32, i3.v_and_b32_e32, i3.v_or_b32_e32, i3.v_xor_b32_e32, i3.v_add_f32_e32, i3.v_mul_f32_e32}
_WMFN = {"f32_f16": i3.v_wmma_f32_16x16x16_f16, "f32_bf16": i3.v_wmma_f32_16x16x16_bf16,
  "f16_f16": functools.partial(i3.v_wmma_f16_16x16x16_f16, opsel=0), "iu8": functools.partial(i3.v_wmma_i32_16x16x16_iu8, neg=3)}
_INV = {i3.SOPPOp.S_CBRANCH_SCC1: i3.s_cbranch_scc0, i3.SOPPOp.S_CBRANCH_EXECZ: i3.s_cbranch_execnz, i3.SOPPOp.S_CBRANCH_EXECNZ: i3.s_cbranch_execz}
def emit_v2(dst:Reg, fn, a0, a1, dt:DType) -> list[UOp]:
  if isinstance(a1, Reg) and a1.offset>=256: return [emit_inst(fn(dst, a0, a1))]
  if fn in _V2C and isinstance(a0, Reg) and a0.offset>=256: return [emit_inst(fn(dst, a1, a0))]
  return ([emit_inst(i3.v_mov_b32_e32(dst, a0)), emit_inst(_V2E64[fn](dst, dst, a1))] if isinstance(a0, int) and not is_inl(a0&0xFFFFFFFF, dt)
    else [emit_inst(_V2E64[fn](dst, a0, a1))])
def expand_call(ctx:RDNA3LinearContext, x:UOp):
  tag, fn = (c[0], c[1]) if isinstance(c:=x.body.arg.code, tuple) else (c, None)
  if tag in (_O.META, _O.LABEL, _O.INST, _O.BRANCH): return None
  defs, src = regs(x), x.src_without_body
  if tag is _O.LID_LD: return x, [emit_inst(i3.v_and_b32_e32(dreg(defs[0]), 0x3FF, ds[256]) if (d:=imm_int(src[0]))==0 else
    i3.v_bfe_u32(dreg(defs[0]), ds[256], d*10, 10))]
  if tag is _O.PARAM_LD:
    dst, (off, isz, is_s, is_b) = dreg(defs[0]), (bits32(src[0]), imm_int(src[1]), bool(imm_val(src[2])), bool(imm_val(src[3])))
    if isz==8: return x, [emit_inst(i3.s_load_b64(dst, ds[0:1], NULL, off))]
    ext = [i3.s_and_b32(dst, dst, 1), i3.s_sub_i32(dst, 0, dst)] if is_b else [(i3.s_sext_i32_i8 if isz==1 else i3.s_sext_i32_i16)(dst, dst)
      if is_s else i3.s_and_b32(dst, dst, 0xFF if isz==1 else 0xFFFF)]
    sh = [] if isz>=4 else ([emit_inst(i3.s_lshr_b32(dst, dst, s))] if (s:=(off&3)*8) else [])+[*map(emit_inst, ext)]
    return x, [emit_inst(i3.s_load_b32(dst, ds[0:1], NULL, off&~3))]+sh
  if tag is _O.SMOV: return x, emit_mov(dreg(defs[0]), operand(src[0]), False)
  if tag is _O.EXTRACT: return x, emit_mov(ds[defs[0].arg.slot], ds[rdef(src[0]).arg.slot+imm_int(src[1])], defs[0].arg.slot>=256)
  if tag is _O.PACK: return x, emit_pack(defs[0], src)
  if tag is _O.VMOV:
    dst, s, w = dreg(defs[0]), operand(src[0]), defs[0].max_numel()
    rng = range(w-1, -1, -1) if isinstance(s, Reg) and dst.offset>s.offset else range(w)
    return x, emit_mov(dst, s, True) if w==1 else [i for k in rng for i in emit_mov(dst[k], s[k], True)]
  if tag is _O.V2: return x, emit_v2(dreg(defs[0]), fn, operand(src[0]), operand(src[1]), x.dtype)
  if tag is _O.VOP and fn is i3.v_fma_f32:
    vd, a, b, cv = dreg(defs[0]), operand(src[0]), operand(src[1]), operand(src[2])
    if isinstance(cv, Reg) and cv==vd and ((isinstance(b, Reg) and b.offset>=256) or (isinstance(a, Reg) and a.offset>=256)):
      return x, [emit_inst(i3.v_fmac_f32_e32(vd, a, b) if isinstance(b, Reg) and b.offset>=256 else i3.v_fmac_f32_e32(vd, b, a))]
    return x, [emit_inst(fn(vd, a, b, cv))]
  if tag in (_O.SOP, _O.VOP):
    assert fn is not None
    return x, [emit_inst(fn(dreg(defs[0]), *[operand(s, fn in _F16_OPS) for s in src]))]
  if tag in (_O.SCR_LD, _O.SCR_ST):
    os_, oi_, pre = scr_saddr(imm_int(strip_after(src[0])))
    return x, pre+[emit_inst(_SLD[imm_int(src[2])][imm_int(src[3])](vdst=dreg(defs[0]), addr=preg(src[1]), saddr=os_, offset=oi_,
      sve=1) if tag is _O.SCR_LD else _SST[imm_int(src[3])](addr=preg(src[1]), data=preg(src[2]), saddr=os_, offset=oi_, sve=1))]
  if tag in (_O.ADD64, _O.SUB64):
    vd, sc, va, vb = dreg(defs[0]), dreg(defs[1]), preg(src[0]), preg(src[1])
    f0, f1 = (i3.v_add_co_u32, i3.v_add_co_ci_u32) if tag is _O.ADD64 else (i3.v_sub_co_u32, i3.v_sub_co_ci_u32)
    return x, [emit_inst(f0(vd[0], sc, va[0], vb[0])), emit_inst(f1(vd[1], NULL, va[1], vb[1], sc))]
  if tag is _O.MUL64:
    vd, vt, va, vb = dreg(defs[0]), dreg(defs[1]), preg(src[0]), preg(src[1])
    return x, [*map(emit_inst, (i3.v_mad_u64_u32(vd, NULL, va[0], vb[0], 0), i3.v_mul_lo_u32(vt, va[0], vb[1]),
      i3.v_add_nc_u32_e32(vd[1], vd[1], vt), i3.v_mul_lo_u32(vt, va[1], vb[0]), i3.v_add_nc_u32_e32(vd[1], vd[1], vt)))]
  if tag is _O.UDIVMOD64: return x, emit_udiv64(defs, src[0], src[1], bool(imm_val(src[2])), cconst(next(ctx.lbl_ids), _i32))
  if tag is _O.FDIV: return x, emit_fdiv(defs, src[0], src[1], x.dtype is _f64)
  if tag is _O.WMMA:
    assert isinstance(fn, str)
    return x, [emit_inst(_WMFN[fn](dreg(defs[0]), preg(src[1]), preg(src[2]), operand(src[0])))]
  if tag in (_O.LD, _O.ST): return x, emit_ldst((ld:=tag is _O.LD), bool(imm_val(src[5])), imm_int(src[2 if ld else 3]),
    bool(imm_val(src[4])) if ld else False, dreg(defs[0]) if ld else preg(src[2]), src[0], src[1], imm_int(src[3 if ld else 4]))
  if tag in (_O.GLOAD, _O.GSTORE):
    ld, gr, nb = tag is _O.GLOAD, preg(src[3]), imm_int(src[5])
    data, sv = (dreg(defs[0]), dreg(defs[1])) if ld else (preg(src[2]), dreg(defs[0]))
    mem, ndw = emit_ldst(ld, bool(imm_val(src[4])), nb, bool(imm_val(src[7])) if ld else False, data, src[0], src[1], imm_int(src[6])), \
      ceildiv(nb, 4)
    av_ = (operand(src[2]) if ndw==1 else preg(src[2])) if ld else None
    sel = [emit_inst(i3.v_cndmask_b32_e64(dk:=data[k] if ndw>1 else data, av_[k] if isinstance(av_, Reg) and ndw>1 else av_, dk, gr))
      for k in range(ndw)] if ld else []
    lbl = cconst(next(ctx.lbl_ids), _i32)
    return x, [emit_inst(i3.s_and_saveexec_b32(sv, gr)), emit_br(i3.s_cbranch_execz, lbl), *mem, emit_lbl(lbl),
      emit_inst(i3.s_mov_b32(EXEC_LO, sv)), *sel]
  if tag is _O.IF_SAVE: return x, [emit_inst(i3.s_and_saveexec_b32(dreg(defs[0]), preg(src[0])))]
  if tag is _O.EXEC_SAVE: return x, [emit_inst(i3.s_mov_b32(dreg(defs[0]), EXEC_LO))]
  if tag is _O.RNG_CMP and len(src)==4:
    cf = i3.s_cmp_ge_u32 if src[0].dtype in dtypes.uints else i3.s_cmp_ge_i32
    return x, [] if imm_val(src[2]) else [emit_inst(cf(preg(src[0]), operand(src[1]))), emit_br(i3.s_cbranch_scc1, x)]
  if tag is _O.RNG_CMP:
    dt = src[0].dtype
    vcf = (i3.v_cmpx_lt_i64_e64 if dt is _i64 else i3.v_cmpx_lt_u64_e64) if dt.itemsize==8 else (
      i3.v_cmpx_lt_i32_e64 if dt in dtypes.sints else i3.v_cmpx_lt_u32_e64)
    return x, [emit_inst(vcf(EXEC_LO, preg(src[0]), operand(src[1]))), emit_br(i3.s_cbranch_execz, x)]
  if tag is _O.RNG_INC and len(src)==2:
    cf = i3.s_cmp_lt_u32 if src[0].dtype in dtypes.uints else i3.s_cmp_lt_i32
    return x, [emit_inst(i3.s_add_i32(sr:=preg(src[0]), sr, 1)), emit_inst(cf(sr, operand(src[1])))]
  if tag is _O.RNG_INC:
    vi = preg(src[0])
    return x, ([emit_inst(i3.v_add_co_u32(vi[0], ds[_ST], vi[0], 1)), emit_inst(i3.v_add_co_ci_u32(vi[1], NULL, vi[1], 0, ds[_ST]))]
      if src[0].dtype.itemsize==8 else [emit_inst(i3.v_add_nc_u32_e32(vi, 1, vi))])
  return None
def expand_post(ctx:RDNA3LinearContext, x:UOp):
  if x.op is Ops.SINK: return x, [emit_inst(i3.s_endpgm())]
  if x.op is Ops.BARRIER: return x, [emit_inst(i3.s_barrier())] if x.arg is None else [emit_inst(i3.s_waitcnt(waitcnt(0, 0))),
    emit_inst(i3.s_waitcnt_vscnt(NULL, 0))]
  if x.op is Ops.IF: return x, [emit_br(i3.s_cbranch_execz, x.src[1])]
  if x.op is Ops.ENDIF: return x, [emit_inst(i3.s_mov_b32(EXEC_LO, preg(x.src[0])))]
  if x.op is Ops.END:
    kd, lbl, _ = ctx.rk[x.src[1].arg]
    xl = UOp.native(_O.LABEL, dtype=_vd).call(lbl, cconst(1))
    return x, ([emit_br(i3.s_cbranch_scc1, lbl), xl] if kd=="u" else [emit_br(i3.s_branch, lbl), xl,
      emit_inst(i3.s_mov_b32(EXEC_LO, preg(x.src[2])))])
  if x.op is Ops.BACKEDGE:
    return x, [emit_inst(i3.s_and_b32(EXEC_LO, EXEC_LO, preg(x.src[2]))), emit_br(i3.s_cbranch_execnz, ctx.rk[x.src[1].arg][1]),
      emit_inst(i3.s_mov_b32(EXEC_LO, preg(x.src[3])))]
  if x.op is Ops.CALL:
    c = x.body.arg.code
    return (x, [x]) if c in (_O.META, _O.LABEL) or (isinstance(c, tuple) and c[0] in (_O.INST, _O.BRANCH)) else expand_call(ctx, x)
  if x.op in (Ops.LOAD, Ops.STORE): raise RuntimeError(f"unlowered memory op leaked past isel: {x}")
  return x, []
post_regalloc_matcher = PatternMatcher([(UPat(set(Ops), name="x"), expand_post)])
def enum_ops(en, pfx:str, *ks): return {getattr(en, f"{pfx}_{k}") for k in ks}
_B4 = ("B32", "B64", "B96", "B128")
_VM_LD = enum_ops(i3.GLOBALOp, "GLOBAL_LOAD", "U8", "I8", "U16", "I16", *_B4)|enum_ops(i3.SCRATCHOp, "SCRATCH_LOAD", "U8", "I8", "U16", "I16", *_B4)
_VM_ST = enum_ops(i3.GLOBALOp, "GLOBAL_STORE", "B8", "B16", *_B4)|enum_ops(i3.SCRATCHOp, "SCRATCH_STORE", "B8", "B16", *_B4)
_DS_LD, _DS_ST = enum_ops(i3.DSOp, "DS_LOAD", "U8", "I8", "U16", "I16", *_B4), enum_ops(i3.DSOp, "DS_STORE", "B8", "B16", *_B4)
def fold_mov(items:list) -> list:
  out, i, n = list[object](), 0, len(items)
  while i<n:
    it, nx, n2 = items[i], items[i+1] if i+1<n else None, items[i+2] if i+2<n else None
    if getattr(it, "op", None) is i3.VOP1Op.V_MOV_B32_E32 and isinstance(it.vdst, Reg) and isinstance(it.src0, Reg) and it.src0.offset>=256:
      d, s, no = it.vdst, it.src0, getattr(nx, "op", None)
      if nx is not None and no is i3.VOP3Op.V_CVT_F16_F32 and nx.vdst==d and nx.src0==d: out, i = out+[i3.v_cvt_f16_f32_e64(d, s)], i+2
      elif nx is not None and n2 is not None and no in (i3.GLOBALOp.GLOBAL_STORE_B16, i3.GLOBALOp.GLOBAL_STORE_B32) and nx.data==d and (
        nx.addr!=d and (getattr(n2, "op", None) is i3.SOPPOp.S_ENDPGM or (getattr(n2, "op", None) is i3.VOP1Op.V_MOV_B32_E32 and n2.vdst==d and
          n2.src0!=d))):
        out, i = out+[i3.GLOBAL(no, addr=nx.addr, data=s, saddr=nx.saddr, offset=nx.offset)], i+2
      else: out, i = out+[it], i+1
    else: out, i = out+[it], i+1
  return out
def insert_waits(items:list) -> list:
  out, vm_q, lg_q, vscnt = list(), list[set[int]](), list[tuple[str, set[int]]](), 0
  for it in fold_mov(items):
    if (op:=getattr(it, "op", None)) is i3.SOPPOp.S_ENDPGM: out.append(it)
    elif isinstance(it, tuple) or op is i3.SOPPOp.S_BARRIER:
      if vm_q or lg_q: out.append(i3.s_waitcnt(waitcnt(0 if vm_q else 0x3f, 0 if lg_q else 0x3f)))
      if vscnt>0: out.append(i3.s_waitcnt_vscnt(NULL, 0))
      out, vm_q, lg_q, vscnt = out+[it], [], [], 0
    else:
      if (op in _VM_LD or op is i3.VOP3Op.V_WRITELANE_B32) and vscnt>0: out, vscnt = out+[i3.s_waitcnt_vscnt(NULL, 0)], 0
      rds, wrs, is_st = set[int](), set[int](), op in _VM_ST or op in _DS_ST
      for name, field in it._fields:
        if isinstance(field, FixedBitField) or not isinstance(v:=getattr(it, name), Reg) or v.offset in (124, 125) or 128<=v.offset<256: continue
        tg = wrs if name in ("vdst", "sdst", "sdata") and not is_st and op is not i3.SOPKOp.S_WAITCNT_VSCNT else rds
        tg.update(range(v.offset, v.offset+v.sz))
      touch = rds|wrs|({-1} if op in _DS_LD else set())
      vi = next((i for i in range(len(vm_q)-1, -1, -1) if vm_q[i]&touch), None)
      li = next((i for i in range(len(lg_q)-1, -1, -1) if lg_q[i][1]&touch), None)
      if vi is not None or li is not None:
        mx = li is not None and any(k!=lg_q[li][0] for k, _ in lg_q)
        out.append(i3.s_waitcnt(waitcnt((len(vm_q)-1-vi) if vi is not None else 0x3f, (0 if mx else len(lg_q)-1-li) if li is not None else 0x3f)))
        vm_q, lg_q = (vm_q[vi+1:] if vi is not None else vm_q), (([] if mx else lg_q[li+1:]) if li is not None else lg_q)
      out.append(it)
      if op in _VM_LD: vm_q.append(wrs)
      elif op in _VM_ST: vscnt += 1
      elif op in _DS_LD: lg_q.append(("ds", wrs))
      elif isinstance(it, i3.SMEM): lg_q.append(("smem", wrs))
      elif op in _DS_ST: lg_q.append(("ds", {-1}))
  return out
# ***** RDNA3Renderer *****
class RDNA3Renderer(ISARenderer):
  device, packed_args, has_local, has_shared, supports_float4 = "AMD", False, True, True, True
  global_max, local_max, shared_max, tensor_cores = (0x7fffffff, 0xffff, 0xffff), (1024, 1024, 1024), 65536, tc.amd_rdna3
  extra_matcher, pre_isel_matcher, isel_matcher = extra_matcher, pre_isel_matcher, isel_matcher
  pre_regalloc_matcher, post_regalloc_matcher, linear_ctx_type = pre_regalloc_matcher, post_regalloc_matcher, RDNA3LinearContext
  code_for_op = {op: lambda: None for op in (Ops.AND, Ops.OR, Ops.XOR, Ops.ADD, Ops.SUB, Ops.MUL, Ops.NEG, Ops.SHL, Ops.SHR, Ops.EXP2, Ops.LOG2,
    Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE, Ops.WHERE, Ops.FDIV, Ops.SQRT, Ops.TRUNC, Ops.TRUNCDIV, Ops.TRUNCMOD, Ops.MULACC)}
  def __init__(self, target:Target):
    if not target.arch.startswith("gfx11"): raise RuntimeError(f"RDNA3Renderer only supports gfx11*, got {target.arch}")
    super().__init__(target)
  def supported_dtypes(self): return {d for d in super().supported_dtypes() if d not in dtypes.fp8s}
  def regbuf_choices(self, x:UOp) -> tuple[UOp, ...]: return vpool(x.max_numel()*(2 if x.dtype.itemsize==8 else 1))
  def _tag(self, x:UOp): return (c[0] if isinstance(c:=x.body.arg.code, tuple) else c) if x.op is Ops.CALL else None
  def is_two_address(self, x:UOp) -> bool: return self._tag(x) in _TWO
  def is_disjoint_dst(self, x:UOp) -> bool: return self._tag(x) in _DISJ
  def preferred_reg(self, u:UOp, live:dict[UOp, UOp], cons:tuple[UOp, ...]) -> UOp|None:
    if self._tag(u) is not _O.PACK: return None
    best = max(cons, key=lambda r: sum(1 for k, s in enumerate(u.src_without_body) if (v:=vdef(s)) in live and live[v].arg.slot==r.arg.slot+k))
    return best if any((v:=vdef(s)) in live and live[v].arg.slot==best.arg.slot+k for k, s in enumerate(u.src_without_body)) else None
  def spill_fill(self, slot:int, r:UOp, ld:bool) -> list[UOp]:
    w, out, cur = r.max_numel(), list[UOp](), 0
    if slot<0 and not ((enc:=-(slot+1))&(1<<28)):
      vb, ix = (enc>>8)&0xFF, enc&0xFF
      return [emit_inst(i3.v_readlane_b32(ds[r.arg.slot+k], ds[256+vb+(ix+k)//32], (ix+k)%32) if ld else
        i3.v_writelane_b32(ds[256+vb+(ix+k)//32], ds[r.arg.slot+k], (ix+k)%32)) for k in range(w)]
    if slot<0:
      vx, boff, out = ds[256+((enc>>20)&0xFF)], enc&0xFFFFF, [emit_inst(i3.s_mov_b32(ds[_ST2], EXEC_LO)), emit_inst(i3.s_mov_b32(EXEC_LO, 1))]
      for k in range(w):
        os_, oi_, pre = scr_saddr(boff+k*4)
        out += pre+[*map(emit_inst, [i3.scratch_load_b32(vdst=vx, addr=ds[256], saddr=os_, offset=oi_, sve=0),
          i3.v_readlane_b32(ds[r.arg.slot+k], vx, 0)] if ld else [i3.v_writelane_b32(vx, ds[r.arg.slot+k], 0),
          i3.scratch_store_b32(addr=ds[256], data=vx, saddr=os_, offset=oi_, sve=0)])]
      return out+[emit_inst(i3.s_mov_b32(EXEC_LO, ds[_ST2]))]
    for coff, sz in mem_chunks(w*4):
      d, (os_, oi_, pre) = ds[r.arg.slot+cur:r.arg.slot+cur+sz//4-1] if sz>4 else ds[r.arg.slot+cur], scr_saddr(slot+coff)
      out, cur = out+pre+[emit_inst(_SLD[sz][0](vdst=d, addr=ds[256], saddr=os_, offset=oi_, sve=0) if ld else
        _SST[sz](addr=ds[256], data=d, saddr=os_, offset=oi_, sve=0))], cur+sz//4
    return out
  def spill(self, spill_slot:int, x:UOp) -> list[UOp]: return self.spill_fill(spill_slot, rdef(x), False)
  def fill(self, spill_slot:int, x:UOp, reg:UOp) -> list[UOp]: return self.spill_fill(spill_slot, reg, True)
  def asm(self, prg:UOp) -> bytes:
    uops = list(prg.src[1].src)
    assert uops and uops[0].op is Ops.CALL and uops[0].body.arg.code is _O.META, "missing RDNA3Ops.META"
    stack_size, lds_size, gid_mask = (imm_int(m) for m in uops[0].src_without_body)
    gids, raw = {i for i in range(3) if (gid_mask>>i)&1}, list[tuple|object]()
    for u in (u for u in uops[1:] if u.op is Ops.CALL):
      if (c:=u.body.arg.code) is _O.LABEL: raw.append(("LABEL", (u.src[1], len(u.src)>2)))
      elif isinstance(c, tuple) and c[0] is _O.BRANCH:
        t = u.src[1]
        raw.append(("BRANCH", c[1], (t.src[-1], True) if t.op is Ops.CALL and t.body.arg.code is _O.RNG_CMP else (t, False)))
      elif isinstance(c, tuple) and c[0] is _O.INST: raw.append(c[1])
      else: raise RuntimeError(f"unexpected post-regalloc uop: {c}")
    items, fin, pc, chg = insert_waits(raw), list(), 0, True
    wide = [False]*len(items)
    def sz(i, it): return ((20 if it[1].args[0] is i3.SOPPOp.S_BRANCH else 24) if wide[i] else 4) if isinstance(it, tuple) else it.size()
    while chg:
      tgts, pos, chg = {}, 0, False
      for i, it in enumerate(items):
        if isinstance(it, tuple) and it[0]=="LABEL": tgts[it[1]] = pos
        else: pos += sz(i, it)
      pos = 0
      for i, it in enumerate(items):
        if isinstance(it, tuple) and it[0]=="LABEL": continue
        if isinstance(it, tuple) and not wide[i] and not (-32768<=((tgts[it[2]]-(pos+4))>>2)<=32767): wide[i] = chg = True
        pos += sz(i, it)
    for i, it in enumerate(items):
      if isinstance(it, tuple) and it[0]=="LABEL": continue
      if not isinstance(it, tuple): fin.append(it)
      elif not wide[i]: fin.append(it[1](((tgts[it[2]]-(pc+4))>>2)&0xFFFF))
      else:
        rel, op, st = tgts[it[2]]-(pc+(4 if (op:=it[1].args[0]) is i3.SOPPOp.S_BRANCH else 8)), op, ds[_ST:_ST2]
        fin += ([] if op is i3.SOPPOp.S_BRANCH else [_INV[op](5)])+[i3.s_getpc_b64(st),
          i3.s_add_u32(ds[_ST], ds[_ST], rel&0xFFFFFFFF), i3.s_addc_u32(ds[_ST2], ds[_ST2], -1 if rel<0 else 0), i3.s_setpc_b64(st)]
      pc += sz(i, it)
    return assemble_linear(prg, self.target.arch, insts=fin, lds_size=lds_size, scratch_size=stack_size, gids=gids)
