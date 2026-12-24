import itertools
from tinygrad.dtype import DType, AddrSpace
from tinygrad.uop import Ops
from tinygrad.uop.ops import UOp, PatternMatcher
from tinygrad.renderer import Renderer
from tinygrad.helpers import unwrap

def is_phys_reg(u:UOp) -> bool: return u.op is Ops.BUFFER and u.addrspace is AddrSpace.REG and u.arg.slot >= 0
def reg_units(r:UOp) -> range: return range(r.arg.slot, r.arg.slot + r.max_numel())
def vreg(slot:int, dtype:DType, choices:tuple[UOp, ...]) -> UOp:
  return UOp.stack(*choices).after(UOp.param(slot, dtype, addrspace=AddrSpace.REG))

def regs(u:UOp, ren:'ISARenderer|None'=None) -> tuple[UOp, ...]:
  if u.op is Ops.BUFFER and u.addrspace is AddrSpace.REG:
    return (u if is_phys_reg(u) else vreg(u.arg.slot, u.dtype, unwrap(ren).regbuf_choices(u)),)
  if u.op is not Ops.CALL: return ()
  src = u.body.src[0]
  ret = src.src if src.op is Ops.AFTER and src.src[1].op is not Ops.PARAM else (src,)
  return tuple(r.src[0] if r.op is Ops.CAST else r for r in ret)

def cidx(u:UOp) -> int|None:
  if u.op is not Ops.INDEX or len(u.src) != 2 or u.src[0].without_after.op in {Ops.BUFFER, Ops.PARAM}: return None
  c = u.src[1].src[0] if u.src[1].op is Ops.CAST else u.src[1]
  return int(c.val) if c.op is Ops.CONST else None

def vdef(u:UOp) -> UOp|None:
  # a BITCAST, CAST, or non-buffer constant-index slice that survives isel reads the register of its source
  if u.op in {Ops.AFTER, Ops.BITCAST, Ops.CAST} or (u.op is Ops.EXPAND and u.src[1].vmax == 1): return vdef(u.src[0])
  if cidx(u) is not None: return vdef(u.src[0])
  if u.op is Ops.BUFFER and u.addrspace is AddrSpace.REG:
    return u if is_phys_reg(u) else UOp.param(u.arg.slot, u.dtype, addrspace=AddrSpace.REG)
  if not (operands:=regs(u)): return None
  return operands[0].src[1] if operands[0].op is Ops.AFTER else operands[0] if operands[0].addrspace is AddrSpace.REG else None

def subreg_replace(s:UOp, r:UOp) -> UOp:
  off, sliced, u = 0, False, s
  while u.op in {Ops.AFTER, Ops.BITCAST, Ops.CAST} or (u.op is Ops.EXPAND and u.src[1].vmax == 1) or cidx(u) is not None:
    if (ci:=cidx(u)) is not None: off, sliced = off + ci, True
    u = u.src[0]
  return UOp.placeholder((1,), s.dtype, r.arg.slot + off, AddrSpace.REG) if sliced else r.cast(s.dtype)

def rdef(u:UOp) -> UOp: return unwrap(p if (p:=vdef(u)) is not None and is_phys_reg(p) else None)

def register_choices(u:UOp, ren:'ISARenderer|None'=None) -> dict[UOp, tuple[UOp, ...]]:
  operands = regs(u, ren)
  return {p.src[1] if p.op is Ops.AFTER else p:(p.src[0].src if p.op is Ops.AFTER else (p,))
          for p in operands if p.op is Ops.AFTER or is_phys_reg(p)}

class LinearContext:
  def __init__(self, ren:'ISARenderer', uops:list[UOp]):
    self.ren, self.stack_size = ren, 0
    self.vregs = itertools.count(min([0]+[p.arg.slot for u in uops for p in register_choices(u, ren)])-1, -1)
  def reg_choices(self, u:UOp) -> dict[UOp, tuple[UOp, ...]]: return register_choices(u, self.ren)
  def insert_linearized(self, uops:list[UOp]) -> list[UOp]: return uops
  def is_divergent_range(self, rng:UOp) -> bool: return False
  def assign_spill_slot(self, r:UOp) -> int: raise NotImplementedError("arch specific")

class ISARenderer(Renderer):
  pre_isel_matcher: PatternMatcher
  isel_matcher: PatternMatcher
  pre_regalloc_matcher: PatternMatcher
  post_regalloc_matcher: PatternMatcher
  linear_ctx_type: type[LinearContext] = LinearContext

  def regbuf_choices(self, x:UOp) -> tuple[UOp, ...]: raise NotImplementedError("arch specific")
  def preferred_reg(self, u:UOp, live:dict[UOp, UOp], cons:tuple[UOp, ...]) -> UOp|None: return None
  def is_two_address(self, x:UOp) -> bool: return False
  def is_disjoint_dst(self, x:UOp) -> bool: return False
  def spill(self, spill_slot:int, x:UOp) -> list[UOp]: raise NotImplementedError("arch specific")
  def fill(self, spill_slot:int, x:UOp, reg:UOp) -> list[UOp]: raise NotImplementedError("arch specific")
