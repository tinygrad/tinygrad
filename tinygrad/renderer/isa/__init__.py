import itertools
from tinygrad.dtype import DType, AddrSpace
from tinygrad.uop.ops import UOp, Ops, PatternMatcher
from tinygrad.renderer import Renderer

PHYSICAL_REGS: dict[str, UOp] = {}
def physical_reg(u:UOp) -> UOp|None: return PHYSICAL_REGS.get(u.arg.name)

def vreg(slot:int, dtype:DType, choices:tuple[UOp, ...]|UOp, name:str="vreg", shape=()) -> tuple[UOp, ...]:
  return UOp.param(slot, dtype, shape, name=name, addrspace=AddrSpace.REG), choices if isinstance(choices, UOp) else UOp(Ops.STACK, src=choices)

class IselContext:
  def __init__(self, sink:UOp|None=None):
    self.reg_n = itertools.count()
    # register buffers indexed at runtime can't be split into one register per element
    self.indexed_regs = {u.src[0].without_after for u in sink.toposort() if u.op is Ops.INDEX and u.addrspace is AddrSpace.REG
                         and (u.src[1].src[0] if u.src[1].op is Ops.CAST else u.src[1]).op is not Ops.CONST} if sink is not None else set()
  def vreg(self, dtype:DType, choices:tuple[UOp, ...]|UOp, shape=()): return vreg(next(self.reg_n), dtype, choices, shape=shape)

def lanes(r:UOp) -> tuple[UOp, ...]: return r.src if r.op is Ops.STACK else (r,)

# the registers an ins defines exist in the src of NATIVE, with additional definitions in an AFTER
def regs(u:UOp) -> tuple[UOp, ...]:
  if u.op is Ops.BUFFER and u.addrspace is AddrSpace.REG: return (r,) if (r:=physical_reg(u)) is not None else ()
  if u.op is not Ops.CALL: return ()
  src = u.body.src[0]
  return src.src if src.op is Ops.AFTER else (src,)

def vdef(u:UOp) -> UOp|None:
  # a BITCAST or CAST that survives isel is no instruction, it reads the register of its source
  if u.op in {Ops.AFTER, Ops.BITCAST, Ops.CAST}: return vdef(u.src[0])
  if u.op is Ops.PARAM and u.addrspace is AddrSpace.REG: return u
  operands = regs(u)
  return operands[0] if operands and operands[0].addrspace is AddrSpace.REG else None

def rdef(u:UOp) -> UOp|None: return physical_reg(p) if (p:=vdef(u)) is not None else None

def register_choices(u:UOp) -> dict[UOp, tuple[UOp, ...]]:
  operands = regs(u)
  return {p:(r,) if (r:=physical_reg(p)) is not None else operands[i+1].src
          for i,p in enumerate(operands) if p.op in (Ops.PARAM, Ops.BUFFER) and p.addrspace is AddrSpace.REG}

class LinearContext:
  def __init__(self, ren:'ISARenderer', uops:list[UOp], local_size:tuple[int, ...]=()):
    self.ren, self.stack_size, self.vregs = ren, 0, itertools.count(max([0]+[p.arg.slot+1 for u in uops for p in register_choices(u)]))
  def filter_choices(self, rs:tuple[UOp, ...]) -> tuple[UOp, ...]: return rs
  def insert_linearized(self, uops:list[UOp]) -> list[UOp]: return uops
  def spill_size(self, r:UOp) -> int: raise NotImplementedError("arch specific")
  def assign_spill_slot(self, r:UOp) -> int:
    slot = self.stack_size
    self.stack_size += self.spill_size(r)
    return slot

class ISARenderer(Renderer):
  pre_isel_matcher: PatternMatcher
  isel_matcher: PatternMatcher
  pre_regalloc_matcher: PatternMatcher
  post_regalloc_matcher: PatternMatcher
  linear_ctx_type: type[LinearContext] = LinearContext

  def is_two_address(self, x:UOp) -> bool: return False
  def spill(self, spill_slot:int, x:UOp) -> UOp: raise NotImplementedError("arch specific")
  def fill(self, spill_slot:int, x:UOp, reg:UOp) -> UOp: raise NotImplementedError("arch specific")

# x86 registers are module level uops: build them at import like the rest of codegen, not on first use of the CPU device
import tinygrad.renderer.isa.x86  # noqa: E402,F401 # pylint: disable=wrong-import-position,unused-import
