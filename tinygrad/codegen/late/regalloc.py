import bisect, heapq, itertools
from tinygrad.helpers import dedup, get_single_element
from tinygrad.uop.ops import UOp, Ops, PatternMatcher, UPat
from tinygrad.renderer.isa import ISARenderer, vdef, LinearContext, register_choices, lanes

# ops that participate in register allocation
REGALLOC_OPS = {Ops.CALL, Ops.BUFFER, Ops.RANGE, Ops.END}

class LinearScanRegallocContext:
  # returns the uop that defines the virtual register
  def vdef(self, v:UOp) -> UOp: return self.uops[self.live_range[v][0]]
  def __init__(self, ctx:LinearContext, uops:list[UOp], ren:ISARenderer):
    self.uops = uops = [u for u in uops if u.op in REGALLOC_OPS]
    self.ren = ren
    self.idx = itertools.count()

    # compute live ranges
    self.live_range: dict[UOp, list[int]] = {}
    self.defs = [register_choices(u) for u in uops]
    choices = {p:ctx.filter_choices(rs) for defs in self.defs for p,rs in defs.items()}
    lr = self.live_range
    loops: dict[int, int] = {} # the interval of each loop, from its RANGE to the last uop that reads that RANGE
    last_use: dict[UOp, int] = {}
    for idx,u in reversed(list(enumerate(uops))):
      defs = tuple(self.defs[idx])
      for s in u.src: last_use.setdefault(s, idx)
      for v in defs + tuple(vdef(s) for s in dedup(u.src)):
        if v is not None: lr.setdefault(v, []).append(idx)
      for v in defs:
        if (n:=max((e for s,e in loops.items() if s <= lr[v][0] < e), default=None)): lr[v].insert(0, n)
      if u.op is Ops.RANGE: loops[idx] = last_use[u]
    for l in lr.values(): l.reverse()
    loop_ends = set(loops.values())

    # allocate registers
    self.spills: dict[UOp, int] = {} # mapping from virtual to stack offset
    spilled: dict[UOp, UOp] = {} # spilled virtuals -> sample physical reg
    self.reals: dict[int, dict[UOp, UOp]] = {} # mapping from virtual to real at each program point
    self.insert_before: dict[int, list[tuple[UOp, UOp]]] = {} # fills to be inserted at each program point
    live: dict[UOp, UOp] = {} # mapping from virtual to real that's currently assigned to it
    live_ins: list[dict[UOp, UOp]] = [] # mapping from virtual to real at loop entry

    def alloc(cons:tuple[UOp, ...], i:int) -> UOp:
      owners = {lane:v for v,r in live.items() for lane in lanes(r)}
      if (reg:=next((r for r in cons if all(lane not in owners or lr[owners[lane]][-1] < i for lane in lanes(r))), None)) is None:
        next_use = {v:lr[v][p] if (p:=bisect.bisect_left(lr[v], i)) < len(lr[v]) else len(uops) for v in live}
        reg = max(cons, key=lambda r: min((next_use[owners[lane]] for lane in lanes(r) if lane in owners), default=len(uops)))
      for lane in lanes(reg):
        if lane in owners: live.pop(owners[lane], None)
      return reg

    # assign register to spilled virtual and record load to be emitted before current uop, also mark it for a stack slot
    def fill(v:UOp, i:int, cons:tuple[UOp, ...]|None=None) -> UOp:
      r = alloc(cons if cons is not None else choices[v], i)
      if v not in spilled: spilled[v] = r
      self.insert_before.setdefault(i, []).append((v, r))
      return r

    for i,u in enumerate(uops):
      # allocate uses
      for s in u.src:
        if (v:=vdef(s)) is None: continue
        if v not in live: live[v] = fill(v, i)
        self.reals.setdefault(i, {})[v] = live[v]

      # allocate defs
      if self.defs[i]:
        for j,v in enumerate(self.defs[i]):
          if v not in live:
            cons = choices[v]
            # two address instructions (src is reused by def) can only coalesce reused src.
            # reused src goes first to get priority in case of a tiebreak
            if ren.is_two_address(u) and j == 0:
              uses = tuple(live.get(src) if (src:=vdef(s)) is not None else None for s in u.src_without_body)
              cons = ((uses[0],) if uses[0] in cons else ()) + tuple(r for r in cons if r not in uses)
            live[v] = alloc(cons, i if cons[0].op is Ops.STACK else i+1)
          self.reals.setdefault(i, {})[v] = live[v]

      # loop prologue, avoid loading inside the loop
      if u.op is Ops.RANGE:
        # we move to registers vars used in the loop sorted by next use, vars not used in the loop will not be reloaded in the epilogue
        used_in_loop = [v for v in live.keys() | spilled.keys() if any(i <= l < loops[i] for l in lr[v])]
        sorted_uses = sorted(used_in_loop, key=lambda k: (next(l-i for l in lr[k] if l >= i), lr[k][0], k.key))
        live_in: dict[UOp, UOp] = {}
        for v in sorted_uses:
          # if all the possible registers are already in live_in there's no space for this var
          occupied = {lane for r in live_in.values() for lane in lanes(r)}
          available = tuple(r for r in choices[v] if occupied.isdisjoint(lanes(r)))
          if not available: continue
          if v not in live: live[v] = fill(v, i, available)
          live_in[v] = live[v]
        live_ins.append(live_in)

      # loop epilogue at the loop's last reader, reload registers that were live at loop entry
      if i in loop_ends:
        # TODO: if a uop is in a different reg in live out vs live in move between registers instead of loading
        # TODO: don't reload if first use in loop is a load
        live_in = live_ins.pop()
        for v,r in live_in.items():
          if live.get(v) is not r: live[v] = fill(v, i, (r,))
        # a spilled var that only got a register inside the loop must be forced to reload from spill slot
        for v in list(live.keys()):
          if v in spilled and v not in live_in: live.pop(v)

    # assign spill slots now that lifetimes/assignees are known
    active: list[tuple[int, int, int]] = [] # binary heap of currently occupied slots (end, sz, slot)
    free: dict[int, list[int]] = {} # available slots that have already been allocated
    for v in sorted(spilled, key=lambda v: lr[v][0]):
      start, sz = lr[v][0], ctx.spill_size(spilled[v])
      while active and active[0][0] < start:
        _, fsz, fslot = heapq.heappop(active)
        free.setdefault(fsz, []).append(fslot)
      slot = free[sz].pop() if free.get(sz) else ctx.assign_spill_slot(spilled[v])
      self.spills[v] = slot
      heapq.heappush(active, (lr[v][-1], sz, slot))

def regalloc_rewrite(ctx:LinearScanRegallocContext, x:UOp):
  i = next(ctx.idx)
  def assigned(v:UOp):
    r = ctx.reals[i][v]
    if r.op is not Ops.STACK: return r
    base = r.src[0]
    return UOp.param(base.arg.slot, v.dtype, v.shape, name=base.arg.name, addrspace=v.addrspace)
  nsrc = []
  for j,s in enumerate(x.src):
    # v here is the virtual defined by the original s as s is the rewritten version
    if (v:=vdef(ctx.uops[i].src[j])) in ctx.reals.get(i, {}): nsrc.append(assigned(v).cast(s.dtype))
    else: nsrc.append(s)
  nx = x.replace(src=tuple(nsrc))
  if (defs:=ctx.defs[i]):
    r = tuple(assigned(v) for v in defs)
    nx = get_single_element(r).cast(nx.dtype) if nx.op is Ops.BUFFER else UOp.ins(nx.body.arg.code, nx.src_without_body, nx.dtype, *r)

  before = [ctx.ren.fill(ctx.spills[v], ctx.vdef(v), r) for v,r in ctx.insert_before.get(i, [])]
  after = [ctx.ren.spill(ctx.spills[v], nx) for v in defs if v in ctx.spills]

  return nx, before + [nx] + after

pm_regalloc_rewrite = PatternMatcher([
  (UPat(REGALLOC_OPS, name="x"), regalloc_rewrite),
])
