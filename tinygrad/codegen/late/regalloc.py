import itertools
from tinygrad.helpers import dedup, get_single_element
from tinygrad.uop.ops import UOp, Ops, PatternMatcher, UPat
from tinygrad.renderer.isa import ISARenderer, vdef, reg_units, is_phys_reg, subreg_replace, LinearContext

# ops that participate in register allocation
REGALLOC_OPS = {Ops.CALL, Ops.BUFFER, Ops.RANGE, Ops.END, Ops.IF, Ops.ENDIF, Ops.BACKEDGE}
CF_OPS = {Ops.IF, Ops.ENDIF, Ops.RANGE, Ops.END, Ops.BACKEDGE}

class LinearScanRegallocContext:
  def __init__(self, ctx:LinearContext, uops:list[UOp], ren:ISARenderer):
    self.uops = uops = [u for u in uops if u.op in REGALLOC_OPS]
    self.ren = ren
    self.idx = itertools.count()

    # compute live ranges
    self.live_range: dict[UOp, list[int]] = {}
    self.defs = [ctx.reg_choices(u) for u in uops]
    choices = {p:rs for defs in self.defs for p,rs in defs.items()}
    uses_at = [{vdef(s) for s in u.src} for u in uops]
    next_cf = [len(uops)] * (len(uops) + 1)
    for k in range(len(uops) - 1, -1, -1): next_cf[k] = k if uops[k].op in CF_OPS else next_cf[k + 1]
    lr = self.live_range
    loops: dict[int, int] = {} # the interval of each loop, from its RANGE to the last uop that reads that RANGE
    for idx,u in reversed(list(enumerate(uops))):
      defs = tuple(self.defs[idx])
      for v in defs + tuple(vdef(s) for s in dedup(u.src)):
        if v is not None: lr.setdefault(v, []).insert(0, idx)
      for v in defs:
        if (n:=max((e for s,e in loops.items() if s <= lr[v][-1] < e), default=None)): lr[v].append(n)
      if u.op is Ops.RANGE: loops[idx] = max((j for j,x in enumerate(uops) if u in x.src), default=idx)

    # allocate registers
    self.spills: dict[UOp, int] = {} # mapping from virtual to stack offset
    self.reals: dict[int, dict[UOp, UOp]] = {} # mapping from virtual to real at each program point
    self.insert_before: dict[int, list[tuple[UOp, UOp]]] = {} # fills to be inserted at each program point
    live: dict[UOp, UOp] = {} # mapping from virtual to real that's currently assigned to it
    live_ins: list[dict[UOp, UOp]] = [] # mapping from virtual to real at loop entry
    if_live: list[dict[UOp, UOp]] = [] # mapping from virtual to real at divergent IF entry
    div_evicted: list[set[UOp]] = [] # virtuals evicted inside open divergent IF regions

    def is_dead_at(v:UOp, i:int) -> bool:
      if lr[v][-1] < i: return True
      if i >= len(uops): return False
      j = next((k for k in lr[v] if k >= i), len(uops))
      return j < next_cf[i] and v in self.defs[j] and v not in uses_at[j]

    def alloc(cons:tuple[UOp, ...], i:int, locked:frozenset[int]=frozenset(), pref:UOp|None=None) -> UOp:
      unit_owner = {unit:k for k,r in live.items() if not is_dead_at(k, i) for unit in reg_units(r)}
      valid = [r for r in cons if not (locked & set(reg_units(r)))]
      assert valid, f"no register choice available outside locked units at uop {i}: {uops[i]}"
      def score(r:UOp):
        victims = {unit_owner[unit] for unit in reg_units(r) if unit in unit_owner}
        return (min((next((j-i for j in lr[v] if j >= i), len(uops)) for v in victims), default=len(uops)), -len(victims), int(r is pref))
      reg = max(valid, key=score)
      for v in [k for k,r in list(live.items()) if set(reg_units(r)) & set(reg_units(reg))]:
        live.pop(v)
        if not is_dead_at(v, i):
          for ev in div_evicted: ev.add(v)
      return reg

    # assign register to spilled virtual and record load to be emitted before current uop, also assign it a stack slot
    def fill(v:UOp, i:int, cons:tuple[UOp, ...]|None=None, locked:frozenset[int]=frozenset()) -> UOp:
      r = alloc(cons if cons is not None else choices[v], i, locked)
      if v not in self.spills: self.spills[v] = ctx.assign_spill_slot(r)
      self.insert_before.setdefault(i, []).append((v, r))
      return r

    for i,u in enumerate(uops):
      for v in [k for k in live if lr[k][-1] < i]: live.pop(v)
      # allocate uses
      use_vregs = [v for s in u.src if (v:=vdef(s)) is not None and (v in choices or not is_phys_reg(v))]
      for v in use_vregs:
        if v not in live:
          locked = frozenset(unit for uv in use_vregs if uv in live for unit in reg_units(live[uv]))
          live[v] = fill(v, i, locked=locked)
      for v in use_vregs: self.reals.setdefault(i, {})[v] = live[v]

      # allocate defs
      if self.defs[i]:
        def_locked: set[int] = set()
        for j,v in enumerate(self.defs[i]):
          if v not in live:
            cons, pref = choices[v], None
            locked = frozenset(def_locked)
            # two address instructions (src is reused by def) can only coalesce reused src[0], disjoint from src[1:]
            if ren.is_two_address(u) and j == 0:
              uses = tuple(live.get(src) if (src:=vdef(s)) is not None else None for s in u.src_without_body)
              u0 = uses[0] if uses else None
              forbidden = frozenset(unit for r in uses[1:] if r is not None for unit in reg_units(r))
              locked |= forbidden
              if u0 is not None and u0.max_numel() > 1:
                cons = tuple(r for r in cons if r is u0 or not (set(reg_units(r)) & set(reg_units(u0)))) or cons
              if u0 is not None and u0 in cons and not (set(reg_units(u0)) & forbidden):
                cons, pref = (u0,) + tuple(r for r in cons if r is not u0), u0
            elif ren.is_disjoint_dst(u):
              uses = tuple(live.get(src) if (src:=vdef(s)) is not None else None for s in u.src_without_body)
              locked |= frozenset(unit for r in uses if r is not None for unit in reg_units(r))
            elif j == 0 and (pr:=ren.preferred_reg(u, live, cons)) is not None and not (locked & set(reg_units(pr))):
              cons, pref = (pr,) + tuple(r for r in cons if r is not pr), pr
            if live_ins and v in live_ins[-1] and (lr_r:=live_ins[-1][v]) in cons and not (locked & set(reg_units(lr_r))):
              cons, pref = (lr_r,) + tuple(r for r in cons if r is not lr_r), lr_r
            live[v] = alloc(cons, i+1, locked, pref)
          def_locked.update(reg_units(live[v]))
          self.reals.setdefault(i, {})[v] = live[v]

      # divergent IF tracking
      if u.op is Ops.IF:
        if_live.append(dict(live))
        div_evicted.append(set())
      elif u.op is Ops.ENDIF:
        saved, evicted = if_live.pop(), div_evicted.pop()
        for v in list(live):
          if v in evicted or (v in self.spills and v not in saved): live.pop(v)

      # loop prologue, avoid loading inside the loop
      if u.op is Ops.RANGE:
        # we move to registers vars used in the loop sorted by next use, vars not used in the loop will not be reloaded in the epilogue
        used_in_loop = [v for v in live.keys() | self.spills.keys() if any(i <= l < loops[i] for l in lr[v])]
        sorted_uses = sorted(used_in_loop, key=lambda k: (next(l-i for l in lr[k] if l >= i), lr[k][0], k.key))
        live_in: dict[UOp, UOp] = {}
        live_in_units: set[int] = set()
        for v in sorted_uses:
          # if all possible register choices overlap live_in units there's no space for this var
          if all(any(unit in live_in_units for unit in reg_units(r)) for r in choices[v]): continue
          if v not in live or (set(reg_units(live[v])) & live_in_units): live[v] = fill(v, i, locked=frozenset(live_in_units))
          live_in[v] = live[v]
          live_in_units.update(reg_units(live[v]))
        live_ins.append(live_in)

      # loop epilogue at the loop's last reader, reload registers that were live at loop entry
      for ls in sorted((s for s,e in loops.items() if e == i), reverse=True):
        live_in = live_ins.pop()
        restored_units: set[int] = set()
        for v,r in live_in.items():
          if live.get(v) is not r: live[v] = fill(v, i, (r,), locked=frozenset(restored_units))
          restored_units.update(reg_units(r))
        # spilled vars created in the loop, or outer vars spilled inside a divergent loop, must reload after exit
        is_div = ctx.is_divergent_range(uops[ls])
        for v in list(live.keys()):
          if v in self.spills and (v not in live_in or (is_div and lr[v][0] < ls)): live.pop(v)

def regalloc_rewrite(ctx:LinearScanRegallocContext, x:UOp):
  i = next(ctx.idx)
  nsrc = []
  for j,s in enumerate(x.src):
    # v here is the virtual defined by the original s as s is the rewritten version
    if (v:=vdef(ctx.uops[i].src[j])) in ctx.reals.get(i, {}): nsrc.append(subreg_replace(ctx.uops[i].src[j], ctx.reals[i][v]))
    else: nsrc.append(s)
  nx = x.replace(src=tuple(nsrc))
  if (defs:=ctx.defs[i]):
    r, src = tuple(ctx.reals[i][v] for v in defs), nx.src_without_body
    nx = get_single_element(r).cast(nx.dtype) if nx.op is Ops.BUFFER else src[0].ins(nx.body.arg.code, *src[1:], dtype=nx.dtype, regs=r)

  before = [inst for v,r in ctx.insert_before.get(i, []) for inst in ctx.ren.fill(ctx.spills[v], ctx.uops[ctx.live_range[v][0]], r)]
  after = [inst for j,v in enumerate(defs) if v in ctx.spills
           for inst in ctx.ren.spill(ctx.spills[v], nx if j == 0 else ctx.reals[i][v].cast(v.dtype))]

  return nx, before + [nx] + after

pm_regalloc_rewrite = PatternMatcher([
  (UPat(REGALLOC_OPS, name="x"), regalloc_rewrite),
])
