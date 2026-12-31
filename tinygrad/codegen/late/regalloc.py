from tinygrad.uop.ops import UOp, Ops
from tinygrad.renderer.isa import vdef, regs, unsupported, LinearContext

def regalloc(ctx:LinearContext, lst:list[UOp]) -> list[UOp]:
  # Only operands and ordering nodes disappear here. An empty STACK is the anchor of UOp.group.
  uops = []
  for u in lst:
    if u.op in {Ops.CALL, Ops.BUFFER, Ops.RANGE, Ops.END}: uops.append(u)
    elif u.op not in {Ops.CONST, Ops.CAST, Ops.BITCAST, Ops.AFTER, Ops.NOOP, Ops.SINK} and u is not UOp(Ops.STACK): unsupported(u)
  ren, choices = ctx.ren, ctx.choices
  # compute live ranges
  lr: dict[UOp, list[int]] = {}
  definitions = [regs(u) for u in uops]
  operands = [{j:v for j,s in enumerate(u.src) if (v:=vdef(s)) is not None} for u in uops]
  loops: dict[int, int] = {} # the interval of each loop, from its RANGE to the jump back, whose src[1] is that RANGE
  for idx,u in reversed(list(enumerate(uops))):
    defs, uses = definitions[idx], operands[idx]
    for v in (*defs, *uses.values()): lr.setdefault(v, []).insert(0, idx)
    for v in defs:
      if v not in choices: choices[v] = (v,) if v.arg.slot >= 0 else ren.reg_class(v)
      if (n:=max((e for s,e in loops.items() if s <= lr[v][-1] < e), default=None)): lr[v].append(n)
    if u.op is Ops.RANGE: loops[idx] = max(j for j,x in enumerate(uops) if x.src[1:2] == (u,))

  spills: dict[UOp, int] = {} # mapping from virtual to stack offset
  code: list[list[UOp]] = [[] for _ in uops]
  stores: list[tuple[int, UOp, UOp]] = [] # a definition needs a store only if it spills later
  replaced: dict[UOp, UOp] = {}
  live: dict[UOp, UOp] = {} # mapping from virtual to real that's currently assigned to it
  # At the backedge restore loop inputs, then merge with the path that skipped the body.
  live_ins: dict[int, tuple[dict[UOp, UOp], dict[UOp, UOp]]] = {}

  def next_use(v:UOp, i:int) -> int: return next((j for j in lr[v] if j >= i), len(uops))
  # a value isn't read after i if it has no next use, or if the same block writes its register next
  def is_last_read(v:UOp, i:int) -> bool:
    return (n:=next_use(v, i+1)) == len(uops) or \
      (v in definitions[n] and v not in operands[n].values() and not any(u.op in (Ops.RANGE, Ops.END) for u in uops[i:n]))

  # each column of the register choices is one legal assignment for all results
  def alloc(i:int, *cons:tuple[UOp, ...]) -> tuple[UOp, ...]:
    live_inv = {v:k for k,v in live.items()}
    # free registers are preferred, then those needed furthest in the future. the first assignment wins ties
    best = max(zip(*cons), key=lambda rs: min(next_use(live_inv[r], i) if r in live_inv else len(uops) for r in rs))
    for r in best: live.pop(live_inv.get(r, r), None)
    return best

  # the first reload allocates the spill slot for all definitions of v
  def fill(v:UOp, i:int, dest:UOp|None=None):
    r, = alloc(i, choices[v] if dest is None else (dest,))
    if v not in spills: spills[v] = ctx.assign_spill_slot(r)
    code[i].append(ren.fill(spills[v], r.cast(v.dtype)))
    live[v] = r

  for i,u in enumerate(uops):
    # allocate uses, a constrained reload can evict an earlier operand
    uses, defs = operands[i], definitions[i]
    while (missing:=next((v for v in uses.values() if v not in live), None)) is not None: fill(missing, i)
    inputs = tuple(live[uses[j]].cast(s.dtype) if j in uses else replaced.get(s, s) for j,s in enumerate(u.src))

    # a copy takes over the register of its source if the source isn't read again
    if u.op is Ops.CALL and u.body.arg.code in ren.copies:
      (dst,), (src,) = defs, uses.values()
      if dst not in live and is_last_read(src, i) and live[src] in choices[dst]: live[dst] = live.pop(src)

    # allocate defs, the registers of all results are chosen together
    if (new:=[v for v in defs if v not in live]): live.update(zip(new, alloc(i+1, *[choices[v] for v in new])))
    stores.extend((i, v, live[v].cast(u.dtype)) for v in defs)

    # loop prologue, avoid loading inside the loop
    if u.op is Ops.RANGE:
      # values needed first get registers first, only values used in the loop need to be restored at its end
      used_in_loop = (v for v in live.keys() | spills.keys() if next_use(v, i) < loops[i])
      live_in: dict[UOp, UOp] = {}
      for v in sorted(used_in_loop, key=lambda k: (next_use(k, i), lr[k][0], k.key)):
        # if all the possible registers are already in live_in there's no space for this var
        if set(choices[v]).issubset(live_in.values()): continue
        if v not in live: fill(v, i)
        live_in[v] = live[v]
      live_ins[loops[i]] = live_in, live.copy()

    # loop epilogue at the jump back, reload registers that were live at loop entry
    if i in live_ins:
      entry, skipped = live_ins.pop(i)
      # TODO: if a uop is in a different reg in live out vs live in move between registers instead of loading
      # TODO: don't reload if first use in loop is a load
      for v,r in entry.items():
        if live.get(v) is not r: fill(v, i, r)
      # A register is valid after the loop only if both paths agree, even before a spill slot exists.
      live = {v:r for v,r in live.items() if skipped.get(v) is r}

    if u.op is Ops.CALL:
      ins = inputs[1].ins(u.body.arg.code, *inputs[2:], dtype=u.dtype, regs=tuple(live[v] for v in defs))
      replaced[u] = ins
      if u.body.arg.code not in ren.copies or vdef(ins) is not vdef(inputs[1]): code[i].append(ins)

  for i,v,r in stores:
    if v in spills: code[i].append(ren.spill(spills[v], r))
  return ctx.add_frame([ins for block in code for ins in block])
