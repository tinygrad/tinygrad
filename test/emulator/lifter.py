"""Architecture-neutral helpers for instruction emulators lowered to tinygrad UOps."""
from collections.abc import Callable, Iterator
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.helpers import dedup
from tinygrad.uop.ops import UOp, Ops, KernelInfo, uopfunc

def lower_body(sink:UOp) -> UOp:
  bufs = [u for u in sink.toposort() if u.op is Ops.PARAM]
  body = sink.substitute({b:UOp.param(i, b.dtype, b.shape, name=b.arg.name, addrspace=b.addrspace) for i,b in enumerate(bufs)}, walk=True)
  return body.call(*bufs)

def instruction_block(instructions:list[UOp]) -> tuple[UOp, list[UOp]]:
  bufs = dedup([b for call in instructions for b in call.src[1:] if b.op is Ops.PARAM or b.addrspace is AddrSpace.ALU])
  params = {b:UOp.param(i, b.dtype, b.shape, addrspace=b.addrspace) for i,b in enumerate(bufs)}
  linear = list(params.values())
  for call in instructions:
    linear.append(call.replace(src=(call.body, *(params[b] for b in call.src[1:]))))
  body = UOp(Ops.PROGRAM, src=(sink:=UOp.sink(*linear, arg=KernelInfo("emu_block")), UOp(Ops.LINEAR, src=(*linear, sink))))
  return body, bufs

def emit_block(block_pc:int, end:UOp, scopes:tuple[UOp, ...], *, block_calls:dict[int, UOp],
               block_values:dict[int, dict[UOp, UOp]], buffers:dict[UOp, tuple[UOp, int]], route:UOp,
               n_waves:int, routed:bool) -> UOp:
  call = block_calls[block_pc]
  bufs = call.src_without_body
  values = block_values[block_pc]
  args = [values.get(b, b) if b.addrspace is AddrSpace.ALU else buffers[b][0] for b in bufs]
  args += [UOp.const(block_pc, route.dtype).after(end, *scopes)]
  params = [UOp.param(i, a.dtype, a.shape, addrspace=b.addrspace) for i,(a,b) in enumerate(zip(args, bufs))]
  params.append(UOp.param(len(bufs), route.dtype, addrspace=AddrSpace.ALU))
  # add gates and wave range to the CALL
  w = UOp.range(n_waves, 0, dtype=dtypes.int)
  gates = (UOp.range(params[bufs.index(route)][w].load().eq(params[-1]).cast(route.dtype), 1, dtype=dtypes.int),) if routed else ()
  call_args = [p if b.addrspace is AddrSpace.ALU else p.after(*gates, w).shrink(((w*s, (w+1)*s),))
               if (s:=buffers[b][1]) else p.after(*gates, w) for b,p in zip(bufs, params)]
  return UOp.group(call.body.call(*call_args), *gates, w).end(*gates).end(w).sink(arg=KernelInfo("emu_waves")).call(*args)

@uopfunc
def emu_loop_active(routes:UOp, active:UOp, header:UOp, waves:UOp):
  w = UOp.range(waves, 0, dtype=dtypes.int)
  return active[0].store(routes[w].load().eq(header).cast(dtypes.u32).reduce(w, arg=Ops.MAX).ne(0)).sink()

# a block has an empty body; a loop contains its header block and the rest of its iteration.
CFGRegion = tuple[int, list["CFGRegion"]]

def emit_cfg(regions:list[CFGRegion], routes:UOp, active:UOp, waves:UOp, axes:Iterator[int],
             emit_block:Callable[[int, UOp, tuple[UOp, ...]], UOp], end:UOp, scopes:tuple[UOp, ...]=()) -> UOp:
  def emit_dispatch(regions:list[CFGRegion], scopes:tuple[UOp, ...], end:UOp) -> UOp:
    for pc, body in regions:
      if body:
        loop = UOp.loop(next(axes)).replace(src=(UOp(Ops.NOOP).after(end),))
        end = emit_dispatch(body, scopes+(loop,), loop)
        # waves that exited keep their route while the remaining waves repeat the loop.
        check = emu_loop_active(routes.after(end, *scopes, loop), active, UOp.const(pc, routes.dtype), waves)
        end = end.backedge(loop, active.after(check, *scopes, loop)[0].load())
      else:
        # complete the block for every participating wave before entering its successors, including barrier successors.
        end = emit_block(pc, end, scopes)
    return end
  return emit_dispatch(regions, scopes, end)

def cfg_regions(paths:dict[int, dict[int, int]], entry:int) -> list[CFGRegion]:
  # number the reachable blocks in DFS postorder, without recursion on long instruction streams.
  order:dict[int, int] = {}
  seen, pending = set(), [(entry, False)]
  while pending:
    pc, visited = pending.pop()
    if visited: order[pc] = len(order)
    elif pc not in seen:
      seen.add(pc)
      pending.append((pc, True))
      pending.extend((dst, False) for dst in sorted(paths[pc], reverse=True))
  preds:dict[int, set[int]] = {pc:set() for pc in order}
  for pc in order:
    for dst in paths[pc]: preds[dst].add(pc)
  def build(remaining:set[int]) -> list[CFGRegion]:
    regions: list[CFGRegion] = []
    # reverse postorder and predecessor walks partition this region into SCCs in execution order.
    for pc in sorted(remaining, key=order.__getitem__, reverse=True):
      if pc not in remaining: continue
      component, todo = set(), [pc]
      while todo:
        if (dst:=todo.pop()) not in remaining: continue
        remaining.remove(dst)
        component.add(dst)
        todo.extend(preds[dst])
      body:list[CFGRegion] = []
      if len(component) > 1 or pc in paths[pc]:
        # Bourdoncle WTO: removing the max-postorder head exposes nested loops; the original DFS order still applies,
        # and after one pass through body every wave still in component is guaranteed to be at pc.
        body = [(pc, [])] + build(component - {pc})
      regions.append((pc, body))
    return regions
  return build(set(order))
