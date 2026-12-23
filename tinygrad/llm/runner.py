from __future__ import annotations
import itertools
from dataclasses import replace
from tinygrad import Tensor, UOp
from tinygrad.engine.jit import _TinyJit, jit_save, jit_load
from tinygrad.helpers import unwrap
from tinygrad.nn.state import safe_load_metadata
from tinygrad.uop.ops import Ops, UPat, PatternMatcher, KernelInfo, graph_rewrite

# the debug info of the kernels is slow to load
pm_strip_debug = PatternMatcher([
  (UPat(Ops.CALL, name="c"), lambda c: c.replace(arg=replace(c.arg, hcq=replace(c.arg.hcq, kernels=()))) if c.arg.hcq else None),
  (UPat(Ops.SINK, name="s"), lambda s: s.replace(arg=replace(s.arg, estimates=None)) if isinstance(s.arg, KernelInfo) else None),
])

class LLMRunner:
  def __init__(self, jits:dict[int, _TinyJit], weights:dict[str, Tensor], max_context:int, sw:int=0, ring:int=0, recurrent:bool=False):
    assert 1 in jits, "jits must include decode bucket 1"
    self.jits, self.weights, self.max_context = jits, weights, max_context
    self.sw, self.ring, self.recurrent = sw, ring, recurrent
    self._buckets = sorted(cs for cs in jits if cs > 1)
    self._cached_tokens: list[int] = []
    self._ring_hwm = 0

  def save(self, fn:str, caches:list[Tensor]):
    for jit in self.jits.values(): jit.captured = graph_rewrite(unwrap(jit.captured), pm_strip_debug, walk=True, enter_calls=True)
    zeros = [((b:=t.uop.storage_base).shape, b.dtype.name, b.device) for t in caches]
    args = repr((self.max_context, self.sw, self.ring, self.recurrent, zeros))
    jit_save({str(cs):jit for cs, jit in self.jits.items()}, fn, {"args":args}, refs=[self.weights, caches])

  @staticmethod
  def load(fn:str, weights:dict[str, Tensor]) -> LLMRunner:
    *args, zeros = eval(safe_load_metadata(fn)[2]["__metadata__"]["args"])
    caches = [Tensor.zeros(shape, dtype=dtype, device=device) for shape, dtype, device in zeros]
    return LLMRunner({int(cs):jit for cs, jit in jit_load(fn, refs=[weights, caches]).items()}, weights, *args)

  def warmup(self, prefill:int=1):
    for cs in (1, *self._buckets):
      for i in range(2):
        next(self.generate([i] * min(cs, self.max_context - 1), chunk_size=cs))
        self._cached_tokens.clear()
      if prefill != 1 and cs >= prefill: break

  def get_start_pos(self, tokens:list[int]) -> int:
    if self.recurrent:
      return len(self._cached_tokens) if self._cached_tokens and len(self._cached_tokens) < len(tokens) \
        and tokens[:len(self._cached_tokens)] == self._cached_tokens else 0
    prefix_len = sum(1 for _ in itertools.takewhile(lambda ab: ab[0] == ab[1], zip(tokens[:-1], self._cached_tokens)))
    hwm = max(self._ring_hwm, len(self._cached_tokens))
    return prefix_len if not self.ring or hwm <= self.ring or hwm - prefix_len <= self.ring - self.sw + 1 else 0

  def generate(self, tokens:list[int], chunk_size:int|None=None, temperature:float=0.0):
    max_cs = self._buckets[-1] if self._buckets else 1
    chunk_size = min(chunk_size, max_cs) if chunk_size is not None else max_cs
    v_start_pos = UOp.variable("start_pos", 0, self.max_context - 1)
    v_toks = {cs: UOp.variable("toks", 1, cs) for cs in self._buckets}
    temp = Tensor([temperature])
    start_pos = self.get_start_pos(tokens)
    self._cached_tokens = [] if self.recurrent else self._cached_tokens[:start_pos]
    if start_pos == 0: self._ring_hwm = 0
    out, prompt_len = None, len(tokens)
    while len(tokens) < self.max_context:
      n_toks = min(chunk_size, len(tokens) - start_pos)
      cs = next((c for c in self._buckets if c >= n_toks), max_cs) if n_toks > 1 else 1
      sp = v_start_pos.bind(start_pos)
      if start_pos < prompt_len:
        inp = Tensor([tokens[start_pos:start_pos+n_toks] + [0] * (cs - n_toks)], dtype="int32")
        if cs > 1: inp = inp[:, :v_toks[cs].bind(n_toks)]
      else: inp = unwrap(out)
      self._ring_hwm = max(self._ring_hwm, start_pos + n_toks)
      out = self.jits[cs](inp.contiguous(), temp, sp).realize()
      start_pos += n_toks
      if start_pos < len(tokens): continue
      tokens.append(tok := int(out.item()))
      self._cached_tokens = tokens[:-1]
      yield tok
