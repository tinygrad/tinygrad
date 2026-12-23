from __future__ import annotations
from typing import Callable
import itertools, random
from tinygrad import Device, Tensor, UOp, dtypes

MAX_SEED = 0x7ffffffe

class JitLLM:
  def __init__(self, steps:dict[int, Callable], max_context:int, device:str|tuple[str, ...]|None=None,
               sliding_window:int=0, ring:int=0, nbytes:int=0, nparams:int=0):
    assert 1 in steps, "JitLLM requires a chunk_size=1 decode step"
    self.steps, self.max_context = steps, max_context
    self.device = Device.DEFAULT if device is None else device
    self.sliding_window, self.ring, self.nbytes, self.nparams = sliding_window, ring, nbytes, nparams
    self._cached_tokens: list[int] = []
    self._max_pos = 0

  def warmup(self, prefill:int=1):
    for cs in sorted(self.steps):
      if prefill <= 0 and cs > 1: continue
      for i in range(1 if getattr(self.steps[cs], "captured", None) is not None else 2):
        next(self.generate([i] * min(cs, self.max_context - 1), chunk_size=cs))
        self._cached_tokens, self._max_pos = [], 0

  def get_start_pos(self, tokens:list[int]) -> int:
    prefix_len = sum(1 for _ in itertools.takewhile(lambda ab: ab[0] == ab[1], zip(tokens[:-1], self._cached_tokens)))
    return prefix_len if not self.ring or self._max_pos <= self.ring or self._max_pos - prefix_len <= self.ring - self.sliding_window + 1 else 0

  def generate(self, tokens:list[int], chunk_size:int|None=None, temperature:float=0.0):
    assert len(tokens) > 0, "tokens must be non-empty"
    if len(tokens) >= self.max_context: return
    dev = self.device[0] if isinstance(self.device, tuple) else self.device
    v_start_pos = UOp.variable("start_pos", 0, max(1, self.max_context-1))
    v_toks = {cs: UOp.variable("toks", 1, cs) for cs in self.steps}
    v_seed = UOp.variable("seed", 0, MAX_SEED)
    temp = Tensor([temperature], dtype=dtypes.float32, device=dev).contiguous().realize()
    start_pos = self.get_start_pos(tokens)
    if start_pos == 0: self._max_pos = 0
    out, prompt_len = None, len(tokens)
    prefills = sorted(cs for cs in self.steps if cs > 1)
    while len(tokens) < self.max_context:
      cap = min(len(tokens) - start_pos, chunk_size) if chunk_size is not None else len(tokens) - start_pos
      cs = next((c for c in prefills if c >= cap), prefills[-1]) if cap > 1 and prefills else 1
      n_toks = min(cs, cap)
      sp, nt = v_start_pos.bind(start_pos), v_toks[cs].bind(n_toks)
      if start_pos < prompt_len: inp = Tensor([tokens[start_pos:start_pos+n_toks] + [0] * (cs - n_toks)], dtype="int32", device=dev).contiguous()
      else: inp = Tensor([[tokens[-1]]], dtype="int32", device=dev).contiguous() if out is None else out
      seed = v_seed.bind(random.randrange(MAX_SEED) if temperature > 0.0 else 0)
      out = self.steps[cs](inp, temp, sp, nt, seed).realize()
      start_pos += n_toks
      self._max_pos = max(self._max_pos, start_pos)
      if start_pos < len(tokens): continue
      tok = int(out.item())
      tokens.append(tok)
      self._cached_tokens = tokens[:-1]
      yield tok
