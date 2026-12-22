from __future__ import annotations
import itertools, random
from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.engine.jit import _TinyJit

class JitLLM:
  def __init__(self, jits:dict[str, _TinyJit], max_context:int, device:str|tuple[str, ...]|None=None,
               sliding_window:int=0, ring:int=0, has_recurrent:bool=False, param_bytes:int=0, param_count:int=0):
    assert "decode" in jits, "JitLLM requires a 'decode' TinyJit"
    dev = Device.DEFAULT if device is None else device
    self.jits, self.max_context, self.dev, self.sw, self.ring = jits, max_context, dev, sliding_window, ring
    self.has_recurrent, self.param_bytes, self.param_count = has_recurrent, param_bytes, param_count
    self.d0, self._cached_tokens, self._ring_hwm = dev[0] if isinstance(dev, tuple) else dev, list[int](), 0
    self.chunk_sizes = sorted(int(k.removeprefix("prefill_")) for k in jits if k.startswith("prefill_"))
    self._v_sp, self._v_seed = UOp.variable("start_pos", 0, max(1, max_context - 1)), UOp.variable("seed", 0, 0x7ffffffe)
    self._v_nt = {cs: UOp.variable("n_toks", 1, cs) for cs in self.chunk_sizes}

  def reset(self) -> None:
    self._cached_tokens.clear()
    self._ring_hwm = 0

  def get_start_pos(self, tokens:list[int]) -> int:
    n = len(self._cached_tokens)
    if self.has_recurrent: return n if 0 < n < len(tokens) and tokens[:n] == self._cached_tokens else 0
    prefix_len = sum(1 for _ in itertools.takewhile(lambda ab: ab[0] == ab[1], zip(tokens[:-1], self._cached_tokens)))
    hwm = max(n, self._ring_hwm)
    if self.ring and self.sw > 0 and hwm > self.ring and hwm - prefix_len > self.ring - self.sw + 1: return 0
    return prefix_len

  def _pick_chunk(self, rem:int) -> int: return next((cs for cs in self.chunk_sizes if cs >= rem), self.chunk_sizes[-1] if self.chunk_sizes else 1)

  def _run(self, tok_t:Tensor, n:int, sp:int, temp_t:Tensor, seed:int, cs:int) -> Tensor:
    if cs == 1: return self.jits["decode"](tok_t, temp_t, self._v_sp.bind(sp), self._v_seed.bind(seed)).realize()
    return self.jits[f"prefill_{cs}"](tok_t, temp_t, self._v_sp.bind(sp), self._v_nt[cs].bind(n), self._v_seed.bind(seed)).realize()

  def warmup(self, prefill:int=1) -> None:
    buckets = [] if prefill <= 0 else ([cs for cs in self.chunk_sizes if cs <= self._pick_chunk(prefill)] if prefill > 1 else self.chunk_sizes)
    temp_t = Tensor([0.0], dtype=dtypes.float32, device=self.d0).contiguous().realize()
    for cs in [1, *buckets]:
      for i in range(max(0, 2 - self.jits["decode" if cs == 1 else f"prefill_{cs}"].cnt)):
        self._run(Tensor([[i] * cs], dtype=dtypes.int32, device=self.d0).contiguous().realize(), cs, 0, temp_t, 0, cs)
    self.reset()

  def generate(self, tokens:list[int], chunk_size:int|None=None, temperature:float=0.0):
    assert len(tokens) > 0, "tokens must be non-empty"
    if len(tokens) >= self.max_context: return
    sp, temp_t = self.get_start_pos(tokens), Tensor([temperature], dtype=dtypes.float32, device=self.d0).contiguous().realize()
    if sp == 0: self._ring_hwm = 0
    self._cached_tokens, out, prompt_len = self._cached_tokens[:sp], None, len(tokens)
    while len(tokens) < self.max_context:
      rem = len(tokens) - sp
      if rem > 1 and self.chunk_sizes and (chunk_size is None or chunk_size > 1):
        cs = self._pick_chunk(cap := min(rem, chunk_size) if chunk_size is not None else rem)
        n = min(cs, cap)
      else: cs, n = 1, 1
      tok_t = (Tensor([tokens[sp:sp + n] + [0] * (cs - n)], dtype=dtypes.int32, device=self.d0).contiguous()
               if sp < prompt_len or out is None or cs != 1 else out)
      out = self._run(tok_t, n, sp, temp_t, random.randrange(0x7ffffffe) if temperature > 0.0 else 0, cs)
      self._ring_hwm = max(self._ring_hwm, sp := sp + n)
      if sp < len(tokens): continue
      tokens.append(nxt := int(out.item()))
      self._cached_tokens = tokens[:-1]
      yield nxt
