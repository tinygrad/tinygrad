from __future__ import annotations
import itertools
from typing import Callable
from tinygrad import Tensor, UOp
from tinygrad.engine.jit import _TinyJit
from tinygrad.llm import ops
from tinygrad.nn.state import get_state_dict

# Gumbel-max trick: argmax(logits/temp - log(-log(uniform))) is equivalent to sampling from softmax(logits/temp)
def _gumbel(x:Tensor) -> Tensor: return x - Tensor.rand_like(x).maximum(1e-12).log().neg().log()

def _argmax(x:Tensor, keepdim:bool=False) -> Tensor:
  return ret if (ret := ops.argmax(x, keepdim=keepdim)) is not None else x.argmax(-1, keepdim=keepdim)

def _sample(logits:Tensor, temperature:Tensor, keepdim:bool=False) -> Tensor:
  return _argmax((temperature > 0).where(_gumbel(logits), logits), keepdim=keepdim)

def _verify_draft(logits:Tensor, draft_probs:Tensor, tokens:Tensor, temperature:Tensor) -> Tensor:
  target_probs, draft_tokens, greedy = (logits:=logits.contiguous()).softmax(-1), tokens[:, 1:], temperature <= 0
  target_p, draft_p = (probs.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1) for probs in (target_probs[:, :-1], draft_probs))
  residual = ((target_probs - draft_probs.pad((None, (0, 1), None))).relu() + target_probs * 1e-20).log()
  sampled = _argmax(greedy.where(logits, _gumbel(residual)))
  accepted = greedy.where(sampled[:, :-1] == draft_tokens, Tensor.rand_like(target_p) * draft_p < target_p)
  return accepted.where(draft_tokens, sampled[:, :-1]).cat(sampled[:, -1:], accepted.logical_not().cumsum(-1).eq(0).sum(-1, keepdim=True), dim=1)

class LLMRunner:
  def __init__(self, jits:dict[int, _TinyJit], weights:dict[str, Tensor], max_context:int, sw:int=0, ring:int=0, recurrent:bool=False,
               caches:list[Tensor]|None=None, ple_writes:list[Callable]|None=None, spec_jit:_TinyJit|None=None,
               n_draft:int=0, vocab_size:int=0, max_slots:int=0, max_batches:int=1,
               prefill_jits:dict|None=None, rollout_jits:dict|None=None, draft_jit:_TinyJit|None=None):
    assert 1 in jits or 1 in (rollout_jits or {}), "jits must include decode bucket 1"
    assert max_batches >= 1, "max_batches must be positive"
    self.jits, self.weights, self.max_context, self.max_slots = jits, weights, max_context, max_slots
    self.max_batches = min(max_batches, max_slots) if max_slots else 1
    self.prefill_jits, self.rollout_jits = (prefill_jits if prefill_jits is not None else getattr(self, 'prefill_jits', {}),
                                            rollout_jits if rollout_jits is not None else getattr(self, 'rollout_jits', {}))
    self.sw, self.ring, self.recurrent, self._caches = sw, ring, recurrent, [t.uop for t in caches or []]
    use_spec = spec_jit is not None and max_context > n_draft + 2
    self.ple_writes, self.vocab_size = ple_writes or [], vocab_size
    self.spec_jit, self.draft_jit, self.n_draft = (spec_jit, draft_jit, n_draft) if use_spec else (None, None, 0)
    self._buckets = sorted(cs for cs in jits if cs > 1) or sorted({key[1] if isinstance(key, tuple) else key for key in self.prefill_jits})
    self._cached_tokens: list[int] = []
    self._ring_hwm = 0

  @property
  def caches(self) -> list[UOp]:
    return self._caches + [t.uop for name, t in get_state_dict(self).items() if "cache_" in name or "_state" in name]

  def __call__(self, tokens:Tensor, start_pos:tuple[int|UOp, ...], temperature:Tensor,
               cache_slots:tuple[int, ...]|None=None, prefill:bool|None=None) -> Tensor:
    if cache_slots is None and self.max_slots: cache_slots = tuple(range(tokens.shape[0]))
    positions = tuple(p if isinstance(p, UOp) else UOp.variable(
      f"start_pos_{b}" if len(start_pos) > 1 else "start_pos", 0, self.max_context-1).bind(p) for b,p in enumerate(start_pos))
    if cache_slots is None or not len(cache_slots): return self.jits[tokens.max_shape[1]](tokens.contiguous(), temperature, *positions)
    assert self.max_slots > 0 and len(cache_slots) == tokens.shape[0], "expected one cache slot per batch row"
    assert len(set(cache_slots)) == len(cache_slots) and all(0 <= slot < self.max_slots for slot in cache_slots), "invalid cache slot"
    slots = tuple(UOp.variable(f"cache_slot_{b}", 0, self.max_slots-1).bind(slot) for b,slot in enumerate(cache_slots))
    if self.max_slots:
      prefill = (tokens.max_shape[1] != 1) if prefill is None else prefill
      jits = self.prefill_jits if prefill else self.rollout_jits
      key = (tokens.shape[0], tokens.max_shape[1]) if prefill else tokens.shape[0]
      return jits[key](tokens.contiguous(), temperature, *positions, *slots)
    return self.jits[tokens.max_shape[1]](tokens.contiguous(), temperature, *positions)

  def warmup_rollouts(self):
    for B in range(2, self.max_batches+1):
      tokens = Tensor.zeros((B, 1), dtype="int32")
      temperature = Tensor([[0.0]] * B)
      for _ in range(2): self(tokens, (0,) * B, temperature, cache_slots=tuple(range(B)), prefill=False).realize()

  def warmup(self, prefill:int=1):
    for cs in (1, *self._buckets):
      for i in range(2):
        list(zip(range(2 if cs == 1 and self.spec_jit is not None else 1), self.generate([i] * min(cs, self.max_context - 1), chunk_size=cs)))
        self._cached_tokens.clear()
      if prefill != 1 and cs >= prefill: break
    self.warmup_rollouts()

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
    temp = Tensor([float(temperature)])
    start_pos = self.get_start_pos(tokens)
    self._cached_tokens = [] if self.recurrent else self._cached_tokens[:start_pos]
    if start_pos == 0: self._ring_hwm = 0
    out, prompt_len = None, len(tokens)
    while len(tokens) < self.max_context:
      if self.spec_jit is not None and 0 < start_pos == len(tokens)-1 < self.max_context - self.n_draft - 1:
        anchor_v = UOp.variable("draft_anchor", 0, self.vocab_size - 1).bind(tokens[-1])
        pos_v = UOp.variable("draft_pos", 1, self.max_context - self.n_draft - 1).bind(start_pos)
        if self.draft_jit is not None:
          draft = self.draft_jit(anchor_v, pos_v, temp)
          if self.ple_writes:
            cand = list(map(int, draft.flatten().data()))
            for write in self.ple_writes: write(tokens[:-1] + cand, start_pos, len(cand), max_cs)
          res = self.spec_jit(draft, pos_v, temp)
        else: res = self.spec_jit(anchor_v, pos_v, temp)
        *outs, n = map(int, res.flatten().data())
        start_pos, out, step = start_pos + n + 1, None, outs[:n+1]
      else:
        n_toks = min(chunk_size, len(tokens) - start_pos)
        # without given caches the first call sizes them, so a single prompt token must use the prefill jit too
        prefill = n_toks > 1 or (start_pos < prompt_len and chunk_size > 1 and not self._caches)
        cs = next((c for c in self._buckets if c >= n_toks), max_cs) if prefill else 1
        for write in self.ple_writes: write(tokens, start_pos, n_toks, max_cs)
        if out is None or start_pos < prompt_len:
          inp = Tensor([tokens[start_pos:start_pos+n_toks] + [0] * (cs - n_toks)], dtype="int32")
          if cs > 1: inp = inp[:, :v_toks[cs].bind(n_toks)]
        else: inp = out
        self._ring_hwm = max(self._ring_hwm, start_pos + n_toks)
        out = self(inp, (v_start_pos.bind(start_pos),), temp).realize()
        start_pos += n_toks
        if start_pos < len(tokens): continue
        step = [int(out.item())]
      for i, tok in enumerate(step):
        tokens.append(tok)
        self._cached_tokens = tokens[:-1] if i == len(step) - 1 or self.draft_jit is None else []
        yield tok
