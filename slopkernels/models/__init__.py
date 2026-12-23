from __future__ import annotations
import importlib, itertools
from typing import Callable
from tinygrad import Tensor, UOp
from tinygrad.llm import ops

class JitRunner:
  def __init__(self, jits:dict[int, Callable], weights:dict[str, Tensor], max_context:int, sw:int=0, ring:int=0):
    assert 1 in jits, "jits must include decode bucket 1"
    self.jits, self.weights, self.max_context, self.sw, self.ring = jits, weights, max_context, sw, ring
    self._buckets = sorted(cs for cs in jits if cs > 1)
    self._cached_tokens: list[int] = []

  def warmup(self, prefill:int=1):
    # prefill==1 (default / --serve --warmup) warms decode + all prefill buckets; <=0 decode only; >1 up to covering bucket
    lim = next((c for c in self._buckets if c >= prefill), self._buckets[-1]) if self._buckets else 1
    warm = [1, *([] if prefill <= 0 else self._buckets if prefill == 1 else [c for c in self._buckets if c <= lim])]
    for cs in warm:
      for i in range(2):
        next(self.generate([i] * min(cs, self.max_context - 1), chunk_size=cs))
        self._cached_tokens.clear()

  def get_start_pos(self, tokens:list[int]) -> int:
    prefix_len = sum(1 for _ in itertools.takewhile(lambda ab: ab[0] == ab[1], zip(tokens[:-1], self._cached_tokens)))
    cached_len = len(self._cached_tokens)
    return prefix_len if not self.ring or cached_len <= self.ring or cached_len - prefix_len <= self.ring - self.sw + 1 else 0

  def generate(self, tokens:list[int], chunk_size:int|None=None, temperature:float=0.0):
    max_cs = self._buckets[-1] if self._buckets else 1
    chunk_size = min(chunk_size, max_cs) if chunk_size is not None else max_cs
    v_start_pos = UOp.variable("start_pos", 0, self.max_context - 1)
    v_toks = {cs: UOp.variable("toks", 1, cs) for cs in (1, *self._buckets)}
    temp = Tensor([temperature])
    start_pos = self.get_start_pos(tokens)
    self._cached_tokens = self._cached_tokens[:start_pos]
    out, prompt_len = None, len(tokens)
    while len(tokens) < self.max_context:
      n_toks = min(chunk_size, len(tokens) - start_pos)
      cs = next((c for c in self._buckets if c >= n_toks), max_cs) if n_toks > 1 else 1
      sp, nt = v_start_pos.bind(start_pos), v_toks[cs].bind(n_toks)
      if start_pos < prompt_len: inp = Tensor([tokens[start_pos:start_pos+n_toks] + [0] * (cs - n_toks)], dtype="int32")[:, :nt]
      else: inp = Tensor([[tokens[-1]]], dtype="int32") if out is None else out
      out = self.jits[cs](inp.contiguous(), temp, sp).realize()
      start_pos += n_toks
      if start_pos < len(tokens): continue
      tokens.append(tok := int(out.item()))
      self._cached_tokens = tokens[:-1]
      yield tok

MODELS: dict[str, tuple[str, str]] = {"muse-glimmer": ("slopkernels.models.muse", "build_muse_jits")}

def check_supported(arch:str, device:str|tuple[str, ...]|None) -> None:
  if arch not in MODELS: raise NotImplementedError(f"slopkernels.models has no prefill/decode JIT builder for {arch!r}")
  tgt = ops.amd_target(device)
  if tgt is None or tgt[0] not in (11, 12):
    raise RuntimeError(f"slopkernels.models ({arch}) requires AMD RDNA3/4 with SLOP enabled (got device={device!r}, target={tgt!r})")

def load_model(arch:str, kv:dict, weights:dict[str, Tensor], max_context:int|None=None,
               chunk_sizes:tuple[int, ...]|None=None) -> JitRunner:
  check_supported(arch, weights["token_embd.weight"].device)
  mod, fn = MODELS[arch]
  return getattr(importlib.import_module(mod), fn)(kv, weights, max_context=max_context, chunk_sizes=chunk_sizes)
