from __future__ import annotations
import pathlib
from typing import Callable
from tinygrad.llm.gguf import gguf_parse
from tinygrad.llm.runner import JitLLM
from slopkernels.models.muse import load_muse_jits

MODELS: dict[str, Callable[..., tuple[JitLLM, dict]]] = {
  "muse-glimmer": load_muse_jits,
}

def load_model(gguf:str|pathlib.Path, max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None, shard:int=1) -> tuple[JitLLM, dict]:
  kv, _ = gguf_parse(gguf)
  arch = kv["general.architecture"]
  if arch not in MODELS: raise NotImplementedError(f"slopkernels.models has no prefill/decode JIT builder for {arch!r}")
  return MODELS[arch](gguf, max_context=max_context, chunk_sizes=chunk_sizes, shard=shard)
