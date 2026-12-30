from __future__ import annotations
from typing import Callable
from tinygrad import Tensor
from tinygrad.llm import ops
from tinygrad.llm.runner import LLMRunner
from slopkernels.models import deepseek41, inkling2, muse, qwen35, qwen35moe, qwen4

MODELS: dict[str, Callable[..., LLMRunner]] = {
  "deepseek41": deepseek41.build,
  "inkling2_loop": inkling2.build,
  "muse-glimmer": muse.build,
  "qwen35": qwen35.build,
  "qwen35moe": qwen35moe.build,
  "qwen4exp": qwen4.build,
}

def check_supported(arch:str, device:str|tuple[str, ...]|None, draft:bool=False) -> None:
  if arch not in MODELS: raise NotImplementedError(f"slopkernels.models has no prefill/decode JIT builder for {arch!r}")
  if draft and arch != "inkling2_loop": raise NotImplementedError(f"slopkernels.models ({arch}) does not support draft speculative decoding")
  tgt = ops.amd_target(device)
  if tgt is None or tgt[0] not in ((9,) if arch == "deepseek41" else (11, 12)):
    raise RuntimeError(f"slopkernels.models ({arch}) requires AMD GPU with SLOP enabled (got device={device!r}, target={tgt!r})")

def load_model(arch:str, kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None,
               ple_entry:tuple[Tensor, tuple[int, ...], int]|None=None, n_draft:int|None=None) -> LLMRunner:
  draft = "dflash.block_count" in kv
  check_supported(arch, weights["token_embd.weight"].device, draft=draft)
  extra = {k: v for k, v in (("ple_entry", ple_entry), ("n_draft", n_draft if draft else None)) if v is not None}
  return MODELS[arch](kv, weights, max_context=max_context, chunk_sizes=chunk_sizes, **extra)
