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

def check_supported(arch:str, device:str|tuple[str, ...]|None) -> None:
  if arch not in MODELS: raise NotImplementedError(f"slopkernels.models has no prefill/decode JIT builder for {arch!r}")
  tgt = ops.amd_target(device)
  if tgt is None or tgt[0] not in ((9,) if arch == "deepseek41" else (11, 12)):
    raise RuntimeError(f"slopkernels.models ({arch}) requires AMD GPU with SLOP enabled (got device={device!r}, target={tgt!r})")

def load_model(arch:str, kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None,
               ple_entry:tuple[Tensor, tuple[int, ...], int]|None=None) -> LLMRunner:
  check_supported(arch, weights["token_embd.weight"].device)
  return MODELS[arch](kv, weights, max_context=max_context, chunk_sizes=chunk_sizes, **({"ple_entry": ple_entry} if ple_entry is not None else {}))
