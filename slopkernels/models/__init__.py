from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
from tinygrad import Tensor
from tinygrad.llm import ops
from tinygrad.llm.runner import LLMRunner
from slopkernels.models import deepseek41, inkling2, muse, qwen35, qwen35moe, qwen4

@dataclass(frozen=True)
class ModelEntry:
  build: Callable[..., LLMRunner]
  targets: tuple[int, ...] = (11, 12)
  draft: bool = False

MODELS: dict[str, ModelEntry] = {
  "deepseek41": ModelEntry(deepseek41.build, targets=(9,)),
  "inkling2_loop": ModelEntry(inkling2.build, draft=True),
  "muse-glimmer": ModelEntry(muse.build, draft=True),
  "qwen35": ModelEntry(qwen35.build),
  "qwen35moe": ModelEntry(qwen35moe.build),
  "qwen4exp": ModelEntry(qwen4.build, draft=True),
}

def check_supported(arch:str, device:str|tuple[str, ...]|None, draft:bool=False) -> None:
  if (spec := MODELS.get(arch)) is None:
    raise NotImplementedError(f"slopkernels.models has no prefill/decode JIT builder for {arch!r}")
  if draft and not spec.draft:
    raise NotImplementedError(f"slopkernels.models ({arch}) does not support draft speculative decoding")
  if (tgt := ops.amd_target(device)) is None or tgt[0] not in spec.targets:
    raise RuntimeError(f"slopkernels.models ({arch}) requires AMD GPU with SLOP enabled (got device={device!r}, target={tgt!r})")

def load_model(arch:str, kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None,
               ple_entry:tuple[Tensor, tuple[int, ...], int]|None=None, n_draft:int|None=None) -> LLMRunner:
  draft = "dflash.block_count" in kv or bool(n_draft)
  check_supported(arch, weights["token_embd.weight"].device, draft=draft)
  if draft and "dflash.block_count" not in kv and not kv.get(f"{arch}.nextn_predict_layers"):
    raise ValueError(f"{arch} has no draft weights (pass --draft <FILE> for external drafters)")
  extra = {k: v for k, v in (("ple_entry", ple_entry), ("n_draft", n_draft if draft else None)) if v is not None}
  return MODELS[arch].build(kv, weights, max_context=max_context, chunk_sizes=chunk_sizes, **extra)
