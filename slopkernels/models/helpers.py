from __future__ import annotations
from typing import Callable
from tinygrad import Tensor, UOp, dtypes
from tinygrad.helpers import round_up
from tinygrad.llm import ops
from tinygrad.llm.gguf import find_packed
from slopkernels.models import kernels as K
from slopkernels.specs.ops import finalize_logits

def prefill_sizes(max_context:int, chunk_sizes:tuple[int, ...]|None) -> tuple[tuple[int, ...], int, int]:
  default_cs: tuple[int, ...] = ((64, 256) if max_context >= 512 else (32,) if max_context >= 32 else ())
  cs_list = tuple(sorted(set(chunk_sizes if chunk_sizes is not None else default_cs)))
  assert all(cs >= 32 and cs % 32 == 0 and cs <= max_context for cs in cs_list), f"invalid prefill chunk_sizes={cs_list}"
  return cs_list, max_context + max(cs_list, default=1) - 1, round_up(max_context, 64)

def embed(w:Tensor, idx:Tensor) -> Tensor:
  if w.uop.axis is None: return w[idx]
  return (Tensor.arange(w.shape[0]) == idx.unsqueeze(-1)).unsqueeze(-1).where(w, 0).sum(-2, dtype=w.dtype)

def kv_update(cache:Tensor, kv:Tensor, sp:int|UOp, ring:int=0) -> Tensor:
  p = sp % ring if ring else sp
  if not ring or kv.max_shape[3] == 1: return Tensor(cache.uop.after(cache[:, :, :, p:p + kv.shape[3]].uop.store(kv.cast(cache.dtype).uop)))
  in_range = ((Tensor.arange(ring) + Tensor(ring - p)) % ring < Tensor(kv.shape[3])).reshape(1, 1, 1, ring, 1)
  vp = kv.cast(cache.dtype).pad_to((*kv.shape[:3], ring, kv.shape[4]))
  rolled = vp.cat(vp, dim=3)[:, :, :, ring - p:2 * ring - p]
  return Tensor(cache.uop.after(cache.uop.store(in_range.where(rolled, cache).uop)))

def packed_weights(weights:dict[str, Tensor]) -> dict[str, tuple[int, Tensor, int, int, int|None]]:
  return {k: (fp[0], fp[1], int(w.shape[1]), int(w.shape[0]), w.uop.axis)
          for k, w in weights.items() if w.ndim == 2 and (fp := find_packed(w, int(w.shape[-1]))) is not None}

def make_lin(weights:dict[str, Tensor], packed:dict[str, tuple[int, Tensor, int, int, int|None]]|None=None) -> Callable[..., Tensor]:
  packed = packed_weights(weights) if packed is None else packed
  def _lin(key:str, x:Tensor, valid_tokens:int|UOp|None=None, bias:Tensor|None=None) -> Tensor:
    if (p := packed.get(key)) is not None:
      if (o := ops.linear_quant(p[1], x, p[0], in_features=p[2], out_features=p[3],
                                shard_axis=p[4], bias=bias, valid_tokens=valid_tokens)) is not None:
        return o
    elif (o := ops.linear_dense(weights[key], x, bias=bias)) is not None: return o
    w = weights[key]
    if (w.dtype in (dtypes.half, dtypes.bfloat16) and x.dtype == dtypes.float32
        and isinstance(x.numel(), int) and int(x.numel()) // int(x.shape[-1]) >= 16):
      out = x.cast(w.dtype).matmul(w.transpose(), dtype=dtypes.float32)
      return out if bias is None else out + bias
    return x.linear(w.transpose(), bias)
  return _lin

def sample(lg:Tensor, temperature:Tensor, vocab_size:int, scale:float=1.0, softcap:float=0.0) -> Tensor:
  if (isinstance(lg.device, str) and (t := ops.amd_target(lg.device)) is not None and t[0] in (11, 12)
      and lg.dtype == dtypes.float32 and lg.ndim == 2 and int(lg.shape[0]) == 1):
    seed, cnt = Tensor._next_counter(lg.device, 1)
    k = K.logits_head(int(lg.shape[1]), vocab_size, scale=scale, softcap=softcap, chunks=128 if vocab_size >= 4096 else 32)
    return ops.run_uop(k, (UOp.alloc((1, 1), dtypes.int32, device=lg.device),),
                       lg.contiguous(), temperature.to(lg.device).float().reshape(1), seed, cnt)[0]
  logits, temp = finalize_logits(lg, vocab_size, scale, softcap), temperature.to(lg.device).float()
  scores = (temp > 0).where(logits / temp.maximum(1e-12) - Tensor.rand_like(logits).maximum(1e-12).log().neg().log(), logits)
  return (ret if (ret := ops.argmax(scores, keepdim=True)) is not None else scores.argmax(-1, keepdim=True)).cast(dtypes.int32)
