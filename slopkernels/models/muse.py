from __future__ import annotations
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.helpers import round_up, unwrap
from tinygrad.llm import ops
from tinygrad.llm.gguf import find_packed
from slopkernels.models import JitRunner
from slopkernels.specs._ops import apply_rope, finalize_logits, linear, rmsnorm, rope_freqs
from slopkernels.specs.muse import MuseConfig

def _embed(w:Tensor, idx:Tensor) -> Tensor:
  if w.uop.axis is None: return w[idx]
  return (Tensor.arange(w.shape[0]) == idx.unsqueeze(-1)).unsqueeze(-1).where(w, 0).sum(-2, dtype=w.dtype)

def _kv_update(cache:Tensor, kv:Tensor, sp:int|UOp, ring:int=0) -> Tensor:
  p = sp % ring if ring else sp
  if not ring or kv.max_shape[3] == 1: return Tensor(cache.uop.after(cache[:, :, :, p:p + kv.shape[3]].uop.store(kv.cast(cache.dtype).uop)))
  in_range = ((Tensor.arange(ring) + Tensor(ring - p)) % ring < Tensor(kv.shape[3])).reshape(1, 1, 1, ring, 1)
  vp = kv.cast(cache.dtype).pad_to((*kv.shape[:3], ring, kv.shape[4]))
  rolled = vp.cat(vp, dim=3)[:, :, :, ring - p:2 * ring - p]
  return Tensor(cache.uop.after(cache.uop.store(in_range.where(rolled, cache).uop)))

def build_muse_jits(kv:dict, weights:dict[str, Tensor], max_context:int|None=None,
                    chunk_sizes:tuple[int, ...]|None=None) -> JitRunner:
  c, dev = MuseConfig.from_kv(kv, weights, max_context), weights["token_embd.weight"].device
  # may exceed c.n_kv_heads when from_gguf repeats K/V weights for shard > n_kv_heads
  n_kv = int(weights["blk.0.attn_k.weight"].shape[0]) // c.head_dim

  default_cs: tuple[int, ...] = ((64, 256) if c.max_context >= 512 else (32,) if c.max_context >= 32 else ())
  cs_list = tuple(sorted(set(chunk_sizes if chunk_sizes is not None else default_cs)))
  assert all(cs >= 32 and cs % 32 == 0 and cs <= c.max_context for cs in cs_list), f"invalid prefill chunk_sizes={cs_list}"
  flen, max_phys = c.max_context + max(cs_list, default=1) - 1, round_up(c.max_context, 64)
  ring_n = round_up(max(c.sw * 2, c.sw + max(cs_list, default=1)), 64) if c.sw > 0 else max_phys
  ring = ring_n if any(c.swa_layers) and ring_n < c.max_context else 0

  packed = {k: (fp[0], fp[1], int(w.shape[1]), int(w.shape[0]), w.uop.axis)
            for k, w in weights.items() if k != "token_embd.weight" and w.ndim == 2 and (fp := find_packed(w, int(w.shape[-1]))) is not None}

  kvs = [Tensor.zeros(2, 1, n_kv, ring if ring and c.swa_layers[i] else max_phys, c.head_dim,
                      dtype=dtypes.half, device=None if isinstance(dev, tuple) else dev) for i in range(c.n_blk)]
  if isinstance(dev, tuple): kvs = [kv.shard(dev, 2) for kv in kvs]
  frq_t = rope_freqs(c.head_dim, flen, c.rope_theta, dev)
  Tensor.realize(*kvs, frq_t)

  def _lin(key:str, x:Tensor) -> Tensor:
    if (p := packed.get(key)) is not None:
      if (o := ops.linear_quant(p[1], x, p[0], in_features=p[2], out_features=p[3], shard_axis=p[4])) is not None: return o
    return linear(x, weights[key])

  def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
    T = tokens.shape[1]
    x = rmsnorm(_embed(weights["token_embd.weight"], tokens.to(dev)), None, c.norm_eps)
    for i in range(c.n_blk):
      p, is_swa = f"blk.{i}.", c.swa_layers[i]
      ring_i, sw_i = (ring if is_swa else 0), (c.sw if is_swa else 0)
      h = rmsnorm(x, weights[p+"attn_norm.weight"], c.norm_eps)
      q = _lin(p+"attn_q.weight", h).reshape(1, T, c.n_heads, c.head_dim).transpose(1, 2)
      k = _lin(p+"attn_k.weight", h).reshape(1, T, n_kv, c.head_dim).transpose(1, 2)
      v = _lin(p+"attn_v.weight", h).reshape(1, T, n_kv, c.head_dim).transpose(1, 2)
      gate = _lin(p+"attn_gate.weight", h)
      q, k = rmsnorm(q, weights[p+"attn_q_norm.weight"], c.norm_eps), rmsnorm(k, weights[p+"attn_k_norm.weight"], c.norm_eps)
      if c.rope_layers[i]:
        frq = frq_t[start_pos:start_pos + T]
        q, k = apply_rope(q, frq, interleaved=True), apply_rope(k, frq, interleaved=True)
      assigned_kv = _kv_update(kvs[i].transpose(0, 1), Tensor.stack(k, v, dim=1), start_pos, ring_i)
      attn = unwrap(ops.flash_attn(q, assigned_kv, (start_pos,), sw=sw_i, causal=True, ring=ring_i)).transpose(1, 2).reshape(1, T, -1)
      x = x + rmsnorm(_lin(p+"attn_output.weight", attn * gate.sigmoid()), weights[p+"post_attention_norm.weight"], c.post_norm_eps)
      h = rmsnorm(x, weights[p+"ffn_norm.weight"], c.norm_eps)
      ff = _lin(p+"ffn_down.weight", _lin(p+"ffn_gate.weight", h).silu() * _lin(p+"ffn_up.weight", h))
      x = x + rmsnorm(ff, weights[p+"post_ffw_norm.weight"], c.post_norm_eps)

    lg = _lin("output.weight", rmsnorm(x[:, -1:], weights["output_norm.weight"], c.norm_eps))[:, 0].to(tokens.device)
    logits = finalize_logits(lg, c.vocab_size, c.logit_scale, c.logit_softcap) / temperature.float().maximum(1e-12)
    gumbel = logits - Tensor.rand_like(logits).maximum(1e-12).log().neg().log()
    return (ret if (ret := ops.argmax(gumbel, keepdim=True)) is not None else gumbel.argmax(-1, keepdim=True)).cast(dtypes.int32)

  return JitRunner({cs: TinyJit(_step) for cs in (1, *cs_list)}, weights, c.max_context, c.sw, ring)
