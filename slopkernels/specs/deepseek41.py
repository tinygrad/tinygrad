from __future__ import annotations
from dataclasses import dataclass
import itertools, math
from tinygrad import Tensor, dtypes
from tinygrad.helpers import ceildiv
from slopkernels.specs.ops import apply_rope, finalize_logits, linear, rmsnorm

@dataclass(frozen=True)
class DeepSeek41Config:
  n_blk: int
  dim: int
  hidden_dim: int
  shared_expert_dim: int
  num_experts: int
  num_experts_per_tok: int
  routed_scaling_factor: float
  norm_topk_prob: bool
  swiglu_limit: float|None
  n_heads: int
  n_kv_heads: int
  head_dim: int
  q_lora_rank: int
  o_groups: int
  o_lora_rank: int
  sliding_window: int
  rope_dim: int
  rope_theta: float
  compress_rope_theta: float
  yarn_factor: float
  yarn_orig_ctx: int
  yarn_beta_fast: float
  yarn_beta_slow: float
  compress_ratios: tuple[int, ...]
  kv_source_layers: tuple[int, ...]
  indexer_n_heads: int
  indexer_head_dim: int
  indexer_top_k: int
  indexer_layers: tuple[int, ...]
  cand_source_layer: int
  cand_top_k_blocks: int
  cand_block_size: int
  hc_count: int
  hc_sinkhorn_iters: int
  hc_eps: float
  norm_eps: float
  vocab_size: int
  max_context: int
  ple_layers: tuple[int, ...]
  ple_multipliers: tuple[int, ...]
  ple_vocab_sizes: tuple[int, ...]
  ple_pad: int
  ple_token_map: tuple[int, ...]
  ple_cut_at_pad: bool

  @staticmethod
  def from_kv(kv:dict, weights:dict[str, Tensor], max_context:int|None=None) -> DeepSeek41Config:
    a = "deepseek41"
    n_blk = kv[f"{a}.block_count"] - kv.get(f"{a}.nextn_predict_layers", 0)
    dim, n_heads = kv[f"{a}.embedding_length"], kv[f"{a}.attention.head_count"]
    head_dim = kv.get(f"{a}.attention.key_length", dim // n_heads)
    hidden_dim = kv[f"{a}.expert_feed_forward_length"]
    ctx = kv[f"{a}.context_length"]
    yarn = kv.get(f"{a}.rope.scaling.type") == "yarn"
    return DeepSeek41Config(
      n_blk=n_blk, dim=dim, hidden_dim=hidden_dim,
      shared_expert_dim=kv.get(f"{a}.expert_shared_feed_forward_length", kv.get(f"{a}.expert_shared_count", 0) * hidden_dim),
      num_experts=kv[f"{a}.expert_count"], num_experts_per_tok=kv[f"{a}.expert_used_count"],
      routed_scaling_factor=kv.get(f"{a}.expert_weights_scale", 1.0), norm_topk_prob=kv.get(f"{a}.expert_weights_norm", True),
      swiglu_limit=kv.get(f"{a}.swiglu_clamp_exp", [None])[0],
      n_heads=n_heads, n_kv_heads=kv[f"{a}.attention.head_count_kv"], head_dim=head_dim,
      q_lora_rank=kv[f"{a}.attention.q_lora_rank"],
      o_groups=kv[f"{a}.attention.output_group_count"], o_lora_rank=kv[f"{a}.attention.output_lora_rank"],
      sliding_window=kv[f"{a}.attention.sliding_window"],
      rope_dim=kv.get(f"{a}.rope.dimension_count", head_dim), rope_theta=kv.get(f"{a}.rope.freq_base", 10000.0),
      compress_rope_theta=kv.get(f"{a}.attention.compress_rope_freq_base", kv.get(f"{a}.rope.freq_base", 10000.0)),
      yarn_factor=kv[f"{a}.rope.scaling.factor"] if yarn else 1.0,
      yarn_orig_ctx=kv.get(f"{a}.rope.scaling.original_context_length", ctx),
      yarn_beta_fast=kv.get(f"{a}.rope.scaling.yarn_beta_fast", 32.0),
      yarn_beta_slow=kv.get(f"{a}.rope.scaling.yarn_beta_slow", 1.0),
      compress_ratios=tuple(kv[f"{a}.attention.compress_ratios"][:n_blk]),
      kv_source_layers=tuple(kv.get(f"{a}.attention.kv_source_layers", ())),
      indexer_n_heads=kv[f"{a}.attention.indexer.head_count"], indexer_head_dim=kv[f"{a}.attention.indexer.key_length"],
      indexer_top_k=kv[f"{a}.attention.indexer.top_k"],
      indexer_layers=tuple(i for i in range(n_blk) if f"blk.{i}.indexer.attn_q_b.weight" in weights),
      cand_source_layer=kv.get(f"{a}.attention.indexer.candidate_source_layer", -1),
      cand_top_k_blocks=kv.get(f"{a}.attention.indexer.candidate_top_k_blocks", 0),
      cand_block_size=kv.get(f"{a}.attention.indexer.candidate_block_size", 0),
      hc_count=kv[f"{a}.hyper_connection.count"], hc_sinkhorn_iters=kv.get(f"{a}.hyper_connection.sinkhorn_iterations", 20),
      hc_eps=kv.get(f"{a}.hyper_connection.epsilon", 1e-6), norm_eps=kv[f"{a}.attention.layer_norm_rms_epsilon"],
      vocab_size=len(kv.get("tokenizer.ggml.tokens", ())) or int(weights["token_embd.weight"].shape[0]),
      max_context=min(max_context, ctx) if max_context is not None else ctx,
      ple_layers=tuple(kv.get(f"{a}.ple.layers", ())),
      ple_multipliers=tuple(kv.get(f"{a}.ple.layer_multipliers", ())),
      ple_vocab_sizes=tuple(kv.get(f"{a}.ple.head_vocab_sizes", ())),
      ple_pad=kv.get(f"{a}.ple.eos_token_id", kv.get(f"{a}.engram.pad_token_id", 0)),
      ple_token_map=tuple(kv.get(f"{a}.engram.token_map", ())),
      ple_cut_at_pad=f"{a}.ple.eos_token_id" in kv,
    )

def yarn_rope_freqs(dim:int, end:int, theta:float, factor:float=1.0, orig_ctx:int=0,
                    beta_fast:float=32.0, beta_slow:float=1.0, device:str|tuple[str, ...]|None=None) -> Tensor:
  freqs = 1.0 / (theta ** (Tensor.arange(0, dim, 2) / dim))
  if factor > 1.0:
    d_half = dim // 2
    low = max(0, math.floor(d_half * math.log(orig_ctx / (beta_fast * 2 * math.pi)) / math.log(theta)))
    high = min(dim - 1, math.ceil(d_half * math.log(orig_ctx / (beta_slow * 2 * math.pi)) / math.log(theta)))
    interp = 1 - ((Tensor.arange(d_half).float() - low) / max(0.001, high - low)).clamp(0, 1)
    freqs = freqs * interp + (freqs / factor) * (1 - interp)
  freqs = Tensor.arange(end).unsqueeze(1) * freqs.unsqueeze(0)
  return freqs.cos().cat(freqs.sin(), dim=-1).clone(device)

def apply_rope_last(x:Tensor, freqs:Tensor) -> Tensor:
  n = int(freqs.shape[-1])
  if n < int(x.shape[-1]): return x[..., :-n].cat(apply_rope(x[..., -n:], freqs, interleaved=True), dim=-1)
  return apply_rope(x, freqs, interleaved=True)

def ple_hash_ids(tokens:list[int], start_pos:int, n_toks:int, c:DeepSeek41Config, layer_idx:int=0) -> list[list[int]]:
  n_l = len(c.ple_layers)
  m_per, h_per = len(c.ple_multipliers) // n_l, len(c.ple_vocab_sizes) // n_l
  mults = c.ple_multipliers[layer_idx * m_per:(layer_idx + 1) * m_per]
  vs = c.ple_vocab_sizes[layer_idx * h_per:(layer_idx + 1) * h_per]
  offsets = list(itertools.accumulate(vs, initial=sum(c.ple_vocab_sizes[:layer_idx * h_per])))
  n, ids, tmap = len(mults), [], c.ple_token_map
  for p in range(start_pos, start_pos + n_toks):
    ctx = [c.ple_pad if p < i or (c.ple_cut_at_pad and c.ple_pad in tokens[p - i:p]) else tokens[p - i] for i in range(n)]
    if tmap: ctx = [tmap[t] for t in ctx]
    hashes = list(itertools.accumulate((t * m for t, m in zip(ctx, mults)), lambda a, b: a ^ b))[1:]
    ids.append([hashes[j * (n - 1) // len(vs)] % v + o for j, (v, o) in enumerate(zip(vs, offsets))])
  return ids

def _hc_coeffs(xs:Tensor, fn_w:Tensor, base:Tensor, scale:Tensor, c:DeepSeek41Config) -> tuple[Tensor, Tensor, Tensor]:
  C = c.hc_count
  mix = linear(rmsnorm(xs.flatten(2), None, c.norm_eps), fn_w).float()
  b, s = base.float(), scale.float()
  own = (mix[..., :C] * s[0] + b[:C]).sigmoid() + c.hc_eps
  post = (mix[..., C:2 * C] * s[1] + b[C:2 * C]).sigmoid() * 2.0
  comb = (mix[..., 2 * C:] * s[2] + b[2 * C:]).reshape(*mix.shape[:-1], C, C).softmax(-1) + c.hc_eps
  for it in range(2 * c.hc_sinkhorn_iters - 1): comb = comb / (comb.sum(-1 if it % 2 else -2, keepdim=True) + c.hc_eps)
  return own, post, comb

def _sink_attn(q:Tensor, k:Tensor, v:Tensor, mask:Tensor, sink:Tensor) -> Tensor:
  if (g := int(q.shape[-3] // k.shape[-3])) > 1: k, v = k.repeat_interleave(g, dim=-3), v.repeat_interleave(g, dim=-3)
  qk = q.matmul(k.transpose(-2, -1), dtype=dtypes.float32) / math.sqrt(int(q.shape[-1])) + mask
  s = sink.float().reshape(1, -1, 1, 1)
  m = qk.max(-1, keepdim=True).maximum(s)
  w = (qk - m).exp()
  return (w / (w.sum(-1, keepdim=True) + (s - m).exp())) @ v

def _swiglu(gate:Tensor, up:Tensor, limit:float|None) -> Tensor:
  if limit is not None and limit > 0: gate, up = gate.clamp(max_=limit), up.clamp(-limit, limit)
  return gate * gate.sigmoid() * up

def deepseek41_spec(tokens:Tensor, w:dict[str, Tensor], c:DeepSeek41Config, ple_table:Tensor|None=None) -> Tensor:
  B, T = int(tokens.shape[0]), int(tokens.shape[1])
  dev = w["token_embd.weight"].device
  tok_list = [int(v) for v in tokens.flatten().numpy()] if ple_table is not None else []
  x = w["token_embd.weight"][tokens.to(dev)].float().unsqueeze(2).expand(B, T, c.hc_count, c.dim).contiguous()
  pre = Tensor([1.0, *([0.0] * (c.hc_count - 1))], device=dev)
  max_r = max(c.compress_ratios, default=1)
  flen = max(T, c.max_context) + 2 * max_r
  frq_swa = yarn_rope_freqs(c.rope_dim, flen, c.rope_theta, device=dev)
  frq_comp = yarn_rope_freqs(c.rope_dim, flen, c.compress_rope_theta, c.yarn_factor, c.yarn_orig_ctx, c.yarn_beta_fast, c.yarn_beta_slow, dev)
  q_pos = Tensor.arange(T).to(dev).reshape(1, 1, T, 1)
  k_pos = Tensor.arange(T).to(dev).reshape(1, 1, 1, T)
  win_mask = ((k_pos <= q_pos) & (k_pos > q_pos - c.sliding_window)).where(0.0, -math.inf)

  pools: Tensor|None = None
  index_k: Tensor|None = None
  idx_mask: Tensor|None = None
  cand: Tensor|None = None
  kv_sources = set(c.kv_source_layers)
  idx_set = set(c.indexer_layers)

  for i in range(c.n_blk):
    p, r = f"blk.{i}.", c.compress_ratios[i]
    if ple_table is not None and i in c.ple_layers:
      assert B == 1
      ids = ple_hash_ids(tok_list, 0, T, c, c.ple_layers.index(i))
      emb = ple_table[Tensor(ids, dtype=dtypes.int32).to(ple_table.device)].to(dev).reshape(1, T, -1).float()
      ek, ev = linear(emb, w[p + "engram_kv.weight"]).split([c.hc_count * c.dim, c.dim], dim=-1)
      ek = ek.reshape(1, T, c.hc_count, c.dim)
      kq = rmsnorm(ek, None, c.norm_eps) * w[p + "engram_gate.weight"].float() * rmsnorm(x, None, c.norm_eps)
      s = kq.sum(-1, keepdim=True) * (c.dim ** -0.5)
      x = x + ev.unsqueeze(2) * (s.sign() * s.abs().clamp(min_=1e-6).sqrt()).sigmoid()

    own, post, comb = _hc_coeffs(x, w[p + "hc_attn_fn.weight"], w[p + "hc_attn_base.weight"], w[p + "hc_attn_scale.weight"], c)
    h = rmsnorm((x * pre.unsqueeze(-1)).sum(2), w[p + "attn_norm.weight"], c.norm_eps)
    pre = own

    freqs = (frq_comp if r else frq_swa)[:T]
    if r and i in kv_sources:
      n_p = ceildiv(T, r)
      if r > 1:
        kv_c = linear(h, w[p + "attn_compressor_kv.weight"]).float()
        gt_c = linear(h, w[p + "attn_compressor_gate.weight"]).float()
        pad_t = n_p * r - T
        if pad_t:
          kv_c = kv_c.pad((None, (0, pad_t), None))
          gt_c = gt_c.pad((None, (0, pad_t), None))
        kv_g, gt_g = kv_c.reshape(B, n_p, r, c.head_dim), gt_c.reshape(B, n_p, r, c.head_dim)
        new_pools = rmsnorm((gt_g.softmax(2) * kv_g).sum(2), w[p + "attn_compressor_norm.weight"], c.norm_eps)
      else:
        new_pools = rmsnorm(linear(h, w[p + "attn_compressor_kv.weight"]).float(), w[p + "attn_compressor_norm.weight"], c.norm_eps)
      rot_p = frq_comp[::r][:n_p]
      pools = apply_rope_last(new_pools.unsqueeze(1), rot_p).squeeze(1)
      ik_raw = rmsnorm(linear(new_pools, w[p + "indexer.attn_k.weight"]).float(), w[p + "indexer.k_norm.weight"], c.norm_eps)
      index_k = apply_rope_last(ik_raw.unsqueeze(1), rot_p).squeeze(1)
      idx_mask, cand = None, None
    elif not r:
      idx_mask, cand = None, None

    q_a = rmsnorm(linear(h, w[p + "attn_q_a.weight"]).float(), w[p + "attn_q_a_norm.weight"], c.norm_eps)
    if i in idx_set and c.max_context > c.indexer_top_k * r:
      assert index_k is not None
      iq = linear(q_a, w[p + "indexer.attn_q_b.weight"]).float().reshape(B, T, c.indexer_n_heads, c.indexer_head_dim)
      iq = apply_rope_last(iq.transpose(1, 2), freqs).transpose(1, 2)
      sc = (iq @ index_k.transpose(-1, -2).unsqueeze(1)).relu()
      wp = (linear(h, w[p + "indexer.proj.weight"]).float() * ((c.indexer_n_heads * c.indexer_head_dim) ** -0.5)).unsqueeze(-1)
      scores = (sc * wp).sum(2).unsqueeze(1)
      n_p = int(index_k.shape[1])
      scores = ((Tensor.arange(n_p).to(dev) + 1) * r <= q_pos + 1).where(scores, -math.inf)
      if cand is not None: scores = cand.where(scores, -math.inf)
      k_sel = min(c.indexer_top_k, n_p)
      picked = scores.zeros_like(dtype=dtypes.bool).scatter(-1, scores.topk(k_sel)[1], True) & (scores > -math.inf)
      idx_mask = picked
      if i == c.cand_source_layer and c.cand_top_k_blocks > 0 and ceildiv(n_p, c.cand_block_size) > c.cand_top_k_blocks:
        bs, tkb = c.cand_block_size, c.cand_top_k_blocks
        blocks = scores.pad((0, -n_p % bs), value=-math.inf).reshape(B, 1, T, -1, bs).max(-1)
        nb = int(blocks.shape[-1])
        blocks = (Tensor.arange(nb).to(dev) == ((q_pos + 1) // r - 1) // bs).where(math.inf, blocks)
        cand = blocks.zeros_like(dtype=dtypes.bool).scatter(-1, blocks.topk(min(tkb, nb))[1], True).repeat_interleave(bs, dim=-1)[..., :n_p]

    q = apply_rope_last(linear(q_a, w[p + "attn_q_b.weight"]).float().reshape(B, T, c.n_heads, c.head_dim).transpose(1, 2), freqs)
    kw = apply_rope_last(rmsnorm(linear(h, w[p + "attn_kv.weight"]).float(), w[p + "attn_kv_a_norm.weight"], c.norm_eps).unsqueeze(1), freqs)
    k_all, mask = kw, win_mask.expand(B, 1, T, T)
    if r:
      assert pools is not None
      k_all = k_all.cat(pools.unsqueeze(1), dim=2)
      pm = idx_mask if idx_mask is not None else ((Tensor.arange(int(pools.shape[1])).to(dev) + 1) * r <= q_pos + 1)
      mask = mask.cat(pm.where(0.0, -math.inf).expand(B, 1, T, int(pools.shape[1])), dim=-1)
    cos, sin = freqs.chunk(2, dim=-1)
    o = apply_rope_last(_sink_attn(q, k_all, k_all, mask, w[p + "attn_sinks.weight"]), cos.cat(-sin, dim=-1)).transpose(1, 2)
    oa = (o.reshape(B, T, c.o_groups, -1).unsqueeze(-2) @
          w[p + "attn_output_a.weight"].float().reshape(c.o_groups, -1, c.n_heads * c.head_dim // c.o_groups).transpose(-1, -2)).squeeze(-2)
    sub = linear(oa.reshape(B, T, -1), w[p + "attn_output_b.weight"]).float()
    x = sub.unsqueeze(2) * post.unsqueeze(-1) + (comb.transpose(-1, -2) @ x)

    own, post, comb = _hc_coeffs(x, w[p + "hc_ffn_fn.weight"], w[p + "hc_ffn_base.weight"], w[p + "hc_ffn_scale.weight"], c)
    h = rmsnorm((x * pre.unsqueeze(-1)).sum(2), w[p + "ffn_norm.weight"], c.norm_eps)
    pre = own

    scores_e = linear(h, w[p + "ffn_gate_inp.weight"]).float().softplus().sqrt()
    route = scores_e + w[p + "exp_probs_b.bias"].float()
    _, sel = route.topk(c.num_experts_per_tok)
    probs = scores_e.gather(-1, sel)
    if c.norm_topk_prob: probs = probs / probs.sum(-1, keepdim=True)
    probs = probs * c.routed_scaling_factor
    he = h.unsqueeze(2).unsqueeze(-2)
    eg = (he @ w[p + "ffn_gate_exps.weight"][sel].float().transpose(-1, -2)).squeeze(-2)
    eu = (he @ w[p + "ffn_up_exps.weight"][sel].float().transpose(-1, -2)).squeeze(-2)
    x_down = (_swiglu(eg, eu, c.swiglu_limit).unsqueeze(-2) @ w[p + "ffn_down_exps.weight"][sel].float().transpose(-1, -2)).squeeze(-2)
    routed = (x_down * probs.unsqueeze(-1)).sum(-2)
    shexp = linear(_swiglu(linear(h, w[p + "ffn_gate_shexp.weight"]).float(), linear(h, w[p + "ffn_up_shexp.weight"]).float(), c.swiglu_limit),
                   w[p + "ffn_down_shexp.weight"]).float()
    x = (routed + shexp).unsqueeze(2) * post.unsqueeze(-1) + (comb.transpose(-1, -2) @ x)

  h_out = rmsnorm((x * pre.unsqueeze(-1)).sum(2), w["output_norm.weight"], c.norm_eps)
  return finalize_logits(linear(h_out, w["output.weight"]).float(), c.vocab_size)
