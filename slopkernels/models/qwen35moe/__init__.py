from __future__ import annotations
import functools
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.helpers import unwrap
from tinygrad.llm import ops
from tinygrad.llm.gguf import find_packed
from tinygrad.llm.runner import LLMRunner
from tinygrad.uop.ops import Ops
from slopkernels.models.helpers import embed, kv_update, make_lin, packed_weights, prefill_sizes, sample
from slopkernels.specs.ops import apply_rope, rmsnorm, rope_freqs
from slopkernels.specs.qwen35moe import Qwen35MoEConfig

def _topk_idx(x:Tensor, k:int) -> Tensor:
  if (idx := ops.topk_indices(x, k)) is not None: return idx
  n = int(x.shape[-1])
  ar = Tensor.arange(n).to(x.device)
  vals = ar.reshape(1, 1, n).cast(x.dtype).expand(x.shape)
  cmp = (x.unsqueeze(-1) > x.unsqueeze(-2)) | ((x.unsqueeze(-1) == x.unsqueeze(-2)) & (ar.reshape(1, 1, n, 1) < ar.reshape(1, 1, 1, n)))
  return x.const_like(0).scatter(-1, cmp.sum(-1).cast(dtypes.int32), vals)[:, :, n - k:].cast(dtypes.int32)

def build(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None) -> LLMRunner:
  c, dev = Qwen35MoEConfig.from_kv(kv, weights, max_context), weights["token_embd.weight"].device
  weights = {k: v for k, v in weights.items() if not k.startswith("blk.") or int(k.split(".")[1]) < c.n_blk}
  sharded = isinstance(dev, tuple)
  dim = int(weights["token_embd.weight"].shape[-1])
  attn_i = next((i for i in range(c.n_blk) if not c.ssm_layers[i]), None)
  # may exceed c.n_kv_heads when from_gguf repeats K/V weights for shard > n_kv_heads
  n_kv = int(weights[f"blk.{attn_i}.attn_k.weight"].shape[0]) // c.head_dim if attn_i is not None else c.n_kv_heads
  qd, vd = c.n_k_heads * c.head_k_dim, c.n_v_heads * c.head_v_dim
  conv_ch = 2 * qd + vd

  cs_list, flen, max_phys = prefill_sizes(c.max_context, chunk_sizes)
  packed = packed_weights(weights)
  packed_exps = {k: fp for k, w in weights.items() if w.ndim == 3 and (fp := find_packed(w, int(w.shape[-1]))) is not None}
  small_ws: list[Tensor] = []
  for k, v in weights.items():
    if v.uop.op is Ops.CAST and (v.ndim <= 1 or k.endswith(("ssm_conv1d.weight", "ssm_alpha.weight", "ssm_beta.weight", "ffn_gate_inp.weight"))):
      weights[k] = v.contiguous() if v.ndim == 2 and not k.endswith("ssm_conv1d.weight") else v.float().contiguous()
      small_ws.append(weights[k])
  _lin = make_lin(weights, packed)

  kvs = {i: Tensor.zeros(2, 1, n_kv, max_phys, c.head_dim, dtype=dtypes.half, device=dev, axis=2 if sharded else None)
         for i in range(c.n_blk) if not c.ssm_layers[i]}
  conv_states = {i: Tensor.zeros(1, c.conv_kernel - 1, conv_ch, device=dev) for i in range(c.n_blk) if c.ssm_layers[i]}
  rec_states = {i: Tensor.zeros(1, c.n_v_heads, c.head_v_dim, c.head_k_dim, device=dev) for i in range(c.n_blk) if c.ssm_layers[i]}
  frq_t = rope_freqs(c.rope_dim, flen, c.rope_theta, dev)
  Tensor.realize(*(caches := [*kvs.values(), *conv_states.values(), *rec_states.values()]), frq_t, *small_ws)

  def _moe(key:str, sel:Tensor, x:Tensor) -> Tensor:
    w = weights[key]
    if (p := packed_exps.get(key)) is not None and (o := ops.expert_moe(p[1], w, sel, x, p[0])) is not None: return o
    return (x.unsqueeze(-2) @ w[sel].transpose(-1, -2)).contiguous().squeeze(-2)

  def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
    T, T_pad = tokens.shape[1], int(tokens.max_shape[1])
    symbolic = isinstance(T, UOp)
    t_in = (tokens.pad_to((1, T_pad)) if symbolic else tokens).to(dev)
    x = embed(weights["token_embd.weight"], t_in).float()
    freqs = frq_t[start_pos:start_pos + T_pad]
    for i in range(c.n_blk):
      p = f"blk.{i}."
      h = rmsnorm(x, weights[p+"attn_norm.weight"], c.norm_eps)
      if c.ssm_layers[i]:
        qkv, out_gate = _lin(p+"attn_qkv.weight", h, T), _lin(p+"attn_gate.weight", h, T)
        beta = _lin(p+"ssm_beta.weight", h, T).float().sigmoid().reshape(1, T_pad, c.n_v_heads)
        log_alpha = ((_lin(p+"ssm_alpha.weight", h, T).float() + weights[p+"ssm_dt.bias"]).softplus()
                     * weights[p+"ssm_a"]).reshape(1, T_pad, c.n_v_heads, 1)
        if symbolic:
          beta = beta[:, :T].pad_to((1, T_pad, c.n_v_heads))
          log_alpha = log_alpha[:, :T].pad_to((1, T_pad, c.n_v_heads, 1))
        beta, alpha = beta.transpose(1, 2), log_alpha.transpose(1, 2).exp()
        cs_t, cwf = conv_states[i], weights[p+"ssm_conv1d.weight"].flatten(1)
        window = (Tensor(start_pos).eq(0).where(0, cs_t).cat(qkv[:, :T].cast(cs_t.dtype), dim=1)
                  .pad_to((1, c.conv_kernel - 1 + T_pad, conv_ch)).contiguous())
        conv_store = cs_t.uop.store(window[:, T:T + c.conv_kernel - 1].uop)
        conv = functools.reduce(lambda a, b: a + b, (window[:, j:j + T_pad] * cwf[:, j] for j in range(c.conv_kernel))).silu()
        q, k, v = conv.split([qd, qd, vd], dim=-1)
        q, k = (((zr := z.reshape(1, T_pad, c.n_k_heads, c.head_k_dim)) * (zr.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).transpose(1, 2)
                for z in (q, k))
        q, v = q * (c.head_k_dim ** -0.5), v.reshape(1, T_pad, c.n_v_heads, c.head_v_dim).transpose(1, 2)
        core = unwrap(ops.gated_delta(q, k, v, beta, alpha, Tensor(rec_states[i].uop.after(conv_store)), start_pos, T)).transpose(1, 2)
        z = rmsnorm(core, weights[p+"ssm_norm.weight"], c.norm_eps) * out_gate.reshape(1, T_pad, c.n_v_heads, c.head_v_dim).float().silu()
        sub = _lin(p+"ssm_out.weight", z.reshape(1, T_pad, vd), T)
      else:
        qg = _lin(p+"attn_q.weight", h, T).reshape(1, T_pad, c.n_heads, 2, c.head_dim)
        q, gate = qg[:, :, :, 0, :].transpose(1, 2), qg[:, :, :, 1, :].reshape(1, T_pad, c.n_heads * c.head_dim)
        k = _lin(p+"attn_k.weight", h, T).reshape(1, T_pad, n_kv, c.head_dim).transpose(1, 2)
        v = _lin(p+"attn_v.weight", h, T).reshape(1, T_pad, n_kv, c.head_dim).transpose(1, 2)
        q, k = rmsnorm(q, weights[p+"attn_q_norm.weight"], c.norm_eps), rmsnorm(k, weights[p+"attn_k_norm.weight"], c.norm_eps)
        q, k = apply_rope(q, freqs, interleaved=False), apply_rope(k, freqs, interleaved=False)
        kv_in = Tensor.stack(k, v)[:, :, :, :T] if symbolic else Tensor.stack(k, v)
        assigned_kv = kv_update(kvs[i], kv_in, start_pos)
        attn = unwrap(ops.flash_attn(q.half(), assigned_kv.transpose(0, 1), (start_pos,), sw=0, causal=True, ring=0, q_len=T))
        sub = _lin(p+"attn_output.weight", attn.transpose(1, 2).reshape(1, T_pad, -1) * gate.sigmoid(), T)
      x = x + sub
      h = rmsnorm(x, weights[p+"post_attention_norm.weight"], c.norm_eps)
      router = _lin(p+"ffn_gate_inp.weight", h, T).float()
      if c.norm_topk_prob:
        sel = _topk_idx(router, c.num_experts_per_tok)
        probs = router.gather(-1, sel).softmax(-1) * c.routed_scaling_factor
      else:
        scores = router.softmax(-1)
        sel = _topk_idx(scores, c.num_experts_per_tok)
        probs = scores.gather(-1, sel) * c.routed_scaling_factor
      sel_t, h_t, p_t = (sel[:, :T], h[:, :T], probs[:, :T]) if symbolic else (sel, h, probs)
      he = h_t.unsqueeze(2)
      if c.expert_gate_up:
        eg, eu = _moe(p+"ffn_gate_up_exps.weight", sel_t, he).chunk(2, -1)
      else:
        eg, eu = _moe(p+"ffn_gate_exps.weight", sel_t, he), _moe(p+"ffn_up_exps.weight", sel_t, he)
      x_down = _moe(p+"ffn_down_exps.weight", sel_t, (eg.silu() * eu).contiguous())
      ff = (x_down * p_t.unsqueeze(-1)).sum(-2)
      if ff.ndim == h.ndim + 1: ff = ff.sum(0)
      if symbolic: ff = ff.pad_to((1, T_pad, dim))
      if c.shared_expert_dim > 0:
        shexp = _lin(p+"ffn_down_shexp.weight", _lin(p+"ffn_gate_shexp.weight", h, T).silu() * _lin(p+"ffn_up_shexp.weight", h, T), T)
        if c.shared_expert_gate:
          shexp = shexp * (h * weights[p+"ffn_gate_inp_shexp.weight"]).sum(-1, keepdim=True).sigmoid()
        ff = ff + shexp
      x = x + ff

    x_last = x[:, T - 1:T] if symbolic else x[:, -1:]
    lg = _lin("output.weight", rmsnorm(x_last, weights["output_norm.weight"], c.norm_eps))[:, 0]
    if isinstance(dev, tuple): lg = lg.to(dev[0])
    return sample(lg, temperature, c.vocab_size).to(tokens.device)

  return LLMRunner({cs: TinyJit(_step) for cs in (1, *cs_list)}, weights, c.max_context, recurrent=any(c.ssm_layers), caches=caches)
