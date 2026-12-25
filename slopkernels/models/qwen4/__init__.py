from __future__ import annotations
import functools, math
from typing import Callable
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.helpers import round_up, unwrap
from tinygrad.llm import ops
from tinygrad.llm.gguf import GGUFPackedTable, find_packed
from tinygrad.llm.runner import LLMRunner
from tinygrad.uop.ops import Ops, ssimplify
from slopkernels.models.helpers import embed, kv_update, make_lin, packed_weights, prefill_sizes, sample
from slopkernels.specs.ops import apply_rope, rmsnorm, rope_freqs
from slopkernels.specs.qwen4 import Qwen4Config, ple_hash_ids

def _topk_idx(x:Tensor, k:int) -> Tensor:
  return idx if (idx := ops.topk_indices(x, k)) is not None else x.topk(k)[1].cast(dtypes.int32)

def build(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None,
          ple_entry:tuple[Tensor, tuple[int, ...], int]|None=None) -> LLMRunner:
  c, dev = Qwen4Config.from_kv(kv, weights, max_context), weights["token_embd.weight"].device
  weights = {k: v for k, v in weights.items() if not k.startswith("nextn.") and (not k.startswith("blk.") or int(k.split(".")[1]) < c.n_blk)}
  sharded = isinstance(dev, tuple)
  attn_i = next((i for i in range(c.n_blk) if not c.ssm_layers[i]), None)
  # may exceed c.n_kv_heads when from_gguf repeats K/V weights for shard > n_kv_heads
  n_kv = int(weights[f"blk.{attn_i}.attn_k.weight"].shape[0]) // c.head_dim if attn_i is not None else c.n_kv_heads
  qd, vd = c.n_k_heads * c.head_k_dim, c.n_v_heads * c.head_v_dim
  conv_ch, C_hc, R_hc, D = 2 * qd + vd, c.hc_count, c.hc_low_rank, c.dim
  use_idx, kp_i, K_pools = c.max_context > c.indexer_top_k, c.indexer_kpool, c.indexer_top_k // c.indexer_kpool

  cs_list, flen, max_phys = prefill_sizes(c.max_context, chunk_sizes)
  max_cs = max(cs_list, default=1)
  N_kg = round_up(c.max_context, kp_i)
  N_pools = N_kg // kp_i

  packed = packed_weights(weights)
  moe_packed = {k: fp for k, w in weights.items() if w.ndim == 3 and (fp := find_packed(w, int(w.shape[-1]))) is not None}
  for k, w in weights.items():
    if (k not in packed and w.ndim == 2 and w.uop.axis is None and w.uop.op is Ops.CAST
        and w.uop.src[0].dtype in (dtypes.bfloat16, dtypes.float32) and w.uop.src[0].contiguous_view() is not None):
      weights[k] = Tensor(w.uop.src[0])
  _lin = make_lin(weights, packed)

  kvs = {i: Tensor.zeros(2, 1, n_kv, max_phys, c.head_dim, dtype=dtypes.half, device=dev, axis=2 if sharded else None)
         for i in range(c.n_blk) if not c.ssm_layers[i]}
  conv_states = {i: Tensor.zeros(1, c.conv_kernel - 1, conv_ch, device=dev) for i in range(c.n_blk) if c.ssm_layers[i]}
  rec_states = {i: Tensor.zeros(1, c.n_v_heads, c.head_v_dim, c.head_k_dim, device=dev) for i in range(c.n_blk) if c.ssm_layers[i]}
  kgs = {i: Tensor.zeros(1, N_kg, c.indexer_head_dim, dtype=dtypes.half, device=dev) for i in range(c.n_blk) if not c.ssm_layers[i] and use_idx}

  ple_tables: dict[int, GGUFPackedTable] = {}
  if ple_entry is not None and c.ple_layers:
    h_per = len(c.ple_vocab_sizes) // len(c.ple_layers)
    for i in c.ple_layers:
      pt = GGUFPackedTable(ple_entry)
      pt.rows = Tensor.zeros(c.max_context + max_cs, h_per, pt.row_bytes, dtype=dtypes.uint8, device="CPU")
      ple_tables[i] = pt
  ple_dil = len(c.ple_multipliers) // len(c.ple_layers) if c.ple_layers else 1
  ple_hist = (c.ple_conv_kernel - 1) * ple_dil
  ple_states = {i: Tensor.zeros(1, ple_hist, C_hc * D, device=dev) for i in ple_tables}
  frq_t = rope_freqs(c.rope_dim, max(flen, N_kg), c.rope_theta, dev)
  # PLE row buffers must be the last len(ple_layers) entries of caches to match cli.py --export / --jit reload
  caches: list[Tensor] = [*kvs.values(), *conv_states.values(), *rec_states.values(), *kgs.values(), *ple_states.values(),
                          *(pt.rows for pt in ple_tables.values())]
  Tensor.realize(*caches, frq_t)

  def _grouped_rmsnorm(x:Tensor, w:Tensor) -> Tensor:
    return rmsnorm(x, None, c.norm_eps) * w.float().reshape(C_hc, D)

  def _hc_mix(x:Tensor, norm_k:str, di_k:str, up_k:str, T:int|UOp) -> tuple[Tensor, Tensor]:
    xn = _grouped_rmsnorm(x, weights[norm_k]).flatten(2)
    down, inject = (_lin(di_k, xn, T) / C_hc).split([R_hc, C_hc], dim=-1)
    return (_lin(up_k, down.silu(), T).sigmoid() * xn).reshape(x.shape).mean(2), inject

  def _moe(key:str, sel:Tensor, x:Tensor) -> Tensor:
    w = weights[key]
    if (mp := moe_packed.get(key)) is not None and (o := ops.expert_moe(mp[1], w, sel, x, mp[0])) is not None: return o
    return (x.unsqueeze(-2) @ w[sel].transpose(-1, -2)).contiguous().squeeze(-2)

  def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
    T, T_pad = tokens.shape[1], int(tokens.max_shape[1])
    symbolic, initial = isinstance(T, UOp), Tensor(start_pos).eq(0)
    t_in = (tokens.pad_to((1, T_pad)) if symbolic else tokens).to(dev)
    x = embed(weights["token_embd.weight"], t_in).float().unsqueeze(2).expand(1, T_pad, C_hc, D).contiguous()
    freqs = frq_t[start_pos:start_pos + T_pad]

    for i in range(c.n_blk):
      p = f"blk.{i}."
      if (pt := ple_tables.get(i)) is not None:
        emb = pt.read(start_pos, T_pad, dev).reshape(1, T_pad, -1).float()
        pk, pv = _lin(p+"ple_key.weight", emb, T).reshape(x.shape), _lin(p+"ple_value.weight", emb, T)
        kq = _grouped_rmsnorm(pk, weights[p+"ple_norm_key.weight"]) * _grouped_rmsnorm(x, weights[p+"ple_norm_query.weight"])
        s = kq.sum(-1, keepdim=True) * (D ** -0.5)
        gated = (pv.unsqueeze(2) * (s.sign() * s.abs().clamp(min_=1e-6).sqrt()).sigmoid()).contiguous()
        nc = _grouped_rmsnorm(gated, weights[p+"ple_norm_conv.weight"]).flatten(2)
        ps_t = ple_states[i]
        pwin = initial.where(0, ps_t).cat(nc[:, :T].cast(ps_t.dtype), dim=1).pad_to((1, ple_hist + T_pad, C_hc * D)).contiguous()
        p_store = ps_t.uop.store(pwin[:, T:T + ple_hist].uop)
        pcw = weights[p+"ple_conv1d.weight"]
        pconv = functools.reduce(lambda a, b: a + b,
                                 (pwin[:, j * ple_dil:j * ple_dil + T_pad] * pcw[..., j] for j in range(c.ple_conv_kernel))).silu()
        x = Tensor((x + gated + pconv.reshape(x.shape)).uop.after(p_store))

      h, inject_a = _hc_mix(x, p+"hc_attn_norm.weight", p+"hc_attn_down_inject.weight", p+"hc_attn_up.weight", T)
      if c.ssm_layers[i]:
        qkv, out_gate = _lin(p+"attn_qkv_gate.weight", h, T).split([conv_ch, vd], dim=-1)
        beta, alpha = _lin(p+"ssm_beta_alpha.weight", h, T).chunk(2, dim=-1)
        beta = beta.float().sigmoid().reshape(1, T_pad, c.n_v_heads)
        log_alpha = ((alpha.float() + weights[p+"ssm_dt.bias"]).softplus() * weights[p+"ssm_a"]).reshape(1, T_pad, c.n_v_heads, 1)
        if symbolic:
          beta = beta[:, :T].pad_to((1, T_pad, c.n_v_heads))
          log_alpha = log_alpha[:, :T].pad_to((1, T_pad, c.n_v_heads, 1))
        beta, alpha = beta.transpose(1, 2), log_alpha.transpose(1, 2).exp()
        cs_t, cwf = conv_states[i], weights[p+"ssm_conv1d.weight"].flatten(1)
        window = initial.where(0, cs_t).cat(qkv[:, :T].cast(cs_t.dtype), dim=1).pad_to((1, c.conv_kernel - 1 + T_pad, conv_ch)).contiguous()
        conv_store = cs_t.uop.store(window[:, T:T + c.conv_kernel - 1].uop)
        conv = functools.reduce(lambda a, b: a + b, (window[:, j:j + T_pad] * cwf[:, j] for j in range(c.conv_kernel))).silu()
        q, k, v = conv.split([qd, qd, vd], dim=-1)
        q, k = (((zr := z.reshape(1, T_pad, c.n_k_heads, c.head_k_dim)) * (zr.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).transpose(1, 2)
                for z in (q, k))
        q, v = q * (c.head_k_dim ** -0.5), v.reshape(1, T_pad, c.n_v_heads, c.head_v_dim).transpose(1, 2)
        core = unwrap(ops.gated_delta(q, k, v, beta, alpha, Tensor(rec_states[i].uop.after(conv_store)), start_pos, T)).transpose(1, 2)
        z = rmsnorm(core, weights[p+"ssm_norm.weight"], c.norm_eps) * out_gate.reshape(1, T_pad, c.n_v_heads, c.head_v_dim).float().sigmoid()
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
        if use_idx:
          ik = _lin(p+"indexer.k_proj.weight", h, T)
          iq = rmsnorm(_lin(p+"indexer.q_proj.weight", h, T).reshape(1, T_pad, c.indexer_n_heads, c.indexer_head_dim),
                       weights[p+"indexer.q_norm.weight"], c.norm_eps)
          iq = apply_rope(iq.transpose(1, 2), freqs, interleaved=False).transpose(1, 2)
          iq_t, ik_t = (iq[:, :T], ik[:, :T]) if symbolic else (iq, ik)
          kg_t = kgs[i]
          kg = Tensor(kg_t.uop.after(kg_t[:, start_pos:start_pos + T].uop.store(ik_t.cast(kg_t.dtype).uop))).float()
          k_p = rmsnorm(kg.reshape(1, N_pools, kp_i, c.indexer_head_dim).mean(2), weights[p+"indexer.k_norm.weight"], c.norm_eps)
          k_p = apply_rope(k_p.unsqueeze(1), frq_t[:N_kg:kp_i], interleaved=False).squeeze(1)
          scores = ((iq_t @ k_p.transpose(-1, -2).unsqueeze(1)).relu() * (c.indexer_head_dim ** -0.5)).sum(2).unsqueeze(1)
          S = ssimplify(start_pos + T)
          q_pos = (Tensor(start_pos) + Tensor.arange(T)).to(dev).reshape(1, 1, T, 1)
          k_pos = Tensor.arange(S).to(dev)
          scores = ((Tensor.arange(N_pools).to(dev) + 1) * kp_i <= q_pos + 1).where(scores, -math.inf)
          picked = (_topk_idx(scores, K_pools).unsqueeze(-1) == Tensor.arange(N_pools, dtype=dtypes.int32).to(dev)).any(-2)
          picked = picked.repeat_interleave(kp_i, dim=-1)[..., :S]
          mask = ((picked | (k_pos >= (q_pos + 1) // kp_i * kp_i)) & (k_pos <= q_pos)).where(0.0, -math.inf).cast(q.dtype)
          kv_s = assigned_kv[:, :, :, :S]
          attn = (q[:, :, :T] if symbolic else q).scaled_dot_product_attention(kv_s[0], kv_s[1], attn_mask=mask, enable_gqa=True)
          attn_2d = attn.transpose(1, 2).reshape(1, T, -1)
          if symbolic: attn_2d = attn_2d.pad_to((1, T_pad, c.n_heads * c.head_dim))
        else:
          attn = unwrap(ops.flash_attn(q.half(), assigned_kv.transpose(0, 1), (start_pos,), sw=0, causal=True, ring=0, q_len=T))
          attn_2d = attn.transpose(1, 2).reshape(1, T_pad, -1)
        sub = _lin(p+"attn_output.weight", attn_2d * gate.sigmoid(), T)
      x = x + sub.unsqueeze(2) * inject_a.sigmoid().unsqueeze(-1) * 2

      h, inject_f = _hc_mix(x, p+"hc_ffn_norm.weight", p+"hc_ffn_down_inject.weight", p+"hc_ffn_up.weight", T)
      r_logits = _lin(p+"ffn_gate_inp.weight", h, T).float()
      sel = _topk_idx(r_logits, c.num_experts_per_tok)
      probs = r_logits.gather(-1, sel).softmax(-1)
      sel_t, h_t, p_t = (sel[:, :T], h[:, :T], probs[:, :T]) if symbolic else (sel, h, probs)
      he = h_t.unsqueeze(2)
      ge, ue = _moe(p+"ffn_gate_exps.weight", sel_t, he), _moe(p+"ffn_up_exps.weight", sel_t, he)
      x_down = _moe(p+"ffn_down_exps.weight", sel_t, (ge.silu() * ue).contiguous())
      routed = (x_down * p_t.unsqueeze(-1)).sum(-2)
      if routed.ndim == h.ndim + 1: routed = routed.sum(0)
      if symbolic: routed = routed.pad_to((1, T_pad, D))
      shexp = _lin(p+"ffn_down_shexp.weight", _lin(p+"ffn_gate_shexp.weight", h, T).silu() * _lin(p+"ffn_up_shexp.weight", h, T), T)
      shexp = shexp * (h * weights[p+"ffn_gate_inp_shexp.weight"]).sum(-1, keepdim=True).sigmoid()
      x = x + (routed + shexp).unsqueeze(2) * inject_f.sigmoid().unsqueeze(-1) * 2

    x_last = x[:, T - 1:T] if symbolic else x[:, -1:]
    xn_out = _grouped_rmsnorm(x_last, weights["output_hc_norm.weight"]).flatten(2)
    down_out = _lin("output_hc_down.weight", xn_out) / C_hc
    h_out = (_lin("output_hc_up.weight", down_out.silu()).sigmoid() * xn_out).reshape(1, 1, C_hc, D).mean(2)
    lg = _lin("output.weight", h_out)[:, 0].float()
    if isinstance(dev, tuple): lg = lg.to(dev[0])
    return sample(lg, temperature, c.vocab_size).to(tokens.device)

  def _write_ple(pt:GGUFPackedTable, li:int, tokens:list[int], sp:int, n_toks:int, chunk_size:int):
    pt.write(sp, ple_hash_ids(tokens, sp, n_toks, c, li), c.max_context + chunk_size)

  ple_writes: list[Callable] = [functools.partial(_write_ple, pt, li) for li, pt in enumerate(ple_tables.values())]
  return LLMRunner({cs: TinyJit(_step) for cs in (1, *cs_list)}, weights, c.max_context, recurrent=True, caches=caches, ple_writes=ple_writes)
