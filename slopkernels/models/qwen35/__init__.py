from __future__ import annotations
import functools
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.helpers import prod, unwrap
from tinygrad.llm import ops
from tinygrad.llm.runner import LLMRunner
from tinygrad.uop.ops import Ops
from slopkernels.models import kernels as K
from slopkernels.models.helpers import embed, make_lin, packed_weights, prefill_sizes, sample
from slopkernels.models.qwen35 import kernels as QK
from slopkernels.specs.ops import rmsnorm, rope_freqs
from slopkernels.specs.qwen35 import Qwen35Config

def build(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None) -> LLMRunner:
  c, dev = Qwen35Config.from_kv(kv, weights, max_context), weights["token_embd.weight"].device
  weights, small_ws = {k: v for k, v in weights.items() if not k.startswith("blk.") or int(k.split(".")[1]) < c.n_blk}, []
  for k, v in weights.items():
    if v.uop.op is Ops.CAST and (v.ndim <= 1 or k.endswith(("ssm_conv1d.weight", "ssm_alpha.weight", "ssm_beta.weight"))):
      weights[k] = v.half().contiguous() if k.endswith(("ssm_alpha.weight", "ssm_beta.weight")) else v.float().contiguous()
      small_ws.append(weights[k])
    elif k.endswith(("ssm_alpha.weight", "ssm_beta.weight")) and v.dtype != dtypes.half:
      weights[k] = v.half().contiguous()
      small_ws.append(weights[k])
  ndev, sharded = (len(dev), True) if isinstance(dev, tuple) else (1, False)
  dim = int(weights["token_embd.weight"].shape[-1])
  h_ffn = int(weights["blk.0.ffn_gate.weight"].shape[0])
  attn_i = next((i for i in range(c.n_blk) if not c.ssm_layers[i]), None)
  # may exceed c.n_kv_heads when from_gguf repeats K/V weights for shard > n_kv_heads
  n_kv = int(weights[f"blk.{attn_i}.attn_k.weight"].shape[0]) // c.head_dim if attn_i is not None else c.n_kv_heads
  h_loc, kv_loc, ffn_loc = c.n_heads // ndev, n_kv // ndev, h_ffn // ndev
  qd, vd = c.n_k_heads * c.head_k_dim, c.n_v_heads * c.head_v_dim
  conv_ch = 2 * qd + vd

  cs_list, flen, max_phys = prefill_sizes(
    c.max_context, chunk_sizes if chunk_sizes is not None else ((64, 256, 768) if c.max_context >= 1024 else None))

  packed = packed_weights(weights)
  _lin = make_lin(weights, packed)
  luts = {qt: Tensor(ops._iq_lut(qt, dev)) for qt in sorted({p[0] for p in packed.values()})}
  kvs = {i: Tensor.zeros(2, 1, n_kv, max_phys, c.head_dim, dtype=dtypes.half, device=dev, axis=2 if sharded else None)
         for i in range(c.n_blk) if not c.ssm_layers[i]}
  conv_states = {i: Tensor.zeros(1, c.conv_kernel - 1, conv_ch, device=dev) for i in range(c.n_blk) if c.ssm_layers[i]}
  rec_states = {i: Tensor.zeros(1, c.n_v_heads, c.head_v_dim, c.head_k_dim, device=dev) for i in range(c.n_blk) if c.ssm_layers[i]}
  frq_t = rope_freqs(c.rope_dim, flen, c.rope_theta, dev)
  Tensor.realize(*(caches:=[*kvs.values(), *conv_states.values(), *rec_states.values()]), *luts.values(), frq_t, *small_ws)

  def _alloc(shape:tuple[int, ...], dt=dtypes.float32, ax:int|None=None) -> UOp:
    return UOp.alloc(shape, dt, device=dev, axis=ax if sharded else None)

  def _dual_dec(k0:str, k1:str, h:Tensor, out_loc:int, do_swiglu:bool) -> tuple[Tensor, ...]|None:
    if (p0 := packed.get(k0)) is None or (p1 := packed.get(k1)) is None or h.dtype != dtypes.float32: return None
    if p0[4] != (0 if sharded else None) or p1[4] != p0[4]: return None
    rb0, rb1 = int(prod(int(d) for d in p0[1].uop.max_shard_shape)), int(prod(int(d) for d in p1[1].uop.max_shard_shape))
    kd = K.dual_quant_gemv(out_loc, dim, p0[0], rb0, p1[0], rb1, do_swiglu=do_swiglu, stream_w=True)
    outs = (_alloc((1, 1, out_loc), ax=2),) if do_swiglu else (_alloc((1, 1, out_loc), ax=2), _alloc((1, 1, out_loc), ax=2))
    return ops.run_uop(kd, outs, p0[1], p1[1], h, luts[p0[0]], luts[p1[0]])

  def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
    T, T_pad = tokens.shape[1], int(tokens.max_shape[1])
    symbolic = isinstance(T, UOp)
    h_dt = dtypes.half if T_pad >= 16 and T_pad % 16 == 0 else dtypes.float32
    t_in = (tokens.pad_to((1, T_pad)) if symbolic else tokens).to(dev)
    w_a0 = weights["blk.0.attn_norm.weight"]
    if (pe := packed.get("token_embd.weight")) is not None and pe[4] is None:
      k_emb = K.embd_norm(dim, T_pad, pe[0], int(pe[1].numel()), c.vocab_size, eps=c.norm_eps, w_dt=w_a0.dtype, h_dt=h_dt, norm_x=False)
      x, h = ops.run_uop(k_emb, (_alloc((1, T_pad, dim)), _alloc((1, T_pad, dim), h_dt)), pe[1], luts[pe[0]], t_in.contiguous(), w_a0, T)
    else:
      if pe is not None and pe[4] == 0:
        rb = int(prod(int(d) for d in pe[1].uop.max_shard_shape))
        v_loc = int(weights["token_embd.weight"].shape[0]) // ndev
        (xp,) = ops.run_uop(QK.embd_shard(dim, T_pad, pe[0], rb, v_loc, ndev, c.vocab_size),
                            (_alloc((1, T_pad, dim), ax=0),), pe[1], luts[pe[0]], t_in.contiguous(), T)
        x = xp.sum(0).reshape(1, T_pad, dim)
      else:
        x = embed(weights["token_embd.weight"], t_in).float().contiguous()
      k_n0 = QK.res_norm(dim, T_pad, eps=c.norm_eps, last_only=False, has_sub=False, sub_dt=dtypes.float32, w_dt=w_a0.dtype, h_dt=h_dt)
      (h,) = ops.run_uop(k_n0, (_alloc((1, T_pad, dim), h_dt),), x, w_a0, T)
    for i in range(c.n_blk):
      p, last = f"blk.{i}.", (i == c.n_blk - 1)
      if c.ssm_layers[i]:
        qkv, out_gate = _lin(p+"attn_qkv.weight", h, T), _lin(p+"attn_gate.weight", h, T)
        w_al, w_be, dt_b, ssm_a = weights[p+"ssm_alpha.weight"], weights[p+"ssm_beta.weight"], weights[p+"ssm_dt.bias"], weights[p+"ssm_a"]
        beta, alpha = ops.run_uop(QK.gdn_ab(c.n_v_heads, dim, T_pad, x_dt=h.dtype, wa_dt=w_al.dtype, wb_dt=w_be.dtype,
                                            dt_dt=dt_b.dtype, a_dt=ssm_a.dtype),
                                  (_alloc((1, c.n_v_heads, T_pad)), _alloc((1, c.n_v_heads, T_pad, 1))),
                                  h, w_al, w_be, dt_b, ssm_a, T)
        cs_t, cw = conv_states[i], weights[p+"ssm_conv1d.weight"]
        if c.head_k_dim == c.head_v_dim:
          k_cqk = QK.gdn_conv_qknorm(c.n_k_heads, c.n_v_heads, c.head_k_dim, c.conv_kernel, T_pad, qkv_dt=qkv.dtype, w_dt=cw.dtype)
          q, k, v, _ = ops.run_uop(k_cqk, (_alloc((1, c.n_k_heads, T_pad, c.head_k_dim)), _alloc((1, c.n_k_heads, T_pad, c.head_k_dim)),
                                           _alloc((1, c.n_v_heads, T_pad, c.head_v_dim)), cs_t), qkv, cw.flatten(1), start_pos, T)
          rec_in = rec_states[i]
        else:
          window = (Tensor(start_pos).eq(0).where(0, cs_t).cat(qkv[:, :T].cast(cs_t.dtype), dim=1)
                    .pad_to((1, c.conv_kernel - 1 + T_pad, conv_ch)).contiguous())
          conv_store = cs_t.uop.store(window[:, T:T + c.conv_kernel - 1].uop)
          cwf = cw.flatten(1)
          conv = functools.reduce(lambda a, b: a + b, (window[:, j:j + T_pad] * cwf[:, j] for j in range(c.conv_kernel))).silu()
          q, k, v = conv.split([qd, qd, vd], dim=-1)
          q, k = ((z.reshape(1, T_pad, c.n_k_heads, c.head_k_dim).rmsnorm(eps=1e-6 / c.head_k_dim) / c.head_k_dim**0.5).transpose(1, 2)
                  for z in (q, k))
          q, v = q * c.head_k_dim**-0.5, v.reshape(1, T_pad, c.n_v_heads, c.head_v_dim).transpose(1, 2)
          rec_in = Tensor(rec_states[i].uop.after(conv_store))
        core = unwrap(ops.gated_delta(q, k, v, beta, alpha, rec_in, start_pos, T))
        w_sn = weights[p+"ssm_norm.weight"]
        if c.head_v_dim % 32 == 0:
          (z,) = ops.run_uop(QK.gdn_norm_gate(c.n_v_heads, c.head_v_dim, T_pad, eps=c.norm_eps,
                                              gate_dt=out_gate.dtype, w_dt=w_sn.dtype, out_dt=h_dt),
                             (_alloc((1, T_pad, vd), h_dt),), core, out_gate, w_sn, T)
        else:
          z = (rmsnorm(core.transpose(1, 2), w_sn, c.norm_eps)
               * out_gate.reshape(1, T_pad, c.n_v_heads, c.head_v_dim).float().silu()).reshape(1, T_pad, vd).cast(h_dt).contiguous()
        sub = _lin(p+"ssm_out.weight", z, T)
      else:
        qg = _lin(p+"attn_q.weight", h, T)
        if T_pad == 1 and (kv := _dual_dec(p+"attn_k.weight", p+"attn_v.weight", h, kv_loc * c.head_dim, False)) is not None: k, v = kv
        else: k, v = _lin(p+"attn_k.weight", h, T), _lin(p+"attn_v.weight", h, T)
        w_q, w_k = weights[p+"attn_q_norm.weight"], weights[p+"attn_k_norm.weight"]
        k_qk = QK.qk_norm_rope_kv(h_loc, kv_loc, c.head_dim, c.rope_dim, T_pad, max_phys, flen, eps=c.norm_eps,
                                  qg_dt=qg.dtype, k_dt=k.dtype, v_dt=v.dtype, wq_dt=w_q.dtype, wk_dt=w_k.dtype)
        q_f16, assigned_kv = ops.run_uop(k_qk, (_alloc((1, h_loc, T_pad, c.head_dim), dtypes.half, ax=1), kvs[i]),
                                         qg, k, v, w_q, w_k, frq_t, start_pos, T)
        attn = unwrap(ops.flash_attn(q_f16, assigned_kv.transpose(0, 1), (start_pos,), sw=0, causal=True, ring=0, q_len=T))
        (ag,) = ops.run_uop(K.attn_gate(h_loc, c.head_dim, T_pad, attn_dt=attn.dtype, gate_dt=qg.dtype, out_dt=h_dt, interleaved_qg=True),
                            (_alloc((1, T_pad, h_loc * c.head_dim), h_dt, ax=2),), attn, qg, T)
        sub = _lin(p+"attn_output.weight", ag, T)
      w_pa = weights[p+"post_attention_norm.weight"]
      k_rn1 = QK.res_norm(dim, T_pad, eps=c.norm_eps, last_only=False, has_sub=True, sub_dt=sub.dtype, w_dt=w_pa.dtype, h_dt=h_dt)
      x, h = ops.run_uop(k_rn1, (_alloc((1, T_pad, dim)), _alloc((1, T_pad, dim), h_dt)), x, sub, w_pa, T)
      if T_pad == 1 and (sw_out := _dual_dec(p+"ffn_gate.weight", p+"ffn_up.weight", h, ffn_loc, True)) is not None: (act,) = sw_out
      else:
        fg, fu = _lin(p+"ffn_gate.weight", h, T), _lin(p+"ffn_up.weight", h, T)
        (act,) = ops.run_uop(K.swiglu(ffn_loc, T_pad, gate_dt=fg.dtype, up_dt=fu.dtype, out_dt=h_dt),
                             (_alloc((1, T_pad, ffn_loc), h_dt, ax=2),), fg, fu, T)
      ff = _lin(p+"ffn_down.weight", act, T)
      w_nx = weights["output_norm.weight" if last else f"blk.{i+1}.attn_norm.weight"]
      k_rn2 = QK.res_norm(dim, T_pad, eps=c.norm_eps, last_only=last, has_sub=True, sub_dt=ff.dtype, w_dt=w_nx.dtype,
                          h_dt=dtypes.float32 if last else h_dt)
      if last: (h,) = ops.run_uop(k_rn2, (_alloc((1, 1, dim)),), x, ff, w_nx, T)
      else: x, h = ops.run_uop(k_rn2, (_alloc((1, T_pad, dim)), _alloc((1, T_pad, dim), h_dt)), x, ff, w_nx, T)

    lg = _lin("output.weight", h)[:, 0]
    if isinstance(dev, tuple): lg = lg.to(dev[0])
    return sample(lg, temperature, c.vocab_size).to(tokens.device)

  return LLMRunner({cs: TinyJit(_step) for cs in (1, *cs_list)}, weights, c.max_context, recurrent=any(c.ssm_layers), caches=caches)
