from __future__ import annotations
import functools
from typing import Callable
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.helpers import prod, round_up, unwrap
from tinygrad.llm import ops
from tinygrad.llm.gguf import GGUFPackedTable, find_packed
from tinygrad.llm.runner import LLMRunner, _verify_draft
from tinygrad.uop.ops import Ops
from slopkernels.models import kernels as K
from slopkernels.models.helpers import embed, make_lin, packed_weights, prefill_sizes, sample
from slopkernels.models.qwen4 import kernels as QK
from slopkernels.specs.ops import finalize_logits, rmsnorm, rope_freqs
from slopkernels.specs.qwen4 import Qwen4Config, ple_hash_ids

def build(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None,
          ple_entry:tuple[Tensor, tuple[int, ...], int]|None=None, n_draft:int=0) -> LLMRunner:
  c, dev = Qwen4Config.from_kv(kv, weights, max_context), weights["token_embd.weight"].device
  arch = unwrap(ops.amd_target(dev))[0]
  ndev, sharded = (len(dev), True) if isinstance(dev, tuple) else (1, False)
  mtp_i = c.n_blk
  if "dflash.block_count" in kv: raise NotImplementedError("qwen4 does not support external dflash draft")
  if n_draft > 0 and (kv.get("qwen4exp.nextn_predict_layers", 0) <= 0 or f"blk.{mtp_i}.nextn.eh_proj.weight" not in weights):
    raise ValueError("qwen4 GGUF has no embedded MTP layer")
  has_mtp = n_draft > 0 and not sharded and c.max_context > n_draft + 2
  toks_kv = kv.get("tokenizer.ggml.tokens", ())
  stop_ids = tuple(sorted({int(x) for x in (kv.get("tokenizer.ggml.eos_token_id"), kv.get("tokenizer.ggml.eot_token_id"),
                                            kv.get("tokenizer.ggml.eom_token_id"),
                                            toks_kv.index("<|im_end|>") if "<|im_end|>" in toks_kv else None) if x is not None}))
  keep_blk = c.n_blk + (1 if has_mtp else 0)
  weights = {k: v for k, v in weights.items() if not k.startswith("nextn.") and (not k.startswith("blk.") or int(k.split(".")[1]) < keep_blk)}
  attn_i = next((i for i in range(c.n_blk) if not c.ssm_layers[i]), None)
  # may exceed c.n_kv_heads when from_gguf repeats K/V weights for shard > n_kv_heads
  n_kv = int(weights[f"blk.{attn_i}.attn_k.weight"].shape[0]) // c.head_dim if attn_i is not None else c.n_kv_heads
  h_loc, kv_loc = c.n_heads // ndev, n_kv // ndev
  qd, vd = c.n_k_heads * c.head_k_dim, c.n_v_heads * c.head_v_dim
  conv_ch, C_hc, R_hc, D = 2 * qd + vd, c.hc_count, c.hc_low_rank, c.dim
  num_experts = int(weights["blk.0.ffn_gate_inp.weight"].shape[0])
  shared_expert_dim = int(weights["blk.0.ffn_gate_shexp.weight"].shape[0])
  use_idx, kp_i, K_pools = c.max_context > c.indexer_top_k, c.indexer_kpool, c.indexer_top_k // c.indexer_kpool

  default_cs = (64, 256, 1024) if c.max_context >= 1024 else None
  cs_list, flen, max_phys = prefill_sizes(c.max_context, chunk_sizes if chunk_sizes is not None else default_cs)
  max_cs = max(cs_list, default=1)
  N_kg = round_up(c.max_context, kp_i)
  N_pools, f_len = N_kg // kp_i, max(flen, N_kg, c.max_context + (n_draft + 1 if has_mtp else 0))

  packed = packed_weights(weights)
  moe_packed = {k: fp for k, w in weights.items() if w.ndim == 3 and (fp := find_packed(w, int(w.shape[-1]))) is not None}
  for k, w in weights.items():
    if (k not in packed and w.ndim <= 2 and w.uop.axis is None and w.uop.op is Ops.CAST
        and w.uop.src[0].dtype in (dtypes.bfloat16, dtypes.float32) and w.uop.src[0].contiguous_view() is not None):
      weights[k] = Tensor(w.uop.src[0]).contiguous()
  _lin = make_lin(weights, packed)
  luts = {qt: Tensor(ops._iq_lut(qt, dev)) for qt in sorted({p[0] for p in packed.values()})}
  q8_up = {k: p for k, p in packed.items()
           if k.endswith(("hc_attn_up.weight", "hc_ffn_up.weight", "output_hc_up.weight", "hc_head_up.weight")) and p[0] == 8 and p[4] is None}

  attn_blks = [i for i in range(c.n_blk) if not c.ssm_layers[i]] + ([mtp_i] if has_mtp else [])
  kvs = {i: Tensor.zeros(2, 1, n_kv, max_phys, c.head_dim, dtype=dtypes.half, device=dev, axis=2 if sharded else None) for i in attn_blks}
  conv_states = {i: Tensor.zeros(1, c.conv_kernel - 1, conv_ch, device=dev) for i in range(c.n_blk) if c.ssm_layers[i]}
  rec_states = {i: Tensor.zeros(1, c.n_v_heads, c.head_v_dim, c.head_k_dim, device=dev) for i in range(c.n_blk) if c.ssm_layers[i]}
  kgs = {i: Tensor.zeros(1, N_kg, c.indexer_head_dim, dtype=dtypes.half, device=dev) for i in attn_blks if use_idx}
  kps = {i: Tensor.zeros(1, N_pools, c.indexer_head_dim, dtype=dtypes.half, device=dev) for i in attn_blks if use_idx}
  last_x: Tensor|None = Tensor.zeros(1, 1, C_hc, D, device=dev) if has_mtp else None
  draft_probs_buf: Tensor|None = Tensor.zeros(1, n_draft, c.vocab_size, device=dev) if has_mtp else None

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
  frq_t = rope_freqs(c.rope_dim, f_len, c.rope_theta, dev)
  # PLE row buffers must be the last len(ple_layers) entries of caches to match cli.py --export / --jit reload
  mtp_caches = [t for t in (last_x, draft_probs_buf) if t is not None]
  caches: list[Tensor] = [*kvs.values(), *conv_states.values(), *rec_states.values(), *kgs.values(), *kps.values(), *ple_states.values(),
                          *mtp_caches, *(pt.rows for pt in ple_tables.values())]
  Tensor.realize(*caches, *luts.values(), frq_t)

  def _alloc(shape:tuple[int, ...], dt=dtypes.float32, ax:int|None=None) -> UOp:
    return UOp.alloc(shape, dt, device=dev, axis=ax if sharded else None)

  def _grouped_rmsnorm(x:Tensor, w:Tensor) -> Tensor:
    return rmsnorm(x, None, c.norm_eps) * w.float().reshape(C_hc, D)

  def _embd(t_in:Tensor, T:int|UOp, T_pad:int) -> Tensor:
    if (pe := packed.get("token_embd.weight")) is not None and (pe[4] is None or pe[4] == 0):
      v_loc = pe[3] // (ndev if pe[4] == 0 else 1)
      rb = int(prod(int(d) for d in pe[1].uop.max_shard_shape))
      k_emb = QK.embd_shard(D, T_pad, pe[0], rb, v_loc, ndev if pe[4] == 0 else 1, c.vocab_size)
      (x0,) = ops.run_uop(k_emb, (_alloc((1, T_pad, D), ax=0 if pe[4] == 0 else None),), pe[1], luts[pe[0]], t_in.contiguous(), T)
      return x0.sum(0).reshape(1, T_pad, D) if pe[4] == 0 and sharded else x0
    return embed(weights["token_embd.weight"], t_in).float().contiguous()

  def _moe(key:str, sel:Tensor, x:Tensor) -> Tensor:
    w = weights[key]
    if (mp := moe_packed.get(key)) is not None and (o := ops.expert_moe(mp[1], w, sel, x, mp[0])) is not None: return o
    return (x.unsqueeze(-2) @ w[sel.clamp(0, int(w.shape[0]) - 1)].transpose(-1, -2)).contiguous().squeeze(-2)

  def _dual_dec(k0:str, k1:str, h:Tensor, out_loc:int, do_swiglu:bool) -> tuple[Tensor, ...]|None:
    if (p0 := packed.get(k0)) is None or (p1 := packed.get(k1)) is None or h.dtype != dtypes.float32: return None
    if p0[4] != p1[4] or p0[2] != D or p1[2] != D: return None
    rb0, rb1 = int(prod(int(d) for d in p0[1].uop.max_shard_shape)), int(prod(int(d) for d in p1[1].uop.max_shard_shape))
    ax = 2 if (sharded and p0[4] == 0) else None
    kd = K.dual_quant_gemv(out_loc, D, p0[0], rb0, p1[0], rb1, do_swiglu=do_swiglu, stream_w=True)
    outs = (_alloc((1, 1, out_loc), ax=ax),) if do_swiglu else (_alloc((1, 1, out_loc), ax=ax), _alloc((1, 1, out_loc), ax=ax))
    return ops.run_uop(kd, outs, p0[1], p1[1], h, luts[p0[0]], luts[p1[0]])

  def _hc_mix(xn:Tensor, di_k:str, up_k:str, T:int|UOp, T_pad:int, h_dt:DType) -> tuple[Tensor, Tensor]:
    # Split (R+C)x(C*D) down_inject in prefill (T_pad >= 16) via zero-copy slices so the R rows hit WMMA GEMM.
    if (T_pad >= 16 and T_pad % 16 == 0 and (pd := packed.get(di_k)) is not None and pd[4] is None
        and pd[3] == R_hc + C_hc and R_hc % 16 == 0 and pd[3] % 16 != 0 and int(pd[1].numel()) % pd[3] == 0):
      rb = int(pd[1].numel()) // pd[3]
      down_in = unwrap(ops.linear_quant(pd[1][:R_hc * rb].contiguous(), xn, pd[0], in_features=pd[2], out_features=R_hc, valid_tokens=T))
      inj_out = unwrap(ops.linear_quant(pd[1][R_hc * rb:].contiguous(), xn, pd[0], in_features=pd[2], out_features=C_hc, valid_tokens=T))
    else:
      down_in = inj_out = _lin(di_k, xn, T)
      if T_pad == 1 and (pu := q8_up.get(up_k)) is not None and R_hc % 32 == 0:
        rb = int(prod(int(d) for d in pu[1].uop.max_shard_shape))
        k_up = QK.hc_up_mix_q8(C_hc, D, R_hc, int(down_in.shape[-1]), rb, di_dt=down_in.dtype, xn_dt=xn.dtype)
        return ops.run_uop(k_up, (_alloc((1, 1, D)),), pu[1], down_in, xn)[0], inj_out
    (ds,) = ops.run_uop(QK.hc_down_silu(R_hc, C_hc, T_pad, int(down_in.shape[-1]), di_dt=down_in.dtype, out_dt=h_dt),
                        (_alloc((1, T_pad, R_hc), h_dt),), down_in, T)
    up = _lin(up_k, ds, T)
    (h,) = ops.run_uop(QK.hc_up_mix(C_hc, D, T_pad, up_dt=up.dtype, xn_dt=xn.dtype, out_dt=dtypes.float32), (_alloc((1, T_pad, D)),), up, xn, T)
    return h, inj_out

  def _full_attn(i:int, h:Tensor, start_pos:int|UOp, T:int|UOp, T_pad:int, h_dt:DType,
                 st:tuple[Tensor, Tensor|None, Tensor|None]|None=None, pos_off:int=0,
                 grid_pad:int=0, verify:bool=False) -> tuple[Tensor, tuple[Tensor, Tensor|None, Tensor|None]]:
    p = f"blk.{i}."
    kv_b, kg_b, kp_b = (kvs[i], kgs.get(i), kps.get(i)) if st is None else st
    qg = _lin(p+"attn_q.weight", h, T)
    if T_pad == 1 and (kv := _dual_dec(p+"attn_k.weight", p+"attn_v.weight", h, kv_loc * c.head_dim, False)) is not None: k, v = kv
    else: k, v = _lin(p+"attn_k.weight", h, T), _lin(p+"attn_v.weight", h, T)
    w_q, w_k = weights[p+"attn_q_norm.weight"], weights[p+"attn_k_norm.weight"]
    k_qk = QK.qk_norm_rope_kv(h_loc, kv_loc, c.head_dim, c.rope_dim, T_pad, max_phys, f_len, eps=c.norm_eps,
                              qg_dt=qg.dtype, k_dt=k.dtype, v_dt=v.dtype, wq_dt=w_q.dtype, wk_dt=w_k.dtype, pos_off=pos_off)
    q_f16, assigned_kv = ops.run_uop(k_qk, (_alloc((1, h_loc, T_pad, c.head_dim), dtypes.half, ax=1), kv_b),
                                     qg, k, v, w_q, w_k, frq_t, start_pos, T)
    kg_up, kp_up = kg_b, kp_b
    if use_idx:
      iq_in, ik_in = _lin(p+"indexer.q_proj.weight", h, T), _lin(p+"indexer.k_proj.weight", h, T)
      w_iq, w_ik = weights[p+"indexer.q_norm.weight"], weights[p+"indexer.k_norm.weight"]
      k_qn = QK.qsa_q_norm_k_store(c.indexer_n_heads, c.indexer_head_dim, c.rope_dim, T_pad, N_kg, f_len, eps=c.norm_eps,
                                   iq_dt=iq_in.dtype, ik_dt=ik_in.dtype, wq_dt=w_iq.dtype, pos_off=pos_off)
      iq, kg_up = ops.run_uop(k_qn, (_alloc((1, T_pad, c.indexer_n_heads, c.indexer_head_dim), dtypes.half), unwrap(kg_b)),
                              iq_in, ik_in, w_iq, frq_t, start_pos, T)
      k_pk = QK.qsa_pool_k(c.indexer_head_dim, kp_i, c.rope_dim, T_pad, N_pools, N_kg, f_len, eps=c.norm_eps, wk_dt=w_ik.dtype, pos_off=pos_off)
      (kp_up,) = ops.run_uop(k_pk, (unwrap(kp_b),), kg_up, w_ik, frq_t, start_pos, T)
      k_sc = (QK.qsa_scores_wmma(T_pad, c.indexer_n_heads, c.indexer_head_dim, N_pools, kp_i, K_pools) if (arch == 11 and T_pad >= 16) else
              QK.qsa_scores(T_pad, c.indexer_n_heads, c.indexer_head_dim, N_pools, kp_i, K_pools, pos_off, grid_pad))
      (sc,) = ops.run_uop(k_sc, (_alloc((T_pad, N_pools)),), iq, kp_up, start_pos, T)
      (sel_p,) = ops.run_uop(QK.qsa_indexer_topk(T_pad, N_pools, kp_i, K_pools, pos_off=pos_off),
                             (_alloc((1, T_pad, K_pools), dtypes.int32),), sc, start_pos, T)
      C_qsa = 48 if (T_pad == 1 and kv_loc <= 2 and max_phys >= 2048) else (16 if T_pad <= 8 else 1)
      G_qsa = h_loc // kv_loc
      if C_qsa > 1:
        k_fp = QK.qsa_flash_partial(kv_loc, G_qsa, c.head_dim, T_pad, max_phys, kp_i, K_pools, N_pools, C_qsa, True, pos_off=pos_off)
        part, stats = ops.run_uop(k_fp, (_alloc((1, h_loc, T_pad * C_qsa, c.head_dim), dtypes.half, ax=1),
                                         _alloc((1, h_loc, T_pad * C_qsa, 2), ax=1)), q_f16, assigned_kv, sel_p, start_pos, T)
        (attn,) = ops.run_uop(QK.qsa_flash_combine(h_loc, c.head_dim, C_qsa, T_pad),
                              (_alloc((1, h_loc, T_pad, c.head_dim), ax=1),), part, stats)
      else:
        k_sp = (QK.qsa_flash_wmma(kv_loc, G_qsa, c.head_dim, T_pad, max_phys, kp_i, K_pools, N_pools)
                if (arch == 11 and T_pad >= 16 and 2 <= G_qsa <= 16 and c.head_dim >= 128 and c.head_dim % 128 == 0) else
                QK.qsa_flash_partial(kv_loc, G_qsa, c.head_dim, T_pad, max_phys, kp_i, K_pools, N_pools, 1, False, pos_off=pos_off))
        (attn,) = ops.run_uop(k_sp, (_alloc((1, h_loc, T_pad, c.head_dim), ax=1),), q_f16, assigned_kv, sel_p, start_pos, T)
    elif pos_off or verify:
      C_qsa, G_qsa = (16 if T_pad == 1 else 1), h_loc // kv_loc
      if C_qsa > 1:
        k_fp = QK.qsa_flash_partial(kv_loc, G_qsa, c.head_dim, 1, max_phys, kp_i, 1, 1, C_qsa, True, pos_off=pos_off, sparse=False)
        part, stats = ops.run_uop(k_fp, (_alloc((1, h_loc, C_qsa, c.head_dim), dtypes.half, ax=1),
                                         _alloc((1, h_loc, C_qsa, 2), ax=1)), q_f16, assigned_kv, start_pos, T)
        (attn,) = ops.run_uop(QK.qsa_flash_combine(h_loc, c.head_dim, C_qsa), (_alloc((1, h_loc, 1, c.head_dim), ax=1),), part, stats)
      else:
        (attn,) = ops.run_uop(QK.qsa_flash_partial(kv_loc, G_qsa, c.head_dim, T_pad, max_phys, kp_i, 1, 1, 1, False, pos_off=pos_off, sparse=False),
                              (_alloc((1, h_loc, T_pad, c.head_dim), ax=1),), q_f16, assigned_kv, start_pos, T)
    else:
      attn = unwrap(ops.flash_attn(q_f16, assigned_kv.transpose(0, 1), (start_pos,), sw=0, causal=True, ring=0, q_len=T))
    k_ag = K.attn_gate(h_loc, c.head_dim, T_pad, attn_dt=attn.dtype, gate_dt=qg.dtype, out_dt=h_dt, interleaved_qg=True)
    (ag,) = ops.run_uop(k_ag, (_alloc((1, T_pad, h_loc * c.head_dim), h_dt, ax=2),), attn, qg, T)
    return _lin(p+"attn_output.weight", ag, T), (assigned_kv, kg_up, kp_up)

  def _moe_block(i:int, x:Tensor, xn:Tensor, w_nx:Tensor, T:int|UOp, T_pad:int, h_dt:DType,
                 last_only:bool, xn_next_dt:DType) -> tuple[Tensor|None, Tensor]:
    p = f"blk.{i}."
    h, di_f = _hc_mix(xn, p+"hc_ffn_down_inject.weight", p+"hc_ffn_up.weight", T, T_pad, h_dt)
    r_logits = _lin(p+"ffn_gate_inp.weight", h, T)
    k_tk = QK.moe_topk_softmax(num_experts, c.num_experts_per_tok, T_pad, lg_dt=r_logits.dtype)
    sel, probs = ops.run_uop(k_tk, (_alloc((1, T_pad, c.num_experts_per_tok), dtypes.int32),
                                    _alloc((1, T_pad, c.num_experts_per_tok))), r_logits, T)
    he = h.unsqueeze(2)
    ge, ue = _moe(p+"ffn_gate_exps.weight", sel, he), _moe(p+"ffn_up_exps.weight", sel, he)
    h_exp_loc, k_t = int(ge.uop.max_shard_shape[-1]), T_pad * c.num_experts_per_tok
    ep_sh = ge.ndim == 5
    k_sw_e = QK.moe_swiglu(h_exp_loc, c.num_experts_per_tok, T_pad, gate_dt=ge.dtype, up_dt=ue.dtype, out_dt=dtypes.float32)
    ax_sw = 0 if ep_sh else (2 if ge.uop.axis == 3 else None)
    ge_f, ue_f = (t.reshape(ndev if ep_sh else 1, k_t, -1) for t in (ge, ue))
    (x_mid_f,) = ops.run_uop(k_sw_e, (_alloc((1, k_t, h_exp_loc), ax=ax_sw),), ge_f, ue_f, T)
    x_mid = x_mid_f.reshape((ndev, 1, T_pad, c.num_experts_per_tok, -1) if ep_sh else (1, T_pad, c.num_experts_per_tok, -1))
    x_down = _moe(p+"ffn_down_exps.weight", sel, x_mid)
    ep_red = x_down.ndim == 5
    if ep_red: x_down = (x_down * probs.unsqueeze(-1)).sum(-2, keepdim=True).sum(0)
    if T_pad == 1 and (sw_sh := _dual_dec(p+"ffn_gate_shexp.weight", p+"ffn_up_shexp.weight", h, shared_expert_dim, True)) is not None:
      (sh_in,) = sw_sh
    else:
      sg_e, su_e = _lin(p+"ffn_gate_shexp.weight", h, T), _lin(p+"ffn_up_shexp.weight", h, T)
      (sh_in,) = ops.run_uop(QK.moe_swiglu(shared_expert_dim, 1, T_pad, gate_dt=sg_e.dtype, up_dt=su_e.dtype, out_dt=h_dt),
                             (_alloc((1, T_pad, shared_expert_dim), h_dt),), sg_e, su_e, T)
    shexp = _lin(p+"ffn_down_shexp.weight", sh_in, T)
    w_sg = weights[p+"ffn_gate_inp_shexp.weight"]
    k_mr = QK.hc_moe_res_norm(1 if ep_red else c.num_experts_per_tok, C_hc, D, R_hc, T_pad, int(di_f.shape[-1]), last_only=last_only,
                              eps=c.norm_eps, x_dt=x.dtype, xd_dt=x_down.dtype, prob_dt=None if ep_red else probs.dtype, sh_dt=shexp.dtype,
                              h_dt=h.dtype, wsg_dt=w_sg.dtype, di_dt=di_f.dtype, wn_dt=w_nx.dtype, xn_dt=xn_next_dt)
    mr_in = (x, x_down, *(() if ep_red else (probs,)), shexp, h, w_sg, di_f, w_nx, T)
    if last_only: return None, ops.run_uop(k_mr, (_alloc((1, 1, C_hc * D), xn_next_dt),), *mr_in)[0]
    x_o, xn_o = ops.run_uop(k_mr, (_alloc((1, T_pad, C_hc, D)), _alloc((1, T_pad, C_hc * D), xn_next_dt)), *mr_in)
    return x_o, xn_o

  def _mtp_eh(e:Tensor, h:Tensor, T:int|UOp, T_pad:int, h_dt:DType) -> Tensor:
    mp = f"blk.{mtp_i}."
    we, wh = weights[mp+"nextn.enorm.weight"], weights[mp+"nextn.hnorm.weight"]
    k_eh = QK.mtp_eh_norm_cat(C_hc, D, T_pad, eps=c.norm_eps, e_dt=e.dtype, h_dt=h.dtype, we_dt=we.dtype, wh_dt=wh.dtype, out_dt=h_dt)
    (eh_cat,) = ops.run_uop(k_eh, (_alloc((1, T_pad * C_hc, 2 * D), h_dt),), e, h, we, wh, T)
    return _lin(mp+"nextn.eh_proj.weight", eh_cat, T_pad * C_hc).reshape(1, T_pad, C_hc, D)

  def _mtp_kv_cache(e:Tensor, h_prev:Tensor, start_pos:int|UOp, T:int|UOp, T_pad:int, h_dt:DType, pos_off:int=0) -> list[Tensor]:
    mp = f"blk.{mtp_i}."
    x_m = _mtp_eh(e, h_prev, T, T_pad, h_dt)
    w_an = weights[mp+"hc_attn_norm.weight"]
    (xn_m,) = ops.run_uop(QK.hc_res_norm(C_hc, D, T_pad, mode=0, eps=c.norm_eps, x_dt=x_m.dtype, w_dt=w_an.dtype, xn_dt=h_dt),
                          (_alloc((1, T_pad, C_hc * D), h_dt),), x_m, w_an, T)
    h_m, _ = _hc_mix(xn_m, mp+"hc_attn_down_inject.weight", mp+"hc_attn_up.weight", T, T_pad, h_dt)
    if T_pad == 1 and (kv := _dual_dec(mp+"attn_k.weight", mp+"attn_v.weight", h_m, kv_loc * c.head_dim, False)) is not None: k, v = kv
    else: k, v = _lin(mp+"attn_k.weight", h_m, T), _lin(mp+"attn_v.weight", h_m, T)
    w_k = weights[mp+"attn_k_norm.weight"]
    k_kv = QK.kv_norm_rope_store(kv_loc, c.head_dim, c.rope_dim, T_pad, max_phys, f_len, eps=c.norm_eps,
                                 k_dt=k.dtype, v_dt=v.dtype, wk_dt=w_k.dtype, pos_off=pos_off)
    (kv_up,) = ops.run_uop(k_kv, (kvs[mtp_i],), k, v, w_k, frq_t, start_pos, T)
    deps: list[Tensor] = [kv_up]
    if use_idx:
      ik_in, w_ik = _lin(mp+"indexer.k_proj.weight", h_m, T), weights[mp+"indexer.k_norm.weight"]
      (kg_up,) = ops.run_uop(QK.qsa_k_store(c.indexer_head_dim, T_pad, N_kg, ik_dt=ik_in.dtype, pos_off=pos_off),
                             (kgs[mtp_i],), ik_in, start_pos, T)
      k_pk = QK.qsa_pool_k(c.indexer_head_dim, kp_i, c.rope_dim, T_pad, N_pools, N_kg, f_len, eps=c.norm_eps, wk_dt=w_ik.dtype, pos_off=pos_off)
      (kp_up,) = ops.run_uop(k_pk, (kps[mtp_i],), kg_up, w_ik, frq_t, start_pos, T)
      deps.append(kp_up)
    return deps

  def _forward_main(t_in:Tensor, start_pos:int|UOp, T:int|UOp, T_pad:int, verify:bool=False):
    h_dt = dtypes.half if T_pad >= 16 and T_pad % 16 == 0 else dtypes.float32
    x0 = _embd(t_in, T, T_pad)
    w_a0 = weights["blk.0.hc_attn_norm.weight"]
    k_init = QK.hc_res_norm(C_hc, D, T_pad, mode=2, eps=c.norm_eps, x_dt=x0.dtype, w_dt=w_a0.dtype, xn_dt=h_dt)
    x, xn = ops.run_uop(k_init, (_alloc((1, T_pad, C_hc, D)), _alloc((1, T_pad, C_hc * D), h_dt)), x0, w_a0, T)
    gdn_saved: list[tuple[int, Tensor, Tensor, Tensor, Tensor, Tensor]] = []
    ple_saved: list[tuple[int, Tensor]] = []

    for i in range(c.n_blk):
      p, last = f"blk.{i}.", (i == c.n_blk - 1)
      if (pt := ple_tables.get(i)) is not None:
        emb = pt.read(start_pos, T_pad, dev).reshape(1, T_pad, -1).float()
        pk, pv = _lin(p+"ple_key.weight", emb, T).reshape(x.shape), _lin(p+"ple_value.weight", emb, T)
        kq = _grouped_rmsnorm(pk, weights[p+"ple_norm_key.weight"]) * _grouped_rmsnorm(x, weights[p+"ple_norm_query.weight"])
        s = kq.sum(-1, keepdim=True) * (D ** -0.5)
        gated = (pv.unsqueeze(2) * (s.sign() * s.abs().clamp(min_=1e-6).sqrt()).sigmoid()).contiguous()
        nc = _grouped_rmsnorm(gated, weights[p+"ple_norm_conv.weight"]).flatten(2)
        ps_t = ple_states[i]
        pwin = Tensor(start_pos).eq(0).where(0, ps_t).cat(nc[:, :T].cast(ps_t.dtype), dim=1).pad_to((1, ple_hist + T_pad, C_hc * D)).contiguous()
        pcw = weights[p+"ple_conv1d.weight"]
        pconv = functools.reduce(lambda a, b: a + b,
                                 (pwin[:, j * ple_dil:j * ple_dil + T_pad] * pcw[..., j] for j in range(c.ple_conv_kernel))).silu()
        if verify:
          ple_saved.append((i, pwin))
          x = (x + gated + pconv.reshape(x.shape)).contiguous()
        else:
          p_store = ps_t.uop.store(pwin[:, T:T + ple_hist].uop)
          x = Tensor((x + gated + pconv.reshape(x.shape)).contiguous().uop.after(p_store))
        w_an = weights[p+"hc_attn_norm.weight"]
        k_n0 = QK.hc_res_norm(C_hc, D, T_pad, mode=0, eps=c.norm_eps, x_dt=x.dtype, w_dt=w_an.dtype, xn_dt=h_dt)
        (xn,) = ops.run_uop(k_n0, (_alloc((1, T_pad, C_hc * D), h_dt),), x, w_an, T)

      h, di_a = _hc_mix(xn, p+"hc_attn_down_inject.weight", p+"hc_attn_up.weight", T, T_pad, h_dt)
      if c.ssm_layers[i]:
        qkvg = _lin(p+"attn_qkv_gate.weight", h, T)
        ba = _lin(p+"ssm_beta_alpha.weight", h, T)
        dtb, sa = weights[p+"ssm_dt.bias"], weights[p+"ssm_a"]
        k_ba = QK.gdn_ba_act(c.n_v_heads, T_pad, ba_dt=ba.dtype, dtb_dt=dtb.dtype, a_dt=sa.dtype)
        beta, alpha = ops.run_uop(k_ba, (_alloc((1, c.n_v_heads, T_pad)), _alloc((1, c.n_v_heads, T_pad, 1))), ba, dtb, sa, T)
        cw_s = weights[p+"ssm_conv1d.weight"].flatten(1)
        k_cqk = QK.gdn_conv_qknorm(c.n_k_heads, c.n_v_heads, c.head_k_dim, c.conv_kernel, T_pad,
                                   qkv_dt=qkvg.dtype, w_dt=cw_s.dtype, qkv_stride=int(qkvg.shape[-1]), update_state=not verify)
        if verify:
          q, k, v = ops.run_uop(k_cqk, (_alloc((1, c.n_k_heads, T_pad, c.head_k_dim)),
                                        _alloc((1, c.n_k_heads, T_pad, c.head_k_dim)),
                                        _alloc((1, c.n_v_heads, T_pad, c.head_v_dim))),
                                conv_states[i], qkvg, cw_s, start_pos, T)
          (core,) = ops.run_uop(QK.gdn_verify(c.n_k_heads, c.n_v_heads, c.head_k_dim, c.head_v_dim, T_pad),
                                (_alloc((1, c.n_v_heads, T_pad, c.head_v_dim)),), q, k, v, beta, alpha, rec_states[i])
          gdn_saved.append((i, qkvg, k, v, beta, alpha))
        else:
          q, k, v, _ = ops.run_uop(k_cqk, (_alloc((1, c.n_k_heads, T_pad, c.head_k_dim)),
                                           _alloc((1, c.n_k_heads, T_pad, c.head_k_dim)),
                                           _alloc((1, c.n_v_heads, T_pad, c.head_v_dim)), conv_states[i]),
                                   qkvg, cw_s, start_pos, T)
          core = unwrap(ops.gated_delta(q, k, v, beta, alpha, rec_states[i], start_pos, T))
        w_sn = weights[p+"ssm_norm.weight"]
        k_ng = QK.gdn_norm_gate(c.n_v_heads, c.head_v_dim, T_pad, eps=c.norm_eps, gate_dt=qkvg.dtype, w_dt=w_sn.dtype,
                                out_dt=h_dt, gate_stride=int(qkvg.shape[-1]), gate_off=conv_ch)
        (z,) = ops.run_uop(k_ng, (_alloc((1, T_pad, vd), h_dt),), core, qkvg, w_sn, T)
        sub = _lin(p+"ssm_out.weight", z, T)
      else:
        sub, _ = _full_attn(i, h, start_pos, T, T_pad, h_dt, verify=verify)

      w_fn = weights[p+"hc_ffn_norm.weight"]
      k_rf = QK.hc_res_norm(C_hc, D, T_pad, R_hc, int(di_a.shape[-1]), mode=1, eps=c.norm_eps,
                            x_dt=x.dtype, sub_dt=sub.dtype, di_dt=di_a.dtype, w_dt=w_fn.dtype, xn_dt=h_dt)
      x, xn = ops.run_uop(k_rf, (_alloc((1, T_pad, C_hc, D)), _alloc((1, T_pad, C_hc * D), h_dt)), x, sub, di_a, w_fn, T)

      w_nx = weights["output_hc_norm.weight" if last else f"blk.{i + 1}.hc_attn_norm.weight"]
      x_o, xn = _moe_block(i, x, xn, w_nx, T, T_pad, h_dt, last_only=(last and not has_mtp), xn_next_dt=dtypes.float32 if last else h_dt)
      if x_o is not None: x = x_o
    return x0, x, xn, gdn_saved, ple_saved

  def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
    T, T_pad = tokens.shape[1], int(tokens.max_shape[1])
    t_in = (tokens.pad_to((1, T_pad)) if isinstance(T, UOp) else tokens).to(dev)
    x0, x, xn, _, _ = _forward_main(t_in, start_pos, T, T_pad, verify=False)
    xn_last = xn[:, T - 1:T].contiguous() if has_mtp and T_pad > 1 else xn
    h_out, _ = _hc_mix(xn_last, "output_hc_down.weight", "output_hc_up.weight", 1, 1, dtypes.float32)
    lg = _lin("output.weight", h_out)[:, 0].float()
    if isinstance(dev, tuple): lg = lg.to(dev[0])
    out = sample(lg, temperature, c.vocab_size).to(tokens.device)
    if has_mtp:
      h_dt = dtypes.half if T_pad >= 16 and T_pad % 16 == 0 else dtypes.float32
      h0 = Tensor(start_pos).eq(0).where(0, unwrap(last_x))
      h_prev = h0 if T_pad == 1 else h0.cat(x[:, :-1], dim=1)
      kv_deps = _mtp_kv_cache(x0, h_prev, start_pos, T, T_pad, h_dt)
      x_last = x.contiguous() if T_pad == 1 else x[:, T - 1:T].contiguous()
      lx_upd = Tensor(unwrap(last_x).uop.after(unwrap(last_x).uop.store(x_last.uop.after(*(t.uop for t in kv_deps)))))
      Tensor.realize(out, lx_upd)
    return out

  def _draft_step(anchor_id:UOp, anchor_pos:UOp, temperature:Tensor) -> Tensor:
    mp, temp = f"blk.{mtp_i}.", temperature.to(dev).float().reshape(1)
    t_div = (temp > 0).where(temp.maximum(1e-12), 1.0)
    tok_cur = Tensor(anchor_id, dtype=dtypes.int32, device=dev).reshape(1, 1)
    h_cur, mtp_st = unwrap(last_x), (kvs[mtp_i], kgs.get(mtp_i), kps.get(mtp_i))
    drafts, dps = [tok_cur], []
    for k_i in range(n_draft):
      e_k = _embd(tok_cur, 1, 1)
      x_m = _mtp_eh(e_k, h_cur, 1, 1, dtypes.float32)
      w_an = weights[mp+"hc_attn_norm.weight"]
      (xn_m,) = ops.run_uop(QK.hc_res_norm(C_hc, D, 1, mode=0, eps=c.norm_eps, x_dt=x_m.dtype, w_dt=w_an.dtype, xn_dt=dtypes.float32),
                            (_alloc((1, 1, C_hc * D)),), x_m, w_an, 1)
      h_a, di_a = _hc_mix(xn_m, mp+"hc_attn_down_inject.weight", mp+"hc_attn_up.weight", 1, 1, dtypes.float32)
      sub, mtp_st = _full_attn(mtp_i, h_a, anchor_pos, 1, 1, dtypes.float32, mtp_st, pos_off=k_i, grid_pad=n_draft - 1)
      w_fn = weights[mp+"hc_ffn_norm.weight"]
      k_rf = QK.hc_res_norm(C_hc, D, 1, R_hc, int(di_a.shape[-1]), mode=1, eps=c.norm_eps,
                            x_dt=x_m.dtype, sub_dt=sub.dtype, di_dt=di_a.dtype, w_dt=w_fn.dtype, xn_dt=dtypes.float32)
      x_m, xn_m = ops.run_uop(k_rf, (_alloc((1, 1, C_hc, D)), _alloc((1, 1, C_hc * D))), x_m, sub, di_a, w_fn, 1)
      x_mtp, xn_head = _moe_block(mtp_i, x_m, xn_m, weights[mp+"nextn.hc_head_norm.weight"], 1, 1, dtypes.float32,
                                  last_only=False, xn_next_dt=dtypes.float32)
      h_cur = unwrap(x_mtp)
      h_mtp, _ = _hc_mix(xn_head, mp+"nextn.hc_head_down.weight", mp+"nextn.hc_head_up.weight", 1, 1, dtypes.float32)
      lg = _lin("output.weight", h_mtp)[:, 0].float()
      dps.append((lg[:, :c.vocab_size] / t_div).softmax(-1))
      tok_cur = sample(lg, temp, c.vocab_size)
      drafts.append(tok_cur)
    draft_toks = Tensor.cat(*drafts, dim=1).cast(dtypes.int32).to("CPU")
    dp_upd = unwrap(draft_probs_buf).assign(Tensor.stack(*dps, dim=1).contiguous())
    Tensor.realize(draft_toks, dp_upd)
    return draft_toks

  def _spec_verify(draft_toks:Tensor, anchor_pos:UOp, temperature:Tensor) -> Tensor:
    T_v, temp = 1 + n_draft, temperature.to(dev).float()
    t_div = (temp > 0).where(temp.maximum(1e-12), 1.0)
    t_in = draft_toks.to(dev).contiguous()
    x0, x, xn, gdn_saved, ple_saved = _forward_main(t_in, anchor_pos, T_v, T_v, verify=True)
    h_out, _ = _hc_mix(xn, "output_hc_down.weight", "output_hc_up.weight", T_v, T_v, dtypes.float32)
    lg = (finalize_logits(_lin("output.weight", h_out).float(), c.vocab_size)[:, :, :c.vocab_size] / t_div).contiguous()
    res = _verify_draft(lg, unwrap(draft_probs_buf), t_in, temp).cast(dtypes.int32)
    if stop_ids:
      is_stop = functools.reduce(lambda a, b: a | b, (res[:, :n_draft].eq(s) for s in stop_ids))
      n_cut = is_stop.where(Tensor.arange(n_draft, dtype=dtypes.int32).to(dev).reshape(1, n_draft), n_draft).min(1, keepdim=True)
      res = res[:, :T_v].cat(res[:, T_v:].minimum(n_cut), dim=1)
    res = res.contiguous()

    commits: list[Tensor] = []
    for i, qkvg, k, v, beta, alpha in gdn_saved:
      k_cc = QK.gdn_conv_commit(c.n_k_heads, c.n_v_heads, c.head_k_dim, c.conv_kernel, T_v,
                                qkv_dt=qkvg.dtype, qkv_stride=int(qkvg.shape[-1]))
      (cs_u,) = ops.run_uop(k_cc, (conv_states[i],), qkvg, res)
      (rs_u,) = ops.run_uop(QK.gdn_commit(c.n_k_heads, c.n_v_heads, c.head_k_dim, c.head_v_dim, T_v),
                            (rec_states[i],), k, v, beta, alpha, res)
      commits.extend((cs_u, rs_u))
    n_acc = (res[0, T_v] + 1).clamp(1, T_v)
    for i, pwin in ple_saved:
      p_idx = (n_acc + Tensor.arange(ple_hist, dtype=dtypes.int32).to(dev)).reshape(1, ple_hist, 1).expand(1, ple_hist, C_hc * D)
      commits.append(ple_states[i].assign(pwin.gather(1, p_idx).contiguous()))
    n_sel = res[0, T_v].clamp(0, n_draft).reshape(1, 1, 1, 1).expand(1, 1, C_hc, D)
    commits.append(unwrap(last_x).assign(x.gather(1, n_sel).contiguous()))
    commits.extend(_mtp_kv_cache(x0[:, 1:].contiguous(), x[:, :-1].contiguous(), anchor_pos, n_draft, n_draft, dtypes.float32, pos_off=1))
    out = res.to("CPU")
    Tensor.realize(out, *commits)
    return out

  def _write_ple(pt:GGUFPackedTable, li:int, tokens:list[int], sp:int, n_toks:int, chunk_size:int):
    pt.write(sp, ple_hash_ids(tokens, sp, n_toks, c, li), c.max_context + chunk_size)

  ple_writes: list[Callable] = [functools.partial(_write_ple, pt, li) for li, pt in enumerate(ple_tables.values())]
  return LLMRunner({cs: TinyJit(_step) for cs in (1, *cs_list)}, weights, c.max_context, recurrent=True, caches=caches, ple_writes=ple_writes,
                   spec_jit=TinyJit(_spec_verify) if has_mtp else None, draft_jit=TinyJit(_draft_step) if has_mtp else None,
                   n_draft=n_draft if has_mtp else 0, vocab_size=c.vocab_size)
