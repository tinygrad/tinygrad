from __future__ import annotations
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.helpers import prod, round_up, unwrap
from tinygrad.llm import ops
from tinygrad.llm.gguf import find_packed
from tinygrad.llm.runner import LLMRunner
from tinygrad.uop.ops import Ops
from slopkernels.models import kernels as K
from slopkernels.models.dflash import DFlashDrafter
from slopkernels.models.helpers import embed, make_lin, packed_weights, prefill_sizes, sample
from slopkernels.models.inkling2 import kernels as IK
from slopkernels.specs.inkling2 import Inkling2Config
from slopkernels.specs.ops import rmsnorm

def build(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None, n_draft:int=3) -> LLMRunner:
  c, dev = Inkling2Config.from_kv(kv, weights, max_context), weights["token_embd.weight"].device
  if isinstance(dev, tuple): raise NotImplementedError("tensor parallel is not supported for relative attention")
  arch = unwrap(ops.amd_target(dev))[0]
  assert c.head_dim % 32 == 0 and 1 <= c.conv_kernel <= 8 and (c.head_dim // 32) * c.conv_kernel <= 32, \
    f"unsupported head_dim={c.head_dim} conv_kernel={c.conv_kernel}"
  weights = {k: v for k, v in weights.items() if not k.startswith("blk.") or int(k.split(".")[1]) < c.n_blk}

  packed = packed_weights(weights)
  exp_packed = {k: fp for k, w in weights.items() if w.ndim == 3 and (fp := find_packed(w, int(w.shape[-1]))) is not None}
  for k, w in weights.items():
    if k in packed or k in exp_packed or k.startswith("dflash.") or w.uop.axis is not None: continue
    if w.uop.op is Ops.CAST and w.uop.src[0].dtype in (dtypes.bfloat16, dtypes.float32) and w.uop.src[0].contiguous_view() is not None:
      weights[k] = Tensor(w.uop.src[0]).contiguous()
    elif w.uop.contiguous_view() is not None:
      weights[k] = w.contiguous()
  _lin = make_lin(weights, packed)
  luts = {qt: Tensor(ops._iq_lut(qt, dev)) for qt in sorted({p[0] for p in packed.values()} | {p[0] for p in exp_packed.values()})}

  has_dflash = "dflash.block_count" in kv and c.max_context > n_draft + 2
  cs_list, flen, max_phys = prefill_sizes(c.max_context, chunk_sizes)
  ring_n = round_up(max(c.sw * 2, c.sw + max(cs_list, default=1)), 64) if c.sw > 0 else max_phys
  ring = ring_n if any(c.swa_layers) and ring_n < c.max_context else 0
  conv_ring = (c.conv_kernel - 1) + max(32, max(cs_list, default=1), n_draft + 1 if has_dflash else 1)
  h_ffn = int(weights["blk.0.ffn_down_exps.weight"].shape[-1])

  caches: list[Tensor] = []
  def _make_slot(i:int) -> tuple[int, Tensor, Tensor, Tensor, Tensor, Tensor]:
    kv_c = Tensor.zeros(2, 1, c.n_kv_heads, ring if ring and c.swa_layers[i] else max_phys, c.head_dim, dtype=dtypes.half, device=dev)
    k_st = Tensor.zeros(1, conv_ring, c.n_kv_heads * c.head_dim, device=dev)
    v_st = Tensor.zeros(1, conv_ring, c.n_kv_heads * c.head_dim, device=dev)
    ap_st = Tensor.zeros(1, conv_ring, c.dim, device=dev)
    fp_st = Tensor.zeros(1, conv_ring, c.dim, device=dev)
    caches.extend((kv_c, k_st, v_st, ap_st, fp_st))
    return (i, kv_c, k_st, v_st, ap_st, fp_st)

  has_loop = c.loop_count > 1 and c.loop_end > c.loop_start
  prelude_slots = [_make_slot(i) for i in range(c.loop_start if has_loop else c.n_blk)]
  loop_passes = [[_make_slot(i) for i in range(c.loop_start, c.loop_end)] for _ in range(c.loop_count)] if has_loop else []
  epilogue_slots = [_make_slot(i) for i in range(c.loop_end, c.n_blk)] if has_loop else []

  dflash = DFlashDrafter.maybe_build(kv, weights, vocab_size=c.vocab_size, max_context=c.max_context,
                                     cs_list=cs_list, flen=flen, max_phys=max_phys, n_draft=n_draft,
                                     logit_scale=c.logit_scale, logit_softcap=c.logit_softcap, packed=packed, lin=_lin, luts=luts)
  if dflash is not None: caches.extend(dflash.caches)
  Tensor.realize(*caches, *luts.values(), *(dflash.init_tensors if dflash is not None else ()))

  def _alloc(shape:tuple[int, ...], dt:DType=dtypes.float32) -> UOp: return UOp.alloc(shape, dt, device=dev)

  def _dual_dec(k0:str, k1:str, h:Tensor, out_f:int) -> tuple[Tensor, Tensor]|None:
    if (p0 := packed.get(k0)) is None or (p1 := packed.get(k1)) is None or h.dtype != dtypes.float32 or c.dim % 32 != 0: return None
    if p0[4] is not None or p1[4] is not None or p0[2] != c.dim or p1[2] != c.dim or p0[3] != out_f or p1[3] != out_f: return None
    rb0, rb1 = int(prod(int(d) for d in p0[1].uop.max_shard_shape)), int(prod(int(d) for d in p1[1].uop.max_shard_shape))
    kd = K.dual_quant_gemv(out_f, c.dim, p0[0], rb0, p1[0], rb1, do_swiglu=False, stream_w=True)
    o0, o1 = ops.run_uop(kd, (_alloc((1, 1, out_f)), _alloc((1, 1, out_f))), p0[1], p1[1], h, luts[p0[0]], luts[p1[0]])
    return o0, o1

  def _q8(x:Tensor, M:int, D_in:int) -> tuple[Tensor, Tensor]:
    xq, xds = ops.run_uop(IK.quant_q8_1(M, D_in, x_dt=x.dtype),
                          (_alloc((M, D_in // 32, 8), dtypes.uint32), _alloc((M, D_in // 32, 3))), x)
    return xq, xds

  def _preq_lin(k:str, qx:tuple[Tensor, Tensor], in_f:int, out_f:int, T_pad:int) -> Tensor|None:
    if (p0 := packed.get(k)) is None or p0[4] is not None or p0[2] != in_f or p0[3] != out_f or out_f % 4 != 0: return None
    rb0 = int(prod(int(d) for d in p0[1].uop.max_shard_shape))
    return ops.run_uop(IK.sdot4_gemv_preq(out_f, in_f, p0[0], rb0, T_pad), (_alloc((1, T_pad, out_f)),),
                       p0[1], qx[0], qx[1], luts[p0[0]])[0]

  def _preq_dual(k0:str, k1:str, qx:tuple[Tensor, Tensor], in_f:int, out_f:int, T_pad:int) -> tuple[Tensor, Tensor]|None:
    if (p0 := packed.get(k0)) is None or (p1 := packed.get(k1)) is None or out_f % 4 != 0: return None
    if p0[4] is not None or p1[4] is not None or p0[2] != in_f or p1[2] != in_f or p0[3] != out_f or p1[3] != out_f: return None
    rb0, rb1 = int(prod(int(d) for d in p0[1].uop.max_shard_shape)), int(prod(int(d) for d in p1[1].uop.max_shard_shape))
    o0, o1 = ops.run_uop(IK.sdot4_gemv_preq(out_f, in_f, p0[0], rb0, T_pad, dual=True, qt1=p1[0], raw_bytes1=rb1),
                         (_alloc((1, T_pad, out_f)), _alloc((1, T_pad, out_f))),
                         p0[1], p1[1], qx[0], qx[1], luts[p0[0]], luts[p1[0]])
    return o0, o1

  def _dense_lin(key:str, x:Tensor, T_pad:int, T:int|UOp, transpose_out:bool=False) -> Tensor:
    w = weights[key]
    if key not in packed and T_pad >= 16 and T_pad % 16 == 0 and int(w.shape[1]) % 16 == 0 and arch in (11, 12):
      N, K_in = int(w.shape[0]), int(w.shape[1])
      kw = IK.dense_gemm_wmma(T_pad, N, K_in, arch=arch, x_dt=x.dtype, w_dt=w.dtype, out_dt=dtypes.float32, transpose_out=transpose_out)
      return ops.run_uop(kw, (_alloc((1, N, T_pad) if transpose_out else (1, T_pad, N)),), x, w, T)[0]
    y = _lin(key, x, T).float()
    if not transpose_out: return y
    return y.reshape(1, int(w.shape[0]), 1) if T_pad == 1 else y.transpose(1, 2).contiguous()

  def _res_mix_norm(streams:tuple[Tensor, ...], qw:Tensor|None, wns:tuple[Tensor, ...], T_pad:int, T:int|UOp,
                    out_dt:DType, *, Q:int=1, last_only:bool=False) -> tuple[Tensor, ...]:
    has_norm = len(wns) > 0
    if len(streams) > 32:
      xn = Tensor.stack(*streams, dim=2).float().rmsnorm(eps=c.norm_eps)
      if qw is None: mix = xn[:, :, 0] if Q == 1 else xn.expand(1, T_pad, Q, c.dim)
      else:
        sc = (xn.unsqueeze(-2) * qw.float().reshape(-1, c.dim)).sum(-1) * (c.dim ** -0.5)
        mix = (sc.softmax(2).unsqueeze(-1) * xn.unsqueeze(3)).sum(2)
        if Q == 1: mix = mix.squeeze(2)
      if not has_norm: return (mix.cast(out_dt).contiguous(),)
      if last_only: mix = mix[:, T - 1:T]
      return tuple(rmsnorm(mix if Q == 1 else mix[:, :, qi], wns[qi], c.norm_eps).cast(out_dt).contiguous() for qi in range(Q))
    kern = IK.res_mix_norm(c.dim, T_pad, len(streams), Q, has_qw=qw is not None, has_norm=has_norm, last_only=last_only,
                           eps=c.norm_eps, x_dts=tuple(s.dtype for s in streams),
                           qw_dt=None if qw is None else qw.dtype, wn_dts=tuple(w.dtype for w in wns), out_dt=out_dt)
    outs = (tuple(_alloc((1, 1 if last_only else T_pad, c.dim), out_dt) for _ in range(Q)) if has_norm else
            (_alloc((1, T_pad, c.dim) if Q == 1 else (1, T_pad, Q, c.dim), out_dt),))
    args: list[Tensor|UOp|int] = list(streams)
    if qw is not None: args.append(qw)
    args.extend(wns)
    args.append(T)
    return ops.run_uop(kern, outs, *args)

  def _loop_ctrl(msgs:Tensor, h:Tensor, p:str, n:str, T_pad:int, T:int|UOp) -> Tensor:
    i = ("q", "k", "v", "ffn").index(n)
    wd, wf, wg = weights[f"{p}loop_{n}_ctrl_down.weight"], weights[f"{p}loop_{n}_ctrl_forget.weight"], weights[f"{p}loop_{n}_ctrl_gain.weight"]
    R_ctrl = int(wd.shape[0])
    h_st, h_off = (int(h.shape[2]), i) if h.ndim == 4 else (1, 0)
    m_st = int(msgs.shape[2]) if msgs.ndim == 4 else 1
    kd = IK.loop_ctrl_down(c.dim, R_ctrl, T_pad, arch=arch, h_stride=h_st, h_off=h_off, m_stride=m_st, m_off=i,
                           eps=1e-6, h_dt=h.dtype, m_dt=msgs.dtype, w_dt=wd.dtype)
    (z,) = ops.run_uop(kd, (_alloc((1, T_pad, R_ctrl)),), h, msgs, wd, T)
    ku = IK.loop_ctrl_update(c.dim, R_ctrl, T_pad, arch=arch, h_stride=h_st, h_off=h_off, m_stride=m_st, m_off=i,
                             h_dt=h.dtype, m_dt=msgs.dtype, z_dt=z.dtype, wf_dt=wf.dtype, wg_dt=wg.dtype)
    return ops.run_uop(ku, (_alloc((1, T_pad, c.dim)),), h, msgs, z, wf, wg, T)[0]

  def _exp_lin(w_key:str, sel:Tensor, x:Tensor) -> Tensor:
    w = weights[w_key]
    if (ep := exp_packed.get(w_key)) is not None and (o := ops.expert_moe(ep[1], w, sel, x, ep[0])) is not None: return o
    return (x.float().unsqueeze(-2) @ w[sel].float().transpose(-1, -2)).contiguous().squeeze(-2)

  def _run_slot(slot:tuple[int, Tensor, Tensor, Tensor, Tensor, Tensor],
                x_state:tuple[tuple[Tensor, ...], Tensor], prev_pass:tuple[Tensor, ...]|None,
                sp:int|UOp, T:int|UOp, T_pad:int) -> tuple[tuple[Tensor, ...], Tensor]:
    i, kv_c, k_st, v_st, ap_st, fp_st = slot
    x_frozen, x_cur = x_state
    streams = (*x_frozen, x_cur)
    p, is_swa = f"blk.{i}.", c.swa_layers[i]
    window, ring_i = (c.sw, ring) if is_swa else (0, 0)
    new_blk = c.attn_res_block_size > 0 and i % c.attn_res_block_size == 0

    msgs = None if prev_pass is None else _res_mix_norm(prev_pass, weights[p + "loop_msg_query.weight"], (), T_pad, T, dtypes.float32, Q=4)[0]
    qw_a = weights.get(p + "attn_res_query.weight")
    if msgs is None:
      if is_swa:
        (xq,) = _res_mix_norm(streams, qw_a, (weights[p + "attn_norm.weight"],), T_pad, T, dtypes.float32, Q=1)
        xk = xv = xq
      else:
        wns = (weights[p + "attn_q_inp_norm.weight"], weights[p + "attn_k_inp_norm.weight"], weights[p + "attn_v_inp_norm.weight"])
        xq, xk, xv = _res_mix_norm(streams, qw_a, wns, T_pad, T, dtypes.float32, Q=3)
    else:
      q_mix = 1 if is_swa else 3
      h_mix = _res_mix_norm(streams, qw_a, (), T_pad, T, dtypes.float32, Q=q_mix)[0]
      hq, hk, hv = (_loop_ctrl(msgs, h_mix, p, n, T_pad, T) for n in ("q", "k", "v"))
      if is_swa:
        w_an = weights[p + "attn_norm.weight"]
        k_nm = IK.rms_norm_multi(c.dim, T_pad, 3, eps=c.norm_eps, shared_w=True,
                                 x_dts=(hq.dtype, hk.dtype, hv.dtype), w_dts=(w_an.dtype,), out_dt=dtypes.float32)
        xq, xk, xv = ops.run_uop(k_nm, (_alloc((1, T_pad, c.dim)), _alloc((1, T_pad, c.dim)), _alloc((1, T_pad, c.dim))),
                                 hq, hk, hv, w_an, T)
      else:
        w_qn, w_kn, w_vn = weights[p + "attn_q_inp_norm.weight"], weights[p + "attn_k_inp_norm.weight"], weights[p + "attn_v_inp_norm.weight"]
        k_nm = IK.rms_norm_multi(c.dim, T_pad, 3, eps=c.norm_eps, shared_w=False,
                                 x_dts=(hq.dtype, hk.dtype, hv.dtype), w_dts=(w_qn.dtype, w_kn.dtype, w_vn.dtype), out_dt=dtypes.float32)
        xq, xk, xv = ops.run_uop(k_nm, (_alloc((1, T_pad, c.dim)), _alloc((1, T_pad, c.dim)), _alloc((1, T_pad, c.dim))),
                                 hq, hk, hv, w_qn, w_kn, w_vn, T)

    small_batch = 1 < T_pad <= 16 and c.dim >= 256 and c.dim % 32 == 0
    qx_q = _q8(xq, T_pad, c.dim) if small_batch else None
    if T_pad == 1 and (qg := _dual_dec(p + "attn_q.weight", p + "attn_gate.weight", xq, c.n_heads * c.head_dim)) is not None:
      q_raw, gate = qg
    elif qx_q is not None and (qg := _preq_dual(p + "attn_q.weight", p + "attn_gate.weight", qx_q, c.dim, c.n_heads * c.head_dim, T_pad)) is not None:
      q_raw, gate = qg
    else:
      q_raw, gate = _lin(p + "attn_q.weight", xq, T), _lin(p + "attn_gate.weight", xq, T)
    if T_pad == 1 and xk is xv and (kv_d := _dual_dec(p + "attn_k.weight", p + "attn_v.weight", xk, c.n_kv_heads * c.head_dim)) is not None:
      k_raw, v_raw = kv_d
    elif (qx_q is not None and xk is xv
          and (kv_d := _preq_dual(p + "attn_k.weight", p + "attn_v.weight", qx_q, c.dim, c.n_kv_heads * c.head_dim, T_pad)) is not None):
      k_raw, v_raw = kv_d
    elif small_batch and (p + "attn_k.weight") in packed and (p + "attn_v.weight") in packed:
      kr = _preq_lin(p + "attn_k.weight", _q8(xk, T_pad, c.dim), c.dim, c.n_kv_heads * c.head_dim, T_pad)
      vr = _preq_lin(p + "attn_v.weight", _q8(xv, T_pad, c.dim), c.dim, c.n_kv_heads * c.head_dim, T_pad)
      k_raw = kr if kr is not None else _lin(p + "attn_k.weight", xk, T)
      v_raw = vr if vr is not None else _lin(p + "attn_v.weight", xv, T)
    else:
      k_raw, v_raw = _lin(p + "attn_k.weight", xk, T), _lin(p + "attn_v.weight", xv, T)

    taps_k = None if is_swa else _dense_lin(p + "attn_k_conv_proj.weight", xk, T_pad, T)
    taps_v = None if is_swa else _dense_lin(p + "attn_v_conv_proj.weight", xv, T_pad, T)
    w_qc, w_kc, w_vc = weights[p + "attn_q_clip.weight"], weights[p + "attn_k_conv.weight"], weights[p + "attn_v_conv.weight"]
    k_qkv = IK.qkv_conv_clip_kv(c.n_heads, c.n_kv_heads, c.head_dim, c.conv_kernel, T_pad, int(kv_c.shape[3]), conv_ring,
                                ring=bool(ring_i), is_swa=is_swa, has_taps=not is_swa, qk_clip=c.qk_clip, eps=c.norm_eps,
                                log_floor=c.log_scale_floor, log_alpha=c.log_scale_alpha,
                                q_dt=q_raw.dtype, k_dt=k_raw.dtype, v_dt=v_raw.dtype, qc_dt=w_qc.dtype,
                                wk_dt=w_kc.dtype, wv_dt=w_vc.dtype,
                                tk_dt=None if taps_k is None else taps_k.dtype, tv_dt=None if taps_v is None else taps_v.dtype)
    qkv_args: list[Tensor|UOp|int] = [q_raw, k_raw, v_raw, w_qc, w_kc, w_vc]
    if taps_k is not None and taps_v is not None: qkv_args.extend((taps_k, taps_v))
    qkv_args.extend((sp, T))
    q_f16, assigned_kv, _, _ = ops.run_uop(k_qkv, (_alloc((1, c.n_heads, T_pad, c.head_dim), dtypes.half), kv_c, k_st, v_st), *qkv_args)

    rr = _preq_lin(p + "attn_rel.weight", qx_q, c.dim, c.n_heads * c.rel_length, T_pad) if qx_q is not None else None
    rel_raw = rr if rr is not None else _lin(p + "attn_rel.weight", xq, T)
    w_rc, w_rb = weights[p + "attn_rel_clip.weight"], weights[p + "attn_rel_bias.weight"]
    E_rel = int(w_rb.shape[0])
    k_rel = IK.rel_clip_bias(c.n_heads, c.rel_length, E_rel, T_pad, arch=arch, is_swa=is_swa,
                             rel_clip=c.rel_clip, log_floor=c.log_scale_floor, log_alpha=c.log_scale_alpha,
                             rel_dt=rel_raw.dtype, clip_dt=w_rc.dtype, bias_dt=w_rb.dtype)
    (rel,) = ops.run_uop(k_rel, (_alloc((1, c.n_heads, T_pad, E_rel)),), rel_raw, w_rc, w_rb, sp, T)
    sink = _dense_lin(p + "attn_sink_proj.weight", xq, T_pad, T, transpose_out=True)

    attn = unwrap(ops.rel_flash_attn(q_f16.transpose(1, 2), assigned_kv.transpose(0, 1), rel,
                                     sink[:, :, :T] if isinstance(T, UOp) else sink, sp, T, window=window, ring=ring_i))
    if isinstance(T, UOp): attn = attn.pad_to((1, c.n_heads, T_pad, c.head_dim))
    (ag,) = ops.run_uop(IK.attn_gate_static(c.n_heads, c.head_dim, T_pad, attn_dt=attn.dtype, gate_dt=gate.dtype, out_dt=dtypes.float32),
                        (_alloc((1, T_pad, c.n_heads * c.head_dim)),), attn, gate, T)
    ao_in = c.n_heads * c.head_dim
    sr = (_preq_lin(p + "attn_output.weight", _q8(ag, T_pad, ao_in), ao_in, c.dim, T_pad)
          if small_batch and ao_in % 32 == 0 and (p + "attn_output.weight") in packed else None)
    sub = sr if sr is not None else _lin(p + "attn_output.weight", ag, T)
    w_apc = weights[p + "attn_post_conv.weight"]
    k_ar = IK.moe_down_conv_res(c.dim, c.conv_kernel, T_pad, conv_ring, K_exp=0, E=0, add_res=not new_blk, has_scale=False,
                                in_dt=sub.dtype, w_dt=w_apc.dtype, x_dt=None if new_blk else x_cur.dtype)
    ar_args: list[Tensor|UOp|int] = [sub, w_apc] if new_blk else [sub, w_apc, x_cur]
    ar_args.extend((sp, T))
    x_cur_a, _ = ops.run_uop(k_ar, (_alloc((1, T_pad, c.dim)), ap_st), *ar_args)
    x_frozen_a = (*x_frozen, x_cur) if new_blk else x_frozen
    streams_f = (*x_frozen_a, x_cur_a)

    if msgs is None:
      (hf,) = _res_mix_norm(streams_f, weights[p + "ffn_res_query.weight"], (weights[p + "ffn_norm.weight"],), T_pad, T, dtypes.float32, Q=1)
    else:
      hf_mix = _res_mix_norm(streams_f, weights[p + "ffn_res_query.weight"], (), T_pad, T, dtypes.float32, Q=1)[0]
      hf_c = _loop_ctrl(msgs, hf_mix, p, "ffn", T_pad, T)
      w_fn = weights[p + "ffn_norm.weight"]
      (hf,) = ops.run_uop(IK.rms_norm_multi(c.dim, T_pad, 1, eps=c.norm_eps, shared_w=True,
                                            x_dts=(hf_c.dtype,), w_dts=(w_fn.dtype,), out_dt=dtypes.float32),
                          (_alloc((1, T_pad, c.dim)),), hf_c, w_fn, T)

    r_lg = _dense_lin(p + "ffn_gate_inp.weight", hf, T_pad, T)
    r_bias = weights.get(p + "exp_probs_b.bias")
    k_tk = IK.moe_sigmoid_topk(c.n_experts, c.n_experts_per_tok, T_pad, has_bias=r_bias is not None,
                               routed_scale=c.routed_scale, lg_dt=r_lg.dtype, bias_dt=None if r_bias is None else r_bias.dtype)
    tk_args: list[Tensor|UOp|int] = [r_lg, r_bias, T] if r_bias is not None else [r_lg, T]
    sel, probs = ops.run_uop(k_tk, (_alloc((1, T_pad, c.n_experts_per_tok), dtypes.int32),
                                    _alloc((1, T_pad, c.n_experts_per_tok))), *tk_args)

    gu_sc = weights.get(p + "ffn_gate_up_exps.scale")
    ep_gu, ep_dn = exp_packed.get(p + "ffn_gate_up_exps.weight"), exp_packed.get(p + "ffn_down_exps.weight")
    if (small_batch and c.n_experts <= 256 and h_ffn >= 256 and h_ffn % 32 == 0 and c.dim % 8 == 0
        and ep_gu is not None and ep_dn is not None):
      M_moe = T_pad * c.n_experts_per_tok
      t_exp, t_cnt, t_toks, t_slots, n_tot = ops.run_uop(
        IK.moe_route_small(c.n_experts, c.n_experts_per_tok, T_pad),
        (_alloc((M_moe,), dtypes.int32), _alloc((M_moe,), dtypes.int32),
         _alloc((M_moe, T_pad), dtypes.int32), _alloc((M_moe, T_pad), dtypes.int32), _alloc((1,), dtypes.int32)),
        sel, T)
      hf_q, hf_ds = _q8(hf, T_pad, c.dim)
      rb_gu = int(prod(int(d) for d in ep_gu[1].uop.max_shard_shape))
      k_gu = IK.moe_gate_up_situ_sdot4(h_ffn, c.dim, ep_gu[0], rb_gu, T_pad, c.n_experts_per_tok, c.n_experts,
                                       has_scale=gu_sc is not None, situ_beta=c.situ_beta, situ_lin_beta=c.situ_linear_beta,
                                       sc_dt=None if gu_sc is None else gu_sc.dtype)
      gu_args: list[Tensor|UOp|int] = [ep_gu[1], hf_q, hf_ds, luts[ep_gu[0]], t_exp, t_cnt, t_toks, t_slots, n_tot]
      if gu_sc is not None: gu_args.append(gu_sc)
      (act,) = ops.run_uop(k_gu, (_alloc((1, T_pad, c.n_experts_per_tok, h_ffn)),), *gu_args)
      act_q, act_ds = _q8(act, M_moe, h_ffn)
      rb_dn = int(prod(int(d) for d in ep_dn[1].uop.max_shard_shape))
      k_dn = IK.moe_down_sdot4(c.dim, h_ffn, ep_dn[0], rb_dn, T_pad, c.n_experts_per_tok, c.n_experts)
      (dn,) = ops.run_uop(k_dn, (_alloc((1, T_pad, c.n_experts_per_tok, c.dim)),),
                          ep_dn[1], act_q, act_ds, luts[ep_dn[0]], t_exp, t_cnt, t_slots, n_tot)
    else:
      gu = _exp_lin(p + "ffn_gate_up_exps.weight", sel, hf.unsqueeze(2))
      k_si = IK.moe_situ_scale(h_ffn, c.n_experts_per_tok, c.n_experts, T_pad, has_scale=gu_sc is not None,
                               situ_beta=c.situ_beta, situ_lin_beta=c.situ_linear_beta,
                               gu_dt=gu.dtype, sc_dt=None if gu_sc is None else gu_sc.dtype, out_dt=dtypes.float32)
      si_args: list[Tensor|UOp|int] = [gu, sel, gu_sc, T] if gu_sc is not None else [gu, sel, T]
      (act,) = ops.run_uop(k_si, (_alloc((1, T_pad, c.n_experts_per_tok, h_ffn)),), *si_args)
      dn = _exp_lin(p + "ffn_down_exps.weight", sel, act)
    dn_sc = weights.get(p + "ffn_down_exps.scale")
    w_fpc = weights[p + "ffn_post_conv.weight"]
    k_fr = IK.moe_down_conv_res(c.dim, c.conv_kernel, T_pad, conv_ring, K_exp=c.n_experts_per_tok, E=c.n_experts,
                                add_res=True, has_scale=dn_sc is not None, in_dt=dn.dtype, w_dt=w_fpc.dtype,
                                x_dt=x_cur_a.dtype, prob_dt=probs.dtype, sc_dt=None if dn_sc is None else dn_sc.dtype)
    fr_args: list[Tensor|UOp|int] = [dn, w_fpc, x_cur_a, sel, probs]
    if dn_sc is not None: fr_args.append(dn_sc)
    fr_args.extend((sp, T))
    x_cur_f, _ = ops.run_uop(k_fr, (_alloc((1, T_pad, c.dim)), fp_st), *fr_args)
    return (x_frozen_a, x_cur_f)

  def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp, draft_probs:Tensor|None=None) -> Tensor:
    T, T_pad = tokens.shape[1], int(tokens.max_shape[1])
    symbolic = isinstance(T, UOp)
    t_in = (tokens.pad_to((1, T_pad)) if symbolic else tokens).to(dev)
    w_en = weights["token_embd_norm.weight"]
    if (pe := packed.get("token_embd.weight")) is not None and pe[4] is None and c.dim % 32 == 0:
      k_emb = K.embd_norm(c.dim, T_pad, pe[0], int(pe[1].numel()), pe[3], eps=c.norm_eps,
                          w_dt=w_en.dtype, h_dt=dtypes.float32, norm_x=False)
      _, x_cur = ops.run_uop(k_emb, (_alloc((1, T_pad, c.dim)), _alloc((1, T_pad, c.dim))),
                             pe[1], luts[pe[0]], t_in.contiguous(), w_en, T)
    else:
      x_cur = rmsnorm(embed(weights["token_embd.weight"], t_in).float(), w_en, c.norm_eps).contiguous()
    x: tuple[tuple[Tensor, ...], Tensor] = ((), x_cur)
    hiddens: list[Tensor]|None = [] if dflash is not None else None
    for slot in prelude_slots:
      if hiddens is not None: hiddens.append(x[1])
      x = _run_slot(slot, x, None, start_pos, T, T_pad)
    if loop_passes:
      prelude, h, prev_pass = x, x, None
      n_pre = len(prelude[0]) + 1
      for p_idx, pass_slots in enumerate(loop_passes):
        if p_idx > 0: prev_pass, h = (*h[0], h[1])[n_pre:], prelude
        for slot in pass_slots:
          if hiddens is not None: hiddens.append(h[1])
          h = _run_slot(slot, h, prev_pass, start_pos, T, T_pad)
      x = h
      for slot in epilogue_slots:
        if hiddens is not None: hiddens.append(x[1])
        x = _run_slot(slot, x, None, start_pos, T, T_pad)
    (h_out,) = _res_mix_norm((*x[0], x[1]), weights["output_res_query.weight"], (weights["output_norm.weight"],),
                             T_pad, T, dtypes.float32, Q=1, last_only=dflash is None)
    if draft_probs is None:
      h_lg = (h_out[:, :T] if symbolic else h_out)[:, -1:] if dflash is not None else h_out
      lg = _lin("output.weight", h_lg).float()[:, 0]
      out = sample(lg, temperature, c.vocab_size, c.logit_scale, c.logit_softcap)
    else:
      out = unwrap(dflash).verify(_lin("output.weight", h_out), draft_probs, t_in, temperature)
    if hiddens is not None and dflash is not None:
      Tensor.realize(out, *dflash.cache_ctx(hiddens + [h_out], start_pos, T))
    return out.to(tokens.device)

  return LLMRunner({cs: TinyJit(_step) for cs in (1, *cs_list)}, weights, c.max_context, c.sw, ring, recurrent=True, caches=caches,
                   spec_jit=TinyJit(dflash.make_spec_step(_step)) if dflash is not None else None,
                   n_draft=dflash.n_draft if dflash is not None else 0, vocab_size=c.vocab_size)
