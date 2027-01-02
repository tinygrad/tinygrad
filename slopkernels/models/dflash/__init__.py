from __future__ import annotations
from typing import Callable, Mapping, Sequence
from tinygrad import Tensor, UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.helpers import round_up, unwrap
from tinygrad.llm import ops
from tinygrad.uop.ops import Ops
from slopkernels.models import kernels as K
from slopkernels.models.dflash import kernels as DK
from slopkernels.models.helpers import embed, kv_update, make_lin, packed_weights
from slopkernels.specs.ops import apply_rope, rmsnorm, rope_freqs

class DFlashDrafter:
  """Composable DFlash/DSpark speculative drafter for SLOP=2 models."""
  def __init__(self, kv:dict, weights:dict[str, Tensor], *, vocab_size:int, max_context:int,
               cs_list:tuple[int, ...], flen:int, max_phys:int, n_draft:int=3,
               logit_scale:float=1.0, logit_softcap:float=0.0,
               packed:dict[str, tuple[int, Tensor, int, int, int|None]]|None=None,
               lin:Callable[..., Tensor]|None=None, luts:dict[int, Tensor]|None=None):
    dev = weights["token_embd.weight"].device
    if isinstance(dev, tuple): raise NotImplementedError("tensor parallel is not supported for dflash")
    assert isinstance(dev, str)
    self.dev: str = dev
    self.dim = int(weights["token_embd.weight"].shape[-1])
    self.vocab_size, self.max_context, self.n_draft = vocab_size, max_context, n_draft
    self.logit_scale, self.logit_softcap = logit_scale, logit_softcap
    self.n_blk, self.block_size = kv["dflash.block_count"], kv["dflash.block_size"]
    assert 0 < n_draft < self.block_size, f"invalid n_draft={n_draft} for block_size={self.block_size}"
    self.n_heads = kv["dflash.attention.head_count"]
    self.n_kv = kv["dflash.attention.head_count_kv"]
    self.head_dim = kv["dflash.attention.key_length"]
    self.eps = kv["dflash.attention.layer_norm_rms_epsilon"]
    self.target_layers = tuple(kv["dflash.target_layers"])
    self.sw = kv.get("dflash.attention.sliding_window", 0)
    pat = tuple(kv.get("dflash.attention.sliding_window_pattern", ()))
    self.swa = tuple(bool(x) for x in pat[:self.n_blk]) if pat else (bool(self.sw),) * self.n_blk
    ring_n = round_up(max(self.sw * 2, self.sw + max((*cs_list, n_draft + 1))), 64) if self.sw > 0 else max_phys
    self.ring = ring_n if any(self.swa) and ring_n < max_context else 0
    self.kvs = [Tensor.zeros(2, 1, self.n_kv, self.ring if self.ring and self.swa[j] else max_phys, self.head_dim,
                             dtype=dtypes.half, device=self.dev) for j in range(self.n_blk)]
    self.m_len = min(round_up(max(32, max(cs_list, default=1), self.block_size) + 1, 64), max_context)
    self.m_ring = self.m_len if self.m_len < max_context else 0
    self.markov_ctx = Tensor.zeros(1, 1, 1, self.m_len, self.dim, dtype=dtypes.half, device=self.dev)
    self.embd_key = "dflash.token_embd.weight" if "dflash.token_embd.weight" in weights else "token_embd.weight"
    self.out_key = "dflash.output.weight" if "dflash.output.weight" in weights else "output.weight"

    self.weights = weights
    self.packed = packed_weights(weights) if packed is None else packed
    # Unwrap contiguous dflash weights zero-copy so pure-UOp kernels read native f32/bf16 without cast kernels.
    for k, w in weights.items():
      if not k.startswith("dflash.") or k in self.packed or w.uop.axis is not None: continue
      if w.uop.op is Ops.CAST and w.uop.src[0].dtype in (dtypes.bfloat16, dtypes.float32) and w.uop.src[0].contiguous_view() is not None:
        weights[k] = Tensor(w.uop.src[0]).contiguous()
      elif w.uop.contiguous_view() is not None:
        weights[k] = w.contiguous()
    self._lin = make_lin(weights, self.packed) if lin is None else lin
    self.luts = {qt: Tensor(ops._iq_lut(qt, self.dev)) for qt in sorted({p[0] for p in self.packed.values()})} if luts is None else luts

    self.rank = int(weights["dflash.markov_w1.weight"].shape[1])
    self.qk_norm = int(weights[qn].shape[0]) if (qn := "dflash.blk.0.attn_q_norm.weight") in weights else 0
    self.rope_dim = kv.get("dflash.rope.dimension_count", self.head_dim)
    self.flen = max(flen, max_context + n_draft)
    self.freqs = rope_freqs(self.rope_dim, self.flen, kv.get("dflash.rope.freq_base", 10000.0), self.dev) if self.rope_dim else None
    self.padded_vocab = int(weights[self.out_key].shape[0])
    self.caches: list[Tensor] = [*self.kvs, self.markov_ctx]
    self.init_tensors: list[Tensor] = [*self.caches, *([self.freqs] if self.freqs is not None else [])]

  @staticmethod
  def maybe_build(kv:dict, weights:dict[str, Tensor], *, vocab_size:int, max_context:int,
                  cs_list:tuple[int, ...], flen:int, max_phys:int, n_draft:int=3,
                  logit_scale:float=1.0, logit_softcap:float=0.0,
                  packed:dict[str, tuple[int, Tensor, int, int, int|None]]|None=None,
                  lin:Callable[..., Tensor]|None=None, luts:dict[int, Tensor]|None=None) -> DFlashDrafter|None:
    if "dflash.block_count" not in kv or max_context <= n_draft + 2: return None
    return DFlashDrafter(kv, weights, vocab_size=vocab_size, max_context=max_context, cs_list=cs_list, flen=flen,
                         max_phys=max_phys, n_draft=n_draft, logit_scale=logit_scale, logit_softcap=logit_softcap,
                         packed=packed, lin=lin, luts=luts)

  def _alloc(self, shape:tuple[int, ...], dt:DType=dtypes.float32) -> UOp: return UOp.alloc(shape, dt, device=self.dev)

  def cache_ctx(self, hiddens:Mapping[int, Tensor]|Sequence[Tensor], sp:int|UOp, valid_tokens:int|UOp|None=None) -> list[Tensor]:
    srcs = [s[:, :, -1] if s.ndim == 4 else s for s in (hiddens[idx] for idx in self.target_layers)]
    T_pad = int(srcs[0].max_shape[1])
    T = srcs[0].shape[1] if valid_tokens is None else valid_tokens
    if isinstance(srcs[0].shape[1], UOp): srcs = [s.pad_to((1, T_pad, self.dim)) for s in srcs]
    w = self.weights
    mixs = tuple(w[f"dflash.blk.{j}.ctx_mix.weight"] for j in range(self.n_blk)) + (w["dflash.markov_ctx_mix.weight"],)
    norms = tuple(w[f"dflash.blk.{j}.ctx_norm.weight"] for j in range(self.n_blk)) + (w["dflash.markov_ctx_norm.weight"],)
    k_cm = DK.ctx_mix_norm(self.dim, T_pad, len(self.target_layers), self.n_blk, self.m_len, m_ring=bool(self.m_ring), eps=self.eps,
                           h_dts=tuple(s.dtype for s in srcs), mix_dts=tuple(m.dtype for m in mixs), norm_dts=tuple(n.dtype for n in norms))
    outs = tuple(self._alloc((1, T_pad, self.dim)) for _ in range(self.n_blk)) + (self.markov_ctx,)
    *ctxs, m_upd = ops.run_uop(k_cm, outs, *srcs, *mixs, *norms, sp, T)
    updates: list[Tensor] = []
    for j in range(self.n_blk):
      dp = f"dflash.blk.{j}."
      k_raw, v_raw = self._lin(dp + "attn_k_ctx.weight", ctxs[j], T), self._lin(dp + "attn_v_ctx.weight", ctxs[j], T)
      wk = w[dp + "attn_k_ctx_norm.weight"]
      k_kr = DK.k_ctx_rope_kv(self.n_kv, self.head_dim, self.rope_dim, T_pad, int(self.kvs[j].shape[3]), self.flen,
                              ring=bool(self.ring and self.swa[j]), eps=self.eps, k_dt=k_raw.dtype, v_dt=v_raw.dtype, wk_dt=wk.dtype)
      args: list[Tensor|UOp|int] = [k_raw, v_raw, wk]
      if self.freqs is not None: args.append(self.freqs)
      args.extend((sp, T))
      updates.append(ops.run_uop(k_kr, (self.kvs[j],), *args)[0])
    return updates + [m_upd]

  def draft(self, anchor_id:UOp, anchor_pos:UOp, temperature:Tensor) -> tuple[Tensor, Tensor]:
    w, V = self.weights, self.n_draft + 1
    temp = temperature.to(self.dev).float().reshape(1)
    anchor_buf, drafts_out, state = ops.run_uop(DK.init_draft(V, self.rank),
                                                (self._alloc((1, 1), dtypes.int32), self._alloc((1, V), dtypes.int32),
                                                 self._alloc((1, self.rank))), anchor_id)
    # Embed anchor token + norm, cat mask_embd[:n_draft]
    w_en = w["dflash.token_embd_norm.weight"]
    if (pe := self.packed.get(self.embd_key)) is not None and pe[4] is None and self.dim % 32 == 0:
      k_emb = K.embd_norm(self.dim, 1, pe[0], int(pe[1].numel()), pe[3], eps=self.eps, w_dt=w_en.dtype, h_dt=dtypes.float32, norm_x=False)
      _, a_emb = ops.run_uop(k_emb, (self._alloc((1, 1, self.dim)), self._alloc((1, 1, self.dim))),
                             pe[1], self.luts[pe[0]], anchor_buf, w_en, 1)
      a_emb = a_emb.reshape(1, self.dim)
    else:
      a_emb = rmsnorm(embed(w[self.embd_key], anchor_buf.reshape(1)).float(), w_en, self.eps)
    x = a_emb.cat(w["dflash.mask_embd.weight"][:self.n_draft].float(), dim=0).unsqueeze(0).contiguous()
    w_a0 = w["dflash.blk.0.attn_norm.weight"]
    (h,) = ops.run_uop(DK.res_norm(self.dim, V, has_sub=False, eps=self.eps, x_dt=x.dtype, sub_dt=None, w_dt=w_a0.dtype),
                       (self._alloc((1, V, self.dim)),), x, w_a0)
    # For n_draft in (2, 3), keep all V rows for output.weight (T=4 hits sdot4_quant!) and read from offset 1.
    keep_all_out = self.n_draft == 3
    for j in range(self.n_blk):
      dp, is_dswa, last = f"dflash.blk.{j}.", self.swa[j], (j == self.n_blk - 1)
      q_raw, k_raw, v_raw = self._lin(dp + "attn_q.weight", h), self._lin(dp + "attn_k.weight", h), self._lin(dp + "attn_v.weight", h)
      d_ring_j, d_sw_j = (self.ring, self.sw) if is_dswa else (0, 0)
      if self.qk_norm in (0, self.head_dim):
        wq = w[dp + "attn_q_norm.weight"] if self.qk_norm else None
        wk = w[dp + "attn_k_norm.weight"] if self.qk_norm else None
        k_qk = DK.qk_rope_kv(self.n_heads, self.n_kv, self.head_dim, self.rope_dim, self.qk_norm, V, int(self.kvs[j].shape[3]), self.flen,
                             ring=bool(d_ring_j), eps=self.eps, q_dt=q_raw.dtype, k_dt=k_raw.dtype, v_dt=v_raw.dtype,
                             wq_dt=None if wq is None else wq.dtype, wk_dt=None if wk is None else wk.dtype)
        qk_args: list[Tensor|UOp|int] = [q_raw, k_raw, v_raw]
        if wq is not None and wk is not None: qk_args.extend((wq, wk))
        if self.freqs is not None: qk_args.append(self.freqs)
        qk_args.append(anchor_pos)
        q_f16, assigned_kv = ops.run_uop(k_qk, (self._alloc((1, self.n_heads, V, self.head_dim), dtypes.half), self.kvs[j]), *qk_args)
      else:
        q = rmsnorm(q_raw, w[dp + "attn_q_norm.weight"], self.eps).reshape(1, V, self.n_heads, self.head_dim).transpose(1, 2)
        k = rmsnorm(k_raw, w[dp + "attn_k_norm.weight"], self.eps).reshape(1, V, self.n_kv, self.head_dim).transpose(1, 2)
        v = v_raw.reshape(1, V, self.n_kv, self.head_dim).transpose(1, 2)
        if self.freqs is not None:
          q, k = apply_rope(q, self.freqs[anchor_pos:anchor_pos + V]), apply_rope(k, self.freqs[anchor_pos:anchor_pos + V])
        q_f16, assigned_kv = q.half(), kv_update(self.kvs[j], Tensor.stack(k, v), anchor_pos, d_ring_j)
      attn = unwrap(ops.flash_attn(q_f16, assigned_kv.transpose(0, 1), (anchor_pos,), sw=d_sw_j, causal=False, ring=d_ring_j))
      sub_a = self._lin(dp + "attn_output.weight", attn.transpose(1, 2).reshape(1, V, -1))
      w_fn = w[dp + "ffn_norm.weight"]
      hf, x = ops.run_uop(DK.res_norm(self.dim, V, has_sub=True, eps=self.eps, x_dt=x.dtype, sub_dt=sub_a.dtype, w_dt=w_fn.dtype),
                          (self._alloc((1, V, self.dim)), self._alloc((1, V, self.dim))), x, sub_a, w_fn)
      fg, fu = self._lin(dp + "ffn_gate.weight", hf), self._lin(dp + "ffn_up.weight", hf)
      (act,) = ops.run_uop(K.swiglu(int(fg.shape[-1]), V, gate_dt=fg.dtype, up_dt=fu.dtype, out_dt=dtypes.float32),
                           (self._alloc((1, V, int(fg.shape[-1]))),), fg, fu, V)
      sub_f = self._lin(dp + "ffn_down.weight", act)
      w_nx = w["dflash.output_norm.weight" if last else f"dflash.blk.{j + 1}.attn_norm.weight"]
      drop_first = last and not keep_all_out
      h_out_len = self.n_draft if drop_first else V
      h, x = ops.run_uop(DK.res_norm(self.dim, V, has_sub=True, eps=self.eps, x_dt=x.dtype, sub_dt=sub_f.dtype, w_dt=w_nx.dtype,
                                     drop_first=drop_first),
                         (self._alloc((1, h_out_len, self.dim)), self._alloc((1, V, self.dim))), x, sub_f, w_nx)

    if self.n_draft == 2:
      logits = self._lin(self.out_key, h.pad((None, (0, 2), None)).contiguous())
      lg_rows, lg_off = 4, 0
      h_mk = h
    elif keep_all_out:
      logits = self._lin(self.out_key, h)
      lg_rows, lg_off = V, 1
      h_mk = h[:, 1:].contiguous()
    else:
      logits = self._lin(self.out_key, h)
      lg_rows, lg_off = self.n_draft, 0
      h_mk = h

    # Fused Markov autoregressive loop
    chunks = 128 if self.vocab_size >= 4096 else 32
    seed, cnt = Tensor._next_counter(self.dev, 1)
    w1, jp_w, jp_b = w["dflash.markov_w1.weight"], w["dflash.joint_proj.weight"], w["dflash.joint_proj.bias"]
    w2, b2 = w["dflash.markov_w2.weight"], w["dflash.markov_w2.bias"]
    prev_tok = anchor_buf.reshape(1)
    cols_all: UOp|Tensor = self._alloc((1, self.n_draft, self.padded_vocab))
    row_max: UOp|Tensor = self._alloc((1, self.n_draft))
    for k_i in range(self.n_draft):
      k_gru = DK.markov_gru(self.rank, self.dim, self.vocab_size, self.m_len, self.n_draft, k_idx=k_i,
                            w1_dt=w1.dtype, jp_dt=jp_w.dtype, jb_dt=jp_b.dtype, h_dt=h_mk.dtype, ctx_dt=self.markov_ctx.dtype)
      state, m_act = ops.run_uop(k_gru, (self._alloc((1, self.rank)), self._alloc((1, self.rank))),
                                 state, prev_tok, h_mk, self.markov_ctx, w1, jp_w, jp_b, anchor_pos)
      k_w2 = DK.markov_w2_sample(self.vocab_size, self.padded_vocab, self.rank, self.n_draft, chunks, k_idx=k_i,
                                 lg_rows=lg_rows, lg_off=lg_off, scale=self.logit_scale, softcap=self.logit_softcap,
                                 lg_dt=logits.dtype, w2_dt=w2.dtype, b2_dt=b2.dtype)
      cols_all, ch_max, ch_sv, ch_si = ops.run_uop(k_w2, (cols_all, self._alloc((1, chunks)), self._alloc((1, chunks)),
                                                          self._alloc((1, chunks), dtypes.int32)),
                                                   logits, m_act, w2, b2, temp, seed, cnt)
      k_red = DK.sample_reduce(chunks, self.n_draft, k_idx=k_i)
      row_max, prev_tok, drafts_out = ops.run_uop(k_red, (row_max, self._alloc((1,), dtypes.int32), drafts_out), ch_max, ch_sv, ch_si)
    assert isinstance(cols_all, Tensor) and isinstance(row_max, Tensor)
    (draft_probs,) = ops.run_uop(DK.softmax_from_max(self.n_draft, self.vocab_size, self.padded_vocab),
                                 (self._alloc((1, self.n_draft, self.padded_vocab)),), cols_all, row_max, temp)
    return drafts_out, draft_probs

  def verify(self, logits:Tensor, draft_probs:Tensor, tokens:Tensor, temperature:Tensor) -> Tensor:
    V, lg_pv, dp_pv = self.n_draft + 1, int(logits.shape[-1]), int(draft_probs.shape[-1])
    chunks = 128 if self.vocab_size >= 4096 else 32
    temp = temperature.to(self.dev).float().reshape(1)
    seed, cnt = Tensor._next_counter(self.dev, 1)
    k1 = DK.verify_stage1(V, self.vocab_size, lg_pv, chunks, scale=self.logit_scale, softcap=self.logit_softcap, lg_dt=logits.dtype)
    ch_max, ch_sum, ch_gi = ops.run_uop(k1, (self._alloc((V, chunks)), self._alloc((V, chunks)), self._alloc((V, chunks), dtypes.int32)),
                                        logits, temp)
    row_max, row_sum, greedy_tok = ops.run_uop(DK.verify_stage2(V, chunks),
                                               (self._alloc((V,)), self._alloc((V,)), self._alloc((V,), dtypes.int32)),
                                               ch_max, ch_sum, ch_gi)
    k3 = DK.verify_sample_part(V, self.vocab_size, lg_pv, dp_pv, chunks, scale=self.logit_scale, softcap=self.logit_softcap,
                               lg_dt=logits.dtype, dp_dt=draft_probs.dtype)
    ch_sv, ch_si = ops.run_uop(k3, (self._alloc((V, chunks)), self._alloc((V, chunks), dtypes.int32)),
                               logits, draft_probs, row_max, row_sum, temp, seed, cnt)
    k4 = DK.verify_finalize(V, self.vocab_size, lg_pv, dp_pv, chunks, scale=self.logit_scale, softcap=self.logit_softcap,
                            lg_dt=logits.dtype, dp_dt=draft_probs.dtype)
    return ops.run_uop(k4, (self._alloc((1, V + 1), dtypes.int32),),
                       tokens, logits, draft_probs, row_max, row_sum, greedy_tok, ch_sv, ch_si, temp, seed, cnt)[0]

  def make_spec_step(self, step_fn:Callable[..., Tensor]) -> Callable[[UOp, UOp, Tensor], Tensor]:
    def _spec_step(anchor_id:UOp, anchor_pos:UOp, temperature:Tensor) -> Tensor:
      draft_tokens, draft_probs = self.draft(anchor_id, anchor_pos, temperature)
      Tensor.realize(draft_tokens, draft_probs)
      return step_fn(draft_tokens, temperature, anchor_pos, draft_probs=draft_probs)
    return _spec_step
