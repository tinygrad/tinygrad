from __future__ import annotations
import unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Device, Tensor, dtypes
from tinygrad.helpers import DEV
from tinygrad.renderer.cstyle import HIPRenderer
from tinygrad.llm.model import Transformer
from tinygrad.llm.runner import LLMRunner
from slopkernels.models import inkling2 as inkling2_mod
from slopkernels.specs.inkling2 import Inkling2Config, inkling2_spec
from slopkernels.specs.ops import finalize_logits

def _amd_rdna_target() -> tuple[int, ...]|None:
  dev = Tensor.empty(1).device
  if not isinstance(dev, str) or dev.split(":")[0] != "AMD": return None
  t = getattr(Device[dev], "target", None)
  return t if t is not None and t[0] in (11, 12) and isinstance(Device[dev].renderer, HIPRenderer) else None

def _fake_gguf_builders(rng:np.random.Generator):
  entries, w_ref = {}, {}
  def add_q(name:str, shape:tuple[int, ...], scale:float=0.015):
    rows, cols = int(np.prod(shape[:-1])), shape[-1]
    raw = np.zeros((rows * cols // 32, 34), dtype=np.uint8)
    raw[:, :2] = np.array([scale], dtype=np.float16).view(np.uint8)
    q = rng.integers(-40, 40, size=(rows * cols // 32, 32), dtype=np.int8)
    raw[:, 2:] = q.view(np.uint8)
    w_ref[name] = Tensor((q.astype(np.float32) * np.float32(np.float16(scale))).reshape(shape), device="CPU").realize()
    entries[name] = (Tensor(raw.reshape(-1), device="CPU"), shape, 8)
  def add_f(name:str, shape:tuple[int, ...], mean:float=1.0, std:float=0.08, keep_f32:bool=False, bf16:bool=False):
    arr = rng.normal(mean, std, shape).astype(np.float32)
    if bf16:
      u16 = (arr.view(np.uint32) >> 16).astype(np.uint16)
      w_ref[name] = Tensor((u16.astype(np.uint32) << 16).view(np.float32).astype(np.float16).astype(np.float32), device="CPU").realize()
      entries[name] = (Tensor(u16.view(np.uint8).reshape(-1), device="CPU"), shape, 30)
      return
    ref_arr = arr if keep_f32 else arr.astype(np.float16).astype(np.float32)
    w_ref[name] = Tensor(ref_arr, device="CPU").realize()
    entries[name] = (Tensor(arr.view(np.uint8).reshape(-1), device="CPU"), shape, 0)
  return entries, w_ref, add_q, add_f

def _make_inkling2_entries(rng:np.random.Generator, ctx:int=128, smoke:bool=False):
  D, H, H_kv, D_h, H_ffn, V, PV = 64, 2, 1, 64, 32, 60, 64
  n_exp, k_exp, rel_len, extent, sw, conv_k = (4 if smoke else 20), 2, 16, 16, 16, 4
  swa_pat, (loop_start, loop_end, loop_count, gate_rank) = (([True, False], (1, 2, 2, 16)) if smoke else
                                                            ([True, False, True, False, True], (2, 4, 2, 16)))
  n_blk = len(swa_pat)
  kv = {
    "general.architecture": "inkling2_loop",
    "inkling2_loop.block_count": n_blk,
    "inkling2_loop.embedding_length": D,
    "inkling2_loop.feed_forward_length": H_ffn,
    "inkling2_loop.expert_feed_forward_length": H_ffn,
    "inkling2_loop.attention.head_count": [H] * n_blk,
    "inkling2_loop.attention.head_count_kv": [H_kv] * n_blk,
    "inkling2_loop.attention.key_length": D_h,
    "inkling2_loop.attention.value_length": D_h,
    "inkling2_loop.attention.layer_norm_rms_epsilon": 1e-6,
    "inkling2_loop.attention.sliding_window": sw,
    "inkling2_loop.attention.sliding_window_pattern": swa_pat,
    "inkling2_loop.attention.relative_length": rel_len,
    "inkling2_loop.attention.relative_extent": extent,
    "inkling2_loop.attention.qk_clip": 22.627416610717773,
    "inkling2_loop.attention.relative_clip": 8.0,
    "inkling2_loop.attention.log_scale_floor": 4,
    "inkling2_loop.attention.log_scale_alpha": 0.1,
    "inkling2_loop.shortconv.l_cache": conv_k,
    "inkling2_loop.attn_res.block_size": 1 if smoke else 2,
    "inkling2_loop.expert_count": n_exp,
    "inkling2_loop.expert_used_count": k_exp,
    "inkling2_loop.expert_weights_scale": 2.0,
    "inkling2_loop.activation.situ_beta": 4.0,
    "inkling2_loop.activation.situ_linear_beta": 25.0,
    "inkling2_loop.logit_scale": 1.0,
    "inkling2_loop.final_logit_softcapping": 30.0,
    "inkling2_loop.loop.start": loop_start,
    "inkling2_loop.loop.end": loop_end,
    "inkling2_loop.loop.count": loop_count,
    "inkling2_loop.loop.gate_rank": gate_rank,
    "inkling2_loop.context_length": ctx,
    "inkling2_loop.vocab_size": PV,
    "inkling2_loop.vocab_size_unpadded": V,
    "tokenizer.ggml.tokens": [str(i) for i in range(V)],
  }
  entries, w_ref, add_q, add_f = _fake_gguf_builders(rng)
  for k in ("token_embd.weight", "output.weight"): add_q(k, (PV, D))
  add_f("token_embd_norm.weight", (D,))
  add_f("output_norm.weight", (D,))
  add_f("output_res_query.weight", (D,), 0.0, 0.2)
  for i in range(n_blk):
    p, is_swa = f"blk.{i}.", swa_pat[i]
    if i > 0: add_f(p + "attn_res_query.weight", (D,) if is_swa else (3, D), 0.0, 0.2)
    add_f(p + "ffn_res_query.weight", (D,), 0.0, 0.2)
    if is_swa: add_f(p + "attn_norm.weight", (D,))
    else:
      for k in ("attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"): add_f(p + k + ".weight", (D,))
      for k in ("attn_k_conv_proj", "attn_v_conv_proj"): add_f(p + k + ".weight", (H_kv * conv_k, D), 0.0, 0.1, bf16=True)
    add_f(p + "ffn_norm.weight", (D,))
    for k, sh in (("attn_q", (H * D_h, D)), ("attn_k", (H_kv * D_h, D)), ("attn_v", (H_kv * D_h, D)),
                  ("attn_gate", (H * D_h, D)), ("attn_output", (D, H * D_h)), ("attn_rel", (H * rel_len, D))):
      add_q(p + k + ".weight", sh)
    add_f(p + "attn_sink_proj.weight", (H, D), 0.0, 0.1, bf16=True)
    add_f(p + "attn_q_clip.weight", (H, D_h), 1.0, 0.1)
    add_f(p + "attn_rel_clip.weight", (H, rel_len), 1.0, 0.1)
    add_f(p + "attn_rel_bias.weight", (sw if is_swa else extent, rel_len), 0.0, 0.1)
    for k, ch in (("attn_k_conv", H_kv * D_h), ("attn_v_conv", H_kv * D_h), ("attn_post_conv", D), ("ffn_post_conv", D)):
      add_f(p + k + ".weight", (ch, conv_k), 0.0, 0.1)
    add_f(p + "ffn_gate_inp.weight", (n_exp, D), 0.0, 0.15)
    add_f(p + "exp_probs_b.bias", (n_exp,), 0.0, 0.5)
    add_q(p + "ffn_gate_up_exps.weight", (n_exp, 2 * H_ffn, D))
    add_q(p + "ffn_down_exps.weight", (n_exp, D, H_ffn))
    if i < n_blk - 1:
      add_f(p + "ffn_gate_up_exps.scale", (n_exp,), 1.0, 0.1, keep_f32=True)
      add_f(p + "ffn_down_exps.scale", (n_exp,), 1.0, 0.1, keep_f32=True)
    if loop_start <= i < loop_end:
      add_f(p + "loop_msg_query.weight", (4, D), 0.0, 0.2)
      for n in ("q", "k", "v", "ffn"):
        add_f(p + f"loop_{n}_ctrl_down.weight", (gate_rank, 2 * D), 0.0, 0.1)
        add_f(p + f"loop_{n}_ctrl_forget.weight", (D, gate_rank), 0.0, 0.1)
        add_f(p + f"loop_{n}_ctrl_gain.weight", (D, gate_rank), 0.0, 0.1)
  return kv, entries, w_ref

def _make_dflash_entries(rng:np.random.Generator, D:int=64, V:int=60, ctx:int=24, targets:tuple[int, ...]=(0, 2, 3)):
  H, H_kv, D_h, H_ffn, R, n_blk, block_size, sw = 2, 1, 64, 64, 32, 2, 8, 17
  kv = {
    "general.architecture": "dflash", "dflash.block_count": n_blk, "dflash.block_size": block_size,
    "dflash.embedding_length": D, "dflash.feed_forward_length": H_ffn,
    "dflash.attention.head_count": H, "dflash.attention.head_count_kv": H_kv, "dflash.attention.key_length": D_h,
    "dflash.attention.layer_norm_rms_epsilon": 1e-6, "dflash.attention.sliding_window": sw,
    "dflash.attention.sliding_window_pattern": [True, False], "dflash.rope.dimension_count": D_h,
    "dflash.rope.freq_base": 1000000.0, "dflash.context_length": ctx, "dflash.target_layers": list(targets),
  }
  entries, _, add_q, add_f = _fake_gguf_builders(rng)
  add_f("token_embd_norm.weight", (D,))
  add_f("output_norm.weight", (D,))
  add_f("mask_embd.weight", (block_size - 1, D), 0.0, 0.1, bf16=True)
  add_f("markov_ctx_norm.weight", (D,))
  add_f("markov_ctx_mix.weight", (len(targets),), 0.25, 0.1)
  add_f("markov_w1.weight", (V, R), 0.0, 0.1, bf16=True)
  add_f("markov_w2.weight", (V, R), 0.0, 0.1, bf16=True)
  add_f("markov_w2.bias", (V,), 0.0, 0.05)
  add_f("joint_proj.weight", (3 * R, 2 * R + 2 * D), 0.0, 0.1, bf16=True)
  add_f("joint_proj.bias", (3 * R,), 0.0, 0.05)
  for j in range(n_blk):
    p, proj = f"blk.{j}.", (add_q if j == 0 else lambda n, sh: add_f(n, sh, 0.0, 0.08, bf16=True))
    add_f(p + "ctx_mix.weight", (len(targets),), 0.25, 0.1)
    for k in ("ctx_norm", "attn_norm", "ffn_norm"): add_f(p + k + ".weight", (D,))
    for k in ("attn_q_norm", "attn_k_norm", "attn_k_ctx_norm"): add_f(p + k + ".weight", (D_h,))
    for k, sh in (("attn_q", (H * D_h, D)), ("attn_k", (H_kv * D_h, D)), ("attn_v", (H_kv * D_h, D)),
                  ("attn_k_ctx", (H_kv * D_h, D)), ("attn_v_ctx", (H_kv * D_h, D)), ("attn_output", (D, H * D_h)),
                  ("ffn_gate", (H_ffn, D)), ("ffn_up", (H_ffn, D)), ("ffn_down", (D, H_ffn))):
      proj(p + k + ".weight", sh)
  return kv, entries

def _spy_logits(vocab_size:int):
  orig, buf = inkling2_mod.sample, Tensor.empty(1, vocab_size, dtype=dtypes.float32).realize()
  def _s(lg:Tensor, temp:Tensor, vs:int, scale:float=1.0, softcap:float=0.0) -> Tensor:
    st = buf.assign(finalize_logits(lg, vs, scale, softcap)[:, :vs]).uop
    return Tensor(orig(lg, temp, vs, scale, softcap).uop.after(st))
  return patch.object(inkling2_mod, "sample", _s), buf

class TestInkling2(unittest.TestCase):
  def test_inkling2_spec_smoke(self):
    kv, _, w_ref = _make_inkling2_entries(np.random.default_rng(42), ctx=16, smoke=True)
    cfg = Inkling2Config.from_kv(kv, w_ref, max_context=16)
    with Context(DEV="CPU"):
      out = inkling2_spec(Tensor([[1, 2, 3, 4]], dtype=dtypes.int32, device="CPU"), w_ref, cfg).numpy()
    self.assertEqual(out.shape, (1, 4, 64))
    self.assertTrue(np.isfinite(out[:, :, :cfg.vocab_size]).all())

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_inkling2_jits_equiv_to_spec(self):
    if _amd_rdna_target() is None: self.skipTest("AMD RDNA3/4 HIP renderer required")
    ctx = 128
    kv, entries, w_ref = _make_inkling2_entries(np.random.default_rng(42), ctx=ctx)
    cfg = Inkling2Config.from_kv(kv, w_ref, max_context=ctx)
    spy, lg_buf = _spy_logits(cfg.vocab_size)
    with patch("tinygrad.llm.model.gguf_parse", return_value=(kv, entries)), spy, Context(SLOP=2):
      model, _ = Transformer.from_gguf("fake.gguf", max_context=ctx)
      assert isinstance(model, LLMRunner)
      self.assertTrue(model.recurrent)
      self.assertEqual((sorted(model.jits), model.ring, len(model.caches)), ([1, 32], 64, 7 * 5))

      # 1) multi-chunk prefill (40 = 32 + 8) + 4 greedy decode steps
      prompt = [int(x) for x in np.random.default_rng(7).integers(0, cfg.vocab_size, size=40)]
      got, checks = list(prompt), []
      gen = model.generate(got, temperature=0.0)
      for i in range(4):
        tok = next(gen)
        checks.append((len(prompt) - 1 + i, tok, lg_buf.numpy()[0].copy()))

      # 2) prefix extension reuse across ring wraparound (44 -> 70 > ring=64)
      self.assertEqual(model.get_start_pos(got + [1]), len(got) - 1)
      ext = [int(x) for x in np.random.default_rng(13).integers(0, cfg.vocab_size, size=26)]
      seq = list(got) + ext
      gen2 = model.generate(seq, temperature=0.0)
      for i in range(3):
        tok = next(gen2)
        checks.append((len(got) + len(ext) - 1 + i, tok, lg_buf.numpy()[0].copy()))

      # 3) divergence -> start_pos == 0 reset must match first run
      self.assertEqual(model.get_start_pos(prompt[:10]), 0)
      reset_toks = list(prompt)
      reset_gen = model.generate(reset_toks, temperature=0.0)
      reset_tok = next(reset_gen)
      reset_lg = lg_buf.numpy()[0].copy()

      # 4) cs=1 sequential stepping from start_pos == 0
      short = prompt[:6]
      self.assertEqual(model.get_start_pos(short), 0)
      cs1_toks = list(short)
      cs1_tok = next(model.generate(cs1_toks, chunk_size=1, temperature=0.0))
      cs1_lg = lg_buf.numpy()[0].copy()

      self.assertTrue(all(j.cnt >= 3 for j in model.jits.values()))

    ref_lg = inkling2_spec(Tensor([seq[:-1]], dtype=dtypes.int32, device="CPU"), w_ref, cfg)[0, :, :cfg.vocab_size].numpy()
    for pos, tok, got_lg in checks:
      atol = max(5e-2, 2.5e-2 * float(np.max(np.abs(ref_lg[pos]))))
      np.testing.assert_allclose(got_lg, ref_lg[pos], rtol=2e-2, atol=atol)
      self.assertLess(float(ref_lg[pos].max() - ref_lg[pos, tok]), 0.05)

    # verify start_pos==0 reset matches spec and first run
    np.testing.assert_allclose(reset_lg, checks[0][2], rtol=1e-5, atol=1e-5)
    self.assertEqual(reset_tok, checks[0][1])

    # verify cs=1 sequential matches spec
    np.testing.assert_allclose(cs1_lg, ref_lg[len(short) - 1], rtol=2e-2, atol=5e-2)
    self.assertLess(float(ref_lg[len(short) - 1].max() - ref_lg[len(short) - 1, cs1_tok]), 0.05)

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_inkling2_dflash_equiv_to_slop1(self):
    if _amd_rdna_target() is None: self.skipTest("AMD RDNA3/4 HIP renderer required")
    ctx, n_draft = 72, 3
    kv, entries, _ = _make_inkling2_entries(np.random.default_rng(11), ctx=ctx, smoke=True)
    dkv, dentries = _make_dflash_entries(np.random.default_rng(17), ctx=ctx, targets=(0, 2, 3))
    prompt = [int(x) for x in np.random.default_rng(23).integers(0, 60, size=56)]
    with Context(DEV="CPU", SLOP=1):
      base_m, _ = Transformer.from_gguf((dict(kv), dict(entries)), max_context=ctx)
      base_gen = base_m.generate(list(prompt), temperature=0.0)
      base_toks = [next(base_gen) for _ in range(12)]
    # Steer markov_w1 -> joint_proj -> markov_w2 to exercise full (n=3), partial (n=1), and zero (n=0) draft acceptance
    V, R, D = 60, 32, 64
    w1, w2, jp = np.zeros((V, R), np.float32), np.zeros((V, R), np.float32), np.zeros((3 * R, 2 * R + 2 * D), np.float32)
    for slot, (src_t, dst_t) in enumerate(((base_toks[0], base_toks[1]), (base_toks[1], base_toks[2]))):
      w1[src_t, slot], jp[2 * R + slot, R + slot], w2[dst_t, slot] = 10.0, 10.0, 80.0
    for nm, arr in (("markov_w1.weight", w1), ("markov_w2.weight", w2), ("joint_proj.weight", jp)):
      u16 = (arr.view(np.uint32) >> 16).astype(np.uint16)
      dentries[nm] = (Tensor(u16.view(np.uint8).reshape(-1), device="CPU"), arr.shape, 30)

    def _trace_spec(m:LLMRunner):
      rec, orig = [], m.spec_jit
      assert orig is not None
      def _wrap(*args):
        res = orig(*args)
        rec.append(tuple(map(int, res.flatten().data())))
        return res
      m.spec_jit = _wrap  # type: ignore[assignment]
      return rec, orig

    with Context(SLOP=2):
      m, _ = Transformer.from_gguf((dict(kv), dict(entries)), max_context=ctx, draft=(dict(dkv), dict(dentries)), n_draft=n_draft)
      assert isinstance(m, LLMRunner) and m.spec_jit is not None
      self.assertEqual((sorted(m.jits), m.ring, len(m.caches)), ([1, 32], 64, 3 * 5 + 2 + 1))
      m.warmup()
      self.assertEqual(m.spec_jit.cnt, 2)
      rec_buf, orig_jit = _trace_spec(m)
      gen = m.generate(list(prompt), temperature=0.0)
      got = [next(gen) for _ in range(12)]
      got_rec = list(rec_buf)
      self.assertGreaterEqual(orig_jit.cnt, 5)
      prev_cnt = orig_jit.cnt
      sgen = m.generate(list(prompt), temperature=0.7)
      samp = [next(sgen) for _ in range(4)]
      self.assertGreater(orig_jit.cnt, prev_cnt)
      self.assertTrue(all(0 <= t < V for t in samp))
    with Context(DEV="CPU", SLOP=1):
      ref_m, _ = Transformer.from_gguf((dict(kv), dict(entries)), max_context=ctx, draft=(dict(dkv), dict(dentries)), n_draft=n_draft)
      ref_rec, _ = _trace_spec(ref_m)
      ref_gen = ref_m.generate(list(prompt), temperature=0.0)
      ref = [next(ref_gen) for _ in range(12)]
    self.assertEqual(got, base_toks)
    self.assertEqual(got, ref)
    self.assertEqual(got_rec, ref_rec)
    self.assertTrue({0, 1, n_draft}.issubset({r[-1] for r in got_rec}), f"expected full/partial/zero acceptance, got {got_rec}")

if __name__ == "__main__":
  unittest.main()
