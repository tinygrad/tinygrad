from __future__ import annotations
import ast, pathlib, tempfile, unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Device, Tensor, UOp, dtypes
from tinygrad.engine.jit import jit_load, jit_save
from tinygrad.helpers import DEV, ansistrip, unwrap
from tinygrad.renderer.cstyle import HIPRenderer
from tinygrad.llm import ops
from tinygrad.llm.model import Transformer
from tinygrad.llm.runner import LLMRunner
from tinygrad.uop.ops import Ops
from slopkernels.models import check_supported, inkling2 as inkling2_mod
from slopkernels.models.dflash import kernels as DK
from slopkernels.models.inkling2 import kernels as IK
from slopkernels.specs.inkling2 import Inkling2Config, inkling2_spec
from slopkernels.specs.ops import finalize_logits
from slopkernels.src.amd_gguf import NVFP4, Q8_0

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
      # Redline #5: captured spec_jit must invoke all DFlash Tier 2 kernels with minimal stray elementwise kernels
      k_names: list[str] = []
      for u in unwrap(orig_jit.captured).src[0].toposort():
        if u.op is Ops.CALL:
          if u.arg and u.arg.hcq: k_names.extend(ansistrip(k[1]) for k in u.arg.hcq.kernels)
          elif u.src and u.src[0].op is Ops.PROGRAM: k_names.append(ansistrip(u.src[0].src[0].arg.name))
      for req in ("dflash_init_draft", "dflash_ctx_mix_norm", "dflash_k_ctx_rope_kv", "dflash_qk_rope_kv", "dflash_res_norm",
                  "dflash_markov_gru", "dflash_markov_w2_sample", "dflash_sample_reduce", "dflash_softmax_from_max",
                  "dflash_verify_stage1", "dflash_verify_stage2", "dflash_verify_sample_part", "dflash_verify_finalize"):
        self.assertIn(req, k_names, f"missing expected DFlash Tier 2 kernel {req}")
      # Redline #6: --export -> SLOP=0 --jit reload roundtrip preserves greedy tokens identically
      with tempfile.TemporaryDirectory() as td:
        fn = pathlib.Path(td) / "inkling2_dflash.safetensors"
        caches = [Tensor(u.storage_base) for u in m.caches]
        meta = {"llm": str((m.max_context, m.n_draft, [(t.shape, t.dtype.name, t.device) for t in caches]))}
        jit_save({**{str(cs): j for cs, j in m.jits.items()}, "spec": orig_jit}, str(fn), meta, refs={"caches": caches})
        with Context(SLOP=0):
          max_ctx_l, n_draft_l, c_specs = ast.literal_eval(meta["llm"])
          new_caches = [Tensor.zeros(*sh, dtype=getattr(dtypes, dt), device=d).realize() for sh, dt, d in c_specs]
          jits_l = jit_load(str(fn), refs={"caches": new_caches})
          spec_l = jits_l.pop("spec", None)
          loaded = LLMRunner({int(cs): j for cs, j in jits_l.items()}, {"jit": Tensor(fn)}, max_ctx_l,
                             recurrent=True, caches=new_caches, spec_jit=spec_l, n_draft=n_draft_l, vocab_size=V)
          lgen = loaded.generate(list(prompt), temperature=0.0)
          loaded_toks = [next(lgen) for _ in range(12)]
      self.assertEqual(loaded_toks, got)
    with Context(DEV="CPU", SLOP=1):
      ref_m, _ = Transformer.from_gguf((dict(kv), dict(entries)), max_context=ctx, draft=(dict(dkv), dict(dentries)), n_draft=n_draft)
      ref_rec, _ = _trace_spec(ref_m)
      ref_gen = ref_m.generate(list(prompt), temperature=0.0)
      ref = [next(ref_gen) for _ in range(12)]
    self.assertEqual(got, base_toks)
    self.assertEqual(got, ref)
    self.assertEqual(got_rec, ref_rec)
    self.assertTrue({0, 1, n_draft}.issubset({r[-1] for r in got_rec}), f"expected full/partial/zero acceptance, got {got_rec}")

  def test_capability_driven_draft_dispatch(self):
    with patch("tinygrad.llm.ops.amd_target", return_value=(11, 0, 0)):
      check_supported("inkling2_loop", "AMD", draft=True)
      with self.assertRaises(NotImplementedError): check_supported("qwen35", "AMD", draft=True)
      with self.assertRaises(NotImplementedError): check_supported("deepseek41", "AMD", draft=True)
    with patch("tinygrad.llm.ops.amd_target", return_value=(9, 4, 2)):
      check_supported("deepseek41", "AMD", draft=False)
      with self.assertRaises(RuntimeError): check_supported("inkling2_loop", "AMD", draft=True)

  def test_dflash_independent_output_vocab_padding(self):
    from slopkernels.models.dflash import DFlashDrafter
    kv, entries, _ = _make_inkling2_entries(np.random.default_rng(5), ctx=32, smoke=True)
    dkv, dentries = _make_dflash_entries(np.random.default_rng(6), ctx=32, targets=(0, 2, 3))
    V, PV, D, n_draft = 60, 64, 64, 3
    with Context(DEV="CPU"):
      weights: dict[str, Tensor] = {
        "token_embd.weight": Tensor.zeros(PV, D, device="CPU"),
        "output.weight": Tensor.zeros(PV, D, device="CPU"),
        "dflash.output.weight": Tensor.zeros(V, D, device="CPU"),
      }
      for k, (raw, sh, _) in dentries.items(): weights["dflash." + k] = Tensor.zeros(*sh, device="CPU")
      dr = DFlashDrafter({**kv, **dkv}, weights, vocab_size=V, max_context=32, cs_list=(1,), flen=32, max_phys=32, n_draft=n_draft)
      self.assertEqual(dr.padded_vocab, V)
      out = dr.verify(Tensor.zeros(1, n_draft + 1, PV, device="CPU"), Tensor.zeros(1, n_draft, V, device="CPU"),
                      Tensor.zeros(1, n_draft + 1, dtype=dtypes.int32, device="CPU"), Tensor([0.0], device="CPU"))
      self.assertEqual(out.shape, (1, n_draft + 2))

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "requires real AMD execution")
  def test_dflash_and_small_batch_kernels_l1(self):
    if _amd_rdna_target() is None: self.skipTest("AMD RDNA3/4 HIP renderer required")
    dev, rng = Tensor.empty(1).device, np.random.default_rng(314)
    assert isinstance(dev, str)
    def alloc(sh:tuple[int, ...], dt=dtypes.float32) -> UOp: return UOp.alloc(sh, dt, device=dev)

    # 1) DFlash ctx_mix_norm: mixed f32/f16/bf16 + NaN padded slots + negative start_pos guard
    D, T_pad, m_len = 64, 4, 8
    h0 = rng.normal(0, 0.5, (1, T_pad, D)).astype(np.float32)
    h0[0, 2:] = np.nan
    h1 = rng.normal(0, 0.5, (1, T_pad, D)).astype(np.float16)
    h1[0, 2:] = np.nan
    mix0, mix1 = Tensor([0.6, 0.4], device=dev).realize(), Tensor([0.3, 0.7], device=dev).realize()
    nw0, nw1 = Tensor(np.ones(D, np.float32), device=dev).realize(), Tensor(np.ones(D, np.float32), device=dev).realize()
    m_cache = Tensor(np.full((1, 1, 1, m_len, D), 7.0, np.float16), device=dev).realize()
    h0_t, h1_t = Tensor(h0, device=dev).realize(), Tensor(h1, device=dev).realize()
    k_cm = DK.ctx_mix_norm(D, T_pad, 2, 1, m_len, m_ring=False, eps=1e-6,
                           h_dts=(dtypes.float32, dtypes.half), mix_dts=(dtypes.float32, dtypes.float32),
                           norm_dts=(dtypes.float32, dtypes.float32))
    ctx0, m_upd = ops.run_uop(k_cm, (alloc((1, T_pad, D)), m_cache), h0_t, h1_t, mix0, mix1, nw0, nw1, -1, 2)
    ctx0_np, m_np = ctx0.numpy(), m_upd.numpy()
    self.assertTrue(np.isfinite(ctx0_np).all())
    self.assertTrue(np.allclose(ctx0_np[0, 2:], 0.0))
    self.assertTrue(np.allclose(m_np[0, 0, 0, m_len - 1], 7.0))  # negative start_pos must not clobber slot m_len-1

    # 2) DFlash markov_gru: OOB prev_tok (-1 and V) & anchor_pos=0 must produce finite outputs
    R, V = 32, 48
    st_in = Tensor(rng.normal(0, 0.2, (1, R)).astype(np.float32), device=dev).realize()
    h_mk = Tensor(rng.normal(0, 0.2, (1, 2, D)).astype(np.float32), device=dev).realize()
    w1 = Tensor(rng.normal(0, 0.1, (V, R)).astype(np.float32), device=dev).cast(dtypes.bfloat16).contiguous().realize()
    jpw = Tensor(rng.normal(0, 0.05, (3 * R, 2 * R + 2 * D)).astype(np.float32), device=dev).cast(dtypes.bfloat16).contiguous().realize()
    jpb = Tensor(np.zeros(3 * R, np.float32), device=dev).realize()
    k_gru = DK.markov_gru(R, D, V, m_len, 2, k_idx=0, w1_dt=w1.dtype, jp_dt=jpw.dtype, jb_dt=jpb.dtype, h_dt=h_mk.dtype, ctx_dt=m_cache.dtype)
    for bad_tok in (-1, V):
      s_out, m_out = ops.run_uop(k_gru, (alloc((1, R)), alloc((1, R))),
                                 st_in, Tensor([bad_tok], dtype=dtypes.int32, device=dev).realize(), h_mk, m_cache, w1, jpw, jpb, 0)
      self.assertTrue(np.isfinite(s_out.numpy()).all() and np.isfinite(m_out.numpy()).all())

    # 3) DFlash verify_* OOB draft token (-1, V) + mismatched lg_pv/dp_pv + temp=1.0 statistical rejection sampling check
    V_tok, PV, DP_PV, chunks = 4, 64, V, 4
    lg_np = np.full((1, V_tok, PV), -5.0, np.float32)
    lg_np[0, 0, 5], lg_np[0, 1, 7], lg_np[0, 2, 9], lg_np[0, 3, 11] = 8.0, 8.0, 8.0, 8.0
    dp_np = np.full((1, V_tok - 1, DP_PV), 1.0 / V, np.float32)
    lg_t, dp_t = Tensor(lg_np, device=dev).realize(), Tensor(dp_np, device=dev).realize()
    tok_oob = Tensor([[0, -1, V, 9]], dtype=dtypes.int32, device=dev).realize()
    t0 = Tensor([0.0], dtype=dtypes.float32, device=dev).realize()
    sd, ct = Tensor._next_counter(dev, 1)
    cm, cs, cgi = ops.run_uop(DK.verify_stage1(V_tok, V, PV, chunks, scale=1.0, softcap=0.0, lg_dt=dtypes.float32),
                              (alloc((V_tok, chunks)), alloc((V_tok, chunks)), alloc((V_tok, chunks), dtypes.int32)), lg_t, t0)
    rm, rs, gt = ops.run_uop(DK.verify_stage2(V_tok, chunks), (alloc((V_tok,)), alloc((V_tok,)), alloc((V_tok,), dtypes.int32)), cm, cs, cgi)
    csv, csi = ops.run_uop(DK.verify_sample_part(V_tok, V, PV, DP_PV, chunks, scale=1.0, softcap=0.0, lg_dt=dtypes.float32, dp_dt=dtypes.float32),
                           (alloc((V_tok, chunks)), alloc((V_tok, chunks), dtypes.int32)), lg_t, dp_t, rm, rs, t0, sd, ct)
    (vout,) = ops.run_uop(DK.verify_finalize(V_tok, V, PV, DP_PV, chunks, scale=1.0, softcap=0.0, lg_dt=dtypes.float32, dp_dt=dtypes.float32),
                          (alloc((1, V_tok + 1), dtypes.int32),), tok_oob, lg_t, dp_t, rm, rs, gt, csv, csi, t0, sd, ct)
    self.assertEqual(vout.numpy()[0].tolist(), [5, 7, 9, 11, 0])
    # Stochastic temp=1.0 rejection sampling statistical check (tp=[0.25, 0.75], dp=[0.75, 0.25], draft tok=0 -> P(accept)=1/3, reject->1)
    lg_st = np.full((1, V_tok, PV), -30.0, np.float32)
    lg_st[0, :, 0], lg_st[0, :, 1] = np.log(0.25), np.log(0.75)
    dp_st = np.zeros((1, V_tok - 1, DP_PV), np.float32)
    dp_st[0, :, 0], dp_st[0, :, 1] = 0.75, 0.25
    lg_st_t, dp_st_t = Tensor(lg_st, device=dev).realize(), Tensor(dp_st, device=dev).realize()
    tok_st = Tensor([[0, 0, 0, 0]], dtype=dtypes.int32, device=dev).realize()
    t1 = Tensor([1.0], dtype=dtypes.float32, device=dev).realize()
    cm1, cs1, cgi1 = ops.run_uop(DK.verify_stage1(V_tok, V, PV, chunks, scale=1.0, softcap=0.0, lg_dt=dtypes.float32),
                                 (alloc((V_tok, chunks)), alloc((V_tok, chunks)), alloc((V_tok, chunks), dtypes.int32)), lg_st_t, t1)
    rm1, rs1, gt1 = ops.run_uop(DK.verify_stage2(V_tok, chunks),
                                (alloc((V_tok,)), alloc((V_tok,)), alloc((V_tok,), dtypes.int32)), cm1, cs1, cgi1)
    Tensor.realize(rm1, rs1, gt1)
    acc0 = 0
    for _ in range(96):
      sd1, ct1 = Tensor._next_counter(dev, 1)
      csv1, csi1 = ops.run_uop(DK.verify_sample_part(V_tok, V, PV, DP_PV, chunks, scale=1.0, softcap=0.0, lg_dt=dtypes.float32, dp_dt=dtypes.float32),
                               (alloc((V_tok, chunks)), alloc((V_tok, chunks), dtypes.int32)), lg_st_t, dp_st_t, rm1, rs1, t1, sd1, ct1)
      (vo1,) = ops.run_uop(DK.verify_finalize(V_tok, V, PV, DP_PV, chunks, scale=1.0, softcap=0.0, lg_dt=dtypes.float32, dp_dt=dtypes.float32),
                           (alloc((1, V_tok + 1), dtypes.int32),), tok_st, lg_st_t, dp_st_t, rm1, rs1, gt1, csv1, csi1, t1, sd1, ct1)
      r0 = vo1.numpy()[0]
      self.assertIn(int(r0[0]), (0, 1))
      if int(r0[0]) == 0: acc0 += 1
    self.assertTrue(0.12 <= acc0 / 96.0 <= 0.55, f"unexpected rejection-sampling P(tok0)={acc0/96.0:.3f} (expected ~0.333)")

    # 4) Inkling2 small-batch SDOT4 (Q8_0 steps=1 at D=256, NVFP4 guard_vg at D=1152) + route OOB/dup + conv NaN guard
    def pack_q8(w_f32:np.ndarray) -> tuple[np.ndarray, np.ndarray]:
      blk = w_f32.reshape(-1, 32)
      sc = np.where((am := np.max(np.abs(blk), axis=1, keepdims=True)) > 0, am / 127.0, 0.0).astype(np.float16)
      sc32 = sc.astype(np.float32)
      q = np.where(sc32 > 0, np.round(blk / np.where(sc32 > 0, sc32, 1.0)), 0).clip(-127, 127).astype(np.int8)
      raw = np.zeros((blk.shape[0], 34), dtype=np.uint8)
      raw[:, :2] = sc.view(np.uint8)
      raw[:, 2:] = q.view(np.uint8)
      return raw.reshape(-1), (q.astype(np.float32) * sc32).reshape(w_f32.shape)

    def pack_nvfp4(shape:tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
      lut = np.array([0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.], np.float32)
      n64 = int(np.prod(shape)) // 64
      idx = rng.integers(0, 16, size=(n64, 4, 16), dtype=np.uint8)
      sc_m = rng.integers(0, 8, size=(n64, 4), dtype=np.uint8)
      raw = np.zeros((n64, 36), dtype=np.uint8)
      raw[:, :4] = (7 << 3) | sc_m
      for sb in range(4): raw[:, 4 + sb * 8:4 + (sb + 1) * 8] = idx[:, sb, :8] | (idx[:, sb, 8:] << 4)
      return raw.reshape(-1), (lut[idx] * (1.0 + sc_m.astype(np.float32) / 8.0)[:, :, None]).reshape(shape)

    for qt, Ds, Hs, Es, Ks in ((Q8_0, 256, 256, 6, 2), (NVFP4, 1152, 1152, 4, 2)):
      x_np = rng.normal(0, 0.04, (1, 4, Ds)).astype(np.float32)
      sel_np = np.array([[[1, 1], [1, 2], [-1, Es], [0, 2]]], dtype=np.int32)  # duplicate + OOB + padded vtok=3
      sc_np = rng.uniform(0.5, 1.5, (Es,)).astype(np.float32)
      if qt == Q8_0:
        gu_raw, gu_deq = pack_q8(rng.normal(0, 0.1, (Es, 2 * Hs, Ds)).astype(np.float32))
        dn_raw, dn_deq = pack_q8(rng.normal(0, 0.1, (Es, Ds, Hs)).astype(np.float32))
      else:
        gu_raw, gu_deq = pack_nvfp4((Es, 2 * Hs, Ds))
        dn_raw, dn_deq = pack_nvfp4((Es, Ds, Hs))
      lut_t = Tensor(ops._iq_lut(qt, dev)).realize()
      x_t, sel_t, sc_t = (Tensor(a, device=dev).realize() for a in (x_np, sel_np, sc_np))
      gu_t, dn_t = Tensor(gu_raw, device=dev).realize(), Tensor(dn_raw, device=dev).realize()
      M_m = 4 * Ks
      t_exp, t_cnt, t_toks, t_slots, n_tot = ops.run_uop(
        IK.moe_route_small(Es, Ks, 4),
        (alloc((M_m,), dtypes.int32), alloc((M_m,), dtypes.int32),
         alloc((M_m, 4), dtypes.int32), alloc((M_m, 4), dtypes.int32), alloc((1,), dtypes.int32)), sel_t, 3)
      self.assertEqual(int(n_tot.numpy()[0]), 2)  # only experts 1 (3 hits) and 2 (1 hit) in valid tokens 0..2
      xq, xds = ops.run_uop(IK.quant_q8_1(4, Ds, x_dt=dtypes.float32),
                            (alloc((4, Ds // 32, 8), dtypes.uint32), alloc((4, Ds // 32, 3))), x_t)
      (act,) = ops.run_uop(IK.moe_gate_up_situ_sdot4(Hs, Ds, qt, len(gu_raw), 4, Ks, Es,
                                                     has_scale=True, situ_beta=10.0, situ_lin_beta=20.0, sc_dt=dtypes.float32),
                           (alloc((1, 4, Ks, Hs)),), gu_t, xq, xds, lut_t, t_exp, t_cnt, t_toks, t_slots, n_tot, sc_t)
      aq, ads = ops.run_uop(IK.quant_q8_1(M_m, Hs, x_dt=dtypes.float32),
                            (alloc((M_m, Hs // 32, 8), dtypes.uint32), alloc((M_m, Hs // 32, 3))), act)
      (dn,) = ops.run_uop(IK.moe_down_sdot4(Ds, Hs, qt, len(dn_raw), 4, Ks, Es),
                          (alloc((1, 4, Ks, Ds)),), dn_t, aq, ads, lut_t, t_exp, t_cnt, t_slots, n_tot)
      # Verify parallel T_pad-wave moe_down_conv_res ignores OOB sel (-1, Es) and padded tok 3 (even with NaN in unrouted slots)
      pr_t = Tensor(np.full((1, 4, Ks), 0.5, np.float32), device=dev).realize()
      wc_t = Tensor(rng.normal(0, 0.1, (Ds, 3)).astype(np.float32), device=dev).realize()
      st_c = Tensor.zeros(1, 8, Ds, device=dev).realize()
      y_c, _ = ops.run_uop(IK.moe_down_conv_res(Ds, 3, 4, 8, K_exp=Ks, E=Es, add_res=True, has_scale=True,
                                                in_dt=dtypes.float32, w_dt=dtypes.float32, x_dt=dtypes.float32,
                                                prob_dt=dtypes.float32, sc_dt=dtypes.float32),
                           (alloc((1, 4, Ds)), st_c), dn, wc_t, x_t, sel_t, pr_t, sc_t, 0, 3)
      dn_np, y_np = dn.numpy(), y_c.numpy()
      self.assertTrue(np.isfinite(y_np).all() and np.allclose(y_np[0, 3], 0.0))
      for ti, ki in ((0, 0), (0, 1), (1, 0), (1, 1)):
        e = int(sel_np[0, ti, ki])
        g = (x_np[0, ti] @ gu_deq[e, :Hs].T) * sc_np[e]
        u = (x_np[0, ti] @ gu_deq[e, Hs:].T) * sc_np[e]
        a_ref = np.tanh(g / 10.0) * 10.0 * (1.0 / (1.0 + np.exp(-g))) * np.tanh(u / 20.0) * 20.0
        d_ref = a_ref @ dn_deq[e].T
        cos = float(np.sum(dn_np[0, ti, ki] * d_ref) / (np.linalg.norm(dn_np[0, ti, ki]) * np.linalg.norm(d_ref)))
        self.assertGreater(cos, 0.998, f"qt={qt} D={Ds} tok={ti} k={ki} cos={cos}")

    # 5) sdot4_gemv_preq single & dual at D=1152 (guard_vg=True, lk=16)
    Ds2, Ns2 = 1152, 256
    x2 = rng.normal(0, 0.2, (1, 4, Ds2)).astype(np.float32)
    w0r, w0d = pack_q8(rng.normal(0, 0.1, (Ns2, Ds2)).astype(np.float32))
    w1r, w1d = pack_q8(rng.normal(0, 0.1, (Ns2, Ds2)).astype(np.float32))
    lut8 = Tensor(ops._iq_lut(Q8_0, dev)).realize()
    xq2, xds2 = ops.run_uop(IK.quant_q8_1(4, Ds2, x_dt=dtypes.float32),
                            (alloc((4, Ds2 // 32, 8), dtypes.uint32), alloc((4, Ds2 // 32, 3))), Tensor(x2, device=dev).realize())
    o0, o1 = ops.run_uop(IK.sdot4_gemv_preq(Ns2, Ds2, Q8_0, len(w0r), 4, dual=True, qt1=Q8_0, raw_bytes1=len(w1r)),
                         (alloc((1, 4, Ns2)), alloc((1, 4, Ns2))),
                         Tensor(w0r, device=dev).realize(), Tensor(w1r, device=dev).realize(), xq2, xds2, lut8, lut8)
    for got_o, ref_o in ((o0.numpy(), x2 @ w0d.T), (o1.numpy(), x2 @ w1d.T)):
      cos = float(np.sum(got_o * ref_o) / (np.linalg.norm(got_o) * np.linalg.norm(ref_o)))
      self.assertGreater(cos, 0.999)

if __name__ == "__main__":
  unittest.main()
