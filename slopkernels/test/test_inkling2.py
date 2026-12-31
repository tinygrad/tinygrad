from __future__ import annotations
import ast, concurrent.futures, pathlib, re, subprocess, tempfile, unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Device, Tensor, UOp, dtypes, nn
from tinygrad.codegen import to_program
from tinygrad.engine.jit import jit_load, jit_save
from tinygrad.helpers import DEV, ansistrip, unwrap
from tinygrad.llm import ops
from tinygrad.llm.gguf import gguf_copy, gguf_shard
from tinygrad.llm.model import Transformer
from tinygrad.llm.runner import LLMRunner
from tinygrad.renderer import Estimates
from tinygrad.renderer.cstyle import HIPRenderer
from tinygrad.uop.ops import KernelInfo, Ops
from tinygrad.uop.uir import parse_uir, render_uir
from slopkernels.models import inkling2 as inkling2_mod
from slopkernels.models.inkling2 import kernels as IK
from slopkernels.specs.inkling2 import Inkling2Config, inkling2_spec
from slopkernels.specs.ops import finalize_logits

def _amd_rdna_target() -> tuple[int, ...]|None:
  dev = Tensor.empty(1).device
  if not isinstance(dev, str) or dev.split(":")[0] != "AMD": return None
  t = getattr(Device[dev], "target", None)
  return t if t is not None and t[0] in (11, 12) and isinstance(Device[dev].renderer, HIPRenderer) else None

def _jit_kernel_names(jit) -> list[str]:
  names: list[str] = []
  for u in unwrap(jit.captured).src[0].toposort():
    if u.op is Ops.CALL:
      if u.arg and u.arg.hcq: names.extend(ansistrip(k[1]) for k in u.arg.hcq.kernels)
      elif u.src and u.src[0].op is Ops.PROGRAM: names.append(ansistrip(u.src[0].src[0].arg.name))
  return names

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

  def test_gguf_zero_copy_weights(self):
    if _amd_rdna_target() is None: self.skipTest("AMD RDNA3/4 HIP renderer required")
    kv, entries, _ = _make_inkling2_entries(np.random.default_rng(42), ctx=32, smoke=True)
    gguf_copy(entries)
    gguf_bufs = {e[0].uop.storage_base for e in entries.values()}
    dev = Tensor.empty(1).device
    assert isinstance(dev, str)
    sd = gguf_shard(entries, (dev,))
    sd = {k: v.cast("float16") if dtypes.is_float(v.dtype) and not k.endswith(".scale") else v for k, v in sd.items()}
    with Context(SLOP=2):
      runner = inkling2_mod.build(kv, sd, max_context=32, chunk_sizes=())
    non_packed = [(k, w.contiguous()) for k, w in runner.weights.items()
                  if not k.endswith(("token_embd.weight", "output.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
                                     "attn_gate.weight", "attn_output.weight", "attn_rel.weight", "exps.weight"))]
    Tensor.realize(*(w for _, w in non_packed))
    for k, w in non_packed:
      self.assertIn(w.uop.storage_base, gguf_bufs, f"{k} lost GGUF storage_base ref")
    self.assertGreater(len(non_packed), 20)

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_inkling2_jits_equiv_to_spec(self):
    if (tgt := _amd_rdna_target()) is None: self.skipTest("AMD RDNA3/4 HIP renderer required")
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

      # 5) Redline #5: captured JIT kernel name audit
      dec_names, pf_names = _jit_kernel_names(model.jits[1]), _jit_kernel_names(model.jits[32])
      for req in ("embd_norm", "dual_quant_gemv", "inkling2_res_mix_norm", "inkling2_rms_norm_multi",
                  "inkling2_qkv_conv_clip_kv", "inkling2_moe_down_conv_res", "inkling2_moe_sigmoid_topk",
                  "inkling2_moe_situ_scale", "inkling2_rel_clip_bias", "inkling2_attn_gate",
                  "inkling2_loop_ctrl_down", "inkling2_loop_ctrl_update"):
        self.assertIn(req, dec_names, f"missing {req} in decode JIT")
      for req in ("embd_norm", "inkling2_dense_gemm_wmma", "inkling2_res_mix_norm", "inkling2_rms_norm_multi",
                  "inkling2_qkv_conv_clip_kv", "inkling2_moe_down_conv_res", "inkling2_moe_sigmoid_topk",
                  "inkling2_moe_situ_scale", "inkling2_rel_clip_bias", "inkling2_attn_gate",
                  "inkling2_loop_ctrl_down", "inkling2_loop_ctrl_update"):
        self.assertIn(req, pf_names, f"missing {req} in prefill JIT")
      stray_dec = [n for n in dec_names if n == "E" or n.startswith("E_")]
      self.assertLessEqual(len(stray_dec), 4, f"too many stray E_* in decode JIT: {len(stray_dec)} ({stray_dec[:10]})")

      # 6) Redline #6: jit_save / jit_load round-trip (SLOP=0 reload parity)
      with tempfile.TemporaryDirectory() as td:
        fn = pathlib.Path(td) / "inkling2.safetensors"
        caches = [Tensor(u.storage_base) for u in model.caches]
        meta = {"llm": str((model.max_context, model.sw, model.ring, model.recurrent, model.n_draft,
                            [(t.shape, t.dtype.name, t.device) for t in caches]))}
        jit_save({str(cs): j for cs, j in model.jits.items()}, str(fn), meta, refs={"caches": caches})
        max_ctx, sw_m, ring_m, rec_m, n_dr, shapes = ast.literal_eval(nn.state.safe_load_metadata(fn)[2]["__metadata__"]["llm"])
        new_caches = [Tensor.zeros(sh, dtype=dt, device=dev) for sh, dt, dev in shapes]
        with Context(SLOP=0):
          jits = jit_load(str(fn), refs={"caches": new_caches})
          loaded = LLMRunner({int(cs): j for cs, j in jits.items()}, {"jit": Tensor(fn)}, max_ctx, sw_m, ring_m,
                             recurrent=rec_m, caches=new_caches, n_draft=n_dr, vocab_size=cfg.vocab_size)
          loaded_gen = loaded.generate(list(prompt), temperature=0.0)
          loaded_toks = [next(loaded_gen) for _ in range(4)]
        self.assertEqual(loaded_toks, [c[1] for c in checks[:4]])

    ref_lg = inkling2_spec(Tensor([seq[:-1]], dtype=dtypes.int32, device="CPU"), w_ref, cfg)[0, :, :cfg.vocab_size].numpy()
    for pos, tok, got_lg in checks:
      self.assertTrue(np.isfinite(got_lg).all())
      if tgt[0] == 12:
        cos = float(np.dot(got_lg, ref_lg[pos]) / (np.linalg.norm(got_lg) * np.linalg.norm(ref_lg[pos]) + 1e-12))
        self.assertGreater(cos, 0.99)
        self.assertLess(float(ref_lg[pos].max() - ref_lg[pos, tok]), 1.5)
      else:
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

class TestInkling2L1Kernels(unittest.TestCase):
  def _require_rdna(self) -> tuple[str, int]:
    if (tgt := _amd_rdna_target()) is None: self.skipTest("AMD RDNA3/4 HIP renderer required")
    dev = Tensor.empty(1).device
    assert isinstance(dev, str)
    return dev, tgt[0]

  def test_run_uop_mismatch_and_assert_guards(self):
    dev, arch = self._require_rdna()
    k = IK.attn_gate_static(2, 64, 4, attn_dt=dtypes.float32, gate_dt=dtypes.float32, out_dt=dtypes.half)
    with self.assertRaises(AssertionError):
      ops.run_uop(k, (UOp.alloc((1, 4, 128), dtypes.half, device=dev),),
                  Tensor.zeros(1, 2, 4, 64, dtype=dtypes.half, device=dev),
                  Tensor.zeros(1, 4, 128, dtype=dtypes.float32, device=dev), 4)
    with self.assertRaises(AssertionError):
      ops.run_uop(k, (UOp.alloc((1, 4, 128), dtypes.half, device=dev),),
                  Tensor.zeros(1, 2, 4, 64, dtype=dtypes.float32, device=dev),
                  Tensor.zeros(1, 4, 64, dtype=dtypes.float32, device=dev), 4)
    with self.assertRaises(AssertionError):
      IK.moe_sigmoid_topk(4, 8, 2, has_bias=False, routed_scale=2.0, lg_dt=dtypes.float32)
    with self.assertRaises(AssertionError):
      IK.dense_gemm_wmma(8, 24, 64, arch=arch, x_dt=dtypes.half, w_dt=dtypes.half)
    with self.assertRaises(AssertionError):
      IK.qkv_conv_clip_kv(2, 1, 128, 16, 4, 64, 20, ring=False, is_swa=True, has_taps=False, qk_clip=22.6, eps=1e-6,
                          log_floor=4, log_alpha=0.1, q_dt=dtypes.float32, k_dt=dtypes.float32, v_dt=dtypes.float32,
                          qc_dt=dtypes.half, wk_dt=dtypes.half, wv_dt=dtypes.half)
    with self.assertRaises(AssertionError):
      IK.res_mix_norm(64, 4, 2, 1, has_qw=True, has_norm=False, last_only=False, eps=1e-6,
                      x_dts=(dtypes.float32,) * 2, qw_dt=None, wn_dts=(), out_dt=dtypes.float32)

  def test_compile_elf_and_uir_audit(self):
    dev, arch = self._require_rdna()
    ren, comp = Device[dev].renderer, Device[dev].compiler
    readobj, objdump = "/usr/lib/llvm-20/bin/llvm-readobj", "/usr/lib/llvm-20/bin/llvm-objdump"
    has_llvm = pathlib.Path(readobj).exists() and pathlib.Path(objdump).exists()
    # 1) Instant to_program + 48-slot parse_uir paren-depth audit at real Inkling2 dims (D=2304, T_pad=256)
    slot_ks = [
      IK.dense_gemm_wmma(256, 128, 2304, arch=arch, x_dt=dtypes.float32, w_dt=dtypes.float32),
      IK.dense_gemm_wmma(256, 24, 2304, arch=arch, x_dt=dtypes.float32, w_dt=dtypes.bfloat16, transpose_out=True),
      IK.res_mix_norm(2304, 256, 5, 3, has_qw=True, has_norm=True, last_only=False, eps=1e-6,
                      x_dts=(dtypes.float32,) * 5, qw_dt=dtypes.half, wn_dts=(dtypes.half,) * 3, out_dt=dtypes.float32),
      IK.rms_norm_multi(2304, 256, 3, eps=1e-6, shared_w=False, x_dts=(dtypes.float32,) * 3,
                        w_dts=(dtypes.half,) * 3, out_dt=dtypes.float32),
      IK.qkv_conv_clip_kv(24, 8, 128, 4, 256, 2048, 259, ring=False, is_swa=False, has_taps=True, qk_clip=22.6, eps=1e-6,
                          log_floor=4, log_alpha=0.1, q_dt=dtypes.float32, k_dt=dtypes.float32, v_dt=dtypes.float32,
                          qc_dt=dtypes.half, wk_dt=dtypes.half, wv_dt=dtypes.half, tk_dt=dtypes.float32, tv_dt=dtypes.float32),
      IK.moe_down_conv_res(2304, 4, 256, 259, K_exp=8, E=128, add_res=True, has_scale=True,
                           in_dt=dtypes.float32, w_dt=dtypes.half, x_dt=dtypes.float32, prob_dt=dtypes.float32, sc_dt=dtypes.float32),
      IK.moe_sigmoid_topk(128, 8, 256, has_bias=True, routed_scale=2.0, lg_dt=dtypes.float32, bias_dt=dtypes.half),
      IK.moe_situ_scale(1152, 8, 128, 256, has_scale=True, situ_beta=4.0, situ_lin_beta=25.0, gu_dt=dtypes.float32, sc_dt=dtypes.float32),
      IK.rel_clip_bias(24, 16, 1024, 256, arch=arch, is_swa=False, rel_clip=8.0, log_floor=4, log_alpha=0.1,
                       rel_dt=dtypes.float32, clip_dt=dtypes.float32, bias_dt=dtypes.float32),
      IK.attn_gate_static(24, 128, 256, attn_dt=dtypes.float32, gate_dt=dtypes.float32, out_dt=dtypes.float32),
      IK.loop_ctrl_down(2304, 64, 256, arch=arch, h_stride=3, h_off=0, m_stride=4, m_off=0, eps=1e-6,
                        h_dt=dtypes.float32, m_dt=dtypes.float32, w_dt=dtypes.float32),
      IK.loop_ctrl_update(2304, 64, 256, arch=arch, h_stride=3, h_off=0, m_stride=4, m_off=0,
                          h_dt=dtypes.float32, m_dt=dtypes.float32, z_dt=dtypes.float32, wf_dt=dtypes.float32, wg_dt=dtypes.float32),
    ]
    slot_prgs = [to_program(k, ren) for k in slot_ks]
    slot_ests = [p.src[0].arg.estimates for p in slot_prgs]
    for est in slot_ests:
      self.assertIsInstance(est.ops, int)
      self.assertIsInstance(est.lds, int)
      self.assertIsInstance(est.mem, int)
    tot = Estimates()
    for _ in range(48):
      for est in slot_ests: tot = (tot + est).simplify()
    uir_txt = render_uir(UOp.sink(arg=KernelInfo("inkling2_48slots", estimates=tot)), color=False)
    depth = max_d = 0
    for ch in uir_txt:
      if ch == "(":
        depth += 1
        max_d = max(max_d, depth)
      elif ch == ")": depth -= 1
    self.assertLessEqual(max_d, 200, f"parse_uir paren depth {max_d} > 200")
    self.assertEqual(parse_uir(uir_txt).arg.estimates, tot)

    # 2) Full ELF audit (0 spills, LDS <= 64KB, 0 narrow-EXEC wave ops) on all 12 real-dim slot kernels + edge-case variants (including MOCK!)
    extra_ks = [
      IK.res_mix_norm(256, 1, 1, 1, has_qw=False, has_norm=True, last_only=False, eps=1e-6,
                      x_dts=(dtypes.float32,), qw_dt=None, wn_dts=(dtypes.float32,), out_dt=dtypes.float32),
      IK.res_mix_norm(256, 32, 2, 1, has_qw=True, has_norm=True, last_only=True, eps=1e-6,
                      x_dts=(dtypes.float32,) * 2, qw_dt=dtypes.float32, wn_dts=(dtypes.float32,), out_dt=dtypes.float32),
      IK.rms_norm_multi(256, 1, 3, eps=1e-6, shared_w=True, x_dts=(dtypes.float32,) * 3,
                        w_dts=(dtypes.float32,), out_dt=dtypes.float32),
      IK.qkv_conv_clip_kv(4, 2, 128, 8, 32, 128, 39, ring=False, is_swa=False, has_taps=True, qk_clip=22.6, eps=1e-6,
                          log_floor=4, log_alpha=0.1, q_dt=dtypes.float32, k_dt=dtypes.float32, v_dt=dtypes.float32,
                          qc_dt=dtypes.float32, wk_dt=dtypes.float32, wv_dt=dtypes.float32, tk_dt=dtypes.float32, tv_dt=dtypes.float32),
      IK.qkv_conv_clip_kv(4, 2, 256, 4, 32, 128, 35, ring=True, is_swa=True, has_taps=False, qk_clip=22.6, eps=1e-6,
                          log_floor=4, log_alpha=0.1, q_dt=dtypes.float32, k_dt=dtypes.float32, v_dt=dtypes.float32,
                          qc_dt=dtypes.float32, wk_dt=dtypes.float32, wv_dt=dtypes.float32),
      IK.moe_down_conv_res(256, 4, 1, 35, K_exp=0, E=0, add_res=False, has_scale=False, in_dt=dtypes.float32, w_dt=dtypes.float32),
      IK.rel_clip_bias(4, 16, 64, 1, arch=arch, is_swa=True, rel_clip=8.0, log_floor=4, log_alpha=0.1,
                       rel_dt=dtypes.float32, clip_dt=dtypes.float32, bias_dt=dtypes.float32),
      IK.loop_ctrl_down(256, 32, 1, arch=arch, h_stride=1, h_off=0, m_stride=4, m_off=3, eps=1e-6,
                        h_dt=dtypes.float32, m_dt=dtypes.float32, w_dt=dtypes.float32),
      IK.loop_ctrl_update(256, 32, 1, arch=arch, h_stride=1, h_off=0, m_stride=4, m_off=3,
                          h_dt=dtypes.float32, m_dt=dtypes.float32, z_dt=dtypes.float32, wf_dt=dtypes.float32, wg_dt=dtypes.float32),
    ]
    prgs = slot_prgs + [to_program(k, ren) for k in extra_ks]

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
      elfs = list(ex.map(lambda p: comp.compile_cached(p.src[2].arg), prgs))
    with tempfile.TemporaryDirectory() as td:
      eps: list[tuple[str, str]] = []
      for idx, (prg, elf) in enumerate(zip(prgs, elfs)):
        if not has_llvm: continue
        ep = str(pathlib.Path(td) / f"k{idx}.elf")
        pathlib.Path(ep).write_bytes(elf)
        eps.append((prg.src[0].arg.name, ep))
      if eps:
        paths = [ep for _, ep in eps]
        notes_all = subprocess.check_output([readobj, "--notes", *paths], text=True)
        dis_all = subprocess.check_output([objdump, "-d", *paths], text=True)
        privs = [int(m) for m in re.findall(r"private_segment_fixed_size:\s*(\d+)", notes_all)]
        ldss = [int(m) for m in re.findall(r"group_segment_fixed_size:\s*(\d+)", notes_all)]
        self.assertEqual(len(privs), len(eps))
        for (nm, _), priv, lds in zip(eps, privs, ldss):
          self.assertEqual(priv, 0, f"register spill in {nm}: priv={priv}")
          self.assertLessEqual(lds, 65536, f"LDS overflow in {nm}: lds={lds}")
        bad_exec, in_cmpx = 0, False
        for ln in dis_all.splitlines():
          if "v_cmpx" in ln or "s_and_saveexec" in ln: in_cmpx = True
          elif "s_mov_b32 exec_lo" in ln or "s_or_b32 exec_lo" in ln or "s_endpgm" in ln: in_cmpx = False
          elif in_cmpx and any(op in ln for op in ("v_permlanex16", "v_permlane16", "_dpp")): bad_exec += 1
        self.assertEqual(bad_exec, 0, "wave op under narrow EXEC detected")

  def test_l1_topk_sentinel_and_extremes(self):
    dev, _ = self._require_rdna()
    E, K = 64, 4
    k_rt = IK.moe_sigmoid_topk(E, K, 4, has_bias=True, routed_scale=2.0, lg_dt=dtypes.float32, bias_dt=dtypes.float32)

    # Row 0: < K (only 2) finite logits, rest NaN/-inf -> 2 valid + 2 (-1, 0.0), 0 duplicates
    # Row 1: all NaN -> all (-1, 0.0)
    # Row 2: +inf/-inf + 3 finite -> 3 valid + 1 (-1, 0.0), 0 NaN probs
    # Row 3: padded tok >= vtok poisoned with NaN -> (-1, 0.0)
    lg = np.full((1, 4, E), np.nan, dtype=np.float32)
    lg[0, 0, 5], lg[0, 0, 40] = 2.0, 1.0
    lg[0, 0, 10] = -np.inf
    lg[0, 2, 0], lg[0, 2, 1] = np.inf, -np.inf
    lg[0, 2, 7], lg[0, 2, 13], lg[0, 2, 33] = 3.0, 2.0, 1.0
    bias = np.zeros(E, dtype=np.float32)
    sel_o, pr_o = ops.run_uop(k_rt, (UOp.alloc((1, 4, K), dtypes.int32, device=dev),
                                     UOp.alloc((1, 4, K), dtypes.float32, device=dev)),
                              Tensor(lg, device=dev), Tensor(bias, device=dev), 3)
    s_np, p_np = sel_o.numpy(), pr_o.numpy()
    self.assertTrue(np.isfinite(p_np).all())
    np.testing.assert_array_equal(s_np[0, 0], np.array([5, 40, -1, -1], dtype=np.int32))
    self.assertEqual(float(p_np[0, 0, 2]), 0.0)
    self.assertEqual(float(p_np[0, 0, 3]), 0.0)
    self.assertAlmostEqual(float(p_np[0, 0].sum()), 2.0, places=4)
    np.testing.assert_array_equal(s_np[0, 1], np.full(K, -1, dtype=np.int32))
    np.testing.assert_array_equal(p_np[0, 1], np.zeros(K, dtype=np.float32))
    np.testing.assert_array_equal(s_np[0, 2], np.array([7, 13, 33, -1], dtype=np.int32))
    self.assertAlmostEqual(float(p_np[0, 2].sum()), 2.0, places=4)
    np.testing.assert_array_equal(s_np[0, 3], np.full(K, -1, dtype=np.int32))
    np.testing.assert_array_equal(p_np[0, 3], np.zeros(K, dtype=np.float32))

    # -2e30 finite negative bias MUST be preserved (not dropped as sentinel!), NaN bias MUST be excluded
    lg2 = np.zeros((1, 4, E), dtype=np.float32)
    bias2 = np.full(E, -2e30, dtype=np.float32)
    bias2[12], bias2[25], bias2[3], bias2[50] = -1.5e30, -1.6e30, -1.7e30, np.nan
    sel2, pr2 = ops.run_uop(k_rt, (UOp.alloc((1, 4, K), dtypes.int32, device=dev),
                                   UOp.alloc((1, 4, K), dtypes.float32, device=dev)),
                            Tensor(lg2, device=dev), Tensor(bias2, device=dev), 1)
    s2, p2 = sel2.numpy(), pr2.numpy()
    np.testing.assert_array_equal(s2[0, 0], np.array([12, 25, 3, 0], dtype=np.int32))
    self.assertTrue(np.isfinite(p2[0, 0]).all())
    self.assertAlmostEqual(float(p2[0, 0].sum()), 2.0, places=4)

  def test_l1_kernels_exact_and_adversarial(self):
    dev, arch = self._require_rdna()
    rng = np.random.default_rng(99)

    # 1) res_mix_norm (multi-wave D=256, N=2, Q=3) + rms_norm_multi (Q=3) + NaN padding
    D, Qm = 256, 3
    xs_np = [rng.normal(0, 1.0, (1, 2, D)).astype(np.float32) for _ in range(2)]
    for x in xs_np: x[0, 1:] = np.nan
    qw_np = rng.normal(0, 0.3, (Qm, D)).astype(np.float16)
    wns_np = [rng.normal(1.0, 0.1, (D,)).astype(np.float16) for _ in range(Qm)]
    k_rm = IK.res_mix_norm(D, 2, 2, Qm, has_qw=True, has_norm=True, last_only=False, eps=1e-6,
                           x_dts=(dtypes.float32,) * 2, qw_dt=dtypes.half, wn_dts=(dtypes.half,) * Qm, out_dt=dtypes.half)
    rm_outs = ops.run_uop(k_rm, tuple(UOp.alloc((1, 2, D), dtypes.half, device=dev) for _ in range(Qm)),
                          *(Tensor(x, device=dev) for x in xs_np), Tensor(qw_np, device=dev),
                          *(Tensor(w, device=dev) for w in wns_np), 1)
    xst = np.stack([x[0, :1] for x in xs_np], axis=1)
    xn = xst / np.sqrt(np.mean(xst * xst, axis=-1, keepdims=True) + 1e-6)
    sc = np.einsum("tnd,qd->tnq", xn, qw_np.astype(np.float32)) * (D ** -0.5)
    sm = np.exp(sc - sc.max(axis=1, keepdims=True))
    sm = sm / sm.sum(axis=1, keepdims=True)
    mixed = np.einsum("tnq,tnd->tqd", sm, xn)
    Tensor.realize(*rm_outs)
    for qi in range(Qm):
      got = rm_outs[qi].numpy()
      h_ref = mixed[:, qi] / np.sqrt(np.mean(mixed[:, qi] ** 2, axis=-1, keepdims=True) + 1e-6) * wns_np[qi].astype(np.float32)
      np.testing.assert_allclose(got[0, :1].astype(np.float32), h_ref, rtol=1e-2, atol=1e-2)
      np.testing.assert_array_equal(got[0, 1:], np.zeros((1, D), dtype=np.float16))
    Dn = 32
    xs3_np = [rng.normal(0, 1.0, (1, 2, Dn)).astype(np.float32) for _ in range(Qm)]
    for x in xs3_np: x[0, 1:] = np.nan
    wn3_np = [rng.normal(1.0, 0.1, (Dn,)).astype(np.float32) for _ in range(Qm)]
    k_nm3 = IK.rms_norm_multi(Dn, 2, Qm, eps=1e-6, shared_w=False, x_dts=(dtypes.float32,) * Qm,
                              w_dts=(dtypes.float32,) * Qm, out_dt=dtypes.float32)
    nm_outs = ops.run_uop(k_nm3, tuple(UOp.alloc((1, 2, Dn), dtypes.float32, device=dev) for _ in range(Qm)),
                          *(Tensor(x, device=dev) for x in xs3_np), *(Tensor(w, device=dev) for w in wn3_np), 1)
    Tensor.realize(*nm_outs)
    for qi in range(Qm):
      got = nm_outs[qi].numpy()
      ref = xs3_np[qi][0, :1] / np.sqrt(np.mean(xs3_np[qi][0, :1] ** 2, axis=-1, keepdims=True) + 1e-6) * wn3_np[qi]
      np.testing.assert_allclose(got[0, :1], ref, rtol=1e-2, atol=1e-2)
      np.testing.assert_array_equal(got[0, 1:], np.zeros((1, Dn), dtype=np.float32))

    # 2) qkv_conv_clip_kv: exact taps .flip(-1) + log_scale + clip + rmsnorm, sp=-5 no-op, ring=0 OOB, ring=1 wraparound, NaN padding poison
    H, H_kv, D_h, Kc, T_p, N_p, Rc = 1, 1, 32, 4, 2, 4, 6
    q_in = rng.normal(0, 1.0, (1, T_p, H * D_h)).astype(np.float32)
    k_in = rng.normal(0, 1.0, (1, T_p, H_kv * D_h)).astype(np.float32)
    v_in = rng.normal(0, 1.0, (1, T_p, H_kv * D_h)).astype(np.float32)
    tk_in = rng.normal(0, 0.2, (1, T_p, H_kv * Kc)).astype(np.float32)
    tv_in = rng.normal(0, 0.2, (1, T_p, H_kv * Kc)).astype(np.float32)
    for arr in (q_in, k_in, v_in, tk_in, tv_in): arr[0, 1:] = np.nan
    qc_w = rng.normal(1.0, 0.1, (H, D_h)).astype(np.float16)
    wk_w = rng.normal(0, 0.2, (H_kv * D_h, Kc)).astype(np.float16)
    wv_w = rng.normal(0, 0.2, (H_kv * D_h, Kc)).astype(np.float16)
    k_qkv = IK.qkv_conv_clip_kv(H, H_kv, D_h, Kc, T_p, N_p, Rc, ring=False, is_swa=False, has_taps=True,
                                qk_clip=22.6, eps=1e-6, log_floor=4, log_alpha=0.1,
                                q_dt=dtypes.float32, k_dt=dtypes.float32, v_dt=dtypes.float32, qc_dt=dtypes.half,
                                wk_dt=dtypes.half, wv_dt=dtypes.half, tk_dt=dtypes.float32, tv_dt=dtypes.float32)
    kv_init = np.full((2, 1, H_kv, N_p, D_h), 3.5, dtype=np.float16)
    st_init = rng.normal(0, 0.5, (1, Rc, H_kv * D_h)).astype(np.float32)
    q_t, k_t, v_t = Tensor(q_in, device=dev), Tensor(k_in, device=dev), Tensor(v_in, device=dev)
    qc_t, wk_t, wv_t = Tensor(qc_w, device=dev), Tensor(wk_w, device=dev), Tensor(wv_w, device=dev)
    tk_t, tv_t = Tensor(tk_in, device=dev), Tensor(tv_in, device=dev)
    kv_neg, ks_neg, vs_neg = Tensor(kv_init, device=dev), Tensor(st_init, device=dev), Tensor(st_init, device=dev)
    kv_e, ks_e, vs_e = Tensor(kv_init, device=dev), Tensor(st_init, device=dev), Tensor(st_init, device=dev)
    kv_b, ks_b, vs_b = Tensor(kv_init, device=dev), Tensor(np.zeros_like(st_init), device=dev), Tensor(np.zeros_like(st_init), device=dev)
    Tensor.realize(q_t, k_t, v_t, qc_t, wk_t, wv_t, tk_t, tv_t, kv_neg, ks_neg, vs_neg, kv_e, ks_e, vs_e, kv_b, ks_b, vs_b)
    q_o, kv_o, ks_o, vs_o = ops.run_uop(
      k_qkv, (UOp.alloc((1, H, T_p, D_h), dtypes.half, device=dev), kv_neg, ks_neg, vs_neg),
      q_t, k_t, v_t, qc_t, wk_t, wv_t, tk_t, tv_t, -5, 1)
    q_eo, kv_eo, _, _ = ops.run_uop(
      k_qkv, (UOp.alloc((1, H, T_p, D_h), dtypes.half, device=dev), kv_e, ks_e, vs_e),
      q_t, k_t, v_t, qc_t, wk_t, wv_t, tk_t, tv_t, 2, 1)
    _, kv_bo, _, _ = ops.run_uop(
      k_qkv, (UOp.alloc((1, H, T_p, D_h), dtypes.half, device=dev), kv_b, ks_b, vs_b),
      q_t, k_t, v_t, qc_t, wk_t, wv_t, tk_t, tv_t, N_p, 1)
    Tensor.realize(q_o, kv_o, ks_o, vs_o, q_eo, kv_eo, kv_bo)
    np.testing.assert_array_equal(kv_o.numpy(), kv_init)
    np.testing.assert_array_equal(ks_o.numpy(), st_init)
    np.testing.assert_array_equal(vs_o.numpy(), st_init)
    self.assertTrue(np.isfinite(q_o.numpy()).all())
    # exact numerical verification at sp=2, vtok=1 (uses st_init history at pos 0, 1 + zero for pos -1, flipped taps, log_scale)
    q_ref = q_in[0, 0] * qc_w[0].astype(np.float32)
    q_ref = q_ref * (22.6 / max(float(np.linalg.norm(q_ref)), 22.6)) * (1.0 + 0.1 * np.log(max((2.0 + 1.0) / 4.0, 1.0)))
    k_win = np.stack([np.zeros(D_h, np.float32), st_init[0, 0], st_init[0, 1], k_in[0, 0]], axis=-1)
    v_win = np.stack([np.zeros(D_h, np.float32), st_init[0, 0], st_init[0, 1], v_in[0, 0]], axis=-1)
    k_c = (k_in[0, 0] + (k_win * (wk_w.astype(np.float32) + tk_in[0, 0, ::-1][None])).sum(-1)) / np.sqrt(2 * Kc + 1)
    v_c = (v_in[0, 0] + (v_win * (wv_w.astype(np.float32) + tv_in[0, 0, ::-1][None])).sum(-1)) / np.sqrt(2 * Kc + 1)
    k_ref = k_c * (22.6 / max(float(np.linalg.norm(k_c)), 22.6))
    v_ref = v_c / np.sqrt(np.mean(v_c * v_c) + 1e-6)
    np.testing.assert_allclose(q_eo.numpy()[0, 0, 0].astype(np.float32), q_ref, rtol=1e-2, atol=1e-2)
    np.testing.assert_array_equal(q_eo.numpy()[0, 0, 1], np.zeros(D_h, dtype=np.float16))
    np.testing.assert_allclose(kv_eo.numpy()[0, 0, 0, 2].astype(np.float32), k_ref, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(kv_eo.numpy()[1, 0, 0, 2].astype(np.float32), v_ref, rtol=1e-2, atol=1e-2)
    # ring == 0 OOB boundary: sp = N_p must be complete no-op (never clobber N_p - 1)
    np.testing.assert_array_equal(kv_bo.numpy(), kv_init)
    # ring == 1 wraparound: sp = N_p - 1, vtok = 2 -> writes slots N_p-1 and 0, leaves slot 1 untouched
    k_qkv_r = IK.qkv_conv_clip_kv(H, H_kv, D_h, Kc, T_p, N_p, Rc, ring=True, is_swa=True, has_taps=False,
                                  qk_clip=22.6, eps=1e-6, log_floor=4, log_alpha=0.1,
                                  q_dt=dtypes.float32, k_dt=dtypes.float32, v_dt=dtypes.float32, qc_dt=dtypes.half,
                                  wk_dt=dtypes.half, wv_dt=dtypes.half)
    k_in2 = rng.normal(0, 1.0, (1, T_p, H_kv * D_h)).astype(np.float32)
    v_in2 = rng.normal(0, 1.0, (1, T_p, H_kv * D_h)).astype(np.float32)
    q_in2 = rng.normal(0, 1.0, (1, T_p, H * D_h)).astype(np.float32)
    kv_r = Tensor(kv_init, device=dev).realize()
    ks_r, vs_r = Tensor(np.zeros_like(st_init), device=dev).realize(), Tensor(np.zeros_like(st_init), device=dev).realize()
    _, kv_ro, ks_ro, _ = ops.run_uop(
      k_qkv_r, (UOp.alloc((1, H, T_p, D_h), dtypes.half, device=dev), kv_r, ks_r, vs_r),
      Tensor(q_in2, device=dev), Tensor(k_in2, device=dev), Tensor(v_in2, device=dev),
      qc_t, wk_t, wv_t, N_p - 1, 2)
    np.testing.assert_array_equal(kv_ro.numpy()[:, 0, 0, 1], kv_init[:, 0, 0, 1])
    np.testing.assert_allclose(ks_ro.numpy()[0, (N_p - 1) % Rc], k_in2[0, 0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ks_ro.numpy()[0, N_p % Rc], k_in2[0, 1], rtol=1e-5, atol=1e-5)

    # 3) moe_situ_scale + moe_down_conv_res: sel=-1 NaN poison guard, negative start_pos=-5 no-op, NaN padding poison
    Hf, Ke, Ee, Dm = 8, 2, 4, 32
    gu_np = rng.normal(0, 1.0, (1, 2, Ke, 2 * Hf)).astype(np.float32)
    gu_np[0, 1:] = np.nan
    sel_np = np.array([[[1, -1], [0, 0]]], dtype=np.int32)
    sc_np = np.array([1.1, 0.9, 1.2, 0.8], dtype=np.float32)
    k_si = IK.moe_situ_scale(Hf, Ke, Ee, 2, has_scale=True, situ_beta=4.0, situ_lin_beta=25.0,
                             gu_dt=dtypes.float32, sc_dt=dtypes.float32)
    (si_o,) = ops.run_uop(k_si, (UOp.alloc((1, 2, Ke, Hf), dtypes.float32, device=dev),),
                          Tensor(gu_np, device=dev), Tensor(sel_np, device=dev), Tensor(sc_np, device=dev), 1)
    si_np = si_o.numpy()
    np.testing.assert_array_equal(si_np[0, 0, 1], np.zeros(Hf, dtype=np.float32))
    np.testing.assert_array_equal(si_np[0, 1:], np.zeros((1, Ke, Hf), dtype=np.float32))
    g0, u0 = gu_np[0, 0, 0, :Hf] * sc_np[1], gu_np[0, 0, 0, Hf:] * sc_np[1]
    ref_si = np.tanh(g0 / 4.0) * 4.0 / (1.0 + np.exp(-g0)) * np.tanh(u0 / 25.0) * 25.0
    np.testing.assert_allclose(si_np[0, 0, 0], ref_si, rtol=1e-3, atol=1e-3)

    dn_np = rng.normal(0, 0.5, (1, 2, Ke, Dm)).astype(np.float32)
    dn_np[0, 0, 1, :] = np.nan  # sel == -1 slot poisoned with NaN (0.0 * NaN regression guard)
    dn_np[0, 1:] = np.nan
    pr_np = np.array([[[1.5, 0.5], [0.0, 0.0]]], dtype=np.float32)
    xc_np = rng.normal(0, 1.0, (1, 2, Dm)).astype(np.float32)
    xc_np[0, 1:] = np.nan
    wf_np = rng.normal(0, 0.2, (Dm, Kc)).astype(np.float16)
    st_f = np.full((1, Rc, Dm), 5.0, dtype=np.float32)
    k_md = IK.moe_down_conv_res(Dm, Kc, 2, Rc, K_exp=Ke, E=Ee, add_res=True, has_scale=True,
                                in_dt=dtypes.float32, w_dt=dtypes.half, x_dt=dtypes.float32,
                                prob_dt=dtypes.float32, sc_dt=dtypes.float32)
    x_neg, st_neg = ops.run_uop(k_md, (UOp.alloc((1, 2, Dm), dtypes.float32, device=dev), Tensor(st_f, device=dev).realize()),
                                Tensor(dn_np, device=dev), Tensor(wf_np, device=dev), Tensor(xc_np, device=dev),
                                Tensor(sel_np, device=dev), Tensor(pr_np, device=dev), Tensor(sc_np, device=dev), -5, 1)
    np.testing.assert_array_equal(st_neg.numpy(), st_f)
    x_neg_np = x_neg.numpy()
    np.testing.assert_array_equal(x_neg_np[0, 1:], np.zeros((1, Dm), dtype=np.float32))
    cur_ref = dn_np[0, 0, 0] * pr_np[0, 0, 0] * sc_np[1]
    md_ref = xc_np[0, 0] + (cur_ref + cur_ref * wf_np[:, Kc - 1].astype(np.float32)) / np.sqrt(Kc + 1)
    np.testing.assert_allclose(x_neg_np[0, 0], md_ref, rtol=1e-2, atol=1e-2)

    # 4) rel_clip_bias (decode T_pad=2) + loop_ctrl_down/update (decode T_pad=2) + NaN padding poison
    rel2 = rng.normal(0, 0.8, (1, 2, H * 4)).astype(np.float32)
    rel2[0, 1:] = np.nan
    rc_w = rng.normal(1.0, 0.1, (H, 4)).astype(np.float16)
    rb_w = rng.normal(0, 0.3, (8, 4)).astype(np.float16)
    k_rl2 = IK.rel_clip_bias(H, 4, 8, 2, arch=arch, is_swa=False, rel_clip=8.0, log_floor=4, log_alpha=0.1,
                             rel_dt=dtypes.float32, clip_dt=dtypes.half, bias_dt=dtypes.half)
    (rl2_o,) = ops.run_uop(k_rl2, (UOp.alloc((1, H, 2, 8), dtypes.float32, device=dev),),
                           Tensor(rel2, device=dev), Tensor(rc_w, device=dev), Tensor(rb_w, device=dev), 6, 1)
    rq2 = rel2[0, :1].reshape(1, H, 4) * rc_w.astype(np.float32)[None]
    rn2 = np.maximum(np.sqrt(np.sum(rq2 * rq2, axis=-1, keepdims=True)), 8.0)
    ls2 = 1.0 + 0.1 * np.log(max((6.0 + 1.0) / 4.0, 1.0))
    ref_rl2 = np.einsum("thr,er->hte", rq2 * (8.0 / rn2) * ls2, rb_w.astype(np.float32))
    rl2_np = rl2_o.numpy()
    np.testing.assert_allclose(rl2_np[0, :, :1], ref_rl2, rtol=1e-2, atol=1e-2)
    np.testing.assert_array_equal(rl2_np[0, :, 1:], np.zeros((H, 1, 8), dtype=np.float32))

    Dl, Rl = 16, 4
    hl2 = rng.normal(0, 0.5, (1, 2, Dl)).astype(np.float32)
    ml2 = rng.normal(0, 0.5, (1, 2, 4, Dl)).astype(np.float32)
    hl2[0, 1:], ml2[0, 1:] = np.nan, np.nan
    wd_np = rng.normal(0, 0.2, (Rl, 2 * Dl)).astype(np.float16)
    wf_l = rng.normal(0, 0.2, (Dl, Rl)).astype(np.float16)
    wg_l = rng.normal(0, 0.2, (Dl, Rl)).astype(np.float16)
    hl2_t, ml2_t = Tensor(hl2, device=dev).realize(), Tensor(ml2, device=dev).realize()
    k_ld2 = IK.loop_ctrl_down(Dl, Rl, 2, arch=arch, h_stride=1, h_off=0, m_stride=4, m_off=2, eps=1e-6,
                              h_dt=dtypes.float32, m_dt=dtypes.float32, w_dt=dtypes.half)
    (zl2,) = ops.run_uop(k_ld2, (UOp.alloc((1, 2, Rl), dtypes.float32, device=dev),),
                         hl2_t, ml2_t, Tensor(wd_np, device=dev), 1)
    k_lu2 = IK.loop_ctrl_update(Dl, Rl, 2, arch=arch, h_stride=1, h_off=0, m_stride=4, m_off=2,
                                h_dt=dtypes.float32, m_dt=dtypes.float32, z_dt=dtypes.float32, wf_dt=dtypes.half, wg_dt=dtypes.half)
    (ol2,) = ops.run_uop(k_lu2, (UOp.alloc((1, 2, Dl), dtypes.float32, device=dev),),
                         hl2_t, ml2_t, zl2, Tensor(wf_l, device=dev), Tensor(wg_l, device=dev), 1)
    h1, m1 = hl2[0, :1], ml2[0, :1, 2]
    hn1 = h1 / np.sqrt(np.mean(h1 * h1, axis=-1, keepdims=True) + 1e-6)
    mn1 = m1 / np.sqrt(np.mean(m1 * m1, axis=-1, keepdims=True) + 1e-6)
    z_r1 = np.concatenate([hn1, mn1], axis=-1) @ wd_np.astype(np.float32).T
    o_r1 = h1 * (1.0 - np.tanh(z_r1 @ wf_l.astype(np.float32).T)) + m1 * np.tanh(z_r1 @ wg_l.astype(np.float32).T)
    ol2_np = ol2.numpy()
    np.testing.assert_allclose(ol2_np[0, :1], o_r1, rtol=1e-2, atol=1e-2)
    np.testing.assert_array_equal(ol2_np[0, 1:], np.zeros((1, Dl), dtype=np.float32))

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "WMMA emulation slow on MOCKGPU")
  def test_l1_wmma_kernels_exact(self):
    dev, arch = self._require_rdna()
    rng = np.random.default_rng(101)
    # 1) dense_gemm_wmma: non-multiple N=20, transpose_out=True, mixed f32/f16, NaN padding poison
    M, N, K = 16, 20, 16
    x_np = rng.normal(0, 0.5, (1, M, K)).astype(np.float32)
    x_np[0, 11:] = np.nan
    w_np = rng.normal(0, 0.3, (N, K)).astype(np.float16)
    k_gm = IK.dense_gemm_wmma(M, N, K, arch=arch, x_dt=dtypes.float32, w_dt=dtypes.half, transpose_out=True)
    (gm_o,) = ops.run_uop(k_gm, (UOp.alloc((1, N, M), dtypes.float32, device=dev),),
                          Tensor(x_np, device=dev), Tensor(w_np, device=dev), 11)
    gm_np = gm_o.numpy()
    ref_gm = (x_np[0, :11] @ w_np.astype(np.float32).T).T
    np.testing.assert_allclose(gm_np[0, :, :11], ref_gm, rtol=2e-2, atol=2e-2)
    np.testing.assert_array_equal(gm_np[0, :, 11:], np.zeros((N, M - 11), dtype=np.float32))

    # 2) rel_clip_bias: WMMA (T_pad=16, E=20) with log_scale + NaN padding poison
    H = 1
    rel_np = rng.normal(0, 0.8, (1, 16, H * 16)).astype(np.float32)
    rel_np[0, 9:] = np.nan
    rc_w = rng.normal(1.0, 0.1, (H, 16)).astype(np.float16)
    rb_w = rng.normal(0, 0.3, (20, 16)).astype(np.float16)
    k_rl = IK.rel_clip_bias(H, 16, 20, 16, arch=arch, is_swa=False, rel_clip=8.0, log_floor=4, log_alpha=0.1,
                            rel_dt=dtypes.float32, clip_dt=dtypes.half, bias_dt=dtypes.half)
    (rl_o,) = ops.run_uop(k_rl, (UOp.alloc((1, H, 16, 20), dtypes.float32, device=dev),),
                          Tensor(rel_np, device=dev), Tensor(rc_w, device=dev), Tensor(rb_w, device=dev), 6, 9)
    rl_np = rl_o.numpy()
    rq = rel_np[0, :9].reshape(9, H, 16) * rc_w.astype(np.float32)[None]
    rn = np.maximum(np.sqrt(np.sum(rq * rq, axis=-1, keepdims=True)), 8.0)
    ls = 1.0 + 0.1 * np.log(np.maximum((np.arange(6, 15, dtype=np.float32) + 1.0) / 4.0, 1.0))
    ref_rl = np.einsum("thr,er->hte", rq * (8.0 / rn) * ls[:, None, None], rb_w.astype(np.float32))
    np.testing.assert_allclose(rl_np[0, :, :9], ref_rl, rtol=2e-2, atol=2e-2)
    np.testing.assert_array_equal(rl_np[0, :, 9:], np.zeros((H, 7, 20), dtype=np.float32))

    # 3) loop_ctrl_down + loop_ctrl_update (WMMA T_pad=16 + NaN padding poison)
    Dl, Rl = 32, 16
    hl_np = rng.normal(0, 0.5, (1, 16, Dl)).astype(np.float32)
    ml_np = rng.normal(0, 0.5, (1, 16, 4, Dl)).astype(np.float32)
    hl_np[0, 10:], ml_np[0, 10:] = np.nan, np.nan
    wd_np = rng.normal(0, 0.2, (Rl, 2 * Dl)).astype(np.float16)
    wf_l = rng.normal(0, 0.2, (Dl, Rl)).astype(np.float16)
    wg_l = rng.normal(0, 0.2, (Dl, Rl)).astype(np.float16)
    k_ld = IK.loop_ctrl_down(Dl, Rl, 16, arch=arch, h_stride=1, h_off=0, m_stride=4, m_off=2, eps=1e-6,
                             h_dt=dtypes.float32, m_dt=dtypes.float32, w_dt=dtypes.half)
    (zl_o,) = ops.run_uop(k_ld, (UOp.alloc((1, 16, Rl), dtypes.float32, device=dev),),
                          Tensor(hl_np, device=dev), Tensor(ml_np, device=dev), Tensor(wd_np, device=dev), 10)
    k_lu = IK.loop_ctrl_update(Dl, Rl, 16, arch=arch, h_stride=1, h_off=0, m_stride=4, m_off=2,
                               h_dt=dtypes.float32, m_dt=dtypes.float32, z_dt=dtypes.float32, wf_dt=dtypes.half, wg_dt=dtypes.half)
    (ol_o,) = ops.run_uop(k_lu, (UOp.alloc((1, 16, Dl), dtypes.float32, device=dev),),
                          Tensor(hl_np, device=dev), Tensor(ml_np, device=dev), zl_o, Tensor(wf_l, device=dev), Tensor(wg_l, device=dev), 10)
    ol_np = ol_o.numpy()
    h10, m10 = hl_np[0, :10], ml_np[0, :10, 2]
    hn10 = h10 / np.sqrt(np.mean(h10 * h10, axis=-1, keepdims=True) + 1e-6)
    mn10 = m10 / np.sqrt(np.mean(m10 * m10, axis=-1, keepdims=True) + 1e-6)
    z_ref = np.concatenate([hn10, mn10], axis=-1) @ wd_np.astype(np.float32).T
    o_ref = h10 * (1.0 - np.tanh(z_ref @ wf_l.astype(np.float32).T)) + m10 * np.tanh(z_ref @ wg_l.astype(np.float32).T)
    np.testing.assert_allclose(ol_np[0, :10], o_ref, rtol=2e-2, atol=2e-2)
    np.testing.assert_array_equal(ol_np[0, 10:], np.zeros((6, Dl), dtype=np.float32))

if __name__ == "__main__":
  unittest.main()
