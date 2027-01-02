from __future__ import annotations
import ast, functools, pathlib, tempfile, unittest
from typing import Callable
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Device, Tensor, dtypes, nn
from tinygrad.engine.jit import jit_load, jit_save
from tinygrad.helpers import DEV, unwrap
from tinygrad.llm.gguf import GGUFPackedTable
from tinygrad.llm.model import PLEConfig, Transformer
from tinygrad.llm.runner import LLMRunner
from tinygrad.renderer.cstyle import HIPRenderer
from slopkernels.models import qwen4 as qwen4_mod
from slopkernels.specs.ops import finalize_logits
from slopkernels.specs.qwen4 import Qwen4Config, qwen4_spec

def _require_rdna(tc:unittest.TestCase, n_dev:int=1) -> None:
  dev = Tensor.empty(1).device
  if not isinstance(dev, str) or dev.split(":")[0] != "AMD": tc.skipTest("RDNA3/4 HIP renderer required")
  t = getattr(Device[dev], "target", None)
  if t is None or t[0] not in (11, 12) or not isinstance(Device[dev].renderer, HIPRenderer): tc.skipTest("RDNA3/4 HIP renderer required")
  for i in range(1, n_dev):
    try: Device[f"AMD:{i}"]
    except Exception: tc.skipTest(f"{n_dev} AMD GPUs required")

def _spy_logits(vocab_size:int):
  orig, buf = qwen4_mod.sample, Tensor.empty(1, vocab_size, dtype=dtypes.float32).realize()
  def _s(lg:Tensor, temp:Tensor, vs:int, scale:float=1.0, softcap:float=0.0) -> Tensor:
    st = buf.assign(finalize_logits(lg, vs, scale, softcap)[:, :vs]).uop
    return Tensor(orig(lg, temp, vs, scale, softcap).uop.after(st))
  return patch.object(qwen4_mod, "sample", _s), buf

def _make_qwen4_entries(rng:np.random.Generator, ctx:int=96, top_k:int=16, use_ple:bool=True, n_heads:int=2, n_kv:int=1, E:int=20, K_e:int=4,
                        use_mtp:bool=False):
  D, C_hc, R_hc, H, H_kv, D_h, R_d = 64, 4, 32, n_heads, n_kv, 128, 32
  H_k, H_v, D_k, D_v, K_c = 1, 2, 32, 32, 4
  H_e, H_sh = 32, 32
  I_h, I_d, kp = 2, 64, 4
  V, PV, n_blk = 60, 64, 2
  qd, vd = H_k * D_k, H_v * D_v
  conv_ch = 2 * qd + vd
  ple_mults, ple_vs, ple_hd, ple_k = [17, 31, 53], [19, 23, 29, 31], 16, 4

  kv: dict = {
    "general.architecture": "qwen4exp", "qwen4exp.block_count": n_blk + (1 if use_mtp else 0), "qwen4exp.embedding_length": D,
    "qwen4exp.expert_feed_forward_length": H_e, "qwen4exp.expert_shared_feed_forward_length": H_sh,
    "qwen4exp.expert_count": E, "qwen4exp.expert_used_count": K_e,
    "qwen4exp.attention.head_count": H, "qwen4exp.attention.head_count_kv": H_kv, "qwen4exp.attention.key_length": D_h,
    "qwen4exp.rope.dimension_count": R_d, "qwen4exp.rope.freq_base": 10000.0,
    "qwen4exp.vocab_size": V, "qwen4exp.context_length": ctx, "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
    "qwen4exp.attention.recurrent_layers": [True, False] + ([False] if use_mtp else []),
    "qwen4exp.attention.compress_ratios": [0, kp] + ([kp] if use_mtp else []),
    "qwen4exp.ssm.conv_kernel": K_c, "qwen4exp.ssm.group_count": H_k, "qwen4exp.ssm.state_size": D_k,
    "qwen4exp.ssm.time_step_rank": H_v, "qwen4exp.ssm.inner_size": vd,
    "qwen4exp.hyper_connection.count": C_hc, "qwen4exp.hyper_connection.low_rank": R_hc,
    "qwen4exp.attention.indexer.head_count": I_h, "qwen4exp.attention.indexer.key_length": I_d,
    "qwen4exp.attention.indexer.top_k": top_k, "tokenizer.ggml.tokens": [str(i) for i in range(V)],
  }
  if use_mtp: kv["qwen4exp.nextn_predict_layers"] = 1
  entries, w_ref = {}, {}

  def add_q(name:str, shape:tuple[int, ...], scale:float=0.02):
    n_el = int(np.prod(shape))
    raw = np.zeros((n_el // 32, 34), dtype=np.uint8)
    raw[:, :2] = np.array([scale], dtype=np.float16).view(np.uint8)
    q = rng.integers(-40, 40, size=(n_el // 32, 32), dtype=np.int8)
    raw[:, 2:] = q.view(np.uint8)
    w_ref[name] = Tensor((q.astype(np.float32) * np.float32(np.float16(scale))).reshape(shape), device="CPU").realize()
    entries[name] = (Tensor(raw.reshape(-1), device="CPU").realize(), shape, 8)

  def add_f(name:str, shape:tuple[int, ...], mean:float=1.0, std:float=0.08, bf16:bool=False):
    arr = rng.normal(mean, std, shape).astype(np.float32)
    if bf16:
      raw16 = (arr.view(np.uint32) >> 16).astype(np.uint16)
      f32 = (raw16.astype(np.uint32) << 16).view(np.float32)
      w_ref[name] = Tensor(f32, device="CPU").realize()
      entries[name] = (Tensor(raw16.view(np.uint8).reshape(-1), device="CPU").realize(), shape, 30)
    else:
      w_ref[name] = Tensor(arr if len(shape) == 2 else arr.astype(np.float16).astype(np.float32), device="CPU").realize()
      entries[name] = (Tensor(arr.view(np.uint8).reshape(-1), device="CPU").realize(), shape, 0)

  add_q("token_embd.weight", (PV, D))
  add_q("output.weight", (PV, D))
  add_f("output_hc_norm.weight", (C_hc * D,))
  add_q("output_hc_down.weight", (R_hc, C_hc * D))
  add_q("output_hc_up.weight", (C_hc * D, R_hc))

  ple_ref: Tensor|None = None
  if use_ple:
    kv.update({"qwen4exp.ple.layers": [1], "qwen4exp.ple.layer_multipliers": ple_mults,
               "qwen4exp.ple.head_vocab_sizes": ple_vs, "qwen4exp.ple.eos_token_id": 0, "qwen4exp.ple.conv_kernel": ple_k})
    n_rows = sum(ple_vs)
    ple_arr = rng.normal(0.0, 0.2, (n_rows, ple_hd)).astype(np.float32)
    ple_ref = Tensor(ple_arr, device="CPU").realize()
    entries["per_layer_token_embd.weight"] = (Tensor(ple_arr.view(np.uint8).reshape(-1), device="CPU").realize(), (n_rows, ple_hd), 0)

  for i in range(n_blk + (1 if use_mtp else 0)):
    p = f"blk.{i}."
    for k in ("hc_attn_norm", "hc_ffn_norm"): add_f(p + k + ".weight", (C_hc * D,))
    for k in ("hc_attn_down_inject", "hc_ffn_down_inject"): add_q(p + k + ".weight", (R_hc + C_hc, C_hc * D))
    for k in ("hc_attn_up", "hc_ffn_up"): add_q(p + k + ".weight", (C_hc * D, R_hc))
    add_f(p + "ffn_gate_inp.weight", (E, D), 0.0, 0.2)
    add_q(p + "ffn_gate_exps.weight", (E, H_e, D))
    add_q(p + "ffn_up_exps.weight", (E, H_e, D))
    add_q(p + "ffn_down_exps.weight", (E, D, H_e))
    add_q(p + "ffn_gate_shexp.weight", (H_sh, D))
    add_q(p + "ffn_up_shexp.weight", (H_sh, D))
    add_q(p + "ffn_down_shexp.weight", (D, H_sh))
    add_f(p + "ffn_gate_inp_shexp.weight", (D,), 0.0, 0.2)
    if i == 0:
      add_q(p + "attn_qkv_gate.weight", (conv_ch + vd, D))
      add_q(p + "ssm_beta_alpha.weight", (2 * H_v, D))
      add_f(p + "ssm_dt.bias", (H_v,), 0.0, 0.2)
      add_f(p + "ssm_a", (H_v,), -0.5, 0.1)
      add_f(p + "ssm_conv1d.weight", (conv_ch, K_c), 0.0, 0.2)
      add_f(p + "ssm_norm.weight", (D_v,))
      add_q(p + "ssm_out.weight", (D, vd))
    else:
      if use_ple and i == 1:
        ple_in = len(ple_vs) * ple_hd
        add_f(p + "ple_key.weight", (C_hc * D, ple_in), 0.0, 0.1, bf16=True)
        add_f(p + "ple_value.weight", (D, ple_in), 0.0, 0.1, bf16=True)
        for k in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"): add_f(p + k + ".weight", (C_hc * D,))
        add_f(p + "ple_conv1d.weight", (C_hc * D, ple_k), 0.0, 0.2)
      if i == n_blk:
        add_f(p + "nextn.enorm.weight", (D,))
        add_f(p + "nextn.hnorm.weight", (C_hc * D,))
        add_q(p + "nextn.eh_proj.weight", (D, 2 * D))
        add_f(p + "nextn.hc_head_norm.weight", (C_hc * D,))
        add_q(p + "nextn.hc_head_down.weight", (R_hc, C_hc * D))
        add_q(p + "nextn.hc_head_up.weight", (C_hc * D, R_hc))
      add_q(p + "attn_q.weight", (2 * H * D_h, D))
      for k in ("attn_k", "attn_v"): add_q(p + k + ".weight", (H_kv * D_h, D))
      add_q(p + "attn_output.weight", (D, H * D_h))
      for k in ("attn_q_norm", "attn_k_norm"): add_f(p + k + ".weight", (D_h,))
      add_f(p + "indexer.q_proj.weight", (I_h * I_d, D), 0.0, 0.2, bf16=True)
      add_f(p + "indexer.k_proj.weight", (I_d, D), 0.0, 0.2, bf16=True)
      for k in ("indexer.q_norm", "indexer.k_norm"): add_f(p + k + ".weight", (I_d,))
  return kv, entries, w_ref, ple_ref

class TestQwen4TrackA(unittest.TestCase):
  def test_qwen4_spec_smoke(self):
    kv, _, w_ref, ple_ref = _make_qwen4_entries(np.random.default_rng(401), ctx=16, top_k=8, use_ple=True)
    cfg = Qwen4Config.from_kv(kv, w_ref, max_context=16)
    with Context(DEV="CPU"):
      out = qwen4_spec(Tensor([[1, 2]], dtype=dtypes.int32, device="CPU"), w_ref, cfg, ple_table=ple_ref).numpy()
    self.assertEqual(out.shape, (1, 2, 64))
    self.assertTrue(np.isfinite(out[:, :, :cfg.vocab_size]).all())

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_qwen4_qsa_ple_equiv_to_spec(self):
    _require_rdna(self)
    kv, entries, w_ref, ple_ref = _make_qwen4_entries(np.random.default_rng(401), ctx=96, top_k=16, use_ple=True)
    cfg = Qwen4Config.from_kv(kv, w_ref, max_context=96)
    spy, lg_buf = _spy_logits(cfg.vocab_size)
    with patch("tinygrad.llm.model.gguf_parse", side_effect=lambda *_: (kv, dict(entries))), spy, Context(SLOP=2):
      model, _ = Transformer.from_gguf("fake.gguf", max_context=96)
      assert isinstance(model, LLMRunner)
      self.assertTrue(model.recurrent)
      self.assertEqual(sorted(model.jits), [1, 32])
      self.assertEqual(len(model.ple_writes), 1)
      # Last cache entry is the CPU uint8 PLE row buffer (matches cli.py --export / --jit)
      self.assertEqual((model.caches[-1].device, model.caches[-1].dtype), ("CPU", dtypes.uint8))
      # Multi-chunk prefill (32 + 8 = 40 tokens, exercises QSA topk + PLE conv + GDN + MoE topk_indices) + 3 decode steps
      prompt = [int(x) for x in np.random.default_rng(14).integers(0, cfg.vocab_size, size=40)]
      got, checks = list(prompt), []
      gen = model.generate(got, temperature=0.0)
      for i in range(4):
        tok = next(gen)
        checks.append((len(prompt) - 1 + i, tok, lg_buf.numpy()[0].copy()))
      # Prefix reuse on extension + full reset on divergence
      self.assertEqual((model.get_start_pos(got + [5]), model.get_start_pos(prompt[:7])), (len(got) - 1, 0))
      seq = list(got)
      for extra in ([5, 6, 7], [8, 9]):
        seq = seq + extra
        tok = next(model.generate(list(seq), temperature=0.0))
        checks.append((len(seq) - 1, tok, lg_buf.numpy()[0].copy()))
        seq = seq + [tok]
      # start_pos == 0 reset must reproduce first run identically
      tok_reset = next(model.generate(list(prompt), temperature=0.0))
      lg_reset = lg_buf.numpy()[0].copy()
      # Native PR #19979 jit_save / jit_load + PLEConfig.write_rows round-trip (exact cli.py --export / --jit flow)
      with tempfile.TemporaryDirectory() as td:
        fn = pathlib.Path(td) / "qwen4.safetensors"
        caches = [Tensor(u.storage_base) for u in model.caches]
        meta = {"llm": str((model.max_context, model.n_draft, [(t.shape, t.dtype.name, t.device) for t in caches]))}
        jit_save({str(cs): j for cs, j in model.jits.items()}, str(fn), meta, refs={"caches": caches})
        max_ctx, n_draft, shapes = ast.literal_eval(nn.state.safe_load_metadata(fn)[2]["__metadata__"]["llm"])
        new_caches = [Tensor.zeros(sh, dtype=dt, device=dev) for sh, dt, dev in shapes]
        jits = jit_load(str(fn), refs={"caches": new_caches})
        ple_entry = entries["per_layer_token_embd.weight"]
        ple = PLEConfig.from_kv(kv, ple_entry[1][1])
        ple_writes: list[Callable] = []
        for i, rows in zip(ple.layers, new_caches[-len(ple.layers):]):
          (table := GGUFPackedTable(ple_entry)).rows = rows
          ple_writes.append(functools.partial(unwrap(ple.layer(i)).write_rows, table, max_ctx))
        loaded = LLMRunner({int(cs): j for cs, j in jits.items()}, {"jit": Tensor(fn)}, max_ctx, recurrent=True,
                           caches=new_caches, ple_writes=ple_writes, n_draft=n_draft, vocab_size=cfg.vocab_size)
        loaded_gen = loaded.generate(list(prompt), temperature=0.0)
        loaded_toks = [next(loaded_gen) for _ in range(4)]
      self.assertEqual(loaded_toks, [c[1] for c in checks[:4]])

    ref_lg = qwen4_spec(Tensor([seq[:-1]], dtype=dtypes.int32, device="CPU"), w_ref, cfg, ple_table=ple_ref)[0, :, :cfg.vocab_size].numpy()
    for pos, tok, got_lg in checks:
      np.testing.assert_allclose(got_lg, ref_lg[pos], rtol=2e-2, atol=5e-2)
      self.assertLess(float(ref_lg[pos].max() - ref_lg[pos, tok]), 0.05)
    self.assertEqual(tok_reset, checks[0][1])
    np.testing.assert_allclose(lg_reset, checks[0][2], rtol=1e-5, atol=1e-5)
    self.assertTrue(all(j.cnt >= 3 for j in model.jits.values()))

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_qwen4_flash_attn_no_ple_equiv_to_spec(self):
    _require_rdna(self)
    kv, entries, w_ref, _ = _make_qwen4_entries(np.random.default_rng(402), ctx=32, top_k=32, use_ple=False)
    cfg = Qwen4Config.from_kv(kv, w_ref, max_context=32)
    spy, lg_buf = _spy_logits(cfg.vocab_size)
    with patch("tinygrad.llm.model.gguf_parse", side_effect=lambda *_: (kv, dict(entries))), spy, Context(SLOP=2):
      model, _ = Transformer.from_gguf("fake.gguf", max_context=32)
      self.assertEqual(len(model.ple_writes), 0)
      prompt = [int(x) for x in np.random.default_rng(17).integers(0, cfg.vocab_size, size=10)]
      got, checks = list(prompt), []
      gen = model.generate(got, temperature=0.0)
      for i in range(4):
        tok = next(gen)
        checks.append((len(prompt) - 1 + i, tok, lg_buf.numpy()[0].copy()))
      # Warm & verify captured prefill JIT reuse + start_pos == 0 reset
      for _ in range(2):
        tok_r = next(model.generate(list(prompt), temperature=0.0))
        lg_r = lg_buf.numpy()[0].copy()

    ref_lg = qwen4_spec(Tensor([got[:-1]], dtype=dtypes.int32, device="CPU"), w_ref, cfg)[0, :, :cfg.vocab_size].numpy()
    for pos, tok, got_lg in checks:
      np.testing.assert_allclose(got_lg, ref_lg[pos], rtol=2e-2, atol=5e-2)
      self.assertLess(float(ref_lg[pos].max() - ref_lg[pos, tok]), 0.05)
    self.assertEqual(tok_r, checks[0][1])
    np.testing.assert_allclose(lg_r, checks[0][2], rtol=1e-5, atol=1e-5)
    self.assertTrue(all(j.cnt >= 3 for j in model.jits.values()))

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_qwen4_shard2_equiv_to_spec(self):
    _require_rdna(self, n_dev=2)
    cases = (
      ("qsa_ple", 403, 16, 8, True, 4, 2),
      ("flash_no_ple_rep", 404, 16, 16, False, 2, 1),
    )
    for name, seed, ctx, top_k, use_ple, n_heads, n_kv in cases:
      with self.subTest(case=name):
        kv, entries, w_ref, ple_ref = _make_qwen4_entries(
          np.random.default_rng(seed), ctx=ctx, top_k=top_k, use_ple=use_ple, n_heads=n_heads, n_kv=n_kv, E=8, K_e=2)
        cfg = Qwen4Config.from_kv(kv, w_ref, max_context=ctx)
        spy, lg_buf = _spy_logits(cfg.vocab_size)
        with patch("tinygrad.llm.model.gguf_parse", side_effect=lambda *_: (kv, dict(entries))), spy, Context(SLOP=2):
          model, _ = Transformer.from_gguf("fake.gguf", max_context=ctx, shard=2)
          assert isinstance(model, LLMRunner)
          self.assertEqual(model.caches[0].axis, 2)
          prompt = [int(x) for x in np.random.default_rng(seed + 10).integers(0, cfg.vocab_size, size=4)]
          got, checks = list(prompt), []
          gen = model.generate(got, temperature=0.0)
          for i in range(2):
            tok = next(gen)
            checks.append((len(prompt) - 1 + i, tok, lg_buf.numpy()[0].copy()))
        ref_lg = qwen4_spec(Tensor([got[:-1]], dtype=dtypes.int32, device="CPU"), w_ref, cfg, ple_table=ple_ref)[0, :, :cfg.vocab_size].numpy()
        for pos, tok, got_lg in checks:
          np.testing.assert_allclose(got_lg, ref_lg[pos], rtol=2e-2, atol=5e-2)
          self.assertLess(float(ref_lg[pos].max() - ref_lg[pos, tok]), 0.05)

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_qwen4_mtp_equiv_to_spec(self):
    _require_rdna(self)
    kv, entries, w_ref, ple_ref = _make_qwen4_entries(np.random.default_rng(411), ctx=32, top_k=8, use_ple=True, use_mtp=True)
    cfg = Qwen4Config.from_kv(kv, w_ref, max_context=32)
    prompt = [int(x) for x in np.random.default_rng(21).integers(0, cfg.vocab_size, size=10)]
    with patch("tinygrad.llm.model.gguf_parse", side_effect=lambda *_: (kv, dict(entries))), Context(SLOP=2):
      base, _ = Transformer.from_gguf("fake.gguf", max_context=32, realize=False)
      assert isinstance(base, LLMRunner) and base.spec_jit is None and base.draft_jit is None
      mtp, _ = Transformer.from_gguf("fake.gguf", max_context=32, draft=True, n_draft=2)
      assert isinstance(mtp, LLMRunner) and mtp.spec_jit is not None and mtp.draft_jit is not None and mtp.n_draft == 2
      mtp.warmup()
      mtp_toks = [next(g) for g in [mtp.generate(list(prompt), temperature=0.0)] for _ in range(6)]
      samp = [next(g) for g in [mtp.generate(list(prompt), temperature=0.7)] for _ in range(2)]
      self.assertTrue(all(0 <= t < cfg.vocab_size for t in samp))
      with tempfile.TemporaryDirectory() as td:
        fn, caches = pathlib.Path(td) / "qwen4_mtp.safetensors", [Tensor(u.storage_base) for u in mtp.caches]
        meta = {"llm": str((mtp.max_context, mtp.n_draft, [(t.shape, t.dtype.name, t.device) for t in caches]))}
        jit_save({**{str(cs): j for cs, j in mtp.jits.items()}, "spec": mtp.spec_jit, "draft": mtp.draft_jit}, str(fn), meta, refs={"caches": caches})
        max_ctx, n_draft, shapes = ast.literal_eval(nn.state.safe_load_metadata(fn)[2]["__metadata__"]["llm"])
        new_caches = [Tensor.zeros(sh, dtype=dt, device=dev) for sh, dt, dev in shapes]
        jits, ple_entry = jit_load(str(fn), refs={"caches": new_caches}), entries["per_layer_token_embd.weight"]
        ple = PLEConfig.from_kv(kv, ple_entry[1][1])
        ple_writes: list[Callable] = []
        for i, rows in zip(ple.layers, new_caches[-len(ple.layers):]):
          (table := GGUFPackedTable(ple_entry)).rows = rows
          ple_writes.append(functools.partial(unwrap(ple.layer(i)).write_rows, table, max_ctx))
        spec_j, draft_j = jits.pop("spec"), jits.pop("draft")
        loaded = LLMRunner({int(cs): j for cs, j in jits.items()}, {"jit": Tensor(fn)}, max_ctx, recurrent=True, caches=new_caches,
                           ple_writes=ple_writes, spec_jit=spec_j, draft_jit=draft_j, n_draft=n_draft, vocab_size=cfg.vocab_size)
        loaded_toks = [next(g) for g in [loaded.generate(list(prompt), temperature=0.0)] for _ in range(6)]
    ref_lg = qwen4_spec(Tensor([prompt + mtp_toks[:-1]], dtype=dtypes.int32, device="CPU"), w_ref, cfg, ple_ref).numpy()[0]
    self.assertEqual(mtp_toks, [int(ref_lg[len(prompt) - 1 + i].argmax()) for i in range(6)])
    self.assertEqual(loaded_toks, mtp_toks)

if __name__ == "__main__":
  unittest.main()
