from __future__ import annotations
import ast, functools, pathlib, tempfile, unittest
from typing import Callable
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Device, Tensor, UOp, dtypes, nn
from tinygrad.codegen import to_program
from tinygrad.engine.jit import jit_load, jit_save
from tinygrad.helpers import DEV, ansistrip, unwrap
from tinygrad.llm import ops
from tinygrad.llm.gguf import GGUFPackedTable
from tinygrad.llm.model import PLEConfig, Transformer
from tinygrad.llm.runner import LLMRunner
from tinygrad.renderer import Estimates
from tinygrad.renderer.cstyle import HIPRenderer
from tinygrad.uop.ops import KernelInfo, Ops
from tinygrad.uop.uir import parse_uir, render_uir
from slopkernels.models import deepseek41 as ds41_mod
from slopkernels.models.deepseek41 import kernels as DK
from slopkernels.specs.deepseek41 import DeepSeek41Config, apply_rope_last, deepseek41_spec, yarn_rope_freqs
from slopkernels.specs.ops import finalize_logits, rmsnorm

def _require_amd(tc:unittest.TestCase, n_dev:int=1) -> None:
  dev = Tensor.empty(1).device
  if not isinstance(dev, str) or dev.split(":")[0] != "AMD": tc.skipTest("AMD CDNA3 HIP renderer required")
  t = getattr(Device[dev], "target", None)
  if t is None or t[0] != 9 or not isinstance(Device[dev].renderer, HIPRenderer): tc.skipTest("AMD CDNA3 HIP renderer required")
  for i in range(1, n_dev):
    try: Device[f"AMD:{i}"]
    except Exception: tc.skipTest(f"{n_dev} AMD GPUs required")

def _spy_logits(vocab_size:int):
  orig, buf = ds41_mod.sample, Tensor.empty(1, vocab_size, dtype=dtypes.float32).realize()
  def _s(lg:Tensor, temp:Tensor, vs:int, scale:float=1.0, softcap:float=0.0) -> Tensor:
    st = buf.assign(finalize_logits(lg, vs, scale, softcap)[:, :vs]).uop
    return Tensor(orig(lg, temp, vs, scale, softcap).uop.after(st))
  return patch.object(ds41_mod, "sample", _s), buf

def _make_ds41_entries(rng:np.random.Generator, ctx:int=96, top_k:int=8, cand_tkb:int=4, cand_bs:int=4,
                       use_ple:bool=True, n_heads:int=32, E:int=20, K_e:int=4):
  # 5 blocks covering every real DeepSeek-V4.1 layer role:
  # blk 0: ratio=0 (SWA only)
  # blk 1: ratio=2 (kv_source + indexer + engram/PLE)
  # blk 2: ratio=2 (shared kv_source=1 + shared idx_mask)
  # blk 3: ratio=1 (kv_source + indexer + candidate source)
  # blk 4: ratio=1 (shared kv_source=3 + indexer consuming candidates)
  D, C_hc, H, D_h, R_d = 64, 4, n_heads, 64, 16
  Q_lr, O_g, O_lr, S_w = 32, 4, 32, 8
  H_e, H_sh = 32, 32
  I_h, I_d = 16, 32
  V, PV, n_blk = 60, 64, 5
  ratios = [0, 2, 2, 1, 1]
  kv_sources = [1, 3]
  idx_sources = [1, 3, 4]
  ple_mults, ple_vs, ple_hd = [17, 31, 53, 71], [19, 23, 29, 31, 37, 41], 16
  tmap = [i % 40 for i in range(V)]

  kv: dict = {
    "general.architecture": "deepseek41", "deepseek41.block_count": n_blk, "deepseek41.embedding_length": D,
    "deepseek41.expert_feed_forward_length": H_e, "deepseek41.expert_shared_count": 1,
    "deepseek41.expert_count": E, "deepseek41.expert_used_count": K_e, "deepseek41.expert_gating_func": 4,
    "deepseek41.expert_weights_norm": True, "deepseek41.expert_weights_scale": 1.5,
    "deepseek41.swiglu_clamp_exp": [10.0] * n_blk,
    "deepseek41.attention.head_count": H, "deepseek41.attention.head_count_kv": 1,
    "deepseek41.attention.key_length": D_h, "deepseek41.attention.value_length": D_h,
    "deepseek41.attention.q_lora_rank": Q_lr, "deepseek41.attention.output_group_count": O_g,
    "deepseek41.attention.output_lora_rank": O_lr, "deepseek41.attention.sliding_window": S_w,
    "deepseek41.attention.compress_ratios": [*ratios, 0, 0],  # trailing dspark entries ignored
    "deepseek41.attention.kv_source_layers": kv_sources,
    "deepseek41.attention.indexer.source_layers": idx_sources,
    "deepseek41.attention.indexer.head_count": I_h, "deepseek41.attention.indexer.key_length": I_d,
    "deepseek41.attention.indexer.top_k": top_k,
    "deepseek41.attention.indexer.candidate_source_layer": 3,
    "deepseek41.attention.indexer.candidate_top_k_blocks": cand_tkb,
    "deepseek41.attention.indexer.candidate_block_size": cand_bs,
    "deepseek41.rope.dimension_count": R_d, "deepseek41.rope.freq_base": 10000.0,
    "deepseek41.attention.compress_rope_freq_base": 160000.0,
    "deepseek41.rope.scaling.type": "yarn", "deepseek41.rope.scaling.factor": 16.0,
    "deepseek41.rope.scaling.original_context_length": 64,
    "deepseek41.rope.scaling.yarn_beta_fast": 32.0, "deepseek41.rope.scaling.yarn_beta_slow": 1.0,
    "deepseek41.hyper_connection.count": C_hc, "deepseek41.hyper_connection.sinkhorn_iterations": 4,
    "deepseek41.hyper_connection.epsilon": 1e-6, "deepseek41.attention.layer_norm_rms_epsilon": 1e-20,
    "deepseek41.context_length": ctx, "tokenizer.ggml.tokens": [str(i) for i in range(V)],
  }
  entries, w_ref = {}, {}

  def add_q(name:str, shape:tuple[int, ...], scale:float=0.008):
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
  add_f("output_norm.weight", (D,))
  # Unused dspark / vl weights to verify clean filtering
  add_f("dspark.blk.0.dummy.weight", (D,), 0.0, 0.1)

  ple_ref: Tensor|None = None
  if use_ple:
    kv.update({"deepseek41.ple.layers": [1], "deepseek41.ple.layer_multipliers": ple_mults,
               "deepseek41.ple.head_vocab_sizes": ple_vs, "deepseek41.engram.pad_token_id": 2,
               "deepseek41.engram.token_map": tmap})
    n_rows = sum(ple_vs)
    ple_arr = rng.normal(0.0, 0.2, (n_rows, ple_hd)).astype(np.float32)
    ple_ref = Tensor(ple_arr, device="CPU").realize()
    entries["per_layer_token_embd.weight"] = (Tensor(ple_arr.view(np.uint8).reshape(-1), device="CPU").realize(), (n_rows, ple_hd), 0)

  hc_out = C_hc * (2 + C_hc)
  for i in range(n_blk):
    p, r = f"blk.{i}.", ratios[i]
    for k in ("attn_norm", "ffn_norm"): add_f(p + k + ".weight", (D,))
    for pref in ("hc_attn_", "hc_ffn_"):
      add_f(p + pref + "fn.weight", (hc_out, C_hc * D), 0.0, 0.1)
      add_f(p + pref + "base.weight", (hc_out,), 0.0, 0.2)
      add_f(p + pref + "scale.weight", (3,), 0.1, 0.05)
    add_q(p + "attn_q_a.weight", (Q_lr, D))
    add_f(p + "attn_q_a_norm.weight", (Q_lr,))
    add_q(p + "attn_q_b.weight", (H * D_h, Q_lr))
    add_q(p + "attn_kv.weight", (D_h, D))
    add_f(p + "attn_kv_a_norm.weight", (D_h,))
    add_f(p + "attn_sinks.weight", (H,), 0.0, 0.5)
    add_q(p + "attn_output_a.weight", (O_g * O_lr, H * D_h // O_g))
    add_q(p + "attn_output_b.weight", (D, O_g * O_lr))
    if i in kv_sources:
      add_f(p + "attn_compressor_kv.weight", (D_h, D), 0.0, 0.1, bf16=True)
      if r > 1: add_f(p + "attn_compressor_gate.weight", (D_h, D), 0.0, 0.1, bf16=True)
      add_f(p + "attn_compressor_norm.weight", (D_h,))
      add_f(p + "indexer.attn_k.weight", (I_d, D_h), 0.0, 0.1, bf16=True)
      add_f(p + "indexer.k_norm.weight", (I_d,))
    if i in idx_sources:
      add_f(p + "indexer.attn_q_b.weight", (I_h * I_d, Q_lr), 0.0, 0.1, bf16=True)
      add_f(p + "indexer.proj.weight", (I_h, D), 0.0, 0.1, bf16=True)
    if use_ple and i == 1:
      add_q(p + "engram_kv.weight", ((C_hc + 1) * D, len(ple_vs) * ple_hd))
      add_f(p + "engram_gate.weight", (C_hc, D), 1.0, 0.1)
    add_f(p + "ffn_gate_inp.weight", (E, D), 0.0, 0.2)
    add_f(p + "exp_probs_b.bias", (E,), 0.0, 0.8)
    add_f(p + "exp_probs_b_vl.bias", (E,), 0.0, 0.1)
    add_q(p + "ffn_gate_exps.weight", (E, H_e, D))
    add_q(p + "ffn_up_exps.weight", (E, H_e, D))
    add_q(p + "ffn_down_exps.weight", (E, D, H_e))
    add_q(p + "ffn_gate_shexp.weight", (H_sh, D))
    add_q(p + "ffn_up_shexp.weight", (H_sh, D))
    add_q(p + "ffn_down_shexp.weight", (D, H_sh))
  return kv, entries, w_ref, ple_ref

class TestDeepSeek41TrackA(unittest.TestCase):
  def test_deepseek41_spec_smoke(self):
    kv, _, w_ref, ple_ref = _make_ds41_entries(np.random.default_rng(410), ctx=32, top_k=4, cand_tkb=2, cand_bs=4, use_ple=True, n_heads=16)
    cfg = DeepSeek41Config.from_kv(kv, w_ref, max_context=32)
    with Context(DEV="CPU"):
      out = deepseek41_spec(Tensor([[1, 2, 3, 4, 5, 6]], dtype=dtypes.int32, device="CPU"), w_ref, cfg, ple_table=ple_ref).numpy()
    self.assertEqual(out.shape, (1, 6, 64))
    self.assertTrue(np.isfinite(out[:, :, :cfg.vocab_size]).all())

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_deepseek41_build_smoke(self):
    _require_amd(self)
    kv, entries, w_ref, _ = _make_ds41_entries(np.random.default_rng(411), ctx=16, top_k=4, cand_tkb=2, cand_bs=4, use_ple=True, n_heads=16)
    with patch("tinygrad.llm.model.gguf_parse", side_effect=lambda *_: (kv, dict(entries))), Context(SLOP=2):
      model, _ = Transformer.from_gguf("fake.gguf", max_context=16)
      assert isinstance(model, LLMRunner)
      self.assertTrue(model.recurrent)
      self.assertEqual(len(model.ple_writes), 1)
      self.assertEqual((model.caches[-1].device, model.caches[-1].dtype), ("CPU", dtypes.uint8))

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_deepseek41_equiv_to_spec_and_export(self):
    _require_amd(self)
    kv, entries, w_ref, ple_ref = _make_ds41_entries(np.random.default_rng(412), ctx=96, top_k=8, cand_tkb=4, cand_bs=4, use_ple=True, n_heads=32)
    cfg = DeepSeek41Config.from_kv(kv, w_ref, max_context=96)
    spy, lg_buf = _spy_logits(cfg.vocab_size)
    with patch("tinygrad.llm.model.gguf_parse", side_effect=lambda *_: (kv, dict(entries))), spy, Context(SLOP=2):
      model, _ = Transformer.from_gguf("fake.gguf", max_context=96)
      assert isinstance(model, LLMRunner)
      self.assertEqual(sorted(model.jits), [1, 32])
      # 40 tokens exercises multi-chunk prefill (32 + 8), ring SWA wrap (>8), ratio=2 & ratio=1 indexer + candidates (>16 pools), PLE, HC
      prompt = [int(x) for x in np.random.default_rng(41).integers(0, cfg.vocab_size, size=36)]
      got, checks = list(prompt), []
      gen = model.generate(got, temperature=0.0)
      for i in range(4):
        tok = next(gen)
        checks.append((len(prompt) - 1 + i, tok, lg_buf.numpy()[0].copy()))
      # Extension + reset check
      seq = list(got)
      for extra in ([5, 6, 7], [8, 9]):
        seq = seq + extra
        tok = next(model.generate(list(seq), temperature=0.0))
        checks.append((len(seq) - 1, tok, lg_buf.numpy()[0].copy()))
        seq = seq + [tok]
      tok_reset = next(model.generate(list(prompt), temperature=0.0))
      lg_reset = lg_buf.numpy()[0].copy()
      # --export / --jit reload round-trip matching cli.py
      with tempfile.TemporaryDirectory() as td:
        fn = pathlib.Path(td) / "ds41.safetensors"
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

    with Context(DEV="CPU"):
      ref_lg = deepseek41_spec(Tensor([seq[:-1]], dtype=dtypes.int32, device="CPU"), w_ref, cfg, ple_table=ple_ref)[0, :, :cfg.vocab_size].numpy()
    for pos, tok, got_lg in checks:
      np.testing.assert_allclose(got_lg, ref_lg[pos], rtol=5e-2, atol=1e-1)
      self.assertLess(float(ref_lg[pos].max() - ref_lg[pos, tok]), 0.05)
    self.assertEqual(tok_reset, checks[0][1])
    np.testing.assert_allclose(lg_reset, checks[0][2], rtol=1e-5, atol=1e-5)
    self.assertTrue(all(j.cnt >= 3 for j in model.jits.values()))
    if unwrap(ops.amd_target(Tensor.empty(1).device))[0] == 9:
      def _jit_names(j) -> list[str]:
        out: list[str] = []
        for u in unwrap(j.captured).src[0].toposort():
          if u.op is Ops.CALL:
            if u.arg and u.arg.hcq: out.extend(ansistrip(k[1]) for k in u.arg.hcq.kernels)
            elif u.src and u.src[0].op is Ops.PROGRAM: out.append(ansistrip(u.src[0].src[0].arg.name))
        return out
      dec_names, pf_names = _jit_names(model.jits[1]), _jit_names(model.jits[32])
      for req in ("cdna_qgemv_dec", "cdna_dual_qgemv_dec", "cdna_gemv_r16", "cdna_hc_coeffs",
                  "hc_res_mix_norm_m1", "moe_route_topk", "kv_norm_rope_store", "rmsnorm_1d", "cdna_engram_gate"):
        self.assertIn(req, dec_names, f"missing {req} in decode JIT")
      for req in ("cdna_comp_attn_prefill", "cdna_indexer_scores", "cdna_moe_gate_up_pf", "cdna_moe_down_pf",
                  "cdna_cand_scatter", "clamped_swiglu", "cdna_engram_gate"):
        self.assertIn(req, pf_names, f"missing {req} in prefill JIT")
      stray_e = [n for n in dec_names if n == "E" or n.startswith("E_")]
      self.assertLessEqual(len(stray_e), 25, f"too many stray E_* kernels in decode JIT: {len(stray_e)}")

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_deepseek41_shard2_equiv_to_spec(self):
    _require_amd(self, n_dev=2)
    kv, entries, w_ref, ple_ref = _make_ds41_entries(np.random.default_rng(413), ctx=96, top_k=8, cand_tkb=4, cand_bs=4, use_ple=True, n_heads=32)
    cfg = DeepSeek41Config.from_kv(kv, w_ref, max_context=96)
    spy, lg_buf = _spy_logits(cfg.vocab_size)
    with patch("tinygrad.llm.model.gguf_parse", side_effect=lambda *_: (kv, dict(entries))), spy, Context(SLOP=2):
      model, _ = Transformer.from_gguf("fake.gguf", max_context=96, shard=2)
      assert isinstance(model, LLMRunner)
      prompt = [int(x) for x in np.random.default_rng(41).integers(0, cfg.vocab_size, size=36)]
      got, checks = list(prompt), []
      gen = model.generate(got, temperature=0.0)
      for i in range(4):
        tok = next(gen)
        checks.append((len(prompt) - 1 + i, tok, lg_buf.numpy()[0].copy()))
    with Context(DEV="CPU"):
      ref_lg = deepseek41_spec(Tensor([got[:-1]], dtype=dtypes.int32, device="CPU"), w_ref, cfg, ple_table=ple_ref)[0, :, :cfg.vocab_size].numpy()
    for pos, tok, got_lg in checks:
      np.testing.assert_allclose(got_lg, ref_lg[pos], rtol=5e-2, atol=1e-1)
      self.assertLess(float(ref_lg[pos].max() - ref_lg[pos, tok]), 0.05)

class TestDeepSeek41L1Kernels(unittest.TestCase):
  def _require_cdna3(self):
    _require_amd(self)
    if unwrap(ops.amd_target(Tensor.empty(1).device))[0] != 9: self.skipTest("CDNA3 (gfx942) required")

  def test_run_uop_mismatch_guard(self):
    _require_amd(self)
    dev = Tensor.empty(1).device
    k = DK.clamped_swiglu(16, 1, 4, 10.0, dtypes.float32, dtypes.float32, dtypes.float32)
    with self.assertRaises(AssertionError):
      ops.run_uop(k, (UOp.alloc((1, 4, 16), dtypes.float32, device=dev),),
                  Tensor.zeros(1, 4, 16, dtype=dtypes.half, device=dev),
                  Tensor.zeros(1, 4, 16, dtype=dtypes.float32, device=dev), 4)
    with self.assertRaises(AssertionError):
      ops.run_uop(k, (UOp.alloc((1, 4, 16), dtypes.float32, device=dev),),
                  Tensor.zeros(1, 4, 32, dtype=dtypes.float32, device=dev),
                  Tensor.zeros(1, 4, 16, dtype=dtypes.float32, device=dev), 4)
    with self.assertRaises(AssertionError):
      DK.moe_route_topk(2, 4, 2, 1.5, dtypes.float32, dtypes.float32)

  def test_parse_uir_paren_depth_d128(self):
    self._require_cdna3()
    dev = Tensor.empty(1).device
    assert isinstance(dev, str)
    ren = Device[dev].renderer
    ks = [
      *(DK.cdna_comp_attn_prefill(32, 128, 64, 512, 1024, 1024, 256, r, int(r > 0), 2048, 64, dtypes.float32) for r in (0, 1, 2, 4)),
      DK.cdna_indexer_scores(64, 64, 128, 1024, 2, 2048, 64, 1, dtypes.float32, dtypes.float32),
    ]
    tot = Estimates()
    for k in ks:
      est = to_program(k, ren).src[0].arg.estimates
      self.assertIsInstance(est.ops, int)
      self.assertIsInstance(est.lds, int)
      self.assertIsInstance(est.mem, int)
      tot = (tot + est).simplify()
    uir_txt = render_uir(UOp.sink(arg=KernelInfo("ds41_combined", estimates=tot)), color=False)
    parsed = parse_uir(uir_txt)
    self.assertEqual(parsed.arg.estimates, tot)

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_l1_norm_swiglu_hc_engram_and_router(self):
    self._require_cdna3()
    dev, rng = Tensor.empty(1).device, np.random.default_rng(77)

    # 1. clamped_swiglu: mixed f16/f32, clamp +-10, NaN/Inf padding poison
    g_np = np.array([[[15.0, -2.0, 0.5, 10.0, 20.0, -10.0, 0.0, 1.0],
                      [np.nan, np.inf, -np.inf, 99.0, 1.0, 2.0, 3.0, 4.0]]], dtype=np.float32)
    u_np = np.array([[[-25.0, 25.0, 3.0, -10.0, 5.0, 2.0, 1.0, -1.0],
                      [np.nan, np.nan, np.inf, 1.0, 2.0, 3.0, 4.0, 5.0]]], dtype=np.float32)
    k_sw = DK.clamped_swiglu(8, 1, 2, 10.0, dtypes.half, dtypes.float32, dtypes.float32)
    (sw_o,) = ops.run_uop(k_sw, (UOp.alloc((1, 2, 8), dtypes.float32, device=dev),),
                          Tensor(g_np.astype(np.float16), device=dev), Tensor(u_np, device=dev), 1)
    sw_got = sw_o.numpy()
    g0 = np.minimum(g_np[0, 0].astype(np.float16).astype(np.float32), 10.0)
    u0 = np.clip(u_np[0, 0], -10.0, 10.0)
    np.testing.assert_allclose(sw_got[0, 0], g0 / (1.0 + np.exp(-g0)) * u0, rtol=1e-3, atol=1e-4)
    np.testing.assert_array_equal(sw_got[0, 1], np.zeros(8, dtype=np.float32))

    # 2. rmsnorm_1d: multi-wave (D=1280 -> waves=4) + round_w=1 + mixed dtypes + vtok guard
    x_np = rng.normal(0.0, 1.0, (1, 2, 1280)).astype(np.float32)
    x_np[0, 1] = np.nan
    w_np = rng.normal(1.0, 0.2, (1280,)).astype(np.float32)
    k_rn = DK.rmsnorm_1d(1280, 2, 1e-20, dtypes.half, dtypes.float32, dtypes.float32, round_w=1)
    (rn_o,) = ops.run_uop(k_rn, (UOp.alloc((1, 2, 1280), dtypes.float32, device=dev),),
                          Tensor(x_np.astype(np.float16), device=dev), Tensor(w_np, device=dev), 1)
    xf = x_np[0, 0].astype(np.float16).astype(np.float32)
    wf = w_np.astype(np.float16).astype(np.float32)
    rn_ref = xf / np.sqrt(np.mean(xf * xf) + 1e-20) * wf
    np.testing.assert_allclose(rn_o.numpy()[0, 0], rn_ref, rtol=1e-3, atol=1e-3)

    # 3. hc_res_mix_norm: mode 1 with k_exp=4 + NaN*0 safety (prob=0 with NaN x_down)
    D = 256
    x_h = rng.normal(0.0, 1.0, (1, 2, 4, D)).astype(np.float32)
    xd = rng.normal(0.0, 1.0, (1, 2, 4, D)).astype(np.float32)
    xd[0, 0, 2, :] = np.nan
    pr = np.array([[[0.5, 0.25, 0.0, 0.75], [0.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
    sh = rng.normal(0.0, 0.5, (1, 2, D)).astype(np.float32)
    post = rng.uniform(0.1, 1.5, (1, 2, 4)).astype(np.float32)
    comb = rng.uniform(0.0, 0.5, (1, 2, 4, 4)).astype(np.float32)
    pre = rng.uniform(0.1, 1.0, (1, 2, 4)).astype(np.float32)
    w_d = rng.normal(1.0, 0.1, (D,)).astype(np.float32)
    k_hc = DK.hc_res_mix_norm(4, D, 2, 1, 1e-20, dtypes.float32, None, dtypes.float32, dtypes.float32,
                              round_w=1, k_exp=4, xd_dt=dtypes.float32, prob_dt=dtypes.float32, sh_dt=dtypes.half)
    ox, oh = ops.run_uop(k_hc, (UOp.alloc((1, 2, 4, D), dtypes.float32, device=dev), UOp.alloc((1, 2, D), dtypes.float32, device=dev)),
                         Tensor(x_h, device=dev), Tensor(xd, device=dev), Tensor(pr, device=dev),
                         Tensor(sh.astype(np.float16), device=dev), Tensor(post, device=dev), Tensor(comb, device=dev),
                         Tensor(pre, device=dev), Tensor(w_d, device=dev), 1)
    self.assertTrue(np.isfinite(ox.numpy()[0, 0]).all())
    self.assertTrue(np.isfinite(oh.numpy()[0, 0]).all())
    sub_ref = sh[0, 0].astype(np.float16).astype(np.float32) + sum(xd[0, 0, k] * pr[0, 0, k] for k in (0, 1, 3))
    xn_ref = sub_ref[None, :] * post[0, 0, :, None] + comb[0, 0].T @ x_h[0, 0]
    np.testing.assert_allclose(ox.numpy()[0, 0], xn_ref, rtol=1e-3, atol=1e-3)

    # 4. moe_route_topk: extreme logits (+100/-100), exact ties (smaller index wins), padded NaN -> -1/0.0
    E, K = 128, 4
    lg = np.full((1, 2, E), -100.0, dtype=np.float32)
    lg[0, 0, [5, 17, 64, 99, 120]] = [100.0, 10.0, 10.0, 10.0, 10.0]
    lg[0, 1, :] = np.nan
    bias = np.zeros(E, dtype=np.float32)
    k_rt = DK.moe_route_topk(E, K, 2, 1.5, dtypes.float32, dtypes.float32, round_b=0)
    sel_o, pr_o = ops.run_uop(k_rt, (UOp.alloc((1, 2, K), dtypes.int32, device=dev), UOp.alloc((1, 2, K), dtypes.float32, device=dev)),
                              Tensor(lg, device=dev), Tensor(bias, device=dev), 1)
    np.testing.assert_array_equal(sel_o.numpy()[0, 0], np.array([5, 17, 64, 99], dtype=np.int32))
    self.assertAlmostEqual(float(pr_o.numpy()[0, 0].sum()), 1.5, places=4)
    np.testing.assert_array_equal(sel_o.numpy()[0, 1], np.full(K, -1, dtype=np.int32))
    np.testing.assert_array_equal(pr_o.numpy()[0, 1], np.zeros(K, dtype=np.float32))
    # Adversarial NaN / +inf logits and NaN bias -> finite probs, distinct valid experts, all lanes agree
    lg_bad = np.full((1, 2, E), -5.0, dtype=np.float32)
    lg_bad[0, 0, 0] = np.nan
    lg_bad[0, 0, [3, 7, 11, 15]] = [4.0, 3.0, 2.0, 1.0]
    lg_bad[0, 1, 1] = np.inf
    lg_bad[0, 1, [2, 4, 6]] = [5.0, 4.0, 3.0]
    sel_b, pr_b = ops.run_uop(k_rt, (UOp.alloc((1, 2, K), dtypes.int32, device=dev), UOp.alloc((1, 2, K), dtypes.float32, device=dev)),
                              Tensor(lg_bad, device=dev), Tensor(bias, device=dev), 2)
    sb_np, pb_np = sel_b.numpy(), pr_b.numpy()
    np.testing.assert_array_equal(sb_np[0, 0], np.array([3, 7, 11, 15], dtype=np.int32))
    self.assertEqual(int(sb_np[0, 1, 0]), 1)
    for t_i in range(2):
      self.assertEqual(len(set(int(x) for x in sb_np[0, t_i])), K)
      self.assertTrue(((sb_np[0, t_i] >= 0) & (sb_np[0, t_i] < E)).all())
      self.assertTrue(np.isfinite(pb_np[0, t_i]).all())
      self.assertAlmostEqual(float(pb_np[0, t_i].sum()), 1.5, places=3)
    bias_nan = np.full(E, np.nan, dtype=np.float32)
    sel_bn, pr_bn = ops.run_uop(k_rt, (UOp.alloc((1, 2, K), dtypes.int32, device=dev), UOp.alloc((1, 2, K), dtypes.float32, device=dev)),
                                Tensor(lg_bad, device=dev), Tensor(bias_nan, device=dev), 2)
    sbn_np, pbn_np = sel_bn.numpy(), pr_bn.numpy()
    self.assertEqual(len(set(int(x) for x in sbn_np[0, 0])), K)
    self.assertTrue(np.isfinite(pbn_np[0, 0]).all())

    # 5. cdna_engram_gate: mixed dtypes + NaN padding
    ekv = rng.normal(0.0, 0.5, (1, 2, 5 * D)).astype(np.float32)
    ekv[0, 1] = np.nan
    gw = rng.normal(1.0, 0.1, (4, D)).astype(np.float32)
    k_eg = DK.cdna_engram_gate(4, D, 2, 1e-20, dtypes.float32, dtypes.half, dtypes.float32, round_gw=1)
    (eg_o,) = ops.run_uop(k_eg, (UOp.alloc((1, 2, 4, D), dtypes.float32, device=dev),),
                          Tensor(x_h, device=dev), Tensor(ekv.astype(np.float16), device=dev), Tensor(gw, device=dev), 1)
    ekv0 = ekv[0, 0].astype(np.float16).astype(np.float32)
    ek0, ev0 = ekv0[:4 * D].reshape(4, D), ekv0[4 * D:]
    gw_f = gw.astype(np.float16).astype(np.float32)
    kq = (ek0 / np.sqrt(np.mean(ek0 * ek0, -1, keepdims=True) + 1e-20)) * gw_f * (
      x_h[0, 0] / np.sqrt(np.mean(x_h[0, 0] ** 2, -1, keepdims=True) + 1e-20))
    sc = kq.sum(-1, keepdims=True) * (D ** -0.5)
    eg_ref = x_h[0, 0] + ev0[None, :] / (1.0 + np.exp(-(np.sign(sc) * np.sqrt(np.maximum(np.abs(sc), 1e-6)))))
    np.testing.assert_allclose(eg_o.numpy()[0, 0], eg_ref, rtol=1e-3, atol=1e-3)

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_l1_kv_store_comp_attn_indexer_and_qgemv_oob(self):
    self._require_cdna3()
    dev, rng = Tensor.empty(1).device, np.random.default_rng(78)

    # 1. kv_norm_rope_store: Redline #8 negative start_pos must be complete no-op (never clobber cache)
    D, S_win, rope_dim = 64, 16, 16
    frq = yarn_rope_freqs(rope_dim, 64, 10000.0, device=dev)
    cache_init = np.full((1, S_win, D), 7.5, dtype=np.float16)
    cache = Tensor(cache_init, device=dev).realize()
    kv_in = Tensor(rng.normal(0.0, 1.0, (1, 4, D)).astype(np.float32), device=dev)
    w_kv = Tensor(np.ones(D, dtype=np.float32), device=dev)
    k_kv = DK.kv_norm_rope_store(D, 4, S_win, S_win, 64, rope_dim, 1e-20, dtypes.float32, dtypes.float32, 0)
    (c_neg,) = ops.run_uop(k_kv, (cache,), kv_in, w_kv, frq, -5, 4)
    np.testing.assert_array_equal(c_neg.numpy(), cache_init)
    # Valid ring wrap at start_pos=14, vtok=3 -> writes slots 14, 15, 0 (leaves slot 1 untouched)
    (c_wr,) = ops.run_uop(k_kv, (cache,), kv_in, w_kv, frq, 14, 3)
    c_np = c_wr.numpy()
    np.testing.assert_array_equal(c_np[0, 1], cache_init[0, 1])
    ref_kv = apply_rope_last(rmsnorm(kv_in[:, :3], w_kv, 1e-20).unsqueeze(1), frq[14:17]).squeeze(1).half().numpy()
    for j, slot in enumerate((14, 15, 0)):
      np.testing.assert_allclose(c_np[0, slot], ref_kv[0, j], rtol=2e-2, atol=2e-2)
    # ring == 0 OOB start_pos >= S_win must be a complete no-op and boundary must not clobber slot S_win - 1
    k_kv0 = DK.kv_norm_rope_store(D, 4, S_win, 0, 64, rope_dim, 1e-20, dtypes.float32, dtypes.float32, 0)
    cache0 = Tensor(cache_init, device=dev).realize()
    (c0_oob,) = ops.run_uop(k_kv0, (cache0,), kv_in, w_kv, frq, S_win + 5, 4)
    np.testing.assert_array_equal(c0_oob.numpy(), cache_init)
    (c0_edge,) = ops.run_uop(k_kv0, (cache0,), kv_in, w_kv, frq, S_win - 2, 4)
    c0_np = c0_edge.numpy()
    np.testing.assert_array_equal(c0_np[0, :S_win - 2], cache_init[0, :S_win - 2])
    ref_kv0 = apply_rope_last(rmsnorm(kv_in[:, :2], w_kv, 1e-20).unsqueeze(1), frq[S_win - 2:S_win]).squeeze(1).half().numpy()
    np.testing.assert_allclose(c0_np[0, S_win - 2:S_win], ref_kv0[0], rtol=2e-2, atol=2e-2)

    # 2. cdna_comp_attn_prefill: OOB pool_idx (-1, P), negative start_pos no-op, NaN padding poison
    H, P, K_sel, T_pad = 16, 32, 4, 4
    q_np = rng.normal(0.0, 0.5, (1, T_pad, H, D)).astype(np.float32)
    q_np[0, 2:] = np.nan
    kw = Tensor(rng.normal(0.0, 0.5, (1, S_win, D)).astype(np.float16), device=dev)
    kp = Tensor(rng.normal(0.0, 0.5, (1, P, D)).astype(np.float16), device=dev)
    pidx = Tensor(np.array([[[[-1, 0, P, P - 1], [1, -99, P + 5, 2], [-1, -1, -1, -1], [0, 0, 0, 0]]]], dtype=np.int32), device=dev)
    sink = Tensor(rng.normal(0.0, 0.2, (H,)).astype(np.float32), device=dev)
    k_ca = DK.cdna_comp_attn_prefill(H, D, T_pad, 8, S_win, P, K_sel, 2, 1, 64, rope_dim, dtypes.float32)
    out_init = Tensor(np.full((1, T_pad, H, D), 3.25, dtype=np.float32), device=dev).realize()
    (ca_neg,) = ops.run_uop(k_ca, (out_init,), Tensor(q_np, device=dev), kw, kp, pidx, sink, frq, -3, 2)
    np.testing.assert_array_equal(ca_neg.numpy(), np.full((1, T_pad, H, D), 3.25, dtype=np.float32))
    (ca_ok,) = ops.run_uop(k_ca, (UOp.alloc((1, T_pad, H, D), dtypes.float32, device=dev),),
                           Tensor(q_np, device=dev), kw, kp, pidx, sink, frq, 6, 2)
    self.assertTrue(np.isfinite(ca_ok.numpy()[0, :2]).all())

    # 3. cdna_indexer_scores: negative start_pos -> -inf, has_cand=1 exact match
    H_i, D_i = 16, 32
    iq = Tensor(rng.normal(0.0, 0.5, (1, 2, H_i, D_i)).astype(np.float32), device=dev)
    ik = Tensor(rng.normal(0.0, 0.5, (1, P, D_i)).astype(np.float16), device=dev)
    wp = Tensor(rng.normal(0.0, 0.5, (1, 2, H_i)).astype(np.float32), device=dev)
    cand = Tensor(rng.integers(0, 2, (1, 1, 2, P), dtype=np.bool_), device=dev)
    k_ix = DK.cdna_indexer_scores(2, H_i, D_i, P, 2, 64, rope_dim, 1, dtypes.float32, dtypes.float32)
    (sc_neg,) = ops.run_uop(k_ix, (UOp.alloc((1, 1, 2, P), dtypes.float32, device=dev),), iq, ik, wp, frq, cand, -2, 2)
    self.assertTrue(np.isneginf(sc_neg.numpy()).all())
    (sc_ok,) = ops.run_uop(k_ix, (UOp.alloc((1, 1, 2, P), dtypes.float32, device=dev),), iq, ik, wp, frq, cand, 10, 2)
    iq_r = apply_rope_last(iq.transpose(1, 2), frq[10:12]).transpose(1, 2)
    sc_ref = ((iq_r @ ik.float().transpose(-1, -2).unsqueeze(1)).relu() * (wp * ((H_i * D_i) ** -0.5)).unsqueeze(-1)).sum(2).unsqueeze(1)
    live = ((Tensor.arange(P).to(dev) + 1) * 2 <= Tensor([11, 12], device=dev).reshape(1, 1, 2, 1)) & cand
    sc_ref_np = live.where(sc_ref, -np.inf).numpy()
    got_sc = sc_ok.numpy()
    np.testing.assert_array_equal(np.isneginf(got_sc), np.isneginf(sc_ref_np))
    fin = np.isfinite(sc_ref_np)
    np.testing.assert_allclose(got_sc[fin], sc_ref_np[fin], rtol=2e-2, atol=2e-2)

    # 4. cdna_quant_gemv_dec: OOB sel (-1, E) -> exact 0.0 + dual_swiglu clamp
    E, out_e, in_e, K_s = 6, 32, 64, 4
    def _mk_q80():
      raw = np.zeros((E * out_e * in_e // 32, 34), dtype=np.uint8)
      raw[:, :2] = np.array([0.05], dtype=np.float16).view(np.uint8)
      q = rng.integers(-40, 40, size=(E * out_e * in_e // 32, 32), dtype=np.int8)
      raw[:, 2:] = q.view(np.uint8)
      return Tensor(raw.reshape(-1), device=dev), (q.astype(np.float32) * np.float32(np.float16(0.05))).reshape(E, out_e, in_e)
    r0, w0 = _mk_q80()
    r1, w1 = _mk_q80()
    x_v = rng.normal(0.0, 1.0, (1, in_e)).astype(np.float32)
    sel_v = np.array([-1, 0, E - 1, E], dtype=np.int32)
    lut = Tensor(ops._iq_lut(8, dev))
    kd = DK.cdna_quant_gemv_dec(out_e, in_e, 8, int(r0.numel()), k_slots=K_s, use_sel=1, local_experts=E, x_share=K_s, dual_swiglu=1, limit=10.0)
    (qd_o,) = ops.run_uop(kd, (UOp.alloc((1, 1, K_s, out_e), dtypes.float32, device=dev),),
                          r0, r1, Tensor(x_v, device=dev), Tensor(sel_v, device=dev), lut)
    qd_np = qd_o.numpy()[0, 0]
    np.testing.assert_array_equal(qd_np[0], np.zeros(out_e, dtype=np.float32))
    np.testing.assert_array_equal(qd_np[3], np.zeros(out_e, dtype=np.float32))
    for slot_i, e_i in ((1, 0), (2, E - 1)):
      gv = np.minimum(w0[e_i] @ x_v[0], 10.0)
      uv = np.clip(w1[e_i] @ x_v[0], -10.0, 10.0)
      np.testing.assert_allclose(qd_np[slot_i], gv / (1.0 + np.exp(-gv)) * uv, rtol=1e-2, atol=1e-2)

    # 5. cdna_moe_prob_sum: EP non-local expert & NaN*0 masking
    Dm, Km = 64, 4
    xd_np = rng.normal(0.0, 1.0, (1, 2, Km, Dm)).astype(np.float32)
    xd_np[0, 0, 0] = np.nan  # non-local (sel=12 >= loc_e=10)
    xd_np[0, 0, 2] = np.nan  # local but prob=0.0
    sel_ps = np.array([[[12, 3, 4, -1], [0, 1, 2, 3]]], dtype=np.int32)
    pr_ps = np.array([[[0.5, 0.8, 0.0, 0.4], [0.5, 0.5, 0.5, 0.5]]], dtype=np.float32)
    k_ps = DK.cdna_moe_prob_sum(Dm, Km, 2, 1, 10, dtypes.float32, dtypes.float32, dtypes.half)
    (ps_o,) = ops.run_uop(k_ps, (UOp.alloc((1, 2, 1, Dm), dtypes.half, device=dev),),
                          Tensor(xd_np, device=dev), Tensor(sel_ps, device=dev), Tensor(pr_ps, device=dev), 1)
    np.testing.assert_allclose(ps_o.numpy()[0, 0, 0], xd_np[0, 0, 1] * 0.8, rtol=1e-2, atol=1e-2)
    np.testing.assert_array_equal(ps_o.numpy()[0, 1, 0], np.zeros(Dm, dtype=np.float16))

    # 6. cdna_cand_scatter: OOB block indices (-1, nb) + vtok < T_pad
    cb_np = np.array([[[[-1, 1, 8, 3], [0, 1, 2, 3]]]], dtype=np.int32)
    k_cs = DK.cdna_cand_scatter(2, 32, 4, 4)
    (cs_o,) = ops.run_uop(k_cs, (UOp.alloc((1, 1, 2, 32), dtypes.bool, device=dev),), Tensor(cb_np, device=dev), 1)
    cs_got = cs_o.numpy()[0, 0]
    exp_0 = np.zeros(32, dtype=bool)
    exp_0[4:8] = True
    exp_0[12:16] = True
    np.testing.assert_array_equal(cs_got[0], exp_0)
    np.testing.assert_array_equal(cs_got[1], np.zeros(32, dtype=bool))

  def test_l1_cdna_int8_mfma_embed_dense_and_moe(self):
    _require_amd(self)
    dev = Tensor.empty(1).device
    from slopkernels.src.amd_gguf import IQ1_S, IQ2_XXS, Q6_K, Q8_0, QUANT_SIZES
    from tinygrad.llm.gguf import ggml_data_to_tensor
    rng = np.random.default_rng(1234)
    def _alloc(sh, dt=dtypes.float32): return UOp.new_buffer(dev, int(np.prod(sh)), dt).reshape(sh)

    # 1) cdna_embed_q6k
    V, D_e, T_e = 32, 256, 16
    q6_b = QUANT_SIZES[Q6_K]
    raw_e = rng.integers(0, 256, size=(V * (D_e // 256) * q6_b,), dtype=np.uint8)
    for blk in range(V * (D_e // 256)):
      off = blk * q6_b + 208
      raw_e[off:off + 2] = np.frombuffer(np.float16(rng.uniform(-0.5, 0.5)).tobytes(), dtype=np.uint8)
    t_raw_e = Tensor(raw_e, device=dev)
    w_e_ref = ggml_data_to_tensor(t_raw_e, V * D_e, Q6_K).reshape(V, D_e).float().numpy()
    toks = rng.integers(0, V, size=(1, T_e), dtype=np.int32)
    (got_e,) = ops.run_uop(DK.cdna_embed_q6k(V, D_e, T_e, int(raw_e.size)), (_alloc((1, T_e, D_e)),),
                           t_raw_e, Tensor(toks, device=dev))
    np.testing.assert_allclose(got_e.numpy()[0], w_e_ref[toks[0]], atol=1e-4, rtol=1e-4)

    # 2) cdna_dense_gemm_f32 (bf16 + round_w)
    M_d, out_d, in_d = 32, 64, 256
    x_d = rng.standard_normal((1, M_d, in_d)).astype(np.float32) * 0.25
    w_d = rng.standard_normal((out_d, in_d)).astype(np.float32) * 0.25
    w_bf = Tensor(w_d, device=dev).cast(dtypes.bfloat16).contiguous()
    w_bf_f32 = w_bf.cast(dtypes.half).float().numpy()
    (got_d,) = ops.run_uop(DK.cdna_dense_gemm_f32(out_d, in_d, M_d, dtypes.bfloat16, dtypes.float32, 1),
                           (_alloc((1, M_d, out_d)),), w_bf, Tensor(x_d, device=dev))
    np.testing.assert_allclose(got_d.numpy()[0], x_d[0] @ w_bf_f32.T, atol=2e-3, rtol=2e-3)

    # 3) cdna_q6k_i8_mfma (dense + grouped)
    for groups in (1, 4):
      M_q, out_q, in_q = 64, 64 * groups, 256
      n_blks = out_q * (in_q // 256)
      raw_q = rng.integers(0, 256, size=(n_blks * q6_b,), dtype=np.uint8)
      for blk in range(n_blks):
        off = blk * q6_b + 208
        raw_q[off:off + 2] = np.frombuffer(np.float16(rng.uniform(-0.25, 0.25)).tobytes(), dtype=np.uint8)
      t_raw_q = Tensor(raw_q, device=dev)
      w_q_ref = ggml_data_to_tensor(t_raw_q, out_q * in_q, Q6_K).reshape(groups, out_q // groups, in_q).float().numpy()
      x_q = rng.standard_normal((M_q, groups, in_q)).astype(np.float32) * 0.25
      xq, xds = ops.run_uop(DK.cdna_quant_q8_1(M_q * groups, in_q, dtypes.float32),
                            (_alloc((M_q * groups, in_q // 32, 8), dtypes.uint32),
                             _alloc((M_q * groups, in_q // 32, 2), dtypes.float32)),
                            Tensor(x_q.reshape(M_q * groups, in_q), device=dev))
      (got_q,) = ops.run_uop(DK.cdna_q6k_i8_mfma(out_q, in_q, int(raw_q.size), M_q, tm=4, tn=2, groups=groups),
                             (_alloc((1, M_q, out_q)),), t_raw_q, xq, xds)
      got_qn = got_q.numpy().reshape(M_q, groups, out_q // groups)
      ref_qn = np.einsum("mgi,goi->mgo", x_q, w_q_ref)
      rel = float(np.linalg.norm(got_qn - ref_qn) / (np.linalg.norm(ref_qn) + 1e-6))
      assert rel < 0.02, f"cdna_q6k_i8_mfma groups={groups} rel err {rel:.4f}"

    # 3b) cdna_q8_0_i8_mfma
    M_8, out_8, in_8 = 64, 64, 256
    q8_b = QUANT_SIZES[Q8_0]
    raw_8 = rng.integers(0, 256, size=(out_8 * (in_8 // 256) * q8_b,), dtype=np.uint8)
    raw_8.reshape(-1, 34)[:, 0:2] = np.frombuffer(np.float16(0.1).tobytes(), dtype=np.uint8)
    t_raw_8 = Tensor(raw_8, device=dev)
    w_8_ref = ggml_data_to_tensor(t_raw_8, out_8 * in_8, Q8_0).reshape(out_8, in_8).float().numpy()
    x_8 = rng.standard_normal((M_8, in_8)).astype(np.float32) * 0.25
    xq8, xds8 = ops.run_uop(DK.cdna_quant_q8_1(M_8, in_8, dtypes.float32),
                            (_alloc((M_8, in_8 // 32, 8), dtypes.uint32), _alloc((M_8, in_8 // 32, 2), dtypes.float32)),
                            Tensor(x_8, device=dev))
    (got_8,) = ops.run_uop(DK.cdna_q8_0_i8_mfma(out_8, in_8, int(raw_8.size), M_8, tm=4, tn=2),
                           (_alloc((1, M_8, out_8)),), t_raw_8, xq8, xds8)
    ref_8 = x_8 @ w_8_ref.T
    rel8 = float(np.linalg.norm(got_8.numpy()[0] - ref_8) / (np.linalg.norm(ref_8) + 1e-6))
    assert rel8 < 0.02, f"cdna_q8_0_i8_mfma rel err {rel8:.4f}"

    # 4) cdna_moe_sdot4_batched (IQ1_S + IQ2_XXS) and cdna_moe_iq1s_i8_mfma (IQ1_S)
    def _rand_iq(qt:int, n_e:int, out_f:int, in_f:int) -> np.ndarray:
      bs = QUANT_SIZES[qt]
      nb = n_e * out_f * (in_f // 256)
      arr = rng.integers(0, 256, size=(nb * bs,), dtype=np.uint8)
      for blk in range(nb):
        arr[blk * bs:blk * bs + 2] = np.frombuffer(np.float16(rng.uniform(-0.2, 0.2)).tobytes(), dtype=np.uint8)
      return arr

    E_m, K_m, in_m, hid_m = 4, 2, 256, 256
    for qt, T_m, use_mfma in ((IQ1_S, 16, False), (IQ2_XXS, 16, False), (IQ1_S, 32, True)):
      m_tot = T_m * K_m
      rg, ru, rd = _rand_iq(qt, E_m, hid_m, in_m), _rand_iq(qt, E_m, hid_m, in_m), _rand_iq(qt, E_m, in_m, hid_m)
      trg, tru, trd = Tensor(rg, device=dev), Tensor(ru, device=dev), Tensor(rd, device=dev)
      wg = ggml_data_to_tensor(trg, E_m * hid_m * in_m, qt).reshape(E_m, hid_m, in_m).float().numpy()
      wu = ggml_data_to_tensor(tru, E_m * hid_m * in_m, qt).reshape(E_m, hid_m, in_m).float().numpy()
      wd = ggml_data_to_tensor(trd, E_m * in_m * hid_m, qt).reshape(E_m, in_m, hid_m).float().numpy()
      hx = rng.standard_normal((T_m, in_m)).astype(np.float32) * 0.25
      sel = rng.integers(0, E_m, size=(T_m, K_m), dtype=np.int32)
      lut = Tensor(ops._iq_lut(qt, dev)).realize()
      xq, xds = ops.run_uop(DK.cdna_quant_q8_1(T_m, in_m, dtypes.float32),
                            (_alloc((T_m, in_m // 32, 8), dtypes.uint32), _alloc((T_m, in_m // 32, 2), dtypes.float32)),
                            Tensor(hx, device=dev))
      bm = 16 if use_mfma else 4
      mt = min(m_tot, m_tot // bm + E_m)
      t_i, t_e, t_o, t_c, t_t = ops.run_uop(
        DK.cdna_moe_route(m_tot, E_m, mt, 1, bm),
        (_alloc((m_tot,), dtypes.int32), _alloc((mt,), dtypes.int32), _alloc((mt,), dtypes.int32),
         _alloc((mt,), dtypes.int32), _alloc((2,), dtypes.int32)),
        Tensor(sel.reshape(-1), device=dev))
      if use_mfma:
        k_gu = DK.cdna_moe_iq1s_i8_mfma(hid_m, in_m, m_tot, mt, E_m, int(rg.size), K_m, 1, 1, 7.0, 1)
        k_dn = DK.cdna_moe_iq1s_i8_mfma(in_m, hid_m, m_tot, mt, E_m, int(rd.size), 1, 1, 0, 0.0, 0)
      else:
        k_gu = DK.cdna_moe_sdot4_batched(hid_m, in_m, m_tot, mt, E_m, qt, int(rg.size), K_m, bm, 1, 7.0, 1)
        k_dn = DK.cdna_moe_sdot4_batched(in_m, hid_m, m_tot, mt, E_m, qt, int(rd.size), 1, bm, 0, 0.0, 0)
      mq, mds = ops.run_uop(k_gu, (_alloc((m_tot, hid_m // 32, 8), dtypes.uint32), _alloc((m_tot, hid_m // 32, 2), dtypes.float32)),
                            trg, tru, xq, xds, lut, t_i, t_e, t_o, t_c, t_t)
      (xd,) = ops.run_uop(k_dn, (_alloc((m_tot, in_m), dtypes.float32),), trd, mq, mds, lut, t_i, t_e, t_o, t_c, t_t)
      got_m = xd.numpy().reshape(T_m, K_m, in_m)
      ref_m = np.zeros_like(got_m)
      for t in range(T_m):
        for k in range(K_m):
          e = int(sel[t, k])
          g = np.minimum(hx[t] @ wg[e].T, 7.0)
          u = np.clip(hx[t] @ wu[e].T, -7.0, 7.0)
          mid = g / (1.0 + np.exp(-np.clip(g, -40.0, 40.0))) * u
          ref_m[t, k] = mid @ wd[e].T
      rel = float(np.linalg.norm(got_m - ref_m) / (np.linalg.norm(ref_m) + 1e-6))
      assert rel < 0.03, f"moe qt={qt} mfma={use_mfma} rel err {rel:.4f}"

if __name__ == "__main__":
  unittest.main()
