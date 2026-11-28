import ast, pathlib, subprocess, sys, unittest
from unittest.mock import patch

import numpy as np
from tinygrad import Context, Device, Tensor, UOp, dtypes
from tinygrad.helpers import DEV
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.renderer.cstyle import HIPRenderer
from tinygrad.uop.ops import Ops

import slopkernels
from slopkernels.bench import _krun


def _amd_target() -> tuple[int, ...]|None:
  dev = Tensor.empty(1).device
  if not isinstance(dev, str) or dev.split(":")[0] != "AMD": return None
  t = getattr(Device[dev], "target", None)
  return t if t is not None and t[0] in (9, 11, 12) and isinstance(Device[dev].renderer, HIPRenderer) else None


def _make_q8_0(rng:np.random.Generator, rows:int, cols:int) -> tuple[Tensor, np.ndarray]:
  raw_np = np.zeros((rows * cols // 32, 34), dtype=np.uint8)
  raw_np[:, :2] = np.array([0.01], dtype=np.float16).view(np.uint8)
  q_i8 = rng.integers(-60, 60, size=(rows * cols // 32, 32), dtype=np.int8)
  raw_np[:, 2:] = q_i8.view(np.uint8)
  w_ref_np = (q_i8.astype(np.float32) * np.float32(np.float16(0.01))).reshape(rows, cols)
  return Tensor(raw_np.reshape(-1)).realize(), w_ref_np


def _sdpa_ref_np(q_np:np.ndarray, kv_np:np.ndarray, valid_len:int, causal:bool=False) -> np.ndarray:
  q, k, v = q_np.astype(np.float32), kv_np[0, :, :, :valid_len].astype(np.float32), kv_np[1, :, :, :valid_len].astype(np.float32)
  if (g := q.shape[1] // k.shape[1]) > 1: k, v = np.repeat(k, g, axis=1), np.repeat(v, g, axis=1)
  scores = np.einsum("bhmd,bhnd->bhmn", q, k) * np.float32(1.0 / np.sqrt(q.shape[-1]))
  if causal:
    m, n = q.shape[2], valid_len
    scores = np.where(np.arange(n)[None, :] <= (n - m) + np.arange(m)[:, None], scores, np.float32(-np.inf))
  p = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
  return np.einsum("bhmn,bhnd->bhmd", p / np.sum(p, axis=-1, keepdims=True), v)


class TestSlopKernelsUIR(unittest.TestCase):
  def test_narrow_api_and_purity_boundary(self):
    """slopkernels exposes only {get, generate_all}, uses pure UOp builders only, and tinygrad only calls get(name) in llm/model.py."""
    self.assertEqual(set(slopkernels.__all__), {"generate_all", "get"})
    pkg_dir = pathlib.Path(slopkernels.__file__).resolve().parent
    forbidden_names, forbidden_attrs = {"Tensor", "Buffer", "Device", "getenv", "nn"}, {"realize", "numpy", "item"}
    for p in [pkg_dir / "__init__.py", *(pkg_dir / "src").glob("*.py")]:
      tree = ast.parse(p.read_text())
      for node in ast.walk(tree):
        if isinstance(node, ast.Name): self.assertNotIn(node.id, forbidden_names, f"{p.name} must be pure UOp (found {node.id})")
        elif isinstance(node, ast.ImportFrom):
          for alias in node.names: self.assertNotIn(alias.name, forbidden_names, f"{p.name} must not import {alias.name}")
        elif isinstance(node, ast.Attribute): self.assertNotIn(node.attr, forbidden_attrs, f"{p.name} must not call .{node.attr}()")
    import tinygrad
    root = pathlib.Path(tinygrad.__file__).resolve().parent
    model_py = (root / "llm" / "model.py").resolve()
    for p in root.rglob("*.py"):
      if "slopkernels" not in (txt := p.read_text()): continue
      tree = ast.parse(txt)
      slop_imports = [n for n in ast.walk(tree)
                      if (isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("slopkernels"))
                      or (isinstance(n, ast.Import) and any(a.name.startswith("slopkernels") for a in n.names))]
      if p.resolve() == model_py:
        self.assertEqual(len(slop_imports), 1)
        imp = slop_imports[0]
        assert isinstance(imp, ast.ImportFrom)
        self.assertEqual((imp.module, [a.name for a in imp.names]), ("slopkernels", ["get"]))
        for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_load_kernel"):
          calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "get"]
          self.assertEqual(len(calls), 1)
          self.assertEqual((len(calls[0].args), len(calls[0].keywords)), (1, 0))
      else:
        self.assertEqual(slop_imports, [], f"{p} must not import slopkernels")
    tracked_uir = subprocess.run(["git", "ls-files", "*.uir"], cwd=str(root.parent), capture_output=True, text=True, check=False)
    if tracked_uir.returncode == 0:
      self.assertEqual(tracked_uir.stdout.strip(), "", f".uir files must not be tracked in git:\n{tracked_uir.stdout}")

  def test_generate_all_and_get_disk_roundtrip(self):
    """slopkernels.get(name) writes fresh color-free .uir to tinygrad/llm/kernels/ and round-trips through disk; release fallback reads disk .uir."""
    import tinygrad
    from tinygrad.llm import model as llm_model
    uir_dir = slopkernels.UIR_DIR
    self.assertEqual(uir_dir, (pathlib.Path(tinygrad.__file__).resolve().parent / "llm" / "kernels").resolve())
    sample = uir_dir / "cdna_gemm_f16.uir"
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_text("stale garbage\n", encoding="utf-8")
    slopkernels.get.cache_clear()
    u = slopkernels.get("cdna_gemm_f16")
    self.assertIsNotNone(u)
    assert u is not None
    self.assertIs(u.op, Ops.SINK)
    self.assertTrue(any(x.is_template for x in u.toposort()))
    self.assertNotIn("stale garbage", sample.read_text(encoding="utf-8"))
    self.assertNotIn("\x1b", sample.read_text(encoding="utf-8"))
    self.assertIsNone(slopkernels.get("nonexistent_llm_kernel"))
    all_uirs = slopkernels.generate_all()
    # Release mode: slopkernels absent, tinygrad/llm/kernels/<name>.uir present -> loaded & executable directly from disk.
    has_amd = _amd_target() is not None
    llm_model._load_kernel.cache_clear()
    llm_model._get_kernel.cache_clear()
    got_hc = None
    with patch.dict(sys.modules, {"slopkernels": None}):
      u_rel = llm_model._load_kernel("cdna_gemm_f16")
      self.assertIsNotNone(u_rel)
      assert u_rel is not None
      self.assertIs(u_rel.op, Ops.SINK)
      self.assertTrue(any(x.is_template for x in u_rel.toposort()))
      self.assertIsNone(llm_model._load_kernel("nonexistent_llm_kernel"))
      if has_amd:
        dev = Tensor.empty(1).device
        rng = np.random.default_rng(7)
        mix = Tensor(rng.normal(0, 0.2, (2, 24)).astype(np.float32)).realize()
        flat = Tensor(rng.normal(0, 0.5, (2, 128)).astype(np.float32)).realize()
        base = Tensor(rng.normal(0, 0.2, (24,)).astype(np.float32)).realize()
        scale = Tensor(rng.uniform(0.5, 1.5, (3,)).astype(np.float32)).realize()
        got_hc = llm_model._run_kernel("amd_hc_coeffs", (2, 24), dev, mix, flat, base, scale,
                                       tokens=2, features=128, iters=2, eps=1e-6, norm_eps=1e-6)
    if has_amd:
      self.assertIsNotNone(got_hc)
      assert got_hc is not None
      np.testing.assert_allclose(got_hc.numpy()[:, 8:].reshape(2, 4, 4).sum(-1), 1.0, rtol=2e-2, atol=2e-2)
    llm_model._load_kernel.cache_clear()
    llm_model._get_kernel.cache_clear()
    self.assertEqual(len(all_uirs), len(slopkernels._BUILDERS))
    self.assertEqual(len(list(uir_dir.glob("*.uir"))), len(all_uirs))
    self.assertLess(sum(len(v) for v in all_uirs.values()), 1_000_000)
    for name, uir in all_uirs.items():
      self.assertNotIn("\x1b", uir)
      self.assertIn("addrspace=TEMPLATE", uir)
      self.assertEqual((uir_dir / f"{name}.uir").read_text(encoding="utf-8").rstrip("\n"), uir)

  def test_exact_gemv_gemm_moe(self):
    if (tgt := _amd_target()) is None: self.skipTest("AMD required")
    dev = Tensor.empty(1).device
    assert dev is not None
    rng = np.random.default_rng(23)
    arch_gemm = "cdna" if tgt[0] == 9 else "rdna4" if tgt[0] == 12 else "rdna3"
    g0 = Tensor([0], dtype=dtypes.uint32).realize()
    # 1. Dense GEMV
    w_d_np = rng.standard_normal((64, 128)).astype(np.float16)
    x_d_np = rng.standard_normal((2, 128)).astype(np.float32)
    got_d = _krun("amd_gemv_f16_f32", (2, 64), dev, Tensor(w_d_np).realize(), Tensor(x_d_np).realize(),
                  tokens=2, out_features=64, in_blks=1, val_chunk=4).numpy()
    np.testing.assert_allclose(got_d, x_d_np @ w_d_np.astype(np.float32).T, rtol=2e-3, atol=2e-3)
    # 2. Quantized GEMV (direct) & WMMA (M=16)
    w_u8, w_ref_np = _make_q8_0(rng, 64, 1280)
    w_bytes = int(w_u8.numel())
    sel0 = Tensor([0], dtype=dtypes.int32).realize()
    x_q1_np = rng.standard_normal((2, 1280)).astype(np.float32)
    ref_q1 = x_q1_np @ w_ref_np.T
    got_q1 = _krun("amd_gemv_quant_f32", (2, 64), dev, w_u8, Tensor(x_q1_np).realize(), sel0, g0, qtype=8,
                   tokens=2, x_rows=2, out_features=64, in_features=1280, raw_bytes=w_bytes,
                   group_rows=0, use_sel=0, x_share=1, ndev=1, arch=tgt[0], num_experts=0).numpy()
    np.testing.assert_allclose(got_q1, ref_q1, rtol=3e-2, atol=2e-2 * np.abs(ref_q1).max())
    x_q16_np = rng.standard_normal((16, 1280)).astype(np.float16)
    ref_q16 = x_q16_np.astype(np.float32) @ w_ref_np.T
    got_q16 = _krun(f"{arch_gemm}_gemm_f16", (16, 64), dev, w_u8, Tensor(x_q16_np).realize(), g0, qtype=8,
                    m_blks=1, m_tiles=1, out_features=64, in_features=1280, raw_bytes=w_bytes).numpy()
    np.testing.assert_allclose(got_q16, ref_q16, rtol=2e-2, atol=2e-2 * np.abs(ref_q16).max())
    # 3. MoE decode
    mw_u8, mw_ref_np = _make_q8_0(rng, 4 * 16, 256)
    mw_ref_np = mw_ref_np.reshape(4, 16, 256)
    sel_m = Tensor(np.array([2, 0], dtype=np.int32)).realize()
    x_m_np = rng.standard_normal((1, 256)).astype(np.float32)
    got_m = _krun("amd_gemv_quant_f32", (2, 16), dev, mw_u8, Tensor(x_m_np).realize(), sel_m, g0, qtype=8,
                  tokens=2, x_rows=1, out_features=16, in_features=256, raw_bytes=int(mw_u8.numel()), group_rows=0,
                  use_sel=1, x_share=2, ndev=1, arch=tgt[0], num_experts=4).numpy()
    for j, eid in enumerate((2, 0)):
      np.testing.assert_allclose(got_m[j], mw_ref_np[eid] @ x_m_np[0], rtol=3e-2, atol=5e-2)

  def test_exact_flash_decode(self):
    if _amd_target() is None: self.skipTest("AMD required")
    dev, rng = Tensor.empty(1).device, np.random.default_rng(29)
    assert dev is not None
    # Non-pow2 GQA groups G=3,5,7 (G=1,2 tested in regression; G=6 dispatch verified in test_regression_quant_and_dispatch)
    kv_fa_np = rng.standard_normal((2, 1, 1, 128, 64)).astype(np.float16)
    kv_fa = Tensor(kv_fa_np).realize()
    for group in (3, 5, 7):
      with self.subTest(group=group):
        shape = (1, group, 1, 64)
        q_dec_np = rng.standard_normal(shape).astype(np.float16)
        got_fd = _krun("amd_flash_decode", shape, dev, Tensor(q_dec_np).realize(), kv_fa, UOp.const(53),
                       B=1, H_KV=1, G=group, d_blks=1, n_blks=2, C=2, valid_kv_offset=0).numpy()
        np.testing.assert_allclose(got_fd, _sdpa_ref_np(q_dec_np, kv_fa_np, 53), rtol=5e-3, atol=5e-3)

  def test_exact_flash_prefill(self):
    if (tgt := _amd_target()) is None or tgt[0] == 9: self.skipTest("RDNA3/RDNA4 required")
    dev, rng = Tensor.empty(1).device, np.random.default_rng(30)
    assert dev is not None
    arch_gemm = "rdna4" if tgt[0] == 12 else "rdna3"
    kv_fa_np = rng.standard_normal((2, 1, 1, 128, 64)).astype(np.float16)
    q_pre_np = rng.standard_normal((1, 2, 32, 64)).astype(np.float16)
    got_fp = _krun(f"{arch_gemm}_flash_attn", (1, 2, 32, 64), dev, Tensor(q_pre_np).realize(), Tensor(kv_fa_np).realize(),
                   UOp.const(64), UOp.const(32), B=1, H=2, H_KV=1, m_blks=1, d_blks=1, n_blks=4,
                   valid_kv_offset=0, q_start_from_end=1).numpy()
    np.testing.assert_allclose(got_fp, _sdpa_ref_np(q_pre_np, kv_fa_np, 64, causal=True), rtol=5e-3, atol=5e-3)

  def test_exact_gdn_and_hc(self):
    if (tgt := _amd_target()) is None: self.skipTest("AMD required")
    dev = Tensor.empty(1).device
    assert dev is not None
    rng = np.random.default_rng(33)
    # 1. Gated delta prefill (start_pos=0 resets, start_pos=3 preserves)
    q_np, k_np = rng.normal(0, 0.1, (1, 2, 4, 32)).astype(np.float32), rng.normal(0, 0.1, (1, 2, 4, 32)).astype(np.float32)
    v_np, b_np = rng.standard_normal((1, 2, 4, 8)).astype(np.float32), rng.uniform(0, 1, (1, 2, 4)).astype(np.float32)
    a_np, init_np = rng.uniform(0.8, 1.0, (1, 2, 4)).astype(np.float32), rng.normal(0, 0.2, (1, 2, 8, 32)).astype(np.float32)
    gd_q, gd_k, gd_v, gd_b, gd_a = (Tensor(arr).realize() for arr in (q_np, k_np, v_np, b_np, a_np.reshape(1, 2, 4, 1)))
    for sp in (0, 3):
      gd_s = Tensor(init_np.copy()).realize()
      st_ref, outs_ref = (np.zeros_like(init_np) if sp == 0 else init_np.copy()), []
      for t in range(4):
        st_ref *= a_np[:, :, t, None, None]
        delta = (v_np[:, :, t] - (st_ref * k_np[:, :, t, None]).sum(-1)) * b_np[:, :, t, None]
        st_ref += delta[..., None] * k_np[:, :, t, None]
        outs_ref.append((st_ref * q_np[:, :, t, None]).sum(-1))
      got_gd = _krun("amd_gated_delta", (1, 2, 4, 8), dev, gd_q, gd_k, gd_v, gd_b, gd_a, gd_s,
                     UOp.const(sp), batch=1, heads=2, tokens=4, v_tiles=2, k_blks=1, alpha_k=1, arch=tgt[0]).numpy()
      np.testing.assert_allclose(got_gd, np.stack(outs_ref, axis=2), rtol=2e-4, atol=2e-6)
      np.testing.assert_allclose(gd_s.numpy(), st_ref, rtol=2e-4, atol=2e-6)
    # 3. mHC coeffs
    hc_mix = Tensor(rng.normal(0, 0.2, (2, 24)).astype(np.float32)).realize()
    hc_flat = Tensor(rng.standard_normal((2, 128)).astype(np.float32)).realize()
    hc_base = Tensor(rng.normal(0, 0.2, (24,)).astype(np.float32)).realize()
    hc_scale = Tensor(rng.uniform(0.5, 1.5, (3,)).astype(np.float32)).realize()
    got_hc = _krun("amd_hc_coeffs", (2, 24), dev, hc_mix, hc_flat, hc_base, hc_scale,
                   tokens=2, features=128, iters=2, eps=1e-6, norm_eps=1e-6).numpy()
    np.testing.assert_allclose(got_hc[:, 8:].reshape(2, 4, 4).sum(-1), 1.0, rtol=2e-2, atol=2e-2)

  def test_multi_gpu_tp(self):
    if _amd_target() is None or not DEV.interface.startswith("MOCK"): self.skipTest("MOCK AMD required for 2-GPU TP")
    devs, rng = ("AMD:0", "AMD:1"), np.random.default_rng(31)
    sel0 = Tensor([0], dtype=dtypes.int32).shard(devs, axis=None).realize()
    g0 = Tensor([0], dtype=dtypes.uint32).shard(devs, axis=None).realize()
    # 1. Column-sharded GEMV
    w_u8, w_ref_np = _make_q8_0(rng, 64, 256)
    w_col = w_u8.reshape(64, -1).shard(devs, axis=0).flatten().realize()
    x_rep_np = rng.standard_normal((2, 256)).astype(np.float32)
    x_rep = Tensor(x_rep_np).shard(devs, axis=None).realize()
    got_col = _krun("amd_gemv_quant_f32", (2, 32), devs, w_col, x_rep, sel0, g0, axis=1, qtype=8,
                    tokens=2, x_rows=2, out_features=32, in_features=256, raw_bytes=int(w_col.uop.max_shard_shape[0]),
                    group_rows=0, use_sel=0, x_share=1, ndev=1, arch=12, num_experts=0)
    np.testing.assert_allclose(got_col.numpy(), x_rep_np @ w_ref_np.T, rtol=3e-2, atol=5e-2)
    # 2. Row-sharded GEMV (split-K all-reduce)
    w_u8_r, w_ref_r_np = _make_q8_0(rng, 32, 512)
    w_row = w_u8_r.reshape(32, 2, -1).permute(1, 0, 2).contiguous().shard(devs, axis=0).flatten().realize()
    x_sh_np = rng.standard_normal((2, 512)).astype(np.float32)
    x_sh = Tensor(x_sh_np).shard(devs, axis=1).realize()
    ref_row = x_sh_np @ w_ref_r_np.T
    got_row = _krun("amd_gemv_quant_f32", (2, 32), devs, w_row, x_sh, sel0, g0, axis=0, qtype=8,
                    tokens=2, x_rows=2, out_features=32, in_features=256, raw_bytes=int(w_row.uop.max_shard_shape[0]),
                    group_rows=0, use_sel=0, x_share=1, ndev=1, arch=12, num_experts=0).reshape(2, 2, 32).sum(0)
    np.testing.assert_allclose(got_row.numpy(), ref_row, rtol=3e-2, atol=2e-2 * np.abs(ref_row).max())
    # 3. Expert-sharded MoE
    mw_u8, mw_ref_np = _make_q8_0(rng, 4 * 16, 256)
    mw_sh = mw_u8.reshape(4, -1).shard(devs, axis=0).flatten().realize()
    sel_sh = Tensor(np.array([3, 1], dtype=np.int32)).shard(devs, axis=None).realize()
    xm_sh_np = rng.standard_normal((1, 256)).astype(np.float32)
    xm_sh = Tensor(xm_sh_np).shard(devs, axis=None).realize()
    got_ms = _krun("amd_gemv_quant_f32", (2, 16), devs, mw_sh, xm_sh, sel_sh, g0, axis=0, qtype=8, tokens=2, x_rows=1,
                   out_features=16, in_features=256, raw_bytes=int(mw_sh.uop.max_shard_shape[0]), group_rows=0,
                   use_sel=1, x_share=2, ndev=2, arch=12, num_experts=4).reshape(2, 2, 16).sum(0).numpy()
    for j, eid in enumerate((3, 1)):
      np.testing.assert_allclose(got_ms[j], mw_ref_np.reshape(4, 16, 256)[eid] @ xm_sh_np[0], rtol=3e-2, atol=5e-2)
    # 4. Head-sharded flash decode
    q_fa_np = rng.standard_normal((1, 4, 1, 64)).astype(np.float16)
    kv_fa_np = rng.standard_normal((2, 1, 2, 128, 64)).astype(np.float16)
    q_sh, kv_sh = Tensor(q_fa_np).shard(devs, axis=1).realize(), Tensor(kv_fa_np).shard(devs, axis=2).realize()
    got_fs = _krun("amd_flash_decode", (1, 2, 1, 64), devs, q_sh, kv_sh, UOp.const(41), axis=1,
                   B=1, H_KV=1, G=2, d_blks=1, n_blks=2, C=2, valid_kv_offset=0).numpy()
    np.testing.assert_allclose(got_fs, _sdpa_ref_np(q_fa_np, kv_fa_np, 41), rtol=5e-3, atol=5e-3)

  def test_bench_suite_invariants(self):
    """Benchmark suite covers all CORE_LLM ops, all 16 GGUF quants across GEMV/batch/GEMM/MoE, all categories, and zero uncategorized ops."""
    if _amd_target() is None: self.skipTest("AMD required")
    from slopkernels.bench import (_ALL_QUANTS, _CATS, _CORE_LLM_OPS, _BenchWorkspace, _build_benchmark_entries, _build_e2e_entries,
                                   _op_category)
    dev = Tensor.empty(1).device
    assert isinstance(dev, str)
    ws = _BenchWorkspace(dev)
    unit_entries, e2e_entries = _build_benchmark_entries(dev, ws), _build_e2e_entries(dev, ws)
    names = [e[0] for e in unit_entries] + [e[0] for e in e2e_entries]
    self.assertEqual(len(names), len(set(names)), "duplicate benchmark op names")
    name_set = set(names)
    self.assertEqual(_CORE_LLM_OPS - name_set, frozenset(), "missing CORE_LLM ops in benchmark suite")
    cats = {_op_category(n) for n in names}
    self.assertNotIn("other", cats)
    for cat in _CATS: self.assertIn(cat, cats)
    for qn in _ALL_QUANTS:
      self.assertIn(f"quant_gemv_{qn}_1x4096x4096", name_set)
      self.assertIn(f"quant_gemv_{qn}_4x4096x4096", name_set)
      self.assertIn(f"quant_gemm_{qn}_128x4096x4096", name_set)
      self.assertIn(f"moe_gemv_{qn}_E64k8_1024x2048", name_set)
      self.assertTrue(any(n.startswith(f"moe_prefill_{qn}_") for n in name_set), f"missing moe_prefill for {qn}")

  def test_regression_quant_and_dispatch(self):
    if (tgt := _amd_target()) is None: self.skipTest("AMD HIP renderer required")
    from tinygrad.llm.model import Linear, TransformerBlock, TransformerConfig
    from slopkernels.bench import _iq_lut, _packed_words
    dev, rng = Tensor.empty(1).device, np.random.default_rng(19)
    assert isinstance(dev, str)
    def _knames(t:Tensor) -> list[str]:
      with Context(ALLOW_DEVICE_USAGE=0): linear, _ = t.linear_with_externs()
      return [c.src[0].arg.name if c.src[0].arg else "" for c in linear.src if c.src[0].op is Ops.SINK]
    # 1. RDNA4 OTF FP8 IQ3_S GEMM accuracy across a 7.5x superblock scale jump (would clip >448 without sc_m scale)
    if tgt[0] == 12:
      m, n, k = 64, 2048, 512
      qtype, w_len, w_dt, _ = _packed_words(n, k, "IQ3_S")
      raw_tile = rng.integers(0x20, 0x38, size=(16, k // 256, 110), dtype=np.uint8)
      raw_tile[:, 0, :2], raw_tile[:, 0, 106:110] = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8), 0x00
      raw_tile[:, 1, :2], raw_tile[:, 1, 106:110] = np.frombuffer(np.float16(0.075).tobytes(), dtype=np.uint8), 0xff
      w_np = np.broadcast_to(raw_tile.reshape(16, -1)[None], (n // 16, 16, (k // 256) * 110)).reshape(-1).copy()
      w_u8, x, (lut, _) = Tensor(w_np, device=dev).realize(), Tensor(np.eye(m, k, k=256, dtype=np.float16), device=dev).realize(), _iq_lut(qtype, dev)
      out = _krun("rdna4_gemm_f16", (m, n), dev, w_u8, x, lut,
                  qtype=qtype, m_blks=1, m_tiles=4, out_features=n, in_features=k, raw_bytes=w_len * w_dt.itemsize)[:, :4].numpy()
      from gguf import GGMLQuantizationType, dequantize
      w4 = dequantize(raw_tile[:4].reshape(-1), GGMLQuantizationType(qtype)).reshape(4, k)
      np.testing.assert_allclose(out, w4[:, 256:320].T, rtol=8e-2, atol=1e-2)
    # 2. Unused PARAM slots (sel/grid) must not emit extra E/copy kernels or require ALLOW_DEVICE_USAGE
    w_u8, _ = _make_q8_0(rng, 64, 256)
    qlin = Linear(256, 64, bias=False)
    qlin.weight = ggml_data_to_tensor(w_u8, 64 * 256, 8).reshape(64, 256)
    qx_np = rng.standard_normal((1, 256)).astype(np.float32)
    qx = Tensor(qx_np).realize()
    self.assertEqual(_knames(qlin(qx)), ["linear_quant"])
    # 3. Unrealized f32->f16 dense weight must fuse in pure tinygrad (no cast kernel), while realized f16 and GGUF bitcast f16 use linear_f16_gemv
    w_f32_np = rng.standard_normal((48, 256)).astype(np.float32)
    w_f16_np = w_f32_np.astype(np.float16)
    dlin_lazy, dlin_f16, dlin_gguf = Linear(256, 48, bias=False), Linear(256, 48, bias=False), Linear(256, 48, bias=False)
    dlin_lazy.weight = Tensor(w_f32_np).realize().cast(dtypes.half)
    dlin_f16.weight = Tensor(w_f16_np).realize()
    dlin_gguf.weight = Tensor(w_f16_np.view(np.uint8).reshape(-1)).realize().bitcast(dtypes.half).reshape(48, 256)
    self.assertEqual(len(_knames(dlin_lazy(qx).sigmoid())), 1)
    self.assertEqual(_knames(dlin_f16(qx)), ["linear_f16_gemv"])
    self.assertEqual(_knames(dlin_gguf(qx)), ["linear_f16_gemv"])
    np.testing.assert_allclose(dlin_gguf(qx).numpy(), qx_np @ w_f16_np.astype(np.float32).T, rtol=3e-3, atol=3e-3)
    # 4. GQA group=6 (e.g. qwen3.8:27b H=24, H_KV=4) must dispatch amd_flash_decode
    cfg = TransformerConfig(num_blocks=1, dim=256, hidden_dim=256, n_heads=24, n_kv_heads=4, norm_eps=1e-6, vocab_size=64,
                            head_dim=64, rope_theta=10000.0, rope_dim=64, v_head_dim=64, max_context=128)
    blk = TransformerBlock(cfg)
    for p in (blk.attn_q.weight, blk.attn_k.weight, blk.attn_v.weight, blk.attn_output.weight): p.realize()
    bx = Tensor(rng.standard_normal((1, 1, 256)).astype(np.float32)).realize()
    blk._init_state(bx)
    attn_names = _knames(blk._attention(bx, (UOp.variable("start_pos", 0, 127).bind(5),)))
    self.assertIn("flash_decode_partial", attn_names)
    self.assertIn("flash_decode_combine", attn_names)

  def test_regression_flash_and_gdn(self):
    if (tgt := _amd_target()) is None: self.skipTest("AMD HIP renderer required")
    dev, rng = Tensor.empty(1).device, np.random.default_rng(43)
    assert isinstance(dev, str)
    # 1. amd_flash_decode with Gw==1 (MHA G=1, or G=2 with D=128) across multiple full KV blocks must not hoist d_r outside kb loop
    for g_dec, d_dec in ((1, 64), (2, 128)):
      kv_np = rng.standard_normal((2, 1, 1, 192, d_dec)).astype(np.float16)
      q_np = rng.standard_normal((1, g_dec, 1, d_dec)).astype(np.float16)
      got_m = _krun("amd_flash_decode", (1, g_dec, 1, d_dec), dev, Tensor(q_np).realize(), Tensor(kv_np).realize(), UOp.const(175),
                    B=1, H_KV=1, G=g_dec, d_blks=d_dec // 64, n_blks=3, C=1, valid_kv_offset=0).numpy()
      np.testing.assert_allclose(got_m, _sdpa_ref_np(q_np, kv_np, 175), rtol=5e-3, atol=5e-3)
    # 2. Flash attention prefill at D=512 (d_blks=8) must fit 64KB LDS and match reference on both RDNA3 & RDNA4
    if tgt[0] in (11, 12):
      arch_fa = "rdna4_flash_attn" if tgt[0] == 12 else "rdna3_flash_attn"
      q512_np = rng.normal(0, 0.2, (1, 2, 32, 512)).astype(np.float16)
      kv512_np = rng.normal(0, 0.2, (2, 1, 1, 64, 512)).astype(np.float16)
      got_512 = _krun(arch_fa, (1, 2, 32, 512), dev, Tensor(q512_np).realize(), Tensor(kv512_np).realize(), UOp.const(45), UOp.const(32),
                      B=1, H=2, H_KV=1, m_blks=1, d_blks=8, n_blks=2, valid_kv_offset=0, q_start_from_end=1).numpy()
      np.testing.assert_allclose(got_512, _sdpa_ref_np(q512_np, kv512_np, 45, causal=True), rtol=5e-3, atol=5e-3)

  def _test_gdn_d192(self, ak_192:int):
    if (tgt := _amd_target()) is None: self.skipTest("AMD HIP renderer required")
    dev, rng = Tensor.empty(1).device, np.random.default_rng(47 + ak_192)
    assert isinstance(dev, str)
    q_np, k_np = rng.normal(0, 0.05, (1, 1, 16, 192)).astype(np.float32), rng.normal(0, 0.05, (1, 1, 16, 192)).astype(np.float32)
    v_np, b_np = rng.normal(0, 0.2, (1, 1, 16, 32)).astype(np.float32), rng.uniform(0.05, 0.15, (1, 1, 16)).astype(np.float32)
    a_np, s_np = rng.uniform(0.85, 0.95, (1, 1, 16, ak_192)).astype(np.float32), rng.normal(0, 0.1, (1, 1, 32, 192)).astype(np.float32)
    q192, k192, v192, b192, a192, s192 = (Tensor(x.copy()).realize() for x in (q_np, k_np, v_np, b_np, a_np, s_np))
    st_r, outs_r = s_np[0, 0].copy(), []
    for t_i in range(16):
      st_r = st_r * a_np[0, 0, t_i]
      st_r = st_r + np.outer((v_np[0, 0, t_i] - st_r @ k_np[0, 0, t_i]) * b_np[0, 0, t_i], k_np[0, 0, t_i])
      outs_r.append(st_r @ q_np[0, 0, t_i])
    got_192 = _krun("amd_gated_delta", (1, 1, 16, 32), dev, q192, k192, v192, b192, a192, s192,
                    UOp.const(1), batch=1, heads=1, tokens=16, v_tiles=8, k_blks=6, alpha_k=ak_192, arch=tgt[0]).numpy()
    np.testing.assert_allclose(got_192[0, 0], np.stack(outs_r), rtol=2e-3, atol=2e-4)
    np.testing.assert_allclose(s192.numpy()[0, 0], st_r, rtol=2e-3, atol=2e-4)

  def test_regression_gdn_d192(self): self._test_gdn_d192(1)
  def test_regression_kda_d192(self): self._test_gdn_d192(192)

  def test_regression_symbolic_vars(self):
    """Runtime symbolic UOp.variable bindings (as used by tinygrad/llm/model.py) across multiple dynamic values."""
    if (tgt := _amd_target()) is None: self.skipTest("AMD HIP renderer required")
    dev, rng = Tensor.empty(1).device, np.random.default_rng(53)
    assert isinstance(dev, str)
    v_dec = UOp.variable("valid_kv_len", 1, 128)
    kv_sym_np = rng.standard_normal((2, 1, 1, 128, 64)).astype(np.float16)
    q_sym_np = rng.standard_normal((1, 2, 1, 64)).astype(np.float16)
    kv_sym, q_sym = Tensor(kv_sym_np).realize(), Tensor(q_sym_np).realize()
    for vl in (1, 65, 127):
      got_s = _krun("amd_flash_decode", (1, 2, 1, 64), dev, q_sym, kv_sym, v_dec.bind(vl),
                    B=1, H_KV=1, G=2, d_blks=1, n_blks=2, C=2, valid_kv_offset=0).numpy()
      np.testing.assert_allclose(got_s, _sdpa_ref_np(q_sym_np, kv_sym_np, vl), rtol=5e-3, atol=5e-3)
    if tgt[0] != 9:
      v_pre = UOp.variable("valid_kv_len", 32, 128)
      arch_fa = "rdna4_flash_attn" if tgt[0] == 12 else "rdna3_flash_attn"
      q_ps_np = rng.standard_normal((1, 2, 32, 64)).astype(np.float16)
      q_ps = Tensor(q_ps_np).realize()
      for vl in (33, 96):
        got_ps = _krun(arch_fa, (1, 2, 32, 64), dev, q_ps, kv_sym, v_pre.bind(vl), UOp.const(32),
                       B=1, H=2, H_KV=1, m_blks=1, d_blks=1, n_blks=4, valid_kv_offset=0, q_start_from_end=1).numpy()
        np.testing.assert_allclose(got_ps, _sdpa_ref_np(q_ps_np, kv_sym_np, vl, causal=True), rtol=5e-3, atol=5e-3)
    sp_v = UOp.variable("start_pos", 0, 1024)
    q_np, k_np = rng.normal(0, 0.1, (1, 1, 16, 64)).astype(np.float32), rng.normal(0, 0.1, (1, 1, 16, 64)).astype(np.float32)
    v_np, b_np = rng.normal(0, 0.2, (1, 1, 16, 16)).astype(np.float32), rng.uniform(0.05, 0.2, (1, 1, 16)).astype(np.float32)
    a_np, init_st = rng.uniform(0.85, 0.95, (1, 1, 16, 1)).astype(np.float32), rng.normal(0, 0.2, (1, 1, 16, 64)).astype(np.float32)
    gd_q, gd_k, gd_v, gd_b, gd_a = (Tensor(x).realize() for x in (q_np, k_np, v_np, b_np, a_np))
    for sp_val in (0, 16):
      gd_s = Tensor(init_st.copy()).realize()
      st_r, outs_r = (np.zeros_like(init_st) if sp_val == 0 else init_st.copy()), []
      for t_i in range(16):
        st_r = st_r * a_np[:, :, t_i, :, None]
        delta = (v_np[:, :, t_i] - (st_r * k_np[:, :, t_i, None]).sum(-1)) * b_np[:, :, t_i, None]
        st_r = st_r + delta[..., None] * k_np[:, :, t_i, None]
        outs_r.append((st_r * q_np[:, :, t_i, None]).sum(-1))
      got_gs = _krun("amd_gated_delta", (1, 1, 16, 16), dev, gd_q, gd_k, gd_v, gd_b, gd_a, gd_s, sp_v.bind(sp_val),
                     batch=1, heads=1, tokens=16, v_tiles=4, k_blks=2, alpha_k=1, arch=tgt[0]).numpy()
      np.testing.assert_allclose(got_gs, np.stack(outs_r, axis=2), rtol=2e-3, atol=2e-4)
      np.testing.assert_allclose(gd_s.numpy(), st_r, rtol=2e-3, atol=2e-4)

  def test_where_f16_branches(self):
    """Exercise every Ops.WHERE branch in amd_gemv_f16_f32 and verify exactness."""
    if _amd_target() is None: self.skipTest("AMD HIP renderer required")
    dev, rng = Tensor.empty(1).device, np.random.default_rng(77)
    assert isinstance(dev, str)
    # base (tok=1 inf%256!=0), fdot2_1t (wk=1, wk>1 wr=1, non-div4 outf, wr=4), lds_mt (tok=2 inf%1024==0 outf>=1024)
    for tok, outf, inf in [(1, 64, 128), (1, 64, 256), (1, 63, 512), (1, 1024, 512), (1, 2048, 1024), (2, 1024, 1024)]:
      w_np, x_np = rng.standard_normal((outf, inf)).astype(np.float16), rng.standard_normal((tok, inf)).astype(np.float32)
      vc = 4 if inf % 128 == 0 else 1
      got = _krun("amd_gemv_f16_f32", (tok, outf), dev, Tensor(w_np).realize(), Tensor(x_np).realize(),
                  tokens=tok, out_features=outf, in_blks=inf // (32 * vc), val_chunk=vc).numpy()
      ref_d = x_np @ w_np.astype(np.float32).T
      np.testing.assert_allclose(got, ref_d, rtol=5e-3, atol=5e-3 * max(1.0, float(np.abs(ref_d).max())))

  def test_where_quant_branches(self):
    """Exercise every Ops.WHERE branch in amd_gemv_quant_f32 (sdot4, iq4_lds, direct, moe_fp8, row_mask)."""
    if (tgt := _amd_target()) is None: self.skipTest("AMD HIP renderer required")
    dev, rng = Tensor.empty(1).device, np.random.default_rng(79)
    assert isinstance(dev, str)
    g0, sel0 = Tensor([0], dtype=dtypes.uint32).realize(), Tensor([0], dtype=dtypes.int32).realize()
    if tgt[0] >= 11:
      w8, w8_ref_np = _make_q8_0(rng, 16, 1024)
      x4_np = rng.standard_normal((4, 1024)).astype(np.float32)
      ref4 = x4_np @ w8_ref_np.T
      got4 = _krun("amd_gemv_quant_f32", (4, 16), dev, w8, Tensor(x4_np).realize(), sel0, g0, qtype=8, tokens=4, x_rows=4, out_features=16,
                   in_features=1024, raw_bytes=int(w8.numel()), group_rows=0, use_sel=0, x_share=1, ndev=1, arch=tgt[0], num_experts=0).numpy()
      np.testing.assert_allclose(got4, ref4, rtol=4e-2, atol=3e-2 * np.abs(ref4).max())
      from gguf import GGMLQuantizationType, dequantize
      for tok, outf, inf in [(1, 8, 2048), (1, 6, 2048), (1, 8, 6144), (1, 8, 8192), (2, 8, 2048), (1, 8, 256)]:
        raw_np = rng.integers(0, 256, size=(outf * inf // 256, 136), dtype=np.uint8)
        raw_np[:, :2] = np.array([0.01], dtype=np.float16).view(np.uint8)
        raw_flat = raw_np.reshape(-1)
        w_ref_np = dequantize(raw_flat, GGMLQuantizationType(23)).reshape(outf, inf)
        xq_np = rng.standard_normal((tok, inf)).astype(np.float32)
        ref = xq_np @ w_ref_np.T
        got = _krun("amd_gemv_quant_f32", (tok, outf), dev, Tensor(raw_flat).realize(), Tensor(xq_np).realize(), sel0, g0, qtype=23,
                    tokens=tok, x_rows=tok, out_features=outf, in_features=inf, raw_bytes=int(raw_flat.size), group_rows=0,
                    use_sel=0, x_share=1, ndev=1, arch=tgt[0], num_experts=0).numpy()
        np.testing.assert_allclose(got, ref, rtol=3e-2, atol=2e-2 * np.abs(ref).max())
    # _direct_gemv_body row_mask early-skip: -1 (below 0) and n_exp (above local_experts) must return exact 0.0
    mw_u8, mw_ref_np = _make_q8_0(rng, 4 * 64, 256)
    mw_np = mw_ref_np.reshape(4, 64, 256)
    sel_oob = np.array([2, -1, 4, 0, -1, 3, 5, 1], dtype=np.int32)
    xm_oob_np = rng.standard_normal((8, 256)).astype(np.float32)
    got_oob = _krun("amd_gemv_quant_f32", (8, 64), dev, mw_u8, Tensor(xm_oob_np).realize(), Tensor(sel_oob, dtype=dtypes.int32).realize(), g0,
                    qtype=8, tokens=8, x_rows=8, out_features=64, in_features=256, raw_bytes=int(mw_u8.numel()),
                    group_rows=0, use_sel=1, x_share=1, ndev=1, arch=tgt[0], num_experts=4).numpy()
    for i, eid in enumerate(sel_oob):
      if eid < 0 or eid >= 4: np.testing.assert_array_equal(got_oob[i], 0.0)
      else: np.testing.assert_allclose(got_oob[i], mw_np[int(eid)] @ xm_oob_np[i], rtol=3e-2, atol=3e-2)
    if tgt[0] == 12:
      sel16_np = rng.integers(0, 4, size=(16,), dtype=np.int32)
      xm16_np = rng.standard_normal((16, 256)).astype(np.float32)
      got16 = _krun("amd_gemv_quant_f32", (16, 64), dev, mw_u8, Tensor(xm16_np).realize(), Tensor(sel16_np).realize(), g0, qtype=8,
                    tokens=16, x_rows=16, out_features=64, in_features=256, raw_bytes=int(mw_u8.numel()), group_rows=0,
                    use_sel=1, x_share=1, ndev=1, arch=12, num_experts=4).numpy()
      ref16 = np.stack([mw_np[int(eid)] @ xm16_np[i] for i, eid in enumerate(sel16_np)])
      np.testing.assert_allclose(got16, ref16, rtol=6e-2, atol=5e-2 * np.abs(ref16).max())
      # rdna4_flash_attn qm=2 branch (M>=512, D<=128) & rdna4_gemm_f16 tok>=1024 FP8 branch (real GPU; too large for MockGPU emu)
      if not DEV.interface.startswith("MOCK"):
        kv_512_np = rng.standard_normal((2, 1, 2, 512, 64)).astype(np.float16)
        q_512_np = rng.standard_normal((1, 4, 512, 64)).astype(np.float16)
        got_qm2 = _krun("rdna4_flash_attn", (1, 4, 512, 64), dev, Tensor(q_512_np).realize(), Tensor(kv_512_np).realize(),
                        UOp.const(512), UOp.const(512), B=1, H=4, H_KV=2, m_blks=16, d_blks=1, n_blks=16,
                        valid_kv_offset=0, q_start_from_end=1).numpy()
        np.testing.assert_allclose(got_qm2, _sdpa_ref_np(q_512_np, kv_512_np, 512, causal=True), rtol=5e-3, atol=5e-3)
        w8g, w8g_ref_np = _make_q8_0(rng, 2048, 512)
        x1024_np = rng.standard_normal((1024, 512)).astype(np.float16)
        got1024 = _krun("rdna4_gemm_f16", (1024, 2048), dev, w8g, Tensor(x1024_np).realize(), g0, qtype=8,
                        m_blks=16, m_tiles=4, out_features=2048, in_features=512, raw_bytes=int(w8g.numel())).numpy()
        ref1024 = x1024_np.astype(np.float32) @ w8g_ref_np.T
        np.testing.assert_allclose(got1024, ref1024, rtol=5e-2, atol=4e-2 * np.abs(ref1024).max())

  def _e2e_helpers(self, seed:int):
    from tinygrad.llm.model import Linear, TransformerConfig
    rng = np.random.default_rng(seed)
    def _q8_lin(lin:Linear) -> None:
      raw_u8, w_ref_np = _make_q8_0(rng, lin.out_features, lin.in_features)
      lin.ggml_type, lin.packed, lin.shard_axis, lin.weight = 8, raw_u8, None, Tensor(w_ref_np).realize()
    def _q8_exp(ew) -> None:
      ne, of, inf = int(ew.weight.shape[0]), int(ew.weight.shape[1]), ew.in_features
      raw_u8, w_ref_np = _make_q8_0(rng, ne * of, inf)
      ew.ggml_type, ew.packed, ew.weight = 8, raw_u8, Tensor(w_ref_np.reshape(ne, of, inf)).realize()
    def _cfg(**kw) -> TransformerConfig:
      return TransformerConfig(dim=128, hidden_dim=128, n_heads=4, n_kv_heads=2, head_dim=64, norm_eps=1e-5, rope_theta=10000.0,
                               rope_dim=64, v_head_dim=64, max_context=64, vocab_size=64, num_blocks=1, **kw)
    def _cmp(fn, rtol:float=4e-2, atol:float=4e-2) -> None:
      with Context(SLOP=1): got = fn().numpy()
      with Context(SLOP=0): ref = fn().numpy()
      np.testing.assert_allclose(got, ref, rtol=rtol, atol=max(atol, rtol * float(np.max(np.abs(ref)))))
    return rng, _q8_lin, _q8_exp, _cfg, _cmp

  def test_e2e_dense_decode(self):
    """End-to-end dense TransformerBlock decode (T=1) + biased/grouped Linear numerical equivalence (SLOP=1 vs SLOP=0)."""
    if _amd_target() is None: self.skipTest("AMD HIP renderer required")
    from tinygrad.llm.model import Linear, TransformerBlock
    rng, _q8_lin, _, _cfg, _cmp = self._e2e_helpers(123)
    blk = TransformerBlock(_cfg())
    for nm in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"): _q8_lin(getattr(blk, nm))
    for nm in ("attn_norm", "ffn_norm"): getattr(blk, nm).weight = Tensor.ones(128).realize()
    x1 = Tensor(rng.normal(0, 0.3, (1, 1, 128)).astype(np.float32)).realize()
    blk._init_state(x1)
    kv0_np = rng.normal(0, 0.2, tuple(int(d) for d in blk.cache_kv.shape)).astype(np.float16)
    blk.freqs_cis = blk.freqs_cis.contiguous().realize()
    sp_v = UOp.variable("start_pos", 1, 63)
    def _run_t1():
      blk.cache_kv = Tensor(kv0_np).realize()
      return blk(x1, (sp_v.bind(17),))[0]
    _cmp(_run_t1)
    lin_b = Linear(128, 32, bias=True)
    lin_b.weight = Tensor(rng.normal(0, 0.2, (32, 128)).astype(np.float16)).realize()
    lin_b.bias = Tensor(rng.normal(0, 0.2, (32,)).astype(np.float16)).realize()
    _cmp(lambda: lin_b(x1.reshape(1, 128)), rtol=1e-2, atol=1e-2)
    lin_g = Linear(128, 64, bias=False, groups=2)
    _q8_lin(lin_g)
    xg = Tensor(rng.normal(0, 0.3, (1, 2, 128)).astype(np.float32)).realize()
    _cmp(lambda: lin_g(xg))

  def test_e2e_dense_prefill(self):
    """End-to-end TransformerBlock._attention prefill (T=32, flash_attn + gemm_f16) numerical equivalence (SLOP=1 vs SLOP=0)."""
    if _amd_target() is None: self.skipTest("AMD HIP renderer required")
    from tinygrad.llm.model import TransformerBlock
    rng, _q8_lin, _, _cfg, _cmp = self._e2e_helpers(125)
    blk = TransformerBlock(_cfg())
    for nm in ("attn_q", "attn_k", "attn_v", "attn_output"): _q8_lin(getattr(blk, nm))
    x32 = Tensor(rng.normal(0, 0.3, (1, 32, 128)).astype(np.float32)).realize()
    blk._init_state(x32)
    kv0_np = rng.normal(0, 0.2, tuple(int(d) for d in blk.cache_kv.shape)).astype(np.float16)
    blk.freqs_cis = blk.freqs_cis.contiguous().realize()
    def _run_t32():
      blk.cache_kv = Tensor(kv0_np).realize()
      return blk._attention(x32, (0,))
    _cmp(_run_t32, rtol=8e-2, atol=8e-2)

  def test_e2e_moe_block(self):
    """End-to-end MoE FFN (decode T=1 & symbolic-T padded prefill sel.pad_to(-1)) numerical equivalence (SLOP=1 vs SLOP=0)."""
    if _amd_target() is None: self.skipTest("AMD HIP renderer required")
    from tinygrad.llm.model import TransformerBlock
    rng, _, _q8_exp, _cfg, _cmp = self._e2e_helpers(127)
    blkm = TransformerBlock(_cfg(num_experts=4, num_experts_per_tok=2))
    blkm.ffn_gate_inp.weight = Tensor(rng.normal(0, 0.2, (4, 128)).astype(np.float32)).realize()
    for nm in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"): _q8_exp(getattr(blkm, nm))
    x1 = Tensor(rng.normal(0, 0.3, (1, 1, 128)).astype(np.float32)).realize()
    _cmp(lambda: blkm._feed_forward(x1))
    x32 = Tensor(rng.normal(0, 0.3, (1, 32, 128)).astype(np.float32)).realize()
    t_v = UOp.variable("T", 1, 32)
    _cmp(lambda: blkm._feed_forward(x32[:, :t_v.bind(4), :]).pad_to((1, 32, 128))[:, :4, :], rtol=8e-2, atol=8e-2)

  def test_e2e_gdn_block(self):
    """End-to-end GatedDeltaNetBlock._attention (sp=0 & sp=5) numerical equivalence (SLOP=1 vs SLOP=0)."""
    if _amd_target() is None: self.skipTest("AMD HIP renderer required")
    from tinygrad.llm.model import GatedDeltaNetBlock, SSMConfig
    rng, _q8_lin, _, _cfg, _cmp = self._e2e_helpers(131)
    x1 = Tensor(rng.normal(0, 0.3, (1, 1, 128)).astype(np.float32)).realize()
    ssm = SSMConfig(conv_kernel=4, state_size=32, group_count=2, time_step_rank=2, inner_size=64)
    blkg = GatedDeltaNetBlock(_cfg(ssm=ssm), ssm)
    for nm in ("attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta", "ssm_out"):
      if hasattr(blkg, nm): _q8_lin(getattr(blkg, nm))
    blkg.ssm_norm.weight = Tensor.ones(blkg.ssm_norm.weight.shape).realize()
    blkg.ssm_conv1d["weight"] = Tensor(rng.normal(0, 0.2, tuple(int(d) for d in blkg.ssm_conv1d["weight"].shape)).astype(np.float32)).realize()
    blkg.ssm_dt["bias"] = Tensor.zeros(blkg.ssm_dt["bias"].shape).realize()
    blkg.ssm_a = Tensor.full(blkg.ssm_a.shape, -0.5).realize()
    blkg._init_state(x1)
    c0_np = rng.normal(0, 0.2, tuple(int(d) for d in blkg.conv_state.shape)).astype(np.float32)
    r0_np = rng.normal(0, 0.2, tuple(int(d) for d in blkg.recurrent_state.shape)).astype(np.float32)
    for sp_g in (0, 5):
      def _run_gdn(sp_val=sp_g):
        blkg.conv_state, blkg.recurrent_state = Tensor(c0_np).realize(), Tensor(r0_np).realize()
        return blkg._attention(x1, (UOp.variable("start_pos", 0, 63).bind(sp_val),))
      _cmp(_run_gdn)
    # Also verify prefill T=16 (gated_delta_wmma + causal conv1d) matches 16 sequential T=1 decode steps (cached, already verified vs SLOP=0).
    x16_np = rng.normal(0, 0.2, (1, 16, 128)).astype(np.float32)
    blkg.conv_state, blkg.recurrent_state = Tensor(c0_np).realize(), Tensor(r0_np).realize()
    with Context(SLOP=1): got_pre = blkg._attention(Tensor(x16_np).realize(), (0,)).numpy()
    blkg.conv_state, blkg.recurrent_state = Tensor(c0_np).realize(), Tensor(r0_np).realize()
    sp_v = UOp.variable("start_pos", 0, 63)
    with Context(SLOP=1):
      ref_pre = np.concatenate([blkg._attention(Tensor(x16_np[:, i:i+1]).realize(), (sp_v.bind(i),)).numpy() for i in range(16)], axis=1)
    np.testing.assert_allclose(got_pre, ref_pre, rtol=5e-2, atol=max(5e-2, 5e-2 * float(np.max(np.abs(ref_pre)))))

  def test_e2e_hc_block(self):
    """End-to-end HyperConnection (mHC) numerical equivalence (SLOP=1 vs SLOP=0)."""
    if _amd_target() is None: self.skipTest("AMD HIP renderer required")
    from tinygrad.llm.model import HCConfig, HyperConnection
    rng, _, _, _cfg, _cmp = self._e2e_helpers(133)
    hc = HyperConnection(_cfg(hc=HCConfig(count=4, sinkhorn_iters=2, eps=1e-6)))
    hc.fn.weight = Tensor(rng.normal(0, 0.1, tuple(int(d) for d in hc.fn.weight.shape)).astype(np.float32)).realize()
    hc.base["weight"] = Tensor(rng.normal(0, 0.1, tuple(int(d) for d in hc.base["weight"].shape)).astype(np.float32)).realize()
    hc.scale["weight"] = Tensor.ones(hc.scale["weight"].shape).realize()
    xhc = Tensor(rng.normal(0, 0.3, (1, 1, 4, 128)).astype(np.float32)).realize()
    _cmp(lambda: hc(xhc, lambda h: (h * 0.5, None))[0])

if __name__ == "__main__":
  unittest.main()
