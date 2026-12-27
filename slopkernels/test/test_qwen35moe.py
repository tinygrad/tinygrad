import unittest
from unittest.mock import patch

import numpy as np
from tinygrad import Context, Device, Tensor, dtypes
from tinygrad.helpers import DEV
from tinygrad.renderer.cstyle import HIPRenderer

from slopkernels.models import qwen35moe as qwen35moe_mod
from slopkernels.specs.ops import finalize_logits
from slopkernels.specs.qwen35moe import Qwen35MoEConfig, qwen35moe_spec


def _amd_rdna_target() -> tuple[int, ...]|None:
  dev = Tensor.empty(1).device
  if not isinstance(dev, str) or dev.split(":")[0] != "AMD": return None
  t = getattr(Device[dev], "target", None)
  return t if t is not None and t[0] in (11, 12) and isinstance(Device[dev].renderer, HIPRenderer) else None

def _fake_gguf_builders(rng:np.random.Generator):
  entries, w_ref = {}, {}
  def add_q(name:str, shape:tuple[int, ...]):
    rows, inf = int(np.prod(shape[:-1])), shape[-1]
    raw = np.zeros((rows * inf // 32, 34), dtype=np.uint8)
    raw[:, :2] = np.array([0.02], dtype=np.float16).view(np.uint8)
    q = rng.integers(-40, 40, size=(rows * inf // 32, 32), dtype=np.int8)
    raw[:, 2:] = q.view(np.uint8)
    w_ref[name] = Tensor((q.astype(np.float32) * np.float32(np.float16(0.02))).reshape(shape), device="CPU").realize()
    entries[name] = (Tensor(raw.reshape(-1), device="CPU"), shape, 8)
  def add_f(name:str, shape:tuple[int, ...], mean:float=1.0, std:float=0.08):
    arr = rng.normal(mean, std, shape).astype(np.float32)
    w_ref[name] = Tensor(arr.astype(np.float16).astype(np.float32), device="CPU").realize()
    entries[name] = (Tensor(arr.view(np.uint8).reshape(-1), device="CPU"), shape, 0)
  return entries, w_ref, add_q, add_f

def _spy_logits(mod, vocab_size:int):
  orig, buf = mod.sample, Tensor.empty(1, vocab_size, dtype=dtypes.float32).realize()
  def _s(lg:Tensor, temp:Tensor, vs:int, scale:float=1.0, softcap:float=0.0) -> Tensor:
    st = buf.assign(finalize_logits(lg, vs, scale, softcap)[:, :vs]).uop
    return Tensor(orig(lg, temp, vs, scale, softcap).uop.after(st))
  return patch.object(mod, "sample", _s), buf


def _make_qwen35moe_entries(rng:np.random.Generator, ctx:int=96):
  D, H, H_kv, D_h, R_d, V, PV = 64, 2, 1, 64, 32, 60, 64
  K_c, H_k, H_v, D_k, D_v = 4, 1, 2, 64, 32
  E, K_exp, H_exp, H_sh = 20, 4, 32, 32
  conv_ch = 2 * H_k * D_k + H_v * D_v
  kv = {
    "general.architecture": "qwen35moe", "qwen35moe.block_count": 2, "qwen35moe.embedding_length": D,
    "qwen35moe.attention.head_count": H, "qwen35moe.attention.head_count_kv": H_kv, "qwen35moe.attention.key_length": D_h,
    "qwen35moe.rope.dimension_count": R_d, "qwen35moe.vocab_size": V, "qwen35moe.context_length": ctx,
    "qwen35moe.full_attention_interval": 2, "qwen35moe.rope.freq_base": 10000.0, "qwen35moe.attention.layer_norm_rms_epsilon": 1e-6,
    "qwen35moe.ssm.conv_kernel": K_c, "qwen35moe.ssm.group_count": H_k, "qwen35moe.ssm.time_step_rank": H_v,
    "qwen35moe.ssm.state_size": D_k, "qwen35moe.ssm.inner_size": H_v * D_v,
    "qwen35moe.expert_count": E, "qwen35moe.expert_used_count": K_exp, "qwen35moe.expert_feed_forward_length": H_exp,
    "qwen35moe.expert_shared_feed_forward_length": H_sh, "tokenizer.ggml.tokens": [str(i) for i in range(V)],
  }
  entries, w_ref, _add_q, _add_f = _fake_gguf_builders(rng)
  _add_f("token_embd.weight", (PV, D), 0.0, 0.2)
  _add_q("output.weight", (PV, D))
  _add_f("output_norm.weight", (D,))
  for i in range(2):
    p = f"blk.{i}."
    for k in ("attn_norm", "post_attention_norm"): _add_f(p + k + ".weight", (D,))
    _add_f(p + "ffn_gate_inp.weight", (E, D), 0.0, 0.2)
    _add_q(p + "ffn_gate_exps.weight", (E, H_exp, D))
    _add_q(p + "ffn_up_exps.weight", (E, H_exp, D))
    _add_q(p + "ffn_down_exps.weight", (E, D, H_exp))
    _add_q(p + "ffn_gate_shexp.weight", (H_sh, D))
    _add_q(p + "ffn_up_shexp.weight", (H_sh, D))
    _add_q(p + "ffn_down_shexp.weight", (D, H_sh))
    _add_f(p + "ffn_gate_inp_shexp.weight", (D,), 0.0, 0.2)
    if i == 0:
      _add_q(p + "attn_qkv.weight", (conv_ch, D))
      _add_q(p + "attn_gate.weight", (H_v * D_v, D))
      _add_f(p + "ssm_beta.weight", (H_v, D), 0.0, 0.2)
      _add_f(p + "ssm_alpha.weight", (H_v, D), 0.0, 0.2)
      _add_f(p + "ssm_dt.bias", (H_v,), 0.0, 0.2)
      _add_f(p + "ssm_a", (H_v,), -0.5, 0.1)
      _add_f(p + "ssm_conv1d.weight", (conv_ch, K_c), 0.0, 0.2)
      _add_f(p + "ssm_norm.weight", (D_v,))
      _add_q(p + "ssm_out.weight", (D, H_v * D_v))
    else:
      _add_q(p + "attn_q.weight", (2 * H * D_h, D))
      for k in ("attn_k", "attn_v"): _add_q(p + k + ".weight", (H_kv * D_h, D))
      _add_q(p + "attn_output.weight", (D, H * D_h))
      for k in ("attn_q_norm", "attn_k_norm"): _add_f(p + k + ".weight", (D_h,))
  return kv, entries, w_ref


class TestQwen35MoE(unittest.TestCase):
  def test_qwen35moe_spec_smoke(self):
    kv, _, w_ref = _make_qwen35moe_entries(np.random.default_rng(401), ctx=16)
    cfg = Qwen35MoEConfig.from_kv(kv, w_ref, max_context=16)
    with Context(DEV="CPU"):
      out = qwen35moe_spec(Tensor([[1, 2, 3, 4]], dtype=dtypes.int32, device="CPU"), w_ref, cfg).numpy()
    self.assertEqual(out.shape, (1, 4, 64))
    self.assertTrue(np.isfinite(out[:, :, :cfg.vocab_size]).all())

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_qwen35moe_jits_equiv_to_spec(self):
    if _amd_rdna_target() is None: self.skipTest("AMD RDNA3/4 HIP renderer required")
    from tinygrad.llm.model import Transformer
    from tinygrad.llm.runner import LLMRunner
    ctx = 96
    kv, entries, w_ref = _make_qwen35moe_entries(np.random.default_rng(401), ctx=ctx)
    cfg = Qwen35MoEConfig.from_kv(kv, w_ref, max_context=ctx)
    V = cfg.vocab_size
    spy, lg_buf = _spy_logits(qwen35moe_mod, V)
    with patch("tinygrad.llm.model.gguf_parse", return_value=(kv, entries)), spy, Context(SLOP=2):
      model, _ = Transformer.from_gguf("fake.gguf", max_context=ctx)
      assert isinstance(model, LLMRunner)
      self.assertTrue(model.recurrent)
      self.assertEqual(sorted(model.jits), [1, 32])
      self.assertEqual(len(model.caches), 3)  # 1 KV cache + 1 conv state + 1 rec state

      # 1. Multi-chunk prefill (32 + 8 = 40 tokens) + 3 decode steps (cs=1)
      prompt = [int(x) for x in np.random.default_rng(17).integers(0, V, size=40)]
      got, checks = list(prompt), []
      gen = model.generate(got, temperature=0.0)
      for i in range(3):
        tok = next(gen)
        checks.append((len(prompt) - 1 + i, tok, lg_buf.numpy()[0].copy()))

      # 2. Prefix reuse on recurrent extension (warms & hits captured prefill JIT)
      self.assertEqual((model.get_start_pos(got + [1]), model.get_start_pos(prompt[:5])), (len(got) - 1, 0))
      seq = list(got)
      for extra in ([1, 2], [3, 4]):
        seq = seq + extra
        tok = next(model.generate(list(seq), temperature=0.0))
        checks.append((len(seq) - 1, tok, lg_buf.numpy()[0].copy()))
        seq = seq + [tok]

      # 3. start_pos == 0 reset: re-run full prompt (diverges from cached len > 40) and pure cs=1 decode
      reset_full = list(prompt)
      self.assertEqual(model.get_start_pos(reset_full), 0)
      tok_reset = next(model.generate(reset_full, temperature=0.0))
      lg_reset = lg_buf.numpy()[0].copy()

      reset_cs1 = list(prompt[:6])
      self.assertEqual(model.get_start_pos(reset_cs1), 0)
      tok_cs1 = next(model.generate(reset_cs1, chunk_size=1, temperature=0.0))
      lg_cs1 = lg_buf.numpy()[0].copy()

    ref_lg = qwen35moe_spec(Tensor([seq[:-1]], dtype=dtypes.int32, device="CPU"), w_ref, cfg)[0, :, :V].numpy()
    for pos, tok, got_lg in checks:
      np.testing.assert_allclose(got_lg, ref_lg[pos], rtol=2e-2, atol=5e-2)
      self.assertLess(float(ref_lg[pos].max() - ref_lg[pos, tok]), 0.05)
    np.testing.assert_allclose(lg_cs1, ref_lg[5], rtol=2e-2, atol=5e-2)
    self.assertLess(float(ref_lg[5].max() - ref_lg[5, tok_cs1]), 0.05)
    np.testing.assert_allclose(lg_reset, checks[0][2], rtol=1e-5, atol=1e-5)
    self.assertEqual(tok_reset, checks[0][1])
    self.assertTrue(all(j.cnt >= 3 for j in model.jits.values()))


if __name__ == "__main__":
  unittest.main()
