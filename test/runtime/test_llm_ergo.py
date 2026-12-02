import json, math, pathlib, re, tempfile, unittest
import numpy as np
from tinygrad import Tensor, dtypes, nn
from tinygrad.llm.model import Transformer
from tinygrad.llm.serve import StreamRouter, parse_tool_call
from tinygrad.llm.tokenizer import SimpleTokenizer

FP4_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)

def pack_hf_mxfp4(w:np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  # w: (..., out, in) -> qs: (..., out, in//2) u8 interleaved nibbles, sc: (..., out, in//32) u8 e8m0, deq: (..., out, in) f32
  orig = w.shape
  b = np.asarray(w, dtype=np.float32).reshape(*orig[:-1], orig[-1] // 32, 32)
  amax = np.max(np.abs(b), axis=-1)
  exp = np.clip(np.where(amax > 0, np.ceil(np.log2(np.maximum(amax, 1e-30) / 6.0)).astype(np.int32) + 127, 0), 0, 254).astype(np.uint8)
  scale = np.where(exp == 0, 2.0**-127, np.ldexp(np.ones_like(amax), exp.astype(np.int32) - 127))
  idx = np.argmin(np.abs((b / scale[..., None])[..., None] - FP4_LUT), axis=-1).astype(np.uint8)
  qs = ((idx[..., 0::2] & 0x0F) | ((idx[..., 1::2] & 0x0F) << 4)).reshape(*orig[:-1], orig[-1] // 2)
  deq = (FP4_LUT[idx] * scale[..., None]).reshape(orig)
  return qs, exp, deq

def _rmsnorm(x:np.ndarray, w:np.ndarray, eps:float) -> np.ndarray:
  y = x.astype(np.float32)
  return y / np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + eps) * w.astype(np.float32)

def _res_gate(h:np.ndarray, res:np.ndarray, w:np.ndarray) -> np.ndarray:
  w = w.astype(np.float32)
  bg = 1.0 / (1.0 + np.exp(-w))
  sp = np.log1p(np.exp(-np.abs(w))) + np.maximum(w, 0.0)
  return bg * h.astype(np.float32) + np.sqrt(1.0 + bg) * np.exp(-0.5 * sp) * res.astype(np.float32)

def _rope_interleaved(x:np.ndarray, pos:np.ndarray, theta:float) -> np.ndarray:
  d = x.shape[-1]
  ang = pos[:, None].astype(np.float32) / (theta ** (np.arange(0, d, 2, dtype=np.float32) / d))[None, :]
  c, s = np.cos(ang)[None, None], np.sin(ang)[None, None]
  out = np.empty_like(x)
  out[..., ::2], out[..., 1::2] = x[..., ::2] * c - x[..., 1::2] * s, x[..., 1::2] * c + x[..., ::2] * s
  return out

def _ergo_ref(tokens:np.ndarray, cfg:dict, weights:dict[str, np.ndarray]) -> np.ndarray:
  T, H, Hkv, D = len(tokens), cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
  eps, window, g_every = cfg["rms_norm_eps"], cfg["local_attention_window"], cfg["global_attention_every_n_layers"]
  pos, x = np.arange(T), weights["tok_embeddings.weight"][tokens].astype(np.float32)[None]
  for i in range(cfg["num_hidden_layers"]):
    p, res = f"layers.{i}.", x
    h = _rmsnorm(x, weights[p + "attention_norm.weight"], eps)
    q, k, v = np.split(h @ weights[p + "attention.wqkv.weight"].astype(np.float32).T, [H * D, H * D + Hkv * D], axis=-1)
    q = _rmsnorm(q.reshape(1, T, H, D).transpose(0, 2, 1, 3), weights[p + "attention.q_norm.weight"], eps)
    k = _rmsnorm(k.reshape(1, T, Hkv, D).transpose(0, 2, 1, 3), weights[p + "attention.k_norm.weight"], eps)
    v = v.reshape(1, T, Hkv, D).transpose(0, 2, 1, 3)
    local = (i + 1) % g_every != 0
    if local: q, k = _rope_interleaved(q, pos, cfg["rope_theta"]), _rope_interleaved(k, pos, cfg["rope_theta"])
    kr, vr = np.repeat(k, H // Hkv, axis=1), np.repeat(v, H // Hkv, axis=1)
    scores = (q @ kr.transpose(0, 1, 3, 2)) / math.sqrt(D)
    mask = (pos[None, :] <= pos[:, None]) & ((pos[None, :] > pos[:, None] - window) if local else True)
    scores = np.where(mask[None, None], scores, -np.inf)
    probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    attn = ((probs / np.sum(probs, axis=-1, keepdims=True)) @ vr).transpose(0, 2, 1, 3).reshape(1, T, H * D)
    x = _res_gate(_rmsnorm(attn @ weights[p + "attention.wo.weight"].astype(np.float32).T, weights[p + "post_attention_norm.weight"], eps),
                  res, weights[p + "post_attention_residual.scale"])
    res, h = x, _rmsnorm(x, weights[p + "ffn_norm.weight"], eps)
    if i < cfg["num_dense_blocks"]:
      ff = (np.maximum(h @ weights[p + "feed_forward.up.weight"].astype(np.float32).T, 0.0) ** 2) @ \
        weights[p + "feed_forward.down.weight"].astype(np.float32).T
    else:
      sig = 1.0 / (1.0 + np.exp(-(h @ weights[p + "feed_forward.gate_kernel"].astype(np.float32))))
      sel = np.argsort(-(sig + weights[p + "feed_forward.router_bias"].astype(np.float32)), axis=-1)[..., :cfg["num_experts_per_tok"]]
      w = np.take_along_axis(sig, sel, axis=-1)
      w = w / (np.sum(w, axis=-1, keepdims=True) + 1e-20) * cfg["moe_routed_scaling_factor"]
      routed, up_e, dn_e = np.zeros_like(h), weights[p + "feed_forward.up_proj"], weights[p + "feed_forward.down_proj"]
      enorm = weights[p + "feed_forward.expert_output_norm.scale"].astype(np.float32)
      for t in range(T):
        for r in range(cfg["num_experts_per_tok"]):
          e = int(sel[0, t, r])
          routed[0, t] += _rmsnorm((np.maximum(h[0, t] @ up_e[e].T, 0.0) ** 2) @ dn_e[e].T, enorm[e], eps) * w[0, t, r]
      sd = _rmsnorm((np.maximum(h @ weights[p + "feed_forward.shared_up_proj"].astype(np.float32), 0.0) ** 2) @
                    weights[p + "feed_forward.shared_down_proj"].astype(np.float32),
                    weights[p + "feed_forward.shared_expert_output_norm.scale"], eps)
      ff = routed + sd
    x = _res_gate(_rmsnorm(ff, weights[p + "post_ffn_norm.weight"], eps), res, weights[p + "post_ffn_residual.scale"])
  return _rmsnorm(x, weights["norm.weight"], eps) @ weights["output.weight"].astype(np.float32).T

def _make_ergo_ckpt(path:pathlib.Path, mxfp4:bool=True) -> tuple[dict, dict[str, np.ndarray]]:
  rng = np.random.default_rng(7)
  cfg = {
    "architectures": ["ErgoForCausalLM"], "model_type": "ergo", "vocab_size": 32, "hidden_size": 64,
    "num_hidden_layers": 4, "num_dense_blocks": 1, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
    "first_dense_intermediate_size": 64, "intermediate_size": 64, "moe_intermediate_size": 64, "shared_intermediate_size": 64,
    "num_experts": 4, "num_experts_per_tok": 2, "moe_routed_scaling_factor": math.sqrt(2.0), "moe_expert_output_rms_norm": True,
    "local_attention_window": 3, "global_attention_every_n_layers": 4, "global_attention_scale": None,
    "rms_norm_eps": 1e-12, "rope_theta": 1e6, "max_position_embeddings": 32, "tie_word_embeddings": False,
    **({"quantization_config": {"quant_method": "mxfp4"}} if mxfp4 else {}),
  }
  (path / "config.json").write_text(json.dumps(cfg))
  D, H, Hkv, hd, E, ff = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["num_experts"], 64
  raw, sd = {}, {}
  def f32(shape, s=0.2): return (rng.standard_normal(shape) * s).astype(np.float32)
  def bf16(shape, s=0.2): return Tensor(f32(shape, s)).cast(dtypes.bfloat16)
  raw["tok_embeddings.weight"], raw["norm.weight"] = f32((cfg["vocab_size"], D), 0.3), np.ones((D,), np.float32) + f32((D,), 0.05)
  sd["output.weight"] = bf16((cfg["vocab_size"], D))
  raw["output.weight"] = sd["output.weight"].float().numpy()
  sd["tok_embeddings.weight"], sd["norm.weight"] = Tensor(raw["tok_embeddings.weight"]), Tensor(raw["norm.weight"])
  for i in range(cfg["num_hidden_layers"]):
    p = f"layers.{i}."
    for k, sh in (("attention.wqkv.weight", ((H + 2 * Hkv) * hd, D)), ("attention.wo.weight", (D, H * hd))):
      sd[p + k] = bf16(sh)
      raw[p + k] = sd[p + k].float().numpy()
    for k, sh in (("attention.q_norm.weight", (hd,)), ("attention.k_norm.weight", (hd,)), ("attention_norm.weight", (D,)),
                  ("post_attention_norm.weight", (D,)), ("ffn_norm.weight", (D,)), ("post_ffn_norm.weight", (D,))):
      raw[p + k] = np.ones(sh, np.float32) + f32(sh, 0.05)
      sd[p + k] = Tensor(raw[p + k])
    for k in ("post_attention_residual.scale", "post_ffn_residual.scale"):
      raw[p + k] = f32((D,), 0.5)
      sd[p + k] = Tensor(raw[p + k])
    if i < cfg["num_dense_blocks"]:
      for k, sh in (("feed_forward.up.weight", (ff, D)), ("feed_forward.down.weight", (D, ff))):
        sd[p + k] = bf16(sh)
        raw[p + k] = sd[p + k].float().numpy()
    else:
      for k, sh in (("feed_forward.gate_kernel", (D, E)), ("feed_forward.shared_up_proj", (D, ff)), ("feed_forward.shared_down_proj", (ff, D))):
        sd[p + k] = bf16(sh)
        raw[p + k] = sd[p + k].float().numpy()
      raw[p + "feed_forward.router_bias"] = np.linspace(0.0, 1.2, E, dtype=np.float32) + f32((E,), 0.02)
      sd[p + "feed_forward.router_bias"] = Tensor(raw[p + "feed_forward.router_bias"])
      raw[p + "feed_forward.expert_output_norm.scale"] = np.ones((E, D), np.float32) + f32((E, D), 0.05)
      sd[p + "feed_forward.expert_output_norm.scale"] = Tensor(raw[p + "feed_forward.expert_output_norm.scale"])
      raw[p + "feed_forward.shared_expert_output_norm.scale"] = np.ones((D,), np.float32) + f32((D,), 0.05)
      sd[p + "feed_forward.shared_expert_output_norm.scale"] = Tensor(raw[p + "feed_forward.shared_expert_output_norm.scale"])
      up_w, dn_w = f32((E, ff, D), 0.2), f32((E, D, ff), 0.2)
      if mxfp4:
        up_q, up_s, raw[p + "feed_forward.up_proj"] = pack_hf_mxfp4(up_w)
        dn_q, dn_s, raw[p + "feed_forward.down_proj"] = pack_hf_mxfp4(dn_w)
        sd[p + "feed_forward.up_proj"], sd[p + "feed_forward.up_proj_scale"] = Tensor(up_q), Tensor(up_s)
        sd[p + "feed_forward.down_proj"], sd[p + "feed_forward.down_proj_scale"] = Tensor(dn_q), Tensor(dn_s)
      else:
        t_up, t_dn = Tensor(up_w.swapaxes(-1, -2)).cast(dtypes.bfloat16), Tensor(dn_w.swapaxes(-1, -2)).cast(dtypes.bfloat16)
        sd[p + "feed_forward.up_proj"], sd[p + "feed_forward.down_proj"] = t_up, t_dn
        raw[p + "feed_forward.up_proj"] = t_up.float().numpy().swapaxes(-1, -2)
        raw[p + "feed_forward.down_proj"] = t_dn.float().numpy().swapaxes(-1, -2)
  nn.state.safe_save(sd, str(path / "model.safetensors"))
  return cfg, raw

class TestErgoMinimal(unittest.TestCase):
  def test_ergo_mxfp4_and_bf16_tp2(self):
    for mxfp4 in (True, False):
      with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d)
        cfg, raw = _make_ergo_ckpt(p, mxfp4=mxfp4)
        tokens = np.array([1, 5, 3, 7, 2, 9], dtype=np.int32)
        ref = _ergo_ref(tokens, cfg, raw)
        for shard in (1, 2):
          model, _ = Transformer.from_hf(p, max_context=16, realize=True, shard=shard)
          for b in model.blk: b._init_state(Tensor.empty(1, 4, cfg["hidden_size"], device=model.token_embd.weight.device))
          h = model.token_embd(Tensor(tokens[:4].reshape(1, 4)).to(model.token_embd.weight.device)).float()
          for b in model.blk: h, _, _ = b(h, (0,))
          np.testing.assert_allclose(model.output(model.output_norm(h)).numpy(), ref[:, :4], rtol=5e-2, atol=5e-2)
          for t in range(4, len(tokens)):
            ht = model.token_embd(Tensor(tokens[t:t+1].reshape(1, 1)).to(model.token_embd.weight.device)).float()
            for b in model.blk: ht, _, _ = b(ht, (t,))
            np.testing.assert_allclose(model.output(model.output_norm(ht)).numpy(), ref[:, t:t+1], rtol=5e-2, atol=5e-2)

  def test_spm_tokenizer_and_serve_router(self):
    with tempfile.TemporaryDirectory() as d:
      p = pathlib.Path(d)
      vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<ctrl1>": 3, "<ctrl2>": 4, "<ctrl100>": 5,
               "\u2581": 6, "h": 7, "i": 8, "hi": 9, "\u2581hi": 10, **{f"<0x{b:02X}>": 11 + b for b in range(256)}}
      (p / "config.json").write_text(json.dumps({"eos_token_id": 1}))
      (p / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<bos>", "eos_token": "<ctrl100>", "add_bos_token": False}))
      (p / "tokenizer.json").write_text(json.dumps({
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
        "added_tokens": [{"id": i, "content": c, "special": True} for c, i in
                         [("<pad>", 0), ("<eos>", 1), ("<bos>", 2), ("<ctrl1>", 3), ("<ctrl2>", 4), ("<ctrl100>", 5)]],
        "model": {"type": "BPE", "byte_fallback": True, "vocab": vocab, "merges": [["h", "i"], ["\u2581", "hi"]]},
      }))
      tok = SimpleTokenizer.from_hf(p)
      self.assertEqual((tok.preset, tok.add_bos, tok.eos_id, tok.eot_id), ("spm", False, 1, 5))
      text = "hi hi<ctrl100>\U0001f600<ctrl1>"
      self.assertEqual(tok.decode(tok.encode(text)), text)
      router = StreamRouter(tok._special_tokens, reasoning=True)
      out: dict[str, list[str]] = {"reasoning_content": [], "content": []}
      for piece in ("plan<ctrl2>ans", '<ctrl3>{"name":"f","arguments":{"x":1}}<ctrl4>'):
        for k, v in router.route(piece): out[k].append(v)
      for k, v in router.route("", final=True): out[k].append(v)
      self.assertEqual(("".join(out["reasoning_content"]), "".join(out["content"])), ("plan", "ans"))
      self.assertEqual([parse_tool_call(m.group(1)) for m in re.finditer(router.call, router.buf, re.DOTALL)], [("f", {"x": 1})])

if __name__ == "__main__":
  unittest.main()
