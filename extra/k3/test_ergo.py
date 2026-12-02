import ctypes, json, math, pathlib, tempfile, unittest
import numpy as np
from tinygrad import Tensor, dtypes, nn
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.model import Transformer
from tinygrad.llm.serve import StreamRouter, parse_tool_call
from tinygrad.llm.tokenizer import SimpleTokenizer
from extra.k3.engine import Engine
from extra.k3.host import host_c
from extra.k3.kernels import MXFP4

FP4_LUT = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)

def pack_mxfp4(w:np.ndarray) -> np.ndarray:
  w = np.asarray(w, dtype=np.float32).reshape(-1, 32)
  amax = np.max(np.abs(w), axis=-1)
  exp = np.where(amax > 0, np.ceil(np.log2(np.maximum(amax, 1e-30) / 6.0)).astype(np.int32) + 127, 0)
  exp = np.clip(exp, 0, 126).astype(np.uint8)
  scale = np.where(exp < 2, np.where(exp == 0, 2.0**-128, 2.0**-127), np.ldexp(np.ones_like(amax), exp.astype(np.int32) - 128))
  scaled = w / np.where(scale > 0, scale, 1.0)[:, None]
  idx = np.argmin(np.abs(scaled[:, :, None] - FP4_LUT[None, None, :]), axis=-1).astype(np.uint8)
  packed = (idx[:, :16] & 0x0f) | ((idx[:, 16:] & 0x0f) << 4)
  return np.concatenate([exp[:, None], packed], axis=-1).reshape(-1)

def _rmsnorm(x:np.ndarray, w:np.ndarray|None, eps:float) -> np.ndarray:
  y = x.astype(np.float32)
  y = y / np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + eps)
  return y if w is None else y * w.astype(np.float32)

def _res_gate(h:np.ndarray, res:np.ndarray, w:np.ndarray) -> np.ndarray:
  w = w.astype(np.float32)
  bg = 1.0 / (1.0 + np.exp(-w))
  sp = np.log1p(np.exp(-np.abs(w))) + np.maximum(w, 0.0)
  rg = np.sqrt(1.0 + bg) * np.exp(-0.5 * sp)
  return bg * h.astype(np.float32) + rg * res.astype(np.float32)

def _rope_interleaved(x:np.ndarray, pos:np.ndarray, theta:float) -> np.ndarray:
  d = x.shape[-1]
  inv = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float32) / d))
  ang = pos[:, None].astype(np.float32) * inv[None, :]
  c, s = np.cos(ang)[None, None], np.sin(ang)[None, None]
  x1, x2 = x[..., ::2], x[..., 1::2]
  out = np.empty_like(x)
  out[..., ::2] = x1 * c - x2 * s
  out[..., 1::2] = x2 * c + x1 * s
  return out

def _ergo_ref(tokens:np.ndarray, cfg:dict, weights:dict[str, np.ndarray]) -> np.ndarray:
  T, H, Hkv, D = len(tokens), cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
  eps, window, g_every = cfg["rms_norm_eps"], cfg["local_attention_window"], cfg["global_attention_every_n_layers"]
  pos = np.arange(T)
  x = weights["tok_embeddings.weight"][tokens].astype(np.float32)[None]
  for i in range(cfg["num_hidden_layers"]):
    p = f"layers.{i}."
    res = x
    h = _rmsnorm(x, weights[p + "attention_norm.weight"], eps)
    qkv = h @ weights[p + "attention.wqkv.weight"].astype(np.float32).T
    q, k, v = np.split(qkv, [H * D, H * D + Hkv * D], axis=-1)
    q = _rmsnorm(q.reshape(1, T, H, D).transpose(0, 2, 1, 3), weights[p + "attention.q_norm.weight"], eps)
    k = _rmsnorm(k.reshape(1, T, Hkv, D).transpose(0, 2, 1, 3), weights[p + "attention.k_norm.weight"], eps)
    v = v.reshape(1, T, Hkv, D).transpose(0, 2, 1, 3)
    local = (i + 1) % g_every != 0
    if local:
      q, k = _rope_interleaved(q, pos, cfg["rope_theta"]), _rope_interleaved(k, pos, cfg["rope_theta"])
    kr, vr = np.repeat(k, H // Hkv, axis=1), np.repeat(v, H // Hkv, axis=1)
    scores = (q @ kr.transpose(0, 1, 3, 2)) / math.sqrt(D)
    mask = pos[None, :] <= pos[:, None]
    if local: mask = mask & (pos[None, :] > pos[:, None] - window)
    scores = np.where(mask[None, None], scores, -np.inf)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
    attn = (probs @ vr).transpose(0, 2, 1, 3).reshape(1, T, H * D) @ weights[p + "attention.wo.weight"].astype(np.float32).T
    x = _res_gate(_rmsnorm(attn, weights[p + "post_attention_norm.weight"], eps), res, weights[p + "post_attention_residual.scale"])
    res = x
    h = _rmsnorm(x, weights[p + "ffn_norm.weight"], eps)
    if i < cfg["num_dense_blocks"]:
      u = np.maximum(h @ weights[p + "feed_forward.up.weight"].astype(np.float32).T, 0.0) ** 2
      ff = u @ weights[p + "feed_forward.down.weight"].astype(np.float32).T
    else:
      logits = h @ weights[p + "feed_forward.gate_kernel"].astype(np.float32)
      sig = 1.0 / (1.0 + np.exp(-logits))
      rk = sig + weights[p + "feed_forward.router_bias"].astype(np.float32)
      sel = np.argsort(-rk, axis=-1)[..., :cfg["num_experts_per_tok"]]
      w = np.take_along_axis(sig, sel, axis=-1)
      w = w / (np.sum(w, axis=-1, keepdims=True) + 1e-20) * cfg["moe_routed_scaling_factor"]
      routed = np.zeros_like(h)
      up_e, dn_e = weights[p + "feed_forward.up_proj"].astype(np.float32), weights[p + "feed_forward.down_proj"].astype(np.float32)
      enorm = weights[p + "feed_forward.expert_output_norm.scale"].astype(np.float32)
      for t in range(T):
        for r in range(cfg["num_experts_per_tok"]):
          e = int(sel[0, t, r])
          eu = np.maximum(h[0, t] @ up_e[e], 0.0) ** 2
          ed = _rmsnorm(eu @ dn_e[e], enorm[e], eps)
          routed[0, t] += ed * w[0, t, r]
      su = np.maximum(h @ weights[p + "feed_forward.shared_up_proj"].astype(np.float32), 0.0) ** 2
      sd = _rmsnorm(su @ weights[p + "feed_forward.shared_down_proj"].astype(np.float32),
                    weights[p + "feed_forward.shared_expert_output_norm.scale"], eps)
      ff = routed + sd
    x = _res_gate(_rmsnorm(ff, weights[p + "post_ffn_norm.weight"], eps), res, weights[p + "post_ffn_residual.scale"])
  return _rmsnorm(x, weights["norm.weight"], eps) @ weights["output.weight"].astype(np.float32).T

def _make_ergo_ckpt(path:pathlib.Path, include_experts:bool=True, mxfp4_quant:bool=False) -> tuple[dict, dict[str, np.ndarray]]:
  rng = np.random.default_rng(7)
  cfg = {
    "architectures": ["ErgoForCausalLM"], "model_type": "ergo", "vocab_size": 32, "hidden_size": 64,
    "num_hidden_layers": 4, "num_dense_blocks": 1, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
    "first_dense_intermediate_size": 64, "intermediate_size": 64, "moe_intermediate_size": 64, "shared_intermediate_size": 64,
    "num_experts": 4, "num_experts_per_tok": 2, "moe_routed_scaling_factor": math.sqrt(2.0), "moe_expert_output_rms_norm": True,
    "local_attention_window": 3, "global_attention_every_n_layers": 4, "global_attention_scale": None,
    "rms_norm_eps": 1e-12, "rope_theta": 1e6, "max_position_embeddings": 32, "tie_word_embeddings": False,
  }
  (path / "config.json").write_text(json.dumps(cfg))
  D, H, Hkv, hd, E, ff, sff = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["num_experts"], 64, 64
  raw:dict[str, np.ndarray] = {}
  def f32(shape, s=0.2): return (rng.standard_normal(shape) * s).astype(np.float32)
  def bf16(shape, s=0.2): return Tensor(f32(shape, s)).cast(dtypes.bfloat16)
  sd:dict[str, Tensor] = {}
  raw["tok_embeddings.weight"] = f32((cfg["vocab_size"], D), 0.3)
  raw["norm.weight"] = np.ones((D,), np.float32) + f32((D,), 0.05)
  raw["output.weight"] = (t:=bf16((cfg["vocab_size"], D))).float().numpy()
  sd["tok_embeddings.weight"], sd["norm.weight"], sd["output.weight"] = Tensor(raw["tok_embeddings.weight"]), Tensor(raw["norm.weight"]), t
  for i in range(cfg["num_hidden_layers"]):
    p = f"layers.{i}."
    for k, sh in (("attention.wqkv.weight", ((H + 2 * Hkv) * hd, D)), ("attention.wo.weight", (D, H * hd))):
      t = bf16(sh)
      sd[p + k], raw[p + k] = t, t.float().numpy()
    for k, sh in (("attention.q_norm.weight", (hd,)), ("attention.k_norm.weight", (hd,)), ("attention_norm.weight", (D,)),
                  ("post_attention_norm.weight", (D,)), ("ffn_norm.weight", (D,)), ("post_ffn_norm.weight", (D,))):
      raw[p + k] = np.ones(sh, np.float32) + f32(sh, 0.05)
      sd[p + k] = Tensor(raw[p + k])
    for k in ("post_attention_residual.scale", "post_ffn_residual.scale"):
      raw[p + k] = f32((D,), 0.5)
      sd[p + k] = Tensor(raw[p + k])
    if i < cfg["num_dense_blocks"]:
      for k, sh in (("feed_forward.up.weight", (ff, D)), ("feed_forward.down.weight", (D, ff))):
        t = bf16(sh)
        sd[p + k], raw[p + k] = t, t.float().numpy()
    else:
      for k, sh in (("feed_forward.gate_kernel", (D, E)), ("feed_forward.shared_up_proj", (D, sff)), ("feed_forward.shared_down_proj", (sff, D))):
        t = bf16(sh)
        sd[p + k], raw[p + k] = t, t.float().numpy()
      raw[p + "feed_forward.router_bias"] = np.linspace(0.0, 1.2, E, dtype=np.float32) + f32((E,), 0.02)
      sd[p + "feed_forward.router_bias"] = Tensor(raw[p + "feed_forward.router_bias"])
      raw[p + "feed_forward.expert_output_norm.scale"] = np.ones((E, D), np.float32) + f32((E, D), 0.05)
      sd[p + "feed_forward.expert_output_norm.scale"] = Tensor(raw[p + "feed_forward.expert_output_norm.scale"])
      raw[p + "feed_forward.shared_expert_output_norm.scale"] = np.ones((D,), np.float32) + f32((D,), 0.05)
      sd[p + "feed_forward.shared_expert_output_norm.scale"] = Tensor(raw[p + "feed_forward.shared_expert_output_norm.scale"])
      up_w, dn_w = f32((E, D, ff), 0.2), f32((E, ff, D), 0.2)
      if mxfp4_quant:
        up_q = np.stack([ggml_data_to_tensor(Tensor(pack_mxfp4(up_w[e].T)), ff * D, MXFP4).numpy().reshape(ff, D).T for e in range(E)])
        dn_q = np.stack([ggml_data_to_tensor(Tensor(pack_mxfp4(dn_w[e].T)), D * ff, MXFP4).numpy().reshape(D, ff).T for e in range(E)])
        raw[p + "feed_forward.up_proj"], raw[p + "feed_forward.down_proj"] = up_q, dn_q
      else:
        t_up, t_dn = Tensor(up_w).cast(dtypes.bfloat16), Tensor(dn_w).cast(dtypes.bfloat16)
        raw[p + "feed_forward.up_proj"], raw[p + "feed_forward.down_proj"] = t_up.float().numpy(), t_dn.float().numpy()
        if include_experts: sd[p + "feed_forward.up_proj"], sd[p + "feed_forward.down_proj"] = t_up, t_dn
  nn.state.safe_save(sd, str(path / "model.safetensors"))
  return cfg, raw

class TestSPMTokenizer(unittest.TestCase):
  def test_spm_bpe_byte_fallback_and_specials(self):
    with tempfile.TemporaryDirectory() as d:
      p = pathlib.Path(d)
      vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<ctrl0>": 3, "<ctrl1>": 4, "<ctrl100>": 5,
               "\u2581": 6, "h": 7, "i": 8, "hi": 9, "\u2581hi": 10, "a": 11, "b": 12, "ab": 13,
               **{f"<0x{b:02X}>": 14 + b for b in range(256)}}
      merges = [["h", "i"], ["\u2581", "hi"], ["a", "b"]]
      added = [{"id": i, "content": c, "special": True} for c, i in
               [("<pad>", 0), ("<eos>", 1), ("<bos>", 2), ("<ctrl0>", 3), ("<ctrl1>", 4), ("<ctrl100>", 5)]]
      (p / "config.json").write_text(json.dumps({"eos_token_id": 1}))
      (p / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<bos>", "eos_token": "<ctrl100>", "add_bos_token": False}))
      (p / "tokenizer.json").write_text(json.dumps({
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
        "added_tokens": added,
        "model": {"type": "BPE", "byte_fallback": True, "vocab": vocab, "merges": merges},
      }))
      tok = SimpleTokenizer.from_hf(p)
      self.assertEqual(tok.preset, "spm")
      self.assertFalse(tok.add_bos)
      self.assertEqual((tok.bos_id, tok.eos_id, tok.eot_id), (2, 1, 5))
      self.assertTrue(tok.is_end(1) and tok.is_end(5) and not tok.is_end(4))
      text = "hi hi<ctrl100>ab\U0001f600<ctrl1>"
      ids = tok.encode(text)
      self.assertEqual(ids[:4], [9, 10, 5, 13])
      self.assertEqual(ids[-1], 4)
      self.assertEqual(tok.decode(ids), text)
      dec = tok.stream_decoder()
      self.assertEqual("".join(dec(i) for i in ids) + dec(), text)

class TestErgoModel(unittest.TestCase):
  def test_ergo_forward_matches_ref_and_tp2(self):
    with tempfile.TemporaryDirectory() as d:
      p = pathlib.Path(d)
      cfg, raw = _make_ergo_ckpt(p, include_experts=True)
      tokens = np.array([1, 5, 3, 7, 2, 9], dtype=np.int32)
      ref = _ergo_ref(tokens, cfg, raw)
      for shard in (1, 2):
        model, _ = Transformer.from_hf(p, max_context=16, realize=True, shard=shard)
        # prefill 4 tokens then decode 2 tokens (crosses sliding window=3)
        x = Tensor(tokens[:4].reshape(1, 4))
        for b in model.blk: b._init_state(Tensor.empty(1, 4, cfg["hidden_size"], device=model.token_embd.weight.device))
        h = model.token_embd(x.to(model.token_embd.weight.device)).float()
        for b in model.blk: h, _, _ = b(h, (0,))
        logits0 = model.output(model.output_norm(h)).numpy()
        np.testing.assert_allclose(logits0, ref[:, :4], rtol=5e-2, atol=5e-2)
        for t in range(4, len(tokens)):
          ht = model.token_embd(Tensor(tokens[t:t+1].reshape(1, 1)).to(model.token_embd.weight.device)).float()
          for b in model.blk: ht, _, _ = b(ht, (t,))
          lt = model.output(model.output_norm(ht)).numpy()
          np.testing.assert_allclose(lt, ref[:, t:t+1], rtol=5e-2, atol=5e-2)

  def test_ergo_ring_buffer_wrap_and_prefix_reuse(self):
    with tempfile.TemporaryDirectory() as d:
      p = pathlib.Path(d)
      cfg, raw = _make_ergo_ckpt(p, include_experts=True)
      tokens = np.array([1, 5, 3, 7, 2, 9, 4, 6, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], dtype=np.int32)
      ref = _ergo_ref(tokens, cfg, raw)
      model, _ = Transformer.from_hf(p, max_context=32, realize=True, shard=2)
      for b in model.blk: b._init_state(Tensor.empty(1, 1, cfg["hidden_size"], device=model.token_embd.weight.device))
      # sliding layers (0,1,2) ring-buffered at cap=16 < 32; global layer (3) stays at max_context=32
      self.assertEqual([int(b.cache_kv.shape[3]) for b in model.blk], [16, 16, 16, 32])
      # unaligned prefill chunks crossing wrap boundary (0..6, 6..14, 14..19), then decode 19..22
      for s, e in ((0, 6), (6, 14), (14, 19), (19, 20), (20, 21), (21, 22)):
        h = model.token_embd(Tensor(tokens[s:e].reshape(1, e - s)).to(model.token_embd.weight.device)).float()
        for b in model.blk: h, _, _ = b(h, (s,))
        np.testing.assert_allclose(model.output(model.output_norm(h)).numpy(), ref[:, s:e], rtol=5e-2, atol=5e-2)
      # reusable prefix length on ring-buffered sliding block (cap=16, sw=3 -> max rewind = 14)
      self.assertEqual(model.blk[0]._reusable_prefix_len(22, 22), 22)
      self.assertEqual(model.blk[0]._reusable_prefix_len(8, 22), 8)
      self.assertEqual(model.blk[0]._reusable_prefix_len(7, 22), 0)
      self.assertEqual(model.blk[0]._reusable_prefix_len(5, 16), 5)

  def test_ergo_stream_router(self):
    router = StreamRouter({"<ctrl100>": 248}, reasoning=True)
    stream = ["think ", "step<ctrl2>answer ", 'text<ctrl3>{"name":"add","arguments":{"a":1,"b":2}}<ctrl4>']
    out: dict[str, list[str]] = {"reasoning_content": [], "content": []}
    for piece in stream:
      for k, v in router.route(piece): out[k].append(v)
    for k, v in router.route("", final=True): out[k].append(v)
    self.assertEqual("".join(out["reasoning_content"]), "think step")
    self.assertEqual("".join(out["content"]), "answer text")
    import re
    calls = [parse_tool_call(m.group(1)) for m in re.finditer(router.call, router.buf, re.DOTALL)]
    self.assertEqual(calls, [("add", {"a": 1, "b": 2})])

class TestErgoStreamedEngine(unittest.TestCase):
  def test_streamed_mxfp4_decode_and_window(self):
    with tempfile.TemporaryDirectory() as d:
      p = pathlib.Path(d)
      cfg, raw = _make_ergo_ckpt(p, include_experts=False, mxfp4_quant=True)
      model, _ = Transformer.from_hf(p, max_context=32, realize=True, shard=2)
      D, ff, E, K, G = cfg["hidden_size"], cfg["moe_intermediate_size"], cfg["num_experts"], cfg["num_experts_per_tok"], 2
      u = ff // G
      up_b, dn_b = u * (D // 32) * 17, D * (u // 32) * 17
      part_b = (up_b + dn_b + 4095) // 4096 * 4096
      manifest = {"layers": [1, 2, 3], "n_experts": E, "lat": D, "ff": ff, "units": [u] * G, "part_bytes": [part_b] * G,
                  "block": [32, 17], "expert_type": "MXFP4", "gated": False, "types": {str(i): ["MXFP4", "MXFP4"] for i in (1, 2, 3)}}
      eng = Engine(model, manifest, slots=len(manifest["layers"]) * E + 128, tokens=1, chunk=4, window=8)
      self.assertEqual((len(eng.caches), len(eng.ring_caches)), (1, 3))
      at = eng.arena[1]
      pool_np = np.zeros((G, eng.slots, eng.part), dtype=np.uint8)
      slot_id = at
      for li, layer in enumerate(manifest["layers"]):
        up_w, dn_w = raw[f"layers.{layer}.feed_forward.up_proj"], raw[f"layers.{layer}.feed_forward.down_proj"]
        for e in range(E):
          code = li * E + e
          eng.state["slot_of"][code] = slot_id
          eng.state["expert_in"][slot_id] = code
          for g in range(G):
            up_p = pack_mxfp4(up_w[e, :, g*u:(g+1)*u].T)
            dn_p = pack_mxfp4(dn_w[e, g*u:(g+1)*u, :].T)
            pool_np[g, slot_id, :len(up_p)] = up_p
            pool_np[g, slot_id, len(up_p):len(up_p)+len(dn_p)] = dn_p
          slot_id += 1
      eng.pool.assign(Tensor(pool_np.reshape(-1)).shard(eng.devs, 0)).realize()
      # stub host routing on CPU (same layout as host.c with eids=1)
      tables:dict[int, list[Tensor]] = {}
      slots_of = eng.state["slot_of"][:len(manifest["layers"]) * E]
      def host(li:int, i:int, dep:Tensor, *_) -> Tensor:
        if i == 0:
          sig = dep[:, 0].contiguous().to("CPU").sigmoid()
          sel = (sig + Tensor(eng.bias[li], device="CPU")).topk(K)[1]
          w = sig.gather(-1, sel) / (sig.gather(-1, sel).sum(-1, keepdim=True) + 1e-20)
          def table(ks:slice) -> Tensor:
            js = range(K)[ks]
            slots = Tensor.stack(*[Tensor(slots_of, device="CPU")[sel[:, j] + li * E] for j in js]).flatten().bitcast(dtypes.uint32)
            ws = w[:, ks].T.flatten().cast(dtypes.float32).bitcast(dtypes.uint32)
            eids = sel[:, ks].T.flatten().cast(dtypes.int32).bitcast(dtypes.uint32)
            return Tensor([1], dtype=dtypes.uint32, device="CPU").cat(slots, ws, eids).shard(eng.devs)
          tables[li] = [table(slice(0, eng.ks[0])), table(slice(eng.ks[0], K))]
        return tables[li][i]
      eng.host = host  # type: ignore[method-assign]
      # verify host.c step_io writes eids properly for one layer
      eng.io.tau, eng.io.tauc, eng.io.beta, eng.io.fill, eng.io.pf, eng.io.tokens = 0.0, 0.0, 0.0, 0, 0, 1
      eng.io.nd = 0
      self.assertEqual(eng.io.eids, 1)
      host_c().flags(ctypes.byref(eng.io), 0)
      rng = np.random.default_rng(7)
      test_scores = rng.normal(0, 1, (len(manifest["layers"]), E)).astype(np.float32)
      for li in range(len(manifest["layers"])):
        for g in range(G): eng.bufs[li][1][1][g][:E // G] = test_scores[li, g * (E // G):(g + 1) * (E // G)]
        for tag in eng.bufs[li][0][1]: tag[0] = 1
      self.assertEqual(host_c().step_io(ctypes.byref(eng.io)), 0)
      for li in range(len(manifest["layers"])):
        sig = 1.0 / (1.0 + np.exp(-test_scores[li]))
        top = np.argsort(-(sig + eng.bias[li]), kind="stable")[:K]
        p1, p2 = eng.bufs[li][2][1][0], eng.bufs[li][3][1][0]
        n1, n2 = eng.ks[0], eng.ks[1]
        got_eids = np.concatenate([p1[1 + 2 * n1:1 + 3 * n1].view(np.int32), p2[1 + 2 * n2:1 + 3 * n2].view(np.int32)])
        self.assertEqual(set(got_eids.tolist()), set(top.tolist()))
      # step-by-step decode check against ref (crosses sliding_window=3 and ring cap=16)
      tokens = [1, 5, 3, 7, 2, 9, 4, 6, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
      ref = _ergo_ref(np.array(tokens, np.int32), cfg, raw)[0]
      step_logits = []
      for pos, tok in enumerate(tokens):
        step_logits.append(eng.forward(Tensor([[tok]], dtype=dtypes.int32), pos)[0].numpy()[0])
      np.testing.assert_allclose(np.stack(step_logits), ref, rtol=4e-2, atol=4e-2)
      # window prefill check crossing ring wrap (0..8, 8..14, 14..19) then decode at pos=19
      eng.window(tokens[:8], 0, tokens[1:9])
      eng.window(tokens[8:14], 8, tokens[9:15])
      eng.window(tokens[14:19], 14, tokens[15:20])
      logits19 = eng.forward(Tensor([[tokens[19]]], dtype=dtypes.int32), 19)[0].numpy()[0]
      np.testing.assert_allclose(logits19, ref[19], rtol=4e-2, atol=4e-2)

  def test_q8_0_quantize_linear_and_reduce_scatter(self):
    from tinygrad import Device
    from tinygrad.llm.model import Linear, partial_reduce_scatter
    from extra.k3.kernels import q8_0_linear, q8_0_quantize_linear
    rng = np.random.default_rng(13)
    devs = (f"{Device.DEFAULT}:0", f"{Device.DEFAULT}:1")
    for axis in (0, 1, None):
      w_np = rng.normal(0, 0.3, (64, 128)).astype(np.float32)
      lin = Linear(128, 64, bias=False)
      lin.weight = Tensor(w_np).cast(dtypes.bfloat16).shard(devs, axis).realize()
      q8_0_quantize_linear(lin)
      ref_lin = q8_0_linear(Tensor(w_np).cast(dtypes.bfloat16), devs, axis)
      self.assertEqual((lin.ggml_type, lin.shard_axis), (8, axis))
      assert lin.packed is not None and ref_lin.packed is not None
      np.testing.assert_array_equal(lin.packed.numpy(), ref_lin.packed.numpy())
    y_np = rng.normal(0, 0.5, (2, 2, 4, 32)).astype(np.float32)
    y = Tensor(y_np).shard(devs, 0).realize()
    got = partial_reduce_scatter(y, exact=True).numpy()
    np.testing.assert_allclose(got, y_np.sum(0), rtol=1e-5, atol=1e-5)

if __name__ == "__main__":
  unittest.main()
