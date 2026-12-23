from __future__ import annotations
from dataclasses import replace
import functools, pathlib, re
from typing import Callable
from tinygrad import Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.engine.jit import _TinyJit
from tinygrad.helpers import getenv, prod, unwrap
from tinygrad.llm import ops
from tinygrad.llm.gguf import find_packed, gguf_parse, gguf_shard
from tinygrad.llm.runner import JitLLM
from tinygrad.uop.ops import Ops
import slopkernels
from slopkernels.models._cache import cached_steps, gguf_file_sig, jit_cache_key
from slopkernels.specs._ops import finalize_logits, on_dev, rope_freqs
from slopkernels.specs.muse import MuseConfig

@functools.cache
def _kget(name:str, **params:int|float) -> UOp: return unwrap(slopkernels.get(name)).specialize(**params)

def _kcall(name:str, args:tuple[UOp, ...], dev:str|tuple[str, ...], **params:int|float) -> UOp:
  kern = _kget(name, **params)
  if kern.op is Ops.SINK and kern.arg is None:
    kern = kern.substitute({b: b.replace(src=b.src[:1] + UOp.device_range_src(dev), arg=replace(b.arg, device=dev))
                            for b in kern.toposort() if b.op is Ops.ALLOC and b.arg.device is None})
  return kern.call(*args)

def _buf_uop(t:Tensor) -> UOp:
  u = t.uop
  while u.op in (Ops.RESHAPE, Ops.UNSHARD): u = u.src[0]
  return u

def build_muse_jits(kv:dict, weights:dict[str, Tensor], max_context:int|None=None,
                    chunk_sizes:tuple[int, ...]|None=None, cache_id:tuple|None=None) -> tuple[JitLLM, Callable[..., Tensor]]:
  c, dev = MuseConfig.from_kv(kv, weights, max_context), weights["token_embd.weight"].device
  assert dev is not None
  assert getenv("SLOP", 1), "Muse slopkernels require SLOP!=0"
  tgt = ops.amd_target(dev)
  assert tgt is not None and tgt[0] in (11, 12), f"Muse slopkernels require AMD RDNA3/4 HIP renderer (got device={dev})"
  arch, ndev, d0 = tgt[0], (len(dev) if isinstance(dev, tuple) else 1), (dev[0] if isinstance(dev, tuple) else dev)
  n_kv = int(weights["blk.0.attn_k.weight"].shape[0]) // c.head_dim
  D, H, H_kv, D_h, H_ffn = c.dim, c.n_heads // ndev, n_kv // ndev, c.head_dim, c.hidden_dim // ndev
  Q_dim, KV_dim, db = H * D_h, H_kv * D_h, D_h // 64
  assert (D % 32 == 0 and c.n_heads % ndev == 0 and int(weights["blk.0.attn_k.weight"].shape[0]) % (ndev * D_h) == 0
          and c.hidden_dim % ndev == 0 and H_ffn % 32 == 0 and 64 <= D_h <= 256 and D_h % 64 == 0 and c.max_context % 64 == 0
          and H % H_kv == 0 and 1 <= H // H_kv <= 16 and 0 <= c.sw <= 65536 and c.vocab_size <= c.padded_vocab_size), f"unsupported MuseConfig: {c}"

  cs_list = tuple(sorted(set(chunk_sizes or ((64, 256) if c.max_context >= 512 else (min(32, c.max_context),)))))
  assert all((cs == 16 or (cs >= 32 and cs % 32 == 0)) and cs <= c.max_context for cs in cs_list), f"invalid prefill chunk_sizes={cs_list}"
  flen = c.max_context + max(cs_list) - 1
  ring_n = min(((max(c.sw * 2, c.sw + max(cs_list)) + 63) // 64) * 64, c.max_context) if c.sw > 0 else c.max_context
  n_phys = [ring_n if c.swa_layers[i] else c.max_context for i in range(c.n_blk)]

  qkeys = ["token_embd.weight", "output.weight"] + [f"blk.{i}.{k}.weight" for i in range(c.n_blk)
           for k in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down")]
  f32keys = ["output_norm.weight"] + [f"blk.{i}.{k}.weight" for i in range(c.n_blk)
             for k in ("attn_norm", "attn_q_norm", "attn_k_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")]
  packed: dict[str, tuple[int, Tensor]] = {}
  for k in qkeys:
    if (fp := find_packed(weights[k], int(weights[k].shape[-1]))) is None:
      raise NotImplementedError(f"slopkernels Muse requires supported GGUF-quantized matrix weights (unsupported {k}: dtype={weights[k].dtype})")
    packed[k] = fp
  luts = {qt: Tensor(ops._iq_lut(qt, dev)) for qt in sorted({qt for qt, _ in packed.values()})}
  f32_ts = {k: (t.float().contiguous() if (t := weights[k]).dtype != dtypes.float32 or t.uop.op is not Ops.BUFFER else t) for k in f32keys}
  kvs = [Tensor.zeros(2, 1, H_kv, n_phys[i], D_h, dtype=dtypes.half, device=dev) for i in range(c.n_blk)]
  frq_t, zfrq_t = rope_freqs(D_h, flen, c.rope_theta, dev), Tensor.zeros(1, 2, dtype=dtypes.float32, device=dev)
  Tensor.realize(*kvs, frq_t, zfrq_t, *luts.values(), *f32_ts.values())

  lut_u = {qt: _buf_uop(t) for qt, t in luts.items()}
  qraw = {k: (qt, int(prod(int(d) for d in raw.uop.max_shard_shape)), _buf_uop(raw), lut_u[qt]) for k, (qt, raw) in packed.items()}
  f32_u, kv_u, frq_u, zfrq_u = {k: _buf_uop(t) for k, t in f32_ts.items()}, [_buf_uop(t) for t in kvs], _buf_uop(frq_t), _buf_uop(zfrq_t)
  keep_alive = (weights, kvs, frq_t, zfrq_t, luts, f32_ts)
  fa_nm, gemm_nm = ("rdna4_flash_attn", "rdna4_gemm_f16") if arch == 12 else ("rdna3_flash_attn", "rdna3_gemm_f16")

  def _alloc(sh:tuple[int, ...], dt:DType) -> UOp: return UOp.alloc(sh, dt, device=dev)
  def _run1(name:str, sh:tuple[int, ...], dt:DType, args:tuple[UOp, ...], **kw:int|float) -> UOp:
    return (o := _alloc(sh, dt)).after(_kcall(name, (o, *args), dev, **kw))
  def _allreduce(u:UOp) -> UOp:
    if not isinstance(dev, tuple): return u
    return Tensor(UOp(Ops.UNSHARD, src=(u, *UOp.device_range_src(dev)), arg=(0,))).reshape(ndev, -1).sum(0).reshape(u.shape).contiguous().uop
  def _qproj(key:str, x:UOp, inf:int, outf:int, T:int, v_vt:UOp) -> UOp:
    qt, rb, raw, lut = qraw[key]
    if T == 1:
      return _run1("amd_gemv_quant_f32", (1, outf), dtypes.float32, (raw, x, lut.bitcast(dtypes.int32), lut), qtype=qt, tokens=1, x_rows=1,
                   out_features=outf, in_features=inf, raw_bytes=rb, group_rows=0, use_sel=0, x_share=1, ndev=1, arch=arch, num_experts=0)
    mt = 8 if (T % 128 == 0 and T >= 256) else 4 if T % 64 == 0 else 2 if T % 32 == 0 else 1
    return _run1(gemm_nm, (T, outf), dtypes.float32, (raw, x, lut, v_vt),
                 qtype=qt, m_blks=T // (mt * 16), m_tiles=mt, out_features=outf, in_features=inf, raw_bytes=rb)

  def _step(tokens:Tensor, temperature:Tensor, sp:int|UOp, n_toks:int|UOp|None=None, seed:int|UOp=0, return_logits:bool=False) -> Tensor:
    _ = keep_alive
    T = int(tokens.shape[1])
    p_tok, p_tmp = on_dev(tokens, dev).reshape(T).uop, on_dev(temperature, dev).float().reshape(1).uop
    v_sp = sp if isinstance(sp, UOp) else UOp.const(sp)
    v_vt = UOp.const(1) if T == 1 else (n_toks if isinstance(n_toks, UOp) else UOp.const(T if n_toks is None else n_toks))
    v_sd = seed if isinstance(seed, UOp) else UOp.const(seed)
    is_dec, (dt, f16) = T == 1, ((dtypes.float32, 0) if T == 1 else (dtypes.half, 1))

    qt_e, rb_e, raw_e, lut_e = qraw["token_embd.weight"]
    x_b, h_b = _alloc((T, D), dtypes.float32), _alloc((T, D), dt)
    ce = _kcall("amd_embd_norm", (x_b, h_b, raw_e, lut_e, p_tok, f32_u["blk.0.attn_norm.weight"], v_vt), dev,
                qtype=qt_e, tokens=T, dim=D, vocab=c.padded_vocab_size, raw_bytes=rb_e, eps=c.norm_eps, out_f16=f16, arch=arch)
    x, h = x_b.after(ce), h_b.after(ce)

    for i in range(c.n_blk):
      p, is_swa, use_r, np_i = f"blk.{i}.", int(c.swa_layers[i]), int(c.rope_layers[i]), n_phys[i]
      ring_i, sw_i, nb, f_len = int(np_i < c.max_context), (c.sw if is_swa else 0), np_i // 64, (flen if use_r else 1)
      qr, gr = _qproj(p+"attn_q.weight", h, D, Q_dim, T, v_vt), _qproj(p+"attn_gate.weight", h, D, Q_dim, T, v_vt)
      qt_k, rb_k, raw_k, lut_k = qraw[p+"attn_k.weight"]
      if is_dec and qt_k == qraw[p+"attn_v.weight"][0]:
        kb, vb = _alloc((1, KV_dim), dtypes.float32), _alloc((1, KV_dim), dtypes.float32)
        ckv = _kcall("amd_gemv_swiglu_quant", (kb, vb, raw_k, qraw[p+"attn_v.weight"][2], h, lut_k), dev,
                     qtype=qt_k, out_features=KV_dim, in_features=D, raw_bytes=rb_k, arch=arch, do_swiglu=0)
        kr, vr = kb.after(ckv), vb.after(ckv)
      else: kr, vr = _qproj(p+"attn_k.weight", h, D, KV_dim, T, v_vt), _qproj(p+"attn_v.weight", h, D, KV_dim, T, v_vt)

      qf, p_kv = _alloc((1, H, T, D_h), dtypes.half), kv_u[i]
      cqk = _kcall("amd_qk_norm_rope_kv", (qf, p_kv, qr, kr, vr, f32_u[p+"attn_q_norm.weight"], f32_u[p+"attn_k_norm.weight"],
                                           frq_u if use_r else zfrq_u, v_sp, v_vt), dev,
                   T_pad=T, H=H, H_kv=H_kv, d_blks=db, n_blks=nb, F_len=f_len, use_rope=use_r, ring=ring_i, eps=c.norm_eps, arch=arch)
      if is_dec or T < 32:
        c_fd = max(1, min(64, max(8, 64 // H_kv) // T, (sw_i + 255) // 256 if sw_i > 0 else nb))
        at = _run1("amd_flash_decode", (1, H, T, D_h), dtypes.float32, (qf.after(cqk), p_kv.after(cqk), v_sp), B=1, H_KV=H_kv, G=H // H_kv,
                   d_blks=db, n_blks=nb, C=c_fd, arch=arch, valid_kv_offset=1, window=sw_i, T=T, causal=1, ring=ring_i)
      else:
        at = _run1(fa_nm, (1, H, T, D_h), dtypes.float32, (qf.after(cqk), p_kv.after(cqk), v_sp, v_vt), B=1, H=H, H_KV=H_kv, m_blks=T // 32,
                   d_blks=db, n_blks=np_i // 32, valid_kv_offset=0, q_start_from_end=0, window=sw_i, ring=ring_i, extent=0)
      ab = _run1("amd_attn_gate", (T, Q_dim), dt, (at, gr, v_vt), T_pad=T, H=H, d_blks=db, out_f16=f16)
      co = _allreduce(_qproj(p+"attn_output.weight", ab, Q_dim, D, T, v_vt))
      x1, h1 = _alloc((T, D), dtypes.float32), _alloc((T, D), dt)
      cr1 = _kcall("amd_muse_post_res_norm", (x1, h1, x, co, f32_u[p+"post_attention_norm.weight"], f32_u[p+"ffn_norm.weight"], v_vt), dev,
                   T_pad=T, dim=D, post_eps=c.post_norm_eps, next_eps=c.norm_eps, out_f16=f16, last_only=0, arch=arch)

      qt_g, rb_g, raw_g, lut_g = qraw[p+"ffn_gate.weight"]
      if is_dec and qt_g == qraw[p+"ffn_up.weight"][0]:
        fs = _alloc((1, H_ffn), dtypes.float32)
        fs_r = fs.after(_kcall("amd_gemv_swiglu_quant", (fs, fs, raw_g, qraw[p+"ffn_up.weight"][2], h1.after(cr1), lut_g), dev,
                               qtype=qt_g, out_features=H_ffn, in_features=D, raw_bytes=rb_g, arch=arch, do_swiglu=1))
      else:
        fg, fu = _qproj(p+"ffn_gate.weight", h1.after(cr1), D, H_ffn, T, v_vt), _qproj(p+"ffn_up.weight", h1.after(cr1), D, H_ffn, T, v_vt)
        fs_r = _run1("amd_muse_swiglu", (T, H_ffn), dt, (fg, fu, v_vt), T_pad=T, hidden=H_ffn, out_f16=f16)
      cf = _allreduce(_qproj(p+"ffn_down.weight", fs_r, H_ffn, D, T, v_vt))
      last = int(i == c.n_blk - 1)
      wn = f32_u["output_norm.weight"] if last else f32_u[f"blk.{i + 1}.attn_norm.weight"]
      h2 = _alloc((1 if last else T, D), dtypes.float32 if last else dt)
      x2 = h2 if last else _alloc((T, D), dtypes.float32)
      cr2 = _kcall("amd_muse_post_res_norm", (x2, h2, x1.after(cr1), cf, f32_u[p+"post_ffw_norm.weight"], wn, v_vt), dev,
                   T_pad=T, dim=D, post_eps=c.post_norm_eps, next_eps=c.norm_eps, out_f16=0 if last else f16, last_only=last, arch=arch)
      x, h = x2.after(cr2), h2.after(cr2)

    lg = _qproj("output.weight", h, D, c.padded_vocab_size, 1, v_vt)
    if return_logits:
      out_lg = finalize_logits(Tensor(lg), c.vocab_size, c.logit_scale, c.logit_softcap)
      return out_lg.to(d0) if isinstance(dev, tuple) else out_lg
    tok = _run1("amd_muse_logits_head", (1, 1), dtypes.int32, (lg, p_tmp, v_sd), padded_vocab=c.padded_vocab_size,
                vocab_size=c.vocab_size, logit_scale=c.logit_scale, logit_softcap=c.logit_softcap)
    return Tensor(tok).to(d0) if isinstance(dev, tuple) else Tensor(tok)

  jits: dict[int, _TinyJit] = {cs: TinyJit(_step) for cs in (1, *cs_list)}
  named_bufs: dict[str, UOp] = {**{f"q:{k}": raw_u for k, (_, _, raw_u, _) in qraw.items()}, **{f"f:{k}": u for k, u in f32_u.items()},
                                **{f"kv:{i}": u for i, u in enumerate(kv_u)}, **{f"lut:{qt}": u for qt, u in lut_u.items()},
                                "frq": frq_u, "zfrq": zfrq_u}
  ckey = jit_cache_key(cache_id, "muse-glimmer", c.max_context, cs_list, dev, arch) if cache_id is not None else None
  steps = cached_steps(ckey, jits, named_bufs)
  ring_val = ring_n if any(np_i < c.max_context for np_i in n_phys) else 0
  nbytes = sum(y.nbytes() * ndev for y in UOp.sink(*[w.uop for w in weights.values()]).toposort() if y.op is Ops.BUFFER)
  nparams = sum(int(w.numel()) for w in {id(w): w for w in weights.values()}.values())
  model = JitLLM(steps, c.max_context, device=dev, sliding_window=c.sw, ring=ring_val, nbytes=nbytes, nparams=nparams)
  return model, _step

def load_muse_jits(gguf:str|pathlib.Path, max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None, shard:int=1) -> tuple[JitLLM, dict]:
  kv, entries = gguf_parse(gguf)
  for k, (d, sh, t) in entries.items():
    while len(sh) > 1 and sh[0] == 1: sh = sh[1:]
    entries[k] = (d, sh, t)
  shard_map, repeats = {}, {}
  if shard > 1:
    n_kv = kv["muse-glimmer.attention.head_count_kv"]
    if n_kv < shard and shard % n_kv == 0:
      repeats, n_kv = {k: shard // n_kv for k in entries if k.split(".", 2)[-1] in ("attn_k.weight", "attn_v.weight")}, shard
    assert n_kv % shard == 0, f"tensor parallel needs KV heads divisible by {shard}"
    # Replicate token_embd/output.weight across shards to avoid logits allgather and keep logits_head single-device.
    rules = {**{w: 0 for w in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "ffn_gate.weight", "ffn_up.weight")},
             **{w: 1 for w in ("attn_output.weight", "ffn_down.weight")}}
    shard_map = {n: rules[k] for n in entries if (k := re.sub(r"^blk\.\d+\.", "", n)) in rules}
  devices = tuple(Device.canonicalize(f"{Device.DEFAULT}:{i}") for i in range(shard))
  w = gguf_shard(entries, devices, shard_map, repeats)
  half = bool(getenv("HALF", 1))
  if half: w = {k: v.cast("float16") if dtypes.is_float(v.dtype) else v for k, v in w.items()}
  if "output.weight" not in w: w["output.weight"] = w["token_embd.weight"]
  return build_muse_jits(kv, w, max_context=max_context, chunk_sizes=chunk_sizes, cache_id=(gguf_file_sig(gguf, entries), half))[0], kv
