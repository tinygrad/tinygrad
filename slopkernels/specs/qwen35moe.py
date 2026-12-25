from __future__ import annotations
from dataclasses import dataclass
import functools
from tinygrad import Tensor
from slopkernels.specs.ops import apply_rope, causal_sdpa, finalize_logits, linear, rmsnorm, rope_freqs

@dataclass(frozen=True)
class Qwen35MoEConfig:
  n_blk: int
  n_heads: int
  n_kv_heads: int
  head_dim: int
  rope_dim: int
  vocab_size: int
  max_context: int
  rope_theta: float
  norm_eps: float
  ssm_layers: tuple[bool, ...]
  conv_kernel: int
  n_k_heads: int
  n_v_heads: int
  head_k_dim: int
  head_v_dim: int
  num_experts: int
  num_experts_per_tok: int
  norm_topk_prob: bool
  routed_scaling_factor: float
  shared_expert_dim: int
  shared_expert_gate: bool
  expert_gate_up: bool

  @staticmethod
  def from_kv(kv:dict, weights:dict[str, Tensor], max_context:int|None=None) -> Qwen35MoEConfig:
    a = "qwen35moe"
    n_blk = kv[f"{a}.block_count"] - kv.get(f"{a}.nextn_predict_layers", 0)
    n_heads = kv[f"{a}.attention.head_count"]
    head_dim = kv.get(f"{a}.attention.key_length", kv[f"{a}.embedding_length"] // n_heads)
    interval = kv.get(f"{a}.full_attention_interval", 4)
    ssm_layers = (tuple(bool(x) for x in kv[f"{a}.attention.recurrent_layers"][:n_blk]) if f"{a}.attention.recurrent_layers" in kv
                  else tuple((i + 1) % interval != 0 for i in range(n_blk)))
    ctx, n_v = kv[f"{a}.context_length"], kv[f"{a}.ssm.time_step_rank"]
    shared_dim = kv.get(f"{a}.expert_shared_feed_forward_length",
                        kv.get(f"{a}.expert_shared_count", 0) * kv.get(f"{a}.expert_feed_forward_length", 0))
    return Qwen35MoEConfig(
      n_blk=n_blk, n_heads=n_heads, n_kv_heads=kv[f"{a}.attention.head_count_kv"], head_dim=head_dim,
      rope_dim=kv.get(f"{a}.rope.dimension_count", head_dim),
      vocab_size=len(kv.get("tokenizer.ggml.tokens", ())) or kv.get(f"{a}.vocab_size", int(weights["token_embd.weight"].shape[0])),
      max_context=min(max_context, ctx) if max_context is not None else ctx,
      rope_theta=kv.get(f"{a}.rope.freq_base", 10000000.0), norm_eps=kv.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-6),
      ssm_layers=ssm_layers, conv_kernel=kv[f"{a}.ssm.conv_kernel"], n_k_heads=kv[f"{a}.ssm.group_count"],
      n_v_heads=n_v, head_k_dim=kv[f"{a}.ssm.state_size"], head_v_dim=kv[f"{a}.ssm.inner_size"] // n_v,
      num_experts=kv[f"{a}.expert_count"], num_experts_per_tok=kv[f"{a}.expert_used_count"],
      norm_topk_prob=bool(kv.get(f"{a}.expert_weights_norm", True)),
      routed_scaling_factor=float(kv.get(f"{a}.expert_weights_scale", 1.0)),
      shared_expert_dim=shared_dim, shared_expert_gate="blk.0.ffn_gate_inp_shexp.weight" in weights,
      expert_gate_up="blk.0.ffn_gate_up_exps.weight" in weights,
    )

def qwen35moe_spec(tokens:Tensor, w:dict[str, Tensor], c:Qwen35MoEConfig) -> Tensor:
  B, T = int(tokens.shape[0]), int(tokens.shape[1])
  x = w["token_embd.weight"][tokens.to(w["token_embd.weight"].device)].float()
  freqs = rope_freqs(c.rope_dim, T, c.rope_theta, x.device)
  for i in range(c.n_blk):
    p = f"blk.{i}."
    h = rmsnorm(x, w[p+"attn_norm.weight"], c.norm_eps)
    if c.ssm_layers[i]:
      qkv = linear(h, w[p+"attn_qkv.weight"]).float()
      gate = linear(h, w[p+"attn_gate.weight"]).float().reshape(B, T, c.n_v_heads, c.head_v_dim)
      beta = linear(h, w[p+"ssm_beta.weight"]).float().sigmoid().reshape(B, T, c.n_v_heads).transpose(1, 2)
      alpha = ((linear(h, w[p+"ssm_alpha.weight"]).float() + w[p+"ssm_dt.bias"].float()).softplus() * w[p+"ssm_a"].float())
      alpha = alpha.reshape(B, T, c.n_v_heads, 1).transpose(1, 2).exp()
      cw = w[p+"ssm_conv1d.weight"].float().flatten(1)
      padded = qkv.pad((None, (c.conv_kernel - 1, 0), None))
      conv = functools.reduce(lambda a, b: a + b, (padded[:, j:j + T] * cw[:, j] for j in range(c.conv_kernel))).silu()
      qd = c.n_k_heads * c.head_k_dim
      q, k, v = conv.split([qd, qd, c.n_v_heads * c.head_v_dim], dim=-1)
      rep = c.n_v_heads // c.n_k_heads
      q, k = (((zr := z.reshape(B, T, c.n_k_heads, c.head_k_dim)) * (zr.square().sum(-1, keepdim=True) + 1e-6).rsqrt())
              .repeat(1, 1, rep, 1).transpose(1, 2) for z in (q, k))
      q = q * (c.head_k_dim ** -0.5)
      v = v.reshape(B, T, c.n_v_heads, c.head_v_dim).transpose(1, 2)
      state = Tensor.zeros(B, c.n_v_heads, c.head_v_dim, c.head_k_dim, device=x.device)
      outs = []
      for t in range(T):
        s1 = state * alpha[:, :, t:t + 1]
        delta = (v[:, :, t].unsqueeze(-1) - (s1 * k[:, :, t].unsqueeze(-2)).sum(-1, keepdim=True)) * beta[:, :, t].unsqueeze(-1).unsqueeze(-1)
        state = s1 + delta * k[:, :, t].unsqueeze(-2)
        outs.append((state * q[:, :, t].unsqueeze(-2)).sum(-1))
      core = Tensor.stack(*outs, dim=1)
      z = rmsnorm(core, w[p+"ssm_norm.weight"], c.norm_eps) * gate.silu()
      sub = linear(z.reshape(B, T, -1), w[p+"ssm_out.weight"])
    else:
      qg = linear(h, w[p+"attn_q.weight"]).reshape(B, T, c.n_heads, 2, c.head_dim)
      q, gate = qg[:, :, :, 0, :].transpose(1, 2), qg[:, :, :, 1, :].reshape(B, T, c.n_heads * c.head_dim)
      k = linear(h, w[p+"attn_k.weight"]).reshape(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
      v = linear(h, w[p+"attn_v.weight"]).reshape(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
      q, k = rmsnorm(q, w[p+"attn_q_norm.weight"], c.norm_eps), rmsnorm(k, w[p+"attn_k_norm.weight"], c.norm_eps)
      q, k = apply_rope(q, freqs, interleaved=False), apply_rope(k, freqs, interleaved=False)
      attn = causal_sdpa(q, k, v).transpose(1, 2).reshape(B, T, -1)
      sub = linear(attn * gate.sigmoid(), w[p+"attn_output.weight"])
    x = x + sub
    h = rmsnorm(x, w[p+"post_attention_norm.weight"], c.norm_eps)
    router = linear(h, w[p+"ffn_gate_inp.weight"]).float()
    if c.norm_topk_prob:
      vals, sel = router.topk(c.num_experts_per_tok, dim=-1)
      probs = vals.softmax(-1) * c.routed_scaling_factor
    else:
      probs, sel = router.softmax(-1).topk(c.num_experts_per_tok, dim=-1)
      probs = probs * c.routed_scaling_factor
    he = h.unsqueeze(2).unsqueeze(-2)
    if c.expert_gate_up:
      eg, eu = (he @ w[p+"ffn_gate_up_exps.weight"][sel].transpose(-1, -2)).squeeze(-2).chunk(2, -1)
    else:
      eg = (he @ w[p+"ffn_gate_exps.weight"][sel].transpose(-1, -2)).squeeze(-2)
      eu = (he @ w[p+"ffn_up_exps.weight"][sel].transpose(-1, -2)).squeeze(-2)
    act = (eg.silu() * eu).unsqueeze(-2)
    x_down = (act @ w[p+"ffn_down_exps.weight"][sel].transpose(-1, -2)).squeeze(-2)
    ff = (x_down * probs.unsqueeze(-1)).sum(-2)
    if c.shared_expert_dim > 0:
      shexp = linear(linear(h, w[p+"ffn_gate_shexp.weight"]).silu() * linear(h, w[p+"ffn_up_shexp.weight"]), w[p+"ffn_down_shexp.weight"])
      if c.shared_expert_gate:
        shexp = shexp * (h.float() * w[p+"ffn_gate_inp_shexp.weight"].float()).sum(-1, keepdim=True).sigmoid()
      ff = ff + shexp
    x = x + ff
  return finalize_logits(linear(rmsnorm(x, w["output_norm.weight"], c.norm_eps), w.get("output.weight", w["token_embd.weight"])), c.vocab_size)
