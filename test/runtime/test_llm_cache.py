from dataclasses import replace
import itertools
import numpy as np
import pytest
from tinygrad import Device, Tensor, UOp
from tinygrad.engine.jit import jit_save, jit_load, _TinyJit
from tinygrad.nn.state import get_state_dict, load_state_dict
from tinygrad.llm import ops
from tinygrad.llm.model import Transformer, TransformerConfig, IndexerConfig
from tinygrad.llm.runner import LLMRunner
from tinygrad.llm.scheduler import ModelAdapter, Request, Scheduler

CONFIG = TransformerConfig(num_blocks=1, dim=16, hidden_dim=32, n_heads=2, n_kv_heads=1, norm_eps=1e-5,
  vocab_size=32, head_dim=8, rope_theta=10000, rope_dim=4, v_head_dim=8, max_context=16)
FLASH_CONFIG = replace(CONFIG, dim=256, hidden_dim=256, head_dim=64, rope_dim=64, v_head_dim=64, max_context=128)

@pytest.mark.parametrize("config", [
  CONFIG,
  FLASH_CONFIG,
  replace(CONFIG, kv_lora_rank=4, q_lora_rank=4, v_head_dim=4),
  replace(CONFIG, kv_lora_rank=4, q_lora_rank=4, v_head_dim=4,
          indexer=IndexerConfig(n_heads=2, head_dim=4, top_k=2, rope_dim=4)),
  replace(CONFIG, indexer=IndexerConfig(n_heads=2, head_dim=4, top_k=4, kpool=2)),
], ids=["mha", "mha_flash", "mla", "dsa", "pooled_indexer"])
def test_slots_replay(config):
  model = Transformer(replace(config, max_slots=3))
  for weight in get_state_dict(model).values(): weight.assign(Tensor.randn(weight.shape)*0.2).realize()
  references = [Transformer(config) for _ in range(3)]
  for reference in references: load_state_dict(reference, get_state_dict(model), verbose=False)
  temperature = Tensor([0.0]).contiguous().realize()
  # Reorder on capture and replay, keep unequal histories, then reuse slot zero.
  for slots, positions, tokens in [
    ((2, 0), (0, 0), [[1, 2], [3, 4]]),
    ((0, 2), (2, 2), [[5, 6], [7, 8]]),
    ((2, 0), (4, 4), [[9, 10], [11, 12]]),
    ((2, 1), (6, 0), [[13], [14]]),
    ((1, 2), (1, 7), [[15], [16]]),
    ((2, 1), (8, 2), [[17], [18]]),
    ((0, 2), (0, 9), [[19], [20]]),
    ((2, 0), (10, 1), [[21], [22]]),
  ]:
    got = model(Tensor(tokens), positions, temperature, cache_slots=slots).tolist()
    expected = [references[slot](Tensor([row]), (pos,), temperature).item() for slot, pos, row in zip(slots, positions, tokens)]
    assert got == [[token] for token in expected]
    block = model.blk[0]
    for slot, pos, row in zip(slots, positions, tokens):
      reference, end = references[slot].blk[0], pos+len(row)
      if config.kv_lora_rank:
        np.testing.assert_allclose(block.cache_k[slot, :, :end].numpy(), reference.cache_k[0, :, :end].numpy(), atol=2e-5, rtol=2e-5)
      else:
        np.testing.assert_allclose(block.cache_kv[:, slot, :, :end].numpy(), reference.cache_kv[:, 0, :, :end].numpy(), atol=2e-5, rtol=2e-5)
      if block.indexer:
        np.testing.assert_allclose(block.indexer.cache_kg[slot, :end].numpy(), reference.indexer.cache_kg[0, :end].numpy(), atol=2e-5, rtol=2e-5)
  assert model.prefill_jits[(2, 2)].cnt == 3 and model.prefill_jits[(2, 2)].captured is not None
  assert model.rollout_jits[2].cnt == 5 and model.rollout_jits[2].captured is not None


def test_slot_validation():
  model = Transformer(replace(CONFIG, max_slots=3))
  tokens, temperature = Tensor([[1], [2]]), Tensor([0.0])
  for slots, message in [((0,), "one distinct cache slot"), ((1, 1), "one distinct cache slot"),
                          ((-1, 0), "out of range"), ((0, 3), "out of range")]:
    with pytest.raises(AssertionError, match=message): model(tokens, (0, 0), temperature, cache_slots=slots)
  assert not hasattr(model.blk[0], "cache_kv")
  with pytest.raises(AssertionError, match="one position per batch row in slot mode"):
    model(tokens, (0,), temperature, cache_slots=(0, 1))
  with pytest.raises(AssertionError, match="slot capacity"):
    model(Tensor([[1, 2], [3, 4]]), (15, 0), temperature, cache_slots=(0, 1))
  count = UOp.variable("tokens", 1, 2).bind(2)
  with pytest.raises(AssertionError, match="slot capacity"):
    model(Tensor([[1, 2]])[:, :count], (15,), temperature, cache_slots=(2,))
  with pytest.raises(AssertionError, match="configure max_slots"):
    Transformer(CONFIG)(tokens, (0, 0), temperature, cache_slots=(0, 1))


def test_single_slot_boundary():
  model = Transformer(replace(CONFIG, max_slots=1))
  temperature = Tensor([0.0])
  for pos in (0, 1, 15): model(Tensor([[1]]), (pos,), temperature).realize()
  assert model.rollout_jits[1].cnt == 3 and model.rollout_jits[1].captured is not None


def test_default_slots():
  model = Transformer(replace(CONFIG, max_slots=3))
  for weight in get_state_dict(model).values(): weight.assign(Tensor.randn(weight.shape)*0.2).realize()
  tokens, temperature = Tensor([[1], [2]]), Tensor([0.0])
  model(tokens, (0, 0), temperature).realize()
  model(tokens, (1, 1), temperature, cache_slots=(2, 0)).realize()
  saved = model.blk[0].cache_kv[:, 2].numpy().copy()
  model(tokens, (2, 2), temperature).realize()
  np.testing.assert_array_equal(model.blk[0].cache_kv[:, 2].numpy(), saved)
  assert model.blk[0].cache_kv.shape[1] == 3
  assert model.rollout_jits[2].cnt == 3 and model.rollout_jits[2].captured is not None

def test_slot_flash_mha(monkeypatch):
  target = ops.amd_target(Tensor.empty(1).device)
  if target is None or target[0] != 12: pytest.skip("slotted flash prefill currently targets RDNA4")
  config = TransformerConfig(num_blocks=1, dim=256, hidden_dim=256, n_heads=2, n_kv_heads=1, norm_eps=1e-5,
    vocab_size=32, head_dim=64, rope_theta=10000, rope_dim=64, v_head_dim=64, max_context=128, max_slots=3)
  Tensor.manual_seed(1234)
  model = Transformer(config)
  for weight in get_state_dict(model).values(): weight.assign(Tensor.randn(weight.shape)*0.02).realize()
  reference = Transformer(replace(config,max_slots=0))
  load_state_dict(reference,get_state_dict(model),verbose=False)
  adapter = ModelAdapter(model,prefill_chunk=32)
  sched = Scheduler(adapter,prefill_chunk=32)
  reqs = [Request([1,2,3,4,5],max_tokens=4),Request([6,7,8],max_tokens=4)]
  for req in reqs: sched.submit(req)
  original_flash, calls = ops.flash_attn, []
  def flash(q, assigned_kv, start_pos, **kwargs):
    if kwargs.get("cache_slots"): calls.append((assigned_kv.shape,start_pos))
    return original_flash(q,assigned_kv,start_pos,**kwargs)
  def no_sdpa(*args,**kwargs): raise RuntimeError("generic SDPA fallback was used")
  monkeypatch.setattr(ops,"flash_attn",flash)
  monkeypatch.setattr(Tensor,"scaled_dot_product_attention",no_sdpa)
  for _ in range(100):
    if all(req.done for req in reqs): break
    sched.step()
  assert all(req.done and req.error is None for req in reqs), [req.error for req in reqs]
  for req in reqs:
    expected = list(itertools.islice(reference.generate(req.ids.copy(),chunk_size=32),4))
    assert req.generated == expected
  assert calls and all(shape[0] == 3 for shape,_ in calls)
  assert any(len(pos) == 2 for _,pos in calls)


def test_max_batches_cap():
  assert Transformer(replace(CONFIG, max_slots=2), max_batches=4).max_batches == 2
  assert Transformer(CONFIG, max_batches=4).max_batches == 1


@pytest.mark.parametrize("max_batches", [1, 2])
def test_runner_slot_roundtrip(tmp_path, monkeypatch, max_batches):
  model = Transformer(replace(CONFIG, max_slots=3), max_batches=max_batches)
  for weight in get_state_dict(model).values(): weight.assign(Tensor.randn(weight.shape) * 0.2).realize()
  model.warmup()
  assert model.max_batches == max_batches
  assert set(model.rollout_jits) == set(range(1, max_batches+1))
  for u in model.caches: Tensor(u).assign(Tensor.zeros(u.shape, dtype=u.dtype, device=u.device)).realize()
  refs = get_state_dict(model)
  caches = [Tensor.zeros(u.shape, dtype=u.dtype, device=u.device) for u in model.caches]
  fn = str(tmp_path / "runner.safetensors")
  prefill_items = {(k if isinstance(k, tuple) else (k, model._buckets[-1] if model._buckets else 1)): jit
                   for k, jit in model.prefill_jits.items() if jit.captured is not None}
  jits_to_save = {
    **{f"prefill_{B}_{T}": jit for (B, T), jit in prefill_items.items()},
    **{f"rollout_{B}": jit for B, jit in model.rollout_jits.items() if jit.captured is not None},
  }
  jit_save(jits_to_save, fn, refs={**refs, "caches": caches})
  jits = jit_load(fn, refs={**refs, "caches": caches})
  prefill = {tuple(map(int, k.split("_")[1:])): jit for k, jit in jits.items() if k.startswith("prefill_")}
  rollout = {int(k.split("_")[1]): jit for k, jit in jits.items() if k.startswith("rollout_")}
  assert set(rollout) == set(range(1, max_batches+1))
  runner = LLMRunner({int(cs): jit for cs, jit in jits.items() if cs.isdigit()}, refs, model.max_context,
                     max_slots=3, max_batches=max_batches, caches=caches, prefill_jits=prefill, rollout_jits=rollout)
  reference = Transformer(CONFIG)
  load_state_dict(reference, get_state_dict(model), verbose=False)
  calls, original_call = [], _TinyJit.__call__
  def record_call(jit, *args, **kwargs):
    calls.append(jit)
    return original_call(jit, *args, **kwargs)
  monkeypatch.setattr(_TinyJit, "__call__", record_call)
  decode_calls, original_decode = [], ModelAdapter.decode
  def record_decode(adapter, reqs):
    if Device.DEFAULT == "AMD": assert adapter._decode_tokens is not None
    before = len(calls)
    result = original_decode(adapter, reqs)
    decode_calls.append((len(reqs), calls[before:]))
    return result
  monkeypatch.setattr(ModelAdapter, "decode", record_decode)

  def run(reqs):
    expected = [list(itertools.islice(reference.generate(req.ids.copy(), chunk_size=32), req.max_tokens)) for req in reqs]
    sched = Scheduler(ModelAdapter(runner))
    for req in reqs: sched.submit(req)
    for _ in range(100):
      if all(req.done for req in reqs): break
      sched.step()
    assert [req.generated for req in reqs] == expected
    assert all(req.error is None for req in reqs)

  run([Request([1,2,3], max_tokens=4), Request([4,5,6], max_tokens=4)])
  expected_calls = [rollout[2]] if max_batches == 2 else [rollout[1], rollout[1]]
  assert any(B == 2 and used == expected_calls for B, used in decode_calls)
  if max_batches == 2:
    calls.clear()
    decode_calls.clear()
    run([Request([7,8,9], max_tokens=4), Request([10,11,12], max_tokens=4), Request([13,14,15], max_tokens=4)])
    assert 3 not in rollout
    assert any(B == 3 and used == [rollout[2], rollout[1]] for B, used in decode_calls)
