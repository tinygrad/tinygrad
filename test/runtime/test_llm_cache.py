from dataclasses import replace
import numpy as np
import pytest
from tinygrad import Tensor, UOp
from tinygrad.nn.state import get_state_dict, load_state_dict
from tinygrad.llm.model import Transformer, TransformerConfig, IndexerConfig

CONFIG = TransformerConfig(num_blocks=1, dim=16, hidden_dim=32, n_heads=2, n_kv_heads=1, norm_eps=1e-5,
  vocab_size=32, head_dim=8, rope_theta=10000, rope_dim=4, v_head_dim=8, max_context=16)

@pytest.mark.parametrize("config", [
  CONFIG,
  replace(CONFIG, kv_lora_rank=4, q_lora_rank=4, v_head_dim=4),
  replace(CONFIG, kv_lora_rank=4, q_lora_rank=4, v_head_dim=4,
          indexer=IndexerConfig(n_heads=2, head_dim=4, top_k=2, rope_dim=4)),
  replace(CONFIG, indexer=IndexerConfig(n_heads=2, head_dim=4, top_k=4, kpool=2)),
], ids=["mha", "mla", "dsa", "pooled_indexer"])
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
