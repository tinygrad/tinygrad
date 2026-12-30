from __future__ import annotations
import itertools
import unittest
from unittest.mock import patch
from dataclasses import replace
from types import SimpleNamespace

from tinygrad import Context, Device, Tensor, dtypes
from tinygrad.llm.model import Transformer, TransformerConfig
from tinygrad.llm.scheduler import Request, Scheduler, ModelAdapter
from tinygrad.nn.state import get_state_dict, load_state_dict

CONFIG = TransformerConfig(num_blocks=1, dim=8, hidden_dim=16, n_heads=2, n_kv_heads=1, norm_eps=1e-5,
  vocab_size=32, head_dim=4, rope_theta=10000, rope_dim=4, v_head_dim=4, max_context=48)

class RecordingAdapter(ModelAdapter):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.temperature_calls:list[tuple[float,...]] = []
    self.attach_calls:list[tuple[Request,int]] = []
    self.prefill_calls:list[tuple[int,int,bool,list[int]]] = []
    self.decode_calls:list[tuple[int,...]] = []
  def attach(self, req):
    attached = super().attach(req)
    if attached: self.attach_calls.append((req, req.n))
    return attached
  def prefill(self, req, end, *, replay=False):
    start = req.n
    result = super().prefill(req, end, replay=replay)
    self.prefill_calls.append((start, end, replay, result.tokens))
    return result
  def decode(self, reqs):
    self.decode_calls.append(tuple(req.state.id for req in reqs))
    self.temperature_calls.append(tuple(req.temperature for req in reqs))
    return super().decode(reqs)

class FixedSlotTest(unittest.TestCase):
  def setUp(self):
    # NULL has no executable buffers; PYTHON runs the same tensor graphs without needing a C compiler.
    self.enterContext(Context(DEV="PYTHON"))

  def model(self, slots:int=2) -> Transformer:
    model = Transformer(replace(CONFIG, max_slots=slots))
    for weight in get_state_dict(model).values(): weight.assign(Tensor.randn(weight.shape) * 0.2).realize()
    return model

  def reference(self, model:Transformer, ids:list[int], count:int) -> list[int]:
    reference = Transformer(CONFIG)
    load_state_dict(reference, get_state_dict(model), verbose=False)
    return list(itertools.islice(reference.generate(ids.copy(), chunk_size=3), count))

  def run_until_done(self, sched:Scheduler, reqs:list[Request]):
    for _ in range(1000):
      if all(req.done for req in reqs): return
      self.assertTrue(sched.step(), "scheduler stalled")
    self.fail("requests did not finish")

  def test_multi_request_isolation_exhaustion_and_changing_decode_batches(self):
    adapter = RecordingAdapter(self.model(2), prefill_chunk=3)
    sched = Scheduler(adapter, prefill_chunk=3)
    prompts = [[1,2,3,4,5], [6,7], [8,9,10,11], [12,13,14]]
    counts = [5,2,4,3]
    expected = [self.reference(adapter.model, ids, n) for ids,n in zip(prompts,counts)]
    reqs = [Request(ids, max_tokens=n) for ids,n in zip(prompts,counts)]
    for req in reqs: sched.submit(req)
    self.run_until_done(sched, reqs)

    for req, wanted in zip(reqs, expected):
      self.assertIsNone(req.error)
      self.assertEqual(req.generated, wanted)
      self.assertIsNone(req.state)
    self.assertTrue(all(s.owner is None for s in adapter.slots))
    self.assertIn(2, {len(rows) for rows in adapter.decode_calls})
    self.assertIn(1, {len(rows) for rows in adapter.decode_calls})
    self.assertTrue(all(len(rows) == len(set(rows)) for rows in adapter.decode_calls))

  def test_decode_without_host_buffer(self):
    model = self.model(1)
    adapter = ModelAdapter(model, prefill_chunk=3, host_decode_tokens=False)
    self.assertIsNone(adapter._decode_tokens)
    sched = Scheduler(adapter, prefill_chunk=3)
    req = Request([1,2,3], max_tokens=4)
    expected = self.reference(model, req.ids, 4)
    sched.submit(req)
    self.run_until_done(sched, [req])
    self.assertIsNone(req.error)
    self.assertEqual(req.generated, expected)
    self.assertEqual(model.rollout_jits[1].cnt, 3)
    self.assertIsNotNone(model.rollout_jits[1].captured)

  def test_decode_error_synchronizes_token_device(self):
    model = self.model(1)
    adapter = ModelAdapter(model, prefill_chunk=3)
    req = Request([1,2,3], max_tokens=4)
    self.assertTrue(adapter.attach(req))
    result = adapter.prefill(req, len(req.ids))
    req.n, req.generated, req.history = result.n, req.generated + result.tokens, req.history + result.tokens
    def fail(*args): raise RuntimeError("decode failed")
    model.rollout_jits[1] = fail
    device = Device[Device.DEFAULT]
    with patch.object(device, "synchronize", wraps=device.synchronize) as synchronize:
      with self.assertRaisesRegex(RuntimeError, "decode failed"): adapter.decode([req])
      synchronize.assert_called()

  def test_decode_reuses_batch_token_buffer_and_generation_params(self):
    model = self.model(1)
    adapter = ModelAdapter(model, prefill_chunk=3)
    sched = Scheduler(adapter, prefill_chunk=3)
    original_rollout, calls = model.rollout_jits[1], []
    def rollout(*args):
      out = original_rollout(*args)
      calls.append((args[0], args[1], out))
      return out
    model.rollout_jits[1] = rollout
    req = Request([1,2,3], max_tokens=4)
    expected = self.reference(model, req.ids, 4)
    sched.submit(req)
    self.run_until_done(sched, [req])
    self.assertIsNone(req.error)
    self.assertEqual(req.generated, expected)
    self.assertEqual(len(calls), 3)
    for current in calls:
      self.assertIs(current[0], calls[0][0])
      self.assertIs(current[1], calls[0][1])

  def test_legacy_warmup_then_slotted_decode(self):
    model = self.model(1)
    model.warmup()  # legacy rollout uses temperature shape (1,), which the slotted B=1 path must match
    adapter = ModelAdapter(model)
    sched = Scheduler(adapter)
    req = Request([1], max_tokens=2)
    expected = self.reference(model, [1], 2)
    sched.submit(req)
    self.run_until_done(sched, [req])
    self.assertIsNone(req.error)
    self.assertEqual(req.generated, expected)

  def test_legacy_warmup_with_different_prefill_chunk(self):
    model = self.model(1)
    model.warmup()
    adapter = ModelAdapter(model, prefill_chunk=3)
    sched = Scheduler(adapter, prefill_chunk=3)
    req = Request([1], max_tokens=2)
    expected = self.reference(model, [1], 2)
    sched.submit(req)
    self.run_until_done(sched, [req])
    self.assertIsNone(req.error)
    self.assertEqual(req.generated, expected)

  def test_prefix_reuse_and_exact_resume(self):
    adapter = RecordingAdapter(self.model(1), prefill_chunk=2)
    sched = Scheduler(adapter, prefill_chunk=2)
    prompt, count = [1,2,3,4,5], 5
    expected = self.reference(adapter.model, prompt, count)

    original = Request(prompt, max_tokens=3)
    sched.submit(original)
    self.run_until_done(sched, [original])
    self.assertEqual(original.generated, expected[:3])

    # The cached frontier is prompt + all but the last emitted token, exactly a resume's prefill target.
    adapter.prefill_calls.clear()
    resumed = Request(prompt, max_tokens=5)
    resumed.generated = original.generated.copy()
    sched.submit(resumed)
    self.run_until_done(sched, [resumed])
    self.assertIsNone(resumed.error)
    self.assertEqual([n for r,n in adapter.attach_calls if r is resumed], [len(prompt)+2])
    self.assertEqual(resumed.generated, expected)
    self.assertEqual(adapter.prefill_calls, [], "an exact restore must not replay")

    # Initial generation always leaves the last prompt token for prefill, even with a longer cached history.
    adapter.prefill_calls.clear()
    repeated = Request(prompt, max_tokens=1)
    sched.submit(repeated)
    self.run_until_done(sched, [repeated])
    self.assertEqual([n for r,n in adapter.attach_calls if r is repeated], [len(prompt)-1])
    self.assertEqual(repeated.generated, expected[:1])
    self.assertEqual([(start,end,replay) for start,end,replay,_ in adapter.prefill_calls], [(len(prompt)-1,len(prompt),False)])

    # Plain attention can retain a valid prefix even when the cached suffix diverges.
    adapter.prefill_calls.clear()
    divergent_ids = [1,2,3,9,10]
    divergent_expected = self.reference(adapter.model, divergent_ids, 1)
    divergent = Request(divergent_ids, max_tokens=1)
    sched.submit(divergent)
    self.run_until_done(sched, [divergent])
    self.assertEqual([n for r,n in adapter.attach_calls if r is divergent], [3])
    self.assertEqual(divergent.generated, divergent_expected)
    self.assertEqual([(start,end) for start,end,_,_ in adapter.prefill_calls], [(3,5)])

  def test_resume_without_cache_replays_without_duplicate_output(self):
    adapter = RecordingAdapter(self.model(1), prefill_chunk=3)
    sched = Scheduler(adapter, prefill_chunk=3)
    prompt = [4,5,6,7]
    expected = self.reference(adapter.model, prompt, 4)
    req = Request(prompt, max_tokens=4)
    req.generated = expected[:2]
    sched.submit(req)
    self.run_until_done(sched, [req])
    self.assertIsNone(req.error)
    self.assertEqual([n for r,n in adapter.attach_calls if r is req], [0])
    self.assertEqual(req.generated, expected)
    self.assertTrue(adapter.prefill_calls)
    self.assertTrue(all(replay and not tokens for _,_,replay,tokens in adapter.prefill_calls))
    self.assertEqual(sum(end-start for start,end,_,_ in adapter.prefill_calls), len(prompt)+1)

  def test_cancellation_then_clean_slot_reuse(self):
    adapter = ModelAdapter(self.model(1), prefill_chunk=2)
    sched = Scheduler(adapter, prefill_chunk=2)
    disconnected = [False]
    cancelled = Request([1,2,3,4,5], disconnected=lambda:disconnected[0])
    sched.submit(cancelled)
    sched.step()
    self.assertEqual(cancelled.n, 2)
    disconnected[0] = True
    sched.step()
    self.assertTrue(cancelled.done)
    self.assertIsNone(cancelled.state)
    self.assertIsNone(adapter.slots[0].owner)
    self.assertEqual(adapter.slots[0].tokens, [])

    replacement = Request([6,7], max_tokens=2)
    expected = self.reference(adapter.model, replacement.ids, 2)
    sched.submit(replacement)
    self.run_until_done(sched, [replacement])
    self.assertIsNone(replacement.error)
    self.assertEqual(replacement.generated, expected)

  def test_batch_three_positions_and_temperature_rows(self):
    adapter = RecordingAdapter(self.model(3), prefill_chunk=2)
    sched = Scheduler(adapter, prefill_chunk=2)
    prompts = [[1,2], [3,4,5], [6,7,8,9]]
    counts = [6,4,4]
    expected = [self.reference(adapter.model, ids, n) for ids,n in zip(prompts,counts)]
    reqs = [Request(ids, max_tokens=n) for ids,n in zip(prompts,counts)]
    for req in reqs: sched.submit(req)
    self.run_until_done(sched, reqs)
    for req,wanted in zip(reqs,expected):
      self.assertIsNone(req.error)
      self.assertEqual(req.generated,wanted)
    self.assertIn(3, {len(rows) for rows in adapter.decode_calls})
    self.assertIn(1, {len(rows) for rows in adapter.decode_calls})
    self.assertIn((0.0,0.0,0.0), adapter.temperature_calls)
    self.assertTrue(all(len(rows) == len(set(rows)) for rows in adapter.decode_calls))

  def test_slot_exhaustion_invalidation_and_lru(self):
    adapter = ModelAdapter(self.model(2), prefill_chunk=2)
    first, second, waiting = Request([1]), Request([2]), Request([3])
    self.assertTrue(adapter.attach(first))
    self.assertTrue(adapter.attach(second))
    waiting.n, marker = 17, object()
    waiting.state = marker
    self.assertFalse(adapter.attach(waiting))
    self.assertEqual((waiting.n, waiting.state), (17, marker))

    # An invalid idle slot is used before a valid LRU slot.
    first_id = first.state.id
    adapter.release(first, keep=False)
    self.assertEqual((len(adapter.slots[first_id].tokens), adapter.slots[first_id].tokens), (0, []))
    self.assertTrue(adapter.attach(waiting))
    self.assertEqual((waiting.state.id, waiting.n), (first_id, 0))
    adapter.release(waiting, keep=False)
    adapter.release(second, keep=False)

    # Populate two valid one-token caches, then verify that a miss replaces the older one.
    for token in [4,5]:
      req = Request([token])
      self.assertTrue(adapter.attach(req))
      result = adapter.prefill(req, 1)
      req.n = result.n
      req.generated.extend(result.tokens)
      adapter.release(req, keep=True)
    oldest_id, newest_id = 0, 1
    self.assertLess(adapter.slots[oldest_id].last_used, adapter.slots[newest_id].last_used)
    miss = Request([6])
    self.assertTrue(adapter.attach(miss))
    self.assertEqual((miss.state.id, miss.n), (oldest_id, 0))
    self.assertEqual(adapter.slots[newest_id].tokens, [5])

  def test_default_scheduler_chunk(self):
    model = self.model(1)
    adapter = ModelAdapter(model)
    sched = Scheduler(adapter)  # the adapter owns its chunk default; Scheduler must use it
    req = Request(list(range(1, 41)), max_tokens=1)
    expected = self.reference(model, req.ids, 1)
    sched.submit(req)
    self.run_until_done(sched, [req])
    self.assertIsNone(req.error)
    self.assertEqual(req.generated, expected)
    self.assertEqual(sched.prefill_chunk, adapter.prefill_chunk)

  def test_configuration_validation(self):
    with self.assertRaisesRegex(AssertionError, "max_slots"):
      ModelAdapter(Transformer(CONFIG))
    recurrent = SimpleNamespace(config=SimpleNamespace(max_slots=1), recurrent=True)
    with self.assertRaisesRegex(AssertionError, "recurrent"):
      ModelAdapter(recurrent)

  def test_temperature_zero_greedy(self):
    from tinygrad.llm.model import tempered_logits, _sample
    Tensor.manual_seed(0)
    cfg = replace(CONFIG, vocab_size=8, max_context=8)
    logits = Tensor([1e30, 2e30] + [1e30] * 6, dtype=dtypes.float32) * (Tensor.arange(16) < 4).cast(dtypes.float32).reshape(16, 1)
    temps = (Tensor.arange(16) >= 8).cast(dtypes.float32).reshape(16, 1)
    rows = _sample(tempered_logits(logits, temps, cfg), temps).tolist()
    self.assertEqual(rows[:8], [1] * 4 + [0] * 4)
    self.assertGreater(len(set(rows[8:])), 1)

if __name__ == "__main__": unittest.main()
