from __future__ import annotations
import queue
import random
import threading
import unittest
from collections import OrderedDict
from dataclasses import dataclass

from tinygrad.llm.scheduler import Request, Scheduler, StepResult

def default_token(ids:list[int], generated:list[int]) -> int:
  history = ids + generated
  return 1 + (17 * history[-1] + 31 * len(history) + 7 * sum(history)) % 89

def next_token(ids:list[int], generated:list[int], scripts:dict[tuple[int, ...], list[int]]) -> int:
  script = scripts.get(tuple(ids), [])
  return script[len(generated)] if len(generated) < len(script) else default_token(ids, generated)

def reference(ids:list[int], max_tokens:int|None, max_context:int, is_end,
              scripts:dict[tuple[int, ...], list[int]], initial:list[int]|None=None) -> tuple[list[int], str]:
  generated = list(initial or [])
  if not ids: raise ValueError
  if len(ids) >= max_context or max_tokens == 0: return generated, "length"
  while max_tokens is None or len(generated) < max_tokens:
    token = next_token(ids, generated, scripts)
    if is_end(token): return generated, "stop"
    generated.append(token)
    if len(ids) + len(generated) >= max_context: return generated, "length"
  return generated, "length"

def model_history(req:Request) -> list[int]: return req.ids + req.generated

def prefill_target(req:Request) -> int:
  return len(req.ids) if not req.generated else len(model_history(req)) - 1

@dataclass
class FakeState:
  committed: tuple[int, ...]
  slot: int
  restored: bool = False

class FakeFixedSlotAdapter:
  def __init__(self, slots:int=2, max_context:int=64, cache_entries:int=8, recurrent:bool=False,
               scripts:dict[tuple[int, ...], list[int]]|None=None):
    self.slots, self.max_context, self.cache_entries, self.recurrent = slots, max_context, cache_entries, recurrent
    self.scripts = scripts or {}
    self.active:dict[Request, FakeState] = {}
    self.cache:OrderedDict[tuple[int, ...], tuple[int, ...]] = OrderedDict()
    self.free_slots = list(range(slots))
    self.attach_calls:list[Request] = []
    self.prefill_calls:list[tuple[Request, int, int, bool]] = []
    self.decode_calls:list[tuple[Request, ...]] = []
    self.release_calls:list[tuple[Request, bool, int]] = []
    self.restores:list[tuple[Request, int]] = []
    self.events:list[tuple[str, Request]] = []
    self.attach_errors:dict[Request, Exception] = {}
    self.prefill_errors:dict[Request, Exception] = {}
    self.decode_errors:dict[Request, Exception] = {}
    self.bad_prefill_n:Request|None = None
    self.short_decode_result = False
    self.attach_without_state = False
    self.decode_n_adjust = 0
    self.decode_bundles:dict[Request, list[int]] = {}
    self.bundle_requests:set[Request] = set()
    self.attach_misses = 0
    self.max_active = 0

  def token(self, req:Request) -> int: return next_token(req.ids, req.generated, self.scripts)

  def _restore(self, req:Request) -> tuple[int, tuple[int, ...]|None]:
    history, target = model_history(req), prefill_target(req)
    # A brand-new prompt must execute its last token to obtain its first output.
    limit = target if req.generated else target - 1
    best_n, best_key = 0, None
    for key, snapshot in self.cache.items():
      if self.recurrent:
        n = len(snapshot) if len(snapshot) <= limit and tuple(history[:len(snapshot)]) == snapshot else 0
      else:
        n = 0
        for a, b in zip(snapshot, history):
          if a != b: break
          n += 1
        n = min(n, limit)
      if n > best_n: best_n, best_key = n, key
    if best_key is not None: self.cache.move_to_end(best_key)
    return best_n, best_key

  def attach(self, req:Request) -> bool:
    self.attach_calls.append(req)
    self.events.append(("attach", req))
    if req in self.active: raise AssertionError("request attached twice")
    if req in self.attach_errors: raise self.attach_errors[req]
    if not self.free_slots:
      self.attach_misses += 1
      return False
    n, key = self._restore(req)
    history = model_history(req)
    slot = self.free_slots.pop(0)
    state = FakeState(tuple(history[:n]), slot, restored=n > 0)
    self.active[req] = state
    req.n, req.state = n, None if self.attach_without_state else state
    self.max_active = max(self.max_active, len(self.active))
    if key is not None: self.restores.append((req, n))
    return True

  def prefill(self, req:Request, end:int, *, replay:bool=False) -> StepResult:
    if req not in self.active or req.state is not self.active[req]: raise AssertionError("prefill without ownership")
    start = req.n
    self.prefill_calls.append((req, start, end, replay))
    self.events.append(("prefill", req))
    if req in self.prefill_errors: raise self.prefill_errors[req]
    target = prefill_target(req)
    assert replay == bool(req.generated), "only resumed histories are replayed"
    assert start <= end <= target
    state = self.active[req]
    history = model_history(req)
    assert state.committed == tuple(history[:start])
    state.committed = tuple(history[:end])
    # Replay and incomplete chunks are output-free. Decode owns a resume's last token.
    tokens = [self.token(req)] if end == target and not req.generated else []
    return StepResult(tokens=tokens, n=end - 1 if req is self.bad_prefill_n else end)

  def decode(self, reqs:list[Request]) -> list[StepResult]:
    rows = tuple(reqs)
    self.decode_calls.append(rows)
    for req in rows: self.events.append(("decode", req))
    for req in rows:
      if req in self.decode_errors: raise self.decode_errors[req]
    if self.short_decode_result: return []
    results = []
    for req in rows:
      if req not in self.active or req.state is not self.active[req]: raise AssertionError("decode without ownership")
      state = self.active[req]
      history = model_history(req)
      assert req.n == len(history) - 1, "decode must consume exactly the last emitted token"
      assert state.committed == tuple(history[:req.n])
      bundle = self.decode_bundles.pop(req, None)
      if bundle is not None:
        self.bundle_requests.add(req)
        raw_history = history + bundle
        new_n = req.n + len(bundle) + self.decode_n_adjust
        state.committed = tuple(raw_history[:req.n + len(bundle)])
        results.append(StepResult(tokens=list(bundle), n=new_n))
      else:
        state.committed = tuple(history[:req.n + 1])
        results.append(StepResult(tokens=[self.token(req)], n=req.n + 1 + self.decode_n_adjust))
    return results

  def release(self, req:Request, *, keep:bool) -> None:
    if req not in self.active: raise AssertionError("release without ownership")
    state = self.active[req]
    if keep and req not in self.bundle_requests: assert state.committed == tuple(model_history(req)[:req.n])
    self.release_calls.append((req, keep, req.n))
    self.events.append(("release", req))
    if keep and self.cache_entries and state.committed:
      key = state.committed
      self.cache.pop(key, None)
      self.cache[key] = key
      while len(self.cache) > self.cache_entries: self.cache.popitem(last=False)
    del self.active[req]
    self.free_slots.append(state.slot)
    self.free_slots.sort()
    req.state = None

def collect(req:Request) -> list[int]:
  out, terminated = [], False
  while True:
    try: item = req.out.get_nowait()
    except queue.Empty: break
    if item is None:
      if terminated: raise AssertionError("request emitted None more than once")
      terminated = True
    else:
      if terminated: raise AssertionError("request emitted output after None")
      out.append(item)
  if not terminated: raise AssertionError("request did not emit None")
  return out

def run_until(sched:Scheduler, reqs:list[Request], max_steps:int=2000) -> None:
  for _ in range(max_steps):
    if all(req.done for req in reqs): return
    if not sched.step() and not all(req.done for req in reqs): raise AssertionError("scheduler stalled")
  raise AssertionError("requests did not finish")

def run_until_idle(sched:Scheduler, max_steps:int=100000) -> None:
  for _ in range(max_steps):
    if sched.idle: return
    if not sched.step() and not sched.idle: raise AssertionError("scheduler stalled")
  if not sched.idle: raise AssertionError("scheduler did not become idle")

def releases_for(adapter:FakeFixedSlotAdapter, req:Request) -> list[tuple[Request, bool, int]]:
  return [row for row in adapter.release_calls if row[0] is req]

class SchedulerRequestTest(unittest.TestCase):
  def test_request_copies_prompt_and_initializes_public_state(self):
    ids = [1, 2, 3]
    req = Request(ids)
    ids.append(4)
    self.assertEqual(req.ids, [1, 2, 3])
    self.assertIsNot(req.ids, ids)
    self.assertEqual(req.generated, [])
    self.assertEqual(req.n, 0)
    self.assertIsNone(req.error)
    self.assertEqual(req.finish_reason, "stop")
    self.assertFalse(req.done)
    self.assertFalse(req.disconnected())
    self.assertIsNone(req.max_tokens)
    self.assertEqual(req.temperature, 0.0)

  def test_immediate_limits_terminate_once_without_adapter_ownership(self):
    adapter = FakeFixedSlotAdapter(max_context=4)
    sched = Scheduler(adapter, is_end=lambda t:t == 999)
    for req in [Request([], max_tokens=2), Request([1, 2, 3, 4]), Request([1], max_tokens=0)]:
      sched.submit(req)
      self.assertTrue(req.done)
      self.assertEqual(req.finish_reason, "length" if req.ids else "stop")
      if not req.ids: self.assertIsInstance(req.error, ValueError)
      self.assertEqual(collect(req), [])
    self.assertFalse(sched.step())
    self.assertEqual(adapter.attach_calls, [])
    self.assertEqual(adapter.release_calls, [])

class SchedulerExecutionTest(unittest.TestCase):
  def make(self, **kwargs):
    adapter_kwargs = {k:kwargs.pop(k) for k in list(kwargs) if k in {"slots", "max_context", "cache_entries", "recurrent", "scripts"}}
    adapter = FakeFixedSlotAdapter(**adapter_kwargs)
    return adapter, Scheduler(adapter, prefill_chunk=kwargs.pop("prefill_chunk", 2), is_end=kwargs.pop("is_end", lambda t:t == 999))

  def assert_completed(self, adapter, sched, req, expected, reason):
    sched.submit(req)
    run_until(sched, [req])
    self.assertTrue(req.done)
    self.assertIsNone(req.error)
    self.assertEqual(req.finish_reason, reason)
    self.assertEqual(collect(req), expected)
    self.assertEqual(req.generated, expected)
    self.assertEqual(len(releases_for(adapter, req)), 1)
    self.assertTrue(releases_for(adapter, req)[0][1])

  def test_histories_match_reference_under_interleaved_decode(self):
    scripts = {(1, 2, 3):[10, 11, 999], (4, 5):[20, 999], (7, 8, 9):[30, 31, 32, 999]}
    adapter, sched = self.make(slots=3, scripts=scripts)
    reqs = [Request([1, 2, 3]), Request([4, 5]), Request([7, 8, 9]), Request([11, 12], max_tokens=3)]
    for req in reqs: sched.submit(req)
    run_until(sched, reqs)
    for req in reqs:
      expected, reason = reference(req.ids, req.max_tokens, adapter.max_context, sched.is_end, adapter.scripts)
      self.assertEqual(collect(req), expected)
      self.assertEqual(req.generated, expected)
      self.assertEqual(req.finish_reason, reason)
      self.assertIsNone(req.error)

    # A different admission order and slot count cannot change any request's history.
    adapter2, sched2 = self.make(slots=1, scripts=scripts)
    reqs2 = [Request(req.ids, max_tokens=req.max_tokens) for req in reversed(reqs)]
    for req in reqs2: sched2.submit(req)
    run_until(sched2, reqs2)
    by_prompt = {tuple(req.ids):collect(req) for req in reqs2}
    for req in reqs: self.assertEqual(by_prompt[tuple(req.ids)], req.generated)

  def test_slot_exhaustion_admits_only_after_normal_release(self):
    adapter, sched = self.make(slots=2)
    first, second, third = Request([1], max_tokens=1), Request([2], max_tokens=3), Request([3], max_tokens=2)
    for req in [first, second, third]: sched.submit(req)
    sched.step()
    self.assertEqual(set(adapter.active), {second})  # first released; third cannot admit until the next step
    self.assertEqual(adapter.max_active, 2)
    self.assertIn(third, sched.pending)
    self.assertNotIn(third, adapter.active)
    self.assertTrue(first.done)
    self.assertEqual(releases_for(adapter, first)[0][1], True)
    self.assertGreaterEqual(adapter.attach_misses, 1)

    sched.step()
    self.assertIn(third, adapter.active)
    self.assertNotIn(third, sched.pending)
    run_until(sched, [second, third])
    self.assertEqual(len(adapter.active), 0)
    self.assertLessEqual(adapter.max_active, 2)
    for req in [first, second, third]:
      expected, _ = reference(req.ids, req.max_tokens, adapter.max_context, sched.is_end, adapter.scripts)
      self.assertEqual(collect(req), expected)
      self.assertEqual(len(releases_for(adapter, req)), 1)

  def test_chunked_prefill_positions_and_output_boundaries(self):
    adapter, sched = self.make(slots=1, prefill_chunk=2)
    req = Request([1, 2, 3, 4, 5], max_tokens=2)
    sched.submit(req)
    sched.step()
    self.assertEqual(req.n, 2)
    self.assertEqual(req.generated, [])
    self.assertIn(req, sched.filling)
    sched.step()
    self.assertEqual(req.n, 4)
    self.assertEqual(req.generated, [])
    self.assertIn(req, sched.filling)
    sched.step()
    self.assertEqual(req.n, 5)
    self.assertEqual(len(req.generated), 1, "a request gets only one output-producing phase per step")
    self.assertIn(req, sched.decoding)
    self.assertEqual([(start, end, replay) for _, start, end, replay in adapter.prefill_calls], [(0, 2, False), (2, 4, False), (4, 5, False)])
    run_until(sched, [req])
    expected, _ = reference(req.ids, req.max_tokens, adapter.max_context, sched.is_end, adapter.scripts)
    self.assertEqual(collect(req), expected)
    state = adapter.cache[tuple(req.ids + req.generated[:-1])]
    self.assertEqual(state, tuple(req.ids + req.generated[:-1]))

  def test_kv_prefix_reuse_and_lru_eviction(self):
    adapter, sched = self.make(slots=1, cache_entries=2, prefill_chunk=2)
    def run(ids):
      req = Request(list(ids), max_tokens=1)
      sched.submit(req)
      run_until(sched, [req])
      return req, collect(req)

    a, a_out = run([1, 2, 3, 4])
    b, _ = run([9, 8, 7, 6])

    # Reusing A touches it. KV can discard the final cached prompt position.
    a2, a2_out = run([1, 2, 3, 4])
    self.assertEqual(a2_out, a_out)
    self.assertEqual([(start, end) for r, start, end, _ in adapter.prefill_calls if r is a2], [(3, 4)])
    run([5, 6, 7, 8])  # C evicts B, not the more recently used A.

    a3, _ = run([1, 2, 3, 4])
    b2, _ = run([9, 8, 7, 6])
    self.assertEqual(adapter.restores[-1], (a3, 3))

  def test_recurrent_does_not_truncate_an_offloaded_state(self):
    adapter, sched = self.make(slots=1, cache_entries=2, recurrent=True)
    first = Request([1, 2, 3, 4], max_tokens=1)
    sched.submit(first)
    run_until(sched, [first])
    first_out = collect(first)
    second = Request([1, 2, 3, 4], max_tokens=1)
    sched.submit(second)
    run_until(sched, [second])
    self.assertEqual(collect(second), first_out)
    self.assertEqual([(start, end) for r, start, end, _ in adapter.prefill_calls if r is second], [(0, 2), (2, 4)])

  def test_decode_composition_changes_without_double_stepping_new_requests(self):
    scripts = {(1,):[10, 11, 12, 13, 999], (2,):[20, 999], (3,):[30, 31, 999]}
    adapter, sched = self.make(slots=3, scripts=scripts, prefill_chunk=4)
    long = Request([1])
    sched.submit(long)
    sched.step()
    self.assertEqual(long.generated, [10])
    self.assertNotIn(long, adapter.decode_calls[-1] if adapter.decode_calls else ())

    short = Request([2])
    sched.submit(short)
    sched.step()
    self.assertEqual(short.generated, [20])
    self.assertEqual(adapter.decode_calls[-1], (long,))
    sched.step()
    self.assertEqual(adapter.decode_calls[-1], (long, short))
    self.assertTrue(short.done)

    third = Request([3])
    sched.submit(third)
    sched.step()
    self.assertEqual(adapter.decode_calls[-1], (long,))
    self.assertEqual(third.generated, [30])
    run_until(sched, [long, third])
    self.assertTrue(all(req.done for req in [long, short, third]))
    for req in [long, short, third]:
      expected, _ = reference(req.ids, req.max_tokens, adapter.max_context, sched.is_end, adapter.scripts)
      self.assertEqual(collect(req), expected)
    for rows in adapter.decode_calls:
      self.assertEqual(len(rows), len(set(rows)))

  def test_eos_max_tokens_and_context_all_release_normally(self):
    scripts = {(1,):[999], (2,):[10, 999], (3,):[10, 11, 12]}
    adapter, sched = self.make(slots=1, max_context=5, scripts=scripts)
    cases = [(Request([1]), [], "stop"), (Request([2]), [10], "stop"),
             (Request([3], max_tokens=2), [10, 11], "length"), (Request([4, 5, 6, 7]), None, "length")]
    # The final case uses its own request below because its expected token is model-defined.
    for req, expected, reason in cases[:3]: self.assert_completed(adapter, sched, req, expected, reason)
    context_req = cases[3][0]
    expected, reason = reference(context_req.ids, None, adapter.max_context, sched.is_end, adapter.scripts)
    self.assertEqual(len(expected), 1)
    self.assert_completed(adapter, sched, context_req, expected, reason)

  def test_pending_cancellation_never_attaches(self):
    adapter, sched = self.make(slots=1)
    disconnected = [False]
    req = Request([1, 2, 3], disconnected=lambda:disconnected[0])
    sched.submit(req)
    disconnected[0] = True
    sched.step()
    self.assertTrue(req.done)
    self.assertIsNone(req.error)
    self.assertEqual(req.finish_reason, "stop")
    self.assertEqual(collect(req), [])
    self.assertEqual(adapter.attach_calls, [])
    self.assertEqual(adapter.release_calls, [])
    self.assertFalse(sched.step())

  def test_callback_error_finishes_and_releases_request(self):
    adapter, sched = self.make(slots=1)
    def boom(_): raise RuntimeError("is_end failed")
    sched.is_end = boom
    req = Request([1])
    sched.submit(req)
    sched.step()
    self.assertTrue(req.done)
    self.assertIsInstance(req.error, RuntimeError)
    self.assertNotIn(req, adapter.active)
    self.assertEqual(collect(req), [])
    self.assertTrue(sched.idle)

  def test_duplicate_submit_is_rejected_before_second_attach(self):
    adapter, sched = self.make(slots=1)
    req = Request([1], max_tokens=1)
    sched.submit(req)
    with self.assertRaisesRegex(ValueError, "already been submitted"):
      sched.submit(req)
    run_until(sched, [req])
    self.assertIsNone(req.error)
    self.assertEqual(len(adapter.attach_calls), 1)
    self.assertEqual(collect(req), [req.generated[0]])

  def test_failed_release_is_retried_before_model_work(self):
    class FlakyAdapter(FakeFixedSlotAdapter):
      def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.failures = 1
      def release(self, req, *, keep):
        if self.failures:
          self.failures -= 1
          raise RuntimeError("release failed before unlocking")
        return super().release(req, keep=keep)
    adapter, sched = FlakyAdapter(slots=1), Scheduler(FlakyAdapter(slots=1))
    adapter = sched.adapter
    req = Request([1], max_tokens=1)
    sched.submit(req)
    sched.step()
    self.assertTrue(req.done)
    self.assertIsInstance(req.error, RuntimeError)
    self.assertTrue(req._owned)
    self.assertIn(req, sched.cleaning)
    self.assertFalse(sched.idle)
    self.assertEqual(collect(req), [req.generated[0]])
    sched.step()
    self.assertFalse(req._owned)
    self.assertEqual(sched.cleaning, [])
    self.assertTrue(sched.idle)
    self.assertEqual(adapter.free_slots, [0])
    self.assertEqual(len(adapter.release_calls), 1)

  def test_cancellation_during_chunked_prefill_releases_uncached(self):
    adapter, sched = self.make(slots=1, prefill_chunk=2)
    disconnected = [False]
    req = Request([1, 2, 3, 4, 5], disconnected=lambda:disconnected[0])
    sched.submit(req)
    sched.step()
    self.assertEqual(req.n, 2)
    disconnected[0] = True
    sched.step()
    self.assertTrue(req.done)
    self.assertEqual(collect(req), [])
    self.assertEqual(req.generated, [])
    self.assertEqual(releases_for(adapter, req), [(req, False, 2)])
    self.assertEqual(adapter.cache, {})
    self.assertFalse(sched.step())

  def test_cancellation_during_decode_preserves_only_prior_output(self):
    adapter, sched = self.make(slots=1, prefill_chunk=4)
    disconnected = [False]
    req = Request([1], disconnected=lambda:disconnected[0], max_tokens=5)
    sched.submit(req)
    sched.step()
    before = list(req.generated)
    self.assertTrue(before)
    disconnected[0] = True
    sched.step()
    self.assertTrue(req.done)
    self.assertEqual(req.generated, before)
    self.assertEqual(collect(req), before)
    self.assertEqual(releases_for(adapter, req), [(req, False, req.n)])
    self.assertEqual(len(adapter.decode_calls), 0)

  def test_attach_prefill_and_decode_errors_finish_exactly_once(self):
    for phase in ["attach", "prefill", "decode"]:
      with self.subTest(phase=phase):
        adapter, sched = self.make(slots=1, prefill_chunk=1)
        req = Request([1, 2], max_tokens=4)
        error = RuntimeError(phase + " failed")
        if phase == "attach": adapter.attach_errors[req] = error
        elif phase == "prefill": adapter.prefill_errors[req] = error
        sched.submit(req)
        if phase == "decode":
          sched.step()
          adapter.decode_errors[req] = error
        sched.step()
        if not req.done: sched.step()
        self.assertTrue(req.done)
        self.assertIs(req.error, error)
        self.assertTrue(req.out.qsize() >= 1)
        collect(req)
        self.assertTrue(req.out.empty())
        if phase == "attach": self.assertEqual(adapter.release_calls, [])
        else: self.assertEqual(releases_for(adapter, req), [(req, False, req.n)])
        sched.step()
        self.assertTrue(req.out.empty())

  def test_bad_commit_frontier_and_decode_result_count_are_request_errors(self):
    adapter, sched = self.make(slots=1)
    req = Request([1, 2, 3])
    adapter.bad_prefill_n = req
    sched.submit(req)
    sched.step()
    self.assertTrue(req.done)
    self.assertIsInstance(req.error, RuntimeError)
    self.assertEqual(collect(req), [])
    self.assertEqual(releases_for(adapter, req), [(req, False, req.n)])

    adapter2, sched2 = self.make(slots=1)
    req2 = Request([1])
    sched2.submit(req2)
    sched2.step()
    adapter2.short_decode_result = True
    sched2.step()
    self.assertTrue(req2.done)
    self.assertIsInstance(req2.error, RuntimeError)
    collect(req2)
    self.assertEqual(releases_for(adapter2, req2), [(req2, False, req2.n)])

  def test_successful_attach_with_none_state_still_releases_lease(self):
    adapter, sched = self.make(slots=1)
    adapter.attach_without_state = True
    req = Request([1, 2])
    sched.submit(req)
    sched.step()
    self.assertTrue(req.done)
    self.assertIsInstance(req.error, RuntimeError)
    self.assertEqual(collect(req), [])
    self.assertEqual(releases_for(adapter, req), [(req, False, 0)])
    self.assertEqual(adapter.active, {})
    self.assertEqual(adapter.free_slots, [0])
    self.assertFalse(sched.step())

  def test_decode_frontier_must_match_nonempty_token_bundle(self):
    for mode in ["unchanged", "forward", "empty"]:
      with self.subTest(mode=mode):
        adapter, sched = self.make(slots=1, prefill_chunk=4)
        req = Request([1], max_tokens=5)
        sched.submit(req)
        sched.step()
        before, old_n = list(req.generated), req.n
        self.assertEqual(len(before), 1)
        if mode == "empty": adapter.decode_bundles[req] = []
        else: adapter.decode_n_adjust = -1 if mode == "unchanged" else 1
        sched.step()
        self.assertTrue(req.done)
        self.assertIsInstance(req.error, RuntimeError)
        self.assertEqual(req.generated, before, "malformed decode emitted a token")
        self.assertEqual(req.n, old_n, "malformed decode moved the scheduler frontier")
        self.assertEqual(collect(req), before)
        self.assertEqual(releases_for(adapter, req), [(req, False, old_n)])
        self.assertEqual(len(adapter.decode_calls), 1)
        self.assertFalse(sched.step())

  def test_run_until_idle_checks_budget_boundaries(self):
    adapter, sched = self.make(slots=1, prefill_chunk=4)
    run_until_idle(sched, max_steps=0)  # An already-idle scheduler needs no steps.
    req = Request([1], max_tokens=1)
    sched.submit(req)
    run_until_idle(sched, max_steps=1)  # The completion caused by the final allowed step counts.
    self.assertTrue(req.done)
    self.assertTrue(sched.idle)
    expected, _ = reference(req.ids, req.max_tokens, adapter.max_context, sched.is_end, adapter.scripts)
    self.assertEqual(collect(req), expected)

  def test_speculative_bundles_truncate_without_stopping_batch_peer(self):
    scripts = {(1,):[10, 11], (2,):[20, 21, 22], (3,):[30, 31, 32, 999]}
    adapter = FakeFixedSlotAdapter(slots=3, cache_entries=0, scripts=scripts)
    sched = Scheduler(adapter, prefill_chunk=4, is_end=lambda t:t == 999)
    eos, limited, peer = Request([1]), Request([2], max_tokens=2), Request([3], max_tokens=4)
    eos.generated, limited.generated, peer.generated = [10], [20], [30]
    # Exact committed snapshots admit all three resumed requests directly to decode.
    for req in [eos, limited, peer]: adapter.cache[tuple(req.ids)] = tuple(req.ids)
    for req in [eos, limited, peer]: sched.submit(req)
    sched.step()
    self.assertEqual(adapter.decode_calls, [])
    self.assertTrue(all(req in sched.decoding for req in [eos, limited, peer]))

    adapter.decode_bundles[eos] = [11, 999, 13]  # EOS and everything after it are not emitted.
    adapter.decode_bundles[limited] = [21, 22, 23]  # The explicit limit truncates this bundle.
    adapter.decode_bundles[peer] = [31, 32]  # A valid multi-token advance: n = old_n + 2.
    sched.step()
    self.assertEqual(adapter.decode_calls[-1], (eos, limited, peer))
    self.assertTrue(eos.done)
    self.assertEqual(eos.finish_reason, "stop")
    self.assertEqual(eos.generated, [10, 11])
    self.assertEqual(collect(eos), [11])
    self.assertTrue(limited.done)
    self.assertEqual(limited.finish_reason, "length")
    self.assertEqual(limited.generated, [20, 21])
    self.assertEqual(collect(limited), [21])
    self.assertFalse(peer.done)
    self.assertEqual(peer.generated, [30, 31, 32])
    self.assertEqual(peer.n, 3)
    self.assertEqual(set(adapter.active), {peer})

    run_until(sched, [peer])
    self.assertEqual(peer.finish_reason, "stop")
    self.assertEqual(peer.generated, [30, 31, 32])
    self.assertEqual(collect(peer), [31, 32])
    for req in [eos, limited, peer]:
      self.assertIsNone(req.error)
      self.assertEqual(releases_for(adapter, req), [(req, True, req.n)])

  def test_threaded_submission_has_no_lost_or_duplicated_requests(self):
    adapter, sched = self.make(slots=2, prefill_chunk=4)
    reqs = [Request([i + 1, i + 2], max_tokens=2) for i in range(32)]
    barrier = threading.Barrier(9)
    errors:list[BaseException] = []
    def submit_all(rows):
      try:
        barrier.wait()
        for req in rows: sched.submit(req)
      except BaseException as e: errors.append(e)
    threads = [threading.Thread(target=submit_all, args=(reqs[i::8],)) for i in range(8)]
    for thread in threads: thread.start()
    barrier.wait()
    for thread in threads: thread.join()
    self.assertEqual(errors, [])
    run_until(sched, reqs)
    self.assertEqual(len({id(req) for req in reqs}), 32)
    for req in reqs:
      expected, _ = reference(req.ids, req.max_tokens, adapter.max_context, sched.is_end, adapter.scripts)
      self.assertEqual(collect(req), expected)
      self.assertEqual(len(releases_for(adapter, req)), 1)
    self.assertLessEqual(adapter.max_active, 2)

class SchedulerResumeTest(unittest.TestCase):
  def test_offloaded_restore_and_recompute_do_not_duplicate_output(self):
    for recurrent in [False, True]:
      for restore in [True, False]:
        with self.subTest(recurrent=recurrent, restore=restore):
          adapter = FakeFixedSlotAdapter(slots=1, cache_entries=1 if restore else 0, recurrent=recurrent)
          sched = Scheduler(adapter, prefill_chunk=2, is_end=lambda t:t == 999)
          original = Request([2, 3, 4], max_tokens=2)
          sched.submit(original)
          run_until(sched, [original])
          old_out = collect(original)
          self.assertEqual(len(old_out), 2)

          resumed = Request(original.ids, max_tokens=3)
          resumed.generated = list(original.generated)
          sched.submit(resumed)
          run_until(sched, [resumed])
          new_out = collect(resumed)
          expected, reason = reference(resumed.ids, 3, adapter.max_context, sched.is_end, adapter.scripts, initial=old_out)
          self.assertEqual(reason, "length")
          self.assertEqual(resumed.generated, expected)
          self.assertEqual(new_out, expected[len(old_out):])
          self.assertEqual(len(new_out), 1)
          replay_calls = [row for row in adapter.prefill_calls if row[0] is resumed]
          if restore:
            self.assertEqual(replay_calls, [])
            self.assertEqual(adapter.restores[-1], (resumed, 4))
          else:
            self.assertEqual([(start, end, replay) for _, start, end, replay in replay_calls], [(0, 2, True), (2, 4, True)])
          self.assertEqual(releases_for(adapter, resumed)[0][1], True)

  def test_resumed_requests_already_at_limits_finish_without_attach(self):
    for mode in ["max_tokens", "context"]:
      with self.subTest(mode=mode):
        adapter = FakeFixedSlotAdapter(slots=1, max_context=4 if mode == "context" else 16)
        sched = Scheduler(adapter, is_end=lambda t:t == 999)
        req = Request([1, 2, 3] if mode == "context" else [1, 2], max_tokens=5 if mode == "context" else 2)
        req.generated = [10] if mode == "context" else [10, 11]
        before = list(req.generated)
        sched.submit(req)
        self.assertTrue(req.done)
        self.assertEqual(req.finish_reason, "length")
        self.assertIsNone(req.error)
        self.assertEqual(req.generated, before)
        self.assertEqual(collect(req), [])
        self.assertEqual(adapter.attach_calls, [])
        self.assertEqual(adapter.decode_calls, [])
        self.assertEqual(adapter.release_calls, [])
        self.assertFalse(sched.step())

class SchedulerRandomizedOwnershipTest(unittest.TestCase):
  def test_randomized_batches_cancellation_and_ownership(self):
    rng = random.Random(7321)
    adapter = FakeFixedSlotAdapter(slots=3, max_context=48, cache_entries=4)
    sched = Scheduler(adapter, prefill_chunk=3, is_end=lambda t:t == 999)
    flags = [[False] for _ in range(24)]
    reqs = [Request([rng.randrange(1, 20) for _ in range(rng.randrange(1, 7))],
                    disconnected=(lambda flag=flags[i]:flag[0]), max_tokens=rng.randrange(1, 8)) for i in range(24)]
    unsubmitted = list(reqs)
    cancelled:set[Request] = set()
    for step in range(3000):
      while unsubmitted and (step == 0 or (len(sched.pending) + len(sched.filling) + len(sched.decoding) < 5 and rng.random() < 0.65)):
        sched.submit(unsubmitted.pop(0))
      for i, req in enumerate(reqs):
        if not req.done and not flags[i][0] and rng.random() < 0.025:
          flags[i][0] = True
          cancelled.add(req)
      if not unsubmitted and all(req.done for req in reqs): break
      sched.step()
      listed = list(sched.pending) + list(sched.filling) + list(sched.decoding)
      self.assertEqual(len(listed), len(set(listed)))
      self.assertFalse(any(req.done for req in listed))
      for req in adapter.active: self.assertIn(req, list(sched.filling) + list(sched.decoding))
      self.assertLessEqual(len(adapter.active), 3)
    else: self.fail("randomized scheduler run did not finish")

    self.assertTrue(cancelled)
    self.assertEqual(adapter.max_active, 3)
    for i, req in enumerate(reqs):
      out = collect(req)
      self.assertEqual(out, req.generated)
      self.assertIsNone(req.error)
      expected, _ = reference(req.ids, req.max_tokens, adapter.max_context, sched.is_end, adapter.scripts)
      if req in cancelled:
        self.assertEqual(out, expected[:len(out)])
        self.assertEqual(req.finish_reason, "stop")
      else:
        self.assertEqual(out, expected)
        self.assertEqual(req.finish_reason, "length")
      releases = releases_for(adapter, req)
      if req in adapter.attach_calls:
        self.assertEqual(len(releases), 1)
        self.assertEqual(releases[0][1], req not in cancelled)
      else:
        self.assertEqual(releases, [])
    self.assertEqual(len(adapter.active), 0)
    self.assertEqual(sorted(adapter.free_slots), [0, 1, 2])

if __name__ == "__main__":
  unittest.main()
