import itertools
from dataclasses import replace

import pytest

from tinygrad import Tensor
from tinygrad.engine.jit import jit_save, jit_load, _TinyJit
from tinygrad.llm.model import Transformer
from tinygrad.llm.runner import LLMRunner
from tinygrad.llm.scheduler import ModelAdapter, Request, Scheduler
from tinygrad.nn.state import get_state_dict, load_state_dict
from test.runtime.test_llm_cache import CONFIG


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
