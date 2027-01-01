import itertools
from dataclasses import replace

from tinygrad import Tensor
from tinygrad.engine.jit import jit_save, jit_load
from tinygrad.llm.model import Transformer
from tinygrad.llm.runner import LLMRunner
from tinygrad.llm.scheduler import ModelAdapter, Request, Scheduler
from tinygrad.nn.state import get_state_dict, load_state_dict
from test.runtime.test_llm_cache import CONFIG


def test_runner_slot_roundtrip(tmp_path):
  model = Transformer(replace(CONFIG, max_slots=3))
  for weight in get_state_dict(model).values(): weight.assign(Tensor.randn(weight.shape) * 0.2).realize()
  model.warmup()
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
  runner = LLMRunner({int(cs): jit for cs, jit in jits.items() if cs.isdigit()}, refs, model.max_context,
                     max_slots=3, caches=caches, prefill_jits=prefill, rollout_jits=rollout)
  adapter = ModelAdapter(runner)
  sched = Scheduler(adapter)
  reqs = [Request([1,2,3], max_tokens=4), Request([4,5,6], max_tokens=4)]
  for req in reqs: sched.submit(req)
  reference = Transformer(CONFIG)
  load_state_dict(reference, get_state_dict(model), verbose=False)
  expected = [list(itertools.islice(reference.generate(req.ids.copy(), chunk_size=32), 4)) for req in reqs]
  for _ in range(100):
    if all(req.done for req in reqs): break
    sched.step()
  assert [req.generated for req in reqs] == expected
  assert all(req.error is None for req in reqs)
