from __future__ import annotations
import array
import queue
from dataclasses import dataclass, field
from typing import Any, Callable, cast
from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.device import Buffer, BufferSpec
from tinygrad.helpers import to_tuple

from tinygrad.llm.runner import LLMRunner
from tinygrad.llm.model import Transformer

def _new_decode_tokens(batch_size:int, device:str) -> tuple[memoryview, Tensor]:
  buf = Buffer(device, batch_size * dtypes.int32.itemsize, options=BufferSpec(host=True, cpu_access=True)).ensure_allocated()
  return buf.as_memoryview(allow_zero_copy=True).cast('i'), Tensor(UOp.from_buffer(buf, dtypes.int32).reshape((batch_size, 1)))

@dataclass
class StepResult:
  tokens: list[int]
  n: int  # absolute committed position in req.ids + req.generated after this step

class Request:
  def __init__(self, ids:list[int], disconnected:Callable[[], bool]=lambda:False, max_tokens:int|None=None,
               temperature:float=0.0, log_prefix:str=""):
    if max_tokens is not None and max_tokens < 0: raise ValueError("max_tokens must be nonnegative")
    self.ids = list(ids)  # the scheduler owns this prompt; callers must not mutate it
    self.disconnected, self.max_tokens, self.temperature, self.log_prefix = disconnected, max_tokens, float(temperature), log_prefix
    self.generated: list[int] = []
    self.history = self.ids.copy()
    self.n = 0
    self.state: Any = None  # opaque adapter-owned execution/cache state
    self.finish_reason = "stop"
    self.cached_tokens: int|None = None
    self.error: Exception|None = None
    self.out: queue.Queue[int|None] = queue.Queue()
    self.done = False
    self._owned = False  # set immediately after every successful attach; never inferred from opaque state

  @property
  def prefill_target(self) -> int:
    # On resume, replay everything except the last emitted token; decode consumes that token next.
    return len(self.ids) if not self.generated else len(self.history) - 1

class Scheduler:
  def __init__(self, adapter:ModelAdapter, prefill_chunk:int|None=None, is_end:Callable[[int], bool]|None=None):
    adapter_chunk = adapter.prefill_chunk
    if prefill_chunk is not None and prefill_chunk <= 0: raise ValueError("prefill_chunk must be positive")
    if prefill_chunk is not None and prefill_chunk > adapter_chunk: raise ValueError("prefill_chunk exceeds adapter capacity")
    self.adapter, self.prefill_chunk, self.is_end = adapter, adapter_chunk if prefill_chunk is None else prefill_chunk, is_end or (lambda _: False)
    self.waiting: queue.Queue[Request] = queue.Queue()
    self.pending: list[Request] = []
    self.filling: list[Request] = []
    self.decoding: list[Request] = []
    self.failed: Exception|None = None

  @property
  def idle(self) -> bool:
    return self.failed is None and self.waiting.empty() and not (self.pending or self.filling or self.decoding)

  def submit(self, req:Request) -> None:
    if req.done: return
    req.history = req.ids + req.generated  # resynchronize a caller-prepared resume exactly once
    if not req.ids:
      self._finish(req, keep=False, error=ValueError("prompt must contain at least one token"))
    elif req.max_tokens is not None and len(req.generated) >= req.max_tokens:
      self._finish(req, keep=False, reason="length")
    elif len(req.ids) + len(req.generated) >= self.adapter.max_context:
      self._finish(req, keep=False, reason="length")
    else:
      self.waiting.put(req)

  def _finish(self, req:Request, *, keep:bool, reason:str|None=None, error:Exception|None=None) -> None:
    if req.done: return
    req.done = True
    if reason is not None: req.finish_reason = reason
    if error is not None: req.error = error
    if req._owned:
      try: self.adapter.release(req, keep=keep)
      except Exception as e:
        if req.error is None: req.error = e
        self.failed = e
      else: req._owned = False
    req.out.put(None)
    if self.failed is not None: raise self.failed

  def cancel_all(self) -> None:
    requests = []
    while True:
      try: requests.append(self.waiting.get_nowait())
      except queue.Empty: break
    requests += [*self.pending, *self.filling, *self.decoding]
    self.pending.clear()
    self.filling.clear()
    self.decoding.clear()
    for req in requests:
      try: self._finish(req, keep=False, error=RuntimeError("scheduler stopped"))
      except Exception as e:
        if e is not self.failed: raise

  def _cancel_disconnected(self) -> bool:
    cancelled = False
    for req in [*self.pending, *self.filling, *self.decoding]:
      if not req.done and req.disconnected():
        self._finish(req, keep=False)
        cancelled = True
    return cancelled

  def _admit(self) -> bool:
    admitted = False
    while self.pending:
      req = self.pending[0]
      if req.done:
        self.pending.pop(0)
        continue
      try: attached = self.adapter.attach(req)
      except Exception as e:
        self.pending.pop(0)
        self._finish(req, keep=False, error=e)
        admitted = True
        continue
      if not attached: break
      self.pending.pop(0)
      req._owned = True
      target = req.prefill_target
      if req.state is None or not 0 <= req.n <= target or (not req.generated and req.n == target):
        self._finish(req, keep=False, error=RuntimeError("adapter returned an invalid initial cache frontier"))
      else:
        if req.cached_tokens is None: req.cached_tokens = req.n
        # A fully restored resumed request can go straight to decode; an initial prompt must produce its first token in prefill.
        (self.decoding if req.n == target else self.filling).append(req)
      admitted = True
    return admitted

  def _emit(self, req:Request, tokens:list[int]) -> None:
    try:
      for token in tokens:
        if req.done: return
        if req.disconnected():
          self._finish(req, keep=False)
          return
        if self.is_end(token):
          self._finish(req, keep=True)
          return
        req.generated.append(token)
        req.history.append(token)
        req.out.put(token)
        if req.max_tokens is not None and len(req.generated) >= req.max_tokens:
          self._finish(req, keep=True, reason="length")
          return
        if len(req.ids) + len(req.generated) >= self.adapter.max_context:
          self._finish(req, keep=True, reason="length")
          return
    except Exception as e:
      if e is self.failed: raise
      self._finish(req, keep=False, error=e)

  def step(self) -> bool:
    if self.failed is not None: raise self.failed
    while True:
      try: req = self.waiting.get_nowait()
      except queue.Empty: break
      if not req.done: self.pending.append(req)
    changed = self._cancel_disconnected()
    decode_rows = list(self.decoding)  # newly admitted/prefilled requests join decode next step
    changed |= self._admit()

    self.filling = [r for r in self.filling if not r.done]
    if self.filling:
      req = self.filling.pop(0)  # round-robin partial prefills
      target = req.prefill_target
      end = min(req.n + self.prefill_chunk, target)
      try: result = self.adapter.prefill(req, end, replay=bool(req.generated))
      except Exception as e:
        self._finish(req, keep=False, error=e)
      else:
        if result.n != end:
          self._finish(req, keep=False, error=RuntimeError(f"prefill advanced to {result.n}, expected {end}"))
        else:
          req.n = result.n
          self._emit(req, result.tokens)
          if not req.done:
            if end == target: self.decoding.append(req)
            else: self.filling.append(req)
      changed = True

    changed |= self._cancel_disconnected()
    self.decoding = [r for r in self.decoding if not r.done]
    rows = [r for r in decode_rows if not r.done]
    if rows:
      try: results = self.adapter.decode(rows)
      except Exception as e:
        for req in rows: self._finish(req, keep=False, error=e)
      else:
        if len(results) != len(rows):
          for req in rows: self._finish(req, keep=False, error=RuntimeError("adapter returned the wrong decode result count"))
        else:
          for req, result in zip(rows, results):
            if req.done: continue
            if not result.tokens or result.n != req.n + len(result.tokens):
              self._finish(req, keep=False, error=RuntimeError("decode returned an invalid token/frontier delta"))
              continue
            req.n = result.n
            self._emit(req, result.tokens)
      changed = True

    self.pending = [r for r in self.pending if not r.done]
    self.filling = [r for r in self.filling if not r.done]
    self.decoding = [r for r in self.decoding if not r.done]
    return changed

@dataclass
class SlotState:
  id: int
  owner: Request|None = None
  tokens: list[int] = field(default_factory=list)
  last_used: int = 0

class ModelAdapter:
  def __init__(self, model:LLMRunner, prefill_chunk:int|None=None, host_decode_tokens:bool=True):
    slots = getattr(model, 'max_slots', getattr(getattr(model, 'config', None), 'max_slots', 0))
    assert slots > 0, "fixed-slot execution requires max_slots > 0"
    self._serial_decode = not isinstance(model, Transformer)
    if not self._serial_decode or not isinstance(model, LLMRunner):
      assert not model.recurrent, "fixed-slot execution does not support recurrent blocks"
    self.model = model
    self.max_context = model.max_context
    self.prefill_chunk = (model._buckets[-1] if model._buckets else 1) if prefill_chunk is None else prefill_chunk
    assert self.prefill_chunk > 0, "prefill_chunk must be positive"
    if not self._serial_decode: self.prefill_chunk = min(self.prefill_chunk, self.max_context)
    self.slots = [SlotState(i) for i in range(slots)]
    self._clock = 0
    # Host-mapped decode inputs are an explicit optimized-path assumption; False uses ordinary Tensor inputs.
    self._decode_tokens: dict[int, tuple[memoryview, Tensor]]|None = {} if host_decode_tokens and not self._serial_decode else None
    self._generation_params: tuple[tuple[float, ...], Tensor]|None = None

  def _touch(self, state:SlotState) -> None:
    self._clock += 1
    state.last_used = self._clock

  def _state(self, req:Request) -> SlotState:
    state = req.state
    assert isinstance(state, SlotState), "request has no fixed-slot state"
    assert state.owner is req and self.slots[state.id] is state, "request does not own its cache slot"
    return state

  @staticmethod
  def _prefix_len(tokens:list[int], history:list[int], limit:int) -> int:
    n = 0
    for a, b in zip(tokens, history):
      if n == limit or a != b: break
      n += 1
    return n

  def attach(self, req:Request) -> bool:
    assert not any(s.owner is req for s in self.slots), "request already owns a cache slot"
    idle = [s for s in self.slots if s.owner is None]
    if not idle: return False

    history, limit = req.history, req.prefill_target - (not req.generated)
    matches = [(self._prefix_len(s.tokens, history, min(limit, len(s.tokens))), s) for s in idle]
    longest = max(n for n, _ in matches)
    if longest:
      # If prefixes tie, overwrite the least recently used divergent suffix.
      state, restored = min((s for n, s in matches if n == longest), key=lambda s:(s.last_used, s.id)), longest
    else:
      free = [s for s in idle if not s.tokens]
      state, restored = (min(free, key=lambda s:s.id) if free else min(idle, key=lambda s:(s.last_used, s.id))), 0

    state.owner = req
    state.tokens = history[:restored]
    self._touch(state)
    req.state, req.n = state, restored
    return True

  def prefill(self, req:Request, end:int, *, replay:bool=False) -> StepResult:
    state = self._state(req)
    start, history = req.n, req.history
    assert start == len(state.tokens) and (start == 0 or state.tokens[-1] == history[start-1]), "request cache frontier is inconsistent"
    assert start < end <= req.prefill_target, "invalid prefill range"
    count = end - start
    chunk = self.prefill_chunk
    assert count <= chunk
    tokens = Tensor([history[start:end] + [0] * (chunk - count)], dtype=dtypes.int32)
    if chunk > 1: tokens = tokens[:, :UOp.variable("toks", 1, chunk).bind(count)]
    kwargs = {"prefill": True} if self._serial_decode else {}
    out = self.model(tokens, (start,), Tensor([req.temperature]), cache_slots=(state.id,), **kwargs).realize()
    emitted = not replay and not req.generated and end == req.prefill_target
    result = StepResult([int(out.item())] if emitted else [], end)
    state.tokens.extend(history[start:end])
    self._touch(state)
    return result

  def decode(self, reqs:list[Request]) -> list[StepResult]:
    if not reqs: return []
    states = [self._state(req) for req in reqs]
    assert len({state.id for state in states}) == len(states), "decode requests must own distinct cache slots"
    for req, state in zip(reqs, states):
      assert req.n == len(state.tokens) and req.n == len(req.history) - 1, "decode must consume the last emitted token"
      assert req.n == 0 or state.tokens[-1] == req.history[req.n-1], "request cache frontier is inconsistent"

    if self._serial_decode:
      results = []
      for req, state in zip(reqs, states):
        out = self.model(Tensor([[req.history[-1]]], dtype=dtypes.int32), (req.n,), Tensor([req.temperature]), cache_slots=(state.id,)).realize()
        n = req.n + 1
        state.tokens.append(req.history[-1])
        self._touch(state)
        results.append(StepResult([int(out.item())], n))
      return results
    if self._decode_tokens is not None:
      if (batch_size := len(reqs)) not in self._decode_tokens:
        self._decode_tokens[batch_size] = _new_decode_tokens(batch_size, Device.DEFAULT)
      host, tokens = self._decode_tokens[batch_size]
      # The blocking output readback below completes all readers before the next full-row write.
      host[:] = array.array('i', [req.history[-1] for req in reqs])
    else:
      tokens = Tensor([[req.history[-1]] for req in reqs], dtype=dtypes.int32)
    positions = tuple(req.n for req in reqs)
    temperatures = tuple(req.temperature for req in reqs)
    if self._generation_params is None or self._generation_params[0] != temperatures or self._generation_params[1].device != tokens.device:
      self._generation_params = (temperatures, Tensor(
        [temperatures[0]] if len(temperatures) == 1 else [[t] for t in temperatures], device=tokens.device))
    try:
      out = self.model(tokens, positions, self._generation_params[1], cache_slots=tuple(state.id for state in states)).realize()
      decoded = [int(t) for t in cast(list[int], out.flatten().tolist())]
    except Exception:
      # A later request must not overwrite host tokens while a failed asynchronous submission is still in flight.
      if self._decode_tokens is not None:
        assert isinstance(self.model, Transformer)
        for dev in to_tuple(self.model.token_embd.weight.device): Device[cast(str, dev)].synchronize()
      raise
    assert len(decoded) == len(reqs)
    results = []
    for req, state, token in zip(reqs, states, decoded):
      n = req.n + 1
      state.tokens.append(req.history[-1])
      self._touch(state)
      results.append(StepResult([token], n))
    return results

  def release(self, req:Request, *, keep:bool) -> None:
    state = self._state(req)
    if keep:
      assert state.tokens[:req.n] == req.history[:req.n], "request cache frontier is inconsistent"
      state.tokens = state.tokens[:req.n]
    else:
      state.tokens = []
    state.owner = None
    req.state = None
    self._touch(state)
