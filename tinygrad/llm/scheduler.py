from __future__ import annotations
import itertools, queue
from dataclasses import dataclass
from typing import Any, Callable, Protocol

@dataclass
class StepResult:
  tokens: list[int]
  n: int  # absolute committed position in req.ids + req.generated after this step

class Request:
  _ids = itertools.count()

  def __init__(self, ids:list[int], disconnected:Callable[[], bool]=lambda:False, max_tokens:int|None=None,
               temperature:float=0.0, log_prefix:str=""):
    if max_tokens is not None and max_tokens < 0: raise ValueError("max_tokens must be nonnegative")
    self.ids = list(ids)  # the scheduler owns this prompt; callers must not mutate it
    self.rid = next(self._ids)
    self.disconnected, self.max_tokens, self.temperature, self.log_prefix = disconnected, max_tokens, temperature, log_prefix
    self.generated: list[int] = []
    self.n = 0
    self.state: Any = None  # opaque adapter-owned execution/cache state
    self.finish_reason = "stop"
    self.cached_tokens = 0
    self.error: Exception|None = None
    self.out: queue.Queue[int|None] = queue.Queue()
    self.done = False
    self._attached = False
    self._owned = False  # set immediately after every successful attach; never inferred from opaque state

  @property
  def history(self) -> list[int]: return self.ids + self.generated
  @property
  def prefill_target(self) -> int:
    # On resume, replay everything except the last emitted token; decode consumes that token next.
    return len(self.ids) if not self.generated else len(self.ids) + len(self.generated) - 1

class ModelAdapter(Protocol):
  max_context: int
  def attach(self, req:Request) -> bool: ...  # False leaves req untouched; True transfers one active lease to req
  def prefill(self, req:Request, end:int, *, replay:bool=False) -> StepResult: ...  # returns n == end
  def decode(self, reqs:list[Request]) -> list[StepResult]: ...  # same order; n advances by len(tokens), which is nonempty
  def release(self, req:Request, *, keep:bool) -> None: ...  # exactly once per attach; finalizes to emitted tokens

class Scheduler:
  """Single-owner request scheduler. The adapter executes; this class never interprets req.state."""
  def __init__(self, adapter:ModelAdapter, prefill_chunk:int=2048, is_end:Callable[[int], bool]|None=None):
    if prefill_chunk <= 0: raise ValueError("prefill_chunk must be positive")
    self.adapter, self.prefill_chunk, self.is_end = adapter, prefill_chunk, is_end or (lambda _: False)
    self.waiting: queue.Queue[Request] = queue.Queue()  # submit() is safe from HTTP threads
    self.pending: list[Request] = []
    self.filling: list[Request] = []
    self.decoding: list[Request] = []

  @property
  def idle(self) -> bool:
    return self.waiting.empty() and not (self.pending or self.filling or self.decoding)

  def submit(self, req:Request) -> None:
    if req.done: return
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
      req._owned = False
      try: self.adapter.release(req, keep=keep)
      except Exception as e:
        if req.error is None: req.error = e
    req.out.put(None)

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
        if not req._attached:
          req.cached_tokens, req._attached = req.n, True
        # A fully restored resumed request can go straight to decode; an initial prompt must produce its first token in prefill.
        (self.decoding if req.n == target else self.filling).append(req)
      admitted = True
    return admitted

  def _emit(self, req:Request, tokens:list[int]) -> None:
    for token in tokens:
      if req.done: return
      if req.disconnected():
        self._finish(req, keep=False)
        return
      if self.is_end(token):
        self._finish(req, keep=True)
        return
      req.generated.append(token)
      req.out.put(token)
      if req.max_tokens is not None and len(req.generated) >= req.max_tokens:
        self._finish(req, keep=True, reason="length")
        return
      if len(req.ids) + len(req.generated) >= self.adapter.max_context:
        self._finish(req, keep=True, reason="length")
        return

  def step(self) -> bool:
    """Admit work, run at most one prefill chunk, then one decode round. Returns whether anything changed."""
    while True:
      try: req = self.waiting.get_nowait()
      except queue.Empty: break
      if not req.done: self.pending.append(req)
    changed = self._cancel_disconnected()
    decode_before = {req.rid for req in self.decoding}  # newly admitted/prefilled requests join decode next step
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
    rows = [r for r in self.decoding if not r.done and r.rid in decode_before]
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

  def run_until_idle(self, max_steps:int=100000) -> None:
    for _ in range(max_steps):
      if self.idle: return
      if not self.step() and not self.idle: raise RuntimeError("scheduler is stalled")
    if not self.idle: raise RuntimeError("scheduler did not become idle")
