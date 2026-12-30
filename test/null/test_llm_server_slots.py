from __future__ import annotations
import http.client
import itertools
import json
import queue
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import Mock

from tinygrad import Context, Tensor
from tinygrad.llm.model import Transformer, TransformerConfig
from tinygrad.llm.serve import LLMServer, Request
from tinygrad.llm.scheduler import StepResult
from tinygrad.nn.state import get_state_dict, load_state_dict

CONFIG = TransformerConfig(num_blocks=1, dim=8, hidden_dim=16, n_heads=2, n_kv_heads=1, norm_eps=1e-5,
  vocab_size=32, head_dim=4, rope_theta=10000, rope_dim=4, v_head_dim=4, max_context=48, max_slots=2)


def prompt_text(ids:list[int]) -> str: return " ".join(map(str, ids))
def token_text(ids:list[int]) -> str: return "".join(f"<{token}>" for token in ids)


class TestLLMServerSlots(unittest.TestCase):
  def setUp(self):
    # ContextVar is process-wide, so this also selects PYTHON in the HTTP and scheduler threads.
    self.enterContext(Context(DEV="PYTHON"))

  def make_model(self, slots:int=2) -> Transformer:
    Tensor.manual_seed(1234)
    model = Transformer(replace(CONFIG, max_slots=slots))
    for weight in get_state_dict(model).values(): weight.assign(Tensor.randn(weight.shape) * 0.2).realize()
    return model

  def reference(self, model:Transformer, ids:list[int], count:int) -> list[int]:
    reference = Transformer(replace(CONFIG, max_slots=0))
    load_state_dict(reference, get_state_dict(model), verbose=False)
    return list(itertools.islice(reference.generate(ids.copy(), chunk_size=3), count))

  def start_server(self, model:Transformer) -> tuple[LLMServer, threading.Thread]:
    tok = Mock()
    tok.encode.side_effect = lambda text: [int(token) for token in text.split()]
    tok.stream_decoder.return_value = lambda token=None: "" if token is None else f"<{token}>"
    tok._special_tokens = {}
    tok.is_end.side_effect = lambda token: token == 999  # outside vocab_size: requests end only at an explicit limit
    template = Mock()
    template.render.side_effect = lambda messages, **kwargs: messages[-1]["content"]

    server = LLMServer(("127.0.0.1", 0), model, "test-model", tok, template)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    def cleanup():
      if thread.is_alive(): server.shutdown()
      thread.join(10)
      server.server_close()
      if thread.is_alive(): raise AssertionError("LLM server did not shut down")
    self.addCleanup(cleanup)
    thread.start()
    return server, thread

  def chat(self, server:LLMServer, ids:list[int], max_tokens:int|None=None) -> dict:
    body = {"model":"test-model", "messages":[{"role":"user", "content":prompt_text(ids)}], "temperature":0.0}
    if max_tokens is not None: body["max_tokens"] = max_tokens
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
    try:
      conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type":"application/json", "Connection":"close"})
      response = conn.getresponse()
      raw = response.read()
      self.assertEqual(response.status, 200, raw.decode())
      return json.loads(raw)
    finally:
      conn.close()

  def assert_tokens(self, response:dict, expected:list[int]):
    choice = response["choices"][0]
    self.assertEqual(choice["message"]["content"], token_text(expected))
    self.assertEqual(choice["finish_reason"], "length")
    self.assertEqual(response["usage"]["completion_tokens"], len(expected))

  def test_concurrent_requests_are_batched_without_cross_talk(self):
    prompts = [[1,2,3,4,5], [20,21,22]]
    counts = [8,7]
    model = self.make_model()
    expected = [self.reference(model, ids, count) for ids,count in zip(prompts, counts)]
    server, _ = self.start_server(model)
    self.assertIsNotNone(server.scheduler)

    # Hold the first decode until both HTTP handlers have submitted. This makes the test exercise a real two-row batch,
    # rather than merely passing if two independent requests happen to be processed one after another.
    both_submitted = threading.Event()
    submit_lock = threading.Lock()
    submitted = 0
    original_submit = server.submit
    def submit(req):
      nonlocal submitted
      original_submit(req)
      with submit_lock:
        submitted += 1
        if submitted == 2: both_submitted.set()
    server.submit = submit

    batch_sizes = []
    original_decode = server.scheduler.adapter.decode
    def decode(reqs):
      if not both_submitted.wait(10): raise RuntimeError("second HTTP request was not submitted")
      batch_sizes.append(len(reqs))
      return original_decode(reqs)
    server.scheduler.adapter.decode = decode

    with ThreadPoolExecutor(max_workers=2) as pool:
      futures = [pool.submit(self.chat, server, ids, count) for ids,count in zip(prompts, counts)]
      responses = [future.result(timeout=40) for future in futures]

    for response, ids, wanted in zip(responses, prompts, expected):
      self.assert_tokens(response, wanted)
      self.assertEqual(response["usage"]["prompt_tokens"], len(ids))
    self.assertIn(2, batch_sizes, "requests never shared a decode batch")
    self.assertNotEqual(responses[0]["id"], responses[1]["id"])

  def test_usage_reports_cold_and_reused_prefixes_after_first_attach(self):
    server, _ = self.start_server(self.make_model())
    submitted = []
    original_submit = server.submit
    def submit(req):
      submitted.append(req)
      original_submit(req)
    server.submit = submit

    prompt = [1,2,3,4,5]
    cold = self.chat(server, prompt, 2)
    self.assertEqual(cold["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
    # Zero is a real result recorded by the first successful attach, not a missing value hidden by response formatting.
    self.assertIsNotNone(submitted[-1].cached_tokens)
    self.assertEqual(submitted[-1].cached_tokens, 0)

    repeated = self.chat(server, prompt, 2)
    cached = repeated["usage"]["prompt_tokens_details"]["cached_tokens"]
    self.assertEqual(cached, len(prompt) - 1)
    self.assertEqual(submitted[-1].cached_tokens, cached)

    different = self.chat(server, [20,21,22], 2)
    self.assertEqual(different["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
    self.assertEqual(submitted[-1].cached_tokens, 0)

  def test_natural_context_exhaustion_returns_length(self):
    model = self.make_model()
    prompt = [1 + i % 30 for i in range(40)]
    expected = self.reference(model, prompt, CONFIG.max_context - len(prompt))
    server, _ = self.start_server(model)
    response = self.chat(server, prompt)
    self.assert_tokens(response, expected)
    self.assertEqual(response["usage"]["prompt_tokens"], len(prompt))

  def test_zero_max_tokens_matches_in_both_modes(self):
    for slots in (0, 2):
      with self.subTest(slots=slots):
        server, _ = self.start_server(self.make_model(slots))
        response = self.chat(server, [1,2,3], 0)
        choice = response["choices"][0]
        self.assertIsNone(choice["message"]["content"])
        self.assertEqual(choice["finish_reason"], "length")
        self.assertEqual(response["usage"]["completion_tokens"], 0)
        self.assertEqual(response["usage"]["prompt_tokens"], 3)
        self.assertEqual(response["usage"]["total_tokens"], 3)
        self.assertEqual(response["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
  def test_legacy_model_remains_serial_without_slots(self):
    model = self.make_model(0)
    server, _ = self.start_server(model)
    self.assertIsNone(server.scheduler)

    original_submit = server.submit
    both_submitted = threading.Event()
    submit_lock = threading.Lock()
    submitted = 0
    def submit(req):
      nonlocal submitted
      original_submit(req)
      with submit_lock:
        submitted += 1
        if submitted == 2: both_submitted.set()
    server.submit = submit

    original_generate = model.generate
    first_started, release_first = threading.Event(), threading.Event()
    self.addCleanup(release_first.set)
    generate_lock = threading.Lock()
    active = max_active = 0
    def generate(ids, **kwargs):
      nonlocal active, max_active
      with generate_lock:
        active += 1
        max_active = max(max_active, active)
      first = not first_started.is_set()
      if first: first_started.set()
      try:
        if first and not release_first.wait(10): raise RuntimeError("timed out waiting to release legacy generation")
        yield from original_generate(ids, **kwargs)
      finally:
        with generate_lock: active -= 1
    model.generate = generate

    with ThreadPoolExecutor(max_workers=2) as pool:
      futures = [pool.submit(self.chat, server, ids, 2) for ids in ([1,2,3], [20,21,22])]
      self.assertTrue(first_started.wait(10), "legacy generation did not start")
      self.assertTrue(both_submitted.wait(10), "second legacy request was not queued")
      self.assertEqual(max_active, 1)
      release_first.set()
      responses = [future.result(timeout=40) for future in futures]
    self.assertEqual(max_active, 1, "legacy model executed concurrent generations")
    for response in responses: self.assertEqual(response["choices"][0]["finish_reason"], "length")

  def test_shutdown_terminates_pending_and_active_requests_exactly_once(self):
    server, server_thread = self.start_server(self.make_model())
    scheduler = server.scheduler
    self.assertIsNotNone(scheduler)

    all_submitted, two_active, release_decode = threading.Event(), threading.Event(), threading.Event()
    self.addCleanup(release_decode.set)
    def decode(reqs):
      if not all_submitted.wait(10): raise RuntimeError("requests were not submitted")
      if len(reqs) == 2 and not two_active.is_set():
        two_active.set()
        if not release_decode.wait(10): raise RuntimeError("timed out waiting for scheduled shutdown")
      results = []
      for req in reqs:
        # Match ModelAdapter.decode's state update without doing unrelated model/JIT work during the shutdown assertion.
        req.state.tokens.append(req.history[-1])
        scheduler.adapter._touch(req.state)
        results.append(StepResult([0], req.n + 1))
      return results
    scheduler.adapter.decode = decode

    requests = [Request(ids, max_tokens=100) for ids in ([1,2,3], [10,11,12], [20,21,22])]
    for req in requests: server.submit(req)
    all_submitted.set()
    self.assertTrue(two_active.wait(10), "two requests did not become active")
    self.assertEqual(len(scheduler.decoding), 2)
    self.assertEqual(len(scheduler.pending), 1, "third request should still be waiting for a slot")

    shutdown_thread = threading.Thread(target=server.shutdown, daemon=True)
    shutdown_thread.start()
    deadline = time.monotonic() + 10
    while not server._stopping and time.monotonic() < deadline: time.sleep(0.001)
    self.assertTrue(server._stopping, "shutdown did not begin before decode was released")
    release_decode.set()
    server_thread.join(10)
    shutdown_thread.join(10)
    self.assertFalse(server_thread.is_alive(), "scheduled server did not stop")
    self.assertFalse(shutdown_thread.is_alive(), "server shutdown did not finish")

    for req in requests:
      self.assertTrue(req.done)
      self.assertIsInstance(req.error, RuntimeError)
      self.assertEqual(str(req.error), "scheduler stopped")
      items = []
      while True:
        try: items.append(req.out.get_nowait())
        except queue.Empty: break
      self.assertEqual(items.count(None), 1, "each pending/active request must receive exactly one terminator")
      self.assertIsNone(items[-1], "no output may follow the terminator")

  def test_late_submit_after_shutdown_terminates_in_both_modes(self):
    for slots in (0, 2):
      with self.subTest(slots=slots):
        server, server_thread = self.start_server(self.make_model(slots))
        server.shutdown()
        server_thread.join(10)
        self.assertFalse(server_thread.is_alive())
        req = Request([1,2,3])
        server.submit(req)
        self.assertTrue(req.done)
        self.assertIsInstance(req.error, RuntimeError)
        self.assertEqual(str(req.error), "server stopped")
        self.assertIsNone(req.out.get_nowait())
        with self.assertRaises(queue.Empty): req.out.get_nowait()

if __name__ == "__main__": unittest.main()
