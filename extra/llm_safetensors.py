#!/usr/bin/env python3
# llm startup without tracing: the first run exports prefill and rollout once and saves them as UIR, with every buffer they use,
# into one safetensors file. later runs only read that file. usage: python extra/llm_safetensors.py qwen3.6:27b
import time
START = time.perf_counter()
import sys, json, itertools
from tinygrad import Tensor, UOp, Device
from tinygrad.helpers import getenv, fetch, _ensure_downloads_dir
from tinygrad.nn.state import safe_save, safe_load, safe_load_metadata
from tinygrad.engine.realize import run_linear
from tinygrad.uop.uir import render_uir, parse_uir

CHUNK, CHECK = 32, [9707, 3141, 2718, 1618, 42, 7, 1000, 2000, 3000, 12, 99, 5]

def save(name, fn):
  from tinygrad.llm.cli import models, Transformer
  model, _ = Transformer.from_gguf(fetch(models.get(name, name)), max_context:=getenv("MAX_CONTEXT", 4096))
  meta = {"expect": json.dumps(list(itertools.islice(model.generate(list(CHECK)), 24)))}  # this also creates the model's state
  toks, last, temp = Tensor.empty(1, CHUNK, dtype="int32").realize(), Tensor.empty(1, 1, dtype="int32").realize(), Tensor([0.0]).realize()
  slots, pos = {toks.uop.base: 0, last.uop.base: 1}, UOp.variable("start_pos", 0, max_context-1).bind(0)
  for prog, inp in (("prefill", toks[:, :UOp.variable("toks", 1, CHUNK).bind(1)]), ("rollout", last)):
    f, ext = Tensor.export(last.assign(model.forward(inp, temp, pos)))
    new = {u.as_extern(i): u.unbound() if u.is_variable else u.as_extern(slots.setdefault(u, len(slots))) for i,u in enumerate(ext)}
    meta[prog] = render_uir(f:=f.substitute(new, walk=True), color=False)  # one buffer numbering for both programs, variables by name
    Tensor.compile(f)  # warms the compile cache for the loads
  safe_save({f"{i}:{u.device}": Tensor(u) for u, i in slots.items()}, str(fn), metadata=meta)

def load(fn):
  meta = safe_load_metadata(t:=Tensor(fn))[2]["__metadata__"]
  Tensor.realize(*(saved:=[v.to(k.partition(":")[2]) for k, v in safe_load(t).items()]))
  bufs = [v.uop.base for v in saved]
  return json.loads(meta["expect"]), bufs, {p: Tensor.link(Tensor.compile(parse_uir(meta[p])), bufs) for p in ("prefill", "rollout")}

def generate(bufs, programs, tokens):
  for pos in range(0, len(tokens), CHUNK):
    Tensor(bufs[0]).assign((chunk:=tokens[pos:pos+CHUNK]) + [0]*(CHUNK-len(chunk))).realize()
    run_linear(programs["prefill"], {"start_pos": pos, "toks": len(chunk)})
  for pos in itertools.count(len(tokens)):
    yield bufs[1].buffer.as_memoryview().cast("i")[0]
    run_linear(programs["rollout"], {"start_pos": pos})

if __name__ == "__main__":
  fn = _ensure_downloads_dir() / f"{sys.argv[1]}.{Device.DEFAULT}.safetensors"
  if not fn.is_file(): save(sys.argv[1], fn)
  else:
    expect, bufs, programs = load(fn)
    print(f"ready in {time.perf_counter()-START:.2f} s")
    st = time.perf_counter()
    got = list(itertools.islice(generate(bufs, programs, list(CHECK)), len(expect)))
    print(f"{len(got)} tokens in {time.perf_counter()-st:.2f} s, {'MATCH' if got == expect else f'MISMATCH {got}'}")
