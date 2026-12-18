#!/usr/bin/env python3
# llm startup without tracing: the first run exports prefill and rollout once and saves them as UIR, with every buffer they use,
# into one safetensors file. later runs only read that file. usage: python extra/llm_safetensors.py qwen3.6:27b
import time, sys, json, itertools
START = time.perf_counter()
from tinygrad import Tensor, Variable, Device
from tinygrad.helpers import getenv, fetch, _ensure_downloads_dir
from tinygrad.nn.state import safe_save, safe_load, safe_load_metadata
from tinygrad.engine.realize import run_linear
from tinygrad.uop.uir import render_uir, parse_uir

CHUNK, CHECK = 32, [9707, 3141, 2718, 1618, 42, 7, 1000, 2000, 3000, 12, 99, 5]

def save(name, fn):
  from tinygrad.llm.cli import models, Transformer
  model, _ = Transformer.from_gguf(fetch(models.get(name, name)), getenv("MAX_CONTEXT", 4096))
  meta = {"expect": json.dumps(list(itertools.islice(model.generate(list(CHECK)), 24)))}  # this also creates the model's state
  toks, last, temp = Tensor.empty(1, CHUNK, dtype="int32").realize(), Tensor.empty(1, 1, dtype="int32").realize(), Tensor([0.0]).realize()
  slots, pos = {toks.uop.base: 0, last.uop.base: 1}, Variable("start_pos", 0, model.max_context-1)
  for prog, inp in (("prefill", toks[:, :Variable("toks", 1, CHUNK)]), ("rollout", last)):
    f, ext = Tensor.export(last.assign(model.forward(inp, temp, pos)))
    f = f.substitute({u.as_extern(i): u.as_extern(slots.setdefault(u, len(slots))) for i,u in enumerate(ext)}, walk=True)  # one numbering for both
    meta[prog] = render_uir(f, color=False)
    Tensor.compile(f)  # warms the compile cache for the loads
  safe_save({f"{i}:{u.device}": Tensor(u) for u,i in slots.items()}, str(fn), metadata=meta)

if __name__ == "__main__":
  fn = _ensure_downloads_dir() / f"{sys.argv[1]}.{Device.DEFAULT}.safetensors"
  if not fn.is_file(): sys.exit(save(sys.argv[1], fn))
  Tensor.realize(*(saved:=[v.to(k.partition(":")[2]) for k,v in safe_load(fn).items()]))
  meta, bufs = safe_load_metadata(fn)[2]["__metadata__"], [v.uop.base for v in saved]
  prefill, rollout = (Tensor.link(Tensor.compile(parse_uir(meta[p])), bufs) for p in ("prefill", "rollout"))
  print(f"ready in {time.perf_counter()-START:.2f} s")
  st, got = time.perf_counter(), []
  for pos in range(0, len(CHECK), CHUNK):
    saved[0].assign((chunk:=CHECK[pos:pos+CHUNK]) + [0]*(CHUNK-len(chunk))).realize()
    run_linear(prefill, {"start_pos": pos, "toks": len(chunk)}, input_uops=bufs)
  for pos in range(len(CHECK), len(CHECK)+len(expect:=json.loads(meta["expect"]))):
    got.append(saved[1].item())
    if len(got) < len(expect): run_linear(rollout, {"start_pos": pos}, input_uops=bufs)
  print(f"{len(got)} tokens in {time.perf_counter()-st:.2f} s, {'MATCH' if got == expect else f'MISMATCH {got}'}")
