# slopkernels

Optional AMD RDNA3/RDNA4/CDNA static templated UIR kernel generator for `tinygrad.llm` (`SLOP=0` disables custom kernels and falls back to pure `tinygrad`).

## How It Works (Dev vs Release)

Generated generic `.uir` files live in `tinygrad/llm/kernels/` (gitignored, never committed to git); model-specific `_MODEL_BUILDERS` kernels live in diskcache only and are never written to `tinygrad/llm/kernels/`:

- **Development (`slopkernels` importable)** uses `get(name)` to cache rendered UIR across runs until the generator or tinygrad sources change. It restores missing or stale files before parsing them. Set `CACHELEVEL=0` to force regeneration. Model-level JIT builders in `slopkernels/models/` (paired with pure-Tensor reference specs in `slopkernels/specs/`) can be invoked via `tinygrad.llm.cli --slop`, caching compiled JIT graphs in `diskcache` as lightweight UIR referencing existing weight buffers.
- **Release (only `tinygrad/llm/kernels/*.uir` distributed, no `slopkernels` package)**: when `from slopkernels import get` raises `ImportError`, `tinygrad.llm.ops._load_kernel(name)` loads and parses `tinygrad/llm/kernels/<name>.uir` directly if present (otherwise falls back to pure `tinygrad`), and `--slop` raises a clear `RuntimeError`.

Because release builds ship **only** the static generic `.uir` files—without `slopkernels`—everything required at runtime by the default `tinygrad.llm` path must live inside those `.uir` templates or in `tinygrad/llm/ops.py`.

## Rules

- **Strict kernel-builder purity**: `slopkernels/__init__.py` and `slopkernels/src/*.py` must stay pure `UOp` builders (no `Tensor`, `Buffer`, `Device`, `getenv`, `nn`, or runtime dispatch modules). The top-level `slopkernels` package exposes **only** `{get, generate_all}`, and `tinygrad` may only import `slopkernels` in `tinygrad/llm/ops.py` (`get`) and `tinygrad/llm/cli.py` (optional `--slop` dispatch to `slopkernels.models`).
- **No runtime UIR editing**: every kernel is a static templated UIR. Callers may **only** call `.specialize(**template_params)` on its `addrspace=TEMPLATE` parameters—never rewrite, patch, or edit UIR at runtime.
- **Dev-only model builders & specs**: `slopkernels/models/` (pre-built `prefill`/`decode` `TinyJit` builders for `tinygrad.llm.runner.JitLLM`) and `slopkernels/specs/` (stateless pure-`Tensor` reference specs) are dev/source-only and never shipped in wheels.
- **Compact & gitignored UIR**: `tinygrad/llm/kernels/` is gitignored and `.uir` files are never tracked in git (enforced by `test_narrow_api_and_purity_boundary`). Total generated UIR size must stay under 1.5 MB.
- **Under 2 minutes in CI**: all `slopkernels` CI jobs—including both Mock AMD test suites (`gfx1100`, `gfx1201`) and both real-GPU benchmark suites (`7900xtx`, `9060xt`)—must stay under 2 minutes total wall-clock time. Split unit tests into independent methods for `pytest -n` parallelism and keep MockGPU test shapes minimal while preserving full branch coverage.

## API

```python
import slopkernels

k = slopkernels.get("rdna4_gemm_f16")       # loads the parsed templated UOp, regenerating UIR as needed
uirs = slopkernels.generate_all()           # regenerates all static templated .uir files in tinygrad/llm/kernels/
```

## CLI & Tests

```bash
DEV=NULL python3 -m slopkernels
DEV="MOCKKFD+AMD::gfx1201" PARALLEL=0 python3 -m pytest slopkernels/test/ -n12
DEV=AMD python3 -m slopkernels.bench -q --json /tmp/base.json
DEV=AMD python3 -m slopkernels.bench -q --compare /tmp/base.json
```
