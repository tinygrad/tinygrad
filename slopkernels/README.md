# slopkernels

Optional AMD RDNA3/RDNA4/CDNA static templated UIR kernel generator for `tinygrad.llm` (`SLOP=0` disables custom kernels and falls back to pure `tinygrad`).

## Two-Tier Architecture

- **Tier 1 — Generic op kernels (`slopkernels/src/*.py` -> `tinygrad/llm/kernels/*.uir`)**: static templated `.uir` kernels used by `tinygrad/llm/ops.py` (`SLOP=1` release builds). Generated `.uir` files are gitignored (never committed to git) and must stay under 1.5 MB total:
  - **Development (`slopkernels` importable)** uses `get(name)` to cache rendered UIR across runs until the generator or tinygrad sources change. It restores missing or stale files before parsing them. Set `CACHELEVEL=0` to force regeneration.
  - **Release (only `tinygrad/llm/kernels/*.uir` distributed, no `slopkernels` package)**: when `from slopkernels import get` raises `ImportError`, `tinygrad.llm.ops._load_kernel(name)` loads and parses `tinygrad/llm/kernels/<name>.uir` directly if present (otherwise falls back to pure `tinygrad`).
- **Tier 2 — Model-specific whole-step JITs & kernels (`slopkernels/models/`)**: dev/build-time prefill/decode `TinyJit` builders (`SLOP=2`, verified against stateless pure-`Tensor` specs in `slopkernels/specs/`). Pure-`UOp` kernels shared by 2+ Tier 2 models live in `slopkernels/models/kernels.py` (not in `tinygrad/llm/ops.py`), while single-model kernels stay in `slopkernels/models/<model>/kernels.py` (all enforced pure `UOp` by `test_narrow_api_and_purity_boundary`'s `rglob("kernels.py")`). Both execute directly via `tinygrad.llm.ops.run_uop(...)` and emit **zero** `.uir` files into `tinygrad/llm/kernels/`. For distribution, export the compiled model with `--export FILE` (`jit_save`) and run it anywhere with `--jit FILE` (`jit_load`)—requiring neither `slopkernels` nor any Tier 2 `.uir` files at inference time.

## Rules

- **No dispatch or dynamic stuff in `slopkernels`**: `slopkernels` is strictly an offline/dev `.uir` generator. It exposes **only** `{get, generate_all}` (`tinygrad` may only import `get` in `tinygrad/llm/ops.py` and `slopkernels.models` in `tinygrad/llm/model.py` when `SLOP=2`). Never put dispatch logic, shape routing, runtime helpers, or dynamic UIR generation in `slopkernels/src/`.
- **Keep `tinygrad/llm/ops.py` generic**: only generic capabilities needed by `SLOP=1` or shared across multiple model families belong in `tinygrad/llm/ops.py`; Tier 2 fusions/schedules stay in `slopkernels/models/` (`slopkernels/models/kernels.py` when shared by 2+ Tier 2 models, `slopkernels/models/<model>/kernels.py` when model-specific), composing `slopkernels/src/` UOp primitives directly via `ops.run_uop`.
- **Model JITs & specs (`SLOP=2`)**: dev-only prefill/decode `TinyJit` builders live in `slopkernels/models/` (verified against stateless pure-`Tensor` specs in `slopkernels/specs/`), without importing `tinygrad.llm.model`.
- **No runtime UIR editing**: every kernel is a static templated `.uir` file in `tinygrad/llm/kernels/<name>.uir`. Callers may **only** call `.specialize(**template_params)` on its `addrspace=TEMPLATE` parameters—never rewrite, patch, or edit UIR at runtime.
- **Pure UOp builders only**: `slopkernels/__init__.py`, `slopkernels/src/*.py`, and Tier 2 `slopkernels/models/**/kernels.py` must stay pure `UOp` builders (no `Tensor`, `Buffer`, `Device`, `getenv`, `nn`, or runtime dispatch modules).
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
