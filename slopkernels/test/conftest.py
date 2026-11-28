import functools
from unittest.mock import patch

import pytest
from tinygrad import Context, UOp
from tinygrad.uop.uir import parse_uir

import slopkernels

_ORIG_GET = slopkernels.get
_SKIP_CACHE = frozenset(("test_generate_all_and_get_disk_roundtrip", "test_narrow_api_and_purity_boundary"))

@functools.cache
def _cached_disk_get(name:str) -> UOp|None:
  if (p := slopkernels.UIR_DIR / f"{name}.uir").is_file() and name in slopkernels._BUILDERS:
    with Context(SPEC=0): return parse_uir(p.read_text(encoding="utf-8"))
  return _ORIG_GET(name)

@pytest.fixture(autouse=True)
def _use_cached_disk_uirs(request:pytest.FixtureRequest):
  if request.node.name in _SKIP_CACHE:
    yield
    return
  with patch.object(slopkernels, "get", _cached_disk_get):
    yield
