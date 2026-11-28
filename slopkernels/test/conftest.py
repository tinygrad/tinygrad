import functools
from unittest.mock import patch
import pytest
from tinygrad import Context
from tinygrad.uop.uir import parse_uir
import slopkernels

_ORIG_GET = slopkernels.get

@functools.cache
def _disk_get(name:str):
  if (p := slopkernels.UIR_DIR / f"{name}.uir").is_file() and name in slopkernels._BUILDERS:
    with Context(SPEC=0): return parse_uir(p.read_text(encoding="utf-8"))
  return _ORIG_GET(name)

@pytest.fixture(autouse=True)
def _cached_uirs(request:pytest.FixtureRequest):
  if request.node.name in ("test_generate_all_and_get_disk_roundtrip", "test_narrow_api_and_purity_boundary"): yield
  else:
    with patch.object(slopkernels, "get", _disk_get): yield
