"""Profile emulated X86 lifts and their instruction/program/compiler cache reuse.

Example: DEV=MOCK+CPU:X86 PYTHONPATH=. python test/device/cpu/profile_emu.py test.test_tiny.TestTiny.test_hgemm
Set CPROFILE=1 to also print the 40 largest cumulative Python costs.
"""
import cProfile, collections, os, pstats, sys, time, unittest
import tinygrad.codegen
from tinygrad.codegen import to_program_key, to_program_cache
from tinygrad.runtime.support.compiler_cpu import ClangCompiler
from test.device.cpu import emu

stats = collections.Counter()
program_calls, program_misses = collections.Counter(), collections.Counter()
original_to_program = tinygrad.codegen.to_program

def counted_to_program(ast, renderer):
  stats["to_program_calls"] += 1
  key = to_program_key(ast, renderer)
  name = getattr(ast.arg, "name", type(ast.arg).__name__)
  program_calls[name] += 1
  if key in to_program_cache: stats["to_program_hits"] += 1
  else:
    stats["to_program_misses"] += 1
    program_misses[name] += 1
  return original_to_program(ast, renderer)
tinygrad.codegen.to_program = emu.to_program = counted_to_program

original_compile_cached = ClangCompiler.compile_cached
original_compile = ClangCompiler.compile

def counted_compile_cached(self, src):
  before = stats["compiler_processes"]
  ret = original_compile_cached(self, src)
  stats["compiler_cache_calls"] += 1
  stats["compiler_disk_hits" if stats["compiler_processes"] == before else "compiler_disk_misses"] += 1
  return ret

def counted_compile(self, src):
  stats["compiler_processes"] += 1
  return original_compile(self, src)
ClangCompiler.compile_cached = counted_compile_cached
ClangCompiler.compile = counted_compile

original_machine_init = emu.X86Machine.__init__
def counted_machine_init(self, code, base=0):
  stats["machine_lifts"] += 1
  ret = original_machine_init(self, code, base)
  stats["machine_instructions"] += len(self.calls)
  return ret
emu.X86Machine.__init__ = counted_machine_init

cache_before = emu.cache_stats.copy()
targets = sys.argv[1:] or ["test.test_tiny.TestTiny.test_hgemm"]
suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(target) for target in targets)
profiler = cProfile.Profile() if os.getenv("CPROFILE") else None
start = time.perf_counter()
if profiler: profiler.enable()
result = unittest.TextTestRunner(verbosity=2).run(suite)
if profiler: profiler.disable()
print(f"WALL {time.perf_counter()-start:.3f}s")
print("STATS", dict(stats))
print("EMULATOR_CACHE", dict(emu.cache_stats-cache_before))
print("CACHE_SIZES", {"instruction":len(emu.instruction_cache), "method":len(emu.method_cache), "program":len(to_program_cache)})
print("TO_PROGRAM_TOTAL", program_calls.most_common(25))
print("TO_PROGRAM_MISSES", program_misses.most_common(25))
if profiler: pstats.Stats(profiler).strip_dirs().sort_stats("cumtime").print_stats(40)
raise SystemExit(not result.wasSuccessful())
