import os, re, sys, subprocess, unittest
from tinygrad import Device
from test.helpers import needs_devices

script = os.path.join(os.path.dirname(__file__), "timeline_boundary.py")

class TestTimelineBoundary(unittest.TestCase):
  """the hcq timeline counters are 64-bit, so the stream wait and store values must be too:
  a truncated (u32) wait passes early once the counters cross 2^32, and a truncated store
  leaves the slot's high half stale. the helper jumps the timelines to just below 2^32 and
  runs pipelined schedules across the boundary; a truncated wait can hang the run, so it
  runs in a subprocess with a hard timeout."""

  def _run_boundary(self, *devices):
    if not all(re.search("^(HIP|CUDA|NV)", d) for d in devices):
      self.skipTest(f"unsupported devices: {devices}")
    p = subprocess.Popen([sys.executable, script, *devices], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
      out = p.communicate(timeout=10)[0].decode()
    except subprocess.TimeoutExpired:
      p.kill()
      out = p.communicate()[0].decode()
      self.fail(f"the timeline boundary run hung (a truncated wait value?):\n{out}")
    self.assertEqual(p.returncode, 0, out)

  def test_single_device_timeline(self):
    self._run_boundary(Device.DEFAULT)

  @needs_devices(2)
  def test_two_device_timeline(self):
    self._run_boundary(Device.DEFAULT, f"{Device.DEFAULT}:1")

if __name__ == "__main__":
  unittest.main()
