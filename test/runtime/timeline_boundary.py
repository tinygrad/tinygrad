# the timeline boundary run for test_timeline.py. jumps the timeline counters to just below
# 2^32 (queues drained), then runs pipelined schedules so the counters cross 2^32 while the
# closer's tl[0] lags. the oscillating recurrence makes a stale or early wait read show up in
# the final value; a truncated (u32) wait value can also hang the run forever. the device
# names are passed via sys.argv. exits 0 when every entry matches the cpu reference, 1 else.
import sys
import numpy as np
from tinygrad import Device, Tensor

devices, N = sys.argv[1:], 200
x = Tensor.randn(16, 6).shard(devices, axis=0).realize()
ref = x.to("CPU").numpy().copy()
for d in devices:
  Device[d].synchronize()
  tlm = Device[d].timeline.host.view(fmt='Q')
  tlm[0] = tlm[1] = 2**32 - 2
for i in range(N):
  c = 1.0 if i % 2 else -1.0
  s = (x * 0.5).sum()
  x = ((x + s) * 0.5 + c).realize()
for d in devices: Device[d].synchronize()
got = x.to("CPU").numpy()
r = ref
for i in range(N):
  r = ((r + (r * 0.5).sum()) * 0.5 + (1.0 if i % 2 else -1.0))
bad = int((~np.isclose(got, r, rtol=1e-3, atol=1e-3, equal_nan=True)).sum())
print(f"mismatched: {bad} of {got.size}")
sys.exit(0 if bad == 0 else 1)
