from functools import partial
from tinygrad.uop import ops

# SLOP kernels manage workgroup synchronization explicitly, including in native code.
KernelInfo = partial(ops.KernelInfo, implicit_barriers=False)
