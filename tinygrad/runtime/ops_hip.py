from typing import Any
from types import SimpleNamespace
from tinygrad.helpers import DEV, getenv
from tinygrad.dtype import dtypes
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo
from tinygrad.device import Compiled
from tinygrad.renderer.cstyle import HIPRenderer
from tinygrad.runtime.autogen import hip
from tinygrad.codegen.hcq2 import ccall
from tinygrad.runtime.support.c import init_c_var
from tinygrad.runtime.ops_cuda import cuda, cuda_submit_with_pm, CUDADevice, check, pm_cuda
if getenv("IOCTL"): import extra.hip_gpu_driver.hip_ioctl  # noqa: F401 # pylint: disable=unused-import

HIPIFY = dict(CUdevice=hip.hipDevice_t, CUcontext=hip.hipCtx_t, CUstream=hip.hipStream_t, CUdeviceptr=hip.hipDeviceptr_t, CUmodule=hip.hipModule_t,
  CUfunction=hip.hipFunction_t, cuInit=hip.hipInit, cuDeviceGet=hip.hipDeviceGet, cuDeviceGetCount=hip.hipGetDeviceCount,
  cuCtxCreate_v2=hip.hipCtxCreate, cuCtxSetCurrent=hip.hipCtxSetCurrent, cuCtxSynchronize=hip.hipDeviceSynchronize, cuMemAlloc_v2=hip.hipMalloc,
  cuStreamCreate=hip.hipStreamCreateWithFlags, cuMemHostGetDevicePointer_v2=hip.hipHostGetDevicePointer, cuMemFree_v2=hip.hipFree,
  cuMemHostAlloc=lambda p, sz, _: hip.hipHostMalloc(p, sz, hip.hipHostMallocCoherent), cuMemFreeHost=hip.hipHostFree,
  cuMemHostRegister_v2=hip.hipHostRegister, cuMemHostUnregister=hip.hipHostUnregister, cuModuleLoadData=hip.hipModuleLoadData,
  cuModuleGetFunction=hip.hipModuleGetFunction, cuLaunchKernel=hip.hipModuleLaunchKernel, cuMemcpyAsync=hip.hipMemcpyAsync,
  cuLaunchHostFunc=hip.hipLaunchHostFunc)
if DEV.target("HIP").interface == "MOCK": import test.mockgpu.hip.hip  # noqa: F401  # pylint: disable=unused-import

def hipify(cufn:Any, *cuargs:UOp):
  args = list(cuargs)
  # a function outside HIPIFY is already a HIP autogen function (pm_hip emits them directly)
  if (fn:=HIPIFY.get(cufn.__name__)) is None: return ccall(cufn, *args)
  if fn is hip.hipMemcpyAsync: args.insert(3, UOp.const(hip.hipMemcpyDefault, dtypes.int))
  return ccall(fn, *args)

# hipStreamWaitValue uses unsigned comparison unlike its CUDA counterpart, which can cause issues when
# the timeline values do wraparound.
pm_hip = PatternMatcher([
  (UPat(Ops.CALL, src=(UPat.native("wait"), UPat(name="sig"), UPat(name="val"))),
   lambda ctx, sig, val: (hip.hipStreamWaitValue64, None, sig.getaddr(ctx), val.cast(dtypes.uint64),
                          cuda.CU_STREAM_WAIT_VALUE_GEQ, UOp.const((1<<64)-1, dtypes.uint64))),
  (UPat(Ops.CALL, src=(UPat.native("store"), UPat(name="sig"), UPat(name="val"))),
   lambda ctx, sig, val: (hip.hipStreamWriteValue64, None, sig.getaddr(ctx), val.cast(dtypes.uint64), cuda.CU_STREAM_WRITE_VALUE_DEFAULT)),
]) + pm_cuda

def hip_submit(s:UOp)->UOp: return cuda_submit_with_pm(pm_hip, s, hipify)

Compiled.pm_encode += PatternMatcher([
  (UPat.sink(arg=KernelInfo("hip_compute_submit")).call(UPat()).after(allow_any_len=True, name="s"), hip_submit),
  (UPat.sink(arg=KernelInfo("hip_copy_submit")).call(UPat()).after(allow_any_len=True, name="s"), hip_submit),
])

class HIPDevice(CUDADevice):
  api, launch_end, renderers = SimpleNamespace(**HIPIFY), 3, [HIPRenderer]

  def get_arch(self, device_id:int) -> str:
    return init_c_var(hip.hipDeviceProp_t, lambda x: check(hip.hipGetDeviceProperties(x, device_id))).gcnArchName.decode().split(":")[0]
