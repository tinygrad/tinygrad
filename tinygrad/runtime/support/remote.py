import struct
from tinygrad.helpers import unwrap
from tinygrad.device import Device, Compiled, Buffer, host_of
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo, uopfunc
from tinygrad.runtime.autogen import libc
from tinygrad.runtime.support.system import RemoteCmd, REMOTE_REQ
from tinygrad.codegen import to_program
from tinygrad.codegen.hcq2 import ccall, patch, layout_args, get_call_kernel_args
from tinygrad.codegen.compile import lower_call
from tinygrad.engine.realize import get_runtime

@uopfunc
def remote_send(sock:UOp, buf:UOp, start:UOp, end:UOp, err:UOp) -> UOp:
  at = UOp.placeholder((1,), dtypes.int64, addrspace=AddrSpace.REG)
  at = at.after(at.index(0).store(start))
  loop = UOp.loop(next(UOp.unique_num), at)
  off = at.after(loop).index(0).load()
  rc = ccall(libc.write, sock.index(0).load(), buf.index(off), (end - off).cast(dtypes.uint64))
  done = at.after(rc).index(0).store(off + rc.maximum(0)).backedge(loop, (rc > 0) & (off + rc < end))
  return err.after(done).index(UOp.const(0).valid(at.after(done).index(0).load() < end)).store(UOp.const(-1, dtypes.int64)).sink()

def remote_submit(s:UOp, q:UOp) -> UOp:
  call, link_patches = (line:=unwrap(lower_call(s.body.src[0]))).without_after, line.src[1:] if line.op is Ops.AFTER else ()
  prg, pad = to_program(call.body, Device.renderer_for(q.device, True)), -struct.calcsize(REMOTE_REQ) % 8
  args = layout_args(get_call_kernel_args(call, prg, (q.device,)), hdr:=pad + struct.calcsize(REMOTE_REQ))
  size = max([o + w.dtype.itemsize for o, w in args], default=hdr)
  blob = (bytes(pad) + struct.pack(REMOTE_REQ, RemoteCmd.EXEC_PROG, 0, 0, 0, size - hdr, 0)).ljust(size, b"\0")
  req = UOp.alloc((size,), dtypes.uint8, device=host_of(q.device), name="exec_prog").after(*link_patches)
  req = patch(req, [(pad + struct.calcsize('<BII'), UOp(Ops.GETADDR, src=(prg,), arg=q.device)), *args], blob)
  sock, err = UOp.extern((1,), dtypes.int32, q.device, "remote_sock"), UOp.extern((1,), dtypes.int64, q.device, "remote_err")
  return remote_send(sock, req, UOp.const(pad, dtypes.int64), UOp.const(size, dtypes.int64), err).sink()

Compiled.pm_encode += PatternMatcher([(UPat.sink(arg=KernelInfo("cpu_compute_submit")).call(UPat(name="q"), name="s"), remote_submit)])
Compiled.link_bufs["remote_sock"] = lambda b: Buffer(host_of(), 4, initial_value=struct.pack("i", getattr(Device[b.device], "remote").sock.fileno()))
Compiled.link_bufs["remote_err"] = lambda b: Device[b.device].error_state
Compiled.pm_link += PatternMatcher([(UPat(Ops.GETADDR, src=(UPat(Ops.PROGRAM, name="prg"),), name="g"),
                                     lambda g, prg: UOp.const(get_runtime(g.arg, prg).fxn, dtypes.uint64))])
