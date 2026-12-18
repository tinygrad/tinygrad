import functools, json, struct
from tinygrad.helpers import to_name, unwrap
from tinygrad.device import Compiled, host_of, node_of
from tinygrad.dtype import dtypes
from tinygrad.renderer import TinyELF
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo
from tinygrad.runtime.autogen import libc
from tinygrad.runtime.support.system import RemotePCIDevice, RemoteCmd, REMOTE_REQ
from tinygrad.codegen.hcq2 import ccall, patch, layout_args, get_call_kernel_args
from tinygrad.codegen.compile import lower_and_compile, lower_call

def connect(dev:str):
  host, port = node_of(dev).split(":")
  return RemotePCIDevice.connect(host, int(port))

@functools.cache
def load(dev:str, prg:UOp) -> int:
  links = {c.body.src[0].arg.function_name: load(dev, c.body) for c in prg.src[1].src if c.op is Ops.CALL and c.body.op is Ops.PROGRAM}
  lib, ids = TinyELF.from_program(prg).lib, json.dumps(links).encode()
  return RemotePCIDevice._rpc(connect(dev), RemoteCmd.LOAD_PROG, len(lib), len(ids), payload=lib + ids)[0]

def remote_submit(s:UOp, q:UOp) -> UOp:
  lowered = lower_and_compile(UOp(Ops.LINEAR, src=(unwrap(lower_call(s.body.src[0])),))).src[0]
  call, link_patches = lowered.without_after, lowered.src[1:] if lowered.op is Ops.AFTER else ()
  pad = -struct.calcsize(REMOTE_REQ) % 8
  args = layout_args(get_call_kernel_args(call, call.body, (f"CPU:{node_of(q.device)}",)), hdr:=pad + struct.calcsize(REMOTE_REQ))
  size = max([o + w.dtype.itemsize for o, w in args], default=hdr)
  req = UOp.alloc((size,), dtypes.uint8, device=host_of(q.device), name="exec_prog").after(*link_patches)
  blob = (bytes(pad) + struct.pack(REMOTE_REQ, RemoteCmd.EXEC_PROG, 0, 0, 0, size - hdr, 0)).ljust(size, b"\0")
  req = patch(req, [(pad + struct.calcsize('<BII'), UOp(Ops.GETADDR, src=(call.body,), arg=q.device)), *args], blob)
  Compiled.link_bufs[sock:=to_name(q.device, "sock")] = connect(q.device).fileno()
  return ccall(libc.write, UOp.extern((), dtypes.int32, None, sock), req.index(pad), UOp.const(size - pad, dtypes.uint64)).sink()

Compiled.pm_encode += PatternMatcher([(UPat.sink(arg=KernelInfo("remote_compute_submit")).call(UPat(name="q"), name="s"), remote_submit)])
Compiled.pm_link += PatternMatcher([(UPat(Ops.GETADDR, src=(UPat(Ops.PROGRAM, name="prg"),), name="g"),
                                     lambda g, prg: UOp.const(load(g.arg, prg), dtypes.uint64))])
