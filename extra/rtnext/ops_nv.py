from __future__ import annotations
from typing import Any, Callable
import ctypes
from tinygrad.codegen.hcq2 import to_name
from tinygrad.uop.ops import UOp, Ops, KernelInfo
from tinygrad.codegen.compile import compile_linear
from tinygrad.engine.realize import link_linear, run_linear
from tinygrad.device import Buffer, Device, Compiled, host_of
from extra.rtnext.support.system import pci_list, pci_open
from extra.rtnext.drivers.nv import PCI_IDS, State, state_for, nv_init

class PCIIface:
  def __init__(self, dev:Any, dev_id:int):
    gpus = [gpu for gpu in pci_list(0x10de, tuple(hi << 8 | lo for hi in PCI_IDS for lo in range(0x100))) if gpu[0].endswith(".0")]
    self.count, (self.name, pci_id) = len(gpus), gpus[dev_id]
    self.chip, self.host_dev = PCI_IDS[pci_id >> 8], Device.canonicalize(f"{host_of()}:{dev_id}")

    # the registers of the gpu, and its state: python and the programs share it
    cfg, self.bars = pci_open(self.name)
    state = Buffer(host_of(), sz:=ctypes.sizeof(State), initial_value=bytes(sz))
    self.state = State.from_address(state.host.addr)

    # what the programs link to
    Compiled.link_bufs[to_name(self.host_dev, "nv_state")] = state
    Compiled.link_bufs[to_name(self.host_dev, "nv_mmio")] = self.bars[0]

    # boot
    self.state.cfg = cfg
    nv_init(self)

  def run(self, fn:Callable[..., UOp], *args): # a program of nv, on this gpu
    call = UOp.sink(fn(state_for(self.host_dev), self.chip, *args), arg=KernelInfo(f"run_{fn.__name__}", optimized=True)).call()
    run_linear(link_linear(compile_linear(UOp(Ops.LINEAR, src=(call,)), beam=0, cache=True)), update_stats=False)
    err, self.state.err = self.state.err, 0
    if err: raise RuntimeError(f"nv {self.name}: {self.state.err_msg.decode()}")
