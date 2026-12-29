#!/usr/bin/env python3
import ctypes, fcntl, pathlib
from tinygrad.device import Buffer, Compiled, Device, host_of
from tinygrad.engine.realize import exec_kernel, ExecContext
from tinygrad.helpers import to_name
from tinygrad.uop.ops import UOp, uopfunc
from tinygrad.runtime.autogen import pci
from tinygrad.runtime.support.system import pci_list, pci_open, flock_acquire, host_link
from tinygrad.runtime.drivers.am import PCI_IDS, State, state_for, RCFG, WCFG, smu_mode1_reset

@uopfunc
def dma_off(s:UOp, arch:str) -> UOp:
  s, cmd = RCFG(s, pci.PCI_COMMAND, 2)
  return WCFG(s, pci.PCI_COMMAND, cmd & ~pci.PCI_COMMAND_MASTER, 2).sink()

if __name__ == "__main__":
  gpus = pci_list(0x1002, (0x74a1, 0x75a0))
  for name, _ in gpus:
    driver = pathlib.Path(f"/sys/bus/pci/devices/{name}/driver")
    if driver.exists() and driver.resolve().name == "amdgpu": raise RuntimeError(f"amdgpu is bound to {name}. Stopping...")

  states = {}
  for i, (name, _) in enumerate(gpus):
    fcntl.lockf(flock_acquire(f"am_{name}.lock"), fcntl.LOCK_EX)
    state = Buffer(host_of(), size:=ctypes.sizeof(State), initial_value=bytes(size))
    states[host:=Device.canonicalize(f"{host_of()}:{i}")] = State.from_address(state.host.addr)
    bars = pci_open(name, states[host], 0, "bus")
    Compiled.link_bufs |= {to_name(host, "am_state"): state, to_name(host, "am_vram"): bars[0], to_name(host, "am_mmio"): bars[5]}

  # every member has the reset before any is waited for
  for step in (dma_off, smu_mode1_reset):
    for (name, pci_id), (host, state) in zip(gpus, states.items()):
      linear = host_link(step(state_for(host), PCI_IDS[pci_id]))
      exec_kernel(ExecContext(), call:=linear.src[0].without_after, call.src[0], device=host_of())
      if state.err: raise RuntimeError(f"am {name}: {state.err_msg.decode()}")
      print(f"am {name}: {step.__name__}")
