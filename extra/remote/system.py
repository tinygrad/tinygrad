from __future__ import annotations
import array, functools, struct, socket, enum, itertools
from tinygrad.helpers import getenv
from tinygrad.runtime.support.memory import MMIOInterface
from tinygrad.runtime.support.system import PCIDevice, System

# *** Remote PCI: memory and program execution on extra/remote/serve.py

class RemoteCmd(enum.IntEnum):
  PROBE,MAP_BAR,MAP_SYSMEM_FD,CFG_READ,CFG_WRITE,RESET,MMIO_READ,MMIO_WRITE,MAP_SYSMEM,SYSMEM_READ,SYSMEM_WRITE,RESIZE_BAR,PING = range(13)
  LOAD_PROG,EXEC_PROG,UNMAP_SYSMEM = range(13, 16)

REMOTE_REQ, REMOTE_RESP = '<BIIQQQ', '<BQQ' # (cmd, dev, bar, arg0, arg1, arg2) and (status, resp0, resp1)

class RemoteMMIOInterface(MMIOInterface):
  # memory of the node at its address: reads are round trips, writes are posted in order
  def __init__(self, dev:RemotePCIDevice, residx:int, addr:int, nbytes:int, fmt='B', off=0, sysmem=False):
    self.dev, self.residx, self.addr, self.nbytes, self.fmt, self.off, self.sysmem = dev, residx, addr, nbytes, fmt, off, sysmem
  def __getitem__(self, k):
    sl, el = k if isinstance(k, slice) else slice(k, k + 1), struct.calcsize(self.fmt)
    st, en = (sl.start or 0) * el, (len(self) if sl.stop is None else sl.stop) * el
    cmd, addr = (RemoteCmd.SYSMEM_READ, self.addr) if self.sysmem else (RemoteCmd.MMIO_READ, self.off)
    data = self.dev.rpc(cmd, addr + st, en - st, bar=self.residx, readout_size=en - st)[2]
    res = data if self.fmt == 'B' else list(struct.unpack(f'<{(en - st) // el}{self.fmt}', data))
    return res if isinstance(k, slice) else res[0]
  def __setitem__(self, k, v):
    st = ((k.start or 0) if isinstance(k, slice) else k) * struct.calcsize(self.fmt)
    data = (bytes(v) if self.fmt == 'B' else struct.pack(f'<{len(v)}{self.fmt}', *v)) if isinstance(k, slice) else struct.pack(f'<{self.fmt}', v)
    cmd = RemoteCmd.SYSMEM_WRITE if self.sysmem else RemoteCmd.MMIO_WRITE
    self.dev._post(self.dev.sock, cmd, (self.addr if self.sysmem else self.off) + st, len(data), dev=self.dev.dev_id, bar=self.residx, payload=data)
  def view(self, offset:int=0, size:int|None=None, fmt=None) -> MMIOInterface:
    return RemoteMMIOInterface(self.dev, self.residx, self.addr + offset, (self.nbytes - offset) if size is None else size,
                               fmt or self.fmt, self.off + offset, self.sysmem)

class RemotePCIDevice(PCIDevice):
  @staticmethod
  def connect(host:str, port:int) -> socket.socket: return RemotePCIDevice._connect(socket.gethostbyname(host), port)
  @staticmethod
  @functools.cache
  def _connect(host:str, port:int) -> socket.socket:
    sock = socket.create_connection((host, port), timeout=getenv("REMOTE_TIMEOUT", 60))
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF): sock.setsockopt(socket.SOL_SOCKET, opt, 64 << 20)
    return sock

  @staticmethod
  def scan(vendor:int, devices:tuple[tuple[int, tuple[int, ...]], ...], base_class:int|None):
    payload, ret = array.array('I', itertools.chain.from_iterable((m, d) for m, ds in devices for d in ds)).tobytes(), list[tuple]()
    for r in [r.strip() for r in getenv("REMOTE", "").split(",") if r.strip()]:
      if r == "local": ret += [(PCIDevice, d) for d in System.pci_scan_bus(vendor, devices, base_class)]
      else:
        host, port = r.split(":")[0], int(r.split(":")[1]) if ":" in r else 6667
        sock = RemotePCIDevice.connect(host, port)
        n, _, _ = RemotePCIDevice._rpc(sock, RemoteCmd.PROBE, base_class or 0, len(payload), vendor, payload=payload)
        data = RemotePCIDevice._recvall(sock, n)
        ret += [(functools.partial(RemotePCIDevice, sock=sock), f"remote:{host}:{port}:{d}") for d in data.decode().split()]
    return ret

  @staticmethod
  def _recvall(sock:socket.socket, n:int) -> bytes:
    data = bytearray()
    while len(data) < n:
      if not (chunk:=sock.recv(n - len(data))): raise ConnectionError("remote connection closed")
      data += chunk
    return bytes(data)
  @staticmethod
  def _post(sock:socket.socket, cmd:RemoteCmd, *args:int, dev:int=0, bar:int=0, payload:bytes|memoryview=b''):
    sock.sendall(struct.pack(REMOTE_REQ, cmd, dev, bar, *(*args, 0, 0, 0)[:3]))
    if len(payload): sock.sendall(payload)
  @staticmethod
  def _rpc(sock:socket.socket, cmd:RemoteCmd, *args:int, dev:int=0, bar:int=0, payload:bytes|memoryview=b'',
           readout_size:int=0) -> tuple[int, int, bytes]:
    RemotePCIDevice._post(sock, cmd, *args, dev=dev, bar=bar, payload=payload)
    status, r0, r1 = struct.unpack(REMOTE_RESP, RemotePCIDevice._recvall(sock, struct.calcsize(REMOTE_RESP)))
    if status: raise RuntimeError(f"remote {cmd.name} failed: {RemotePCIDevice._recvall(sock, r0).decode()}")
    return r0, r1, RemotePCIDevice._recvall(sock, readout_size)

  def __init__(self, devpref:str, pcibus:str, sock:socket.socket):
    self.sock, self.pcibus, self.dev_id, self.irq_poller = sock, pcibus, int(pcibus.split(':')[-1]), None
    self.host = "CPU:%s:%d" % sock.getpeername()[:2]

  def rpc(self, cmd:RemoteCmd, *args:int, bar:int=0, payload:bytes|memoryview=b'', readout_size:int=0) -> tuple[int, int, bytes]:
    return RemotePCIDevice._rpc(self.sock, cmd, *args, dev=self.dev_id, bar=bar, payload=payload, readout_size=readout_size)

  def alloc_sysmem(self, size:int, vaddr:int=0, contiguous:bool=False) -> tuple[MMIOInterface, list[int]]:
    n, _, _ = self.rpc(RemoteCmd.MAP_SYSMEM, size, int(contiguous), vaddr)
    host_va, *paddrs = struct.unpack(f'<{n // 8}Q', self._recvall(self.sock, n))
    return self.cpu_view(host_va, size), paddrs
  def free_sysmem(self, view:MMIOInterface): self.rpc(RemoteCmd.UNMAP_SYSMEM, view.addr, view.nbytes)
  def cpu_view(self, addr:int, size:int) -> MMIOInterface: return RemoteMMIOInterface(self, 0, addr, size, sysmem=True)
  def reset_lock(self, lock=True): pass # no local lock for a remote device
  def reset(self): self.rpc(RemoteCmd.RESET)
  def read_config(self, offset:int, size:int): return self.rpc(RemoteCmd.CFG_READ, offset, size)[0]
  def write_config(self, offset:int, value:int, size:int): self.rpc(RemoteCmd.CFG_WRITE, offset, size, value)
  def resize_bar(self, bar_idx:int): self.rpc(RemoteCmd.RESIZE_BAR, bar=bar_idx)
  @functools.cache
  def _bar(self, bar:int) -> tuple[int, int, int]: # paddr, size, the node's address of the whole bar
    paddr, size, data = self.rpc(RemoteCmd.MAP_BAR, bar=bar, readout_size=8)
    return paddr, size, struct.unpack('<Q', data)[0]
  def bar_info(self, bar_idx:int) -> tuple[int, int]: return self._bar(bar_idx)[:2]  # type: ignore[override]
  def bar_size(self, bar_idx:int) -> int: return self._bar(bar_idx)[1]
  def map_bar(self, bar:int, off:int=0, size:int|None=None, fmt='B') -> MMIOInterface:
    _, sz, host_va = self._bar(bar)
    return RemoteMMIOInterface(self, bar, host_va + off, size or (sz - off), fmt, off=off)
