# zebin.py - load ocloc zebin kernels (.text + .ze_info) and build Xe2 compute batches for them with genxml.py.
import struct
from pathlib import Path
from tinygrad.runtime.support.intel_b70_genxml import pack


def _yaml(text):
  """Minimal block-YAML reader for .ze_info (maps, '- ' lists, scalars, inline [a, b] lists)."""
  lines = [(len(l) - len(l.lstrip(" ")), l.strip()) for l in text.splitlines() if l.strip() and l.strip() not in ("---", "...")]

  def scalar(s):
    s = s.strip()
    if s.startswith("[") and s.endswith("]"):
      return [scalar(x) for x in s[1:-1].split(",") if x.strip()]
    if s.startswith("'") and s.endswith("'"):
      return s[1:-1]
    if s in ("true", "false"):
      return s == "true"
    try:
      return int(s, 0)
    except ValueError:
      return s

  def block(i, ind):
    if lines[i][1].startswith("- "):
      out = []
      while i < len(lines) and lines[i][0] == ind and lines[i][1].startswith("- "):
        lines[i] = (ind + 2, lines[i][1][2:])
        item, i = block(i, ind + 2)
        out.append(item)
      return out, i
    out = {}
    while i < len(lines) and lines[i][0] == ind:
      k, _, v = lines[i][1].partition(":")
      i += 1
      if v.strip():
        out[k] = scalar(v)
      elif i < len(lines) and lines[i][0] > ind or (i < len(lines) and lines[i][0] == ind and lines[i][1].startswith("- ")):
        out[k], i = block(i, lines[i][0])
      else:
        out[k] = None
    return out, i

  return block(0, lines[0][0])[0]


class Kernel:
  def __init__(self, path, name):
    elf = Path(path).read_bytes()
    shoff = struct.unpack_from("<Q", elf, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize) for i in range(shnum)]

    def nm(s, tab=secs[shstrndx]):
      return elf[tab[4] + s[0] : elf.index(0, tab[4] + s[0])].decode()

    sec = {nm(s): s for s in secs}

    def body(s):
      return elf[s[4] : s[4] + s[5]]

    isa = bytearray(body(sec[f".text.{name}"]))
    symtab, strtab = sec.get(".symtab"), sec.get(".strtab")
    if f".rel.text.{name}" in sec:
      rel = body(sec[f".rel.text.{name}"])
      for k in range(len(rel) // 16):
        off, info = struct.unpack_from("<QQ", rel, 16 * k)
        st_name = struct.unpack_from("<I", elf, symtab[4] + (info >> 32) * 24)[0]
        sym = elf[strtab[4] + st_name : elf.index(0, strtab[4] + st_name)].decode()
        if sym != "__INTEL_PATCH_CROSS_THREAD_OFFSET_OFF_R0":
          raise NotImplementedError(f"relocation {sym}")
        struct.pack_into("<I", isa, off, 0)  # cross-thread data starts at the indirect data start
    self.isa = bytes(isa)
    info = next(k for k in _yaml(body(sec[".ze_info"]).decode())["kernels"] if k["name"] == name)
    env = info["execution_env"]
    self.name, self.simd = name, env["simd_size"]
    self.inline_size = env.get("inline_data_payload_size", 0)
    self.skip = env.get("offset_to_skip_per_thread_data_load", 0)
    self.payload = info.get("payload_arguments", [])
    self.ct_size = max((a["offset"] + a["size"] for a in self.payload), default=0)
    for k in ("has_stack_calls", "private_size", "spill_size", "slm_size", "barrier_count"):
      if env.get(k):
        raise NotImplementedError(f"{name}: execution_env.{k} = {env[k]} not supported yet")

  def cross_thread(self, groups, local, args):
    """Cross-thread data bytes for one dispatch: args[i] is an int (pointer VA or scalar) or bytes."""
    ct = bytearray(self.ct_size)

    def u32s(off, size, vals):
      return struct.pack_into(f"<{size // 4}I", ct, off, *vals[: size // 4])

    for a in self.payload:
      t, off, size = a["arg_type"], a["offset"], a["size"]
      if t == "global_id_offset":
        u32s(off, size, [0, 0, 0])
      elif t in ("local_size", "enqueued_local_size"):
        u32s(off, size, list(local))
      elif t == "num_work_groups":
        u32s(off, size, list(groups))
      elif t == "global_size":
        u32s(off, size, [g * l for g, l in zip(groups, local)])
      elif t == "work_dimensions":
        u32s(off, size, [3 if groups[2] * local[2] > 1 else 2 if groups[1] * local[1] > 1 else 1])
      elif t in ("arg_bypointer", "arg_byvalue"):
        v = args[a["arg_index"]]
        if t == "arg_bypointer" and a.get("addrmode") != "stateless":
          raise NotImplementedError(f"addrmode {a.get('addrmode')}")
        if isinstance(v, (bytes, bytearray)):
          if "source_offset" in a:
            v = v[a["source_offset"] :]
          ct[off : off + size] = bytes(v[:size]).ljust(size, b"\0")
        else:
          ct[off : off + size] = int(v).to_bytes(size, "little")
      else:
        raise NotImplementedError(f"payload arg_type {t}")
    return bytes(ct)

  def batch(self, isa_va, groups, local, ct, ind_va, max_threads):
    """Dwords of a self-contained batch: SBA, invalidate, CFE_STATE, COMPUTE_WALKER, flush, BB_END.
    ct beyond inline_size goes to the indirect buffer at ind_va (64-aligned, < 4 GB: the kernel loads it A32 relative to
    General State Base 0 at r0.0 & ~63)."""
    nthreads = -(-local[0] * local[1] * local[2] // self.simd)
    inline = ct[: self.inline_size].ljust(32, b"\0")
    ind_len = (len(ct) - self.inline_size + 31) & ~31 if len(ct) > self.inline_size else 0  # one GRF = 32 B units
    if ind_len and (ind_va & 63 or ind_va + ind_len > 1 << 32):
      raise ValueError(f"indirect VA {ind_va:#x} must be 64-aligned, < 4 GB")
    b = []
    b += pack("PIPE_CONTROL", CommandStreamerStallEnable=1)
    b += pack(
      "STATE_BASE_ADDRESS",
      GeneralStateBaseAddressModifyEnable=1,
      GeneralStateMOCS=8,
      GeneralStateBaseAddress=0,
      GeneralStateBufferSizeModifyEnable=1,
      GeneralStateBufferSize=0xFFFFF,
      StatelessDataPortAccessMOCS=8,
      L1CacheControl=2,
      IndirectObjectBaseAddressModifyEnable=1,
      IndirectObjectMOCS=8,
      IndirectObjectBaseAddress=0,
      IndirectObjectBufferSizeModifyEnable=1,
      IndirectObjectBufferSize=0xFFFFF,
      InstructionBaseAddressModifyEnable=1,
      InstructionMOCS=8,
      InstructionBaseAddress=isa_va,
      InstructionBuffersizeModifyEnable=1,
      InstructionBufferSize=0xFFFFF,
    )
    b += pack(
      "PIPE_CONTROL",
      CommandStreamerStallEnable=1,
      StateCacheInvalidationEnable=1,
      ConstantCacheInvalidationEnable=1,
      InstructionCacheInvalidateEnable=1,
      TextureCacheInvalidationEnable=1,
    )
    b += pack("CFE_STATE", MaximumNumberofThreads=max_threads)
    simd = {16: 1, 32: 2}[self.simd]
    b += pack(
      "COMPUTE_WALKER",
      body=dict(
        SIMDSize=simd,
        MessageSIMD=simd,
        GenerateLocalID=1,
        EmitLocal=7,
        EmitInlineParameter=1,
        ExecutionMask=0xFFFFFFFF,
        LocalXMaximum=local[0] - 1,
        LocalYMaximum=local[1] - 1,
        LocalZMaximum=local[2] - 1,
        ThreadGroupIDXDimension=groups[0],
        ThreadGroupIDYDimension=groups[1],
        ThreadGroupIDZDimension=groups[2],
        IndirectDataLength=ind_len,
        IndirectDataStartAddress=ind_va if ind_len else 0,
        InterfaceDescriptor=dict(KernelStartPointer=self.skip, NumberofThreadsinGPGPUThreadGroup=nthreads),
        InlineData=list(struct.unpack("<8I", inline)),
      ),
    )
    b += pack("PIPE_CONTROL", CommandStreamerStallEnable=1, UntypedDataPortCacheFlushEnable=1, HDCPipelineFlushEnable=1)
    b += pack("MI_BATCH_BUFFER_END")
    if len(b) & 1:
      b.append(0)
    return b, ct[self.inline_size :].ljust(ind_len, b"\0")
