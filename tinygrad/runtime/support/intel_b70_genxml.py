# Generated from Mesa Xe2 genxml for the small command subset used by Intel Arc B70.
# Format per command: (dword_count, [(field_name, lo_bit, hi_bit, group_index, type_name, default, mbo), ...]).
DEFS = {
  "MI_BATCH_BUFFER_END": (
    1,
    [
      ("EndContext", 0, 0, None, "bool", None, False),
      ("MICommandOpcode", 23, 28, None, "uint", "10", False),
      ("CommandType", 29, 31, None, "uint", "0", False),
    ],
  ),
  "COMPUTE_WALKER": (
    40,
    [
      ("DWordLength", 0, 7, None, "uint", "38", False),
      ("PredicateEnable", 8, 8, None, "bool", None, False),
      ("WorkloadPartitionEnable", 9, 9, None, "bool", None, False),
      ("IndirectParameterEnable", 10, 10, None, "bool", None, False),
      ("SystolicModeEnable", 14, 14, None, "bool", None, False),
      ("CFESubOpcodeVariant", 15, 17, None, "uint", "0", False),
      ("CFESubOpcode", 18, 23, None, "uint", "2", False),
      ("ComputeCommandOpcode", 24, 26, None, "uint", "2", False),
      ("Pipeline", 27, 28, None, "uint", "2", False),
      ("CommandType", 29, 31, None, "uint", "3", False),
      ("body", 32, 1280, None, "COMPUTE_WALKER_BODY", None, False),
    ],
  ),
  "COMPUTE_WALKER_BODY": (
    39,
    [
      ("IndirectDataLength", 32, 48, None, "uint", None, False),
      ("L3prefetchdisable", 49, 49, None, "bool", None, False),
      ("PartitionDispatchParameter", 50, 61, None, "uint", None, False),
      ("PartitionType", 62, 63, None, "uint", None, False),
      ("IndirectDataStartAddress", 70, 95, None, "offset", None, False),
      ("ComputeDispatchAllwalkerEnable", 96, 96, None, "uint", None, False),
      ("DispatchWalkOrder", 101, 102, None, "uint", None, False),
      ("MessageSIMD", 113, 114, None, "uint", None, False),
      ("TileLayout", 115, 117, None, "uint", None, False),
      ("WalkOrder", 118, 120, None, "uint", None, False),
      ("EmitInlineParameter", 121, 121, None, "bool", None, False),
      ("EmitLocal", 122, 124, None, "uint", None, False),
      ("GenerateLocalID", 125, 125, None, "bool", None, False),
      ("SIMDSize", 126, 127, None, "uint", None, False),
      ("ExecutionMask", 128, 159, None, "uint", None, False),
      ("LocalXMaximum", 160, 169, None, "uint", None, False),
      ("LocalYMaximum", 170, 179, None, "uint", None, False),
      ("LocalZMaximum", 180, 189, None, "uint", None, False),
      ("ThreadGroupIDXDimension", 192, 223, None, "uint", None, False),
      ("ThreadGroupIDYDimension", 224, 255, None, "uint", None, False),
      ("ThreadGroupIDZDimension", 256, 287, None, "uint", None, False),
      ("ThreadGroupIDStartingX", 288, 319, None, "uint", None, False),
      ("ThreadGroupIDStartingY", 320, 351, None, "uint", None, False),
      ("ThreadGroupIDStartingZ", 352, 383, None, "uint", None, False),
      ("PartitionID", 384, 415, None, "uint", None, False),
      ("PartitionSize", 416, 447, None, "uint", None, False),
      ("PreemptX", 448, 479, None, "uint", None, False),
      ("PreemptY", 480, 511, None, "uint", None, False),
      ("PreemptZ", 512, 543, None, "uint", None, False),
      ("WalkerID", 544, 547, None, "uint", None, False),
      ("OverdispatchTGcount", 552, 567, None, "uint", None, False),
      ("InterfaceDescriptor", 576, 831, None, "INTERFACE_DESCRIPTOR_DATA", None, False),
      ("PostSync", 832, 991, None, "POSTSYNC_DATA", None, False),
      ("InlineData", 992, 1023, 0, "uint", None, False),
      ("InlineData", 1024, 1055, 1, "uint", None, False),
      ("InlineData", 1056, 1087, 2, "uint", None, False),
      ("InlineData", 1088, 1119, 3, "uint", None, False),
      ("InlineData", 1120, 1151, 4, "uint", None, False),
      ("InlineData", 1152, 1183, 5, "uint", None, False),
      ("InlineData", 1184, 1215, 6, "uint", None, False),
      ("InlineData", 1216, 1247, 7, "uint", None, False),
    ],
  ),
  "POSTSYNC_DATA": (
    5,
    [
      ("Operation", 0, 1, None, "uint", "0", False),
      ("HDCPipelineFlush", 2, 2, None, "bool", None, False),
      ("MOCS", 4, 10, None, "uint", None, False),
      ("SystemMemoryFenceRequest", 11, 11, None, "bool", None, False),
      ("DataportSubsliceCacheFlush", 12, 12, None, "bool", None, False),
      ("DestinationAddress", 32, 95, None, "address", None, False),
      ("ImmediateData", 96, 159, None, "uint", None, False),
    ],
  ),
  "INTERFACE_DESCRIPTOR_DATA": (
    8,
    [
      ("KernelStartPointer", 6, 31, None, "offset", None, False),
      ("SoftwareExceptionEnable", 71, 71, None, "bool", None, False),
      ("IllegalOpcodeExceptionEnable", 77, 77, None, "bool", None, False),
      ("FloatingPointMode", 80, 80, None, "uint", None, False),
      ("SingleProgramFlow", 82, 82, None, "bool", None, False),
      ("DenormMode", 83, 83, None, "uint", None, False),
      ("ThreadPreemption", 84, 84, None, "bool", None, False),
      ("SamplerCount", 98, 100, None, "uint", None, False),
      ("SamplerStatePointer", 101, 127, None, "offset", None, False),
      ("BindingTableEntryCount", 128, 132, None, "uint", None, False),
      ("BindingTablePointer", 133, 148, None, "offset", None, False),
      ("NumberofThreadsinGPGPUThreadGroup", 160, 169, None, "uint", None, False),
      ("Threadgroupforwardprogressguarantee", 173, 173, None, "bool", None, False),
      ("SharedLocalMemorySize", 176, 180, None, "uint", None, False),
      ("RoundingMode", 182, 183, None, "uint", None, False),
      ("ThreadGroupDispatchSize", 186, 187, None, "uint", None, False),
      ("NumberOfBarriers", 188, 190, None, "uint", None, False),
      ("BTDMode", 191, 191, None, "uint", None, False),
      ("PreferredSLMAllocationSize", 224, 227, None, "PREF_SLM_ALLOCATION_SIZE", None, False),
    ],
  ),
  "CFE_STATE": (
    6,
    [
      ("DWordLength", 0, 7, None, "uint", "4", False),
      ("CFESubOpcodeVariant", 16, 17, None, "uint", "0", False),
      ("CFESubOpcode", 18, 23, None, "uint", "0", False),
      ("ComputeCommandOpcode", 24, 26, None, "uint", "2", False),
      ("Pipeline", 27, 28, None, "uint", "2", False),
      ("CommandType", 29, 31, None, "uint", "3", False),
      ("ScratchSpaceBuffer", 42, 63, None, "uint", None, False),
      ("StackIDControl", 96, 97, None, "uint", None, False),
      ("ComputeDispatchAllwalkerEnable", 108, 108, None, "bool", None, False),
      ("SingleSliceDispatchCCSMode", 109, 109, None, "bool", None, False),
      ("OverDispatchControl", 110, 111, None, "uint", None, False),
      ("MaximumNumberofThreads", 112, 127, None, "uint", None, False),
    ],
  ),
  "STATE_BASE_ADDRESS": (
    22,
    [
      ("DWordLength", 0, 7, None, "uint", "20", False),
      ("3DCommandSubOpcode", 16, 23, None, "uint", "1", False),
      ("3DCommandOpcode", 24, 26, None, "uint", "1", False),
      ("CommandSubType", 27, 28, None, "uint", "0", False),
      ("CommandType", 29, 31, None, "uint", "3", False),
      ("GeneralStateBaseAddressModifyEnable", 32, 32, None, "bool", None, False),
      ("GeneralStateMOCS", 36, 42, None, "uint", None, False),
      ("GeneralStateBaseAddress", 44, 95, None, "address", None, False),
      ("StatelessDataPortAccessMOCS", 112, 118, None, "uint", None, False),
      ("L1CacheControl", 119, 121, None, "uint", None, False),
      ("SurfaceStateBaseAddressModifyEnable", 128, 128, None, "bool", None, False),
      ("SurfaceStateMOCS", 132, 138, None, "uint", None, False),
      ("SurfaceStateBaseAddress", 140, 191, None, "address", None, False),
      ("DynamicStateBaseAddressModifyEnable", 192, 192, None, "bool", None, False),
      ("DynamicStateMOCS", 196, 202, None, "uint", None, False),
      ("DynamicStateBaseAddress", 204, 255, None, "address", None, False),
      ("IndirectObjectBaseAddressModifyEnable", 256, 256, None, "bool", None, False),
      ("IndirectObjectMOCS", 260, 266, None, "uint", None, False),
      ("IndirectObjectBaseAddress", 268, 319, None, "address", None, False),
      ("InstructionBaseAddressModifyEnable", 320, 320, None, "bool", None, False),
      ("InstructionMOCS", 324, 330, None, "uint", None, False),
      ("InstructionBaseAddress", 332, 383, None, "address", None, False),
      ("GeneralStateBufferSizeModifyEnable", 384, 384, None, "bool", None, False),
      ("GeneralStateBufferSize", 396, 415, None, "uint", None, False),
      ("DynamicStateBufferSizeModifyEnable", 416, 416, None, "bool", None, False),
      ("DynamicStateBufferSize", 428, 447, None, "uint", None, False),
      ("IndirectObjectBufferSizeModifyEnable", 448, 448, None, "bool", None, False),
      ("IndirectObjectBufferSize", 460, 479, None, "uint", None, False),
      ("InstructionBuffersizeModifyEnable", 480, 480, None, "bool", None, False),
      ("InstructionBufferSize", 492, 511, None, "uint", None, False),
      ("BindlessSurfaceStateBaseAddressModifyEnable", 512, 512, None, "bool", None, False),
      ("BindlessSurfaceStateMOCS", 516, 522, None, "uint", None, False),
      ("BindlessSurfaceStateBaseAddress", 524, 575, None, "address", None, False),
      ("BindlessSurfaceStateSize", 576, 607, None, "uint", None, False),
      ("BindlessSamplerStateBaseAddressModifyEnable", 608, 608, None, "bool", None, False),
      ("BindlessSamplerStateMOCS", 612, 618, None, "uint", None, False),
      ("BindlessSamplerStateBaseAddress", 620, 671, None, "address", None, False),
      ("BindlessSamplerStateBufferSize", 684, 703, None, "uint", None, False),
    ],
  ),
  "PIPE_CONTROL": (
    6,
    [
      ("DWordLength", 0, 7, None, "uint", "4", False),
      ("HDCPipelineFlushEnable", 9, 9, None, "bool", None, False),
      ("L3ReadOnlyCacheInvalidationEnable", 10, 10, None, "bool", None, False),
      ("UntypedDataPortCacheFlushEnable", 11, 11, None, "bool", None, False),
      ("CCSFlushEnable", 13, 13, None, "bool", None, False),
      ("3DCommandSubOpcode", 16, 23, None, "uint", "0", False),
      ("3DCommandOpcode", 24, 26, None, "uint", "2", False),
      ("CommandSubType", 27, 28, None, "uint", "3", False),
      ("CommandType", 29, 31, None, "uint", "3", False),
      ("DepthCacheFlushEnable", 32, 32, None, "bool", None, False),
      ("StallAtPixelScoreboard", 33, 33, None, "bool", None, False),
      ("StateCacheInvalidationEnable", 34, 34, None, "bool", None, False),
      ("ConstantCacheInvalidationEnable", 35, 35, None, "bool", None, False),
      ("VFCacheInvalidationEnable", 36, 36, None, "bool", None, False),
      ("ForceDeviceCoherency", 37, 37, None, "bool", None, False),
      ("PipeControlFlushEnable", 39, 39, None, "bool", None, False),
      ("NotifyEnable", 40, 40, None, "bool", None, False),
      ("IndirectStatePointersDisable", 41, 41, None, "bool", None, False),
      ("TextureCacheInvalidationEnable", 42, 42, None, "bool", None, False),
      ("InstructionCacheInvalidateEnable", 43, 43, None, "bool", None, False),
      ("RenderTargetCacheFlushEnable", 44, 44, None, "bool", None, False),
      ("DepthStallEnable", 45, 45, None, "bool", None, False),
      ("PostSyncOperation", 46, 47, None, "uint", None, False),
      ("PSSStallSyncEnable", 49, 49, None, "bool", None, False),
      ("TLBInvalidate", 50, 50, None, "bool", None, False),
      ("DepthStallSyncEnable", 51, 51, None, "bool", None, False),
      ("CommandStreamerStallEnable", 52, 52, None, "bool", None, False),
      ("StoreDataIndex", 53, 53, None, "uint", None, False),
      ("ProtectedMemoryEnable", 54, 54, None, "bool", None, False),
      ("LRIPostSyncOperation", 55, 55, None, "uint", None, False),
      ("DestinationAddressType", 56, 56, None, "uint", None, False),
      ("FlushLLC", 58, 58, None, "bool", None, False),
      ("ProtectedMemoryDisable", 59, 59, None, "bool", None, False),
      ("CommandCacheInvalidateEnable", 61, 61, None, "bool", None, False),
      ("Address", 66, 111, None, "address", None, False),
      ("ImmediateData", 128, 191, None, "uint", None, False),
    ],
  ),
}


def _fields(name):
  for k, lo, hi, gi, t, default, mbo in DEFS[name][1]:
    yield k, lo, hi, gi, t, default, mbo


def _put(dw, lo, hi, v):
  if v < 0:
    v &= (1 << (hi - lo + 1)) - 1
  if v >> (hi - lo + 1):
    raise ValueError(f"value {v:#x} does not fit bits {hi}:{lo}")
  for b in range(lo // 32, hi // 32 + 1):
    dw[b] |= ((v << lo) >> (32 * b)) & 0xFFFFFFFF


def _pack_into(dw, name, base, values):
  used = set()
  for k, lo, hi, gi, t, default, mbo in _fields(name):
    lo += base
    hi += base
    if gi is not None:
      if k not in values:
        continue
      v = values[k][gi] if gi < len(values[k]) else 0
    elif k in values:
      v = values[k]
    elif mbo:
      v = 1
    elif default is not None:
      v = int(default, 0)
    else:
      continue
    used.add(k)
    if t in DEFS:
      _pack_into(dw, t, lo, v)
      continue
    if t in ("offset", "address"):
      sh = lo % 32
      if v & ((1 << sh) - 1):
        raise ValueError(f"{name}.{k}: {v:#x} not {1 << sh}-byte aligned")
      v >>= sh
    elif t not in ("uint", "int", "bool", "mbo", "mbz"):
      raise TypeError(f"{name}.{k}: unsupported type {t}")
    _put(dw, lo, hi, int(v))
  extra = set(values) - used
  if extra:
    raise KeyError(f"{name}: unknown fields {sorted(extra)}")


def pack(name, **values):
  dw = [0] * DEFS[name][0]
  _pack_into(dw, name, 0, values)
  return dw
