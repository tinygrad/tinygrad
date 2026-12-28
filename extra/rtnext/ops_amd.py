from __future__ import annotations
from typing import Any, Callable, Iterator, NamedTuple, cast
import array, ctypes, struct, functools, itertools, collections, importlib
from dataclasses import dataclass
from tinygrad.codegen.hcq2 import QueueRenderer, assemble, to_name, patch, layout_args, pack_args, make_program, get_call_kernel_args
from tinygrad.uop.ops import sint, UOp, ProgramInfo, Ops, UPat, PatternMatcher, KernelInfo, uopfunc
from tinygrad.engine.realize import run_linear
from tinygrad.device import BufferStorage, BufferSpec, Buffer, Device, Allocator, Compiled, host_of
from tinygrad.dtype import dtypes, DType
from tinygrad.helpers import DEV, getenv, round_up, data64_le, ceildiv, PROFILE, ProfileEvent, lo32, prod, colored, ContextVar, VIZ
from tinygrad.renderer.cstyle import HIPRenderer, HIPCCRenderer
from tinygrad.renderer.llvmir import AMDLLVMRenderer
from tinygrad.runtime.autogen import hsa, amdgpu_kd, libc, libusb
from tinygrad.runtime.autogen.am import am, pm4_nv as pm4, pm4_soc15
from tinygrad.runtime.support.elf import elf_loader
from tinygrad.runtime.support.memory import TLSFAllocator
from tinygrad.runtime.support.amd import AMDReg, AMDIP, import_module, import_soc, import_pmc
from extra.rtnext.support.system import pci_list, pci_open, host_paddrs, host_link
from extra.rtnext.support.usb import usb_open
from extra.rtnext.drivers.am import PCI_IDS, State, state_for, am_init, am_fini, gmc_flush_tlb, gfx_setup_ring, sdma_setup_ring
from extra.rtnext.drivers.am import am_init_state, am_init_blocks, am_reset
from extra.rtnext.drivers.am import ih_interrupt_handler, ips_for, gmc_init_pages, gmc_pte, VRAM, HOST, HOST_SIZE

SQTT = ContextVar("SQTT", int(abs(VIZ.value)>=2))
SQTT_ITRACE_SE_MASK, SQTT_LIMIT_SE, SQTT_SIMD_SEL, SQTT_TOKEN_EXCLUDE = \
  ContextVar("SQTT_ITRACE_SE_MASK", 0b11), ContextVar("SQTT_LIMIT_SE", 0), ContextVar("SQTT_SIMD_SEL", 0), ContextVar("SQTT_TOKEN_EXCLUDE", 0)
PMC = ContextVar("PMC", int(abs(VIZ.value)>=2))

RING_SIZE, SDMA_MAX_COPY = 16 << 20, 1 << 30
# of an xcc: shader engines, cus, cus of a shader array
CUS = {"gfx950": dict(se=4, cu=36, cu_per_sa=9), "gfx1100": dict(se=6, cu=96, cu_per_sa=8), "gfx1102": dict(se=2, cu=32, cu_per_sa=8),
       "gfx1200": dict(se=2, cu=32, cu_per_sa=8), "gfx1201": dict(se=4, cu=64, cu_per_sa=8)}

EVENT_INDEX_PARTIAL_FLUSH = 4 # based on a comment in nvd.h
WAIT_REG_MEM_FUNCTION_EQ  = 3 # ==
WAIT_REG_MEM_FUNCTION_GEQ = 5 # >=

@dataclass(frozen=True)
class ProfileSQTTEvent(ProfileEvent): device:str; kern:int; se:int; blob:bytes; itrace:bool; exec_tag:int # noqa: E702

@dataclass(frozen=True)
class PMCSample: name:str; block:str; xcc:int; inst:int; se:int; sa:int; wgp:int; off:int; size:int; regsample:str # noqa: E702

@dataclass(frozen=True)
class ProfilePMCEvent(ProfileEvent): device:str; kern:int; sched:list[PMCSample]; blob:bytes; exec_tag:int # noqa: E702

# *****************
# PM4

def _queue_args(q:UOp) -> list[UOp]: # the ring and its pointers, named {device}_{name}_{queue}. put is the host's copy of the write pointer
  shapes = [("ring", (RING_SIZE // 4,), dtypes.uint32, q.device), ("write_ptr", (1,), dtypes.uint64, q.device)]
  shapes += [("doorbell", (1,), dtypes.uint64, q.device), ("put_value", (1,), dtypes.uint64, host_of(q.device))]
  return [UOp.extern(s, dt, d, to_name(q.device, n, q.arg.name)) for n, s, dt, d in shapes]

@uopfunc
def amd_push(cmdbuf:UOp, words:UOp, ring:UOp, wptr:UOp, doorbell:UOp, put:UOp) -> UOp:
  rs, n, p = ring.max_numel(), words.max_numel() // 4, put.index(0).load()
  first = (rs - (tail:=(p % rs).cast(dtypes.int))).minimum(n)
  for dst, src, count in ((tail, 0, first), (0, first, n - first)):
    cmdbuf = UOp.ccall(libc.memcpy, ring.after(cmdbuf).index(dst), words.bitcast(dtypes.uint32).index(src), (count * 4).cast(dtypes.uint64))
  w = put.after(wptr.after(cmdbuf).index(0).store(nxt:=p + n).barrier()).index(0).store(nxt)
  return UOp.sink(doorbell.after(w).index(0).store(nxt))

@functools.cache
def amd_ip(name:str, ver:str, arch:str) -> AMDIP:
  off = importlib.import_module(f"tinygrad.runtime.autogen.am.{'vega' if arch.startswith('gfx9') else 'navi'}_offsets")
  bases = {i: tuple(getattr(off, f'{"GC" if name == "gc" else "NBIO"}_BASE__INST{i}_SEG{s}', 0) for s in range(9)) for i in range(6)}
  return AMDIP("nbif" if name == "nbio" and arch.startswith("gfx12") else name, cast(tuple[int, int, int], tuple(map(int, ver.split(".")))), bases)

def ip_for(dev:str, name:str, vers:dict[str, str]) -> AMDIP: return amd_ip(name, (t:=Device.target_for(dev)).get(name, vers.get(t.arch, "")), t.arch)
def gc_for(dev:str) -> AMDIP:
  return ip_for(dev, "gc", dict(gfx942="9.4.3", gfx950="9.5.0", gfx1100="11.0.0", gfx1102="11.0.2", gfx1200="12.0.0", gfx1201="12.0.1"))
def nbio_for(dev:str) -> AMDIP:
  return ip_for(dev, "nbio", dict(gfx942="7.9.0", gfx950="7.9.0", gfx1100="4.3.0", gfx1102="4.3.1", gfx1200="6.3.1", gfx1201="6.3.1"))
def hdp_flush_for(dev:str) -> list[AMDReg]:
  return [getattr(nbio:=nbio_for(dev), f'regBIF_BX_PF{int(nbio.version[:2] == (7, 11))}_GPU_HDP_FLUSH_{x}') for x in ("REQ", "DONE")]
def xccs_for(dev:str) -> int: return (t:=Device.target_for(dev)).get("xccs", 8 if t.arch in ("gfx942", "gfx950") and "MOCK" not in t.interface else 1)
def lds_for(dev:str) -> int: return (t:=Device.target_for(dev)).get("lds", dict(gfx950=160).get(t.arch, 64))
def waves_for(dev:str) -> UOp: return UOp.extern((), dtypes.u32, None, to_name(dev, "waves"))
def scratch_wavesize(dev:str, psize:int) -> int: # the scratch of a wave (64 lanes), in units of 256 bytes (1024 on gfx9)
  return ceildiv(max(psize, 128) * 64, 256 if gc_for(dev).version[0] != 9 else 1024)
def cus_for(dev:str, name:str) -> int: return int((t:=Device.target_for(dev)).get(name, CUS.get(t.arch, {}).get(name)))
def se_for(dev:str) -> int: return cus_for(dev, "se")

def _dw(vals) -> int: return sum(2 if isinstance(x, UOp) and x.dtype.itemsize == 8 else 1 for x in vals)

def dispatch_packet(data:AMDProgramData, dims:tuple) -> list: # as words: the grid may be symbolic
  global_size, local_size = dims
  pkt = bytes(hsa.hsa_kernel_dispatch_packet_t(header=hsa.HSA_PACKET_TYPE_KERNEL_DISPATCH << hsa.HSA_PACKET_HEADER_TYPE,
    setup=3 << hsa.HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS, private_segment_size=data.private_segment_size,
    group_segment_size=data.group_segment_size, **{f"workgroup_size_{d}": l for d, l in zip("xyz", local_size)}))
  grid = [(g * l).cast(dtypes.uint32) if isinstance(g, UOp) else g * l for g, l in zip(global_size, local_size)]
  return [UOp(Ops.BINARY, arg=pkt[:12]), *grid, UOp(Ops.BINARY, arg=pkt[24:])]

def pkt3(op:int, *vals) -> list[sint]: return [pm4.PACKET3(op, _dw(vals) - 1), *vals]

def wreg(reg:AMDReg, *args:sint, **kwargs:sint) -> list[sint]:
  if bool(args) == bool(kwargs): raise RuntimeError('One (and only one) of *args or **kwargs must be specified')
  if pm4.PACKET3_SET_SH_REG_START <= reg.addr[0] < pm4.PACKET3_SET_SH_REG_END:
    set_packet, set_packet_start = pm4.PACKET3_SET_SH_REG, pm4.PACKET3_SET_SH_REG_START
  elif pm4.PACKET3_SET_UCONFIG_REG_START <= reg.addr[0] < pm4.PACKET3_SET_UCONFIG_REG_START + 2**16-1:
    set_packet, set_packet_start = pm4.PACKET3_SET_UCONFIG_REG, pm4.PACKET3_SET_UCONFIG_REG_START
  else: raise RuntimeError(f'Cannot set {reg.name} ({reg.addr[0]}) via pm4 packet')
  return pkt3(set_packet, reg.addr[0] - set_packet_start, *(args or (reg.encode(**kwargs),)))

def pred_exec(xccs:int, xcc_mask:int, pkts:list[sint]) -> list[sint]:
  return pkt3(pm4.PACKET3_PRED_EXEC, xcc_mask << 24 | _dw(pkts)) + pkts if xccs > 1 else pkts

def set_grbm(gc:AMDIP, instance=None, se=None, sh=None, wgp=None) -> list[sint]:
  instance_val = (wgp << 2 | (instance or 0)) if wgp is not None else instance
  return wreg(gc.regGRBM_GFX_INDEX, **{(f'{key}_broadcast_writes' if val is None else f'{key}_index'): (1 if val is None else val)
    for key, val in [('instance', instance_val), ('se', se), ('sh' if gc.version[0] == 9 else 'sa', sh)]})

def wait_reg_mem(value, mask=0xffffffff, mem=None, reg=None, reg_done=0, op=WAIT_REG_MEM_FUNCTION_GEQ) -> list[sint]:
  wrm_info_dw = pm4.WAIT_REG_MEM_MEM_SPACE(int(mem is not None)) | pm4.WAIT_REG_MEM_OPERATION(int(mem is None and reg_done > 0)) \
              | pm4.WAIT_REG_MEM_FUNCTION(op) | pm4.WAIT_REG_MEM_ENGINE(0)
  return pkt3(pm4.PACKET3_WAIT_REG_MEM, wrm_info_dw, *((mem,) if mem is not None else (reg, reg_done)), value, mask, 4)

def acquire_mem(gc:AMDIP, addr=0x0, sz=(1 << 64)-1, gli=1, glm=1, glk=1, glv=1, gl1=1, gl2=1) -> list[sint]:
  if gc.version[0] != 9:
    cache_flags_dw = pm4.PACKET3_ACQUIRE_MEM_GCR_CNTL_GLI_INV(gli) \
                   | pm4.PACKET3_ACQUIRE_MEM_GCR_CNTL_GLM_INV(glm) | pm4.PACKET3_ACQUIRE_MEM_GCR_CNTL_GLM_WB(glm) \
                   | pm4.PACKET3_ACQUIRE_MEM_GCR_CNTL_GLK_INV(glk) | pm4.PACKET3_ACQUIRE_MEM_GCR_CNTL_GLK_WB(glk) \
                   | pm4.PACKET3_ACQUIRE_MEM_GCR_CNTL_GLV_INV(glv) | pm4.PACKET3_ACQUIRE_MEM_GCR_CNTL_GL1_INV(gl1) \
                   | pm4.PACKET3_ACQUIRE_MEM_GCR_CNTL_GL2_INV(gl2) | pm4.PACKET3_ACQUIRE_MEM_GCR_CNTL_GL2_WB(gl2)
    return pkt3(pm4.PACKET3_ACQUIRE_MEM, 0, *data64_le(sz), *data64_le(addr), 0, cache_flags_dw)
  cp_coher_cntl = pm4_soc15.PACKET3_ACQUIRE_MEM_CP_COHER_CNTL_SH_ICACHE_ACTION_ENA(gli) | \
                  pm4_soc15.PACKET3_ACQUIRE_MEM_CP_COHER_CNTL_SH_KCACHE_ACTION_ENA(glk) | \
                  pm4_soc15.PACKET3_ACQUIRE_MEM_CP_COHER_CNTL_TC_ACTION_ENA(gl2) | \
                  pm4_soc15.PACKET3_ACQUIRE_MEM_CP_COHER_CNTL_TCL1_ACTION_ENA(gl1) | \
                  pm4_soc15.PACKET3_ACQUIRE_MEM_CP_COHER_CNTL_TC_WB_ACTION_ENA(gl2)
  return pkt3(pm4.PACKET3_ACQUIRE_MEM, cp_coher_cntl, *data64_le(sz), *data64_le(addr), 0x0000000A)

def release_mem(gc:AMDIP, address:UOp, value=0, data_sel=0, int_sel=2, cache_flush=False) -> list[sint]:
  if gc.version[0] != 9:
    cache_flags_dw = 0 if not cache_flush else (pm4.PACKET3_RELEASE_MEM_GCR_GLV_INV | pm4.PACKET3_RELEASE_MEM_GCR_GL1_INV \
                   | pm4.PACKET3_RELEASE_MEM_GCR_GL2_INV | pm4.PACKET3_RELEASE_MEM_GCR_GLM_WB \
                   | pm4.PACKET3_RELEASE_MEM_GCR_GLM_INV | pm4.PACKET3_RELEASE_MEM_GCR_GL2_WB | pm4.PACKET3_RELEASE_MEM_GCR_SEQ)
    event_dw = pm4.PACKET3_RELEASE_MEM_EVENT_TYPE(pm4.CACHE_FLUSH_AND_INV_TS_EVENT) \
             | pm4.PACKET3_RELEASE_MEM_EVENT_INDEX(pm4.event_index__mec_release_mem__end_of_pipe)
    memsel_dw = pm4.PACKET3_RELEASE_MEM_DATA_SEL(data_sel) | pm4.PACKET3_RELEASE_MEM_INT_SEL(int_sel) \
              | pm4.PACKET3_RELEASE_MEM_DST_SEL(0)
  else:
    cache_flags_dw = 0 if not cache_flush else (pm4_soc15.EOP_TC_WB_ACTION_EN | pm4_soc15.EOP_TC_NC_ACTION_EN)
    event_dw = pm4.EVENT_TYPE(pm4.CACHE_FLUSH_AND_INV_TS_EVENT) | \
               pm4.EVENT_INDEX(pm4.event_index__mec_release_mem__end_of_pipe)
    memsel_dw = pm4_soc15.DATA_SEL(data_sel) | pm4_soc15.INT_SEL(int_sel)
  return pkt3(pm4.PACKET3_RELEASE_MEM, event_dw | cache_flags_dw, memsel_dw, address, UOp.const(value, dtypes.uint64), 0)

def mec_memory_barrier(dev:str) -> list[sint]:
  req, done = hdp_flush_for(dev)
  flush = wait_reg_mem(reg=req.addr[0], reg_done=done.addr[0], value=(m:=req.fields_mask('cp2')), mask=m, op=WAIT_REG_MEM_FUNCTION_EQ)
  return flush + acquire_mem(gc_for(dev))

def spi_config(dev:str, tracing:bool) -> list[sint]:
  return wreg(gc_for(dev).regSPI_CONFIG_CNTL, ps_pkr_priority_cntl=3, exp_priority_order=3, gpr_write_priority=0x2c688,
              enable_sqg_bop_events=int(tracing), enable_sqg_top_events=int(tracing))

### profiling: a kernel's slot holds its counters and trace until a synchronize reads them back

def pmc_on() -> bool: return PROFILE > 0 and PMC > 0
def sqtt_on() -> bool: return PROFILE > 0 and SQTT > 0
def prof_slots() -> int: return getenv("PROF_SLOTS", 32)
def prof_buf(dev:str, name:str, dtype:DType, size:int) -> UOp: return UOp.extern((size,), dtype, dev, name)
def prof_slot(dev:str, nth:int) -> UOp: return (prof_buf(dev, "prof_log", dtypes.uint64, 1 + prof_slots()).index(0).load() + nth) % prof_slots()

### PMC

def pmc_schedule(dev:str) -> list[tuple[PMCSample, AMDReg, int]]: # each counter's sample, select register and event
  t, gc, xccs, gfx9 = Device.target_for(dev), gc_for(dev), xccs_for(dev), gc_for(dev).version[0] == 9
  # validate counters: SQ for SIMD busy/instruction counts, LDS stats, GRBM for GPU cycles, L2 cache hits/misses
  counters, (l2, lds), end_off, sched = import_pmc(t.arch), ("TCC", "SQ") if gfx9 else ("GL2C", "SQC"), 0, []
  pmc_default = f"SQ_BUSY_CYCLES,SQ_INSTS_VALU,SQ_INSTS_SALU,{lds}_LDS_IDX_ACTIVE,{lds}_LDS_BANK_CONFLICT,GRBM_GUI_ACTIVE,{l2}_HIT,{l2}_MISS"
  block2pid:dict[str, itertools.count] = collections.defaultdict(itertools.count)
  for name in getenv("PMC_COUNTERS", pmc_default).split(","):
    if name not in counters: raise RuntimeError(f"PMC counter {name} is not supported. Available: {','.join(counters.keys())}")
    block, idx = counters[name]
    # sq block on gfx11+ goes down to wgps
    inst_cnt, se_cnt, sa_cnt, wgp_cnt = {"GRBM": (1, 1, 1, 1), "GL2C": (32, 1, 1, 1), "TCC": (16, 1, 1, 1),
      "SQ": (1, se_for(dev)) + ((1, 1) if gfx9 else (2, cus_for(dev, "cu_per_sa") // 2))}[block]
    end_off += (rec_size:=prod((xccs, inst_cnt, se_cnt, sa_cnt, wgp_cnt)) * 8)
    # gfx11+ and later require even-numbered SQ *_SELECT registers
    regsample = f'reg{block}_PERFCOUNTER{(pcid:=next(block2pid[block]))}'
    if (regsel:=getattr(gc, (f'reg{block}_PERFCOUNTER{(pcid*2) if not gfx9 and block=="SQ" else pcid}_SELECT'), None)) is None:
      raise RuntimeError(f'{block} is out of perfcounter registers: ({regsample} is not found)')
    sched.append((PMCSample(name, block, xccs, inst_cnt, se_cnt, sa_cnt, wgp_cnt, end_off-rec_size, rec_size, regsample), regsel, idx))
  return sched

def pmc_reset_counters(gc:AMDIP, en=True) -> list[sint]:
  perfmon = gc.regCP_PERFMON_CNTL if gc.version[0] <= 11 else gc.regCP_PERFMON_CNTL_1
  return set_grbm(gc) + wreg(perfmon, perfmon_state=0) + (wreg(perfmon, perfmon_state=1) if en else [])

def pmc_start(dev:str) -> list[sint]: # every submit
  gc = gc_for(dev)
  pkts = pmc_reset_counters(gc, en=False)
  pkts += wreg(gc.regSQ_PERFCOUNTER_CTRL, cs_en=1, ps_en=1, gs_en=1, hs_en=1, **({'vmid_mask':0xffff} if (gfx9:=gc.version[0] == 9) else {}))
  if not gfx9: pkts += wreg(gc.regSQ_PERFCOUNTER_CTRL2, force_en=1, vmid_en=0xffff)

  for smp, regsel, idx in pmc_schedule(dev):
    pkts += wreg(regsel, perf_sel=idx, **({'simd_mask':0xf, 'sqc_bank_mask':0xf, 'sqc_client_mask':0xf} if gfx9 and smp.block == "SQ" else {}))

  if gfx9: pkts += wreg(gc.regSQ_PERFCOUNTER_MASK, sh0_mask=0xffff, sh1_mask=0xffff)
  return pkts + wreg(gc.regCOMPUTE_PERFCOUNT_ENABLE, 1) + pmc_reset_counters(gc, en=True)

def pmc_read(devs:tuple[str, ...], slot:UOp) -> list[sint]:
  dev, gc, sched = devs[0], gc_for(devs[0]), pmc_schedule(devs[0])
  pmc_size, wgp_mask = sum(smp.size for smp, _, _ in sched), Device.target_for(dev).get("wgp_mask", -1)
  buf = prof_buf(dev, "pmc_buf", dtypes.uint8, pmc_size * prof_slots()).getaddr(devs) + slot * pmc_size
  pkts = set_grbm(gc) + wreg(gc.regCP_PERFMON_CNTL if gc.version[0] <= 11 else gc.regCP_PERFMON_CNTL_1, perfmon_state=1, perfmon_sample_enable=1)

  for smp, _, _ in sched:
    offset = itertools.count(smp.off, step=8)

    for xcc in range(smp.xcc):
      block = list[sint]()
      for inst, se_idx, sa_idx, wgp_idx in itertools.product(range(smp.inst), range(smp.se), range(smp.sa), range(smp.wgp)):
        loff = next(offset)
        if smp.wgp > 1 and not (wgp_mask >> ((se_idx * smp.sa + sa_idx) * smp.wgp + wgp_idx)) & 1: continue
        grbm = {'se':se_idx} | ({'sh':sa_idx, 'wgp':wgp_idx} if gc.version[0] != 9 else {})
        block += set_grbm(gc, **({'instance':inst} if smp.inst > 1 else grbm))

        # Copy counter to memory (src_sel = perf, dst_sel = tc_l2)
        lo, hi = getattr(gc, f'{smp.regsample}_LO'), getattr(gc, f'{smp.regsample}_HI', None)
        block += pkt3(pm4.PACKET3_COPY_DATA, (2 << 8) | 4, lo.addr[0], 0, buf + loff)
        if hi is not None: block += pkt3(pm4.PACKET3_COPY_DATA, (2 << 8) | 4, hi.addr[0], 0, buf + (loff + 4))
      pkts += pred_exec(xccs_for(dev), 1 << xcc, block)

  return pkts + pmc_reset_counters(gc, en=True)

### SQTT

def sqtt_config(gc:AMDIP, tracing:bool) -> list[sint]:
  trace_ctrl = {'rt_freq': import_soc(gc.version).SQ_TT_RT_FREQ_4096_CLK} if gc.version < (12,0,0) else {}
  return wreg(gc.regSQ_THREAD_TRACE_CTRL, draw_event_en=1, spi_stall_en=1, sq_stall_en=1, reg_at_hwm=2, hiwater=1, util_timer=1,
    mode=int(tracing), **trace_ctrl)

def sqtt_setup_exec(dev:str, xccs:int, info:ProgramInfo) -> list[sint]:
  if not SQTT_LIMIT_SE: return []
  gc, block = gc_for(dev), list[sint]()
  # Calculate number of CUs per SE to enable based on blocks count. 4 is maximum simd per CU, but on rdna we can trace only 1.
  cu_per_se = prod([x if isinstance(x, int) else 1 for x in info.global_size]) // ((cus_for(dev, "cu") // se_for(dev)) * 4)
  for i in range(8 if gc.version[0] != 9 else 4):
    if SQTT_LIMIT_SE > 1: mask = 1 if SQTT_ITRACE_SE_MASK.value & (1 << i) else 0 # only run unmasked shader engines
    else:
      sa_mask = (1 << (cus_for(dev, "cu_per_sa") // 2)) - 1
      cu_mask = (1 << (cu_per_se + (1 if i == 0 else 0))) - 1
      mask = lo32((cu_mask & sa_mask) | (cu_mask & (sa_mask << 16)) << 16)
    block += wreg(getattr(gc, f'regCOMPUTE_STATIC_THREAD_MGMT_SE{i}'), mask)
  return [w for xcc in range(xccs) for w in pred_exec(xccs, 1 << xcc, block)]

def sqtt_start(devs:tuple[str, ...], slot:UOp) -> list[sint]:
  dev, gc, slots, se_cnt = devs[0], gc_for(devs[0]), prof_slots(), se_for(devs[0])
  soc, pkts = import_soc(gc.version), mec_memory_barrier(dev)
  win, ses = (getenv("SQTT_BUFFER_SIZE", 256) << 20) // slots, se_cnt * xccs_for(dev)
  base = prof_buf(dev, "sqtt_buf", dtypes.uint8, win * slots * ses).getaddr(devs) + slot * win
  if gc.version[0] == 9:
    pkts += set_grbm(gc)
    pkts += wreg(gc.regSQ_THREAD_TRACE_MASK, simd_en=0xf, cu_sel=0, sq_stall_en=1, spi_stall_en=1, reg_stall_en=1, vm_id_mask=0)
    for se in range(ses):
      mask = (__SQTT_MISC:=1<<0) | (__SQTT_TIME:=1<<1) | (__SQTT_REG:=1<<2) | (__SQTT_WAVE_START:=1<<3) | (__SQTT_WAVE_END:=1<<6) \
           | (__SQTT_USERDATA:=1<<12) | (__SQTT_REG_CS:=1<<5) | (__SQTT_REG_CS_PRIV:=1<<15)
      if (SQTT_ITRACE_SE_MASK.value >> se) & 0b1: mask |= (__SQTTINST:=1<<10) | (__SQTT_INST_PC:=1<<11) | (__SQTT_ISSUE:=1<<13)

      buf0_lo, buf0_hi = [((base + se * slots * win) >> sh).cast(dtypes.uint32) for sh in (12, 44)]
      block = set_grbm(gc, se=se % se_cnt, sh=0)
      block += wreg(gc.regSQ_THREAD_TRACE_TOKEN_MASK, reg_mask=0xf, token_mask=mask)
      block += wreg(gc.regSQ_THREAD_TRACE_TOKEN_MASK2, inst_mask=0xffffffff)
      block += wreg(gc.regSQ_THREAD_TRACE_BASE, buf0_lo) + wreg(gc.regSQ_THREAD_TRACE_BASE2, buf0_hi)
      block += wreg(gc.regSQ_THREAD_TRACE_SIZE, size=win >> 12)
      block += wreg(gc.regSQ_THREAD_TRACE_CTRL, reset_buffer=1)
      block += wreg(gc.regSQ_THREAD_TRACE_MODE, mask_cs=1, autoflush_en=1, mode=1)
      pkts += pred_exec(xccs_for(dev), 1<<(se // se_cnt), block)
  else:
    pkts += spi_config(dev, tracing=True)
    # One buffer for one SE, mesa does it with a single buffer and ac_sqtt_get_data_offset, but this is simpler and should work just as well
    for se in range(ses):
      pkts += set_grbm(gc, se=se, sh=0)

      buf0_lo, buf0_hi = [((base + se * slots * win) >> sh).cast(dtypes.uint32) for sh in (12, 44)]
      if gc.version >= (12,0,0):
        pkts += wreg(gc.regSQ_THREAD_TRACE_BUF0_SIZE, size=win >> 12)
        pkts += wreg(gc.regSQ_THREAD_TRACE_BUF0_BASE_LO, buf0_lo)
        pkts += wreg(gc.regSQ_THREAD_TRACE_BUF0_BASE_HI, buf0_hi)
      else:
        pkts += wreg(gc.regSQ_THREAD_TRACE_BUF0_SIZE, gc.regSQ_THREAD_TRACE_BUF0_SIZE.encode(size=win >> 12) | buf0_hi)
        pkts += wreg(gc.regSQ_THREAD_TRACE_BUF0_BASE, buf0_lo)
      # NOTE: SQTT can only trace instructions on one simd per se, this selects the simd in first wgp in first sa.
      # For RGP to display instruction trace it has to see it on first SE. Howerver ACE/MEC/whatever does the dispatching starting with second se,
      # and on amdgpu/non-AM it also does weird things with dispatch order inside se: around 7 times out of 10 it starts from the last cu, but
      # sometimes not, especially if the kernel has more than one wavefront which means that kernels with small global size might get unlucky and
      # be dispatched on something else and not be seen in instruction tracing tab. You can force the wavefronts of a kernel to be dispatched on the
      # CUs you want to by disabling other CUs via bits in regCOMPUTE_STATIC_THREAD_MGMT_SE<x> and trace even kernels that only have one wavefront.
      # Use SQTT_SIMD_SEL to select which SIMD to trace (0-3). Memory ops show different InstOp values (0x2x vs 0x5x) based on SIMD.
      cs_wtype = (1 << 6) if gc.version >= (12,0,0) else soc.SQ_TT_WTYPE_INCLUDE_CS_BIT
      pkts += wreg(gc.regSQ_THREAD_TRACE_MASK, wtype_include=cs_wtype, simd_sel=SQTT_SIMD_SEL.value, wgp_sel=0, sa_sel=0)
      reg_include = soc.SQ_TT_TOKEN_MASK_SQDEC_BIT | soc.SQ_TT_TOKEN_MASK_SHDEC_BIT | soc.SQ_TT_TOKEN_MASK_GFXUDEC_BIT | \
                    soc.SQ_TT_TOKEN_MASK_COMP_BIT | soc.SQ_TT_TOKEN_MASK_CONTEXT_BIT
      token_exclude = SQTT_TOKEN_EXCLUDE.value | ((1 << soc.SQ_TT_TOKEN_EXCLUDE_PERF_SHIFT) if gc.version < (12,0,0) else 0)

      # disable instr tracing
      if not (SQTT_ITRACE_SE_MASK.value >> se) & 0b1:
        # gfx12 doesn't have enums with all fields, so it's hardcoded, but it's the same as gfx11.
        token_exclude |= (1 << soc.SQ_TT_TOKEN_EXCLUDE_VMEMEXEC_SHIFT | 1 << soc.SQ_TT_TOKEN_EXCLUDE_ALUEXEC_SHIFT | \
                          1 << soc.SQ_TT_TOKEN_EXCLUDE_VALUINST_SHIFT | 1 << soc.SQ_TT_TOKEN_EXCLUDE_IMMEDIATE_SHIFT | \
                          1 << soc.SQ_TT_TOKEN_EXCLUDE_INST_SHIFT) if gc.version < (12,0,0) else 0x927

      pkts += wreg(gc.regSQ_THREAD_TRACE_TOKEN_MASK, reg_include=reg_include, token_exclude=token_exclude, bop_events_token_include=1,
                   **({} if gc.version < (12,0,0) else {'exclude_barrier_wait': 1}))
      pkts += sqtt_config(gc, tracing=True)

  pkts += set_grbm(gc)
  if gc.version[0] != 9: pkts += wreg(gc.regCOMPUTE_THREAD_TRACE_ENABLE, 1)
  return pkts + mec_memory_barrier(dev)

# Magic values from src/amd/common/ac_sqtt.c:ac_sqtt_emit_stop and src/amd/common/ac_sqtt.c:ac_sqtt_emit_wait
def sqtt_stop(devs:tuple[str, ...], slot:UOp) -> list[sint]:
  dev, gc, se_cnt = devs[0], gc_for(devs[0]), se_for(devs[0])
  soc, pkts = import_soc(gc.version), mec_memory_barrier(dev) + set_grbm(gc)
  ses = se_cnt * xccs_for(dev)
  wptrs = prof_buf(dev, "sqtt_wptrs", dtypes.uint32, prof_slots() * ses).getaddr(devs) + slot * (ses * 4)

  # Start shutting everything down
  if gc.version[0] == 9: pkts += wreg(gc.regSQ_THREAD_TRACE_MODE, mask_cs=1, autoflush_en=1, mode=0)
  else:
    pkts += wreg(gc.regCOMPUTE_THREAD_TRACE_ENABLE, 0)
    pkts += pkt3(pm4.PACKET3_EVENT_WRITE, pm4.EVENT_TYPE(soc.THREAD_TRACE_FINISH) | pm4.EVENT_INDEX(0))

  # For each SE wait for finish to complete and copy regSQ_THREAD_TRACE_WPTR to know where in the buffer trace data ends
  for se in range(ses):
    block = set_grbm(gc, se=se % se_cnt, sh=0)
    regstatus = gc.regSQ_THREAD_TRACE_STATUS.addr[0] - (pm4.PACKET3_SET_UCONFIG_REG_START if gc.version[0] == 9 else 0)
    if gc.version[0] != 9:
      block += wait_reg_mem(reg=regstatus, mask=gc.regSQ_THREAD_TRACE_STATUS.fields_mask('finish_pending'), op=WAIT_REG_MEM_FUNCTION_EQ, value=0)
      block += sqtt_config(gc, tracing=False)
    block += wait_reg_mem(reg=regstatus, mask=gc.regSQ_THREAD_TRACE_STATUS.fields_mask('busy'), op=WAIT_REG_MEM_FUNCTION_EQ, value=0)
    block += pkt3(pm4.PACKET3_EVENT_WRITE, pm4.EVENT_TYPE(soc.CS_PARTIAL_FLUSH) | pm4.EVENT_INDEX(EVENT_INDEX_PARTIAL_FLUSH))

    # Copy WPTR to memory (src_sel = perf, dst_sel = tc_l2, wr_confirm = True)
    block += pkt3(pm4.PACKET3_COPY_DATA, 1 << 20 | 2 << 8 | 4, gc.regSQ_THREAD_TRACE_WPTR.addr[0], 0, wptrs + se * 4)
    pkts += pred_exec(xccs_for(dev), 1<<(se // se_cnt), block)

  pkts += set_grbm(gc)
  if gc.version[0] != 9: pkts += spi_config(dev, tracing=False)
  if SQTT_LIMIT_SE: # the cu masks stick, turn every cu back on
    for i in range(8 if gc.version[0] != 9 else 4): pkts += wreg(getattr(gc, f'regCOMPUTE_STATIC_THREAD_MGMT_SE{i}'), 0xffffffff)
  return pkts + mec_memory_barrier(dev)

### exec

def amd_kernargs(devs:tuple[str, ...], call:UOp, prg:UOp, data:AMDProgramData) -> UOp:
  if not data.kernargs_segment_size and not data.enable_dispatch_ptr: return UOp.const(0, dtypes.uint64) # no kernargs, nothing to point at
  args = get_call_kernel_args(call, prg, devs)
  words = pack_args(layout_args(args), data.kernargs_segment_size)
  if data.enable_dispatch_ptr: words += dispatch_packet(data, prg.arg.launch_dims(call))
  return UOp(Ops.LINEAR, src=tuple(words), arg="kernargs").getaddr(devs)

def mec_exec(ctx:MECCtx, call:UOp, prg:UOp) -> list[sint]:
  devs, dev, gc, xccs, pkts = ctx.devs, ctx.devs[0], ctx.gc, ctx.xccs, list[sint]()
  data, lib = amd_build_program(prg, devs)

  prog_addr = lib.getaddr(devs) + data.entry_point_offset
  args_addr = amd_kernargs(devs, call, prg, data)
  if data.private_segment_size or data.enable_private_segment_sgpr:
    scratch_addr = UOp.extern((data.private_segment_size,), dtypes.uint8, dev, "scratch").getaddr(devs)

  user_regs:list = []
  if data.enable_private_segment_sgpr: user_regs = [scratch_addr | (1 << 63), 0xffffffff, 0x20c14000]
  if data.enable_dispatch_ptr: user_regs += [args_addr + data.kernargs_segment_size]
  user_regs += [args_addr]

  dispatch_init = gc.regCOMPUTE_DISPATCH_INITIATOR.encode(
    **({'cs_w32_en': int(data.wave32)} if gc.version[0] != 9 else {}), force_start_at_000=1, compute_shader_en=1)
  if data.private_segment_size: # kernels share the scratch ring, each with its own TMPRING wave size
    pkts += mec_exec_barrier(ctx)
    pkts += wreg(gc.regCOMPUTE_TMPRING_SIZE, waves=waves_for(dev), wavesize=scratch_wavesize(dev, data.private_segment_size))
    for xcc_id in range(xccs): # architected flat scratch: each xcc gets its ring of waves. xccs are gfx9, its wave size is in 1024 bytes
      pkts += pred_exec(xccs, 1 << xcc_id, wreg(gc.regCOMPUTE_DISPATCH_SCRATCH_BASE_LO, scratch_addr >> 8))
      scratch_addr += waves_for(dev).cast(dtypes.uint64) * (scratch_wavesize(dev, data.private_segment_size) * 1024)
  if pmc_on() or sqtt_on():
    slot = prof_slot(dev, next(ctx.nth))
    if sqtt_on(): pkts += sqtt_start(devs, slot) + sqtt_setup_exec(dev, xccs, prg.arg)
  pkts += wreg(gc.regCOMPUTE_PGM_LO, prog_addr >> 8)
  pkts += wreg(gc.regCOMPUTE_PGM_RSRC1, data.rsrc1, data.rsrc2)
  pkts += wreg(gc.regCOMPUTE_PGM_RSRC3, data.rsrc3)
  pkts += wreg(gc.regCOMPUTE_RESTART_X, 0, 0, 0)
  pkts += wreg(gc.regCOMPUTE_USER_DATA_0, *user_regs)
  pkts += wreg(gc.regCOMPUTE_RESOURCE_LIMITS, gc.regCOMPUTE_RESOURCE_LIMITS.encode(waves_per_sh=getenv("WAVES_PER_SH")))
  global_size, local_size = prg.arg.launch_dims(call)
  pkts += wreg(gc.regCOMPUTE_START_X, 0, 0, 0, *local_size, 0, 0)
  pkts += pkt3(pm4.PACKET3_DISPATCH_DIRECT, *global_size, dispatch_init)
  if sqtt_on(): pkts += pkt3(pm4.PACKET3_EVENT_WRITE, pm4.EVENT_TYPE(import_soc(gc.version).THREAD_TRACE_MARKER) | pm4.EVENT_INDEX(0))
  if pmc_on() or sqtt_on():
    pkts += mec_exec_barrier(ctx)
    if pmc_on(): pkts += pmc_read(devs, slot)
    if sqtt_on(): pkts += sqtt_stop(devs, slot)
  return pkts

class MECCtx(NamedTuple): devs:tuple[str, ...]; gc:AMDIP; xccs:int; nth:Iterator[int] # noqa: E702

def mec_exec_barrier(ctx:MECCtx) -> list[sint]:
  pkts = pkt3(pm4.PACKET3_EVENT_WRITE, pm4.EVENT_TYPE(import_soc(ctx.gc.version).CS_PARTIAL_FLUSH) | pm4.EVENT_INDEX(EVENT_INDEX_PARTIAL_FLUSH))
  if ctx.xccs > 1: # xccs meet in the barrier program, a wave on each: once it ends every xcc is done and sees the memory of the others
    barrier = UOp.extern((0x1000,), dtypes.uint8, ctx.devs[0], "xcc_barrier_prog").getaddr(ctx.devs)
    pkts += wreg(ctx.gc.regCOMPUTE_PGM_LO, (barrier + 256) >> 8)
    pkts += wreg(ctx.gc.regCOMPUTE_PGM_RSRC1, 0, ctx.gc.regCOMPUTE_PGM_RSRC2.encode(user_sgpr=2))
    pkts += wreg(ctx.gc.regCOMPUTE_PGM_RSRC3, 0)
    pkts += wreg(ctx.gc.regCOMPUTE_USER_DATA_0, barrier)
    pkts += wreg(ctx.gc.regCOMPUTE_START_X, 0, 0, 0, 1, 1, 1, 0, 0)
    dispatch_init = ctx.gc.regCOMPUTE_DISPATCH_INITIATOR.encode(force_start_at_000=1, compute_shader_en=1)
    pkts += pkt3(pm4.PACKET3_DISPATCH_DIRECT, ctx.xccs, 1, 1, dispatch_init)
    pkts += pkt3(pm4.PACKET3_EVENT_WRITE, pm4.EVENT_TYPE(import_soc(ctx.gc.version).CS_PARTIAL_FLUSH) | pm4.EVENT_INDEX(EVENT_INDEX_PARTIAL_FLUSH))
  # invalidate once nothing runs. invalidating while an earlier kernel still runs sometimes gives the next kernel wrong results
  return pkts + acquire_mem(ctx.gc, gli=0, gl2=0)

def mec_release(ctx:MECCtx, address:UOp, value, data_sel:int, int_sel:int, cache_flush=False) -> list[sint]:
  barrier = mec_exec_barrier(ctx) if ctx.xccs > 1 else []
  return barrier + pred_exec(ctx.xccs, 0b1, release_mem(ctx.gc, address, value, data_sel, int_sel, cache_flush))

def mec_start(ctx:MECCtx) -> list[sint]:
  pkts = acquire_mem(ctx.gc, gli=0, gl2=0)
  if ctx.xccs > 1: # every xcc runs the ring and takes its thread groups of a dispatch. kfd leaves that unset on a pm4 queue
    pkts += wreg(ctx.gc.regCOMPUTE_TG_CHUNK_SIZE, 1)
    xcc_id = AMDReg("regCOMPUTE_CURRENT_LOGIC_XCC_ID", 0xe25, 0, {}, ctx.gc.bases)
    for xcc in range(ctx.xccs): pkts += pred_exec(ctx.xccs, 1 << xcc, wreg(xcc_id, xcc))
  return pkts + pmc_start(ctx.devs[0]) if pmc_on() else pkts

class MECRenderer(QueueRenderer):
  isel_matcher = PatternMatcher([
    (UPat(Ops.PARAM), mec_start),
    (UPat(Ops.CALL, src=(UPat(Ops.PROGRAM, name="prg"),), name="call", allow_any_len=True), mec_exec),
    (UPat(Ops.BARRIER, name="b"), lambda ctx, b: mec_memory_barrier(ctx.devs[0]) if b.arg == "system" else mec_exec_barrier(ctx)),
    (UPat.var("sig").after(UPat(Ops.RANGE, name="r")).index(UPat.const(0)).load(name="x").backedge(UPat.var("r"), UPat.var("x") < UPat.var("val")),
     lambda ctx, sig, x, r, val: wait_reg_mem(val.cast(dtypes.uint32), mem=sig.getaddr(ctx.devs))),
    (UPat.native("timestamp").call(UPat.var("sig")), lambda ctx, sig: mec_release(ctx, sig.getaddr(ctx.devs) + UOp.const(8, dtypes.uint64), 0,
     pm4.data_sel__mec_release_mem__send_gpu_clock_counter, pm4.int_sel__mec_release_mem__none)),
    (UPat.var("sig").index(UPat.const(0)).store(UPat.var("val")), lambda ctx, sig, val: mec_release(ctx, sig.getaddr(ctx.devs), val,
     pm4.data_sel__mec_release_mem__send_32_bit_low, pm4.int_sel__mec_release_mem__send_interrupt_after_write_confirm, cache_flush=True)),
  ])
  def ctx(self, q:UOp) -> MECCtx: return MECCtx((q.device,), gc_for(q.device), xccs_for(q.device), itertools.count())

def amd_compute_submit(s:UOp, q:UOp, renderer:type[QueueRenderer]=MECRenderer) -> UOp:
  dev, devs, cmdbuf, log = q.device, (q.device,), assemble(s, renderer), prof_buf(q.device, "prof_log", dtypes.uint64, 1 + prof_slots())
  prgs = [c.body for c in s.without_after.body.src if c.op is Ops.CALL and c.body.op is Ops.PROGRAM] if pmc_on() or sqtt_on() else []
  keys = [UOp.const(int.from_bytes(prg.key[:8], "little"), dtypes.uint64) for prg in prgs]
  profiled = [log.index(1 + prof_slot(dev, nth).cast(dtypes.int)).store(key) for nth, key in enumerate(keys)]
  if profiled: cmdbuf = cmdbuf.after(log.after(cmdbuf, *profiled).index(0).store(log.index(0).load() + len(profiled)))

  # the ring gets an indirect buffer packet: 4 dwords, put stays aligned so it never wraps mid packet
  blob = struct.pack("IIII", pm4.PACKET3(pm4.PACKET3_INDIRECT_BUFFER, 2), 0, 0, cmdbuf.max_numel() // 4 | pm4.INDIRECT_BUFFER_VALID)
  ib = UOp.alloc((16,), dtypes.uint8, device=host_of(dev), name=to_name("ib", q.arg.name))
  return amd_push(cmdbuf, patch(ib, [(4, cmdbuf.storage_base.getaddr(devs))], blob), *_queue_args(q))


@dataclass(frozen=True)
class AMDProgramData:
  entry_point_offset:int; rsrc1:int; rsrc2:int; rsrc3:int; wave32:bool # noqa: E702
  private_segment_size:int; group_segment_size:int; kernargs_segment_size:int # noqa: E702
  enable_dispatch_ptr:int; enable_private_segment_sgpr:int # noqa: E702

def amd_build_program(prg:UOp, devs:tuple[str, ...]) -> tuple[AMDProgramData, UOp]:
  data, image = _amd_program_image(devs[0], prg.src[3].arg)
  return data, patch(make_program(prg, len(image), devs[0]), [], image)

def _amd_program_image(dev:str, lib:bytes) -> tuple[AMDProgramData, bytes]:
  image, sections, relocs = elf_loader(lib)
  rodata = next(sh.header.sh_addr for sh in sections if sh.name == ".rodata")
  for off, sym, typ, addent in relocs:
    assert typ == 5, f"unknown AMD reloc {typ}"  # R_AMDGPU_REL64
    image[off:off+8] = struct.pack('<q', sym - off + addent)
  desc = amdgpu_kd.llvm_amdhsa_kernel_descriptor_t.from_buffer_copy(
    bytes(image[rodata:rodata+ctypes.sizeof(amdgpu_kd.llvm_amdhsa_kernel_descriptor_t)]))
  if (lds:=((desc.group_segment_fixed_size+511)//512)&0x1FF) > lds_for(dev)*1024//512:
    raise RuntimeError("Too many resources requested: group_segment_size")
  edp = desc.kernel_code_properties & hsa.AMD_KERNEL_CODE_PROPERTIES_ENABLE_SGPR_DISPATCH_PTR

  data = AMDProgramData(entry_point_offset=rodata + desc.kernel_code_entry_byte_offset,
    rsrc1=desc.compute_pgm_rsrc1 | ((1<<20) if gc_for(dev).version[0]==11 else 0),  # priv=1 on gfx11 for cwsr
    rsrc2=desc.compute_pgm_rsrc2 | (lds<<15), rsrc3=desc.compute_pgm_rsrc3, wave32=bool(desc.kernel_code_properties & 0x400),
    private_segment_size=desc.private_segment_fixed_size,
    group_segment_size=desc.group_segment_fixed_size, kernargs_segment_size=desc.kernarg_size, enable_dispatch_ptr=edp,
    enable_private_segment_sgpr=desc.kernel_code_properties & hsa.AMD_KERNEL_CODE_PROPERTIES_ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER)
  return data, bytes(image).ljust(round_up(len(image), 4), b"\x00") # the program is uploaded as whole dwords

# *****************
# SDMA

class SDMACtx(NamedTuple): devs:tuple[str, ...]; gc:AMDIP; sdma:Any # noqa: E702

def sdma_copy(ctx:SDMACtx, dst:UOp, src:UOp, size:int) -> list[sint]:
  op, pkts = ctx.sdma.SDMA_OP_COPY | ctx.sdma.SDMA_PKT_COPY_LINEAR_HEADER_SUB_OP(ctx.sdma.SDMA_SUBOP_COPY_LINEAR), list[sint]()
  for off in range(0, size, SDMA_MAX_COPY):
    addrs = [b.getaddr(ctx.devs) + UOp.const(off, dtypes.uint64) if off else b.getaddr(ctx.devs) for b in (src, dst)]
    pkts += [op, min(size - off, SDMA_MAX_COPY) - 1, 0, *addrs]
  return pkts

def sdma_memory_barrier(ctx:SDMACtx) -> list[sint]:
  (req, done), sdma = hdp_flush_for(ctx.devs[0]), ctx.sdma
  op = sdma.SDMA_OP_POLL_REGMEM | sdma.SDMA_PKT_POLL_REGMEM_HEADER_HDP_FLUSH(1) | sdma.SDMA_PKT_POLL_REGMEM_HEADER_FUNC(WAIT_REG_MEM_FUNCTION_EQ)
  retry = sdma.SDMA_PKT_POLL_REGMEM_DW5_INTERVAL(10) | sdma.SDMA_PKT_POLL_REGMEM_DW5_RETRY_COUNT(0xfff)
  return [op, done.addr[0] << 2, req.addr[0] << 2, m:=req.fields_mask('sdma0'), m, retry]

def sdma_wait(ctx:SDMACtx, sig:UOp, val:UOp) -> list[sint]:
  sdma, mask = ctx.sdma, (1 << 8 * min(val.dtype.itemsize, 4)) - 1
  op = sdma.SDMA_OP_POLL_REGMEM | sdma.SDMA_PKT_POLL_REGMEM_HEADER_FUNC(WAIT_REG_MEM_FUNCTION_GEQ) | sdma.SDMA_PKT_POLL_REGMEM_HEADER_MEM_POLL(1)
  retry = sdma.SDMA_PKT_POLL_REGMEM_DW5_INTERVAL(4) | sdma.SDMA_PKT_POLL_REGMEM_DW5_RETRY_COUNT(0xfff)
  return [op, sig.getaddr(ctx.devs), val.cast(dtypes.uint32), mask, retry]

def sdma_timestamp(ctx:SDMACtx, sig:UOp) -> list[sint]:
  op = ctx.sdma.SDMA_OP_TIMESTAMP | ctx.sdma.SDMA_PKT_TIMESTAMP_GET_HEADER_SUB_OP(ctx.sdma.SDMA_SUBOP_TIMESTAMP_GET_GLOBAL)
  return [op, sig.getaddr(ctx.devs) + UOp.const(8, dtypes.uint64)]

def sdma_signal(ctx:SDMACtx, sig:UOp, val:UOp) -> list[sint]:
  op = ctx.sdma.SDMA_OP_FENCE | (ctx.sdma.SDMA_PKT_FENCE_HEADER_MTYPE(3) if ctx.gc.version[0] != 9 else 0)
  return [op, sig.getaddr(ctx.devs), val.cast(dtypes.uint32), ctx.sdma.SDMA_OP_TRAP, 0]

class SDMARenderer(QueueRenderer):
  isel_matcher = PatternMatcher([
    (UPat(Ops.CALL, src=(UPat(Ops.STORE, name="st"), UPat(name="dst"), UPat(name="src")), allow_any_len=True),
     lambda ctx, st, dst, src: sdma_copy(ctx, dst, src, st.src[1].max_numel() * st.src[1].dtype.itemsize)),
    (UPat(Ops.BARRIER, arg="system"), sdma_memory_barrier),
    (UPat.var("sig").after(UPat(Ops.RANGE, name="r")).index(UPat.const(0)).load(name="x").backedge(UPat.var("r"), UPat.var("x") < UPat.var("val")),
     lambda ctx, sig, x, r, val: sdma_wait(ctx, sig, val)),
    (UPat.native("timestamp").call(UPat.var("sig")), sdma_timestamp),
    (UPat.var("sig").index(UPat.const(0)).store(UPat.var("val")), sdma_signal),
  ])
  def ctx(self, q:UOp) -> SDMACtx:
    return SDMACtx((q.device,), gc:=gc_for(q.device), import_module("sdma", (4, 0, 0) if gc.version[0] == 9 else (6, 0, 0)))

@uopfunc
def amd_sdma_push(cmdbuf:UOp, ring:UOp, wptr:UOp, doorbell:UOp, put:UOp) -> UOp:
  # a command buffer is in one piece in the ring: one that does not fit before the end starts at 0, the tail is zeros. put is in bytes
  rs, size, p = ring.max_numel() * 4, cmdbuf.max_numel(), put.index(0).load()
  if size > rs: raise RuntimeError(f"SDMA command buffer ({size} bytes) exceeds ring size ({rs} bytes)")
  tail = (p % rs).cast(dtypes.int)
  fits = (size <= rs - tail).cast(dtypes.int)
  start, pad = fits * tail, (1 - fits) * (rs - tail)
  zeros = UOp.ccall(libc.memset, ring.after(cmdbuf).index(tail // 4), 0, pad.cast(dtypes.uint64))
  copy = UOp.ccall(libc.memcpy, ring.after(zeros).index(start // 4), cmdbuf.bitcast(dtypes.uint32).index(0), UOp.const(size, dtypes.uint64))
  w = put.after(wptr.after(copy).index(0).store(nxt:=p + (pad + size).cast(p.dtype)).barrier()).index(0).store(nxt)
  return UOp.sink(doorbell.after(w).index(0).store(nxt))

# *****************
# the gpu of a pci device: am boots it, python and the programs of am share its state

class PCIIface:
  host_size, host_paddrs, copy = HOST_SIZE, staticmethod(host_paddrs), 1

  def __init__(self, dev:AMDDevice, dev_id:int):
    gpus = pci_list(0x1002, tuple(PCI_IDS))
    self.count, (self.name, pci_id) = len(gpus), gpus[dev_id]
    self.arch, self.host_dev = DEV.target("AMD").arch or PCI_IDS[pci_id], Device.canonicalize(f"{host_of()}:{dev_id}")

    # the memory of the gpu, and its state: python and the programs share it
    cfg, self.bars = pci_open(self.name)
    state = Buffer(host_of(), sz:=ctypes.sizeof(State), initial_value=bytes(sz))
    self.state = State.from_address(state.host.addr)

    # what the programs link to
    Compiled.link_bufs[to_name(self.host_dev, "am_state")] = state
    Compiled.link_bufs[to_name(self.host_dev, "am_vram")] = self.bars[0]
    Compiled.link_bufs[to_name(self.host_dev, "am_mmio")] = self.bars[5]

    # boot
    self.state.cfg, self.state.force_reset = cfg, getenv("AM_RESET", 0) == 1
    self.run(am_init)

  def run(self, fn:Callable[..., UOp], *args): # a program of am, on this gpu
    run_linear(host_link(fn(state_for(self.host_dev), self.arch, *args)), update_stats=False)
    err, self.state.err = self.state.err, 0
    if err: raise RuntimeError(f"am {self.name}: {self.state.err_msg.decode()}")

  def create_queue(self, ring:Buffer, gart:Buffer, rptr:int, wptr:int, eop:Buffer|None, idx:int) -> Buffer: # its doorbell. sdma has no eop
    args = (ring._buf, ring.nbytes, gart._buf + rptr, gart._buf + wptr)
    if eop is None: self.run(sdma_setup_ring, *args, idx)
    else: self.run(gfx_setup_ring, *args, eop._buf, eop.nbytes, idx)
    doorbell = am.AMDGPU_NAVI10_DOORBELL_sDMA_ENGINE0 + idx * 0xA if eop is None else am.AMDGPU_NAVI10_DOORBELL_MEC_RING0
    return self.bars[2].view(8, doorbell * 8).ensure_allocated()

  def sleep(self, timeout:int):
    ih_interrupt_handler(self)
    if self.state.fault: raise RuntimeError("Device is in error state")

  def device_fini(self):
    ih_interrupt_handler(self)
    self.run(am_fini)

# the gpu behind a usb controller: am runs on the 8051, a block at a time

class USBIface(PCIIface):
  host_size, copy = 2 << 20, 0 # kernels copy, its sdma is not used

  def host_paddrs(self, addr:int, size:int) -> list[int]: return list(range(addr, addr + size, 0x1000))

  def __init__(self, dev:AMDDevice, dev_id:int):
    self.count, self.host = 1, Device.canonicalize(f"ASM24:{dev_id}")
    self.name, node = self.host, Device[self.host]
    self.bars, pci_id = usb_open(self.host, cfg:=4) # the fd of its config space is its bus
    dev.error_state = node.error_state
    self.arch = DEV.target("AMD").arch or PCI_IDS[pci_id]

    self.state = State.from_buffer(bytearray(sz:=ctypes.sizeof(State)))
    linked = {"am_vram": self.bars[0], "am_mmio": self.bars[5]}
    Compiled.link_bufs |= {to_name(self.host, name): buf for name, buf in linked.items()}
    self.node_state = cast(Buffer, Compiled.link_bufs.setdefault(to_name(self.host, "am_state"), Buffer(self.host, sz))) # programs stay linked to it

    # the 8051 has no room for the firmware of the gpu: it is in vram, past what a boot uses
    self.state.cfg, self.state.force_reset = cfg, getenv("AM_RESET", 0) == 1
    self.vram, node.allocator.gpu = TLSFAllocator(16 << 20, base=256 << 20), self
    self.run(am_init_state)
    full, rest = am_init_blocks(self.arch)
    # all are built before one compiles: that moves the numbers of the loops, and their cache keys
    steps = [(init_hw, init_hw(state_for(self.host), self.arch, *args)) for init_hw, *args in ([] if self.state.partial else full) + rest]
    for init_hw, program in steps:
      self.run_program(program)
      if init_hw is am_reset: # a reset takes the bars, and ends the copies of a killed process
        libusb.libusb_set_interface_alt_setting(node.handle, 0, 0)
        usb_open(self.host, cfg)

  def run(self, fn:Callable[..., UOp], *args): self.run_program(fn(state_for(self.host), self.arch, *args))

  def run_program(self, program:UOp):
    self.node_state.host[:] = bytes(self.state)
    run_linear(host_link(program), update_stats=False)
    ctypes.memmove(ctypes.addressof(self.state), self.node_state.host[:], ctypes.sizeof(State))
    err, self.state.err = self.state.err, 0
    if err: raise RuntimeError(f"am {self.name}: {self.state.err_msg.decode()}")

# *****************
# the device: its memory is planned here

class AMDAllocator(Allocator['AMDDevice']):
  def __init__(self, dev:AMDDevice):
    super().__init__(dev)
    dev.iface.vram, self.host_ptes = gmc_init_pages(dev.iface)
    self.window = TLSFAllocator(dev.iface.host_size, base=HOST, block_size=0x1000)

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    paddr = self.dev.iface.vram.alloc(size:=round_up(size, 0x1000))
    return BufferStorage(VRAM[options.uncached] + paddr, paddr, self.dev.iface.bars[0].host.view(paddr, size))

  def _free(self, storage:BufferStorage, options:BufferSpec):
    self.dev.synchronize()
    self.dev.iface.vram.free(storage.meta)

  def _map(self, buf:Buffer) -> BufferStorage: # host memory, where the cpu has it
    iface = self.dev.iface
    if buf._buf % 0x1000: raise RuntimeError("Host mapping requires a page-aligned address")
    flags = gmc_pte(iface.arch, 0, am.AMDGPU_VM_PTB, 0, system=True, uncached=True, snooped=True)
    ptes = array.array('Q', [paddr | flags for paddr in iface.host_paddrs(buf._buf, round_up(buf.nbytes, 0x1000))])
    self.write_ptes(va:=self.window.alloc(len(ptes) * 0x1000), ptes)
    return BufferStorage(va, len(ptes))

  def _unmap(self, mapping:BufferStorage):
    self.write_ptes(mapping.buf, array.array('Q', bytes(mapping.meta * 8)))
    self.dev.iface.run(gmc_flush_tlb)
    self.window.free(mapping.buf)

  def write_ptes(self, va:int, ptes:array.array): # one write, whatever the size
    self.dev.iface.bars[0].host.view(self.host_ptes + (va - HOST) // 0x1000 * 8, len(ptes) * 8, fmt='Q')[:] = ptes

@dataclass(frozen=True)
class AMDQueue: ring:Buffer; write_ptr:Buffer; doorbell:Buffer; put_value:Buffer; eop:Buffer|None # noqa: E702

def _mock(iface, name=None): return type(name or f"MOCK{iface.__name__}", (iface,), {})

class AMDDevice(Compiled):
  renderers = [HIPRenderer, AMDLLVMRenderer, HIPCCRenderer]
  ifaces = [PCIIface, USBIface, _mock(PCIIface)]
  timestamp_divider = 100.0  # AMD GPU clock: ticks/us
  sleep_timeout_ms = 200

  def __init__(self, device:str=""):
    self.iface = self._select_iface(device)
    super().__init__(device, AMDAllocator(self), None, arch=(arch:=self.iface.arch), props=CUS[arch] | {"copy": self.iface.copy})

    # the ring and its pointers are made when a program first links them
    names, queues = ("ring", "write_ptr", "doorbell", "put_value"), ("COMPUTE:0", *[f"COPY:{i}" for i in range(len(ips_for(arch, "sdma")))])
    Compiled.link_bufs |= {to_name(self.device, n, q): lambda b, n=n, q=q: getattr(self.queue(q), n) for q in queues for n in names}
    waves = (32 * self.props["cu"] // (self.props["se"] if not arch.startswith("gfx9") else 1)) & 0xfff
    Compiled.link_bufs |= {to_name(self.device, "waves"): waves, to_name(self.device, "scratch"): lambda b: self.scratch_buffer(b.max_numel())}
    Compiled.link_bufs |= {to_name(self.device, "xcc_barrier_prog"): lambda b: self.xcc_barrier_prog}

    self.pmc_enabled, self.sqtt_enabled, self.prof_slots, self.prof_read = pmc_on(), sqtt_on(), prof_slots(), 0
    self.sqtt_win = (getenv("SQTT_BUFFER_SIZE", 256) << 20) // self.prof_slots # mb, per shader engine
    Compiled.link_bufs |= {to_name(self.device, n): lambda b, n=n: getattr(self, n) for n in ("prof_log", "pmc_buf", "sqtt_buf", "sqtt_wptrs")}

  def on_device_hang(self): pass # synchronize raises what failed

  @functools.cache
  def queue(self, name:str) -> AMDQueue:
    rptr, wptr = (getattr(hsa.amd_queue_t, f"{x}_dispatch_id").offset for x in ("read", "write"))
    spec = BufferSpec(uncached=True, cpu_access=True)
    ring = Buffer(self.device, RING_SIZE, options=spec, preallocate=True)
    gart = Buffer(self.device, 0x100, options=spec, initial_value=bytes(0x100))
    eop = Buffer(self.device, 0x1000, preallocate=True) if name.startswith("COMPUTE") else None
    doorbell = self.iface.create_queue(ring, gart, rptr, wptr, eop, int(name.split(":")[1]))
    return AMDQueue(ring, gart.view(8, wptr).ensure_allocated(), doorbell, Buffer(host_of(self.device), 8, initial_value=bytes(8)), eop)

  @functools.cached_property
  def xcc_barrier_prog(self) -> Buffer: # a count, and at 256 the program: a wave flushes its l2, counts in and spins until all xccs did
    from tinygrad.runtime.autogen.amd.cdna import ins
    from tinygrad.renderer.amd.dsl import v, s
    enter = [ins.buffer_wbl2(sc0=1, sc1=1), ins.s_waitcnt(0x0f70), ins.v_mov_b32_e32(v[0], 0), ins.v_mov_b32_e32(v[1], 1)]
    enter += [ins.global_atomic_add(vdst=v[1], addr=v[0], data=v[1], saddr=s[0:1], sc0=1, sc1=1), ins.buffer_inv(sc0=1, sc1=1), ins.s_waitcnt(0x0f70)]
    # the count leaves the block of xccs it was in once every xcc counted in
    spin = [ins.global_load_dword(vdst=v[2], addr=v[0], saddr=s[0:1], sc0=1, sc1=1), ins.s_waitcnt(0x0f70), ins.v_xor_b32_e32(v[2], v[2], v[1])]
    spin += [ins.v_cmp_gt_u32_e32(xccs_for(self.device), v[2]), ins.s_cbranch_vccnz(-6 & 0xffff), ins.s_endpgm()]
    image = bytes(256) + b"".join(i.to_bytes() for i in enter + spin)
    return Buffer(self.device, 0x1000, options=BufferSpec(nolru=True, cpu_access=True), initial_value=image.ljust(0x1000, b"\0"))

  def scratch_buffer(self, private_segment_size:int) -> Buffer: # one for every kernel: it grows to the largest private segment
    if getattr(self, "scratch_psize", 0) < (psize:=max(private_segment_size, 128)):
      size_per_thread = round_up(psize, (256 if not self.arch.startswith("gfx9") else 1024) // 64) # a wave is 64 lanes
      size = size_per_thread * 64 * 32 * self.props["cu"] * xccs_for(self.device)
      self.scratch, self.scratch_psize = Buffer(self.device, size, options=BufferSpec(nolru=True), preallocate=True), psize
    return self.scratch

  def _prof_buffer(self, size:int, dtype, uncached:bool=True) -> Buffer:
    spec = BufferSpec(nolru=True, uncached=uncached, cpu_access=True)
    return Buffer(self.device, nbytes:=size * dtype.itemsize, options=spec, initial_value=bytes(nbytes))

  @functools.cached_property
  def prof_log(self) -> Buffer: return self._prof_buffer(1 + self.prof_slots, dtypes.uint64)
  @functools.cached_property
  def pmc_sched(self) -> list[PMCSample]: return [smp for smp, _, _ in pmc_schedule(self.device)]
  @property
  def pmc_size(self) -> int: return self.pmc_sched[-1].off + self.pmc_sched[-1].size
  @functools.cached_property
  def pmc_buf(self) -> Buffer: return self._prof_buffer(self.pmc_size * self.prof_slots, dtypes.uint8)
  @functools.cached_property
  def sqtt_ses(self) -> int: return se_for(self.device) * xccs_for(self.device)
  @functools.cached_property
  def sqtt_buf(self) -> Buffer: return self._prof_buffer(self.sqtt_win * self.prof_slots * self.sqtt_ses, dtypes.uint8, uncached=False)
  @functools.cached_property
  def sqtt_wptrs(self) -> Buffer: return self._prof_buffer(self.prof_slots * self.sqtt_ses, dtypes.uint32)

  def sqtt_trace(self, slot:int, se:int) -> bytes:
    off, gc = (se * self.prof_slots + slot) * self.sqtt_win, gc_for(self.device)
    wptr = (self.sqtt_wptrs.host.view(fmt='I')[slot * self.sqtt_ses + se] & 0x1FFFFFFF) * 32
    if gc.version[:2] == (11, 0): wptr -= (((self.sqtt_buf._buf + off) // 32) & 0x1FFFFFFF) * 32
    assert 0 <= wptr <= self.sqtt_win, f"{wptr} > {self.sqtt_win}, should never happen"
    if wptr >= self.sqtt_win - 32: # the wptr stops at the last dword when the window overflows
      print(colored(f"{self.device}: Warning: SQTT buffer is full (SE {se})! Increase SQTT buffer with SQTT_BUFFER_SIZE=X (in MB)", "yellow"))
    blob = bytes(self.sqtt_buf.host.view(fmt='B')[off:off + wptr])
    return (struct.pack('<Q', 0x11 | (4 << 13) | (0xf << 16) | (se << 24)) + blob) if gc.version[0] == 9 else blob

  def collect_prof(self):
    if self.pmc_enabled or self.sqtt_enabled:
      log = self.prof_log.host.view(fmt='Q')
      if (lost:=log[0] - self.prof_read - self.prof_slots) > 0:
        print(colored(f"{self.device}: Warning: {lost} kernel profiles were overwritten: synchronize more often or raise PROF_SLOTS", "yellow"))
      for k in range(max(self.prof_read, log[0] - self.prof_slots), log[0]):
        slot, tag = k % self.prof_slots, log[1 + k % self.prof_slots]
        if self.pmc_enabled:
          blob = bytes(self.pmc_buf.host.view(fmt='B')[slot * self.pmc_size:(slot + 1) * self.pmc_size])
          Compiled.profile_events.append(ProfilePMCEvent(self.device, tag, self.pmc_sched, blob, k))
        for se in range(self.sqtt_ses if self.sqtt_enabled else 0):
          itrace = bool((SQTT_ITRACE_SE_MASK.value >> se) & 1)
          Compiled.profile_events.append(ProfileSQTTEvent(self.device, tag, se, self.sqtt_trace(slot, se), itrace, k))
      self.prof_read = log[0]
    super().collect_prof()

Compiled.pm_encode += PatternMatcher([
  (UPat.sink(arg=KernelInfo("amd_compute_submit")).call(UPat(name="q")).after(allow_any_len=True, name="s"), amd_compute_submit),
  (UPat.sink(arg=KernelInfo("amd_copy_submit")).call(UPat(name="q")).after(allow_any_len=True, name="s"),
   lambda s, q: amd_sdma_push(assemble(s, SDMARenderer, host_of(q.device)), *_queue_args(q))),
])
