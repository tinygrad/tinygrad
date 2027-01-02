import ctypes, pickle, unittest
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from tinygrad import Context, Device, Tensor
from tinygrad.device import ProfileProgramEvent
from tinygrad.helpers import DEV, ProfileRangeEvent
from tinygrad.renderer.amd.dsl import Inst, v, s, EXEC_LO, NULL
from tinygrad.renderer.amd.sqtt import (decode, map_insts, InstOp, AluSrc, WAVESTART, WAVEEND, WAVERDY, INST, VALUINST,
  IMMEDIATE, IMMEDIATE_MASK, ALUEXEC, VMEMEXEC, LAYOUT_HEADER, REG)
from tinygrad.runtime.autogen.amd.rdna3 import ins as r3
from tinygrad.runtime.ops_amd import ProfileSQTTEvent
from tinygrad.uop.ops import UOp, Ops, KernelInfo
from tinygrad.viz.serve import amd_decode, get_elf_section, sqtt_timeline, load_amd_counters, VizData
from test.amd.test_sqtt_profiler import custom_asm, save_sqtt
from test.amd.test_sqttmap import needs_rocprof
from test.mockgpu.amd.emu import run_asm
from test.mockgpu.amd.sqtt import classify_inst, lds_bank_cycles, cu_schedule, simulate_cu, simulate_dispatch, encode_sqtt, unpack_trace

EXAMPLES_DIR = Path(__file__).parents[2] / "extra/sqtt/examples/gfx1100"
CORE = (WAVESTART, WAVEEND, WAVERDY, INST, VALUINST, IMMEDIATE, IMMEDIATE_MASK, ALUEXEC, VMEMEXEC)
def _sig(blob:bytes) -> list[tuple[int, str]]:
  tag = {INST: lambda p: f"INST:{p.op.name}", ALUEXEC: lambda p: f"ALUEXEC:{p.src.name}", VMEMEXEC: lambda p: f"VMEMEXEC:{p.src.name}"}
  return [(p._time, tag[type(p)](p) if type(p) in tag else type(p).__name__) for p in decode(blob) if isinstance(p, CORE)]
def _sim1(insts:Mapping[int, Inst], addrs:dict[int, tuple[int, ...]]|None=None, simd_sel:int=0) -> list[tuple]:
  return simulate_cu(insts, [(0, 0, 0, [(pc, False, 0xffffffff, (addrs or {}).get(pc)) for pc in sorted(insts)])], simd_sel=simd_sel)

def _run_hw_pickle_e2e(name:str):
  e0, e1 = (pickle.loads((EXAMPLES_DIR / f"profile_{name}_run_{r}.pkl").read_bytes()) for r in (0, 1))
  prg = next(e for e in e0 if type(e).__name__ == "ProfileProgramEvent")
  text = get_elf_section(prg.lib, ".text")
  sq0, sq1 = ([e for e in ev if type(e).__name__ == "ProfileSQTTEvent"] for ev in (e0, e1))
  se = max(range(len(sq0)), key=lambda i: sum(isinstance(p, CORE) for p in decode(sq0[i].blob)))
  b0, b1 = sq0[se].blob, sq1[se].blob
  pk0 = list(decode(b0))
  simd_sel = next(p.simd for p in pk0 if isinstance(p, LAYOUT_HEADER))
  sh = {p.subop: p.val32 for p in pk0 if isinstance(p, REG) and p.hi_byte == 0x82}
  # gemm example was captured with a 32x32x1 dispatch grid (REG packets only record local size)
  lc, gl = (sh.get(7, 1), sh.get(8, 1), sh.get(9, 1)), ((32, 32, 1) if name == "gemm" else (1, 1, 1))
  code_buf, out_f = ctypes.create_string_buffer(text.content), (ctypes.c_float * 1024)()
  a_f, arg_raw = (ctypes.c_float * 1024)(*([1.0] * 1024)), ctypes.create_string_buffer(128)
  args = (ctypes.c_uint64 * 3).from_address((ctypes.addressof(arg_raw) + 63) & ~63)
  args[:] = [ctypes.addressof(out_f), ctypes.addressof(a_f), ctypes.addressof(a_f)]
  trace_out:list = []
  run_asm(ctypes.addressof(code_buf), len(text.content), *gl, *lc, ctypes.addressof(args), rsrc2=sh.get(19, 0x84), arch="rdna3",
          name=name, trace_out=trace_out, trace_wg_stride=48, trace_max_wgs=2 * max(1, 32 // max(1, (lc[0] * lc[1] * lc[2] + 31) // 32)))
  evs = simulate_dispatch(text.content, gl, lc, trace_out, total_cus=48, simd_sel=simd_sel, base_t=200, cu=0)
  return prg, b0, b1, encode_sqtt(evs, simd_sel=simd_sel), out_f

class TestSQTTEmu(unittest.TestCase):
  def test_hw_empty_plus_sync(self):
    for name in ("empty", "plus", "sync"):
      prg, b0, b1, blob, out_f = _run_hw_pickle_e2e(name)
      s_em, s_0 = _sig(blob), _sig(b0)
      self.assertEqual(Counter(x[1] for x in s_em), Counter(x[1] for x in s_0), f"{name} packet mismatch")
      self.assertGreater(len(list(sqtt_timeline(blob, prg.lib, "gfx1100"))), 0)
      if name == "plus":
        self.assertEqual([out_f[i] for i in range(3)], [2.0, 2.0, 2.0])
        i0, i1 = [i for i, x in enumerate(s_0) if x[1] == "IMMEDIATE"][-1], next(i for i, x in enumerate(s_0) if x[1] == "INST:SGMEM_WR_2")
        self.assertEqual([s_em[i][0] - s_em[i0][0] for i in range(i0, i1 + 1)], [s_0[i][0] - s_0[i0][0] for i in range(i0, i1 + 1)])
      if name == "sync":
        i0, i1 = next(i for i, x in enumerate(s_0) if x[1] == "IMMEDIATE"), max(i for i, x in enumerate(s_0) if x[1].startswith("VMEMEXEC"))
        e0, em = ([s[i][0] - s[i0][0] for i in range(i0, i1 + 1)] for s in (s_0, s_em))
        self.assertEqual(e0[-1], (s_1 := _sig(b1))[i1][0] - s_1[i0][0])
        self.assertTrue(abs(em[-1] - e0[-1]) <= 1 and sum(abs(a - b) for a, b in zip(em, e0)) / len(e0) <= 2.0)

  def test_hw_call(self):
    e0 = pickle.loads((EXAMPLES_DIR / "profile_call_run_0.pkl").read_bytes())
    prg0 = next(e for e in e0 if type(e).__name__ == "ProfileProgramEvent")
    sq0 = max((e for e in e0 if type(e).__name__ == "ProfileSQTTEvent"), key=lambda e: sum(isinstance(p, CORE) for p in decode(e.blob)))
    self.assertEqual(sum(isinstance(p, INST) and p.op is InstOp.CALL for p in decode(sq0.blob)), 4)
    dec = amd_decode((txt := get_elf_section(prg0.lib, ".text")).content, "rdna3", txt.header.sh_addr)
    call_evs = simulate_cu(dec, [(0, 0, 0, [(pc, False, 0xffffffff, None) for pc in (0x100, 0x108, 0x10c, 0x128, 0x12c)])], simd_sel=0, base_t=200)
    call_ts = [t for t, c, kw in call_evs if c is INST and kw["op"] is InstOp.CALL]
    tl = [e for e in sqtt_timeline(encode_sqtt(call_evs, simd_sel=0), prg0.lib, "gfx1100") if isinstance(e, ProfileRangeEvent)]
    self.assertEqual((len(call_ts), call_ts[1] - call_ts[0], sum("SALU" in e.device for e in tl)), (2, 28, 3))

  def test_hw_gemm(self):
    prg, b0, b1, blob, out_f = _run_hw_pickle_e2e("gemm")
    self.assertEqual([out_f[0], out_f[1]], [32.0, 32.0])
    pk_em, pk_b0 = list(decode(blob)), list(decode(b0))
    def cnt(pks):
      return (Counter(p.op.name for p in pks if isinstance(p, INST)), sum(isinstance(p, VALUINST) for p in pks),
              sum(isinstance(p, VMEMEXEC) for p in pks), sum(2 if p.src is AluSrc.VALU_SALU else 1 for p in pks if isinstance(p, ALUEXEC)),
              sum(1 if isinstance(p, IMMEDIATE) else p.mask.bit_count() for p in pks if isinstance(p, (IMMEDIATE, IMMEDIATE_MASK))))
    self.assertEqual((cnt(pk_em), sum(isinstance(p, WAVESTART) for p in pk_em)), (cnt(pk_b0), sum(isinstance(p, WAVEEND) for p in pk_em)))
    dec = amd_decode((txt := get_elf_section(prg.lib, ".text")).content, "rdna3", txt.header.sh_addr)
    st_pc = min(p for p, i in dec.items() if isinstance(i, r3.GLOBAL) and "STORE" in i.op_name)
    lo_pc = min(p for p, i in dec.items() if isinstance(i, r3.DS))
    hi_pc = max(p for p, i in dec.items() if p < st_pc and isinstance(i, (r3.VOP2, r3.VOP3, r3.VOPD)))
    def wave_ranges(bl):
      byw:dict[int, dict[int, int]] = {}
      for p, info in map_insts(bl, prg.lib, "gfx1100"):
        if info is not None and lo_pc <= info.pc <= hi_pc: byw.setdefault(info.wave, {})[info.pc] = p._time
      return {w: {pc: t - d[min(d)] for pc, t in sorted(d.items())} for w, d in sorted(byw.items())}
    t0, te = wave_ranges(b0), wave_ranges(blob)
    self.assertEqual(sorted(te), sorted(t0))
    for w, d1 in wave_ranges(b1).items(): self.assertTrue(t0[w][hi_pc] == d1[hi_pc] and abs(te[w][hi_pc] - t0[w][hi_pc]) / t0[w][hi_pc] < 0.10)
    self.assertTrue(sum(abs(te[0][pc] - t0[0][pc]) for pc in t0[0]) / len(t0[0]) < 4.0 and len(list(sqtt_timeline(blob, prg.lib, "gfx1100"))) > 500)

  def test_lds_bank_conflicts(self):
    s4, s128 = tuple(l * 4 for l in range(32)), tuple(l * 128 for l in range(32))
    self.assertEqual([lds_bank_cycles(s4, 0xffffffff, 1, False), lds_bank_cycles(s128, 0xffffffff, 1, False),
      lds_bank_cycles(s128, 0xffffffff, 1, True), lds_bank_cycles(s128, 0x1, 1, False), lds_bank_cycles((0,) * 32, 0xffffffff, 1, False),
      lds_bank_cycles((0,) * 32, 0xffffffff, 1, True), lds_bank_cycles((0,) * 32, 0xffffffff, 1, True, no_bcast=True),
      lds_bank_cycles(s4, 0xffffffff, 2, False, (0, 128)), lds_bank_cycles((0,) * 32, 0xffffffff, 4, False),
      lds_bank_cycles(tuple((l % 16) * 32 for l in range(32)), 0xffffffff, 4, False)], [1, 32, 33, 1, 1, 2, 33, 2, 4, 8])
    for op_val in (o for o in r3.DSOp if "2ADDR" in o.name):
      info = classify_inst(r3.DS(op_val, offset0=1, offset1=2))
      self.assertTrue(info.dwords == (4 if op_val.name.endswith("_B64") else 2) and
                      lds_bank_cycles(s128, 0xffffffff, info.dwords, info.kind == "LDS_WR", info.off2_bytes) >= 32, op_val.name)

  def test_isa_classify(self):
    self.assertIn(261, classify_inst(r3.VOP2_DPP16(r3.VOP2Op.V_ADD_F32_E32, vdst=v[1], src0=250, vsrc0=v[5], vsrc1=v[3])).v_rd)
    cases = (
      (r3.ds_add_u64(addr=v[1], data0=v[2:3]), InstOp.LDS_WR_3),
      (r3.ds_cmpstore_b64(addr=v[1], data0=v[2:3], data1=v[4:5]), InstOp.LDS_WR_5),
      (r3.v_mul_lo_u32(v[1], v[2], v[3]), InstOp.VALUB_4),
      (r3.v_cmp_eq_u64_e32(v[0:1], v[2:3]), InstOp.VALUB_2),
      (r3.v_cmp_eq_u32_e64(EXEC_LO, v[0], 99), InstOp.VALU1_WR_EXEC),
      (r3.global_atomic_add_u64(addr=v[0], data=v[2:3], saddr=s[0:1]), InstOp.SGMEM_WR_3),
      (r3.scratch_store_b128(addr=v[2], data=v[3:6], saddr=s[0], sve=0), InstOp.SGMEM_WR_4),
      (r3.buffer_load_b32(vdata=v[2], vaddr=v[4:5], srsrc=s[4:7], soffset=0, offen=1, idxen=1), InstOp.SGMEM_RD_2),
      (r3.s_call_b64(s[4:5], 0), InstOp.CALL),
      (r3.s_setpc_b64(s[4:5]), InstOp.CALL),
      (r3.s_swappc_b64(s[6:7], s[4:5]), InstOp.CALL),
    )
    for inst, expected_op in cases:
      self.assertEqual(classify_inst(inst).sqop, expected_op, inst.op_name)
    vopd = r3.v_dual_mov_b32(r3.VOPDOp.V_DUAL_FMAC_F32, v[5], v[0], v[4], srcy0=v[1], vsrcy1=v[2])
    self.assertEqual(classify_inst(vopd).vopd_groups, (frozenset({257, 258, 260}), frozenset({256})))

  def test_cu_timing(self):
    def alu_times(insts:Mapping[int, Inst]) -> list[int]: return [t for t, c, _ in _sim1(insts) if c is ALUEXEC]
    wmma = r3.v_wmma_f32_16x16x16_f16(v[0:7], v[8:15], v[16:23], v[0:7])
    wmma_ts = alu_times({0: wmma, 8: wmma, 16: r3.s_endpgm()})
    fmac_ts = alu_times({**{i * 4: r3.v_fmac_f32_e32(v[2], v[0], v[1]) for i in range(4)}, 16: r3.s_endpgm()})
    self.assertEqual((wmma_ts[1] - wmma_ts[0], [fmac_ts[i + 1] - fmac_ts[i] for i in range(3)]), (32, [5, 5, 5]))
    for regs, expected_dt in (((v[0], v[1], v[2]), [1, 1, 1]), ((v[0], v[4], v[1]), [2, 2, 2]), ((v[0], v[4], v[8]), [3, 3, 3])):
      ts = alu_times({**{i * 8: r3.v_fma_f32(v[10 + i], *regs) for i in range(4)}, 32: r3.s_endpgm()})
      self.assertEqual([ts[i + 1] - ts[i] for i in range(3)], expected_dt)
    def vopd_span(x1, y0, y1) -> int:
      ts = alu_times({**{i * 8: r3.v_dual_fmac_f32(r3.VOPDOp.V_DUAL_FMAC_F32, vdstx=v[10 + 2 * i], vdsty=v[11 + 2 * i],
                         srcx0=v[0], vsrcx1=x1, srcy0=y0, vsrcy1=y1) for i in range(4)}, 32: r3.s_endpgm()})
      return ts[-1] - ts[0]
    self.assertEqual([vopd_span(v[1], v[2], v[3]), vopd_span(v[4], v[1], v[5])], [3, 6])
    def smem_second_lat(load0:Inst, load1:Inst) -> int:
      evs = _sim1({0: load0, 8: r3.s_waitcnt(simm16=0xfc07), 12: load1, 20: r3.s_waitcnt(simm16=0xfc07), 24: r3.s_endpgm()})
      return [t for t, c, _ in evs if c is IMMEDIATE][1] - [t for t, c, kw in evs if c is INST and kw["op"] is InstOp.SMEM_RD][1]
    self.assertGreater(smem_second_lat(r3.s_load_b32(s[8], s[0:1], offset=0), r3.s_load_b32(s[9], s[4:5], offset=0)), 200)
    self.assertLess(smem_second_lat(r3.s_load_b32(s[8], s[0:1], offset=0), r3.s_load_b32(s[9], s[0:1], offset=4)), 100)
    lds_prog = {0: r3.ds_load_b32(v[2], v[1]), 8: r3.s_waitcnt_lgkmcnt(NULL, 0), 12: r3.s_endpgm()}
    lds_evs = simulate_cu(lds_prog, [(0, sm, 0, [(p, False, 0xffffffff, None) for p in (0, 8, 12)]) for sm in (0, 2)], simd_sel=0, base_t=100)
    self.assertEqual(next(t for t, c, kw in lds_evs if c is INST and kw["op"] is InstOp.LDS_RD),
                     next(t for t, c, kw in lds_evs if c is INST and kw["op"].name.startswith("OTHER_LDS")))
    delay_evs = _sim1({0: wmma, 8: r3.v_add_f32_e32(v[30], v[28], v[29]), 12: r3.s_delay_alu(1),
                       16: r3.v_add_f32_e32(v[31], v[30], v[29]), 20: r3.s_endpgm()})
    self.assertGreaterEqual([t for t, c, _ in delay_evs if c is VALUINST][2], [t for t, c, _ in delay_evs if c is ALUEXEC][0])

  def test_wgp_schedule(self):
    code = r3.v_add_f32_e32(v[1], v[0], v[0]).to_bytes() + r3.s_endpgm().to_bytes()
    steps = [[(0, False, 0xffffffff, None), (4, False, 0xffffffff, None)]] * 64
    self.assertEqual(len(cu_schedule([0xffffffff] * 6)), 48)
    self.assertEqual(sum(c is VALUINST for _, c, _ in simulate_dispatch(code, [1, 1, 1], [32, 1, 1], steps[:1], 48, simd_sel=1)), 0)
    per_simd = [sum(c is VALUINST for _, c, _ in simulate_dispatch(code, [192, 1, 1], [32, 1, 1], steps, 48, sel)) for sel in range(4)]
    self.assertEqual(per_simd, [1, 1, 1, 1])
    evs_cap = simulate_dispatch(code, [48 * 80, 1, 1], [32, 1, 1], steps, 48, simd_sel=0)
    self.assertTrue(all(0 <= kw["wave"] < 16 for _, c, kw in evs_cap if c is WAVESTART))
    evs_96k = simulate_dispatch(code, [2, 1, 1], [128, 1, 1], steps[:1] * 8, 1, simd_sel=0, rsrc1=1 << 29, rsrc2=192 << 15)
    self.assertGreater([t for t, c, _ in evs_96k if c is WAVESTART][4], [t for t, c, _ in evs_96k if c is WAVEEND][3])
    self.assertEqual(max(kw["wave"] for _, c, kw in simulate_dispatch(code, [32, 1, 1], [64, 1, 1], steps, 1, rsrc1=12) if c is WAVESTART), 11)
    loop_code = b"".join(x.to_bytes() for x in [r3.v_add_f32_e32(v[1], v[1], v[1]), r3.s_add_i32(s[4], s[4], -1),
      r3.s_cmp_gt_i32(s[4], 0), r3.s_cbranch_scc1(-4), r3.s_endpgm()])
    sat_trace = unpack_trace(loop_code, [63] + [0, 1, 0xffffffff] * 21, 1, 64)
    sat_pkts = list(decode(encode_sqtt(simulate_dispatch(loop_code, [1, 1, 1], [32, 1, 1], sat_trace, 1, 0), 0)))
    self.assertEqual([sum(isinstance(p, c) for p in sat_pkts) for c in (WAVESTART, WAVEEND, VALUINST)], [1, 1, 21])
    st0 = {"sa": 0, "simd": 0, "wgp": 0, "wave": 0}
    reg_ev = [(196, REG, {"slot": 4, "hi_byte": 0x82, "subop": 12, "val32": 1})]
    self.assertFalse(any(isinstance(p, REG) for p in decode(encode_sqtt(reg_ev, token_exclude=1 << 6))))
    coalesced = [p for p in decode(encode_sqtt([(0, WAVESTART, {**st0, "id7": 0x3120}), (10, IMMEDIATE, {"wave": 0}), (10, IMMEDIATE, {"wave": 1}),
      (10, ALUEXEC, {"src": AluSrc.VALU}), (10, ALUEXEC, {"src": AluSrc.SALU}), (10, WAVEEND, st0)]))
      if isinstance(p, (WAVESTART, IMMEDIATE_MASK, ALUEXEC, WAVEEND))]
    self.assertEqual([type(p) for p in coalesced], [WAVESTART, IMMEDIATE_MASK, ALUEXEC, WAVEEND])
    self.assertEqual((coalesced[1]._time - coalesced[0]._time, getattr(coalesced[1], "mask"), getattr(coalesced[2], "src")),
                     (10, 3, AluSrc.VALU_SALU))

_SRAM_I = [r3.s_cmp_eq_u32(0, 0), r3.s_cbranch_scc1(0), r3.v_lshlrev_b32_e32(v[1], 4, v[0]), r3.ds_store_b128(addr=v[1], data0=v[4:7]),
  r3.s_waitcnt(simm16=0xfc07), r3.s_barrier(), r3.ds_load_b128(v[8:11], v[1]), r3.s_waitcnt(simm16=0xfc07),
  r3.v_wmma_f32_16x16x16_f16(v[16:23], v[8:15], v[8:15], v[16:23]), r3.s_endpgm()]
def _itrace_se(data:list) -> ProfileSQTTEvent:
  return next(e for e in data if isinstance(e, ProfileSQTTEvent) and e.itrace and any(isinstance(p, (INST, VALUINST)) for p in decode(e.blob)))
def _run_asm(ins:list, n:int=32, lds:int=0, t:Tensor|None=None) -> list:
  with save_sqtt() as data: (Tensor.empty(1) if t is None else t).custom_kernel(fxn=lambda A: custom_asm(A, ins, n, lds_size=lds))[0].realize()
  return data
class TestSQTTEmuE2E(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    if Device.DEFAULT != "AMD" or not getattr(Device["AMD"], "sqtt_enabled", False) or not Device["AMD"].arch.startswith("gfx11"):
      raise unittest.SkipTest("run with RDNA3 DEV=MOCKKFD+AMD PROFILE=1 SQTT=1")

  def test_sram_wmma(self):
    se0 = _itrace_se(data := _run_asm(_SRAM_I, 128, 4096))
    if (lib0 := next(e for e in data if isinstance(e, ProfileProgramEvent) and e.tag == se0.kern).lib) is None: self.fail("missing elf")
    pkts0 = list(decode(se0.blob))
    self.assertTrue({InstOp.LDS_RD, InstOp.BARRIER, InstOp.JUMP} <= {p.op for p in pkts0 if isinstance(p, INST)}
                    and any(isinstance(p, REG) and p.hi_byte == 0x82 and p.subop == 12 for p in pkts0))
    tl = [e for e in sqtt_timeline(se0.blob, lib0, "gfx1100") if isinstance(e, ProfileRangeEvent)]
    skip = {"IMMEDIATE", "IMMEDIATE_MASK", "JUMP", "JUMP_NO", "MESSAGE", "BARRIER", "BARRIER_SIGNAL", "WAVEEND", "WAVEEND_RDNA4", "WAVERDY"}
    def dn(e): return getattr(e.name, "display_name", str(e.name))
    execs = sum("EXEC" in e.device and "ALT" not in dn(e) for e in tl)
    insts = sum("WAVE" in e.device and dn(e) not in skip and not dn(e).startswith("OTHER_") for e in tl)
    self.assertGreater(len(tl), 30)
    self.assertEqual(execs, insts)
    load_amd_counters(VizData(), data)

  def test_e2e_lds_bank_conflicts(self):
    def lds_lat(prep, ds_op):
      pks = list(decode(_itrace_se(_run_asm([prep, ds_op, r3.s_waitcnt(simm16=0xfc07), r3.s_endpgm()], 32, 16384)).blob))
      t_ds = next(p._time for p in pks if isinstance(p, INST) and p.op.name.startswith("LDS_"))
      return next(p._time for p in pks if isinstance(p, IMMEDIATE) and p._time > t_ds) - t_ds
    def sh(k): return r3.v_lshlrev_b32_e32(v[1], k, v[0])
    z = r3.v_mov_b32_e32(v[1], 0)
    self.assertGreaterEqual(lds_lat(sh(7), r3.ds_load_b32(v[2], v[1])) - lds_lat(sh(2), r3.ds_load_b32(v[2], v[1])), 25)
    self.assertGreaterEqual(lds_lat(sh(7), r3.ds_load_b64(v[2:3], v[1])) - lds_lat(sh(3), r3.ds_load_b64(v[2:3], v[1])), 20)
    self.assertGreaterEqual(min(lds_lat(sh(7), r3.ds_load_b128(v[2:5], v[1])), lds_lat(sh(7), r3.ds_load_2addr_b32(v[2:3], v[1], offset1=1))), 55)
    self.assertGreaterEqual(lds_lat(z, r3.ds_add_u32(addr=v[1], data0=v[2])) - lds_lat(z, r3.ds_store_b32(addr=v[1], data0=v[2])), 25)

  def test_exec_zero_mask(self):
    ex_d = _run_asm([r3.v_cmp_eq_u32_e64(EXEC_LO, v[0], 99), r3.v_cmp_eq_u32_e32(v[1], v[2]), r3.v_add_f32_e32(v[3], v[1], v[2]), r3.s_endpgm()])
    self.assertEqual([type(p) for p in decode(_itrace_se(ex_d).blob) if isinstance(p, (INST, VALUINST, IMMEDIATE))][:3], [INST, VALUINST, IMMEDIATE])

  def test_multi_se(self):
    if not DEV.interface.startswith("MOCK"): self.skipTest("mockgpu SE placement check")
    div_i = [r3.s_cmp_eq_u32(s[2], 0), r3.s_cbranch_scc1(5), *[r3.v_mul_f32_e32(v[1], v[0], v[0])] * 4, r3.s_endpgm(),
      r3.v_add_f32_e32(v[2], v[0], v[0]), r3.s_endpgm()]
    add_i = [r3.v_add_f32_e32(v[1], v[0], v[0]), r3.s_endpgm()]
    def run_k(ins, gx, nm): Tensor.empty(1).custom_kernel(fxn=lambda A: UOp(Ops.PROGRAM, src=(UOp.sink(A, UOp.special(gx, "gidx0"),
      UOp.special(32, "lidx0"), arg=KernelInfo(nm)), UOp(Ops.LINEAR, src=tuple(UOp.native(x).call() for x in ins)))))[0].realize()
    with save_sqtt() as data:
      with Context(SQTT_ITRACE_SE_MASK=0b11): run_k(div_i, 2, "div_2")
      with Context(SQTT_ITRACE_SE_MASK=0b10, SQTT_SIMD_SEL=3): run_k(add_i, 192, "w4_3")
      with Context(SQTT_LIMIT_SE=1): run_k(add_i, 6, "lim_1")
    prgs, sqtts = {e.tag: e for e in data if isinstance(e, ProfileProgramEvent)}, [e for e in data if isinstance(e, ProfileSQTTEvent)]
    def valus(ev):
      return [i.inst.op_name for p, i in map_insts(ev.blob, prgs[ev.kern].lib or b"", "gfx1100") if i is not None and isinstance(p, VALUINST)]
    d2 = {e.se: valus(e) for e in sqtts if prgs[e.kern].name == "div_2" and e.se in (0, 1)}
    w4 = {e.se: e for e in sqtts if prgs[e.kern].name == "w4_3" and e.se in (0, 1)}
    self.assertEqual((d2[0], d2[1], valus(w4[0])), (["V_ADD_F32_E32"], ["V_MUL_F32_E32"] * 4, []))
    pkts, w0_pk = list(decode(w4[1].blob)), list(decode(w4[0].blob))
    act = [e for e in sqtts if prgs[e.kern].name == "lim_1" and any(isinstance(p, WAVESTART) for p in decode(e.blob))]
    self.assertEqual((next(p.simd for p in pkts if isinstance(p, LAYOUT_HEADER)), sum(isinstance(p, VALUINST) for p in pkts)), (3, 1))
    self.assertEqual((len(act), len(act[0].blob) % 32), (1, 0))
    self.assertTrue(any(isinstance(p, WAVESTART) for p in w0_pk) and any(isinstance(p, REG) for p in w0_pk))
    self.assertLessEqual(len(act[0].blob), getattr(Device["AMD"], "sqtt_win", 1 << 28))

  def test_inplace_long_lds(self):
    inc_i = [r3.s_load_b64(s[2:3], s[0:1], offset=0), r3.s_waitcnt(simm16=0xfc07), r3.v_mov_b32_e32(v[1], 0),
      r3.global_load_b32(v[2], v[1], saddr=s[2:3]), r3.s_waitcnt(simm16=0x3f7), r3.v_add_nc_u32_e32(v[2], 1, v[2]),
      r3.global_store_b32(addr=v[1], data=v[2], saddr=s[2:3]), r3.s_mov_b32(s[4], 301), r3.ds_load_b32(v[3], v[1]),
      r3.s_add_i32(s[4], s[4], -1), r3.s_cmp_gt_i32(s[4], 0), r3.s_cbranch_scc1(-5), r3.s_waitcnt_lgkmcnt(s[4], 0),
      r3.v_add_f32_e32(v[4], v[1], v[1]), r3.s_endpgm()]
    pks = list(decode(_itrace_se(_run_asm(inc_i, 32, 256, a := Tensor([0], dtype="uint32").realize())).blob))
    self.assertEqual((int(a.item()), sum(isinstance(p, INST) and p.op is InstOp.LDS_RD for p in pks),
                      sum(isinstance(p, VALUINST) for p in pks)), (1, 301, 3))

  def test_smem_buffer_cache(self):
    w0 = r3.s_waitcnt_lgkmcnt(NULL, 0)
    buf_i = [r3.s_load_b64(s[4:5], s[0:1], offset=0, soffset=NULL), w0, r3.s_load_b32(s[12], s[4:5], offset=0, soffset=NULL), w0,
      r3.s_mov_b32(s[8], s[4]), r3.s_or_b32(s[9], s[5], 4 << 16), r3.s_mov_b32(s[10], 256), r3.s_mov_b32(s[11], 0x20000),
      r3.s_buffer_load_b32(s[13], s[8:11], offset=0, soffset=NULL), w0, r3.s_endpgm()]
    bpk = list(decode(_itrace_se(_run_asm(buf_i, 32, 0, Tensor.empty(64))).blob))
    im_t, sm_t = [p._time for p in bpk if isinstance(p, IMMEDIATE)], [p._time for p in bpk if isinstance(p, INST) and p.op is InstOp.SMEM_RD]
    self.assertLess(im_t[2] - sm_t[2], 120)

  @needs_rocprof
  def test_rocprof_pc_decode(self):
    from extra.sqtt.roc import decode as roc_decode
    mix_i = [r3.v_dual_fmac_f32(r3.VOPDOp.V_DUAL_FMAC_F32, vdstx=v[2], vdsty=v[3], srcx0=v[0], vsrcx1=v[1], srcy0=v[0], vsrcy1=v[1]),
             r3.v_rcp_f32_e32(v[4], v[2]), r3.v_add_f64(v[6:7], v[6:7], v[6:7]), r3.v_cmp_eq_u32_e64(EXEC_LO, v[0], 99),
             r3.v_add_f32_e32(v[5], v[4], v[2]), r3.s_endpgm()]
    with save_sqtt() as data:
      Tensor.empty(1).custom_kernel(fxn=lambda A: custom_asm(A, _SRAM_I, 128, lds_size=4096))[0].realize()
      with Context(SQTT_SIMD_SEL=1): Tensor.empty(1).custom_kernel(fxn=lambda A: custom_asm(A, mix_i, 128))[0].realize()
      (Tensor.empty(64) + 1).realize()
    prgs = {e.tag: e for e in data if isinstance(e, ProfileProgramEvent)}
    itr = [e for e in data if isinstance(e, ProfileSQTTEvent) and e.itrace and any(isinstance(p, (INST, VALUINST)) for p in decode(e.blob))]
    self.assertGreaterEqual(len(itr), 2)
    for sq in itr:
      if (lib := prgs[sq.kern].lib) is None: self.fail("missing elf")
      dis = amd_decode((txt := get_elf_section(lib, ".text")).content, "rdna3", txt.header.sh_addr)
      rw = roc_decode([sq], {sq.kern: dis}).inst_execs[(sq.kern, sq.exec_tag)]
      by_w: dict[int, list[tuple[int, int]]] = {}
      for pkt, info in map_insts(sq.blob, lib, "gfx1100"):
        if info is not None: by_w.setdefault(info.wave, []).append((info.pc, pkt._time))
      self.assertGreater(len(rw), 0)
      for w in rw:
        self.assertEqual((by_w[w.wave_id], dis[(roc_i := list(w.unpack_insts()))[-1].pc]),
                         ([(i.pc, i.time + i.stall) for i in roc_i[:-1]], r3.s_endpgm()))

if __name__ == "__main__": unittest.main()
