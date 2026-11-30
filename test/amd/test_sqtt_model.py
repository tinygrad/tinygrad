import ctypes, unittest
from tinygrad.renderer.amd.dsl import s, v, NULL
from tinygrad.runtime.autogen.amd.rdna3.ins import *
from tinygrad.runtime.autogen import hsa
from test.mockgpu.amd.emu import run_asm
from test.mockgpu.amd.sqtt_model import CU, Step, InstFetch, FETCH_L2, port
from test.mockgpu.amd.sqtt_decode import Kind, Op, kind, regs

def wait_lgkm(): return s_waitcnt_lgkmcnt(sdst=NULL, simm16=0)
RSRC2_ALL_LDS = 0x19c | (65536 // 512) << hsa.AMD_COMPUTE_PGM_RSRC_TWO_GRANULATED_LDS_SIZE_SHIFT  # run_asm's default rsrc2 with 64 KiB LDS
KERNARG = [s_load_b64(s[0:1], s[0:1], soffset=NULL), wait_lgkm()]

def run(*bodies:list) -> list: return CU([[Step(i) for i in body] for body in bodies]).run()

def gaps(wave) -> list[int]: return [b.at - a.at for a, b in zip(wave.issued, wave.issued[1:])]

def emulate(body:list, threads:int) -> list:
  kernel = [*KERNARG, s_nop(15), s_nop(15), *body, v_lshlrev_b32_e32(v[0], 2, v[0]), global_store_b32(addr=v[0], data=v[1], saddr=s[0:1]),
            s_endpgm()]
  code = b''.join(i.to_bytes() for i in kernel)
  lib, out = ctypes.create_string_buffer(code, len(code)), (ctypes.c_float * threads)()
  steps: list[list[tuple]] = []
  args = (ctypes.c_uint64 * 1)(ctypes.addressof(out))
  assert run_asm(ctypes.addressof(lib), len(code), 1, 1, 1, threads, 1, 1, ctypes.addressof(args), rsrc2=RSRC2_ALL_LDS, trace=steps) == 0
  return steps

def traced(body:list, threads:int) -> list: return CU(emulate(body, threads)).run()

class TestDecode(unittest.TestCase):
  def test_regs(self):
    reads, writes = regs(v_fmac_f32_e32(v[8], v[4], v[5]))
    self.assertEqual((set().union(*reads.values()), set(writes)), ({v[4].offset, v[5].offset, v[8].offset}, {v[8].offset}))
    self.assertEqual(regs(v_cmpx_lt_u32_e64(src0=v[0], src1=64))[1], frozenset({EXEC_LO.offset}))
    reads, writes = regs(VOPD(VOPDOp.V_DUAL_MOV_B32, VOPDOp.V_DUAL_MOV_B32, vdstx=v[2], vdsty=v[3], srcx0=v[0], srcy0=v[0]))
    self.assertEqual((reads, writes), ({'srcx0': {v[0].offset}, 'srcy0': {v[0].offset}}, {v[2].offset, v[3].offset}))

class TestInstFetch(unittest.TestCase):
  def test_next_block(self):
    cu = CU([[Step(s_nop(0))] * 100 + [Step(s_endpgm())]])
    cu.fetcher = InstFetch(FETCH_L2)
    issue_at_byte = {4 * i: issue.at for i, issue in enumerate(cu.run()[0].issued)}
    self.assertEqual(issue_at_byte[256] - issue_at_byte[64], 280)

class TestLaunch(unittest.TestCase):
  def test_vgpr_residency(self):
    short, wide = [Step(v_mov_b32_e32(v[2], 0)), Step(s_endpgm())], [Step(v_mov_b32_e32(v[100], 0)), Step(s_endpgm())]
    waves = [short] + [wide] * 39
    # VGPRs are allocated per kernel: 101 round up to 120, so 12 waves fit in a SIMD's 1536
    self.assertEqual(len(CU(waves, wg_waves=1).refills), len(waves) - 2 * 12)

  def test_lone_barrier(self):
    body = [Step(i) for i in (v_mov_b32_e32(v[2], 0), s_barrier(), s_nop(0), s_endpgm())]
    lone = gaps(CU([body], wg_waves=1).run()[0])
    self.assertEqual([gaps(w) for w in CU([body, body], wg_waves=1).run()], [lone, lone])

class TestTrace(unittest.TestCase):
  waves: list

  @classmethod
  def setUpClass(cls):
    skip = v_add_f32_e32(v[1], 1.0, v[1])
    body = [v_lshlrev_b32_e32(v[2], 2, v[0]), v_mov_b32_e32(v[1], 1.0), ds_store_b32(addr=v[2], data0=v[1]), wait_lgkm(), s_barrier(),
            ds_load_b32(vdst=v[1], addr=v[2]), wait_lgkm(), s_cmp_eq_u32(s[0], 0), s_cbranch_scc1(simm16=skip.size() // 4), skip]
    cls.waves = traced(body, 256)

  def test_every_wave_ends(self):
    self.assertEqual([kind(w.issued[-1].inst) for w in self.waves], [Kind.END] * 8)

  def test_issue_order(self):
    for i, w in enumerate(self.waves):
      with self.subTest(wave=i): self.assertTrue(all(a.at < b.at for a, b in zip(w.issued, w.issued[1:])))

  def test_one_issue_per_port(self):
    seen = [(w.simd, p, i.at) for w in self.waves for i in w.issued if (p := port(Op.decode(i.inst))) is not None]
    self.assertEqual(len(seen), len(set(seen)))

class TestTiming(unittest.TestCase):
  def test_row_dpp(self):
    body = [v_mov_b32_e32(v[9], 3), v_mov_b32_e32(v[6], DPP, v[3], 0x111, 0, 0, 15, 15), v_add_nc_u32_e32(v[11], 1, v[9]), s_endpgm()]
    self.assertEqual(gaps(run(body)[0])[:2], [1, 2])

  def test_valu_after_vmem(self):
    for loads in (1, 2, 4, 8):
      for addr, saddr, gap in ((v[2], s[0:1], 7), (v[6:7], NULL, 7 + loads)):
        w = run([*[global_load_b32(vdst=v[8 + i], addr=addr, saddr=saddr) for i in range(loads)], v_mov_b32_e32(v[20], 0)])[0]
        with self.subTest(loads=loads, saddr=str(saddr)): self.assertEqual(gaps(w)[loads - 1], gap)

  def test_b128_passes(self):
    setup = [v_lshlrev_b32_e32(v[2], 2, v[0]), *[v_mov_b32_e32(v[r], 1.0) for r in range(4, 10)], v_and_b32_e32(v[10], 31, v[0]),
             v_lshlrev_b32_e32(v[10], 4, v[10]), s_nop(15)]
    for op, drain in ((ds_load_b128(vdst=v[12:15], addr=v[10]), 37), (ds_store_b128(addr=v[10], data0=v[4:7]), 39)):
      w = traced([*setup, op, wait_lgkm()], 32)[0]
      waits = [b.at - a.at for a, b in zip(w.issued, w.issued[1:]) if kind(a.inst) is Kind.DS and kind(b.inst) is Kind.WAITCNT]
      with self.subTest(op=op.op.name): self.assertEqual(waits, [drain])

  def test_lds_contention(self):
    for store, stride, drains in ((ds_store_b32(addr=v[2], data0=v[4]), 4, [33, 34]), (ds_store_b64(addr=v[2], data0=v[4:5]), 0, [35, 37])):
      kernel = [*KERNARG, s_nop(15), s_nop(15), v_and_b32_e32(v[2], 31, v[0]), v_mul_u32_u24_e32(v[2], stride, v[2]),
                *[v_mov_b32_e32(v[i], 1.0) for i in range(4, 8)], store, wait_lgkm(), s_endpgm()]
      steps = [Step(i, addrs=[lane * stride for lane in range(32)] if i is store else None) for i in kernel]
      with self.subTest(store=store.op.name):
        self.assertEqual([gaps(w)[kernel.index(store)] for w in CU([steps, steps]).run()], drains)

if __name__ == "__main__":
  unittest.main()
