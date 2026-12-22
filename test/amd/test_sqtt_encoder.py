import ctypes, pickle, unittest
from pathlib import Path
import tinygrad
from tinygrad.renderer.amd.dsl import NULL
from tinygrad.renderer.amd.sqtt import (decode, map_insts, LAYOUT_HEADER, INST, IMMEDIATE, IMMEDIATE_MASK, VALUINST, ALUEXEC, VMEMEXEC, NOP,
                                        WAVESTART, InstOp, AluSrc, MemSrc)
from tinygrad.runtime.autogen.amd.rdna3.ins import *
from test.mockgpu.amd.emu import run_asm
from test.mockgpu.amd.sqtt import encode, packet
from test.mockgpu.amd.sqtt_model import CU, Step, Wave
from test.mockgpu.amd.sqtt_decode import Kind, kind

EXAMPLES_DIR = Path(tinygrad.__file__).parent.parent / "extra/sqtt/examples"

def traced(instructions:list, threads:int=1) -> list[Wave]:
  code = b''.join(inst.to_bytes() for inst in instructions)
  lib = ctypes.create_string_buffer(code, len(code))
  steps: list[list[tuple]] = []
  assert run_asm(ctypes.addressof(lib), len(code), 1, 1, 1, threads, 1, 1, 0, trace=steps) == 0
  return CU(steps).run()

def packets(instructions:list, threads:int=1) -> list: return [p for p in decode(encode(traced(instructions, threads))) if not isinstance(p, NOP)]
def jumps(instructions:list) -> list: return [p.op for p in packets(instructions) if isinstance(p, INST) and p.op in (InstOp.JUMP, InstOp.JUMP_NO)]

class TestPackets(unittest.TestCase):
  blob: bytes
  issued: list
  packets: list

  @classmethod
  def setUpClass(cls):
    body = [s_load_b64(s[2:3], s[0:1], NULL), s_mov_b32(s[4], 1), v_mov_b32_e32(v[0], 0), ds_load_b32(vdst=v[1], addr=v[0]),
            global_load_b32(vdst=v[2], addr=v[0], saddr=s[2:3]), s_nop(simm16=15), s_nop(simm16=15), v_add_f32_e32(v[3], v[0], v[0]),
            s_waitcnt(simm16=0), s_endpgm()]
    waves = CU([[Step(i) for i in body]]).run()
    cls.blob, cls.issued = encode(waves), waves[0].issued
    cls.packets = [p for p in decode(cls.blob) if not isinstance(p, NOP)]

  def test_header(self):
    self.assertEqual((type(self.packets[0]), self.packets[0].layout, len(self.blob) % 32), (LAYOUT_HEADER, 3, 0))

  def test_issue_times(self):
    at = [i.at for i in self.issued if packet(i.inst, i.step.taken) is not None]
    self.assertGreater(max(b - a for a, b in zip(at, at[1:])), INST.delta.mask)
    self.assertEqual([p._time for p in self.packets if isinstance(p, (INST, VALUINST, IMMEDIATE))], at)

  def test_alu_exec(self):
    alu = sorted([(i.salu_exec, AluSrc.SALU) for i in self.issued if i.salu_exec is not None] +
                 [(i.alu_exec, AluSrc.VALU) for i in self.issued if i.alu_exec is not None])
    self.assertEqual([(p._time, p.src) for p in self.packets if isinstance(p, ALUEXEC)], alu)

  def test_vmem_exec(self):
    mem = [(i.mem_exec, MemSrc.LDS if isinstance(i.inst, DS) else MemSrc.VMEM) for i in self.issued if i.mem_exec is not None]
    self.assertEqual([(p._time, p.src) for p in self.packets if isinstance(p, VMEMEXEC)], mem)

class TestSQTTEncoder(unittest.TestCase):
  def test_lone_barrier(self):
    def barriers(lx:int) -> list: return [type(p) for p in packets([s_barrier(), s_endpgm()], lx) if isinstance(p, (INST, IMMEDIATE))]
    self.assertEqual(barriers(32), [IMMEDIATE])
    self.assertEqual(barriers(64), [INST])

  def test_branch_outcomes(self):
    body = [s_mov_b32(s[0], 2), s_sub_u32(s[0], s[0], 1), s_cmp_lg_u32(s[0], 0), s_cbranch_scc1(simm16=-3)]
    want = [InstOp.JUMP, InstOp.JUMP_NO]
    for flag in (0, 1):
      scc, vcc, exec_lo = s_cmp_eq_u32(0, 0 if flag else 1), s_mov_b32(VCC_LO, flag), s_mov_b32(EXEC_LO, flag)
      for setup, branch, taken in ((scc, s_branch, True), (scc, s_cbranch_scc0, not flag), (scc, s_cbranch_scc1, flag),
                                   (vcc, s_cbranch_vccz, not flag), (vcc, s_cbranch_vccnz, flag),
                                   (exec_lo, s_cbranch_execz, not flag), (exec_lo, s_cbranch_execnz, flag)):
        for offset in (0, 1):
          body += [setup, branch(simm16=offset), s_nop()]
          want.append(InstOp.JUMP if taken else InstOp.JUMP_NO)
    self.assertEqual(jumps([*body, s_endpgm()]), want)

  def test_other_simd_memory_ops(self):
    body = [Step(v_mov_b32_e32(v[0], 0)), Step(ds_load_b32(vdst=v[1], addr=v[0]), addrs=[0] * 32),
            Step(ds_store_b32(addr=v[0], data0=v[1]), addrs=[0] * 32), Step(global_store_b32(addr=v[0], data=v[1], saddr=s[0:1])),
            Step(s_waitcnt(simm16=0)), Step(s_endpgm())]
    waves = CU([body, body]).run()
    other = next(w for w in waves if w.simd == 1)
    ps = list(decode(encode(waves)))
    self.assertEqual([(p.op, p.wave) for p in ps if isinstance(p, INST) and p.op.name.startswith('OTHER_')],
                     [(InstOp[name], other.slot) for name in ('OTHER_LDS_1', 'OTHER_LDS_2', 'OTHER_VMEM_2')])
    self.assertEqual([(p._time, p.src) for p in ps if isinstance(p, VMEMEXEC) and p.src in (MemSrc.LDS_ALT, MemSrc.VMEM_ALT)],
                     [(i.mem_exec, MemSrc.LDS_ALT if kind(i.inst) is Kind.DS else MemSrc.VMEM_ALT) for i in other.issued if i.mem_exec is not None])

  def test_traced_cu_share(self):
    workgroup_id = s[14]
    code = b''.join(i.to_bytes() for i in [s_cmp_eq_u32(workgroup_id, 96), s_cbranch_scc1(simm16=0), s_endpgm()])
    lib = ctypes.create_string_buffer(code, len(code))
    for every, ses, traced_groups in ((96, 1, [0, 96, 192]), (96, 2, [0, 1, 96, 97, 192, 193]), (1, 1, list(range(200)))):
      steps: list[list[tuple]] = []
      assert run_asm(ctypes.addressof(lib), len(code), 200, 1, 1, 32, 1, 1, 0, trace=steps, trace_every=every, trace_ses=ses) == 0
      taken = [branch_taken for _, (_, branch_taken, _), _ in steps]
      with self.subTest(trace_every=every, trace_ses=ses): self.assertEqual(taken, [g == 96 for g in traced_groups])

  def test_packets_match_hardware(self):
    pkls = sorted((EXAMPLES_DIR/"gfx1100").glob("*.pkl"))
    self.assertGreater(len(pkls), 0, "no example files found")
    for pkl in pkls:
      with open(pkl, "rb") as f:
        data = pickle.load(f)
      lib = next(e for e in data if type(e).__name__ == "ProfileProgramEvent").lib
      for event in (e for e in data if type(e).__name__ == "ProfileSQTTEvent"):
        # map_insts follows CU 0 only
        if not any(isinstance(p, WAVESTART) and p.cu == 0 for p in decode(event.blob)): continue
        for p, info in map_insts(event.blob, lib, "gfx1100"):
          if info is None or not isinstance(p, (INST, VALUINST, IMMEDIATE, IMMEDIATE_MASK)): continue
          op = p.op if isinstance(p, INST) else None
          hw = (IMMEDIATE if isinstance(p, IMMEDIATE_MASK) else type(p), op)
          with self.subTest(example=pkl.stem, inst=str(info.inst)):
            self.assertEqual(packet(info.inst, op is InstOp.JUMP if op is not None else None), hw)

if __name__ == "__main__":
  unittest.main()
