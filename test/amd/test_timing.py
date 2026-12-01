import ctypes, unittest
from test.mockgpu.amd.emu import run_asm, TraceEvent
from test.mockgpu.amd.timing import Instruction, InstructionFetch, schedule, sqtt_packets
from tinygrad.renderer.amd.sqtt import encode, decode, INST, VALUINST, IMMEDIATE, ALUEXEC, VMEMEXEC, AluSrc, InstOp, LAYOUT_HEADER, MemSrc

def sqtt_trace(instructions, simd=0, pcs=(), fetch=None): return encode(sqtt_packets(instructions, simd, pcs, fetch), simd)
from tinygrad.renderer.amd.dsl import s, v, EXEC_LO, SCC, NULL
from tinygrad.runtime.autogen.amd.rdna3 import ins
from tinygrad.viz.serve import amd_decode

class TestScalarTiming(unittest.TestCase):
  def test_fetch_crossing_literal(self):
    program = [Instruction.decode(x) for x in (ins.s_branch(14), ins.s_mov_b32(s[1], 0x12345678))]
    packets = list(decode(sqtt_trace(program, pcs=(0,60), fetch=InstructionFetch(20, 1, (0,)))))
    self.assertEqual([p._time for p in packets if isinstance(p, INST)], [0,20])
    self.assertEqual([p._time for p in packets if isinstance(p, ALUEXEC)], [22])

  def test_exec_write_packet(self):
    code = ins.s_mov_b32(EXEC_LO,0).to_bytes() + ins.s_mov_b32(s[2],1).to_bytes()
    packets = list(decode(sqtt_trace([Instruction.decode(x) for x in amd_decode(code, "rdna3").values()])))
    self.assertEqual([(p._time, p.op) for p in packets if isinstance(p, INST)], [(0,InstOp.SALU_WR_EXEC), (1,InstOp.SALU)])

  def test_bitwise_dependencies(self):
    for op in (ins.s_and_b32, ins.s_or_b32, ins.s_xor_b32):
      for code, expected in [([op(s[2],1,2)], [(0,2)]),
                             ([op(s[2],s[0],s[1]), ins.s_mov_b32(s[4],s[2])], [(0,4), (1,6)]),
                             ([op(s[2],s[0],s[1]), ins.s_mov_b32(s[4],SCC)], [(0,4), (1,6)]),
                             ([ins.s_add_u32(s[1],s[1],1), op(s[2],s[0],s[1])], [(0,4), (1,6)])]:
        body = [Instruction.decode(x) for x in amd_decode(b"".join(x.to_bytes() for x in code), "rdna3").values()]
        self.assertEqual(schedule(body), expected)

  def test_move_pair_dependencies(self):
    for code in ([ins.s_add_u32(s[1], s[1], 1), ins.s_mov_b64(s[2:3], s[0:1])],
                 [ins.s_mov_b64(s[2:3], s[0:1]), ins.s_mov_b32(s[4], s[3])]):
      body = [Instruction.decode(x) for x in amd_decode(b"".join(x.to_bytes() for x in code), "rdna3").values()]
      self.assertEqual(schedule(body), [(0,4), (1,6)])

  def test_null_has_no_register_dependency(self):
    code = ins.s_add_u32(NULL, NULL, 1).to_bytes()*2
    self.assertEqual(schedule([Instruction.decode(x) for x in amd_decode(code, "rdna3").values()]), [(0,2), (1,3)])

  def test_null_destination_preserves_scc(self):
    code = ins.s_add_u32(NULL, s[0], 1).to_bytes() + ins.s_mov_b32(s[2], SCC).to_bytes()
    self.assertEqual(schedule([Instruction.decode(x) for x in amd_decode(code, "rdna3").values()]), [(0,4), (1,6)])

  def test_scc_source_dependency(self):
    code = ins.s_cmp_eq_u32(s[0], 1).to_bytes() + ins.s_add_u32(s[2], SCC, 1).to_bytes()*2
    program = [Instruction.decode(x) for x in amd_decode(code, "rdna3").values()]
    self.assertEqual(schedule(program), [(0,4), (1,6), (2,8)])

  def test_independent_additions(self):
    code = b"".join(ins.s_add_u32(s[i % 2], s[i % 2], 1).to_bytes() for i in range(16))
    events = schedule([Instruction.decode(x) for x in amd_decode(code, "rdna3").values()])
    self.assertEqual(events, [(i, i + 4) for i in range(16)])

  def test_dependent_additions(self):
    code = ins.s_add_u32(s[0], s[0], 1).to_bytes() * 16
    events = schedule([Instruction.decode(x) for x in amd_decode(code, "rdna3").values()])
    self.assertEqual([issue for issue, _ in events], [0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 15, 17, 19, 21, 23])
    self.assertEqual([execute for _, execute in events], [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34])

class TestVectorTiming(unittest.TestCase):

  def test_binary_dependencies(self):
    for op in (ins.v_lshlrev_b32_e32, ins.v_lshrrev_b32_e32, ins.v_add_nc_u32_e32, ins.v_and_b32_e32, ins.v_or_b32_e32, ins.v_xor_b32_e32):
      for code, expected in [([ins.v_mov_b32_e32(v[1], 1), op(v[2], v[1], v[0])], [(0,6), (1,11)]),
                             ([ins.v_mov_b32_e32(v[0], 16), op(v[2], 1, v[0])], [(0,6), (1,11)]),
                             ([op(v[2], 1, v[0]), ins.v_mov_b32_e32(v[4], v[2])], [(0,8), (1,13)])]:
        body = [Instruction.decode(x) for x in amd_decode(b"".join(x.to_bytes() for x in code), "rdna3").values()]
        self.assertEqual(schedule(body), expected)

  def test_accumulator_dependency(self):
    for op in [ins.v_fmac_f32_e32(v[2],1.0,v[0]), ins.v_fma_f32(v[3],v[0],v[1],v[2])]:
      code = ins.v_mov_b32_e32(v[2],3.0).to_bytes()+op.to_bytes()
      body = [Instruction.decode(x) for x in amd_decode(code, "rdna3").values()]
      self.assertEqual(schedule(body), [(0,6), (1,11)])

  def test_bank_read_latency(self):
    for regs, cold, cached in [((0,1,2),8,26), ((0,4,8),10,27), ((0,4,1),9,27), ((0,0,0),8,26), ((0,4,4),9,27)]:
      op = ins.v_fma_f32(v[12], *(v[i] for i in regs))
      code = op.to_bytes()+ins.s_nop(15).to_bytes()+op.to_bytes()
      body = [Instruction.decode(x) for x in amd_decode(code, "rdna3").values()]
      self.assertEqual(schedule(body), [(0,cold), (18,None), (19,cached)])

  def test_same_bank_operand_throughput(self):
    code = ins.v_fma_f32(v[12],v[0],v[4],v[8]).to_bytes()*16
    body = [Instruction.decode(x) for x in amd_decode(code, "rdna3").values()]
    self.assertEqual(schedule(body), list(zip([0,1,2,3,4,5,6,7,8,9,11,12,14,15,17,18],
                                             [10,11,12,13,14,16,17,19,20,22,23,25,26,28,29,31])))

  def test_dependent_binary_operations(self):
    for op in (ins.v_add_f32_e32, ins.v_mul_f32_e32, ins.v_fmac_f32_e32,
               ins.v_add_nc_u32_e32, ins.v_and_b32_e32, ins.v_or_b32_e32, ins.v_xor_b32_e32):
      code = op(v[0], 1.0 if op in (ins.v_add_f32_e32, ins.v_mul_f32_e32, ins.v_fmac_f32_e32) else 1, v[0]).to_bytes()*16
      packets = list(decode(sqtt_trace([Instruction.decode(x) for x in amd_decode(code, "rdna3").values()])))
      self.assertEqual([p._time for p in packets if isinstance(p, VALUINST)], list(range(14))+[17,22])
      self.assertEqual([p._time for p in packets if isinstance(p, ALUEXEC)], list(range(8,84,5)))

  def test_independent_additions(self):
    code = b"".join(ins.v_add_f32_e32(v[i%8], 1.0, v[i%8]).to_bytes() for i in range(16))
    events = schedule([Instruction.decode(x) for x in amd_decode(code, "rdna3").values()])
    self.assertEqual(events, [(i, i+8) for i in range(16)])

class TestMixedTiming(unittest.TestCase):
  def test_overlapping_execution(self):
    code = (ins.s_add_u32(s[0], s[0], 1).to_bytes() + ins.v_add_f32_e32(v[0], 1.0, v[0]).to_bytes()) * 16
    instructions = [Instruction.decode(x) for x in amd_decode(code, "rdna3").values()]
    self.assertEqual(schedule(instructions), [event for i in range(16) for event in [(2*i, 2*i+4), (2*i+1, 5*i+9)]])
    packets = list(decode(sqtt_trace(instructions)))
    self.assertEqual([p._time for p in packets if isinstance(p, ALUEXEC) and p.src == AluSrc.VALU_SALU], [14, 24, 34])

  def test_scalar_write_invalidates_reuse(self):
    code = b"".join(x.to_bytes() for i in range(8) for x in
                    [ins.s_add_u32(s[i%2], s[i%2], 1), ins.v_add_f32_e32(v[7], 1.0, v[7])])
    events = schedule([Instruction.decode(x) for x in amd_decode(code, "rdna3").values()])
    self.assertEqual([execute for _, execute in events[::2]], [4, 5, 6, 8, 12, 14, 15, 16])

  def test_scalar_cache_conflict(self):
    for other, last_cycle in [(8, 7), (16, 8)]:
      code = b"".join(x.to_bytes() for r in [0, other, 0] for x in
                      [ins.s_add_u32(s[104], s[r], 1), ins.v_add_f32_e32(v[7], 1.0, v[7])])
      events = schedule([Instruction.decode(x) for x in amd_decode(code, "rdna3").values()])
      self.assertEqual(events[-2], (4, last_cycle))

  def test_vector_cache_bank_capacity(self):
    for pattern, last_cycle in [([0, 2, 4, 6, 8, 0], 18), ([0, 4, 8, 12, 16, 0], 19)]:
      code = b"".join(x.to_bytes() for r in pattern for x in
                      [ins.s_add_u32(s[7], s[7], 1), ins.v_add_f32_e32(v[96], 1.0, v[r])])
      events = schedule([Instruction.decode(x) for x in amd_decode(code, "rdna3").values()])
      self.assertEqual(events[-1], (11, last_cycle))

  def test_full_vector_queue_stalls_scalar_issue(self):
    code = (ins.s_add_u32(s[0], s[0], 1).to_bytes() + ins.v_add_f32_e32(v[0], 1.0, v[0]).to_bytes()) * 20
    events = schedule([Instruction.decode(x) for x in amd_decode(code, "rdna3").values()])
    self.assertEqual(events[-6:], [(34, 38), (35, 94), (38, 40), (39, 99), (43, 47), (44, 104)])

class TestWaveTiming(unittest.TestCase):
  def test_trace_selects_simd(self):
    body = [Instruction.decode(ins.ds_load_b32(vdst=v[2],addr=v[0]), (0,)*32)]
    for simd in (0,1,2,3):
      packets = list(decode(sqtt_trace(body,simd)))
      self.assertEqual([(p.simd,p.layout) for p in packets if isinstance(p,LAYOUT_HEADER)], [(simd,3)])
      self.assertEqual([p.src for p in packets if isinstance(p,VMEMEXEC)], [MemSrc.LDS if simd<2 else MemSrc.LDS_ALT])

class TestLDSTiming(unittest.TestCase):
  def test_three_loads_delay_tail_store(self):
    setup = [ins.v_lshlrev_b32_e32(v[0],2,v[0]), ins.v_mov_b32_e32(v[1],3), ins.s_nop(0), ins.s_nop(15), ins.s_nop(15)]
    for run, duration in [(2,59), (3,60), (4,60)]:
      pattern = 'lllsssllslslsss'+'l'*run+'ss'
      body = [ins.ds_load_b32(vdst=v[2],addr=v[0]) if kind == 'l' else ins.ds_store_b32(addr=v[0],data0=v[1]) for kind in pattern]
      program = [Instruction.decode(x, tuple(range(0,128,4))) for x in setup+body+[ins.s_waitcnt(0xfc17)]]
      with self.subTest(run=run):
        events = schedule(program, 2)
        self.assertEqual(events[-1][0]-events[len(setup)][0], duration)

  def test_store_return_queue_after_full_load_run(self):
    setup = [ins.v_lshlrev_b32_e32(v[0],2,v[0]), ins.v_mov_b32_e32(v[1],3), ins.s_nop(0), ins.s_nop(15), ins.s_nop(15)]
    pattern = 'sllslslslllllsssssls'
    for gap, durations in [(0,(59,59)), (4,(61,62)), (8,(64,66))]:
      body = []
      for i, kind in enumerate(pattern):
        if i == 13 and gap: body.append(ins.s_nop(gap-1))
        body.append(ins.ds_load_b32(vdst=v[2],addr=v[0]) if kind == 'l' else ins.ds_store_b32(addr=v[0],data0=v[1]))
      program = [Instruction.decode(x, tuple(range(0,128,4))) for x in setup+body+[ins.s_waitcnt(0xfc27)]]
      for simd, duration in zip((0,2), durations):
        with self.subTest(gap=gap, simd=simd):
          events = schedule(program, simd)
          self.assertEqual(events[-1][0]-events[len(setup)][0], duration)

  def test_lds_return_queue_after_load_pairs(self):
    setup = [ins.v_lshlrev_b32_e32(v[0],2,v[0]), ins.v_mov_b32_e32(v[1],3), ins.s_nop(0), ins.s_nop(15), ins.s_nop(15)]
    pattern = 'lssslssssllsllsslslss'
    body = [ins.ds_load_b32(vdst=v[2],addr=v[0]) if kind == 'l' else ins.ds_store_b32(addr=v[0],data0=v[1]) for kind in pattern]
    events = schedule([Instruction.decode(x, tuple(range(0,128,4))) for x in setup+body+[ins.s_waitcnt(0xfc47)]])
    self.assertEqual(events[-1][0]-events[len(setup)][0], 60)

  def test_lds_store_turnaround_after_one_load(self):
    setup = [ins.v_lshlrev_b32_e32(v[0],2,v[0]), ins.v_mov_b32_e32(v[1],3), ins.s_nop(0), ins.s_nop(15), ins.s_nop(15)]
    body = [ins.ds_load_b32(vdst=v[2],addr=v[0]) if kind == 'l' else ins.ds_store_b32(addr=v[0],data0=v[1])
            for kind in 'slsssslsslslsllslssssl'] + [ins.s_waitcnt(0xfc37)]
    events = schedule([Instruction.decode(x, tuple(range(0,128,4))) for x in setup+body], 2)
    self.assertEqual(events[-1][0]-events[len(setup)][0], 63)

  def test_independent_load_store_ports(self):
    setup = [ins.v_lshlrev_b32_e32(v[0],2,v[0]), ins.v_mov_b32_e32(v[1],3), ins.s_nop(0), ins.s_nop(15), ins.s_nop(15)]
    for offset, duration in ((0,39), (128,38)):
      with self.subTest(offset=offset):
        body = [ins.ds_store_b32(addr=v[0],data0=v[1],offset0=offset)]*3 + [ins.ds_load_b32(vdst=v[2],addr=v[0]), ins.s_waitcnt(0)]
        events = schedule([Instruction.decode(x, tuple(range(0,128,4))) for x in setup+body], 2)
        self.assertEqual(events[-1][0]-events[len(setup)][0], duration)

  def test_load_pair_store_turnaround(self):
    setup = [ins.v_lshlrev_b32_e32(v[0],2,v[0]), ins.v_mov_b32_e32(v[1],3), ins.s_nop(0), ins.s_nop(15), ins.s_nop(15)]
    for pattern, waits in [('lssllsslsllsllllsll', [(13,41), (12,42), (7,50), (0,59)]),
                           ('sllslslllsllslslslsl', [(1,59)])]:
      body = [ins.ds_load_b32(vdst=v[2],addr=v[0]) if kind == 'l' else ins.ds_store_b32(addr=v[0],data0=v[1]) for kind in pattern]
      code = b''.join(x.to_bytes() for x in setup+body+[ins.s_endpgm()])
      kernel, trace = ctypes.create_string_buffer(code), []
      run_asm(ctypes.addressof(kernel), len(code), 1, 1, 1, 32, 1, 1, 0, rsrc2=0x19c | (8<<15), trace=trace)
      instructions = amd_decode(code, 'rdna3')
      program = [Instruction.decode(instructions[e.pc], e.lds_addr, e.exec_mask, e.branch_taken) for e in trace[0][:-1]]
      for limit, expected in waits:
        wait = Instruction.decode(ins.s_waitcnt(0xfc07 | (limit<<4)))
        events = schedule(program+[wait])
        self.assertEqual(events[-1][0]-events[len(setup)][0], expected)

  def test_full_lds_frontend_trace_credit(self):
    setup = [ins.v_lshlrev_b32_e32(v[0],7,v[0]), ins.v_mov_b32_e32(v[1],3), ins.v_mov_b32_e32(v[5],1),
             ins.s_mov_b32(s[12],1), ins.s_nop(0), ins.s_nop(15), ins.s_nop(15)]
    body = []
    for j, op in enumerate('sslslsllsslllllsssssss'):
      if j == 9: body.append(ins.s_nop(2))
      body.append(ins.ds_store_b32(addr=v[0],data0=v[1]) if op == 's' else ins.ds_load_b32(vdst=v[2],addr=v[0]))
    body.append(ins.s_waitcnt(0))
    code = b''.join(x.to_bytes() for x in setup+body+[ins.s_endpgm()])
    kernel, trace = ctypes.create_string_buffer(code), []
    run_asm(ctypes.addressof(kernel), len(code), 1, 1, 1, 32, 1, 1, 0, rsrc2=0x19c | (8<<15), trace=trace)
    instructions = amd_decode(code, 'rdna3')
    program = [Instruction.decode(instructions[e.pc], e.lds_addr, e.exec_mask, e.branch_taken) for e in trace[0][:-1]]
    events = schedule(program, 2)
    self.assertEqual(events[len(setup)+len(body)-2][1]-events[len(setup)][0], 43)

  def test_waited_lds_result_is_ready_for_lds_issue(self):
    for consumer in [ins.ds_load_b32(vdst=v[3], addr=v[2]), ins.ds_store_b32(addr=v[0], data0=v[2])]:
      code = b"".join(x.to_bytes() for x in [ins.ds_load_b32(vdst=v[2], addr=v[0]), ins.s_waitcnt(0), consumer])
      body = [Instruction.decode(x, (0,)*32) for x in amd_decode(code, "rdna3").values()]
      self.assertEqual(schedule(body), [(0,3), (31,None), (32,35)])

  def test_masked_lds_bypasses_execution(self):
    for op in [ins.ds_load_b32(vdst=v[2],addr=v[0]), ins.ds_store_b32(addr=v[0],data0=v[1])]:
      code = op.to_bytes()*2 + ins.s_waitcnt(0).to_bytes()
      body = [Instruction.decode(x, exec_mask=0) for x in amd_decode(code, "rdna3").values()]
      packets = [p for p in decode(sqtt_trace(body)) if isinstance(p, (INST, VALUINST, IMMEDIATE, ALUEXEC, VMEMEXEC))]
      self.assertEqual([(type(p), p._time-packets[0]._time) for p in packets], [(IMMEDIATE,0), (IMMEDIATE,1), (IMMEDIATE,2)])

  def test_exec_write_delays_masked_lds(self):
    for op in [ins.ds_load_b32(vdst=v[2],addr=v[0]), ins.ds_store_b32(addr=v[0],data0=v[1])]:
      code = b"".join(x.to_bytes() for x in [ins.s_mov_b32(EXEC_LO,0), op, ins.s_waitcnt(0), ins.s_endpgm()])
      kernel, trace = ctypes.create_string_buffer(code), []
      run_asm(ctypes.addressof(kernel), len(code), 1, 1, 1, 32, 1, 1, 0, trace=trace)
      decoded = amd_decode(code, "rdna3")
      body = [Instruction.decode(decoded[e.pc], e.lds_addr, e.exec_mask) for e in trace[0][:-1]]
      self.assertEqual(schedule(body), [(0,2), (7,None), (8,None)])

  def test_masked_lds_with_pending_request(self):
    for op, waits in [(ins.ds_load_b32(vdst=v[2],addr=v[0]),[39,63]), (ins.ds_store_b32(addr=v[0],data0=v[1]),[41,65])]:
      for stride, completion in zip((0,128), waits):
        code = b"".join(x.to_bytes() for x in [op, ins.s_mov_b32(EXEC_LO,0), op, ins.s_waitcnt(0)])
        body = [Instruction.decode(x, tuple(i*stride for i in range(32)), mask)
                for x, mask in zip(amd_decode(code, "rdna3").values(), [0xffffffff]*2+[0]*2)]
        self.assertEqual(schedule(body), [(0,3), (1,3), (8,11), (completion,None)])

  def test_vector_operands_delay_lds_issue(self):
    for reg, consumer in [(v[0], ins.ds_load_b32(vdst=v[2], addr=v[0])), (v[1], ins.ds_store_b32(addr=v[0], data0=v[1]))]:
      code = ins.v_mov_b32_e32(reg, 0).to_bytes() + consumer.to_bytes()
      body = [Instruction.decode(x, (0,)*32) for x in amd_decode(code, "rdna3").values()]
      self.assertEqual(schedule(body), [(0,6), (15,18)])

  def test_store_request_slot_limit(self):
    code = ins.ds_store_b32(addr=v[0], data0=v[1]).to_bytes()*18
    body = [Instruction.decode(x, tuple(i*128 for i in range(32)), 0xffff) for x in amd_decode(code, "rdna3").values()]
    self.assertEqual([execute for _, execute in schedule(body)], list(range(3,37,2)) + [42])

  def test_store_issue_backpressure(self):
    code = ins.ds_store_b32(addr=v[0], data0=v[1]).to_bytes()*16
    body = [Instruction.decode(x, tuple(range(0, 128, 4))) for x in amd_decode(code, "rdna3").values()]
    for simd, expected in [(0,list(range(13))+[15,16,19]), (2,list(range(10))+[12,13,16,17,20,21])]:
      self.assertEqual([issue for issue, _ in schedule(body, simd)], expected)

  def test_scalar_issue_bypasses_full_lds_queue(self):
    code = ins.ds_store_b32(addr=v[0],data0=v[1]).to_bytes()*10 + ins.s_add_u32(s[0],s[0],1).to_bytes()
    body = [Instruction.decode(x, (0,)*32) for x in amd_decode(code, "rdna3").values()]
    self.assertEqual(schedule(body, simd=2)[-1], (10,14))

  def test_load_queue_backpressure(self):
    code = ins.ds_load_b32(vdst=v[2], addr=v[0]).to_bytes()*27 + ins.s_waitcnt(0).to_bytes()
    body = [Instruction.decode(x, tuple(i*128 for i in range(32)), 3) for x in amd_decode(code, "rdna3").values()]
    self.assertEqual(schedule(body), [(i, i+3) for i in range(26)] + [(26, 32), (84, None)])

  def test_partial_wait_preserves_outstanding_requests(self):
    for limit, waits in [(0, [34, 35]), (1, [32, 34]), (2, [4, 34]), (63, [4, 34])]:
      code = ins.ds_load_b32(vdst=v[2], addr=v[0]).to_bytes()*2
      code += ins.s_waitcnt(0xfc07 | (limit<<4)).to_bytes() + ins.s_waitcnt(0).to_bytes()
      body = [Instruction.decode(x, tuple(i*8 for i in range(32))) for x in amd_decode(code, "rdna3").values()]
      self.assertEqual(schedule(body), [(0, 3), (1, 4), (waits[0], None), (waits[1], None)])

  def test_active_lane_bank_conflicts(self):
    code = ins.ds_load_b32(vdst=v[2], addr=v[0]).to_bytes() + ins.s_waitcnt(0).to_bytes()
    for stride, mask, completion in [(0, 0xffffffff, 31), (4, 0xffffffff, 31), (8, 0xffff, 31),
                                     (8, 0xffffffff, 32), (128, 0xffff, 46), (128, 0xffffffff, 62)]:
      body = [Instruction.decode(x, tuple(i*stride for i in range(32)), mask) for x in amd_decode(code, "rdna3").values()]
      self.assertEqual(schedule(body), [(0, 3), (completion, None)])

  def test_store_operand_throughput(self):
    code = ins.ds_store_b32(addr=v[0], data0=v[1]).to_bytes()*2 + ins.s_waitcnt(0).to_bytes()
    body = [Instruction.decode(x, tuple(range(0, 128, 4))) for x in amd_decode(code, "rdna3").values()]
    packets = list(decode(sqtt_trace(body)))
    self.assertEqual([p._time for p in packets if isinstance(p, VMEMEXEC)], [3, 5])
    self.assertEqual([p._time for p in packets if isinstance(p, IMMEDIATE)], [35])

  def test_first_full_store_queue_credit(self):
    store = ins.ds_store_b32(addr=v[0], data0=v[1])
    code = b"".join(x.to_bytes() for x in [store]*15+[ins.s_nop(0)]+[store]*11)
    body = [Instruction.decode(x, tuple(i*16 for i in range(32))) for x in amd_decode(code, "rdna3").values()]
    self.assertEqual(schedule(body, 2)[23], (35, 47))

  def test_load_credit_offer_continues(self):
    setup = [ins.v_lshlrev_b32_e32(v[0],4,v[0]), ins.v_mov_b32_e32(v[1],3), ins.v_mov_b32_e32(v[5],1),
             ins.s_mov_b32(s[12],1), ins.s_nop(0), ins.s_nop(15), ins.s_nop(15)]
    body = []
    for i, kind in enumerate("slslsslsslssllsssssssslls"):
      if i == 4: body.append(ins.s_nop(1))
      body.append(ins.ds_store_b32(addr=v[0],data0=v[1]) if kind == "s" else ins.ds_load_b32(vdst=v[2],addr=v[0]))
    code = b"".join(x.to_bytes() for x in setup+body)
    program = [Instruction.decode(x, tuple(i*16 for i in range(32))) for x in amd_decode(code, "rdna3").values()]
    self.assertEqual(schedule(program, 0)[31], (70, 83))

  def test_full_load_queue_trace_credit(self):
    setup = [ins.v_lshlrev_b32_e32(v[0],5,v[0]), ins.v_mov_b32_e32(v[1],3), ins.v_mov_b32_e32(v[5],1),
             ins.s_mov_b32(s[12],1), ins.s_nop(0), ins.s_nop(15), ins.s_nop(15)]
    body = [ins.ds_load_b32(vdst=v[2],addr=v[0]) for _ in range(34)]
    body.insert(9, ins.s_nop(0))
    code = b"".join(x.to_bytes() for x in setup+body)
    program = [Instruction.decode(x, tuple(i*32 for i in range(32))) for x in amd_decode(code, "rdna3").values()]
    events = schedule(program)
    self.assertEqual(events[31][1]-events[len(setup)][0], 29)

  def test_load_store_bank_phases(self):
    load, store = ins.ds_load_b32(vdst=v[2],addr=v[0]), ins.ds_store_b32(addr=v[0],data0=v[1])
    for pair, execution, waits in [([store,load],5,[35,96,64,64]), ([load,store],4,[34,94,62,62])]:
      code = b"".join(x.to_bytes() for x in pair+[ins.s_waitcnt(0)])
      for (stride, mask), wait in zip([(4,0xffffffff), (128,0xffffffff), (128,0xffff), (128,0xffff0000)], waits):
        with self.subTest(pair=pair, stride=stride, mask=mask):
          body = [Instruction.decode(x, tuple(i*stride for i in range(32)), mask) for x in amd_decode(code, "rdna3").values()]
          self.assertEqual(schedule(body), [(0,3), (1,execution), (wait,None)])

class TestControlTiming(unittest.TestCase):

  def test_exec_branch_dependency(self):
    for branch, next_issue in [(ins.s_cbranch_execz,17), (ins.s_cbranch_execnz,10)]:
      code = b"".join(x.to_bytes() for x in [ins.s_mov_b32(EXEC_LO,0), branch(0), ins.s_mov_b32(s[4],7), ins.s_endpgm()])
      kernel, trace = ctypes.create_string_buffer(code), []
      run_asm(ctypes.addressof(kernel), len(code), 1, 1, 1, 32, 1, 1, 0, trace=trace)
      decoded = amd_decode(code, "rdna3")
      body = [Instruction.decode(decoded[e.pc], branch_taken=e.branch_taken) for e in trace[0][:-1]]
      self.assertEqual(schedule(body), [(0,2), (7,None), (next_issue,next_issue+2)])

  def test_loop_condition_and_redirect(self):
    code = b"".join(x.to_bytes() for x in [ins.s_mov_b32(s[4], 2), ins.s_sub_u32(s[4], s[4], 1),
                                         ins.s_cmp_lg_u32(s[4], 0), ins.s_cbranch_scc1(-3), ins.s_endpgm()])
    kernel, trace = ctypes.create_string_buffer(code), []
    run_asm(ctypes.addressof(kernel), len(code), 1, 1, 1, 32, 1, 1, 0, trace=trace, trace_limit=8)
    decoded = amd_decode(code, "rdna3")
    body = [Instruction.decode(decoded[e.pc], branch_taken=e.branch_taken) for e in trace[0][1:-1]]
    self.assertEqual(schedule(body), [(0, 4), (1, 6), (11, None), (21, 25), (22, 27), (32, None)])

  def test_consecutive_nops(self):
    code = b"".join(x.to_bytes() for x in [ins.s_add_u32(s[0], s[0], 1), ins.s_nop(0), ins.s_nop(0), ins.s_add_u32(s[1], s[1], 1)])
    self.assertEqual(schedule([Instruction.decode(x) for x in amd_decode(code, "rdna3").values()]),
                     [(0, 4), (3, None), (4, None), (5, 7)])

  def test_prefetch_distance_issue(self):
    code = b"".join(x.to_bytes() for x in [ins.s_mov_b32(s[12], 1), ins.s_set_inst_prefetch_distance(3), ins.s_nop(15)])
    self.assertEqual(schedule([Instruction.decode(x) for x in amd_decode(code, "rdna3").values()]), [(0, 2), (3, None), (19, None)])

  def test_nop_leaves_alu_running(self):
    code = (ins.v_add_f32_e32(v[96], 1.0, v[0]).to_bytes() + ins.s_nop(7).to_bytes()) * 2
    packets = list(decode(sqtt_trace([Instruction.decode(x) for x in amd_decode(code, "rdna3").values()])))
    self.assertEqual([(type(p), p._time) for p in packets if isinstance(p, (VALUINST, ALUEXEC, IMMEDIATE))],
                     [(VALUINST, 0), (ALUEXEC, 8), (IMMEDIATE, 10), (VALUINST, 11), (ALUEXEC, 18), (IMMEDIATE, 21)])

class TestInstructionTrace(unittest.TestCase):
  def test_loop(self):
    code = b"".join(x.to_bytes() for x in [ins.s_mov_b32(s[4], 3), ins.s_sub_u32(s[4], s[4], 1),
                                         ins.s_cmp_lg_u32(s[4], 0), ins.s_cbranch_scc1(-3), ins.s_endpgm()])
    kernel, trace = ctypes.create_string_buffer(code), []
    run_asm(ctypes.addressof(kernel), len(code), 1, 1, 1, 32, 1, 1, 0, trace=trace, trace_limit=16)
    self.assertEqual([(e.pc, e.exec_mask) for e in trace[0]], [(pc, 0xffffffff) for pc in [0, 4, 8, 12, 4, 8, 12, 4, 8, 12, 16]])
    self.assertEqual([e.branch_taken for e in trace[0] if e.branch_taken is not None], [True, True, False])

  def test_branch_to_next_instruction(self):
    code = b"".join(x.to_bytes() for x in [ins.s_cmp_eq_u32(0, 0), ins.s_cbranch_scc1(0),
                                         ins.s_cmp_lg_u32(0, 0), ins.s_cbranch_scc1(0), ins.s_endpgm()])
    kernel, trace = ctypes.create_string_buffer(code), []
    run_asm(ctypes.addressof(kernel), len(code), 1, 1, 1, 32, 1, 1, 0, trace=trace, trace_limit=5)
    self.assertEqual([e.branch_taken for e in trace[0] if e.branch_taken is not None], [True, False])

  def test_wave_masks(self):
    code = ins.s_mov_b32(EXEC_LO, 5).to_bytes() + ins.s_endpgm().to_bytes()
    kernel, trace = ctypes.create_string_buffer(code), []
    run_asm(ctypes.addressof(kernel), len(code), 2, 1, 1, 33, 1, 1, 0, trace=trace, trace_limit=2)
    self.assertEqual(trace, [[TraceEvent(0, mask), TraceEvent(4, 5)] for mask in [0xffffffff, 1, 0xffffffff, 1]])

  def test_lds_addresses(self):
    code = b"".join(x.to_bytes() for x in [ins.v_lshlrev_b32_e32(v[3], 2, v[0]),
                                         ins.ds_store_b32(addr=v[3], data0=v[0], offset0=16), ins.s_endpgm()])
    kernel, trace = ctypes.create_string_buffer(code), []
    run_asm(ctypes.addressof(kernel), len(code), 1, 1, 1, 3, 1, 1, 0, rsrc2=0x19c | (1<<15), trace=trace, trace_limit=3)
    self.assertEqual(trace[0][1], TraceEvent(4, 7, (0, 4, 8) + (0,)*29))

  def test_trace_overflow(self):
    code = ins.s_mov_b32(s[4], 1).to_bytes() + ins.s_endpgm().to_bytes()
    kernel, trace = ctypes.create_string_buffer(code), []
    with self.assertRaisesRegex(RuntimeError, "instruction trace exceeds 1 records per wave"):
      run_asm(ctypes.addressof(kernel), len(code), 1, 1, 1, 32, 1, 1, 0, trace=trace, trace_limit=1)
    self.assertEqual(trace, [])

if __name__ == "__main__": unittest.main()
