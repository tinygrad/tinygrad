import unittest
from tinygrad.codegen import to_program
from tinygrad.codegen.late.regalloc import LinearScanRegallocContext
from tinygrad.renderer.isa import IselContext, LinearContext, vdef
from tinygrad.dtype import dtypes
from tinygrad.helpers import Target
from tinygrad.renderer.amd import dsl
from tinygrad.renderer.isa.rdna3 import PseudoOps, RDNA3Renderer, VGPR, encode, vgpr_block
from tinygrad.runtime.autogen.amd.rdna3 import ins
from tinygrad.uop.ops import KernelInfo, Ops, UOp

def compile_store(val):
  out = UOp.param(0, val.dtype, 1)
  sink = out[0].store(val).sink(arg=KernelInfo(opts_to_apply=()))
  program = to_program(sink, RDNA3Renderer(Target("AMD", arch="gfx1100")))
  return [encode(x) for x in program.src[1].src]

class TestRDNA3Renderer(unittest.TestCase):
  def test_inline(self):
    a = UOp.param(1, dtypes.float32, 1)[0].load()
    prog = compile_store(a + UOp.cconst(1, a.dtype))
    load, = [i for i in prog if i.op is ins.global_load_b32.args[0]]
    add, = [i for i in prog if i.op is ins.v_add_f32_e32.args[0]]
    self.assertEqual(add.to_bytes(), ins.v_add_f32_e32(add.vdst, 1.0, load.vdst).to_bytes())

  def test_shift_register_operand(self):
    a = UOp.param(1, dtypes.uint32, 1)[0].load()
    prog = compile_store(UOp.cconst(83, a.dtype) << a)
    shift, = [i for i in prog if i.op is ins.v_lshlrev_b32_e32.args[0]]
    move, = [i for i in prog if i.op is ins.v_mov_b32_e32.args[0] and i._literal == 83]
    self.assertEqual(shift.vsrc1, move.vdst)

  def test_fma_literals(self):
    a = UOp.param(1, dtypes.float32, 1)[0].load()
    for other in (3.25, 5.25):
      prog = compile_store(a.alu(Ops.MULACC, UOp.cconst(3.25, a.dtype), UOp.cconst(other, a.dtype)))
      fma, = [i for i in prog if i.op is ins.v_fma_f32.args[0]]
      self.assertEqual(fma.literal, 0x40500000)
      moves = [i for i in prog if i.op is ins.v_mov_b32_e32.args[0] and i._literal is not None]
      if other == 3.25:
        self.assertEqual(moves, [])
        self.assertEqual(fma.src2, dsl.LIT)
      else:
        move, = moves
        self.assertEqual(move.literal, 0x40a80000)
        self.assertEqual(move.vdst, fma.src2)

  def test_block_overlap(self):
    ren, ctx, dt = RDNA3Renderer(Target("AMD", arch="gfx1100")), IselContext(), dtypes.uint32
    def mov(choices): return UOp.ins(ins.v_mov_b32_e32, (UOp.cconst(1, dt),), dt, *ctx.vreg(dt, choices))
    pair = UOp.ins(PseudoOps.PACK_REGS, (UOp.cconst(1, dt), UOp.cconst(2, dt)), dt, *ctx.vreg(dt, vgpr_block(2)[:1], (2,)))
    scalar = mov(VGPR[2:4])
    reuse = mov(VGPR[2:3])
    use = UOp.ins("use", (pair, scalar), dtypes.void)
    ra = LinearScanRegallocContext(LinearContext(ren), [pair, scalar, use, reuse], ren)
    self.assertEqual(ra.reals[0][vdef(pair)].src, VGPR[1:3])
    self.assertIs(ra.reals[1][vdef(scalar)], VGPR[3])
    self.assertIs(ra.reals[3][vdef(reuse)], VGPR[2])

  def test_pack_regs(self):
    out, inp = (UOp.param(i, dtypes.float32, 4) for i in range(2))
    a, b = inp[0].load(), inp[2].load()
    sink = out.store(UOp.stack(b, a, b, UOp.cconst(1., a.dtype))).sink(arg=KernelInfo(opts_to_apply=()))
    prog = to_program(sink, RDNA3Renderer(Target("AMD", arch="gfx1100")))
    code = [encode(x) for x in prog.src[1].src]
    store, = [i for i in code if i.op is ins.global_store_b128.args[0]]
    loads = {i.vdst for i in code if i.op is ins.global_load_b32.args[0]}
    moves = [i for i in code if i.op is ins.v_mov_b32_e32.args[0] and i.src0 in loads]
    base = store.data.offset
    self.assertEqual([m.vdst.offset for m in moves], [base, base+1, base+2])
    self.assertEqual({moves[0].src0, moves[1].src0}, loads)
    self.assertEqual(moves[0].src0, moves[2].src0)
    self.assertIn(ins.v_mov_b32_e32(dsl.v[base-256+3], 1.).to_bytes(), [i.to_bytes() for i in code])
