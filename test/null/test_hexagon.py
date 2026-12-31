import unittest
from tinygrad.codegen import to_program
from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.helpers import Target
from tinygrad.renderer import CompileError
from tinygrad.renderer.hexagon import GPR, H, HexagonRenderer, encode
from tinygrad.renderer.isa import rdef, regs
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, UOp, dtypes

class TestHexagon(unittest.TestCase):
  def test_encodings(self):
    # llvm-mc --arch=hexagon -mcpu=hexagonv65 --show-encoding
    cases = [
      (H.MOV, (20, 21), "14c07570"),
      (H.MOVi, (20, -32768), "14c08078"),
      (H.MOVi, (20, 32767), "f4ff5f78"),
      (H.MOVi, (20, 305419896), "5951230114c70078"),
      (H.ADDi, (20, 21, -1234568), "a574fe0f14c715b0"),
      (H.ADDASL, (20, 21, 30, 2), "54d51ec4"),
      (H.ADDASL, (20, 21, 30, 7), "f4d51ec4"),
      (H.ASR, (20, 21, 30), "14de55c6"),
      (H.LSR, (20, 21, 30), "54de55c6"),
      (H.MPYI, (20, 21, 30), "14de15ed"),
      (H.SXTB, (20, 21), "14c0b570"),
      (H.SXTH, (20, 21), "14c0f570"),
      (H.ZXTB, (20, 21), "f4df1576"),
      (H.ZXTH, (20, 21), "14c0d570"),
      (H.SFADD, (20, 21, 30), "14de15eb"),
      (H.RECIP, (20, 21, 30), "b4def5eb"),
      (H.FIXUPN, (20, 21, 30), "14ded5eb"),
      (H.FIXUPD, (20, 21, 30), "34ded5eb"),
      (H.FMA, (20, 20, 21, 30), "d4de15ef"),
      (H.FMS, (20, 20, 21, 30), "f4de15ef"),
      (H.FMASC, (20, 20, 21, 30), "b4de75ef"),
      (H.SFCMPGT, (21, 30), "80def5c7"),
      (H.TOINT, (20, 21), "34c0958b"),
      (H.MUX, (20, 21, 30), "14de15f4"),
      (H.SETNE, (20,), "14e0007a"),
      (H.LDB, (20, 21, -4), "94ff1597"),
      (H.LDUB, (20, 21, -4), "94ff3597"),
      (H.LDH, (20, 21, -4), "d4ff5597"),
      (H.LDUH, (20, 21, -4), "d4ff7597"),
      (H.LDW, (20, 21, 4096), "4040000014c09591"),
      (H.STB, (21, 30, -4), "fcfe15a7"),
      (H.STW, (21, 30, -4), "fffe95a7"),
      # -mattr=+hvxv65,+hvx-length128b
      (H.VLDU, (18, 21, -768), "f2e21528"),
      (H.VSTU, (21, 18, -768), "f2e23528"),
      (H.VMOV, (18, 21), "f2f5031e"),
      (H.VSPLAT, (18, 21), "32c0b519"),
      (H.VSPLATH, (18, 21), "32c0d519"),
      (H.VADD, (18, 21, 27), "12d55b1c"),
      (H.VADDH, (18, 21, 27), "f2d5bb1f"),
      (H.VMPYIEO, (18, 21, 27), "12d57b1f"),
      (H.VMPYIE, (18, 18, 21, 27), "b2f53b1c"),
      (H.VMPYIH, (18, 21, 27), "92d53b1c"),
      (H.VASR, (18, 21, 27), "12d5bb1f"),
      (H.VLSR, (18, 21, 27), "32d5bb1f"),
      (H.VASL, (18, 21, 27), "92d5bb1f"),
      (H.VASRH, (18, 21, 27), "72d5bb1f"),
      (H.VXOR, (18, 21, 27), "f2d53b1c"),
      (H.VAND, (18, 21, 27), "b2d53b1c"),
      (H.VOR, (18, 21, 27), "d2d53b1c"),
      (H.VGT, (21, 27), "18d59b1f"),
      (H.VGTH, (21, 27), "14d59b1f"),
      (H.VGTU, (21, 27), "28d59b1f"),
      (H.VMUX, (18, 21, 27), "12f5fb1e"),
      (H.VUNPACK, (18, 21), "72d5011e"),
      (H.VUNPACKU, (18, 21), "32d5011e"),
      (H.VPACKE, (18, 21, 27), "72d5db1f"),
      (H.EXTRACT, (18, 21, 27), "32d51b92"),
      (H.COMBINE, (18, 21, 21), "12d5f5f3"),
      (H.VMPY, (0, 21, 27), "00d55b19"),
      (H.VSHUFFH, (18, 21), "f2d5011e"),
      (H.VSHUFF, (18, 27, 5, 21), "72fbad1b"),
      (H.VLSRH, (18, 21, 27), "52d5bb1f"),
      (H.VASLH, (18, 21, 27), "b2d5bb1f"),
      (H.VGTUH, (21, 27), "24d59b1f"),
      (H.VLDU, (18, 29, 1024), "1cc05db0f2c01c28"),
      (H.VSTU, (29, 18, 1024), "1cc05db0f2c03c28"),
      (H.JMP, (-4,), "feffff59"),
      (H.JF, (4660,), "1ae0245c"),
      (H.JF, (74560,), "8d44000000c0205c"),
      (H.RET, (), "00c09f52"),
      (H.TOFLOAT, (20, 21), "14c0558b"), (H.COMBINEi, (20, 22, 128), "0240000014e03673"), (H.SFMPY, (20, 21, 30), "14de55eb"),
      (H.ADD, (20, 21, 30), "14de15f3"), (H.AND, (20, 21, 30), "14de15f1"), (H.OR, (20, 21, 30), "14de35f1"), (H.XOR, (20, 21, 30), "14de75f1"),
      (H.ASL, (20, 21, 30), "94de55c6"), (H.CMPEQ, (21, 30), "00de15f2"), (H.CMPGT, (21, 30), "00de55f2"), (H.CMPGTU, (21, 30), "00de75f2"),
      (H.SFCMPEQ, (21, 30), "60def5c7"), (H.TEST, (21,), "00c01585"), (H.SET, (20,), "34c0007a"), (H.STH, (21, 30, -4), "fefe55a7"),
      (H.LDUB, (20, 21, 4096), "4040000014c03591"), (H.L2FETCH, (21, 22), "00d695a6"),
      (H.VUNPACKB, (18, 21), "52d5011e"), (H.VUNPACKUB, (18, 21), "12d5011e"), (H.VROR, (18, 21, 27), "32d57b19"),
    ]
    for op, args, expected in cases:
      with self.subTest(op=op, args=args): self.assertEqual(encode(op, *args).hex(), expected)
    self.assertEqual({op for op, _, _ in cases}, {op for op in H if isinstance(op.value, tuple)})

  def compile(self, *body):
    return to_program(UOp.sink(*body, arg=KernelInfo(opts_to_apply=())), HexagonRenderer(Target(device="DSP", arch="hexagonv65")))

  def assert_unsupported(self, what, body):
    with self.assertRaisesRegex(RuntimeError, f"no instruction for .*{what}"): self.compile(body)

  def test_address(self):
    out, src = (UOp.param(i, dtypes.int, 1 << 16) for i in range(2))
    i, off = UOp.range(64, 0), UOp.variable("off", 0, 1024)
    ins = self.compile(out[i].store(src[i+off+3]).end(i)).src[1].src
    ops = [u.body.arg.code for u in ins]
    self.assertLess(ops.index(H.ADDASL), ops.index(H.LABEL))
    self.assertIn(12, [u.src[-1].val for u in ins if u.body.arg.code is H.LDW])
    far = UOp.param(1, dtypes.int, 4096)
    ins = self.compile(out[i].store(far[i+2045]).end(i)).src[1].src
    self.assertIn(-12, [u.src[-1].val for u in ins if u.body.arg.code is H.LDW])
    self.assertIn(2048, [u.src[-1].val for u in ins if u.body.arg.code is H.MOVi])
    for dt in (dtypes.uint8, dtypes.uint16):
      idx = i.cast(dt) + UOp.cconst(dt.max, dt)
      self.assertIn(dt.max, [u.src[-1].val for u in self.compile(out[i].store(src[idx]).end(i)).src[1].src if u.body.arg.code is H.MOVi])

  def test_vector_address(self):
    out, src = (UOp.param(i, dtypes.int, 4096) for i in range(2))
    i, j, k = (UOp.range(n, a, AxisType.WEAK) for a,n in enumerate((8, 16, 32)))
    opts = (Opt(OptOps.SPLIT, 2, (32, AxisType.UPCAST)),)
    idx = i*512+j*32+k
    ast = out[idx].store(src[idx]+1).end(k).end(j).end(i).sink(arg=KernelInfo(opts_to_apply=opts))
    ops = [u.body.arg.code for u in to_program(ast, HexagonRenderer(Target(device="DSP", arch="hexagonv65"))).src[1].src]
    _, start, end, _ = [n for n,op in enumerate(ops) if op is H.LABEL]
    self.assertEqual(ops[start:end].count(H.ADDASL), 2)

  def test_division(self):
    out, x, y = (UOp.param(j, dtypes.int, 1)[0] for j in range(3))
    self.assert_unsupported(Ops.TRUNCDIV, out.store(x.alu(Ops.TRUNCDIV, y)))

  def test_call(self):
    with self.assertRaisesRegex(RuntimeError, "can't call f"): self.compile(UOp.native("f", dtype=dtypes.void).call())

  def test_dtypes(self):
    out, x = UOp.param(0, dtypes.int, 1)[0], UOp.param(1, dtypes.int, 1)[0]
    for y in (x.cast(dtypes.double) < 2.5, x.cast(dtypes.double).eq(2.5)): self.assert_unsupported(dtypes.double, out.store(y.cast(dtypes.int)))

  def test_casts(self):
    for a, b in ((dtypes.float, dtypes.uint), (dtypes.uint, dtypes.float)):
      self.assert_unsupported(Ops.CAST, UOp.param(0, b, 1)[0].store(UOp.param(1, a, 1)[0].cast(b)))

  def test_special(self):
    i = UOp.special(4, "gidx0")
    self.assert_unsupported(Ops.SPECIAL, UOp.param(0, dtypes.int, 4)[i].store(UOp.param(1, dtypes.int, 4)[i]))

  def test_lane_read(self):
    i, k = UOp.range(1024, 0, AxisType.WEAK), UOp.range(32, 1, AxisType.WEAK)
    out, x = UOp.param(0, dtypes.float, 1024), UOp.param(1, dtypes.float, 32768)
    opts = (Opt(OptOps.SPLIT, 1, (32, AxisType.UPCAST)),)
    ast = out[i].store(x[i*32+k].reduce(k, arg=(Ops.ADD, 0))).end(i).sink(arg=KernelInfo(opts_to_apply=opts))
    prg = to_program(ast, HexagonRenderer(Target(device="DSP", arch="hexagonv65")))
    self.assertEqual(sum(u.body.arg.code is H.EXTRACT for u in prg.src[1].src), 32)

  def test_range_dtype(self):
    out = UOp.param(0, dtypes.int, 1)
    def loop(dt):
      i = UOp.range(2**31+1, 0, dtype=dt)
      return out[0].store(out.after(i)[0]^1).end(i)
    self.assertIn(H.CMPGTU, [u.body.arg.code for u in self.compile(loop(dtypes.uint)).src[1].src])
    for dt in dtypes.int64s: self.assert_unsupported(f"{Ops.RANGE} on {dt}", loop(dt))

  def test_vector_reduction(self):
    i, j = UOp.range(64, 0, AxisType.WEAK), UOp.range(32, 1, AxisType.WEAK)
    x = UOp.param(1, dtypes.int, 2048)[i*32+j].reduce(i, arg=Ops.MAX).reduce(j, arg=Ops.MAX)
    ast = UOp.param(0, dtypes.int, 1)[0].store(x).sink(arg=KernelInfo())
    ins = to_program(ast, HexagonRenderer(Target(device="DSP", arch="hexagonv65"))).src[1].src
    self.assertEqual(sum(u.body.arg.code is H.VLDU for u in ins), 8)

  def test_callee_saved_pair(self):
    # the long prefetch writes both registers of a pair, the caller gets both back
    out, x = UOp.param(0, dtypes.uint, 3), UOp.param(1, dtypes.uint, 3*8192)
    i, j = UOp.range(3, 0), UOp.range(8192, 1)
    ins = self.compile(out[i].store(x[i*8192+j].reduce(j, arg=(Ops.ADD, 0))).end(i)).src[1].src
    written = {r for u in ins if u.dtype is not dtypes.void for r in regs(u)} & set(GPR[16:28])
    self.assertEqual(written, {GPR[16], GPR[17]})
    self.assertEqual({rdef(u) for u in ins if u.body.arg.code is H.LDW and u.src[1] is GPR[29]}, written)

  def test_sink_value(self):
    out, x = UOp.param(0, dtypes.int, 1)[0], UOp.param(1, dtypes.int, 1)[0]
    self.assertIs(self.compile(out.store(3), x.load()).src[1].src[-1].body.arg.code, H.RET)

  def test_unrolled_matvec(self):
    out, a, b = UOp.param(0, dtypes.int, 32), UOp.param(1, dtypes.int16, 4), UOp.param(2, dtypes.int16, 128)
    i, k = UOp.range(32, 0, AxisType.WEAK), UOp.range(4, 1, AxisType.WEAK)
    x = (a[k].cast(dtypes.int)*b[k*32+i].cast(dtypes.int)).reduce(k, arg=(Ops.ADD, 0))
    opts = (Opt(OptOps.TC, 0, (-1, 1, 1)), Opt(OptOps.SPLIT, 6, (0, AxisType.UPCAST)))
    ast = out[i].store(x).end(i).sink(arg=KernelInfo(opts_to_apply=opts))
    ops = [u.body.arg.code for u in to_program(ast, HexagonRenderer(Target(device="DSP", arch="hexagonv65"))).src[1].src]
    self.assertEqual(ops.count(H.VMPY), 2)
    self.assertNotIn(H.ADD, ops)

  def test_large_prefetch(self):
    out, x = UOp.param(0, dtypes.int, 4), UOp.param(1, dtypes.int, 4*16384)
    i, k = UOp.range(4, 0), UOp.range(16384, 1)
    ins = self.compile(out[i].store(x[i*16384+k].reduce(k, arg=(Ops.ADD, 0))).end(i)).src[1].src
    self.assertIn(H.L2FETCH, [u.body.arg.code for u in ins])
    self.assertIn(128<<16 | (511+64), [u.src[1].val for u in ins if u.body.arg.code is H.MOVi])

  def test_shift_right(self):
    for dt, op in ((dtypes.int, H.ASR), (dtypes.uint, H.LSR)):
      out, x, y = (UOp.param(j, dt, 1)[0] for j in range(3))
      self.assertIn(op, [u.body.arg.code for u in self.compile(out.store(x >> y)).src[1].src])

  def test_vector_shift_counts(self):
    # the counts are read from lanes of the same width
    i = UOp.range(32, 0, AxisType.UPCAST)
    out, x, counts = (UOp.param(j, dt, 32)[i] for j,dt in enumerate((dtypes.int16, dtypes.int16, dtypes.uint)))
    for op in (Ops.SHL, Ops.SHR): self.assert_unsupported(op, out.store(x.alu(op, counts)).end(i))

  def test_far_jump(self):
    # a JF reaches 64 KB, further it takes a constant extender
    out, i = UOp.param(0, dtypes.int, 1), UOp.range(4, 0)
    ren, prg = HexagonRenderer(Target(device="DSP", arch="hexagonv65")), self.compile(out[0].store(i).end(i))
    lst = list(prg.src[1].src)
    st = next(j for j,u in enumerate(lst) if u.body.arg.code is H.STW)
    far = ren.asm(prg.replace(src=(prg.src[0], UOp(Ops.LINEAR, src=(*lst[:st], *[lst[st]]*20000, *lst[st+1:])))))
    jf = 4*next(j for j,u in enumerate([u for u in lst if u.body.arg.code is not H.LABEL]) if u.body.arg.code is H.JF)
    end = len(far)-4
    self.assertEqual(far[jf:jf+8], encode(H.JF, end-jf))
    self.assertEqual(far[end-4:end], encode(H.JMP, jf-4-(end-4)))

  def test_source(self):
    prg = UOp(Ops.PROGRAM, src=(UOp.sink(arg=KernelInfo("f")), UOp(Ops.LINEAR), UOp(Ops.SOURCE, arg="void f(void) {} ")))
    with self.assertRaisesRegex(CompileError, "can't compile source code"): to_program(prg, HexagonRenderer(Target(device="DSP")))

  def test_frame_limit(self):
    ren = HexagonRenderer(Target(device="DSP"))
    ren.frame(14336)
    with self.assertRaisesRegex(RuntimeError, "stack frame too large"): ren.frame(14344)

if __name__ == "__main__": unittest.main()
