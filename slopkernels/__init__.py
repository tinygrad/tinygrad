"""slopkernels: optional AMD RDNA3/RDNA4/CDNA templated UIR kernels (always round-tripped through tinygrad/llm/kernels/)."""
from __future__ import annotations

import functools, os, pathlib, threading
from collections.abc import Callable
from dataclasses import replace

from tinygrad import Context, UOp, dtypes
from tinygrad.dtype import AddrSpace, DType
from tinygrad.uop.ops import AxisType, Ops, ParamArg, PatternMatcher, UPat, graph_rewrite
from tinygrad.uop.symbolic import symbolic
from tinygrad.uop.uir import parse_uir, render_uir

from slopkernels.src import amd as _amd, amd_gguf as _gguf

_UIR_PM = PatternMatcher([
  (UPat(Ops.WHERE, dtype=dtypes.void, src=(UPat.var("c", dtype=dtypes.bool).logical_not(), UPat.var("t"), UPat.var("f"))),
   lambda c, t, f: UOp(Ops.WHERE, src=(c, f, t))),
  (UPat(Ops.WHERE, dtype=dtypes.void, src=(UPat.var("a"), UPat(Ops.WHERE, dtype=dtypes.void, src=(UPat.var("b"), UPat.var("c"), UPat.var("d"))),
                                           UPat.var("d"))), lambda a, b, c, d: UOp(Ops.WHERE, src=(a & b, c, d))),
  (UPat(Ops.WHERE, dtype=dtypes.void, src=(UPat.var("a"), UPat(Ops.WHERE, dtype=dtypes.void, src=(UPat.var("b"), UPat.var("c"), UPat.var("d"))),
                                           UPat.var("c"))), lambda a, b, c, d: UOp(Ops.WHERE, src=(a & b.logical_not(), d, c))),
  (UPat(Ops.WHERE, dtype=dtypes.void, src=(UPat.var("a"), UPat.var("c"),
                                           UPat(Ops.WHERE, dtype=dtypes.void, src=(UPat.var("b"), UPat.var("c"), UPat.var("d"))))),
   lambda a, b, c, d: UOp(Ops.WHERE, src=(a | b, c, d))),
  (UPat(Ops.END, name="e"), lambda e: (
    e.src[0] if not (r := tuple(x for x in e.src[1:] if x.op is Ops.RANGE)) else e.replace(src=(e.src[0], *r)))
   if any(x.op is not Ops.RANGE for x in e.src[1:]) else None),
]) + PatternMatcher([(p, f) for p, f in symbolic.patterns if not (p.op is not None and Ops.AFTER in p.op)
                     and getattr(f, "__name__", "") != "fold_where_closure"])

UIR_DIR = pathlib.Path(__file__).resolve().parent.parent / "tinygrad" / "llm" / "kernels"
_DTYPES: dict[str, DType] = {v.name: v for v in vars(type(dtypes)).values() if isinstance(v, DType)}

def _p(slot:int, shape:tuple[int|UOp, ...], dt:str|DType) -> UOp: return UOp.param(slot, dt if isinstance(dt, DType) else _DTYPES[dt], shape)
def _v(slot:int, name:str) -> UOp:
  return UOp.variable(name, 0, 1 << 20).replace(arg=ParamArg(slot, dtypes.weakint, (0, 1 << 20), name, AddrSpace.ALU, None))
def _t(name:str, lo:int|float=1, hi:int|float=1 << 20, dt:DType=dtypes.weakint) -> UOp: return UOp.template(name, (lo, hi), dtype=dt)

def _b_gemv(wdt:str, xdt:str) -> UOp:
  tok, ib, outf, vc = _t("tokens"), _t("in_blks"), _t("out_features"), _t("val_chunk", 1, 4)
  inf = ib * (32 * vc)
  args = (_p(0, (tok, outf), "f32"), _p(1, (outf, inf), wdt), _p(2, (tok, inf), xdt))
  k_base = _amd._amd_f16_gemv_kernel(*args, in_blks=ib, out_features=outf, tokens=tok, val_chunk=vc)
  k_split = _amd._amd_f16_gemv_kernel(*args, in_blks=ib, out_features=outf, tokens=tok, val_chunk=vc, split_k=True)
  if wdt == "bf16":
    k_split8 = _amd._amd_f16_gemv_kernel(*args, in_blks=ib, out_features=outf, tokens=tok, val_chunk=vc, split_k=True, vc_fixed=8)
    k_split = UOp(Ops.WHERE, src=((inf % 256).eq(0), k_split8, k_split))
  vc_eff = UOp.const(4, dtypes.weakint) if wdt == "f16" else ((inf % 256).eq(0).where(8, vc) if wdt == "bf16" else vc)
  n_k_gen = inf // (32 * vc_eff)
  split_ok = ((tok <= 8) & (outf >= 2048) & (n_k_gen >= 8) if wdt == "f32" else (
    (tok.eq(1) | (tok.eq(4) & (outf % 4).eq(0))) & (outf >= 1024) & (n_k_gen >= 4) & (n_k_gen % 4).eq(0) if wdt == "bf16" else
    ((tok.eq(1) & (outf >= 1024)) | ((tok >= 9) & (tok <= 12) & (outf >= 4096) & (outf % 4).eq(0))) & (n_k_gen >= 4)))
  k_gen = UOp(Ops.WHERE, src=(split_ok, k_split, k_base))
  if wdt != "f16": return k_gen
  k_1t = _amd._amd_f16_gemv_kernel(*args, in_blks=ib, out_features=outf, tokens=tok, val_chunk=vc, fdot2_1t=True)
  k_lds = _amd._amd_f16_gemv_kernel(*args, in_blks=ib, out_features=outf, tokens=tok, val_chunk=vc, lds_mt=True, ku_l=4)
  use_1t = tok.eq(1) & (inf >= 512) & (inf % 256).eq(0) & ((outf <= 3072) & (inf >= 8192)).logical_not()
  use_lds = (tok > 1) & (tok <= 8) & (inf % 1024).eq(0) & (outf >= 1024) & (outf % 8).eq(0)
  return UOp(Ops.WHERE, src=(use_1t, k_1t, UOp(Ops.WHERE, src=(use_lds, k_lds, k_gen))))

def _grid_len(qt:UOp) -> UOp:
  tbl = {16: 512, 17: 1024, 18: 256, 19: 4096, 21: 512, 22: 2048}
  return _gguf._qswitch(qt, [(q, UOp.const(tbl.get(q, 1), dtypes.weakint)) for q in _gguf.QUANT_NAMES])

def _b_qgemv() -> UOp:
  qt, tok, inf, outf = _t("qtype", 8, 40), _t("tokens"), _t("in_features", 32), _t("out_features")
  rb, gr = _t("raw_bytes", 1, 1 << 40), _t("group_rows", 0)
  use_sel, xrows, xs, nd = _t("use_sel", 0, 1), _t("x_rows"), _t("x_share", 1, 1024), _t("ndev", 1, 64)
  arch, ne, gl = _t("arch", 0, 12), _t("num_experts", 0, 512), _grid_len(qt)
  p_out, p_raw, p_x = _p(0, (tok, outf), "f32"), _p(1, (rb,), "u8"), _p(2, (xrows, inf), "f32")
  is_moe = use_sel.eq(1)
  p_sel, p_grid = _p(3, (is_moe.where(tok, gl),), "i32"), _p(4, (gl,), "u32")
  expert_bytes = outf * inf * _gguf._qsize(qt) // 256
  local_experts = (rb // expert_bytes).maximum(1)
  def expert(row:UOp) -> UOp: return p_sel[row].cast(dtypes.weakint) - UOp.range(nd, 10, AxisType.DEVICE) * local_experts
  w1 = (inf <= 1024) | (is_moe.logical_not() & tok.eq(1) & (outf <= 1024) & (inf <= 5120)) | (is_moe & (tok >= 16) & (inf <= 2048))
  is_rpw2 = _gguf._qswitch(qt, [(q, UOp.const(q in _gguf._RPW2_QUANTS, dtypes.bool)) for q in _gguf.QUANT_NAMES])
  rpw_dec = (is_rpw2 | (is_moe.logical_not() & tok.eq(1) & (inf >= 12288))).where(
    (inf <= 1024).where(1, (outf % 2).eq(0).where(2, 1)), 1)
  rpw_pre = ((tok <= 32) | (outf % 4).ne(0)).where((outf % 2).eq(0).where(2, 1), 4)
  rpw = (is_moe & (tok >= 16)).where(rpw_pre, rpw_dec)
  wk_cap = (is_moe & (tok >= 16)).where(4, rpw_dec.eq(2).where(8, 16))
  def _gate(row:UOp, base:UOp, q:int, isz:int) -> UOp:
    return base + is_moe.where(expert(row).maximum(0).minimum(local_experts - 1), 0) * (outf * inf * (_gguf.QUANT_SIZES[q] // isz) // 256)
  k_direct = _gguf._direct_gemv_body(
    p_out, p_raw, p_x, (p_grid,), outf, inf, qt, rpw=rpw, wk_cap=wk_cap, w1_cond=w1,
    lds_grid=True, group_rows=gr, gate=_gate, dpp=(arch >= 11),
    xtoken=lambda row: row // xs, row_mask=lambda row: is_moe.logical_not() | ((expert(row) >= 0) & (expert(row) < local_experts)))
  # 2-kernel SDOT4 pipeline for dense small-batch (4..24 tokens) on RDNA3/4
  eff_tok = (gr > 0).where(gr, tok)
  xq, xds = UOp.alloc((tok, inf // 32, 8), dtypes.uint32, slot=0), UOp.alloc((tok, inf // 32, 3), dtypes.float32, slot=1)
  k_q8 = _gguf._quant_q8_1_kernel(_p(0, (tok, inf // 32, 8), "u32"), _p(1, (tok, inf // 32, 3), "f32"), _p(2, (xrows, inf), "f32"), tok, inf)
  is_iq3x = qt.eq(_gguf.IQ3_XXS)
  use_rpw2_s = gr.eq(0) & eff_tok.eq(8) & (outf % 2).eq(0)
  rpw_s = use_rpw2_s.where(2, 1)
  wk_s = use_rpw2_s.where(1, is_iq3x.where((inf >= 2048).where(2, 1), 1))
  wr_s = use_rpw2_s.where((outf % 8).eq(0).where(4, (outf % 4).eq(0).where(2, 1)),
                          is_iq3x.where((outf % 4).eq(0).where(4, 1), (outf % 8).eq(0).where(8, (outf % 4).eq(0).where(4, 1))))
  k_sd = _gguf._sdot4_gemv_kernel(_p(0, (tok, outf), "f32"), _p(1, (rb,), "u8"), _p(2, (tok, inf // 32, 8), "u32"),
                                  _p(3, (tok, inf // 32, 3), "f32"), (_p(4, (gl,), "u32"),), outf, inf, qt,
                                  w_rows=wr_s, waves_k=wk_s, group_rows=gr, rpw=rpw_s)
  cq8 = k_q8.call(xq, xds, p_x)
  k_sdot4_pipe = UOp.sink(k_sd.call(p_out, p_raw, xq.after(cq8), xds.after(cq8), p_grid))
  cond_sdot4 = ((arch >= 11) & is_moe.logical_not() & (inf >= 1024) & (outf % 4).eq(0) & (eff_tok >= 4) &
                (eff_tok <= gr.eq(0).where(24, 15)) & (xrows >= tok) & xs.eq(1))
  # Routed MoE prefill pipelines: shared amd_moe_route + RDNA4 FP8 WMMA / RDNA3 SDOT4 MoE / RDNA3 FP16 WMMA
  ne_safe = ne.maximum(1)
  kt_m, kt_m64 = (inf // 128).maximum(1), (inf // 64).maximum(1)
  is_otf = _gguf._qswitch(qt, [(q, UOp.const(q in _gguf.OTF_FP8_QUANTS, dtypes.bool)) for q in _gguf.QUANT_NAMES])
  is_r3_moe = _gguf._qswitch(qt, [(q, UOp.const(q in _gguf._R3_MOE_QUANTS, dtypes.bool)) for q in _gguf.QUANT_NAMES])
  k_align = qt.eq(_gguf.MXFP4).where(64, qt.eq(_gguf.Q8_0).where(128, 256))
  cond_moe_base = (is_moe & nd.eq(1) & (arch.eq(12) | (tok >= ne)) & ((tok // xs) >= 16) & (ne >= 1) & (ne <= 512) &
                   (outf >= 64) & (outf % 64).eq(0) & (inf >= 256) & (inf % k_align).eq(0) & ((outf * inf) >= 65536))
  cond_moe_sdot = cond_moe_base & ((arch.eq(11) & ((tok <= ne_safe * 4) | is_r3_moe.logical_not())) | (arch.eq(12) & is_otf.logical_not()))
  cond_moe_fp8 = arch.eq(12) & cond_moe_base & is_otf
  cond_moe_r3 = arch.eq(11) & cond_moe_base & is_r3_moe & cond_moe_sdot.logical_not()
  tm_m128 = (tok >= ne_safe * 32).where(2, 1)
  use_r3_lg = (inf % 128).eq(0) & (tok >= ne_safe * 32)
  use_r3_bm32 = (inf % 128).eq(0) & use_r3_lg.logical_not() & (tok >= ne_safe * 8) & (qt.eq(_gguf.Q4_K) | qt.eq(_gguf.Q5_K) | qt.eq(_gguf.MXFP4))
  wm_r3m, wn_r3m = (use_r3_lg | use_r3_bm32).where(2, 1), use_r3_bm32.where(2, 4)
  tm_r3m, tn_r3m = use_r3_lg.where(2, 1), use_r3_bm32.where(2, 1)
  bm_r3m = wm_r3m * tm_r3m * 16
  bk_r3m = ((inf % 128).eq(0) & use_r3_lg.logical_not() & use_r3_bm32.logical_not()).where(128, 64)
  bm_rt = cond_moe_fp8.where((inf % 128).eq(0).where(32 * tm_m128, 16), cond_moe_sdot.where(8, bm_r3m))
  mt_rt = (tok // bm_rt + ne).maximum(1)
  k_rt = _gguf._amd_moe_route_kernel(_p(0, (tok,), "i32"), _p(1, (mt_rt,), "i32"), _p(2, (mt_rt,), "i32"),
                                     _p(3, (mt_rt,), "i32"), _p(4, (2,), "i32"), _p(5, (tok,), "i32"),
                                     num_experts=ne_safe, ndev=nd, bm=bm_rt)
  def _route_call(slot0:int) -> tuple[UOp, UOp, UOp, UOp, UOp]:
    t_i, t_e, t_o, t_c = (UOp.alloc((n,), dtypes.int32, slot=slot0 + j) for j, n in enumerate((tok, mt_rt, mt_rt, mt_rt)))
    t_t = UOp.alloc((2,), dtypes.int32, slot=slot0 + 4)
    cr = k_rt.call(t_i, t_e, t_o, t_c, t_t, p_sel)
    return tuple(a.after(cr) for a in (t_i, t_e, t_o, t_c, t_t))
  def _moe_fp8_pipe(bk_m:int, kt_n:UOp, qts_m:tuple[int, ...], slot0:int) -> UOp:
    tm_m = tm_m128 if bk_m >= 128 else UOp.const(1, dtypes.weakint)
    k_per_qx = bk_m // 16
    ti_m, te_m, to_m, tc_m, tt_m = _route_call(slot0)
    xt_m, xsc_m = UOp.alloc((xrows, kt_n * k_per_qx, 2, 2), dtypes.uint32, slot=slot0 + 5), UOp.alloc((xrows, kt_n), dtypes.float32, slot=slot0 + 6)
    k_qxm = _gguf._rdna4_quant_x_uniq_kernel(_p(0, (xrows, kt_n * k_per_qx, 2, 2), "u32"), _p(1, (xrows, kt_n), "f32"),
                                             _p(2, (xrows, kt_n * bk_m), "f32"), _p(3, (2,), "i32"), bk=bk_m)
    k_fp8m = _gguf._rdna4_gemm_fp8_kernel(_p(0, (tok, outf), "f32"), _p(1, (rb,), "u8"), _p(2, (xrows, kt_n * k_per_qx, 2, 2), "u32"),
                                          _p(3, (xrows, kt_n), "f32"), _p(4, (gl,), "u32"), _p(5, (tok,), "i32"),
                                          _p(6, (mt_rt,), "i32"), _p(7, (mt_rt,), "i32"), _p(8, (mt_rt,), "i32"),
                                          _p(9, (2,), "i32"), out_features=outf, in_features=kt_n * bk_m, ggml_type=qt,
                                          x_share=xs, tm=tm_m, qtypes=qts_m, bk=bk_m)
    cqm = k_qxm.call(xt_m, xsc_m, p_x, tt_m)
    return UOp.sink(k_fp8m.call(p_out, p_raw, xt_m.after(cqm), xsc_m.after(cqm), p_grid, ti_m, te_m, to_m, tc_m, tt_m))
  k_moe_fp8_pipe = UOp(Ops.WHERE, src=((inf % 128).eq(0),
                                       _moe_fp8_pipe(128, kt_m, tuple(sorted(_gguf.OTF_FP8_QUANTS)), 2),
                                       _moe_fp8_pipe(64, kt_m64, (_gguf.MXFP4,), 9)))
  k_r3m = _gguf._rdna3_moe_wmma_kernel(_p(0, (tok, outf), "f32"), _p(1, (rb,), "u8"), _p(2, (xrows, kt_m64 * 64), "f32"),
                                       _p(3, (gl,), "u32"), _p(4, (tok,), "i32"), _p(5, (tok,), "i32"),
                                       _p(6, (mt_rt,), "i32"), _p(7, (mt_rt,), "i32"), _p(8, (mt_rt,), "i32"),
                                       _p(9, (2,), "i32"), out_features=outf, in_features=kt_m64 * 64, ggml_type=qt,
                                       num_experts=ne_safe, x_share=xs, tm=tm_r3m, wm=wm_r3m, wn=wn_r3m, tn=tn_r3m, bk=bk_r3m)
  k_moe_r3_pipe = UOp.sink(k_r3m.call(p_out, p_raw, p_x, p_grid, p_sel, *_route_call(16)))
  xqm, xdsm = UOp.alloc((xrows, inf // 32, 8), dtypes.uint32, slot=21), UOp.alloc((xrows, inf // 32, 3), dtypes.float32, slot=22)
  k_q8m = _gguf._quant_q8_1_kernel(_p(0, (xrows, inf // 32, 8), "u32"), _p(1, (xrows, inf // 32, 3), "f32"), _p(2, (xrows, inf), "f32"), xrows, inf)
  k_sdm = _gguf._sdot4_moe_kernel(_p(0, (tok, outf), "f32"), _p(1, (rb,), "u8"), _p(2, (xrows, inf // 32, 8), "u32"),
                                  _p(3, (xrows, inf // 32, 3), "f32"), _p(4, (gl,), "u32"), _p(5, (tok,), "i32"),
                                  _p(6, (mt_rt,), "i32"), _p(7, (mt_rt,), "i32"), _p(8, (mt_rt,), "i32"), _p(9, (2,), "i32"),
                                  out_features=outf, in_features=inf, qt=qt, x_share=xs, bm=8, w_rows=4, waves_k=1,
                                  rpw=2, stream_w=False)
  cq8m = k_q8m.call(xqm, xdsm, p_x)
  k_moe_sdot_pipe = UOp.sink(k_sdm.call(p_out, p_raw, xqm.after(cq8m), xdsm.after(cq8m), p_grid, *_route_call(23)))
  k_iq4_lds = _gguf._iq4_lds_gemv_kernel(p_out, p_raw, p_x, outf, inf, arch)
  cond_iq4_lds = (arch >= 11) & is_moe.logical_not() & gr.eq(0) & tok.eq(1) & tok.eq(xrows) & qt.eq(_gguf.IQ4_XS) & (inf >= 2048)
  k_sel = UOp(Ops.WHERE, src=(cond_sdot4, k_sdot4_pipe, UOp(Ops.WHERE, src=(cond_iq4_lds, k_iq4_lds, k_direct))))
  return UOp(Ops.WHERE, src=(cond_moe_fp8, k_moe_fp8_pipe, UOp(Ops.WHERE, src=(cond_moe_sdot, k_moe_sdot_pipe,
                                                                               UOp(Ops.WHERE, src=(cond_moe_r3, k_moe_r3_pipe, k_sel))))))

def _b_gemm(kg:int, ln:int) -> UOp:
  qt, mb, mt, inf, outf = _t("qtype", 8, 40), _t("m_blks"), _t("m_tiles", 1, 8), _t("in_features", 32), _t("out_features", 16)
  rb, gl = _t("raw_bytes", 1, 1 << 40), _grid_len(qt)
  tok = mb * (mt * 16)
  p_out, p_raw, p_x, p_grid = _p(0, (tok, outf), "f32"), _p(1, (rb,), "u8"), _p(2, (tok, inf), "f16"), _p(3, (gl,), "u32")
  if kg == 1:  # RDNA3: Direct-A + Single-Buffered-B + 1-Stage Reg Prefetch 2D FP16 WMMA + in-WG K-split (wk=2,4,8)
    c_lg = (tok >= 128) & (tok % 128).eq(0) & (outf % 64).eq(0) & (inf % 128).eq(0) & (((tok // 128) * (outf // 64)) >= 192)
    c_md = (tok >= 64) & (tok % 64).eq(0) & (outf % 32).eq(0) & ((inf % 256).eq(0) | ((inf % 64).eq(0) & (tok >= 256))) & (
      ((tok // 64) * (outf // 32)) >= 96)
    c_wn2 = c_lg & (tok >= 1024) & (outf % 128).eq(0) & (inf % 128).eq(0)
    use_w4 = (tok % 16).eq(0) & (inf >= 256) & (inf % 256).eq(0) & ((tok <= 32) | ((tok * outf) <= 128 * 1024))
    use_w8 = use_w4 & tok.eq(16) & (inf >= 2048)
    use_w2 = c_lg.logical_not() & (tok >= 128) & (tok % 64).eq(0) & (outf % 64).eq(0) & (inf >= 8192) & (inf % 128).eq(0) & (outf > 4096)
    use_wk = use_w4 | use_w2
    wm = use_wk.where(1, c_lg.where(4, c_md.where(2, 1)))
    wn = use_wk.where(use_w4.where(1, 2), c_wn2.where(2, 1))
    tm = use_wk.where(use_w4.where(tok.eq(16).where(1, 2), 4), c_lg.where(2, c_md.where(2, (tok % 32).eq(0).where(2, 1))))
    tn = use_wk.where(use_w4.where(1, 2), c_lg.where(4, c_md.where(2, 1)))
    is_r3_fast = _gguf._qswitch(qt, [(q, UOp.const(q in _gguf._R3_FAST_B_QUANTS, dtypes.bool)) for q in _gguf.QUANT_NAMES])
    bk = use_wk.where(use_w4.where(256, 128), c_lg.where(
      ((inf % 128).eq(0) & (tok >= 256) & is_r3_fast & qt.ne(_gguf.IQ1_S)).where(128, 64),
      c_md.where((inf % 128).eq(0).where(128, 64), (inf % 64).eq(0).where(64, 32))))
    wk = use_wk.where(use_w8.where(8, use_w4.where(4, 2)), 1)
    bm_r3 = wm * tm * 16
    return _gguf._rdna3_gemm_2d_kernel(p_out, p_raw, p_x, p_grid, m_blks=(tok + bm_r3 - 1) // bm_r3, n_blks=outf // (wn * tn * 16),
                                       wm=wm, wn=wn, tm=tm, tn=tn, bk=bk, out_features=outf, in_features=inf, ggml_type=qt, wk=wk)
  if kg != 2:
    return _gguf._quant_linear_f16_wmma_kernel(p_out, p_raw, p_x, p_grid, m_blks=mb, m_tiles=mt, out_features=outf, in_features=inf,
                                               ggml_type=qt, kgroups=kg, lanes=ln)
  # RDNA4: 2/3-stage OTF FP8 2D WMMA (M>=48, N>=2048): quant_x_rm_lg (bk=128) or row_amax+apply (bk=64) -> dense FP8 WMMA -> ZLDS F16 -> F16 WMMA
  mt_tot, kc_d, kt_128 = mb * mt, (inf // 64).maximum(1), (inf // 128).maximum(1)
  xt_d, xsc_d = UOp.alloc((mt_tot, kc_d * 4, 32, 2), dtypes.uint32, slot=0), UOp.alloc((mt_tot, 16), dtypes.float32, slot=1)
  xt_rm, xsc_rm = UOp.alloc((tok, kt_128, 2, 8, 2), dtypes.uint32, slot=2), UOp.alloc((tok,), dtypes.float32, slot=3)
  k_qx_rm = _gguf._rdna4_quant_x_rm_lg_kernel(_p(0, (tok, kt_128, 2, 8, 2), "u32"), _p(1, (tok,), "f32"), _p(2, (tok, kt_128 * 128), "f16"))
  k_ramax = _gguf._rdna4_row_amax_kernel(_p(0, (mt_tot, 16), "f32"), _p(1, (tok, kc_d * 64), "f16"))
  k_qapp = _gguf._rdna4_quant_x_apply_kernel(_p(0, (mt_tot, kc_d * 4, 32, 2), "u32"), _p(1, (mt_tot, 16), "f32"),
                                             _p(2, (tok, kc_d * 64), "f16"))
  fp8_qts = tuple(sorted(_gguf.OTF_FP8_QUANTS))
  fp8_w_qts = tuple(q for q in fp8_qts if q not in (_gguf.IQ2_XS, _gguf.IQ2_XXS))
  p_fp8 = (_p(0, (tok, outf), "f32"), _p(1, (rb,), "u8"), _p(2, (mt_tot, kc_d * 4, 32, 2), "u32"),
           _p(3, (mt_tot, 16), "f32"), _p(4, (gl,), "u32"))
  p_fp8_rm = (_p(0, (tok, outf), "f32"), _p(1, (rb,), "u8"), _p(2, (tok, kt_128, 2, 8, 2), "u32"),
              _p(3, (tok,), "f32"), _p(4, (gl,), "u32"))
  use_m = (tok >= 128)
  use_wn1 = tok.eq(128) & ((outf >= 8192) | (inf >= 16384))
  wk_sm = (use_wn1 & (inf >= 16384) & ((inf // 128) % 2).eq(0)).where(2, 1)
  use_sbuf = (wk_sm > 1) | (tok.eq(128) & (outf >= 8192))
  tm_sm = use_wn1.where(2, use_m.where(((tok % 256).eq(0) | (tok >= 1024)).where(4, 2), 4))
  k_fp8_sm = _gguf._rdna4_gemm_fp8_dense_kernel(*p_fp8_rm, out_features=outf, in_features=kt_128 * 128,
                                                ggml_type=qt, wm=use_wn1.where(4, use_m.where(4, 2)), wn=use_wn1.where(1, 2),
                                                wk=wk_sm, single_buf=use_sbuf, tm=tm_sm,
                                                tn=use_wn1.where(2, use_m.where(2, 1)), bk=128, qtypes=fp8_qts)
  wn_sm64 = (tok.eq(256) & (outf < 8192)).where(1, 2)
  tm_sm64 = (tok.eq(256) & (outf < 8192)).where(4, tm_sm)
  k_fp8_sm64 = _gguf._rdna4_gemm_fp8_dense_kernel(*p_fp8, out_features=outf, in_features=kc_d * 64,
                                                  ggml_type=qt, wm=use_m.where(4, 2), wn=wn_sm64, tm=tm_sm64, tn=use_m.where(2, 1), bk=64,
                                                  qtypes=(_gguf.MXFP4,))
  k_fp8_w = _gguf._rdna4_gemm_fp8_dense_kernel(*p_fp8, out_features=outf, in_features=kc_d * 64,
                                               ggml_type=qt, wm=8, tm=4, tn=4, bk=64, qtypes=fp8_w_qts)
  use_w = (tok >= 1024) & ((tok % 512).eq(0) | (tok >= 2048)) & qt.ne(_gguf.IQ2_XS) & qt.ne(_gguf.IQ2_XXS)
  cqrm = k_qx_rm.call(xt_rm, xsc_rm, p_x)
  cra = k_ramax.call(xsc_d, p_x)
  xsc_r = xsc_d.after(cra)
  cqa = k_qapp.call(xt_d, xsc_r, p_x)
  k_fp8_64 = UOp(Ops.WHERE, src=(use_w, UOp.sink(k_fp8_w.call(p_out, p_raw, xt_d.after(cqa), xsc_r, p_grid)),
                                 UOp.sink(k_fp8_sm64.call(p_out, p_raw, xt_d.after(cqa), xsc_r, p_grid))))
  k_fp8_pipe = UOp(Ops.WHERE, src=(use_w.logical_not() & (inf % 128).eq(0),
                                   UOp.sink(k_fp8_sm.call(p_out, p_raw, xt_rm.after(cqrm), xsc_rm.after(cqrm), p_grid)),
                                   k_fp8_64))
  is_otf = _gguf._qswitch(qt, [(q, UOp.const(q in _gguf.OTF_FP8_QUANTS, dtypes.bool)) for q in _gguf.QUANT_NAMES])
  k_align_fp8 = qt.eq(_gguf.MXFP4).where(64, (qt.eq(_gguf.Q8_0) | qt.eq(_gguf.NVFP4) | qt.eq(_gguf.IQ4_NL)).where(128, 256))
  cond_fp8 = is_otf & (tok >= 48) & (outf >= 2048) & (inf >= 512) & (inf % k_align_fp8).eq(0)
  k_sb = inf // 256
  wk_z = ((k_sb >= 4) & (k_sb % 4).eq(0)).where(4, ((k_sb >= 2) & (k_sb % 2).eq(0)).where(2, 1))
  tn_z = (tok <= 16).where(1, (outf >= 32).where(2, 1))
  k_zlds = _gguf._rdna4_zlds_f16_kernel(p_out, p_raw, p_x, p_grid, tok=tok, out_features=outf, in_features=inf,
                                        ggml_type=qt, waves_k=wk_z, tm=(tok <= 16).where(1, 2), tn=tn_z)
  f16_qts = tuple(sorted(_gguf.SMALL_BLOCK_QUANTS))
  k_f16 = _gguf._quant_linear_f16_wmma_kernel(p_out, p_raw, p_x, p_grid, m_blks=mb, m_tiles=mt, out_features=outf, in_features=inf,
                                              ggml_type=qt, kgroups=kg, lanes=ln, qtypes=f16_qts)
  cond_zlds = (inf >= 256) & (inf % 256).eq(0) & (outf >= 16) & (tok >= 16)
  return UOp(Ops.WHERE, src=(cond_fp8, k_fp8_pipe, UOp(Ops.WHERE, src=(cond_zlds, k_zlds, k_f16))))

def _b_flash_decode(rel:bool=False) -> UOp:
  B, H_KV, G, db, C, nb = _t("B", 1, 64), _t("H_KV", 1, 256), _t("G", 1, 8), _t("d_blks", 1, 8), _t("C", 1, 64), _t("n_blks", 1, 65536)
  voff, H, D, vkl = _t("valid_kv_offset", 0), H_KV * G, db * 64, _v(3 + 2 * rel, "valid_kv_len")
  W, E = (_t("window", 0), _t("extent", 1, 65536)) if rel else (None, 1)
  bhkv = B * H_KV
  c_eff = (bhkv <= 4).where(((nb >= 128) & (db <= 2)).where(16, C),
                            (bhkv <= 8).where((nb >= 256).where(24, (nb >= 64).where(12, C)), C))
  b1 = G * (D * 2 + 8)
  b1_d = ((db >= 4) & (G % 2).eq(0)).where(b1 // 2, b1)
  b1_s = ((db.eq(2) & (G % 4).eq(0) & c_eff.eq(12)).where(b1 // 4, ((db >= 2) & (db <= 4) & (G % 2).eq(0)).where(b1 // 2, b1)))
  w_cap_d = (db.eq(1) | (db >= 4)).where(16, 8)
  w_cap_s = (c_eff >= 24).where(8, 16)
  waves_d = (16 * b1_d <= 65536).where(
    16, (8 * b1_d <= 65536).where(8, (4 * b1_d <= 65536).where(4, (2 * b1_d <= 65536).where(2, 1)))).minimum(w_cap_d)
  waves_s = (16 * b1_s <= 65536).where(
    16, (8 * b1_s <= 65536).where(8, (4 * b1_s <= 65536).where(4, (2 * b1_s <= 65536).where(2, 1)))).minimum(w_cap_s)
  gs_d = ((G % 2).eq(0) & (waves_d >= 2) & (db >= 4)).where(2, 1)
  gs_s = ((G % 4).eq(0) & (waves_s >= 16) & db.eq(2) & c_eff.eq(12)).where(
    4, ((G % 2).eq(0) & (waves_s >= 2) & (db.eq(2) | (db >= 4))).where(2, 1))
  lpt = db.eq(1).where(8, db.eq(2).where(G.eq(1).where(8, 16), 32))
  k_direct = _amd._amd_flash_attention_decode_partial(
    _p(0, (B, H, 1, D), "f32"), None, _p(1, (B, H, 1, D), "f16"), _p(2, (2, B, H_KV, nb * 64, D), "f16"),
    valid_kv_len=vkl + voff, d_blks=db, group=G, waves=waves_d, g_split=gs_d, lanes_per_tok=lpt)
  k_part = _amd._amd_flash_attention_decode_partial(
    _p(0, (B, H, c_eff, D), "f16"), _p(1, (B, H, c_eff, 2), "f32"), _p(2, (B, H, 1, D), "f16"), _p(3, (2, B, H_KV, nb * 64, D), "f16"),
    valid_kv_len=_v(4 + rel, "valid_kv_len") + voff, d_blks=db, group=G, waves=waves_s, g_split=gs_s, lanes_per_tok=lpt, c_cap=c_eff,
    rel=_p(4, (B, H, 1, E), "f32") if rel else None, window=W)
  k_comb4 = _amd._amd_flash_decode_combine(_p(0, (B, H, 1, D), "f32"), _p(1, (B, H, c_eff, D), "f16"), _p(2, (B, H, c_eff, 2), "f32"),
                                           valid_kv_len=_v(3 + rel, "valid_kv_len") + voff, c_cap=c_eff, epl=4,
                                           sink=_p(3, (B, H, 1), "f32") if rel else None)
  k_comb2 = _amd._amd_flash_decode_combine(_p(0, (B, H, 1, D), "f32"), _p(1, (B, H, c_eff, D), "f16"), _p(2, (B, H, c_eff, 2), "f32"),
                                           valid_kv_len=_v(3 + rel, "valid_kv_len") + voff, c_cap=c_eff, epl=2,
                                           sink=_p(3, (B, H, 1), "f32") if rel else None)
  partial, stats = UOp.alloc((B, H, c_eff, D), dtypes.half, slot=0), UOp.alloc((B, H, c_eff, 2), dtypes.float32, slot=1)
  rel_args, sink_args = ((_p(3, (B, H, 1, E), "f32"),), (_p(4, (B, H, 1), "f32"),)) if rel else ((), ())
  cp = k_part.call(partial, stats, _p(1, (B, H, 1, D), "f16"), _p(2, (2, B, H_KV, nb * 64, D), "f16"), *rel_args, vkl)
  k_split = UOp(Ops.WHERE, src=((db % 2).eq(0),
                                UOp.sink(k_comb4.call(_p(0, (B, H, 1, D), "f32"), partial.after(cp), stats.after(cp), *sink_args, vkl)),
                                UOp.sink(k_comb2.call(_p(0, (B, H, 1, D), "f32"), partial.after(cp), stats.after(cp), *sink_args, vkl))))
  if rel: return k_split
  return UOp(Ops.WHERE, src=(((bhkv >= 32) & G.eq(1)) | C.eq(1), k_direct, k_split))

def _b_flash_decode_mt() -> UOp:
  B, H_KV, G, db, C, nb = _t("B", 1, 64), _t("H_KV", 1, 256), _t("G", 1, 8), _t("d_blks", 1, 8), _t("C", 1, 64), _t("n_blks", 1, 65536)
  qt, W, R, voff = _t("q_len", 1, 16), _t("window", 0, 1 << 20), _t("ring", 0, 1), _t("valid_kv_offset", 0)
  H, D, vkl = H_KV * G, db * 64, _v(3, "valid_kv_len")
  b1 = G * (D * 2 + 8)
  b1_d = ((db >= 4) & (G % 2).eq(0)).where(b1 // 2, b1)
  b1_s = ((db.eq(2) & (G % 4).eq(0) & C.eq(12)).where(b1 // 4, ((db >= 2) & (db <= 4) & (G % 2).eq(0)).where(b1 // 2, b1)))
  w_cap_d, w_cap_s = (db.eq(1) | (db >= 4)).where(16, 8), (C >= 24).where(8, 16)
  waves_d = (16 * b1_d <= 65536).where(
    16, (8 * b1_d <= 65536).where(8, (4 * b1_d <= 65536).where(4, (2 * b1_d <= 65536).where(2, 1)))).minimum(w_cap_d)
  waves_s = (16 * b1_s <= 65536).where(
    16, (8 * b1_s <= 65536).where(8, (4 * b1_s <= 65536).where(4, (2 * b1_s <= 65536).where(2, 1)))).minimum(w_cap_s)
  gs_d = ((G % 2).eq(0) & (waves_d >= 2) & (db >= 4)).where(2, 1)
  gs_s = ((G % 4).eq(0) & (waves_s >= 16) & db.eq(2) & C.eq(12)).where(
    4, ((G % 2).eq(0) & (waves_s >= 2) & (db.eq(2) | (db >= 4))).where(2, 1))
  lpt = db.eq(1).where(8, db.eq(2).where(G.eq(1).where(8, 16), 32))
  k_direct = _amd._amd_flash_attention_decode_partial(
    _p(0, (B, H, qt, D), "f32"), None, _p(1, (B, H, qt, D), "f16"), _p(2, (2, B, H_KV, nb * 64, D), "f16"),
    valid_kv_len=vkl + voff, d_blks=db, group=G, waves=waves_d, g_split=gs_d, lanes_per_tok=lpt, window=W, q_len=qt, ring=R)
  k_part = _amd._amd_flash_attention_decode_partial(
    _p(0, (B, H, qt, C, D), "f16"), _p(1, (B, H, qt, C, 2), "f32"), _p(2, (B, H, qt, D), "f16"), _p(3, (2, B, H_KV, nb * 64, D), "f16"),
    valid_kv_len=_v(4, "valid_kv_len") + voff, d_blks=db, group=G, waves=waves_s, g_split=gs_s, lanes_per_tok=lpt, c_cap=C,
    window=W, q_len=qt, ring=R)
  k_comb4 = _amd._amd_flash_decode_combine(_p(0, (B, H, qt, D), "f32"), _p(1, (B, H, qt, C, D), "f16"), _p(2, (B, H, qt, C, 2), "f32"),
                                           valid_kv_len=_v(3, "valid_kv_len") + voff, c_cap=C, epl=4, q_len=qt, window=W)
  k_comb2 = _amd._amd_flash_decode_combine(_p(0, (B, H, qt, D), "f32"), _p(1, (B, H, qt, C, D), "f16"), _p(2, (B, H, qt, C, 2), "f32"),
                                           valid_kv_len=_v(3, "valid_kv_len") + voff, c_cap=C, epl=2, q_len=qt, window=W)
  partial, stats = UOp.alloc((B, H, qt, C, D), dtypes.half, slot=0), UOp.alloc((B, H, qt, C, 2), dtypes.float32, slot=1)
  cp = k_part.call(partial, stats, _p(1, (B, H, qt, D), "f16"), _p(2, (2, B, H_KV, nb * 64, D), "f16"), vkl)
  k_split = UOp(Ops.WHERE, src=((db % 2).eq(0),
                                UOp.sink(k_comb4.call(_p(0, (B, H, qt, D), "f32"), partial.after(cp), stats.after(cp), vkl)),
                                UOp.sink(k_comb2.call(_p(0, (B, H, qt, D), "f32"), partial.after(cp), stats.after(cp), vkl))))
  return UOp(Ops.WHERE, src=(C.eq(1), k_direct, k_split))

def _b_flash_decode_ctx() -> UOp:
  B, H_KV, G, db, C, nb = _t("B", 1, 64), _t("H_KV", 1, 256), _t("G", 1, 8), _t("d_blks", 1, 8), _t("C", 1, 64), _t("n_blks", 1, 65536)
  qt, W, L, li, voff = _t("q_len", 1, 16), _t("window", 0, 1 << 20), _t("n_layers", 1, 32), _t("layer_idx", 0, 31), _t("valid_kv_offset", 0)
  H, D, vkl = H_KV * G, db * 64, _v(4, "valid_kv_len")
  b1 = G * (D * 2 + 8)
  b1_s = ((db.eq(2) & (G % 4).eq(0) & C.eq(12)).where(b1 // 4, ((db >= 2) & (db <= 4) & (G % 2).eq(0)).where(b1 // 2, b1)))
  w_cap_s = (C >= 24).where(8, 16)
  waves_s = (16 * b1_s <= 65536).where(
    16, (8 * b1_s <= 65536).where(8, (4 * b1_s <= 65536).where(4, (2 * b1_s <= 65536).where(2, 1)))).minimum(w_cap_s)
  gs_s = ((G % 4).eq(0) & (waves_s >= 16) & db.eq(2) & C.eq(12)).where(
    4, ((G % 2).eq(0) & (waves_s >= 2) & (db.eq(2) | (db >= 4))).where(2, 1))
  lpt = db.eq(1).where(8, db.eq(2).where(G.eq(1).where(8, 16), 32))
  k_part = _amd._amd_flash_attention_decode_partial(
    _p(0, (B, H, qt, C, D), "f16"), _p(1, (B, H, qt, C, 2), "f32"), _p(2, (B, H, qt, D), "f16"), _p(3, (L, 2, B, H_KV, nb * 64, D), "f16"),
    valid_kv_len=_v(4, "valid_kv_len") + voff, d_blks=db, group=G, waves=waves_s, g_split=gs_s, lanes_per_tok=lpt, c_cap=C,
    window=W, q_len=qt, causal=False, layer_idx=li)
  k_comb4 = _amd._amd_flash_decode_combine(_p(0, (B, H, qt, D), "f32"), _p(2, (B, H, qt, C, D), "f16"), _p(3, (B, H, qt, C, 2), "f32"),
                                           valid_kv_len=_v(4, "valid_kv_len") + voff, c_cap=C, epl=4, q_len=qt, window=W,
                                           lse=_p(1, (B, H, qt, 2), "f32"))
  k_comb2 = _amd._amd_flash_decode_combine(_p(0, (B, H, qt, D), "f32"), _p(2, (B, H, qt, C, D), "f16"), _p(3, (B, H, qt, C, 2), "f32"),
                                           valid_kv_len=_v(4, "valid_kv_len") + voff, c_cap=C, epl=2, q_len=qt, window=W,
                                           lse=_p(1, (B, H, qt, 2), "f32"))
  partial, stats = UOp.alloc((B, H, qt, C, D), dtypes.half, slot=0), UOp.alloc((B, H, qt, C, 2), dtypes.float32, slot=1)
  cp = k_part.call(partial, stats, _p(2, (B, H, qt, D), "f16"), _p(3, (L, 2, B, H_KV, nb * 64, D), "f16"), vkl)
  return UOp(Ops.WHERE, src=((db % 2).eq(0),
                             UOp.sink(k_comb4.call(_p(0, (B, H, qt, D), "f32"), _p(1, (B, H, qt, 2), "f32"),
                                                   partial.after(cp), stats.after(cp), vkl)),
                             UOp.sink(k_comb2.call(_p(0, (B, H, qt, D), "f32"), _p(1, (B, H, qt, 2), "f32"),
                                                   partial.after(cp), stats.after(cp), vkl))))

def _b_fa(rdna4:bool) -> UOp:
  B, H, H_KV, db, nb, voff = _t("B", 1, 64), _t("H", 1, 256), _t("H_KV", 1, 256), _t("d_blks", 1, 8), _t("n_blks", 1, 65536), _t("valid_kv_offset", 0)
  mb, qfe, vkl, ql, D = _t("m_blks", 1, 4096), _t("q_start_from_end", 0, 1), _v(3, "valid_kv_len"), _v(4, "q_len"), db * 64
  args = (_p(0, (B, H, mb * 32, D), "f32").reshape((B * H, mb * 32, D)),
          _p(1, (B, H, mb * 32, D), "f16").reshape((B * H, mb * 32, D)), _p(2, (2, B, H_KV, nb * 32, D), "f16"))
  vkl_e, qs_e = qfe.eq(1).where(vkl + voff, vkl + voff + ql), qfe.eq(1).where(vkl + voff - ql, vkl + voff)
  k_sm = _amd._amd_flash_attention_smallm(*args, valid_kv_len=vkl_e, q_start=qs_e, d_blks=db, rdna4=rdna4)
  k_gen = _amd._amd_flash_attention(*args, valid_kv_len=vkl_e, q_start=qs_e, d_blks=db, rdna4=rdna4)
  return UOp(Ops.WHERE, src=(mb.eq(1) & (db <= 2) & (nb >= 4), k_sm, k_gen))

def _b_fa_win() -> UOp:
  B, H, H_KV, db, nb, voff = _t("B", 1, 64), _t("H", 1, 256), _t("H_KV", 1, 256), _t("d_blks", 1, 8), _t("n_blks", 1, 65536), _t("valid_kv_offset", 0)
  mb, qfe, W, R = _t("m_blks", 1, 4096), _t("q_start_from_end", 0, 1), _t("window", 0, 1 << 20), _t("ring", 0, 1)
  vkl, ql, D = _v(3, "valid_kv_len"), _v(4, "q_len"), db * 64
  args = (_p(0, (B, H, mb * 32, D), "f32").reshape((B * H, mb * 32, D)),
          _p(1, (B, H, mb * 32, D), "f16").reshape((B * H, mb * 32, D)), _p(2, (2, B, H_KV, nb * 32, D), "f16"))
  vkl_e, qs_e = qfe.eq(1).where(vkl + voff, vkl + voff + ql), qfe.eq(1).where(vkl + voff - ql, vkl + voff)
  return _amd._amd_flash_attention(*args, valid_kv_len=vkl_e, q_start=qs_e, d_blks=db, rdna4=True, window=W, ring=R)

def _b_hc() -> UOp:
  tok, feats, iters = _t("tokens"), _t("features", 32), _t("iters", 1, 64)
  eps, neps = _t("eps", 0.0, 1.0, dtypes.float32), _t("norm_eps", 0.0, 1.0, dtypes.float32)
  args = (_p(0, (tok, 24), "f32"), _p(1, (tok, 24), "f32"), _p(2, (tok, feats), "f32"), _p(3, (24,), "f32"), _p(4, (3,), "f32"))
  waves = (tok <= 32).where((feats >= 1024).where(8, 4), (tok <= 128).where(2, 1))
  return _amd._hc_coeffs_kernel(*args, 4, iters, eps, neps, waves=waves, ku=4, stream=True)

def _b_gd() -> UOp:
  tok, ba, hd, vt, kb, ak, arch = (_t("tokens"), _t("batch", 1, 64), _t("heads", 1, 256), _t("v_tiles", 1, 1024),
                                   _t("k_blks", 1, 8), _t("alpha_k", 1, 256), _t("arch", 9, 12))
  K, sp = kb * 32, _v(7, "start_pos")
  args = (_p(0, (ba, hd, tok, vt * 4), "f32"), _p(1, (ba, hd, tok, K), "f32"), _p(2, (ba, hd, tok, K), "f32"),
          _p(3, (ba, hd, tok, vt * 4), "f32"), _p(4, (ba, hd, tok), "f32"), _p(5, (ba, hd, tok, ak), "f32"),
          _p(6, (ba, hd, vt * 4, K), "f32"))
  return _amd._gated_delta_prefill_kernel(*args, k_blks=kb, alpha_k=ak, start_pos=sp, arch=arch)

def _b_ordered_expert_sum() -> UOp:
  w, f, k1, k2 = _t("width", 1, 64), _t("features", 128), _t("k1", 1, 64), _t("k2", 1, 64)
  return _amd._ordered_expert_sum_kernel(_p(0, (w * f,), "f32"), _p(1, (k1 * w * f,), "f32"), _p(2, (k2 * w * f,), "f32"),
                                         _p(3, (k1 * w,), "f32"), _p(4, (k2 * w,), "f32"), width=w, features=f, k1=k1, k2=k2)

def _b_res_mix(xs_dt:str) -> UOp:
  tok, st, dim, tot = _t("tokens"), _t("streams", 1, 16), _t("dim", 256, 8192), _t("total_rows")
  eps, neps = _t("eps", 0.0, 1.0, dtypes.float32), _t("norm_eps", 0.0, 1.0, dtypes.float32)
  cnt, start = _v(4, "count"), _v(5, "start")
  return _amd._res_mix_kernel(_p(0, (tok * dim,), "f32"), _p(1, (dim,), "f32"), _p(2, (dim,), "f32"), _p(3, (tot * st * dim,), xs_dt),
                              tokens=tok, streams=st, dim=dim, eps=eps, norm_eps=neps, count=cnt, start=start)

def _b_pool_index() -> UOp:
  rows, cols, k, valid = _t("rows"), _t("cols", 1, 1 << 22), _t("k", 1, 8192), _v(2, "valid")
  return _amd._pool_index_kernel(_p(0, (rows * k,), "i32"), _p(1, (rows * cols,), "f32"), rows=rows, cols=cols, k=k, valid=valid)

def _b_indexer_scores() -> UOp:
  rows, nh, hd, cl = _t("rows"), _t("n_heads", 16, 256), _t("head_dim", 16, 256), _t("cache_len", 1, 1 << 22)
  sl, arch, valid, start, out_n = _t("seq_len"), _t("arch", 11, 12), _v(4, "valid"), _v(5, "start"), _t("out_n", 1, 1 << 22)
  args = (_p(0, (rows * out_n,), "f32"), _p(1, (rows * nh * hd,), "f16"), _p(2, (rows // sl * cl * hd,), "f16"), _p(3, (rows * nh,), "f32"))
  kw = dict(rows=rows, n_heads=nh, head_dim=hd, cache_len=cl, seq_len=sl, out_n=out_n, valid=valid, start=start)
  return UOp(Ops.WHERE, src=(arch.eq(12), _amd._indexer_scores_kernel(*args, rdna4=True, **kw),
                             _amd._indexer_scores_kernel(*args, rdna4=False, **kw)))

def _b_mla_wmma() -> UOp:
  B, H, T, D, N, V, K, sp = (_t("batch", 1, 64), _t("heads", 1, 32), _t("seq_len"), _t("dim", 64, 2048), _t("cache_len", 1, 1 << 22),
                             _t("v_dim", 128, 2048), _t("idx_len", 0, 8192), _t("split", 1, 64))
  sc, start, rows = _t("scale", 0.0, 100.0, dtypes.float32), _v(5, "start"), _v(6, "rows")
  idx_n = K.maximum(1)
  return _amd._mla_wmma_kernel(_p(0, (B * T * H * sp * V,), "f32"), _p(1, (B * T * H * sp * 2,), "f32"), _p(2, (B * H * T * D,), "f32"),
                               _p(3, (B * N * D,), "f16"), _p(4, (B * T * idx_n,), "i32"),
                               batch=B, heads=H, seq_len=T, dim=D, cache_len=N, v_dim=V, idx_len=K, split=sp, scale=sc, start=start, rows=rows)

def _b_mla_topk_partial() -> UOp:
  B, H, T, D, N, P, V, K = (_t("batch", 1, 64), _t("heads", 1, 256), _t("seq_len"), _t("dim", 64, 2048), _t("cache_len", 1, 1 << 22),
                            _t("parts", 1, 64), _t("v_dim", 32, 2048), _t("idx_len", 0, 8192))
  sc, start = _t("scale", 0.0, 100.0, dtypes.float32), _v(5, "start")
  idx_n = K.maximum(1)
  return _amd._mla_topk_partial(_p(0, (B * T * H * P * V,), "f32"), _p(1, (B * T * H * P * 2,), "f32"), _p(2, (B * H * T * D,), "f32"),
                                _p(3, (B * N * D,), "f16"), _p(4, (B * T * idx_n,), "i32"),
                                batch=B, heads=H, seq_len=T, dim=D, cache_len=N, parts=P, v_dim=V, idx_len=K, scale=sc, start=start)

def _b_mla_combine() -> UOp:
  rows, H, P, V = _t("rows"), _t("heads", 1, 256), _t("parts", 1, 64), _t("v_dim", 32, 2048)
  return _amd._mla_combine_kernel(_p(0, (rows * H * V,), "f32"), _p(1, (rows * H * P * V,), "f32"), _p(2, (rows * H * P * 2,), "f32"),
                                  rows=rows, heads=H, parts=P, v_dim=V)

def _b_kda_decode() -> UOp:
  H, hv, R, T, slots, inp = _t("heads", 1, 256), _t("hv", 32, 256), _t("conv_r", 1, 16), _t("tokens", 1, 64), _t("slots", 1, 64), _t("in_place", 0, 1)
  lb, eps = _t("lb", -100.0, 100.0, dtypes.float32), _t("eps", 0.0, 1.0, dtypes.float32)
  sp, tok, sl, ssl = _v(24, "start_pos"), _v(25, "token"), _v(26, "slot"), _v(27, "src_slot")
  inn, ngrp = H * hv, T * H * (hv // 32)
  return _amd._kda_decode_kernel(
    _p(0, (T * inn,), "f16"), _p(1, (ngrp * 8,), "u32"), _p(2, (ngrp,), "f32"), _p(3, (ngrp * 2,), "f32"),
    _p(4, (slots * H * hv * hv,), "f32"), _p(5, (R * inn,), "f32"), _p(6, (R * inn,), "f32"), _p(7, (R * inn,), "f32"),
    _p(8, (T * inn,), "f32"), _p(9, (T * inn,), "f32"), _p(10, (T * inn,), "f32"), _p(11, (T * inn,), "f32"), _p(12, (T * H,), "f32"),
    _p(13, (inn * (R + 1),), "f32"), _p(14, (inn * (R + 1),), "f32"), _p(15, (inn * (R + 1),), "f32"),
    _p(16, (T * inn,), "f32"), _p(17, (inn,), "f32"), _p(18, (H,), "f32"), _p(19, (hv,), "f32"),
    _p(20, (slots * H * hv * hv,), "f32"), _p(21, (R * inn,), "f32"), _p(22, (R * inn,), "f32"), _p(23, (R * inn,), "f32"),
    heads=H, hv=hv, conv_r=R, tokens=T, in_place=inp, start_pos=sp, lb=lb, eps=eps, token=tok, slot=sl, src_slot=ssl)

def _b_mxfp4_unique_gemv() -> UOp:
  n, xr, outf, inf = _t("n", 1, 64), _t("x_rows", 1, 64), _t("out_features", 16), _t("in_features", 32)
  stride, off, ch = _t("stride", 1, 1 << 30), _t("offset", 0, 1 << 30), _t("chunks", 1, 32)
  rb, mpu = _t("raw_bytes", 1, 1 << 40), _t("max_per_u", 1, 64)
  u_info = UOp.alloc((n, mpu + 1), dtypes.int32, slot=0)
  k_dd = _gguf._mxfp4_dedup_kernel(_p(0, (n, mpu + 1), "i32"), _p(1, (n,), "i32"), _p(2, (n,), "f32"), n=n, max_per_u=mpu)
  k_gv = _gguf._mxfp4_unique_gemv_kernel(_p(0, (n, outf, ch), "f32"), _p(1, (rb,), "u8"), _p(2, (xr, inf // 32, 8), "u32"),
                                         _p(3, (xr, inf // 32), "f32"), _p(4, (n,), "i32"), _p(5, (n, mpu + 1), "i32"),
                                         n=n, x_rows=xr, out_features=outf, in_features=inf, stride=stride, offset=off, chunks=ch, max_per_u=mpu)
  cd = k_dd.call(u_info, _p(4, (n,), "i32"), _p(5, (n,), "f32"))
  return UOp.sink(k_gv.call(_p(0, (n, outf, ch), "f32"), _p(1, (rb,), "u8"), _p(2, (xr, inf // 32, 8), "u32"),
                            _p(3, (xr, inf // 32), "f32"), _p(4, (n,), "i32"), u_info.after(cd)))

def _b_iq2_xs_unique_gemv() -> UOp:
  n, xr, outf, inf = _t("n", 1, 64), _t("x_rows", 1, 64), _t("out_features", 16), _t("in_features", 256)
  stride, off, ch = _t("stride", 2, 1 << 30), _t("offset", 0, 1 << 30), _t("chunks", 1, 32)
  rw, mpu = _t("raw_words", 1, 1 << 40), _t("max_per_u", 1, 64)
  u_info = UOp.alloc((n, mpu + 1), dtypes.int32, slot=0)
  k_dd = _gguf._mxfp4_dedup_kernel(_p(0, (n, mpu + 1), "i32"), _p(1, (n,), "i32"), _p(2, (n,), "f32"), n=n, max_per_u=mpu)
  k_gv = _gguf._iq2_xs_unique_gemv_kernel(_p(0, (n, outf, ch), "f32"), _p(1, (rw,), "u16"), _p(2, (xr, inf // 32, 8), "u32"),
                                          _p(3, (xr, inf // 32), "f32"), _p(4, (n,), "i32"), _p(5, (n, mpu + 1), "i32"), _p(6, (1024,), "u32"),
                                          n=n, x_rows=xr, out_features=outf, in_features=inf, stride=stride, offset=off, chunks=ch, max_per_u=mpu)
  cd = k_dd.call(u_info, _p(4, (n,), "i32"), _p(5, (n,), "f32"))
  return UOp.sink(k_gv.call(_p(0, (n, outf, ch), "f32"), _p(1, (rw,), "u16"), _p(2, (xr, inf // 32, 8), "u32"),
                            _p(3, (xr, inf // 32), "f32"), _p(4, (n,), "i32"), u_info.after(cd), _p(6, (1024,), "u32")))

def _b_dual_mxfp4_iq2_xs_unique_gemv() -> UOp:
  n, xr, outf, inf = _t("n", 1, 128), _t("x_rows", 1, 128), _t("out_features", 16), _t("in_features", 256)
  st0, off0, st1, off1 = _t("stride0", 1, 1 << 30), _t("offset0", 0, 1 << 30), _t("stride1", 2, 1 << 30), _t("offset1", 0, 1 << 30)
  ch, rb, rw, mpu = _t("chunks", 1, 32), _t("raw_bytes", 1, 1 << 40), _t("raw_words", 1, 1 << 40), _t("max_per_u", 1, 64)
  u_info = UOp.alloc((n, mpu + 2), dtypes.int32, slot=0)
  k_dd = _gguf._dual_dedup_kernel(_p(0, (n, mpu + 2), "i32"), _p(1, (n,), "i32"), _p(2, (n,), "f32"),
                                  _p(3, (n,), "i32"), _p(4, (n,), "f32"), n=n, max_per_u=mpu)
  k_gv = _gguf._dual_mxfp4_iq2_xs_unique_gemv_kernel(
    _p(0, (n, outf, ch), "f32"), _p(1, (rb,), "u8"), _p(2, (rw,), "u16"), _p(3, (xr, inf // 32, 8), "u32"),
    _p(4, (xr, inf // 32), "f32"), _p(5, (n, mpu + 2), "i32"), _p(6, (1024,), "u32"),
    n=n, x_rows=xr, out_features=outf, in_features=inf, stride0=st0, offset0=off0, stride1=st1, offset1=off1, chunks=ch, max_per_u=mpu)
  cd = k_dd.call(u_info, _p(5, (n,), "i32"), _p(6, (n,), "f32"), _p(7, (n,), "i32"), _p(8, (n,), "f32"))
  return UOp.sink(k_gv.call(_p(0, (n, outf, ch), "f32"), _p(1, (rb,), "u8"), _p(2, (rw,), "u16"), _p(3, (xr, inf // 32, 8), "u32"),
                            _p(4, (xr, inf // 32), "f32"), u_info.after(cd), _p(9, (1024,), "u32")))

def _b_rdna4_expert_mxfp4_fp8() -> UOp:
  nt, xr, outf, inf = _t("n_tiles", 1, 65536), _t("x_rows", 1, 1 << 20), _t("out_features", 64), _t("in_features", 128)
  stride, off, rb = _t("stride", 4, 1 << 30), _t("offset", 0, 1 << 30), _t("raw_bytes", 1, 1 << 40)
  uxr, asc = _t("use_xrow", 0, 1), _t("act_scale", 0.0, 1.0, dtypes.float32)
  kt = inf // 128
  xt, xsc = UOp.alloc((xr, kt, 2, 16), dtypes.uint32, slot=0), UOp.alloc((xr,), dtypes.float32, slot=1)
  k_qx = _gguf._rdna4_quant_x_row_kernel(_p(0, (xr, kt, 2, 16), "u32"), _p(1, (xr,), "f32"), _p(2, (xr, inf), "f16"))
  k_mm = _gguf._rdna4_expert_mxfp4_fp8_kernel(_p(0, (nt * 64, outf), "f16"), _p(1, (rb,), "u8"), _p(2, (xr, kt, 2, 16), "u32"),
                                              _p(3, (xr,), "f32"), _p(4, (nt,), "i32"), _p(5, (nt * 64,), "i32"),
                                              n_tiles=nt, x_rows=xr, out_features=outf, in_features=inf,
                                              stride=stride, offset=off, use_xrow=uxr, act_scale=asc)
  cq = k_qx.call(xt, xsc, _p(2, (xr, inf), "f16"))
  return UOp.sink(k_mm.call(_p(0, (nt * 64, outf), "f16"), _p(1, (rb,), "u8"), xt.after(cq), xsc.after(cq),
                            _p(3, (nt,), "i32"), _p(4, (nt * 64,), "i32")))

def _b_rdna4_expert_mxfp4_fp8_down() -> UOp:
  nt, xr, outf, inf = _t("n_tiles", 1, 65536), _t("x_rows", 1, 1 << 20), _t("out_features", 128), _t("in_features", 128)
  stride, off, rb = _t("stride", 4, 1 << 30), _t("offset", 0, 1 << 30), _t("raw_bytes", 1, 1 << 40)
  K, C, W_q = _t("K", 1, 64), _t("C", 4, 65536), _t("W_q", 1, 65536)
  kt, wk = inf // 128, W_q * 4 * K
  xt, xsc = UOp.alloc((xr, kt, 2, 16), dtypes.uint32, slot=0), UOp.alloc((xr,), dtypes.float32, slot=1)
  k_qx = _gguf._rdna4_quant_x_row_kernel(_p(0, (xr, kt, 2, 16), "u32"), _p(1, (xr,), "f32"), _p(2, (xr, inf), "f16"))
  k_mm = _gguf._rdna4_expert_mxfp4_fp8_kernel(_p(0, (wk, outf // 2), "u8"), _p(1, (rb,), "u8"), _p(2, (xr, kt, 2, 16), "u32"),
                                              _p(3, (xr,), "f32"), _p(4, (nt,), "i32"), _p(5, (nt * 64,), "i32"),
                                              n_tiles=nt, x_rows=xr, out_features=outf, in_features=inf,
                                              stride=stride, offset=off, use_xrow=UOp.const(0, dtypes.weakint),
                                              act_scale=UOp.const(0.0, dtypes.float32),
                                              out_qh=_p(6, (wk, outf // 32), "u32"), out_sc=_p(7, (wk, outf // 32), "f16"),
                                              K=K, C=C, W_q=W_q)
  cq = k_qx.call(xt, xsc, _p(4, (xr, inf), "f16"))
  return UOp.sink(k_mm.call(_p(0, (wk, outf // 2), "u8"), _p(3, (rb,), "u8"), xt.after(cq), xsc.after(cq),
                            _p(5, (nt,), "i32"), _p(6, (nt * 64,), "i32"),
                            _p(1, (wk, outf // 32), "u32"), _p(2, (wk, outf // 32), "f16")))

def _b_ergo_gather_mxfp8() -> UOp:
  R, W, K, C, D = _t("R", 1, 1 << 20), _t("W", 4, 65536), _t("K", 1, 64), _t("C", 4, 65536), _t("D", 256, 16384)
  wk = W * K
  return _gguf._ergo_gather_mxfp8_kernel(
    _p(0, (wk, D // 2), "u8"), _p(1, (wk, D // 32), "u32"), _p(2, (wk, D // 32), "f16"),
    _p(3, (R, D), "f16"), _p(4, (wk,), "i32"), R=R, W=W, K=K, C=C, D=D)

def _b_ergo_post_fused() -> UOp:
  rows, W_q, S, K, D, E = (_t("rows", 1, 65536), _t("W_q", 1, 65536), _t("S", 1, 64),
                           _t("K", 1, 64), _t("D", 1024, 8192), _t("E", 1, 4096))
  eps, rsc, invs = _t("eps", 0.0, 1.0, dtypes.float32), _t("routed_scale", 0.0, 100.0, dtypes.float32), _t("inv_s", 0.0, 10000.0, dtypes.float32)
  W, dh, sd = W_q * 4, D // 2, D // 32
  return _gguf._ergo_post_fused_kernel(
    _p(0, (W_q, S, D), "bf16"),
    _p(1, (W, K, dh), "u8"), _p(2, (rows, K, dh), "u8"), _p(3, (rows, K, dh), "u8"), _p(4, (rows, K, dh), "u8"),
    _p(5, (W, K, sd), "u32"), _p(6, (rows, K, sd), "u32"), _p(7, (rows, K, sd), "u32"), _p(8, (rows, K, sd), "u32"),
    _p(9, (W, K, sd), "f16"), _p(10, (rows, K, sd), "f16"), _p(11, (rows, K, sd), "f16"), _p(12, (rows, K, sd), "f16"),
    _p(13, (rows, K), "i32"), _p(14, (rows, K), "f32"), _p(15, (E, D), "bf16"),
    _p(16, (W, D), "f16"), _p(17, (W_q, D), "f16"), _p(18, (W_q, D), "f16"), _p(19, (W_q, D), "f16"),
    _p(20, (D,), "f32"), _p(21, (D,), "f32"), _p(22, (D,), "f32"),
    _p(23, (1,), "i32"), _v(24, "s_idx"),
    rows=rows, W_q=W_q, S=S, K=K, D=D, E=E, eps=eps, routed_scale=rsc, inv_s=invs)

def _b_ergo_rmsnorm_fp8() -> UOp:
  rows, c0_q, W_q, S, D = (_t("rows", 1, 65536), _t("c0_q", 0, 65536), _t("W_q", 1, 65536), _t("S", 1, 64), _t("D", 1024, 8192))
  eps = _t("eps", 0.0, 1.0, dtypes.float32)
  return _gguf._ergo_rmsnorm_fp8_kernel(
    _p(0, (rows, D), "fp8e4m3"), _p(1, (rows,), "f16"), _p(2, (W_q, S, D), "bf16"), _p(3, (D,), "f32"), _v(4, "s_idx"),
    rows=rows, c0_q=c0_q, W_q=W_q, S=S, D=D, eps=eps)

def _b_ergo_quant_fp8_row() -> UOp:
  C, D = _t("C", 1, 65536), _t("D", 1024, 8192)
  return _gguf._ergo_quant_fp8_row_kernel(
    _p(0, (C, D), "fp8e4m3"), _p(1, (C,), "f16"), _p(2, (C, D), "f16"), _v(3, "live"), C=C, D=D)

def _b_ergo_attn_post_fused() -> UOp:
  rows, c0_q, W_q, S, D = (_t("rows", 1, 65536), _t("c0_q", 0, 65536), _t("W_q", 1, 65536), _t("S", 1, 64), _t("D", 1024, 8192))
  eps = _t("eps", 0.0, 1.0, dtypes.float32)
  return _gguf._ergo_attn_post_fused_kernel(
    _p(0, (W_q, S, D), "bf16"), _p(1, (rows, D), "fp8e4m3"), _p(2, (rows,), "f16"),
    _p(3, (rows, D), "fp8e4m3"), _p(4, (rows, D), "fp8e4m3"), _p(5, (rows, D), "fp8e4m3"), _p(6, (rows, D), "fp8e4m3"),
    _p(7, (rows,), "f16"), _p(8, (rows,), "f16"), _p(9, (rows,), "f16"), _p(10, (rows,), "f16"),
    _p(11, (D,), "f32"), _p(12, (D,), "f32"), _p(13, (D,), "f32"), _v(14, "s_idx"),
    rows=rows, c0_q=c0_q, W_q=W_q, S=S, D=D, eps=eps)

_BUILDERS: dict[str, Callable[[], UOp]] = {
  **{f"amd_gemv_{w}_f32": functools.partial(_b_gemv, w, "f32") for w in ("f16", "bf16", "f32")},
  "amd_gemv_quant_f32": _b_qgemv,
  **{f"{a}_gemm_f16": functools.partial(_b_gemm, kg, ln) for a, kg, ln in (("rdna4", 2, 32), ("rdna3", 1, 32), ("cdna", 4, 64))},
  "amd_flash_decode": _b_flash_decode, "amd_flash_decode_rel": functools.partial(_b_flash_decode, True),
  "amd_flash_decode_mt": _b_flash_decode_mt, "amd_flash_decode_ctx": _b_flash_decode_ctx,
  "rdna4_flash_attn": functools.partial(_b_fa, True), "rdna3_flash_attn": functools.partial(_b_fa, False),
  "rdna4_flash_attn_win": _b_fa_win,
  "amd_hc_coeffs": _b_hc,
  "amd_gated_delta": _b_gd,
  "amd_ordered_expert_sum": _b_ordered_expert_sum,
  **{f"amd_res_mix_norm_{dt}": functools.partial(_b_res_mix, dt) for dt in ("f16", "f32")},
  "amd_pool_index": _b_pool_index,
  "amd_indexer_scores": _b_indexer_scores,
  "amd_mla_wmma": _b_mla_wmma,
  "amd_mla_topk_partial": _b_mla_topk_partial,
  "amd_mla_combine": _b_mla_combine,
  "amd_kda_decode": _b_kda_decode,
  "amd_mxfp4_unique_gemv": _b_mxfp4_unique_gemv,
  "amd_iq2_xs_unique_gemv": _b_iq2_xs_unique_gemv,
  "amd_dual_mxfp4_iq2_xs_unique_gemv": _b_dual_mxfp4_iq2_xs_unique_gemv,
  "rdna4_expert_mxfp4_fp8": _b_rdna4_expert_mxfp4_fp8,
  "rdna4_expert_mxfp4_fp8_down": _b_rdna4_expert_mxfp4_fp8_down,
  "amd_ergo_gather_mxfp8": _b_ergo_gather_mxfp8,
  "amd_ergo_post_fused": _b_ergo_post_fused,
  "amd_ergo_rmsnorm_fp8": _b_ergo_rmsnorm_fp8,
  "amd_ergo_quant_fp8_row": _b_ergo_quant_fp8_row,
  "amd_ergo_attn_post_fused": _b_ergo_attn_post_fused,
}

def _emit(name:str, fn:Callable[[], UOp]) -> tuple[pathlib.Path, str]:
  UIR_DIR.mkdir(parents=True, exist_ok=True)
  with Context(TRACK_MATCH_STATS=0, SPEC=0):
    u = graph_rewrite(fn(), _UIR_PM, enter_calls=True)
    if allocs := [x for x in u.toposort(enter_calls=True) if x.op is Ops.ALLOC]:
      u = u.substitute({b: b.replace(arg=replace(b.arg, slot=-1 - i)) for i, b in enumerate(allocs)}, enter_calls=True)
      u = u.substitute({b.replace(arg=replace(b.arg, slot=-1 - i)): b.replace(arg=replace(b.arg, slot=i))
                        for i, b in enumerate(allocs)}, enter_calls=True)
    uir = render_uir(u, color=False)
  dst = UIR_DIR / f"{name}.uir"
  tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
  tmp.write_bytes((uir + "\n").encode("utf-8"))
  os.replace(tmp, dst)
  return dst, uir

def generate_all() -> dict[str, str]:
  """Generate all static templated `.uir` files fresh on disk in `tinygrad/llm/kernels/`."""
  return {name: _emit(name, fn)[1] for name, fn in sorted(_BUILDERS.items())}

@functools.cache
def get(name:str) -> UOp|None:
  """Generate `tinygrad/llm/kernels/<name>.uir` fresh on disk and return the parsed templated UOp."""
  if (fn := _BUILDERS.get(name)) is None: return None
  with Context(SPEC=0): return parse_uir(_emit(name, fn)[0].read_text(encoding="utf-8"))

__all__ = ["generate_all", "get"]
