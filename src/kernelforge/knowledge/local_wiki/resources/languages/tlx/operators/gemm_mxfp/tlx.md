---
title: MX-scaled GEMM (MXFP8, MXFP6, MXFP4) and grouped MXFP GEMM on TLX — authoring card
kind: sota_card
operator: scaled_quant_gemm
backend: tlx
gens: [gfx950, gfx1250]
dtypes: [mxfp8, mxfp6, mxfp4, bf16]
regimes: [prefill, training]
status: experimental
updated: 2026-12-09
sources:
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/mm_mxfp
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/mm_mxfp6
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/grouped_gemm_mxfp
---

# MX-scaled GEMM × TLX

## TL;DR
Use these kernels when both operands carry E8M0 microscales, one per 32 elements along K. For one scale per
row and per column, use `../gemm_fp8_rowwise/tlx.md`.

## Reference kernels
| File | Arch | What it runs |
|---|---|---|
| `mm_mxfp/gfx950.py` `mm_mxfp(a, a_scale, b, b_scale, *, out=None, sf_layout="natural", space="heuristic")` | gfx950 | E4M3 data with E8M0 per-32 scales on the CDNA4 scaled MFMA. K must be a multiple of 128. |
| `mm_mxfp6/gfx950.py` `mm_mxfp6(..., a_format="e2m3", b_format="e3m2")` | gfx950 | MXFP6 operands, with split-K. |
| `grouped_gemm_mxfp/gfx950.py` `grouped_gemm_mxfp8(x, x_scale, w, w_scale, split_sizes, ...)` | gfx950 | Persistent grouped MXFP8 GEMM. It reuses the FP16 grouped pipeline with `tl.dot_scaled`. |
| `mm_mxfp/gfx1250.py`, `grouped_gemm_mxfp/gfx1250*.py` | gfx1250 | TDM-pipelined MXFP kernels. FP8 or FP4 operands, grouped modes, W4A4 and A8W4 small-M variants. |

## Port steps for this operator
1. Match `sf_layout` to the task's scale layout: natural or preshuffled.
2. Match the operand formats. MXFP6 has two formats (`e2m3`, `e3m2`).

## Pitfalls
- Scale byte order differs between layouts. A wrong order gives a plausible error, not a crash.
