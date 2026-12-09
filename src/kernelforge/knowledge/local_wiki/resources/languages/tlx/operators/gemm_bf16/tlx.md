---
title: BF16/FP16 dense and grouped GEMM on TLX — authoring card
kind: sota_card
operator: dense_gemm
backend: tlx
gens: [gfx950, gfx1250]
dtypes: [bf16, fp16]
regimes: [prefill, decode, training]
status: experimental
updated: 2026-12-09
sources:
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/mm
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/grouped_gemm
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/addmm
---

# BF16/FP16 GEMM × TLX

## TL;DR
`mm/gfx950.py` is the largest TLX kernel module (about 27 900 lines, 162 JIT functions). Its single entry
dispatches to LocalSplitU, persistent, register-resident and direct-to-LDS paths. Port the one path that the
heuristic picks for the task shape. Do not copy the whole module.

## Reference kernels
| File | Arch | What it runs |
|---|---|---|
| `mm/gfx950.py` `mm(a, b, *, out=None, space="heuristic", invariance=None, b_static=False)` | gfx950 | Dense GEMM with many execution paths, including stream-K (`streamk_kernel`) and an 8-wave a16w16 kernel. |
| `addmm/gfx950.py` | gfx950 | GEMM plus bias. |
| `grouped_gemm/gfx950.py` `grouped_gemm(group_a, group_b)` | gfx950 | Ragged FP16 groups. A 256x256 tile in four 128x128 quadrants, an 8-wave `warp_pipeline_stage` loop, B kept `[N, K]` and transposed in the LDS read. |
| `grouped_gemm/gfx1250.py` | gfx1250 | TDM-pipelined grouped GEMM. |

## Port steps for this operator
1. Call `mm` once on the host with the task shape and record the path and config that it selects. Port only
   that path and its helpers.
2. For a decode-shaped GEMM (small M), check the stream-K and split-K paths first.
3. For grouped GEMM, match the operand orientation: A `[M, K]` row-major, B `[N, K]` row-major.

## Pitfalls
- A plain BF16 GEMM usually has a tuned library incumbent. Measure the incumbent at the task shape before you
  port. Port only when the shape or a fusion is outside the library.
