---
title: FP8 GEMM with row and column scales (gemm_a8w8) on TLX — authoring card
kind: sota_card
operator: gemm_fp8_rowwise
backend: tlx
gens: [gfx950]
dtypes: [fp8_e4m3, bf16]
regimes: [prefill, decode]
status: experimental
updated: 2026-12-09
sources:
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/mm_fp8
---

# FP8 row-wise GEMM × TLX

## TL;DR
`mm_fp8/gfx950.py` implements the contract of aiter's `gemm_a8w8` CK kernels and of `torch._scaled_mm` with
row-wise scales. Port it for an FP8 projection GEMM with one scale per row of A and one per column of B.

## Reference kernel
| File | What it runs |
|---|---|
| `mm_fp8/gfx950.py` `mm_fp8` | `C[M, N] = (A[M, K] @ B[N, K]^T) * a_scale[M, None] * b_scale[None, N]`, FP32 accumulation, BF16 output. Products run on `v_mfma_f32_16x16x128_f8f6f4` without block scales. Both scales apply once to the FP32 accumulator in the epilogue. |

## Contract
| Item | Value |
|---|---|
| Entry | `mm_fp8(a, a_scale, b, b_scale, out=None, config=None)` |
| A, B | E4M3 (OCP). A is `[M, K]`. B is `[N, K]` (K-major). |
| Scales | FP32. `a_scale` per row of A, `b_scale` per column of the output |
| Output | BF16 `[M, N]` |
| Constraint | K must be a multiple of 128 |

## Configs and knobs
`pick_config(m, n, k)` picks one of four configs:
- `m % 256 != 0` → the ragged register-operand kernel.
- At least one whole 256x256 tile per CU → the large LDS-pipelined interwave kernel.
- At least one 128x256 tile per CU → medium.
- Otherwise → small.
The interwave kernel splits each 256x256 output tile into four quadrants and runs `tlx.dot_scaled` with `None`
scales on each.

## Port steps for this operator
1. Check that the task's scale granularity is per-row and per-column. Per-tensor scales are a special case:
   broadcast them. Block scales (MX) need `../gemm_mxfp/tlx.md`.
2. Check the B layout. The reference expects `[N, K]`. A `[K, N]` weight needs a transpose view or a different
   load order.
3. For an M that is not a multiple of 256, the reference takes the ragged kernel. Measure both kernels at the
   task's M before you keep one.

## Forge examples
The forge-loop examples `tlx-fp8-gemm-forge-loop` are in `src/kernelforge/examples/`.
Each one starts from a PyTorch v0 and asks for a port of the reference kernel in this card. Its driver
makes synthetic inputs and compares the output with an independent reference.

## Pitfalls
- The scales apply after accumulation. A port that applies them per K tile gives different bits.
- The CU count comes from the device. Do not hard-code it for another SKU.
