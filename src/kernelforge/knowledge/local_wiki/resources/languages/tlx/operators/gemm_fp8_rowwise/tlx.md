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

## Levers beyond the reference kernel
Evidence: on the Muse Spark projection GEMM (M 2032, N 18432, K 8192, MI350X) a Gluon kernel ran in 0.2928 ms and a
TLX port of `mm_fp8` ran in 0.3103 ms (same-GPU medians). The TLX agent then tested about 50 variants in 9 sessions
and kept none. All of them kept the reference's 1024/32-byte LDS padding and its two slots per operand. Both kernels
use the same MFMA (`v_mfma_f32_16x16x128_f8f6f4`, 16x16x128, `kWidth = 16`) and run at 2 waves per SIMD. The Gluon
kernel differs in these design constants. Each one is expressible in TLX.

| Lever | Gluon winner | TLX port (stalled) | TLX form |
|---|---|---|---|
| Ring depth | 3 slots for A and the wide B block, 2 tiles of prefetch, `wait_group(1)` each step | 2 slots per operand, waits 4 to 6 | `tlx.local_alloc(shape, dtype, 3, layout=...)`, one commit group per K tile, `tlx.async_load_wait_group(1)` |
| LDS layout | No padding. The global K offsets XOR a row phase `((row // 2) % 8) * 16`. The copies write a linear view. The MFMA reads a swizzled view of the same bytes (`vec 16, perPhase 2, maxPhase 8`). | Padded `[1024:+32]` | `tlx.swizzled_shared_layout_encoding` and `tlx.local_reinterpret(buf, dtype, shape, layout=...)`. Probe both signatures first. |
| Output tile | 256 x 192 as two accumulators, N split 128 + 64. 244 VGPR + 116 AGPR, 160 KiB LDS. | 128 x 384 as three 128 x 128 accumulators. 189 VGPR + 61 AGPR, 132 KiB LDS. | Two accumulators of different N width |
| Store | Accumulator transposed (`W x X^T`), converted to 8 contiguous BF16 per lane, `buffer_store` | `tl.store` from the MFMA layout | `tl.store` after a layout change to a store-friendly blocked layout |
| Warp pipeline | 2 stages: copies + the tail MFMA (priority 1), the wide MFMA (priority 0) | 6 stages per K pair | `tlx.warp_pipeline_stage` with the same split |
| Program order | Groups of 4 M tiles interleaved across the 8 XCDs | Row-major tiles | Remap `tl.program_id(0)` before the tile math. Measured on the TLX port alone: no gain (0.2674 vs 0.2660 ms). Try it last. |

Measured share so far: the program order alone gives no gain on the TLX port. The other levers are not measured one by one. Change one lever per measurement and keep the others fixed.

## Pitfalls
- The scales apply after accumulation. A port that applies them per K tile gives different bits.
- The CU count comes from the device. Do not hard-code it for another SKU.
