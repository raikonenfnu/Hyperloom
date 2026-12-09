---
title: MoE router GEMM (exact FP32 logits from BF16 x and FP32 weight) on TLX — authoring card
kind: sota_card
operator: router_gemm
backend: tlx
gens: [gfx950, gfx1250]
dtypes: [bf16, fp32]
regimes: [prefill, decode]
status: experimental
updated: 2026-12-09
sources:
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/router_gemm
---

# Router GEMM × TLX

## TL;DR
`router_gemm` computes `x.float() @ weight.T` for BF16 `x` and an FP32 `weight` with exact products. Each FP32
weight element is split into three BF16 parts (`hi`, `mid`, `lo`), so three BF16 MFMA products accumulate in
FP32. gfx950 has no TF32 MFMA, and FP32 MFMA runs at a sixteenth of the BF16 rate.

## Reference kernels
| File | Arch | What it runs |
|---|---|---|
| `router_gemm/gfx950.py` | gfx950 | A GEMV kernel for few tokens, and an MFMA split-K kernel plus a reduce kernel above that. This file uses plain Triton, with no `tlx.*` calls. |
| `router_gemm/gfx1250.py` | gfx1250 | The same GEMV kernel. The tile kernel uses TDM descriptor loads through LDS and a two-buffer pipeline with L2 prefetch. |

## Contract
| Item | Value |
|---|---|
| Entry | `router_gemm(x, weight, out)` |
| `x` | BF16 `[T, K]` |
| `weight` | FP32 `[E, K]`, kept FP32 in memory. The split happens in registers. |
| Output | FP32 `[T, E]` |

## Configs and knobs
- `T <= GEMV_MAX_TOKENS` → the GEMV kernel, `gemv_config(T, E, K)`.
- Larger T → `mfma_config(T, E, K)` gives block sizes and a split-K count. The split count halves until it
  divides K. A split count above 1 adds the reduce kernel.

## Port steps for this operator
1. Check the incumbent's numerics. A router that computes in BF16 gives different logits, and the top-k choice
   can change. Match the incumbent, or get the tolerance decision first.
2. Pick the kernel by the task's token count: GEMV for decode, MFMA split-K for prefill.

## Pitfalls
- The router is usually about 1 % of a step. Check its share in the kernel table before you spend a session.
