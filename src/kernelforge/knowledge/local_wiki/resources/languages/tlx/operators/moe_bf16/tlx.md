---
title: BF16 routed MoE on TLX — authoring card
kind: sota_card
operator: moe
backend: tlx
gens: [gfx950, gfx1250]
dtypes: [bf16]
regimes: [prefill, decode]
status: experimental
updated: 2026-12-09
sources:
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/moe
---

# BF16 routed MoE × TLX

## TL;DR
`moe/gfx950.py` runs a whole BF16 routed MoE in one call on the shared `tlx.ops.mm` register core: block
alignment, the stage-1 gate/up GEMM with fused SiLU, the stage-2 down GEMM and the finalize. Launch shapes depend
only on the token count, so the op is HIP-graph capturable. The MXFP4 MoE ops share its finalize.

## Contract
`moe(x, topk_weights, topk_ids, w13, w2, expert_start, post_norm_weight, post_norm_eps, post_norm_gain, out)`.
`x` is `[T, K]`. `w13` is `[E, 2I, K]` (gate rows first). `w2` is `[E, H, I]`.

## Configs and knobs
`pick_config(rows)` returns a (gate/up, down) pair with one shared `BLOCK_M`. The tiers run from small-M
decode configs (up to 2048 rows) to 128- and 256-row quad tiles for very large row counts.

## Pitfalls
- Muse Spark has two BF16-expert layers among MXFP4 layers. Those layers need this card, not the MXFP4 card.
