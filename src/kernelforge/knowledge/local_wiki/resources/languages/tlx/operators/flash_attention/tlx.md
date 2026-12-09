---
title: Flash attention (dense, varlen, MXFP8) on TLX — authoring card
kind: sota_card
operator: flash_attention
backend: tlx
gens: [gfx950, gfx1250]
dtypes: [bf16, fp16, mxfp8]
regimes: [prefill, training]
status: experimental
updated: 2026-12-09
sources:
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/flash_attn
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/flash_attn_varlen
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/flash_attn_mxfp8
---

# Flash attention × TLX

## TL;DR
For paged KV caches, use `../paged_attention/tlx.md`. Use this card for contiguous or packed variable-length
attention.

## Reference kernels
| File | Arch | What it runs |
|---|---|---|
| `flash_attn/gfx950.py` `attention(q, k, v, sm_scale, causal, config=None)` | gfx950 | Rotated-cluster forward. The differentiable path supports contiguous square MHA with head dim 64 or 128. |
| `flash_attn/gfx950_bwd.py` | gfx950 | Dense BF16 backward families. |
| `flash_attn_varlen/gfx950.py` `flash_attn_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, sm_scale, causal)` | gfx950 | Packed varlen forward, FP16/BF16, head dim 128 only, bottom-right causal alignment. |
| `flash_attn_mxfp8/gfx950.py` | gfx950 | MXFP8 forward with block-scaled Q, K, V and P. |
| `flash_attn/gfx1250.py`, `flash_attn_mxfp8/gfx1250.py` | gfx1250 | TDM-pipelined forward. |

## Pitfalls
- The varlen kernel supports head dim 128 only. A head-dim-64 task needs the dense kernel or a change.
