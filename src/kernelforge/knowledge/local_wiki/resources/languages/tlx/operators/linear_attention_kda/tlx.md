---
title: Kimi Delta Attention (KDA) prefill and decode on TLX — authoring card
kind: sota_card
operator: linear_attention
backend: tlx
gens: [gfx950]
dtypes: [bf16]
regimes: [prefill, decode]
status: experimental
updated: 2026-12-09
sources:
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/kda
---

# KDA × TLX

## Reference kernels (gfx950)
| File | Entry | Notes |
|---|---|---|
| `kda/gfx950_prefill.py` | `kda_paged_prefill(q, k, v, g, beta, *, scale=1.0, initial_state=None, cu_seqlens, A_log, dt_bias, ...)` | Stateful chunk-parallel prefill: 64-token chunks, 16-token bands. Recurrent states use the V-major `[N, H, V, K]` layout, dense or as slots of a state pool. |
| `kda/gfx950_decode.py` | `kda_recurrent_decode(q, k, v, g, beta, *, scale, state_pool, read_indices, write_indices, cu_seqlens, A_log, ...)` | Recurrent decode. Plain Triton. |

## Pitfalls
- Match the state layout. A K-major state needs a transpose or a different load order.
