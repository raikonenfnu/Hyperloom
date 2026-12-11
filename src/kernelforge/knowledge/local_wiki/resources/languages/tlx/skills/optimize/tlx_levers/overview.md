---
title: TLX on AMD Instinct — when to use it, and the step order
kind: language
gens: [gfx950, gfx1250]
dtypes: [fp16, bf16, fp8_e4m3, mxfp4]
regimes: [prefill, decode, both]
status: experimental
updated: 2026-12-09
sources:
  - https://pytorch.org/blog/tlx-ops-bridging-kernel-research-and-real-world-performance/
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx
---

# TLX on AMD — when to use it, and the step order

## When TLX is the correct tool
| Evidence | Decision |
|---|---|
| A TLX reference kernel exists for the operator | Port it. See `reference_kernels.md`. |
| Triton autotune converged, and the ISA shows MFMAs waiting on `s_waitcnt` for global loads | Use TLX async copies plus a warp pipeline. |
| The kernel is bandwidth bound and already near the HBM roofline | Do not use TLX. Reduce the bytes moved instead. |
| The cost is launch overhead or many small kernels | Do not use TLX. Fuse or capture the graph instead. |
| The compiler inserts a `convert_layout` through LDS before an MFMA | Use `tlx.local_load(..., layout=...)` to load in the MFMA layout. |

## Step order
Make one change per step. Measure after each step.
1. Correct port or first version, with the incumbent kept as the fallback.
2. Tile, `num_warps` and launch config at the exact task shapes.
3. Async copies to LDS (`async_load` or `buffer_load_to_local`) with 2 or 3 buffers.
4. Warp-pipeline stages ("mfma" priority 0, "mem" priority 1).
5. Wait-group depth and copy issue distance.
6. Stage priorities. On this build `amd_sched_barrier` and `amd_iglp_opt` emit nothing, and `amd_sched_group_barrier` does not exist.
7. Shape special cases: split-K for underfilled grids, decode engines for few tokens, XCD remap.

## Shape regimes
- Decode with few tokens: the kernel streams weights or KV. Use the GEMV or decode engine of the
  reference kernel. Fill all CUs with split-K or with many programs per expert.
- Prefill with many tokens: the kernel is MFMA bound. Use large tiles, the inter-wave pipeline and LDS
  buffers.
- Underfilled grid (fewer tiles than CUs): use split-K with a deterministic reduction, or smaller tiles.
