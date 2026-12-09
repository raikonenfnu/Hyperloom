---
title: RMSNorm and fused norm epilogues on TLX — authoring card
kind: sota_card
operator: norm
backend: tlx
gens: [gfx950]
dtypes: [bf16, fp16]
regimes: [prefill, decode]
status: experimental
updated: 2026-12-09
sources:
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/norm
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/fused
---

# Norm and fused norm kernels × TLX

## Reference kernels (gfx950)
| File | Entry | Notes |
|---|---|---|
| `norm/gfx950.py` | `rmsnorm(x, weight, bias=None, residual=None, post_norm_addend=None, eps=1e-5)` | A TLX kernel for FP16/BF16 rows of 4096 features, a plain kernel otherwise. The choice depends only on row width and dtype, so a row's result does not depend on the batch. |
| `fused/norm_residual_norm/gfx950.py` | `norm_residual_norm(...)` | Post-norm, residual add and pre-norm in one pass. Persistent or streaming by rows and H. |
| `fused/rmsnorm_gate/gfx950.py` | `rmsnorm_gate(x, gate, eps, out)` | RMSNorm with a gate multiply. |
| `fused/qk_norm_rope_kv_cache/gfx950.py` | `qk_norm_rope_kv_cache(...)` | QK norm, RoPE and the KV-cache write, with FP8 cache scales. Plain Triton. |

## Pitfalls
- These kernels are memory-bound. Compare against the bandwidth floor, not against MFMA peak.
- The sm100 norm kernels assume 32-lane warps and do not compile on gfx950.
