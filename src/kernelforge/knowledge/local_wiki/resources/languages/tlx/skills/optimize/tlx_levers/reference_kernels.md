---
title: TLX reference kernels for gfx950 — where they are, what they cover, how to port them
kind: skill
gens: [gfx950, gfx1250]
dtypes: [bf16, fp16, fp8_e4m3, mxfp4]
regimes: [prefill, decode, both]
status: experimental
updated: 2026-12-09
sources:
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/tutorials
---

# TLX reference kernels for gfx950

The TLX ops library (`triton.tlx.ops` in fbtriton) holds tuned kernels for each architecture. Each kernel
has a shape list from real workloads and correctness tests. Start from these kernels.

## Find the source
Use the first location that exists:
1. The path that the task's `program.md` gives.
2. `python -c "import triton.tlx.ops, os; print(os.path.dirname(triton.tlx.ops.__file__))"` (fbtriton
   builds only).
3. A checkout of fbtriton at the pinned revision in `../../../INDEX.md`. The kernels are in
   `third_party/tlx/ops/kernels/<op>/`. The tutorials are in `third_party/tlx/tutorials/`.

## Kernels by operator
Paths are relative to `third_party/tlx/ops/kernels/`.

| Operator | gfx950 file | Contract summary |
|---|---|---|
| Routed MoE, BF16 activations, MXFP4 weights (A16W4) | `moe_mxfp/gfx950_a16w4.py`, `moe_mxfp/gfx950_a16w4_decode.py` | Quark natural layout: `w13` uint8 `[E, 2I, K/2]` with scales `[E, 2I, K/32]` (gate rows first). `w2` uint8 `[E, H, I/2]` with scales `[E, H, I/32]`. Low nibble holds the even element. Up to 64 tokens, the decode engine loads weights straight to registers. |
| Routed MoE, MXFP4 activations and weights (A4W4) | `moe_mxfp/gfx950.py` | Activation quantization, stage-1 GEMM with SiLU and requantization, stage-2 GEMM, finalize. HIP-graph capturable. |
| Routed MoE, BF16 | `moe/gfx950.py`, `moe/routing_gfx950.py` | Expert block alignment, dual-B stage-1 GEMM with SiLU, stage-2 GEMM, finalize. |
| Paged attention decode | `paged_attn/gfx950_decode.py` | Two-phase split-K. BF16/FP16 KV, or FP8 e4m3fn KV with per-tensor scales. GQA, sliding window, query length 1 to 8 (speculative decoding). 4-D caches in `HND` or `NHD` (SGLang page view) order. |
| Paged attention prefill | `paged_attn/gfx950_prefill.py` | Causal prefill over a paged cache `(blocks, page_size, kv_heads, D)`. FP8 e4m3fn KV with per-tensor scales. Sliding window. TLX path for head dim 64. |
| MoE router logits (BF16 x, FP32 weight) | `router_gemm/gfx950.py` | Exact FP32 result from three BF16 MFMAs. GEMV path up to 9 tokens. Deterministic split-K above. |
| Dense GEMM | `mm/gfx950.py` | LocalSplitU, persistent, register-resident and direct-to-LDS paths behind one entry. |
| Grouped GEMM | `grouped_gemm/gfx950.py`, `grouped_gemm_mxfp/gfx950.py` | 2x2 quadrant inter-wave pipeline. |
| FP8 or MXFP8 GEMM | `mm_fp8/gfx950.py`, `mm_mxfp/gfx950.py` | E4M3 data. MXFP8 uses E8M0 per-32 scales. |
| Varlen flash attention | `flash_attn_varlen/gfx950.py` | Forward. `gfx950_bwd.py` is the backward. |
| Fused small ops | `fused/*/gfx950.py` | RMSNorm plus gate, QK norm plus RoPE plus KV cache write, router top-k plus align, MXFP4 sort plus quant. |

The smallest complete pipeline example is `tutorials/amd_gemm_warp_pipeline.py`.

## Operator cards
Read the card for the operator before the first edit. The card gives the exact contract, the config rule,
the operator-specific port steps and the pitfalls. Paths are relative to `../../../operators/`.

| Operator | Card |
|---|---|
| MXFP4 MoE, A4W4 and A16W4 | `moe_mxfp4/tlx.md` |
| BF16 MoE | `moe_bf16/tlx.md` |
| Paged attention, prefill and decode, BF16 or FP8 KV | `paged_attention/tlx.md` |
| FP8 GEMM with row and column scales (`gemm_a8w8`) | `gemm_fp8_rowwise/tlx.md` |
| MX-scaled GEMM and grouped MXFP GEMM | `gemm_mxfp/tlx.md` |
| BF16/FP16 dense and grouped GEMM | `gemm_bf16/tlx.md` |
| MoE router GEMM | `router_gemm/tlx.md` |
| Flash attention, dense, varlen and MXFP8 | `flash_attention/tlx.md` |
| RMSNorm and fused norm epilogues | `norm_fused/tlx.md` |
| Kimi Delta Attention | `linear_attention_kda/tlx.md` |

No card covers these families yet: `collectives/`, `allreduce/`, `megakernel/`, `hstu_attn/`,
`hstu_cross_attn/`, `mla_window_attn/`, `window_attn_varlen/`, `flex_attention/`, `swiglu_ffn/`, `bmm/` and
the NVIDIA-only families. Read their module docstrings directly.

## Port a reference kernel
Follow `port_recipe.md` in this folder. It holds the steps that are the same for every operator, and the
scored-path rule.

## Traps
- A reference file can use a TLX name that the installed build does not have. Probe first. Replace the
  name with an older equivalent, or stop and report it.
- A reference kernel can need a weight preparation step at load time. Move it outside the timed region
  only if the task contract allows a preparation step. Otherwise time it.
- The accumulation order of a split-K path depends on the token bucket. Bits can differ between batch
  sizes. Use the task's SNR gate, not bitwise equality, unless the task asks for bit identity.
