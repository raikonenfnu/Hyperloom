---
title: Paged attention (prefill and decode, BF16 or FP8 KV) on TLX — authoring card
kind: sota_card
operator: paged_attention
backend: tlx
gens: [gfx950, gfx1250]
dtypes: [bf16, fp16, fp8_e4m3]
regimes: [prefill, decode, speculative_verify]
status: experimental
updated: 2026-12-09
sources:
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/paged_attn
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/paged_attn_fp8
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/paged_prefill
---

# Paged attention × TLX

## TL;DR
On gfx950, port `paged_attn/gfx950_prefill.py` for prefill and `paged_attn/gfx950_decode.py` for decode. Both
read SGLang's paged pool layout. Both accept FP8 (`e4m3fn`) K/V with per-tensor dequant scales. Decode accepts
query_length 1 to 8, which covers MTP and speculative verification.

## Reference kernels
| File | Arch | What it runs |
|---|---|---|
| `paged_attn/gfx950_prefill.py` `paged_attention_prefill` | gfx950 | Causal prefill with a cached prefix and an optional sliding window. BF16/FP16 Q. K/V in Q's dtype or FP8 with per-tensor descales. The TLX kernel `_paged_prefill_tlx_kernel` requires `HEAD_DIM == 64`. |
| `paged_attn/gfx950_decode.py` `paged_attention_decode` | gfx950 | Two-phase split-K decode, ported from aiter's `pa_decode_gluon`. Phase 1 streams KV pages to LDS with `tlx.async_load` (double-buffered) and writes partials with a base-2 LSE. Phase 2 merges the splits. GQA, sliding windows, query_length 1 to 8. |
| `paged_attn/gfx1250_decode.py` | gfx1250 | BF16 page-64 GQA decode with TDM stages and explicit WMMA operands. |
| `paged_attn_fp8/gfx1250_decode.py` | gfx1250 | E4M3 K/V with per-KV-head scales, packed 5-D cache. |
| `paged_prefill/gfx1250.py`, `gfx1250_wmma.py` | gfx1250 | BF16 paged prefill. |

## Contract (gfx950)
| Item | Prefill | Decode |
|---|---|---|
| Q | packed `(tokens, q_heads, D)`, rows `cu_seqlens_q[b]:cu_seqlens_q[b+1]` | `(seqs * query_length, q_heads, D)` |
| K/V cache | `(blocks, page_size, kv_heads, D)`, SGLang's pool | 4-D `HND` `[blocks, kv_heads, page, D]` or `NHD` `[blocks, page, kv_heads, D]` (SGLang's pool viewed by page), or aiter's packed 5-D cache |
| FP8 KV | `k_descale`, `v_descale`: one-element FP32 tensors, K/V = stored * descale | same, on the 4-D caches only |
| Masking | row `i` sees keys `j <= ctx - q_len + i`, and `j > ctx - q_len + i - w` with a window | causal across the query positions |
| Required | `HEAD_DIM == 64` on the TLX path | `causal=True`, automatic splits |

## Configs and knobs
- Prefill: `rows`, `waves_per_eu` (default 2), `seq_major` (picked from batch and context length), `zig`
  (longest-first tile pairing, picked from the CU count), K/V LDS padding. The FP8 path uses its own LDS layout
  with 16-element interleaved rows.
- Decode: `get_pa_decode_config` picks the split count and the kernel variant from the shape. A tuned D64
  variant vector-loads packed K/V for `query_length == 1` and page size 16 on the 5-D cache.

## Port steps for this operator
1. Match the KV layout first. SGLang's pool is `(blocks, page_size, kv_heads, D)`. Prefill reads it directly.
   Decode reads it as `NHD`. Do not repack the cache inside the timed call.
2. Match the FP8 scale granularity. The gfx950 kernels take per-tensor scales. Per-head or per-token scales need
   a change to the scale load.
3. Match the decode query length to the task. A speculative verify step has `query_length` greater than 1.
4. Keep the two-phase decode structure. The reduce kernel is part of the scored path.

## Forge examples
The forge-loop examples `tlx-paged-attention-fp8-prefill-forge-loop` and `tlx-paged-attention-fp8-decode-forge-loop` are in `src/kernelforge/examples/`.
Each one starts from a PyTorch v0 and asks for a port of the reference kernel in this card. Its driver
makes synthetic inputs and compares the output with an independent reference.

## Pitfalls
- Decode is latency-bound. Read `../../skills/optimize/tlx_levers/decode_latency.md` before you stage K or V
  through LDS. In a measured full-attention decode, single-slot LDS staging at 1 wave per SIMD lost 25 % to direct
  loads with a layout pin.
- FP8 on the packed 5-D cache is not covered on gfx950. Use the 4-D caches.
- The TLX prefill kernel asserts head dim 64. Another head dim needs a different kernel.
- Back-to-back calls of one sliding-window decode case can stay in the Infinity Cache and read fast. Flush the
  cache between iterations when you compare with a profiled time.
