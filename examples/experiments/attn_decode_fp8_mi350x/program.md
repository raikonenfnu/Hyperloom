# Program: optimize the Muse Spark FP8-KV target-verify attention

**GPU**: gfx950 (AMD Instinct MI355X, CDNA4)
**Backend**: tlx

## Objective

Make `verify_attention` in `kernel.py` faster on the four scored cases. Keep the result correct. The loop gates
correctness on an SNR threshold (30 dB) against an FP32 torch reference before it benchmarks a change. The score is
the equal-weight mean of the per-case speedups.

## What the op does

This is the attention of the target-model verify step of Muse Spark (SGLang, TP8, DFlash2 speculative decoding).
Each request has 8 verify query tokens. Each rank has 16 query heads and 2 KV heads (GQA 8), and head_dim 64. The KV
cache is FP8 e4m3 in pages of 16 tokens (NHD layout, `[pages, 16, kv_heads, 64]`), with per-tensor descales of 1.0.

For each request with KV length `L` (the 8 verify tokens are the last 8 keys), query token `t` sits at position
`p = L - 8 + t`. It attends to keys `j <= p` (causal). Sliding-window layers also need `j > p - 2047`. The softmax
scale is `64 ** -0.5`. The op then rounds the attention output to BF16, applies a weightless per-head RMSNorm
(eps 1e-5) and multiplies by `sigmoid(gate)`. The output is `[tokens, 16 * 64]` BF16.

The model has 16 full-attention layers and 46 sliding-window layers (window 2047 keys) per step. The two layer types
run different incumbent kernels, so they are separate cases.

## Scored cases

All cases: `q` `[8n, 16, 64]` BF16 contiguous. `gate` `[8n, 1024]` BF16, a column slice of the `[8n, 2304]` fused
QKV-gate projection (row stride 2304). `seqused_k` `[n]` int64 = KV length including the 8 verify tokens.
`block_table` `[n, 65536]` int32 (random distinct pool pages). `cu_seqlens_q` `[n + 1]` int32. `k_descale` and
`v_descale` `[1]` FP32 = 1.0.

| case | layer | requests n | tokens | seqused_k | K / V cache (each) | window |
|---|---|---:|---:|---|---|---:|
| `full_b1` | full attention | 1 | 8 | 50008 | `[1197603, 16, 2, 64]` fp8 e4m3 (2.45 GB) | 0 |
| `swa_b1` | sliding window | 1 | 8 | 50008 | `[239520, 16, 2, 64]` fp8 e4m3 (0.49 GB) | 2047 |
| `full_b2` | full attention | 2 | 16 | 50008, 50248 | `[1197603, 16, 2, 64]` fp8 e4m3 | 0 |
| `swa_b2` | sliding window | 2 | 16 | 50008, 50248 | `[239520, 16, 2, 64]` fp8 e4m3 | 2047 |

The pool sizes are the per-layer KV pools of the profiled server. One full-layer K pool is larger than 2^31 bytes,
so page offsets need 64-bit address math.

## Incumbent

`kernel.py` starts as the SGLang serving call (`aiter_backend._muse_verify_attention` with the merge deferred, then
`FusedRMSNormGate.forward_verify_partials`):

- Full layers: `gqa_verify_flydsl` (FlyDSL). It runs an int64 to int32 copy of `seqused_k`, the `muse_verify_fly`
  split-KV partials kernel (exact BF16 QK and PV, 256 / n splits) and the `_reduce_norm_gate` Triton merge.
- Sliding layers: `swa_verify_splitkv` (Triton). It runs `_swa_verify_partials` (16 splits over the window) and the
  `_reduce_norm_gate` merge.

Incumbent time per call (driver bench, MI355X, 16 back-to-back calls per graph replay):

| case | incumbent us | profiled us (serving trace, sum of kernels) |
|---|---:|---:|
| `full_b1` | 22.3 | 24.2 (copy 3.8 + `muse_verify_fly` 15.8 + `_reduce_norm_gate` 4.6) |
| `swa_b1` | 8.7 | 10.9 (`_swa_verify_partials` 6.7 + `_reduce_norm_gate` 4.2) |
| `full_b2` | 24.4 | not in the traces |
| `swa_b2` | 8.9 | not in the traces |

The work is small and latency bound. A full-layer call reads 12.8 MB of KV per request. A sliding-layer call reads
0.5 MB per request. Fixed costs (launches, the split merge, the int32 copy) are a large share of the time.

## TLX reference kernel

Start from `third_party/tlx/ops/kernels/paged_attn/gfx950_decode.py` in facebookexperimental/triton at commit 7d363b28. Its `pa_decode_tlx` is a two-phase split-K paged decode. It supports FP8 e4m3 KV with per-tensor descales,
the NHD page layout (`kv_layout="NHD"`), query length 1 to 8 with causal masking across the query positions, sliding
windows (`sliding_window` = keys per query row including itself, so 2047 here), and an output RMSNorm times sigmoid
gate in the reduce kernel (`out_gate`, `out_norm_eps`). Copy the kernels you need into `kernel.py`. Check these
points: the gate here has row stride 2304, the norm eps is 1e-5, the incumbent rounds the merged output to BF16
before the norm, and the block table width is 65536.

## Optimization ideas (not prescriptions — measure everything)

- **Split count and grid.** One or two requests give few programs. Pick splits so the grid fills 256 CUs.
- **One launch.** Remove the int32 copy and fuse the merge (for example the last program of a row merges the
  partials) to cut fixed launch costs.
- **FP8 MFMA.** Use FP8 Q x FP8 K and FP8 P x FP8 V where the SNR allows.
- **Sliding layers.** Only the last 129 pages of each request matter. Spread them over more programs.

## Modification rules

1. Keep the public `verify_attention(q, k_cache, v_cache, seqused_k, block_table, cu_seqlens_q, gate, k_descale,
   v_descale, window)` signature. The driver imports it.
2. Keep the kernel in the Triton/TLX toolchain.
3. Do NOT edit `driver.py` or `graph_harness.py`. They are the measurement surface, and the loop blocks
   edits to them. The benchmark runs under HIP graph capture, so the kernel must stay capture-safe: no
   host syncs and no host branch on a device value.
4. Change the tracked file. Do not create a new file. A KEEP commits tracked edits only, unless the
   campaign names a new file with `--commit-new-path`.
5. Run the driver yourself before you finish. The loop then runs a canonical correctness and benchmark
   pass and keeps the change only if it is correct and faster than the current best.
6. The scored path must run a Triton or TLX kernel that you wrote in kernel.py. Keep the incumbent call only as the
   fallback for shapes outside the scored cases.
7. Compute every call from its inputs. Do not reuse results across calls. The bench runs 16 identical calls per graph
   replay.
