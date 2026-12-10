# Muse Spark FP8-KV verify attention: KernelForge TLX vs Triton-backend winners (MI350X)

This directory keeps the two best kernels that KernelForge found for one problem in experiment 1
([issue #3](https://github.com/raikonenfnu/Hyperloom/issues/3)). The analysis is in the linked comparison issue.

| File | What it is |
|---|---|
| `incumbent.py` | The SGLang serving path: FlyDSL `muse_verify_fly` (full layers) or Triton `_swa_verify_partials` (sliding layers), then the `_reduce_norm_gate` merge. |
| `tlx_best.py` | KernelForge TLX backend, best KEEP (iteration 6). Async copies to LDS, LDS buffers, commit and wait groups, packed FP8 unpack. |
| `triton_best.py` | KernelForge Triton backend, best KEEP (iteration 6). Direct global loads with compiler pipelining. One TLX construct: a pinned MFMA operand layout for P x V (`_verify_pv`). |
| `driver.py`, `graph_harness.py` | The measurement surface: correctness against an FP32 reference, then a HIP-graph bench of 16 calls per replay. |
| `program.md` | The problem contract that both arms received. It names TLX as the backend and points at a TLX reference kernel. Both arms got the same text. |
| `baseline_perf.yaml` | Incumbent time per case on MI350X. |

The kernel files are the agents' output without changes.

## The problem

The op is the attention of the target-model verify step (SGLang, TP8, DFlash2 speculative decoding) on one rank:

- 8 verify query tokens per request, 1 or 2 requests.
- 16 query heads and 2 KV heads (GQA 8), head_dim 64.
- FP8 e4m3 KV cache in pages of 16 tokens (NHD), per-tensor descale 1.0.
- Causal within the verify tokens. Sliding layers also limit each query to its last 2047 keys.
- The output is BF16, after a weightless per-head RMSNorm and a `sigmoid(gate)` multiply.

| Case | Layer | Requests | KV length | Incumbent on MI350X (us) |
|---|---|---:|---|---:|
| `full_b1` | full attention | 1 | 50008 | 24.153 |
| `swa_b1` | sliding window 2047 | 1 | 50008 | 9.330 |
| `full_b2` | full attention | 2 | 50008, 50248 | 25.895 |
| `swa_b2` | sliding window 2047 | 2 | 50008, 50248 | 9.700 |

## Results (experiment 1, KernelForge per-run numbers)

| Kernel | Mean speedup | full_b1 (us) | full_b2 (us) | swa_b1 (us) | swa_b2 (us) |
|---|---:|---:|---:|---:|---:|
| Incumbent | 1.000x | 24.153 | 25.895 | 9.330 | 9.700 |
| `tlx_best.py` (iteration 6) | 1.607x | 14.813 | 17.493 | **5.553** | **5.950** |
| `triton_best.py` (iteration 5 medians) | 1.745x | **11.098** | **14.453** | 6.183 | 6.653 |
| `triton_best.py` (iteration 6) | 1.766x | not recorded | not recorded | not recorded | not recorded |

The per-case times come from the agents' own HIP-graph medians in the run logs. KernelForge stored only the
mean speedup per iteration. The Triton arm's iteration 6 changed only the sliding-layer tiling.

## Run it

Use the SGLang ROCm image `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261205`. It has Triton
`3.9.0+gitb7ddcf86` and the `triton-utlx` 3.8.0.post1 plugin, which provides `triton.language.extra.tlx`.

```bash
cp tlx_best.py kernel.py        # or triton_best.py, or incumbent.py
python3 driver.py               # correctness on the four cases
python3 driver.py --bench-mode  # HIP-graph timing per case
```

The driver builds the full-size KV pools (2.45 GB per full-layer pool), so one GPU with enough free memory is
needed. Run the variants on the same physical GPU to compare them.

## Setup of experiment 1

- Hardware: one AMD Instinct MI350X (gfx950).
- Agent: Codex `gpt-6.2-sol`, reasoning effort high, through KernelForge's Codex backend.
- Budget: 3.5 h per arm. Both arms ran on the same physical GPU, one after the other: the TLX arm first, then the Triton arm.
