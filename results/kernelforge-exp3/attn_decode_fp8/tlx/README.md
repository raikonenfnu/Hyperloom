# attn_decode_fp8, TLX arm

- Problem: Target-verify attention on the FP8 paged KV cache: full layer and sliding window, batch 1 and 2.
- Arm: KernelForge `--kernel-backend tlx`. Allowed languages on the scored path: TLX and Triton. This arm ran first on the problem's GPU.
- Agent: Codex `gpt-6.2-sol`, reasoning effort high, 3.5 h budget, `--gpu-type mi355x`.
- Kernel: [`kernel.py`](kernel.py) is the arm's best commit, verbatim. It is agent output: it is not formatted to the repository style.

## Re-measured speedup (MI355X, same GPU, 5 interleaved rounds)

Mean speedup over the cases: **1.739x** against the SGLang incumbent.

| Case | Incumbent ms | This arm ms (min-max) | Speedup |
|---|---|---|---|
| full, bs 1 | 0.02247 | 0.010665 (0.010585-0.010705) | 2.107 |
| full, bs 2 | 0.023688 | 0.01414 (0.014065-0.014263) | 1.675 |
| window, bs 1 | 0.008743 | 0.005335 (0.00531-0.005355) | 1.639 |
| window, bs 2 | 0.009053 | 0.0059 (0.00588-0.00591) | 1.534 |

## Search

Best 1.745x in the search, at 124 min. Best at 60 min: 1.626x. Best at 120 min: 1.714x. First KEEP at 43 min. 10 iterations (4 kept). Stop: time budget.

## Language audit

Pass: no violations under the allowed languages (TLX and Triton).

- Languages on the scored path: **TLX + Triton**. TLX: `_verify_partials`. Triton: `_merge_verify`.
- Inline assembly: no.
- Incumbent calls: `gqa_verify_flydsl`, `swa_verify_splitkv`, `verify_reduce_norm_gate` only on the guarded fallback branch.
