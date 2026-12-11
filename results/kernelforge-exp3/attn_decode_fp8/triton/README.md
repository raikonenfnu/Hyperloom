# attn_decode_fp8, Triton+Gluon arm

- Problem: Target-verify attention on the FP8 paged KV cache: full layer and sliding window, batch 1 and 2.
- Arm: KernelForge `--kernel-backend triton`. Allowed languages on the scored path: Triton and Gluon (not TLX). This arm ran second on the problem's GPU.
- Agent: Codex `gpt-6.2-sol`, reasoning effort high, 3.5 h budget, `--gpu-type mi355x`.
- Kernel: [`kernel.py`](kernel.py) is the arm's best commit, verbatim. It is agent output: it is not formatted to the repository style.

## Re-measured speedup (MI355X, same GPU, 5 interleaved rounds)

Mean speedup over the cases: **1.651x** against the SGLang incumbent.

| Case | Incumbent ms | This arm ms (min-max) | Speedup |
|---|---|---|---|
| full, bs 1 | 0.02247 | 0.011965 (0.01195-0.012) | 1.878 |
| full, bs 2 | 0.023688 | 0.014893 (0.014828-0.015038) | 1.591 |
| window, bs 1 | 0.008743 | 0.005453 (0.005423-0.005458) | 1.603 |
| window, bs 2 | 0.009053 | 0.00591 (0.005895-0.005913) | 1.532 |

## Search

Best 1.667x in the search, at 192 min. Best at 60 min: 1.456x. Best at 120 min: 1.560x. First KEEP at 51 min. 6 iterations (6 kept). Stop: time budget.

## Language audit

Pass: no violations under the allowed languages (Triton and Gluon).

- Languages on the scored path: **Gluon + Triton**. Full-layer cases: Gluon `_full_staged_partials`, then Triton `_verify_merge`. Window cases: Triton only (`_verify_partials`, `_verify_merge`).
- Inline assembly: no.
- Incumbent calls: `gqa_verify_flydsl`, `swa_verify_splitkv`, `verify_reduce_norm_gate` only on the guarded fallback branch.
