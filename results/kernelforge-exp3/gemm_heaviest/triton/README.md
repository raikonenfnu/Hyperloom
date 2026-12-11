# gemm_heaviest, Triton+Gluon arm

- Problem: FP8 row-wise GEMM 2032 x 18432 x 8192 (the QKV + gate projection).
- Arm: KernelForge `--kernel-backend triton`. Allowed languages on the scored path: Triton and Gluon (not TLX). This arm ran second on the problem's GPU.
- Agent: Codex `gpt-6.2-sol`, reasoning effort high, 3.5 h budget, `--gpu-type mi355x`.
- Kernel: [`kernel.py`](kernel.py) is the arm's best commit, verbatim. It is agent output: it is not formatted to the repository style.

## Re-measured speedup (MI355X, same GPU, 5 interleaved rounds)

Mean speedup over the cases: **1.467x** against the SGLang incumbent.

| Case | Incumbent ms | This arm ms (min-max) | Speedup |
|---|---|---|---|
| 2032 x 18432 x 8192 | 0.38277 | 0.26096 (0.25504-0.26212) | 1.467 |

## Search

Best 1.423x in the search, at 181 min. Best at 60 min: 1.227x. Best at 120 min: 1.300x. First KEEP at 21 min. 6 iterations (4 kept). Stop: time budget.

## Language audit

Pass: no violations under the allowed languages (Triton and Gluon).

- Languages on the scored path: **Gluon**. Gluon: `_reuse_gemm`, for 16-byte-aligned inputs (the scored case). The Triton `_fp8_gemm` runs only for unaligned inputs.
- Inline assembly: no.
- Incumbent calls: `gemm_a8w8_CK` only on the guarded fallback branch.
