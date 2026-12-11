# gemm_heaviest, TLX arm

- Problem: FP8 row-wise GEMM 2032 x 18432 x 8192 (the QKV + gate projection).
- Arm: KernelForge `--kernel-backend tlx`. Allowed languages on the scored path: TLX and Triton. This arm ran first on the problem's GPU.
- Agent: Codex `gpt-6.2-sol`, reasoning effort high, 3.5 h budget, `--gpu-type mi355x`.
- Kernel: [`kernel.py`](kernel.py) is the arm's best commit, verbatim. It is agent output: it is not formatted to the repository style.

## Re-measured speedup (MI355X, same GPU, 5 interleaved rounds)

Mean speedup over the cases: **1.498x** against the SGLang incumbent.

| Case | Incumbent ms | This arm ms (min-max) | Speedup |
|---|---|---|---|
| 2032 x 18432 x 8192 | 0.38277 | 0.25556 (0.24564-0.26148) | 1.498 |

## Search

Best 1.536x in the search, at 68 min. Best at 60 min: 1.423x. Best at 120 min: 1.536x. First KEEP at 23 min. 13 iterations (2 kept). Stop: time budget.

## Language audit

Pass: no violations under the allowed languages (TLX and Triton).

- Languages on the scored path: **TLX**. TLX: `_qkv_projection` (100 % of kernel time).
- Inline assembly: no.
- Incumbent calls: `gemm_a8w8_CK` only on the guarded fallback branch.
