# attn_prefill_fp8, Triton+Gluon arm

- Problem: FP8 paged extend (prefill) attention: full layer and sliding window.
- Arm: KernelForge `--kernel-backend triton`. Allowed languages on the scored path: Triton and Gluon (not TLX). This arm ran first on the problem's GPU.
- Agent: Codex `gpt-6.2-sol`, reasoning effort high, 3.5 h budget, `--gpu-type mi355x`.
- Kernel: [`kernel.py`](kernel.py) is the arm's best commit, verbatim. It is agent output: it is not formatted to the repository style.

## Re-measured speedup (MI355X, same GPU, 5 interleaved rounds)

Mean speedup over the cases: **1.215x** against the SGLang incumbent.

| Case | Incumbent ms | This arm ms (min-max) | Speedup |
|---|---|---|---|
| full layer | 2.5728 | 2.5247 (2.5059-2.5327) | 1.019 |
| sliding window | 0.39141 | 0.27736 (0.27624-0.27969) | 1.411 |

## Search

Best 1.218x in the search, at 113 min. Best at 60 min: 1.126x. Best at 120 min: 1.218x. First KEEP at 41 min. 7 iterations (3 kept). Stop: time budget.

## Language audit

Pass: no violations under the allowed languages (Triton and Gluon).

- Languages on the scored path: **Gluon**. Gluon: `_muse_dense_extend` (97-99.7 % of kernel time) and `_pack_kv`.
- Inline assembly: yes, through the language's own `inline_asm_elementwise` op. The rule allows it.
- Incumbent calls: none.
