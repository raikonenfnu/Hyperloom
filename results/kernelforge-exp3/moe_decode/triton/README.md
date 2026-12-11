# moe_decode, Triton+Gluon arm

- Problem: Routed MXFP4 (A4W4) expert projections of the 32 local experts for 8 and 16 tokens.
- Arm: KernelForge `--kernel-backend triton`. Allowed languages on the scored path: Triton and Gluon (not TLX). This arm ran first on the problem's GPU.
- Agent: Codex `gpt-6.2-sol`, reasoning effort high, 3.5 h budget, `--gpu-type mi355x`.
- Kernel: [`kernel.py`](kernel.py) is the arm's best commit, verbatim. It is agent output: it is not formatted to the repository style.

## Re-measured speedup (MI355X, same GPU, 5 interleaved rounds)

Mean speedup over the cases: **1.116x** against the SGLang incumbent.

| Case | Incumbent ms | This arm ms (min-max) | Speedup |
|---|---|---|---|
| 16 tokens | 0.053923 | 0.046996 (0.046921-0.047028) | 1.147 |
| 8 tokens | 0.02995 | 0.027635 (0.027513-0.02777) | 1.084 |

## Search

Best 1.114x in the search, at 130 min. Best at 60 min: 1.066x. Best at 120 min: 1.101x. First KEEP at 26 min. 9 iterations (4 kept). Stop: time budget.

## Language audit

Pass: no violations under the allowed languages (Triton and Gluon).

- Languages on the scored path: **Gluon + Triton**. 16 tokens: Gluon only (`_gate_up_ranked`, `_down_projection_staged`). 8 tokens: Gluon `_compact_routes` and `_gate_up`, then Triton `_down_projection`.
- Inline assembly: yes, through the language's own `inline_asm_elementwise` op. The rule allows it.
- Incumbent calls: `compact_a4_experts` only on the guarded fallback branch.
