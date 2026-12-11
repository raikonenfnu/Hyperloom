# moe_decode, TLX arm

- Problem: Routed MXFP4 (A4W4) expert projections of the 32 local experts for 8 and 16 tokens.
- Arm: KernelForge `--kernel-backend tlx`. Allowed languages on the scored path: TLX and Triton. This arm ran second on the problem's GPU.
- Agent: Codex `gpt-6.2-sol`, reasoning effort high, 3.5 h budget, `--gpu-type mi355x`.
- Kernel: [`kernel.py`](kernel.py) is the arm's best commit, verbatim. It is agent output: it is not formatted to the repository style.

## Re-measured speedup (MI355X, same GPU, 5 interleaved rounds)

Mean speedup over the cases: **1.117x** against the SGLang incumbent.

| Case | Incumbent ms | This arm ms (min-max) | Speedup |
|---|---|---|---|
| 16 tokens | 0.053923 | 0.046983 (0.046811-0.047036) | 1.148 |
| 8 tokens | 0.02995 | 0.027575 (0.027275-0.027595) | 1.086 |

## Search

Best 1.112x in the search, at 198 min. Best at 60 min: 1.050x. Best at 120 min: 1.080x. First KEEP at 32 min. 8 iterations (6 kept). Stop: time budget.

## Language audit

Pass: no violations under the allowed languages (TLX and Triton).

- Languages on the scored path: **TLX**. TLX: `_project` (two launches).
- Inline assembly: yes, through the language's own `inline_asm_elementwise` op. The rule allows it.
- Incumbent calls: `compact_a4_experts` only on the guarded fallback branch.
