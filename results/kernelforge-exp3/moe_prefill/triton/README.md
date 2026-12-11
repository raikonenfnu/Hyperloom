# moe_prefill, Triton+Gluon arm

- Problem: MXFP4 MoE of the 32 local experts for one 32512-token prefill chunk at p90, p50 and p10 routing.
- Arm: KernelForge `--kernel-backend triton`. Allowed languages on the scored path: Triton and Gluon (not TLX). This arm ran second on the problem's GPU.
- Agent: Codex `gpt-6.2-sol`, reasoning effort high, 3.5 h budget, `--gpu-type mi355x`.
- Kernel: [`kernel.py`](kernel.py) is the arm's best commit, verbatim. It is agent output: it is not formatted to the repository style.

## Re-measured speedup (MI355X, same GPU, 5 interleaved rounds)

Mean speedup over the cases: **1.327x** against the SGLang incumbent.

| Case | Incumbent ms | This arm ms (min-max) | Speedup |
|---|---|---|---|
| p90 routes | 1.6896 | 1.3939 (1.3873-1.4004) | 1.212 |
| p50 routes | 1.115 | 0.84821 (0.84073-0.85013) | 1.315 |
| p10 routes | 0.71077 | 0.48857 (0.48477-0.49557) | 1.455 |

## Search

Best 1.322x in the search, at 201 min. Best at 60 min: 1.104x. Best at 120 min: 1.214x. First KEEP at 33 min. 6 iterations (6 kept). Stop: time budget.

## Language audit

Pass: no violations under the allowed languages (Triton and Gluon).

- Languages on the scored path: **Gluon + Triton**. Gluon: `_moe_gemm` (both expert GEMMs), `_gather_a`, `_route_histogram`, `_route_scatter`. Triton: `_route_prefix`, `_route_tiles`, `_finalize`.
- Inline assembly: yes, through the language's own `inline_asm_elementwise` op. The rule allows it.
- Incumbent calls: `mxfp4_moe.run_a4w4` only on the guarded fallback branch.
