# moe_prefill, TLX arm

- Problem: MXFP4 MoE of the 32 local experts for one 32512-token prefill chunk at p90, p50 and p10 routing.
- Arm: KernelForge `--kernel-backend tlx`. Allowed languages on the scored path: TLX and Triton. This arm ran first on the problem's GPU.
- Agent: Codex `gpt-6.2-sol`, reasoning effort high, 3.5 h budget, `--gpu-type mi355x`.
- Kernel: [`kernel.py`](kernel.py) is the arm's best commit, verbatim. It is agent output: it is not formatted to the repository style.

## Re-measured speedup (MI355X, same GPU, 5 interleaved rounds)

Mean speedup over the cases: **1.354x** against the SGLang incumbent.

| Case | Incumbent ms | This arm ms (min-max) | Speedup |
|---|---|---|---|
| p90 routes | 1.6896 | 1.3358 (1.3291-1.3463) | 1.265 |
| p50 routes | 1.115 | 0.82465 (0.81717-0.82569) | 1.352 |
| p10 routes | 0.71077 | 0.49137 (0.48705-0.49341) | 1.446 |

## Search

Best 1.361x in the search, at 182 min. Best at 60 min: 1.091x. Best at 120 min: 1.291x. First KEEP at 40 min. 7 iterations (4 kept). Stop: time budget.

## Language audit

Pass: no violations under the allowed languages (TLX and Triton).

- Languages on the scored path: **TLX + Triton**. TLX: `_gemm` (the expert GEMMs). Triton: `_route_count`, `_route_prefix`, `_route_scatter`, `_gather_activations`, `_finalize`.
- Inline assembly: yes, through the language's own `inline_asm_elementwise` op. The rule allows it.
- Incumbent calls: `mxfp4_moe.prepare_a4w4_weights`, `mxfp4_moe.run_a4w4` only on the guarded fallback branch.
