# attn_prefill_fp8, TLX arm

- Problem: FP8 paged extend (prefill) attention: full layer and sliding window.
- Arm: KernelForge `--kernel-backend tlx`. Allowed languages on the scored path: TLX and Triton. This arm ran second on the problem's GPU.
- Agent: Codex `gpt-6.2-sol`, reasoning effort high, 3.5 h budget, `--gpu-type mi355x`.
- Kernel: [`kernel.py`](kernel.py) is the arm's best commit, verbatim. It is agent output: it is not formatted to the repository style.

## Re-measured speedup (MI355X, same GPU, 5 interleaved rounds)

Mean speedup over the cases: **1.257x** against the SGLang incumbent.

| Case | Incumbent ms | This arm ms (min-max) | Speedup |
|---|---|---|---|
| full layer | 2.5728 | 2.4024 (2.3903-2.4151) | 1.071 |
| sliding window | 0.39141 | 0.27136 (0.27056-0.2776) | 1.442 |

## Search

Best 1.248x in the search, at 172 min. Best at 60 min: 1.154x. Best at 120 min: 1.220x. First KEEP at 33 min. 7 iterations (5 kept). Stop: time budget.

## Language audit

Pass: no violations under the allowed languages (TLX and Triton).

- Languages on the scored path: **TLX**. TLX: `_extend_packed` and `_pack_kv`.
- Inline assembly: no.
- Incumbent calls: none.
