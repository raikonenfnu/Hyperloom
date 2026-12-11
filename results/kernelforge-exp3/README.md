# KernelForge experiment 3 results: Triton+Gluon vs TLX on five Muse Spark kernels (MI355X)

This directory holds the results of KernelForge experiment 3. Experiment 3 repeats experiment 2 ([#5](https://github.com/raikonenfnu/Hyperloom/issues/5)) on MI355X with the round-3 TLX gap work.

Related issues:

- [#1](https://github.com/raikonenfnu/Hyperloom/issues/1) (KernelForge, FlyDSL and Gluon integration, TLX gaps)
- [#2](https://github.com/raikonenfnu/Hyperloom/issues/2) (problem pipeline proposal)
- [#3](https://github.com/raikonenfnu/Hyperloom/issues/3) (experiment 1)
- [#4](https://github.com/raikonenfnu/Hyperloom/issues/4) (attention decode analysis)
- [#5](https://github.com/raikonenfnu/Hyperloom/issues/5) (experiment 2)
- [#6](https://github.com/raikonenfnu/Hyperloom/issues/6) (results so far and next steps)
- [#7](https://github.com/raikonenfnu/Hyperloom/issues/7) (experiment 3, this report)

**Result:** TLX is ahead on all five problems, but the margins are small. They are: attention decode +5.3 %, attention prefill +3.5 %, GEMM +2.1 %, MoE prefill +2.0 % and MoE decode +0.1 %. MoE decode is a tie. On GEMM the min to max ranges of the two arms overlap, so that margin is within noise. Every winner passes the language audit. Experiment 2 ran on MI350X, so do not mix its numbers with this table.

## Setup

- Problems: the five kernels and drivers of experiment 2 ([#5](https://github.com/raikonenfnu/Hyperloom/issues/5)), unchanged. They are extracted from SGLang serving `amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4` with the InferenceX `tp8_c32` recipe (TP8, EP8, ISL 50k, OSL 500, concurrency 32). Each problem calls the SGLang incumbent exactly as serving calls it, at the profiled shapes. The drivers read real weights of layers 0, 1, 2 and 5 at the pinned checkpoint revision `c7bc74fd`. Every shard matched the revision's SHA-256.
- Backend-neutral `program.md` and enforced languages, as in experiment 2: the `triton` backend (the Triton+Gluon arm) may use Triton and Gluon kernels, and not TLX. The `tlx` backend may use TLX and Triton. Incumbent kernels are allowed only as a guarded fallback.
- KernelForge: public commit [`906f0a650`](https://github.com/raikonenfnu/Hyperloom/commit/906f0a650) of `feat/kernelforge-tlx-gaps`. That is the round-3 head [`a88c4ecf8`](https://github.com/raikonenfnu/Hyperloom/commit/a88c4ecf8) plus one commit that lets the Codex backend use a Codex login when no API gateway is set. The measured tree is byte-identical to `906f0a650`. The Codex-login commit changes no kernel or prompt logic.
- Agent: Codex `gpt-6.2-sol`, reasoning effort high, `--agent-fallback-provider none`, `--gpu-type mi355x`, and a fresh empty knowledge base per run. The agent ran with `--agent-sandbox-mode bypass` inside an unprivileged throwaway container: own uid, all capabilities dropped, no Docker socket, no host home and minimal mounts.
- Hardware: one cluster node with eight AMD Instinct MI355X GPUs. We held the node exclusively for the whole experiment. No other user had a process on the node. One physical GPU per problem. Each problem's two arms ran one after the other on that GPU, 3.5 h each, with alternating order. TLX ran first on attention decode, GEMM and MoE prefill. Triton+Gluon ran first on attention prefill and MoE decode. The final re-measurement ran on the same GPU.
- Stop rule: KernelForge's own time budget. KernelForge admits no new round when less than its 30 min finalize reserve is left, so each arm searched for about 3.0 h. Every arm stopped this way (`budget_exhausted`). The watchdog stopped an arm only on 3 agent errors in a row or 10 rate-limit errors. It never fired. There is no plateau stop.

## Results: same-GPU interleaved re-measurement

Three kernels ran interleaved (I, T, X, ...) for 5 rounds on the problem's GPU. I is the incumbent, T is the Triton+Gluon best and X is the TLX best. They ran in the run container with `driver.py --bench-mode`. Each value is the median per call in ms, with the min to max range.

| Problem | Case | Incumbent ms | Triton+Gluon ms | TLX ms | T speedup | X speedup |
|---|---|---|---|---|---|---|
| moe_prefill | p90 routes | 1.6896 (1.6832-1.6967) | 1.3939 (1.3873-1.4004) | 1.3358 (1.3291-1.3463) | 1.212 | 1.265 |
| | p50 routes | 1.1150 (1.1147-1.1227) | 0.8482 (0.8407-0.8501) | 0.8247 (0.8172-0.8257) | 1.315 | 1.352 |
| | p10 routes | 0.7108 (0.7080-0.7135) | 0.4886 (0.4848-0.4956) | 0.4914 (0.4871-0.4934) | 1.455 | 1.446 |
| moe_decode | 8 tokens | 0.02995 (0.02978-0.03014) | 0.02764 (0.02751-0.02777) | 0.02758 (0.02728-0.02760) | 1.084 | 1.086 |
| | 16 tokens | 0.05392 (0.05389-0.05408) | 0.04700 (0.04692-0.04703) | 0.04698 (0.04681-0.04704) | 1.147 | 1.148 |
| attn_prefill_fp8 | full layer | 2.5728 (2.5554-2.6847) | 2.5247 (2.5059-2.5327) | 2.4024 (2.3903-2.4151) | 1.019 | 1.071 |
| | sliding window | 0.3914 (0.3825-0.3929) | 0.2774 (0.2762-0.2797) | 0.2714 (0.2706-0.2776) | 1.411 | 1.442 |
| attn_decode_fp8 | full, bs 1 | 0.02247 (0.02237-0.02258) | 0.01197 (0.01195-0.01200) | 0.01067 (0.01059-0.01071) | 1.878 | 2.107 |
| | full, bs 2 | 0.02369 (0.02355-0.02392) | 0.01489 (0.01483-0.01504) | 0.01414 (0.01407-0.01426) | 1.591 | 1.675 |
| | window, bs 1 | 0.00874 (0.00871-0.00875) | 0.00545 (0.00542-0.00546) | 0.00534 (0.00531-0.00536) | 1.603 | 1.639 |
| | window, bs 2 | 0.00905 (0.00904-0.00910) | 0.00591 (0.00590-0.00591) | 0.00590 (0.00588-0.00591) | 1.532 | 1.534 |
| gemm_heaviest | 2032 x 18432 x 8192 FP8 | 0.3828 (0.3817-0.3914) | 0.2610 (0.2550-0.2621) | 0.2556 (0.2456-0.2615) | 1.467 | 1.498 |

Mean speedup over the cases of each problem:

| Problem | Triton+Gluon | TLX | Ahead |
|---|---|---|---|
| moe_prefill | 1.327 | 1.354 | TLX, +2.0 % |
| moe_decode | 1.116 | 1.117 | tie (+0.1 %, ranges overlap) |
| attn_prefill_fp8 | 1.215 | 1.257 | TLX, +3.5 % |
| attn_decode_fp8 | 1.651 | 1.739 | TLX, +5.3 % |
| gemm_heaviest | 1.467 | 1.498 | TLX, +2.1 % (ranges overlap) |

## Winning kernels

Each directory has the arm's best kernel (verbatim agent output) and a README with the per-case times, the search numbers, and the audit result.

| Problem | Triton+Gluon arm | TLX arm |
|---|---|---|
| moe_prefill | [`moe_prefill/triton`](moe_prefill/triton/) | [`moe_prefill/tlx`](moe_prefill/tlx/) |
| moe_decode | [`moe_decode/triton`](moe_decode/triton/) | [`moe_decode/tlx`](moe_decode/tlx/) |
| attn_prefill_fp8 | [`attn_prefill_fp8/triton`](attn_prefill_fp8/triton/) | [`attn_prefill_fp8/tlx`](attn_prefill_fp8/tlx/) |
| attn_decode_fp8 | [`attn_decode_fp8/triton`](attn_decode_fp8/triton/) | [`attn_decode_fp8/tlx`](attn_decode_fp8/tlx/) |
| gemm_heaviest | [`gemm_heaviest/triton`](gemm_heaviest/triton/) | [`gemm_heaviest/tlx`](gemm_heaviest/tlx/) |

The problem files (`program.md`, `driver.py` and the incumbent `kernel.py`) of experiments 2 and 3 are not in this directory.

## Per-arm search results

KernelForge mean-case speedup against the run's verified incumbent. Times are minutes from the beginning of the session. Tokens are Codex input (of which cache reads) and output.

| Problem | Arm (order) | Best | At 60 min | At 120 min | First KEEP | Best at | Iterations (kept) | Input tokens (cached) | Output tokens | Stop |
|---|---|---|---|---|---|---|---|---|---|---|
| moe_prefill | TLX (1st) | 1.361 | 1.091 | 1.291 | 39.8 | 182.5 | 7 (4) | 3.68M (2.96M) | 31.7k | time budget |
| moe_prefill | Triton+Gluon (2nd) | 1.322 | 1.104 | 1.214 | 33.4 | 201.2 | 6 (6) | 3.57M (2.33M) | 32.0k | time budget |
| moe_decode | Triton+Gluon (1st) | 1.114 | 1.066 | 1.101 | 26.4 | 129.8 | 9 (4) | 3.82M (2.17M) | 35.3k | time budget |
| moe_decode | TLX (2nd) | 1.112 | 1.050 | 1.080 | 31.8 | 198.4 | 8 (6) | 4.10M (2.58M) | 34.2k | time budget |
| attn_prefill_fp8 | Triton+Gluon (1st) | 1.218 | 1.126 | 1.218 | 41.0 | 112.6 | 7 (3) | 3.55M (2.59M) | 29.3k | time budget |
| attn_prefill_fp8 | TLX (2nd) | 1.248 | 1.154 | 1.220 | 33.2 | 171.6 | 7 (5) | 3.91M (2.82M) | 28.6k | time budget |
| attn_decode_fp8 | TLX (1st) | 1.745 | 1.626 | 1.714 | 43.1 | 123.8 | 10 (4) | 3.96M (2.33M) | 46.5k | time budget |
| attn_decode_fp8 | Triton+Gluon (2nd) | 1.667 | 1.456 | 1.560 | 50.7 | 192.1 | 6 (6) | 3.16M (1.82M) | 37.9k | time budget |
| gemm_heaviest | TLX (1st) | 1.536 | 1.423 | 1.536 | 22.7 | 68.2 | 13 (2) | 5.63M (3.18M) | 49.5k | time budget |
| gemm_heaviest | Triton+Gluon (2nd) | 1.423 | 1.227 | 1.300 | 21.3 | 180.8 | 6 (4) | 3.66M (2.80M) | 28.0k | time budget |

Observations:

- The search results and the re-measurement agree on the winner for 4 of 5 problems. On moe_decode the search puts Triton+Gluon ahead by 0.2 % and the re-measurement puts TLX ahead by 0.1 %. Both differences are within noise.
- TLX was ahead at 60 min on 3 of 5 problems and at 120 min on 4 of 5 problems.
- On gemm_heaviest, TLX reached 1.536 at 68 min and then made no further gain for the rest of the run (13 iterations in total). Triton+Gluon kept improving until 181 min. The TLX arm also spent the most tokens. This is the same pattern as in experiment 2.
- Several arms were still improving near the end of the budget, so longer budgets can change the margins.

## Language audit

Transitive audit of each winner's scored path: the audit follows the kernels that the public entry launches, including JIT helpers. Every audit passes under the arm's allowed languages.

The audit labels a `@triton.jit` kernel that uses TLX operations as TLX.

| Problem | Arm | Languages on the scored path | Kernels on the scored path |
|---|---|---|---|
| moe_prefill | Triton+Gluon | Gluon + Triton | Gluon: `_moe_gemm` (both expert GEMMs), `_gather_a`, `_route_histogram`, `_route_scatter`. Triton: `_route_prefix`, `_route_tiles`, `_finalize`. |
| moe_prefill | TLX | TLX + Triton | TLX: `_gemm` (the expert GEMMs). Triton: `_route_count`, `_route_prefix`, `_route_scatter`, `_gather_activations`, `_finalize`. |
| moe_decode | Triton+Gluon | Gluon + Triton | 16 tokens: Gluon only (`_gate_up_ranked`, `_down_projection_staged`). 8 tokens: Gluon `_compact_routes` and `_gate_up`, then Triton `_down_projection`. |
| moe_decode | TLX | TLX | TLX: `_project` (two launches). |
| attn_prefill_fp8 | Triton+Gluon | Gluon | Gluon: `_muse_dense_extend` (97-99.7 % of kernel time) and `_pack_kv`. |
| attn_prefill_fp8 | TLX | TLX | TLX: `_extend_packed` and `_pack_kv`. |
| attn_decode_fp8 | Triton+Gluon | Gluon + Triton | Full-layer cases: Gluon `_full_staged_partials`, then Triton `_verify_merge`. Window cases: Triton only (`_verify_partials`, `_verify_merge`). |
| attn_decode_fp8 | TLX | TLX + Triton | TLX: `_verify_partials`. Triton: `_merge_verify`. |
| gemm_heaviest | Triton+Gluon | Gluon | Gluon: `_reuse_gemm`, for 16-byte-aligned inputs (the scored case). The Triton `_fp8_gemm` runs only for unaligned inputs. |
| gemm_heaviest | TLX | TLX | TLX: `_qkv_projection` (100 % of kernel time). |

- Each winner keeps the incumbent call (`run_a4w4`, `compact_a4_experts`, the FlyDSL and split-KV verify kernels, or `gemm_a8w8_CK`) only on the fallback branch. The guards test the shape, dtype, layout and the gfx950 target, or test for the prepared weights. The scored cases launch the new kernels. The KernelForge KEEP-time rule, which traces the scored path at run time, rejected no candidate.
- Five winners use the language's own `inline_asm_elementwise` op for single AMDGPU instructions: FP4 packing (`v_cvt_scalef32_pk_fp4_f32`), bit counts (`v_bcnt`, `v_mbcnt`, `v_ffbl`) and `v_exp`/`v_rcp`. This is in the Triton+Gluon winners of attn_prefill_fp8, moe_decode and moe_prefill, and in the TLX winners of moe_decode and moe_prefill. No incumbent kernel has it. The rule allows it, as in experiment 2.

## Comparison with experiment 2 ([#5](https://github.com/raikonenfnu/Hyperloom/issues/5))

Experiment 2 ran on MI350X. Experiment 3 ran on MI355X. The incumbent times are different. For example, the GEMM incumbent is 0.450 ms on MI350X and 0.383 ms on MI355X. Compare only the direction and size of the margins, not the times.

| Problem | Experiment 2, MI350X (T / X, ahead) | Experiment 3, MI355X (T / X, ahead) |
|---|---|---|
| moe_prefill | 1.326 / 1.310, Triton+Gluon +1.2 % | 1.327 / 1.354, TLX +2.0 % |
| moe_decode | 1.089 / 1.118, TLX +2.7 % | 1.116 / 1.117, tie |
| attn_prefill_fp8 | 1.215 / 1.240, TLX +2.1 % | 1.215 / 1.257, TLX +3.5 % |
| attn_decode_fp8 | 1.683 / 1.757, TLX +4.4 % | 1.651 / 1.739, TLX +5.3 % |
| gemm_heaviest | 1.538 / 1.451, Triton+Gluon +6.0 % | 1.467 / 1.498, TLX +2.1 % |

- The largest change is gemm_heaviest: from Triton+Gluon +6.0 % to TLX +2.1 %. Round 3 added the FP8 GEMM lever table and a port recipe to the TLX backend. Two other changes happened at the same time: the GPU SKU and the run-to-run variance of a single run per arm. This experiment cannot separate these three causes.
- In both experiments all margins are below 7 %, and every winner passes the audit.
- Both experiments use the same KernelForge time-budget rule and the same watchdog rule. Neither has a plateau stop.

## What changed for TLX in round 3

All round-3 changes add TLX knowledge or TLX prompt steps. They do not change the Triton+Gluon backend, the harness or the stop rule.

- Decode guidance: a decode-latency card (direct loads, real overlap, occupancy) and a TLX prompt step that points to it.
- FP8 GEMM: a lever table for the row-wise FP8 GEMM beyond the TLX reference, and a port-recipe prompt step.
- Per-case dispatch: a card on one kernel configuration per scored case, and a prompt line.
- Profiling and debug cards for TLX kernels.
- A record that XCD program order alone does not make the TLX FP8 GEMM faster.

## Method notes and incidents

- The node setup and a smoke run found five problems before the first measured run. Each one failed closed, and no result comes from them. The five problems were: a bind-mount directory that docker made as root, root-only aiter cache files in the image, and a missing Codex helper program. The other two were the `forge-loop` minimum of 1 h and a venv without the Hyperloom `[llm,forge]` extras. The official Codex 0.176.0 release package, with a verified checksum, supplied the helper program. The smoke run stopped before the first experiment-3 arm.
- We held the node exclusively. The five problems ran on five GPUs at the same time. No other user process was on the node.
- The re-measurement used 5 rounds. Where the min to max ranges of two arms overlap (moe_decode, gemm_heaviest, moe_prefill p10 routes, attention decode window bs 2), the difference is within noise.
- Each arm ran once. The run-to-run variance of one arm is not measured.

## Limits

- Each arm ran once. The run-to-run variance is not measured, so margins below about 3 % are not conclusive.
- The comparison with experiment 2 mixes three changes: the GPU SKU (MI350X to MI355X), the round-3 TLX knowledge, and run-to-run variance.
- Each arm searched for about 3.0 h of its 3.5 h budget, because KernelForge keeps a 30 min finalize reserve. This is the same for both arms and for experiment 2.
- The re-measurement used 5 rounds. Where the min to max ranges overlap, the difference is within noise.
- The language audit is static and follows the public entry. The KernelForge KEEP-time rule traces the scored path at run time for the scored cases only.

## Next steps

1. Run each arm 3 times on one SKU to measure the run-to-run variance. Without it, margins below about 3 % are not conclusive.
2. Run the round-3 head on MI350X with the experiment-2 setup. This separates the effect of the round-3 TLX knowledge from the effect of the SKU, mainly for gemm_heaviest.
3. Look at why the TLX GEMM search stops improving early in both experiments, while Triton+Gluon keeps improving.
4. Propose the Codex-login commit upstream, after review.
