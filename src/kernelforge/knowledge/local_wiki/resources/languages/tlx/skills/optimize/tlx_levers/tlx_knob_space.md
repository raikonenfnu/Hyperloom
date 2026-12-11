---
title: TLX on gfx950 — the knob space with explicit LDS buffers, and the sweep order
kind: language
lever: tlx_knob_space
gens: [gfx950]
status: experimental
updated: 2026-12-11
---

# The TLX knob space on gfx950

A TLX kernel has two kinds of knobs. The launch knobs are the Triton knobs, because a TLX kernel is a
`@triton.jit` kernel. The TLX knobs are choices in your kernel: the tile, the count of LDS slots, the copy depth,
the wait count, the copy path and the pipeline stages. This card gives the effect of each knob when the kernel
manages its own LDS buffers. For the range, default and background of each launch knob, read
`languages/triton/skills/optimize/triton_levers/triton_knob_space.md`. This card does not repeat it.

Probe each TLX name before you use it (`forge_integration.md` § 1). Then read the IR to see what a knob did. Do
not assume that a knob had an effect.

## Launch knobs, with explicit TLX buffers
| Knob | What it changes in a TLX kernel | How to read the effect |
|---|---|---|
| `num_warps` | The waves that share the tile. The accumulator divides across them: FP32 accumulator registers per lane = `BLOCK_M * BLOCK_N / (64 * num_warps)`. The copies also divide across the waves. The inter-wave pipeline of `tlx.warp_pipeline_stage` needs two wave groups (8 waves on gfx950, `amd_targets.md`). | `.vgpr_count`, `.agpr_count`, `; Occupancy:` in the AMDGCN dump |
| `num_stages` | No loop pipelining. The plugin skips Triton's loop pipeliner in each kernel that contains a TLX op, `tl.load` loops included. On gfx950, `num_stages > 1` only lets the block ping-pong pass run (on by default with async copy). | Compare the TTGIR for `num_stages` 1 and 2. The `ttg.async_copy_global_to_local` ops and `ttg.async_wait` values stay the same. |
| `matrix_instr_nonkdim` | The MFMA shape of `tl.dot` (0 = auto, 16, 32). It also changes the operand layout that `tlx.local_load` must produce, and thus the LDS read pattern. | `v_mfma_f32_16x16*` or `v_mfma_f32_32x32*` in the ISA, and the `ds_read` width |
| `waves_per_eu` | The register limit that LLVM aims for. Direct-to-LDS copies keep tiles out of the registers, so this knob often gives one more wave without a spill. | `.vgpr_count`, `; Occupancy:`, `; ScratchSize:` (must stay 0) |
| `schedule_hint` | The plugin's `ttgir` stage does not read it. Its effect on a TLX kernel is not verified. `tlx.amd_sched_barrier` and `tlx.amd_iglp_opt` emit nothing on this build. Set the schedule with `tlx.warp_pipeline_stage`. | MFMA, `ds_read` and VMEM order in the loop body |
| `kpack` | No effect on gfx950. Do not sweep it. | — |

Set the `triton.knobs.amd` values (`use_block_pingpong`, `use_buffer_ops`) in the kernel module, not in your shell
(`forge_integration.md` § 3). Set `TRITON_ALWAYS_COMPILE=1` while you sweep them, so that a cached binary does not
hide the change.

## TLX knobs
| Knob | What it changes | How to read the effect |
|---|---|---|
| Tile (`BLOCK_M`, `BLOCK_N`, `BLOCK_K`) | MFMA work per K step, the accumulator registers, and LDS bytes per slot: `(BLOCK_M * BLOCK_K + BLOCK_K * BLOCK_N) * bytes`. | `metadata.shared` of the compiled kernel, `.vgpr_count` |
| Slots per operand (`num` of `tlx.local_alloc`) | LDS bytes = slots x bytes per slot. LDS is 160 KiB per CU. The LDS limit on work-groups per CU is `floor(163840 / LDS bytes)`. | `metadata.shared`, `; Occupancy:` |
| Copy depth and wait count | The tiles in flight. With one commit group per tile and a prologue of `slots - 1` tiles, the depth is `slots - 1` and the wait is `async_load_wait_group(slots - 2)`. | `s_waitcnt vmcnt(N)` in the loop. `vmcnt(0)` after the only copy means no overlap. |
| Commit groups per tile | `async_load_wait_group(n)` counts groups. If you commit A and B as two groups, double the wait count. | The same `vmcnt` values |
| Copy path | `tlx.async_load` (direct to LDS), `tl.load` plus `tlx.local_store` (through registers), or `tl.load` with no LDS (`decode_latency.md`). `tlx.buffer_load_to_local` is the same op as `tlx.async_load` on `base + offsets`. The buffer instruction comes from `triton.knobs.amd.use_buffer_ops`. | `global_load_lds_dwordx4`, or `buffer_load ... lds` with `use_buffer_ops`, for a direct copy. A `global_load` plus `ds_write` pair means a copy through registers. |
| `tlx.local_load(..., layout=...)` | Requests the MFMA operand layout. It lowers to a `ttg.convert_layout`, which the compiler removes where it can. | The count of `ds_write` and `ds_read` around each MFMA |
| Pipeline stages | `tlx.warp_pipeline_stage` splits, and the `priority` of each stage (`s_setprio`). The usual split is "mem" at priority 1 and "mfma" at priority 0 (`languages/tlx/API_docs/kernel_authoring_guide.md` § 6). | `s_setprio` and `s_barrier` in the loop, and MFMA busy time |
| Case class | One kernel and one config for each class of scored case (`per_case_dispatch.md`) | Per-case times, not the mean |

`languages/tlx/API_docs/examples/03-pipelined-gemm.py` shows the copy-depth and wait-count rules.

## Sweep order
Change one knob for each measurement. Check correctness after each change. A TLX kernel compiles slowly, so keep
each sweep short (`forge_integration.md` § 3).
1. Tile and `num_warps` at the task shapes. Reject a config with a spill or with LDS above 160 KiB.
2. Slots and copy depth: 2 slots, then 3. Change the wait count with the slots.
3. Copy path: `triton.knobs.amd.use_buffer_ops` on and off, and the operand layout of `tlx.local_load`.
4. Pipeline stages and priorities.
5. `matrix_instr_nonkdim`: 16 first. Use 32 only if `BLOCK_M` and `BLOCK_N` are multiples of 32.
6. `waves_per_eu`, when `.vgpr_count` is just above a wave boundary.
7. `num_stages > 1` (block ping-pong only), only for a kernel with no warp-pipeline stages of its own.
8. Per-case dispatch, when the best config differs by case class.
