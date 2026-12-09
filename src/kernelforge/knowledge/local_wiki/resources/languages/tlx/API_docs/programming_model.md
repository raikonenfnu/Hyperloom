---
title: TLX programming model on AMD — LDS buffers, async copies, wait groups, warp-pipeline stages
kind: api_reference
gens: [gfx950, gfx1250]
updated: 2026-12-09
sources:
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/language/tlx
  - https://github.com/facebookexperimental/triton/blob/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/tutorials/amd_gemm_warp_pipeline.py
---

# TLX programming model on AMD

## Kernel and import
```python
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

@triton.jit
def kernel(...):
    ...  # tl.* and tlx.* calls in one body
```
A TLX kernel launches like a Triton kernel: `kernel[grid](..., num_warps=..., num_stages=...)`. `tl.dot`,
`tl.dot_scaled`, `tl.load` and `tl.store` work as in Triton. `@triton.autotune` works.

## LDS buffers
- `tlx.local_alloc(shape, dtype, num)` allocates `num` LDS buffers of `shape`. Use `tlx.dtype_of(ptr)` for
  the element type.
- `tlx.local_view(buffers, i)` selects buffer `i`. `i` can be a runtime value, for example `k % NUM_BUFFERS`.
- `tlx.local_load(view, layout=None, relaxed=False)` reads LDS into registers. `layout` loads straight into
  an MFMA operand or scale layout and removes a `convert_layout` through LDS.
- `tlx.local_store(view, tensor)` writes registers to LDS.
- `tlx.local_reinterpret(view, dtype, shape)` gives a new view of the same bytes, for example to read four
  scale bytes as one 32-bit word.

## Async copies from global memory to LDS
- `tok = tlx.async_load(ptrs, view, mask=..., other=...)` issues a copy into `view`. Registers do not hold
  the data.
- `tlx.buffer_load_to_local(view, base_ptr, offsets, mask=...)` does the same copy with a buffer
  descriptor: a scalar base plus 32-bit offsets. The descriptor does the bounds check.
- `tlx.async_load_commit_group([tok, ...])` closes one commit group.
- `tlx.async_load_wait_group(n)` waits until `n` or fewer commit groups are still in flight. `n` counts
  groups, not bytes and not tokens.

Rule: before a wave reads a buffer, it must wait for the group that filled that buffer. Count the groups
that each iteration commits. If an iteration commits A and B as two groups and you keep `NUM_BUFFERS`
tiles in flight, the wait after the prologue is `(NUM_BUFFERS - 2) * 2` in the gfx950 GEMM tutorial.

## Pipelines
`with tlx.warp_pipeline_stage(label, priority=p):` marks one stage of a loop body.
- Default `scope="inter_wave"`: the compiler splits the loop at stage borders and adds conditional
  barriers. One wave group runs one stage ahead of the other. Example: stage "mfma" (priority 0) and stage
  "mem" (priority 1). The memory stage of one group then overlaps the MFMAs of the other group.
- `priority` (0 to 3) sets `s_setprio` for the stage.
- `scope="intra_wave"` schedules memory and MFMA work inside one wave. Probe for it. Older builds do not
  have it.
- Do not put a barrier or a wait inside a stage. Put `async_load_wait_group` between stages, at the end
  of the iteration.
- Keep the pipelined loop a real loop. If the compiler folds a single-trip loop, it can assign the stages
  to the wrong loop.

## Scheduling controls
- `tlx.amd_sched_barrier(mask)` stops the compiler from moving instructions across this point.
  `mask=0` blocks all movement.
- `tlx.amd_sched_group_barrier(mask, size, sync_id)` requests an instruction group pattern, for example
  alternating MFMA and LDS reads.
- `tlx.amd_iglp_opt(variant)` selects a built-in interleave pattern.

## Other AMD names
`tlx.buffer_load`, `tlx.buffer_store` and `tlx.buffer_atomic_add` (buffer-descriptor memory ops),
`tlx.amd_scaled_upcast_fp4` (FP4 to BF16 or FP16 with an E8M0 scale), `tlx.amd_mfma_layout` and
`tlx.dot_operand_layout` (layouts for `local_load`), `tlx.extract_slice` and `tlx.amd_concat`.
Probe each name before you use it.
