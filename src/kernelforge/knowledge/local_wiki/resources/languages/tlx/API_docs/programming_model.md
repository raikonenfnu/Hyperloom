---
title: TLX programming model on AMD — LDS buffers, async copies, wait groups, warp-pipeline stages
kind: api_reference
gens: [gfx950, gfx1250]
updated: 2026-12-11
sources:
  - https://github.com/triton-lang/triton-ext/tree/e02b02f56c2ae2d31fe59f73a133a131800e616b/extensions/utlx
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/language/tlx
  - https://github.com/facebookexperimental/triton/blob/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/tutorials/amd_gemm_warp_pipeline.py
---

# TLX programming model on AMD

Source of truth: the uTLX plugin from triton-lang/triton-ext commit e02b02f56c2a on Triton release/3.9.x commit b7ddcf86c095, as installed in the run image. The full call forms are in `language_api.md`.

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
- `tlx.local_load(view, token=None, layout=None, relaxed=False)` reads LDS into registers. `layout` asks for
  an MFMA operand or scale layout. It lowers to a `ttg.convert_layout`, which the compiler removes where it
  can. `relaxed` has no effect on this build.
- `tlx.local_store(view, tensor)` writes registers to LDS.
- `tlx.local_reinterpret(view, dtype, shape)` gives a new view of the same bytes, for example to read four
  scale bytes as one 32-bit word.

## Async copies from global memory to LDS
- `tok = tlx.async_load(ptrs, view, mask=..., other=...)` issues a copy into `view`. Registers do not hold
  the data.
- `tlx.buffer_load_to_local(view, base_ptr, offsets, mask=...)` is `async_load` on `base_ptr + offsets`.
  It becomes a buffer instruction only when `knobs.amd.use_buffer_ops` is on.
- `tlx.async_load_commit_group([tok, ...])` closes one commit group.
- `tlx.async_load_wait_group(n)` waits until `n` or fewer commit groups are still in flight. `n` counts
  groups, not bytes and not tokens.

Rule: before a wave reads a buffer, it must wait for the group that filled that buffer. Count the groups
that each iteration commits. If an iteration commits A and B as two groups and you keep `NUM_BUFFERS`
tiles in flight, the wait after the prologue is `(NUM_BUFFERS - 2) * 2` in the gfx950 GEMM tutorial.

## Pipelines
`with tlx.warp_pipeline_stage(label, priority=p):` marks one stage of a loop body. The signature is
`warp_pipeline_stage(label=None, *, priority=None)`. There is no `scope` argument: `scope=...` raises
`TypeError`.
- The compiler splits the loop at stage borders and adds conditional barriers. One wave group runs one
  stage ahead of the other. Example: stage "mfma" (priority 0) and stage "mem" (priority 1). The memory
  stage of one group then overlaps the MFMAs of the other group.
- `priority` (0 to 3) sets `s_setprio` for the stage.
- Do not put a barrier or a wait inside a stage. Put `async_load_wait_group` between stages, at the end
  of the iteration.
- Keep the pipelined loop a real loop. If the compiler folds a single-trip loop, it can assign the stages
  to the wrong loop.

## Scheduling controls
- `tlx.amd_sched_barrier(mask)` and `tlx.amd_iglp_opt(variant)` exist but emit nothing on this build. They
  do not change the schedule. Use `warp_pipeline_stage` stages and priorities to set the order.
- `tlx.amd_sched_group_barrier` does not exist on this build.

## Other AMD names
`tlx.buffer_load`, `tlx.buffer_store` and `tlx.buffer_atomic_add` (memory ops on `ptr + offsets`),
`tlx.amd_mfma_layout`, `tlx.dot_operand_layout` and `tlx.require_layout` (layouts for `local_load` and
`tl.dot` operands), and `tlx.extract_slice`. `tlx.amd_scaled_upcast_fp4` and `tlx.amd_concat` do not exist on
this build: use `tl.dot_scaled` and Triton tensor ops. Probe each name before you use it.
