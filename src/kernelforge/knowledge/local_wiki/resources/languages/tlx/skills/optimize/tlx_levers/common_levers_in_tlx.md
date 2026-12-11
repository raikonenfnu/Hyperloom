---
title: The shared optimization levers in TLX — the TLX construct for each lever on gfx950
kind: skill
gens: [gfx950]
status: experimental
updated: 2026-12-11
---

# The shared levers in TLX

The levers in `common_methodology/optimization/` are language-neutral. Each section below gives only the TLX
construct for one lever on gfx950. Read the shared card first for the mechanism, the gfx950 constants and the
checks. The launch knobs are in `tlx_knob_space.md`. Probe each TLX name before you use it
(`forge_integration.md` § 1).

## LDS banks, padding and swizzle
Shared card: `common_methodology/optimization/lever_lds_banks.md`.
- For a buffer that feeds `tl.dot`, the compiler selects the operand layout. Check its result first: `ds_read_b128`
  (or `ds_read_b64`) in the loop, and the LDS bank-conflict counter.
- To set the layout yourself, give `tlx.local_alloc` a `tlx.padded_shared_layout_encoding` or a
  `tlx.shared_linear_layout_encoding`. The plugin ignores other `layout` values, `swizzled_shared_layout_encoding`
  and `swizzled_layout` included. `tlx.local_reinterpret(view, dtype, layout=...)` gives a view with its own
  shared layout. The call forms are in `languages/tlx/API_docs/language_api.md` § Layouts.
- To swizzle without a layout argument, put the XOR on the global offsets: each copy then writes the tile into a
  linear buffer in a swizzled order. The reader must use the same XOR. `languages/tlx/operators/gemm_fp8_rowwise/tlx.md`
  has one row phase that worked.
- Keep each row 16-byte aligned after a pad, or `ds_read_b128` changes to narrower reads.

## Prefetch and software pipelining
Shared card: `common_methodology/optimization/lever_prefetch.md`.
- Direct-to-LDS copy: `tlx.async_load(ptrs, tlx.local_view(bufs, slot))`, or `tlx.buffer_load_to_local`, which is
  the same op on `base + offsets`. Registers do not hold the data.
- Ring: `tlx.local_alloc(shape, dtype, NUM_BUFFERS)`, slot `k % NUM_BUFFERS`.
- Prologue: copy `NUM_BUFFERS - 1` tiles, one `tlx.async_load_commit_group` per tile.
- Steady state: `tlx.async_load_wait_group(NUM_BUFFERS - 2)`, `tlx.local_load` tile `k`, copy tile
  `k + NUM_BUFFERS - 1` into the slot of tile `k - 1`, commit, then `tl.dot`.
- Drain: `tlx.async_load_wait_group(0)`, then the last `NUM_BUFFERS - 1` tiles with no copy.
- `languages/tlx/API_docs/examples/03-pipelined-gemm.py` has the full pattern.
- The `num_stages` sweep of the shared card does not add slots to this ring. Sweep `NUM_BUFFERS` and the wait
  count.
- One slot followed by `async_load_wait_group(0)` gives no overlap (`decode_latency.md`).

## Loop form
Shared card: `common_methodology/optimization/lever_loop_form.md`.
- The plugin skips the stream pipeliner in each kernel that contains a TLX op. Your own ring sets the overlap.
- But the wait count is a compile-time constant. Each iteration must commit the same number of groups. A loop that
  commits a different number of groups on some iterations needs a different wait in those iterations.

## Occupancy and registers
Shared card: `common_methodology/optimization/lever_occupancy.md`.
- A direct-to-LDS copy keeps the tile out of the registers. `tl.load` plus `tlx.local_store` holds the tile in
  registers first. Prefer the direct copy when the registers limit the waves.
- Each slot adds LDS, not registers. LDS is 160 KiB per CU, so the registers limit the waves first in most kernels.
- `waves_per_eu` applies to TLX kernels. See `tlx_knob_space.md`.

## MFMA scheduling
Shared card: `common_methodology/optimization/lever_mfma_sched.md`.
- Use `tl.dot` on `tlx.local_load` results. `matrix_instr_nonkdim` selects 16x16 or 32x32. Load straight into the
  operand layout with `tlx.local_load(view, layout=...)` and `tlx.amd_mfma_layout` or `tlx.dot_operand_layout`.
- To use more than one accumulator, split the tile and call `tl.dot` on each part.
- 8-wave ping-pong: `tlx.warp_pipeline_stage` with a "mem" stage (priority 1) and an "mfma" stage (priority 0).
  Put the waits between the stages, not in a stage (`languages/tlx/API_docs/kernel_authoring_guide.md` § 6).
- `tlx.amd_sched_barrier` and `tlx.amd_iglp_opt` exist on this build but emit nothing.
  `tlx.amd_sched_group_barrier` does not exist.
- With no pipeline stages, put the copy for tile `k + NUM_BUFFERS - 1` before the `tl.dot` of tile `k` in the
  source. The copy is then in flight while the MFMAs run.

## Coalescing
Shared card: `common_methodology/optimization/lever_coalescing.md`.
- A direct-to-LDS copy moves up to 16 bytes per lane when the source is contiguous along the last dimension of the
  tile and the address is 16-byte aligned. Make the inner dimension of the pointer tensor the contiguous one in
  global memory.
- Check for `global_load_lds_dwordx4` or `buffer_load ... lds`. A narrower form means that the compiler could not
  prove the contiguity or the alignment.

## XCD locality and grid
Shared cards: `common_methodology/optimization/lever_xcd_locality.md`,
`common_methodology/optimization/lever_grid_sizing.md`.
- No TLX construct. Remap `tl.program_id(0)` before the tile math, as in Triton.
- On one FP8 GEMM port, the XCD remap alone gave no gain (`languages/tlx/operators/gemm_fp8_rowwise/tlx.md`).
  Try it last.

## Numerics
Shared card: `common_methodology/optimization/lever_numerics.md`.
- gfx950 uses OCP E4M3, which is `tl.float8e4nv`.
- `tlx.local_alloc` accepts FP8 dtypes on this build, but that form is not verified on a GPU. The verified form:
  allocate `tl.uint8`, copy the bytes, and bitcast after `tlx.local_load`: `.to(tl.float8e4nv, bitcast=True)`. See
  `languages/tlx/API_docs/examples/04-fp8-mma.py`.
- Accumulate in FP32. Convert to the output dtype only at the store.
