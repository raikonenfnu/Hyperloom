---
title: TLX kernel authoring guide for gfx950 — skeleton, LDS ring, async-copy wait rule, buffer loads, warp-pipeline stages, MFMA, layouts, LDS budget, mistakes
kind: api_reference
gens: [gfx950]
updated: 2026-12-11
sources:
  - https://github.com/triton-lang/triton-ext/tree/e02b02f56c2ae2d31fe59f73a133a131800e616b
  - https://github.com/triton-lang/triton/tree/b7ddcf86c095de79527ba3098503e73158bb94bd
---

# Write a TLX kernel for gfx950

Source of truth: the uTLX plugin from triton-lang/triton-ext commit e02b02f56c2a on Triton release/3.9.x commit b7ddcf86c095, as installed in the run image.

The call forms, arguments and errors are in [language_api.md](language_api.md). This guide gives the order of
the work. The buffer and wait model is in [programming_model.md](programming_model.md). The gfx950 facts are in
[amd_targets.md](amd_targets.md). Runnable kernels that print PASS on MI355X:

| Example | Shows |
|---|---|
| [examples/01-tiled-copy.py](examples/01-tiled-copy.py) | `local_alloc`, `async_load`, commit, `wait(0)`, `local_load` |
| [examples/02-mma.py](examples/02-mma.py) | Fill LDS through registers (`local_store`) or direct (`async_load`), then `tl.dot` |
| [examples/03-pipelined-gemm.py](examples/03-pipelined-gemm.py) | The ring: prologue, steady state, drain, wait count |
| [examples/04-fp8-mma.py](examples/04-fp8-mma.py) | FP8 bytes in `tl.uint8` LDS, bitcast after `local_load`, `tl.dot` |

## 1. Import
```python
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
```
The import changes the compile of every Triton kernel in the process (§ Import in
[language_api.md](language_api.md)). Time the incumbent and the candidate with the same imports. If a name is
missing, probe the module (`../skills/optimize/tlx_levers/forge_integration.md` § Probe).

## 2. Kernel skeleton
A TLX kernel is a `@triton.jit` kernel. `tl.*` and `tlx.*` calls go in one body. Call it as a Triton kernel.
```python
@triton.jit
def _kernel(a_ptr, b_ptr, c_ptr, M, N, K, ..., BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
            BLOCK_K: tl.constexpr, NUM_BUFFERS: tl.constexpr):
    ...

_kernel[grid](a, b, c, M, N, K, ..., BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, NUM_BUFFERS=2, num_warps=4)
```
- Give every shape, buffer count and wait count as a `tl.constexpr`.
- `num_stages` does not pipeline a loop in a TLX kernel. The plugin skips Triton's loop pipeliner for each
  kernel that contains a TLX op. The kernel issues its own copies and waits. Use `num_stages=1` unless you
  want the block ping-pong pass, which runs only with `num_stages > 1` (§ AMD compile stage in
  [language_api.md](language_api.md)).

## 3. Allocate LDS
Allocate once, before the K loop, one ring per operand.
```python
smem_a = tlx.local_alloc((BLOCK_M, BLOCK_K), tlx.dtype_of(a_ptr), NUM_BUFFERS)
smem_b = tlx.local_alloc((BLOCK_K, BLOCK_N), tlx.dtype_of(b_ptr), NUM_BUFFERS)
```
- If B is `[N, K]` in memory, allocate `(BLOCK_N, BLOCK_K)` and read it through `tlx.local_trans`.
- FP8: use `tl.uint8` buffers and bitcast after `local_load` (example 04). FP8 dtypes in `local_alloc` build,
  but are not verified on a GPU. MXFP4 bytes and E8M0 scales: `tl.uint8`.
- Leave `layout` unset first. The compiler sets the LDS encoding for the dot operands. Only
  `padded_shared_layout_encoding` and `shared_linear_layout_encoding` change the buffer (§ Layouts in
  [language_api.md](language_api.md)).
- Do not reassign the ring variable to a view inside the loop. Use a new name for the view.

## 4. The async-copy ring and the wait-count rule
Commit one group per K tile. The prologue fills `NUM_BUFFERS - 1` slots. Before the read of tile `k`, the
groups of tiles `k .. k + NUM_BUFFERS - 2` are in flight, so the wait is `NUM_BUFFERS - 2`. This is
example 03:
```python
for i in tl.static_range(NUM_BUFFERS - 1):                        # prologue
    tok_a = tlx.async_load(a_ptrs + i * BLOCK_K, tlx.local_view(a_bufs, i))
    tok_b = tlx.async_load(b_ptrs + i * BLOCK_K * N, tlx.local_view(b_bufs, i))
    tlx.async_load_commit_group([tok_a, tok_b])

acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
for k in range(k_iters - (NUM_BUFFERS - 1)):                     # steady state
    tlx.async_load_wait_group(NUM_BUFFERS - 2)                    # tile k is in LDS
    a = tlx.local_load(tlx.local_view(a_bufs, k % NUM_BUFFERS))
    b = tlx.local_load(tlx.local_view(b_bufs, k % NUM_BUFFERS))
    nxt = k + NUM_BUFFERS - 1                                     # refill the slot of tile k - 1
    tok_a = tlx.async_load(a_ptrs + nxt * BLOCK_K, tlx.local_view(a_bufs, nxt % NUM_BUFFERS))
    tok_b = tlx.async_load(b_ptrs + nxt * BLOCK_K * N, tlx.local_view(b_bufs, nxt % NUM_BUFFERS))
    tlx.async_load_commit_group([tok_a, tok_b])
    acc = tl.dot(a, b, acc)

tlx.async_load_wait_group(0)                                      # drain
for k in range(k_iters - (NUM_BUFFERS - 1), k_iters):
    acc = tl.dot(tlx.local_load(tlx.local_view(a_bufs, k % NUM_BUFFERS)),
                 tlx.local_load(tlx.local_view(b_bufs, k % NUM_BUFFERS)), acc)
```
- The wait counts commit groups, not copies and not bytes. If A and B go in two groups, the wait is
  `2 * (NUM_BUFFERS - 2)`.
- Each steady-state iteration must commit the same number of groups. Else the fixed wait lets a read occur
  before its tile lands.
- Put the refill before `tl.dot`, so that the copy overlaps the MFMAs.
- `NUM_BUFFERS = 2` gives `wait(0)`. It overlaps the copy of one tile with the MFMAs of the tile before it.
- The refill writes the slot that other waves read in the previous iteration. The barrier between those reads
  and the refill comes from the compiler (not verified from the plugin source). If the results change between
  runs, add `tl.debug_barrier()` before the refill and measure again.
- For a ragged K, mask the copy (`mask=offs_k[None, :] < K - k0`). The LDS value of a masked-off lane is not
  verified: give `other=0.0` or keep the tail out of the ring. The plugin's gfx950 GEMM copies only full K
  tiles with `async_load` and adds the K tail with `tl.load`.
- The final `wait(0)` makes sure that no copy is in flight when the epilogue uses LDS.

## 5. Direct-to-LDS buffer loads
`tlx.buffer_load_to_local(dest, base_ptr, offsets, mask=None, other=None)` is `async_load(base_ptr + offsets,
dest, ...)`. It returns a token. Commit and wait as in § 4.
```python
tok = tlx.buffer_load_to_local(smem_a[buf], a_ptr, a_offs.to(tl.int32), mask=a_mask)
tlx.async_load_commit_group([tok])
```
- `offsets` must be `int32` or `uint32`. `base_ptr` must be a scalar pointer.
- The buffer instruction (`buffer_load_dwordx4 ... lds`) comes only from the backend conversion, with
  `triton.knobs.amd.use_buffer_ops` on. Without it, the copy is a `global_load_lds_*`. Read the ISA to see which
  one you have (`../skills/profile/profile-tlx-kernel.md` § 3).
- `async_load` and `buffer_load_to_local` give the same TTIR. Do not sweep one against the other. Sweep
  `use_buffer_ops`.
- To load an operand straight to MFMA registers without LDS, use `tlx.buffer_load(base, offsets)` with
  `offsets` in a dot-operand layout (§ 8). Read `../skills/optimize/tlx_levers/decode_latency.md` first.

## 6. Warp-pipeline stages
`with tlx.warp_pipeline_stage(label, priority=p):` marks one stage. The compiler splits the loop at the
borders and runs one warp group one stage ahead of the other. The plugin's gfx950 GEMM kernel
(`gfx950_addmm_warppipe_core.py`) has this form, with 8 warps and `num_stages=1`:
```python
for i in tl.range(0, NUM_BUFFERS, loop_unroll_factor=NUM_BUFFERS):   # prologue: NUM_BUFFERS tiles
    ...  # async_load A and B of tile i into slot i, one commit group
tlx.async_load_wait_group(NUM_BUFFERS - 2)
a_tile = tlx.local_load(tlx.local_view(smem_a, 0))
b_tile = tlx.local_load(tlx.local_trans(tlx.local_view(smem_b, 0)))
for t in tl.range(0, n_iters - NUM_BUFFERS):
    prefetch_buf = (t % NUM_BUFFERS).to(tl.int32)                   # slot of tile t, already in registers
    next_buf = ((t + 1) % NUM_BUFFERS).to(tl.int32)
    tlx.async_load_wait_group(NUM_BUFFERS - 2)                      # tile t + 1 is in LDS
    with tlx.warp_pipeline_stage("mfma", priority=0):
        acc = tl.dot(a_tile, b_tile, acc)
    with tlx.warp_pipeline_stage("mem", priority=1):
        ...  # async_load tile t + NUM_BUFFERS into prefetch_buf, commit
        a_tile = tlx.local_load(tlx.local_view(smem_a, next_buf))
        b_tile = tlx.local_load(tlx.local_trans(tlx.local_view(smem_b, next_buf)))
# then: tl.dot of the last tile in registers, wait(0), tl.dot of the last NUM_BUFFERS - 1 slots
```
- Here the prologue fills all `NUM_BUFFERS` slots, because the operands of tile `t` are already in registers
  when tile `t + NUM_BUFFERS` refills its slot. The wait stays `NUM_BUFFERS - 2`.
- The kernel needs more K tiles than `NUM_BUFFERS`. The plugin emits this kernel only when
  `cdiv(K, BLOCK_K) > NUM_BUFFERS`.
- Put the wait outside the stages, at the top of the iteration.
- `priority` is 0 to 3 and gives `s_setprio`. There is no `scope` argument.
- Keep the pipelined loop a real `for` loop over K tiles.
- `amd_sched_barrier` and `amd_iglp_opt` emit nothing on this build. `amd_sched_group_barrier` does not exist.

## 7. MMA on LDS operands
Read the operands with `tlx.local_load` and call `tl.dot`. The compiler picks the MFMA and the LDS encoding.
- BF16 or FP16: `acc = tl.dot(a, b, acc)` with an FP32 `acc`.
- FP8 (OCP E4M3 = `tl.float8e4nv`): bitcast the `tl.uint8` load, then `tl.dot` (example 04). Apply row and
  column scales to `acc` after the loop.
- MXFP4 or MXFP8 with E8M0 scales: `tl.dot_scaled`. Follow
  [../../triton/API_docs/tl_dot_scaled_gfx950.md](../../triton/API_docs/tl_dot_scaled_gfx950.md).
  `tl.dot_scaled` on `tlx.local_load` results is not verified.
- `matrix_instr_nonkdim` selects 16x16 or 32x32 MFMA. The sweep rules are in
  `../skills/optimize/tlx_levers/tlx_knob_space.md`.
- Do not use `tlx.async_dot` or `tlx.async_dot_scaled`. They are NVIDIA ops.

## 8. Layouts
First use no explicit layout. Add one only when the TTGIR shows a `ttg.convert_layout` through LDS that you
want to remove, then compare the ISA.
```python
mma: tl.constexpr = tlx.amd_mfma_layout(version=4, instr_shape=[32, 32, 16], transposed=True, warps_per_cta=[1, 4])
dot_a: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
dot_b: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
acc = tlx.zeros((BLOCK_M, BLOCK_N), tl.float32, layout=mma)
a = tlx.local_load(smem_a[buf], layout=dot_a)
acc = tl.dot(a, tlx.local_load(smem_b[buf], layout=dot_b), acc)
```
- The values above are those of the plugin's AMD FP16 bmm kernel (4 warps). For other dtypes and warp
  counts, read the layout that the compiler picks in the TTGIR first. The default `warps_per_cta` is
  `[num_warps, 1]`.
- Each request lowers to a `ttg.convert_layout`. The compiler removes it where it can. An explicit layout
  that does not match the MFMA adds a conversion.
- LDS layout: `padded_shared_layout_encoding` or `shared_linear_layout_encoding` on `local_alloc`. A pinned
  layout that transposes the global data makes the copy go through registers.
- The bank-conflict rules are in `../skills/optimize/tlx_levers/common_levers_in_tlx.md`.

## 9. Epilogue
The epilogue is plain Triton. Cast the accumulator, then store with a mask.
```python
offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
c_ptrs = c_ptr + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
tl.store(c_ptrs, acc.to(tlx.dtype_of(c_ptr)), mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N))
```
An `acc` with an explicit layout keeps it through `.to()`. The store drops it.

## 10. Buffer count and the 160 KiB LDS
LDS bytes = `(BLOCK_M + BLOCK_N) * BLOCK_K * bytes_per_element * NUM_BUFFERS`. gfx950 has 160 KiB
(163840 bytes) of LDS per CU. The plugin's resource model gives these BF16 or FP16 values:

| Tile `M x N x K` | `NUM_BUFFERS` | LDS | Workgroups per CU (LDS limit) |
|---|---|---|---|
| 128 x 128 x 64 | 2 | 64 KiB | 2 |
| 128 x 256 x 32 | 3 | 72 KiB | 2 |
| 128 x 256 x 64 | 2 | 96 KiB | 1 |
| 128 x 256 x 64 | 3 | 144 KiB | 1 |
| 256 x 256 x 64 | 3 | 192 KiB | Does not fit |

- Start with 2. Go to 3 when the ISA shows the MFMAs wait on `s_waitcnt vmcnt` with 2.
- Above 80 KiB, one workgroup fits on a CU. Measure the occupancy change with the buffer change.
- The compiler can use more LDS, for example for a layout conversion in the epilogue. Read `metadata.shared` of
  the compiled kernel and keep a margin.
- A kernel that reads its data once (decode) often gains nothing from LDS. Read
  `../skills/optimize/tlx_levers/decode_latency.md`.

## 11. Common mistakes
| Mistake | Error or symptom |
|---|---|
| A wait count too high for the groups in flight | Silent wrong values on large K, or values that change between runs |
| No commit in some iterations, or a different group count per iteration | Wrong values in some K tiles only |
| A buffer index off by one in the prologue or the loop | Wrong values that follow the K tiling |
| Warp-pipelined loop with `cdiv(K, BLOCK_K) <= NUM_BUFFERS` | Wrong values (the plugin requires more K tiles than buffers) |
| `num_stages=3` to pipeline a TLX loop | No pipelining. The pipeliner skips TLX kernels. Only block ping-pong runs. |
| `bufs = tlx.local_view(bufs, i)` in a loop | `AssertionError: Loop-carried variable bufs has initial type ... but is re-assigned to ...` |
| `local_alloc(..., layout=tlx.swizzled_layout(...))` | No effect. The plugin ignores the layout. |
| `tlx.amd_sched_barrier(...)` or `tlx.amd_iglp_opt(...)` to set the schedule | No effect. They emit nothing. |
| `tlx.amd_sched_group_barrier(...)` | Compile error: the attribute does not exist |
| `warp_pipeline_stage("mem", scope="inter_wave")` | `TypeError`: unexpected keyword argument `scope` |
| `warp_pipeline_stage("mem", priority=4)` | `ValueError: priority must be 0-3, got 4` |
| `dot_operand_layout(0, mma)` with an AMD `mma` | `ValueError: dot_operand_layout of an AMD MFMA layout needs k_width` |
| `amd_mfma_layout(4, [16, 16])` | `ValueError: instr_shape must be [M, N, K]; got 2 entries` |
| `buffer_load_to_local` with `int64` offsets | `AssertionError: offsets element type must be int32 or uint32` |
| `async_load(ptrs, view, other=0.0)` without `mask` | ``ValueError: `other` cannot be provided without `mask` `` |
| `async_load` from a block pointer | `NotImplementedError: async_load by block pointer is not supported yet` |
| `tlx.async_dot` or `tlx.async_dot_scaled` on gfx950 | `ValueError: arch must have the form ^sm(\d+)$` |
| `async_task(..., warp_group_start_id=...)` | `NotImplementedError: tlx.async_task(warp_group_start_id=...) has no upstream equivalent...` |
| `barrier_arrive(bar, arrive_count=2)` on HIP | `AssertionError: AMD backend currently only supports arrive_count == 1` |
| A pinned LDS layout that transposes the global tile | The copy goes through registers: `global_load` plus `ds_write` in the ISA |

Next steps: the symptom-to-cause steps are in `../skills/bottleneck/debug-tlx-kernel.md`. The ISA patterns and
the profiler commands are in `../skills/profile/profile-tlx-kernel.md`. The knobs and the shared levers are in
`../skills/optimize/tlx_levers/tlx_knob_space.md` and `../skills/optimize/tlx_levers/common_levers_in_tlx.md`.
Port and campaign rules are in `../skills/optimize/tlx_levers/port_recipe.md` and
`../skills/optimize/tlx_levers/forge_integration.md`.
