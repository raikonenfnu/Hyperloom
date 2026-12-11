---
title: TLX language API on gfx950 (uTLX e02b02f on Triton 3.9) — every tlx name, its call form, errors and gfx950 status
kind: api_reference
gens: [gfx950]
updated: 2026-12-11
sources:
  - https://github.com/triton-lang/triton-ext/tree/e02b02f56c2ae2d31fe59f73a133a131800e616b
  - https://github.com/triton-lang/triton/tree/b7ddcf86c095de79527ba3098503e73158bb94bd
---

# TLX language API (`tlx.*`) on gfx950

Source of truth: the uTLX plugin from triton-lang/triton-ext commit e02b02f56c2a on Triton release/3.9.x commit b7ddcf86c095, as installed in the run image.

The plugin package has the version label 3.8.0.post1, but it is not the PyPI wheel with that label. Do not use
the PyPI wheel or text written from it. The file name in parentheses after a heading is the plugin source file.
For the kernel structure, read [kernel_authoring_guide.md](kernel_authoring_guide.md).

Status words in this card:
- **gfx950**: the op builds for a `gfx*` target and the AMD compile stage handles it. **Verified** means that
  an example in [examples/](examples/) uses the op and prints PASS on MI355X.
- **gfx950, hint dropped**: the op checks its arguments, then emits nothing or plain Triton. The values are
  correct. The schedule or register hint of the fbtriton op is lost.
- **NVIDIA only**: the source asserts an `sm*` arch, Blackwell, TMEM, TMA or a CTA cluster, or emits PTX.
- **Not verified**: the op builds IR on any target. The source does not show the result on gfx950.

## Import and process-wide effects (`__init__.py`, `_hip_options.py`)
```python
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx      # or: from triton.language.extra import tlx
```
- The plugin sets `sys.modules["triton.language.extra.tlx"]` to itself. Both import forms give one module.
- The import changes every `@triton.jit` kernel in the process, TLX or not: a hybrid op builder, a frontend
  semantic that keeps explicit layouts (`UTLX_NO_LAYOUT_PROPAGATION=1` turns it off), and a new `ttgir` stage
  on `gfx*` targets (§ AMD compile stage). Time a plain Triton incumbent with the same imports.
- `tl.range` accepts and drops the fbtriton loop options (`data_partition_factor`, `smem_budget` and others).
- New HIP launch options: `reverse_local_assignment`, `sink_insts_to_avoid_spills`,
  `regclass_priority_trumps_globalness`, `disable_unclustered_high_rp_reschedule`. Each one adds its LLVM
  AMDGPU flag. `enable_sched_group_barrier_scheduler`, `sched_group_barrier_mfma_per_dwordx4` and
  `sched_group_barrier_required_region_count`: the plugin accepts them, and they have no effect.
- A TLX value whose type changes in a loop raises `AssertionError: Loop-carried variable <name> has initial
  type ... but is re-assigned to ... in loop!`. Example: `bufs = tlx.local_view(bufs, i)` in the loop.
- `tlx.SUPPORTS_MULTI_CTA` is `False`.

## All names by group
| Group | Names | gfx950 |
|---|---|---|
| LDS memory and views | `local_alloc`, `local_view`, `local_load`, `local_store`, `local_slice`, `local_trans`, `local_reinterpret` | gfx950 |
| LDS aliasing | `storage_alias_spec`, `reuse_group`, `reuse_group_type`, `local_alloc(reuse=...)` | Not verified |
| Async copies | `async_load`, `async_load_commit_group`, `async_load_wait_group` | gfx950, verified |
| Buffer and direct-to-LDS loads | `buffer_load_to_local`, `buffer_load`, `buffer_store`, `buffer_atomic_add` | gfx950 |
| Barriers and sync | `alloc_barriers`, `barrier_expect_bytes`, `barrier_wait`, `barrier_arrive` | Not verified |
| AMD scheduling and register hints | `amd_sched_barrier`, `amd_iglp_opt`, `amd_scheduled_mfma`, `amd_mfma_commit`, `amd_register_resident`, `amd_register_class_anchor`, `assume_uniform`, `assert_same_layout`, `rematerialized_range` | gfx950, hint dropped |
| Layouts | `amd_mfma_layout`, `dot_operand_layout`, `slice_layout`, `require_layout`, `release_layout`, `zeros`, `extract_slice`, `layout`, `swizzled_layout`, `padded_shared_layout_encoding`, `shared_linear_layout_encoding`, `swizzled_shared_layout_encoding` | gfx950 (`layout`: not verified) |
| Warp pipeline | `warp_pipeline_stage` | gfx950 |
| Warp specialization | `async_tasks`, `async_task`, `async_task_replica_id`, `warp_spec.get_bufidx_phase` | Not verified |
| Wave-level ops | `num_warps`, `warp_any`, `warp_predicate` | gfx950 |
| Utilities | `dtype_of`, `size_of`, `get_fp8_format_name`, `is_hip` | gfx950 |
| Utilities | `thread_id`, `clock64`, `vote_ballot_sync` | Not verified |
| NVIDIA paths | see § NVIDIA-only names | NVIDIA only |
| Types | see § Types | — |

## LDS memory and views (`mem_ops.py`)

### `local_alloc(shape, dtype, num, storage=storage_kind.smem, layout=None, reuse=None)` — gfx950, verified
Allocates `num` LDS buffers of `shape`. Returns a `buffered_tensor` of shape `[num, *shape]`.
- `shape`, `num`: compile-time ints.
- `dtype`: `tl.float16`, `tl.bfloat16`, `tl.float32`, `tl.float64`, the signed and unsigned 8-, 16-, 32- and
  64-bit ints, and the FP8 types. Other dtypes raise `ValueError: Unsupported dtype: <dtype>`. An FP8 dtype
  builds. On a GPU it is not verified (example 04 uses `tl.uint8` and a bitcast).
- `layout`: the plugin keeps only `padded_shared_layout_encoding` and `shared_linear_layout_encoding` on the
  buffer ("pinned"). The plugin ignores any other `layout` value (`swizzled_layout`, `swizzled_shared_layout_encoding`)
  and the layout pass picks the encoding from the consumers.
- `storage=storage_kind.tmem`: Blackwell only. `reuse`: see § LDS aliasing.
```python
smem_a = tlx.local_alloc((BLOCK_M, BLOCK_K), tlx.dtype_of(a_ptr), NUM_BUFFERS)
```

### `local_view(buffers, buffer_idx)` and `buffers[buffer_idx]` — gfx950, verified
Returns the view of one buffer. `buffer_idx` can be a runtime value. The plugin's gfx950 GEMM casts a runtime
index to `tl.int32`, with the note "local_view requires int32 buffer indices for symbolic K".
```python
a_view = tlx.local_view(smem_a, (k % NUM_BUFFERS).to(tl.int32))   # same op: smem_a[...]
```

### `local_load(src, token=None, layout=None, relaxed=False, rematerialize_coordinates=False, rematerialize_coordinates_group=None)` — gfx950, verified
Reads an LDS view into a register tensor of the same shape and dtype.
- `layout`: a register layout (`amd_mfma_layout`, `dot_operand_layout`, `tlx.layout`). The result is
  `require_layout(load, layout)`. Without it, the compiler picks the layout from the consumer.
- `relaxed`, `rematerialize_coordinates`, `rematerialize_coordinates_group`: accepted and ignored.
- `token`: the token of a wait or copy. Optional.
```python
a = tlx.local_load(smem_a[buf], layout=dot_a)   # dot_a from dot_operand_layout
```

### `local_store(dst, src)` — gfx950, verified
Writes a register tensor to an LDS view.
```python
tlx.local_store(a_tile, tl.load(a_ptrs))
```

### `local_slice(buffer, offset, shape)` — gfx950
Sub-view of an LDS view. `offset` and `shape` are lists with one compile-time int per dimension.
```python
lo = tlx.local_slice(smem_b[buf], [0, 0], [BLOCK_K // 2, BLOCK_N])
```

### `local_trans(input, dims=(1, 0))` — gfx950
Permutes the dimensions of a view. No data moves. A `dims` of the wrong length raises `ValueError: permute dims
must have the same length as input shape`. A non-permutation raises `ValueError: permute dims must be a
permutation of 0, 1, ..., n-1, but were <dims>`.
```python
b = tlx.local_load(tlx.local_trans(smem_b[buf]))   # smem_b holds [BLOCK_N, BLOCK_K]
```

### `local_reinterpret(src, dtype, shape=None, layout=None, pin=True)` — gfx950
A view of the same bytes with a new dtype. A new `shape` is for LDS only (`AssertionError: TLX
local_reinterpret with reshaping only supports SMEM`). `layout`: a shared layout for the new view, else
`AssertionError: TLX local_reinterpret only supports explicit shared-memory layouts`. Without `layout`, the
view keeps the source layout. `pin` must be a constexpr bool. It has no other effect.
```python
words = tlx.local_reinterpret(smem_scale[buf], tl.int32, [BLOCK_N, 1])
```

### LDS aliasing: `storage_alias_spec(storage=storage_kind.smem, buffer_size_bytes=None)`, `reuse_group(*elems, group_type=reuse_group_type.shared, group_size=1)` — not verified
`local_alloc(..., reuse=spec)` or `local_alloc(..., reuse=other_buffers)` puts allocations on the same bytes.
A `reuse` buffer with another `storage` raises `ValueError: reuse tensor has storage ...`. `reuse_group()`
with no element raises `ValueError: reuse_group requires at least one element`. The AMD `llir` stage runs
the alias lowering passes. The result on gfx950 is not verified.

## Async copies, commit and wait (`mem_ops.py`)

### `async_load(src, result, mask=None, other=None, cache_modifier="", eviction_policy="", is_volatile=False, bulk=False, bulk_size=None, barrier=None)` — gfx950, verified
Issues a copy from a tensor of pointers `src` into the LDS view `result`. Returns an `async_token`. On gfx950
the data goes direct to LDS when the compiler can make a direct copy (§ AMD compile stage).
- `src` must have the shape of `result`. A block pointer raises `NotImplementedError: async_load by block
  pointer is not supported yet`.
- `mask`, `other` as in `tl.load`. `other` without `mask` raises ``ValueError: `other` cannot be provided
  without `mask` ``. The LDS value of a masked-off lane: not verified. Give `other=0.0` when it matters.
- `cache_modifier`, `eviction_policy`: the `tl.load` strings. `is_volatile`: not used.
- `bulk`, `bulk_size`, `barrier`: the NVIDIA bulk copy. `barrier` without `bulk=True` raises
  `AssertionError: barrier requires bulk=True`.
```python
tok = tlx.async_load(a_ptrs, smem_a[buf], mask=offs_k[None, :] < K - k0)
```

### `async_load_commit_group(tokens=None)` — gfx950, verified
Closes one commit group with the copies issued since the last commit. Returns an `async_token`.
```python
tlx.async_load_commit_group([tok_a, tok_b])
```

### `async_load_wait_group(pendings, tokens=None)` — gfx950, verified
Waits until `pendings` or fewer commit groups are in flight. `pendings` is a compile-time int. It counts
groups, not copies and not bytes. The ring rule (`NUM_BUFFERS - 1` tiles in flight, one group per tile, so
`pendings = NUM_BUFFERS - 2`) is in [kernel_authoring_guide.md](kernel_authoring_guide.md) § 4.
```python
tlx.async_load_wait_group(NUM_BUFFERS - 2)
```

## Buffer loads and stores, and direct-to-LDS buffer loads (`amd_ops.py`, `layout_ops.py`)
These ops take a scalar base pointer and a tensor of `int32` or `uint32` offsets. The plugin emits the plain
pointer op on `base + offsets`. With `triton.knobs.amd.use_buffer_ops` on, the AMD backend converts it to a
buffer op. The `contiguity` argument must be a positive power of two. The plugin checks it and does not forward it: the
backend picks the vector width. Shared errors: `AssertionError: ptr must be a scalar pointer type`,
`offsets element type must be int32 or uint32`, `when other is set, mask must also be set`, `contiguity must
be a positive power of two, got <n>`.

| Call | Result | gfx950 |
|---|---|---|
| `buffer_load_to_local(dest, ptr, offsets, mask=None, other=None, cache_modifier="", contiguity=1)` | `async_load(ptr + offsets, dest, ...)`. Returns an `async_token`. Commit and wait as for `async_load`. | gfx950 |
| `buffer_load(base, offsets, mask=None, other=None, cache=None, contiguity=1)` | `tl.load(base + offsets)`. If `offsets` has a layout (`require_layout`), the result keeps it, for example a dot-operand layout that goes to the MFMA without LDS. | gfx950 |
| `buffer_store(value, base, offsets, mask=None, cache=None, contiguity=1)` | `tl.store(base + offsets, value)`. The store drops the layouts. | gfx950 |
| `buffer_atomic_add(ptr, offsets, value, mask=None, sem=None, scope=None, contiguity=1)` | `tl.atomic_add(ptr + offsets, value)`. Returns the old values. Other element types than f16, bf16, f32, f64, i32 and i64 raise `AssertionError`. | gfx950 |

```python
tok = tlx.buffer_load_to_local(smem_a[buf], a_ptr, a_offs.to(tl.int32), mask=a_mask)
b = tlx.buffer_load(b_ptr, tlx.require_layout(b_offs, dot_b), cache=".cg", contiguity=8)
```

## Barriers and sync (`barrier.py`, `mem_ops.py`)
On gfx950, a kernel orders its LDS use with `async_load_wait_group`. For an explicit workgroup barrier, use
`tl.debug_barrier()` (Triton). The plugin's AMD bmm kernel calls it after each `local_store` refill. Where
the compiler adds a barrier between a wait and the `local_load` of other waves: not verified from the plugin
source.

| Call | Arguments and errors | gfx950 |
|---|---|---|
| `alloc_barriers(num_barriers, arrive_count=1)` | Returns an `mbarrier`. Index with `bars[i]`. | Not verified |
| `barrier_expect_bytes(bar, size, pred=None)` | `size`: compile-time bytes. | Not verified |
| `barrier_wait(bar, phase, pred=None)` | `phase` must be a tensor or constexpr, else `RuntimeError`. | Not verified |
| `barrier_arrive(bar, arrive_count=1, remote_cta_rank=None)` | On HIP, `arrive_count` other than 1 raises `AssertionError: AMD backend currently only supports arrive_count == 1`. | Not verified |
| `fence(scope)` | `"gpu"`, `"sys"` or `"async_shared"`, else `ValueError`. `fence_async_shared()` is the old form of `fence("async_shared")`. | `"async_shared"`: NVIDIA only. `"gpu"`, `"sys"`: not verified |
| `alloc_warp_barrier`, `named_barrier_wait`, `named_barrier_arrive`, `cluster_barrier` | See § NVIDIA-only names. | NVIDIA only |

## AMD scheduling and register hints (`amd_ops.py`)
These fbtriton AMD ops exist so that fbtriton kernels compile. Each one checks its arguments as fbtriton does.
None of them changes the schedule or the registers on this build.

| Call | What it does here | Errors |
|---|---|---|
| `amd_sched_barrier(mask=0)` | Emits nothing. | `mask` must be a constexpr int in `0..0xFFF`. |
| `amd_iglp_opt(variant)` | Emits nothing. | `variant` must be a constexpr int in `0..3`. |
| `amd_scheduled_mfma(a, b, acc, accumulator_role, resident_operand=None, accumulator_register_class=None, initialize=False)` | `tl.dot(a, b, acc)`. With `initialize=True`, `tl.dot(a, b, 0)`. | `accumulator_role` must be `"transient"` or `"persistent"`. `resident_operand`: `None`, 0 or 1. `accumulator_register_class`: `None`, `"agpr"` or `"vgpr"`. |
| `amd_mfma_commit(value, preserve=None)` | Returns `value` (and `preserve` after it). | `value`: a tensor or a non-empty tuple of tensors. |
| `amd_register_resident(value, register_class="agpr", registers_per_group=1)`, `amd_register_class_anchor(value, register_class="vgpr")` | Return `value`. | `register_class` must be `"agpr"` or `"vgpr"`. |
| `assume_uniform(value)` | Returns `value`. No `v_readfirstlane`, so a loaded base pointer can stay per lane. | A scalar pointer or a 16-, 32- or 64-bit value. |
| `assert_same_layout(lhs, rhs)` | Does not compare. | `rhs` must be a tensor, a buffer or a layout, else `TypeError`. |
| `rematerialized_range(start, end, identity, placement=None)` | `tl.arange(start, end)`. | Constexpr ints, `end > start`. |

`amd_sched_group_barrier` is not in this build. To set the schedule on gfx950, use `warp_pipeline_stage`.

## Layouts (`layout_ops.py`, `types.py`, `amd_ops.py`)
A register layout is a constexpr value. Assign it to a `tl.constexpr` name. Apply it with `require_layout`,
`local_load(layout=...)` or `zeros(layout=...)`. The compiler lowers each request to a `ttg.convert_layout`
(`utlx_propagate_layout`) and removes the conversions that it can.

### `amd_mfma_layout(version, instr_shape, transposed=False, warps_per_cta=None)` — gfx950
The MFMA result layout. `version` is 4 on gfx950. `instr_shape` is `[M, N, K]` of the MFMA, else
`ValueError: instr_shape must be [M, N, K]; got <n> entries`. `warps_per_cta` has 2 entries, or 3 with a
leading batch dim, else `ValueError`. The default is `[num_warps, 1]`.
```python
mma: tl.constexpr = tlx.amd_mfma_layout(version=4, instr_shape=[32, 32, 16], transposed=True, warps_per_cta=[1, 4])
```

### `dot_operand_layout(op_idx, parent, k_width=None)` — gfx950
The layout of operand `op_idx` (0 = A, 1 = B) of the MFMA `parent`. For an AMD parent, `k_width` is
necessary, else `ValueError: dot_operand_layout of an AMD MFMA layout needs k_width`. The plugin's AMD FP16
bmm kernel uses `k_width=8`.
```python
dot_a: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
```

### `require_layout(src, layout, pin=False, late_address_compute=False)`, `release_layout(src, relaxed=False)` — gfx950
`require_layout` gives `src` the layout. The plugin ignores `pin` and `late_address_compute`. `release_layout` drops
an explicit layout. A non-tensor `src` passes through. `relaxed` must be a constexpr bool and has no effect.
```python
a_offs = tlx.require_layout(a_offs, dot_a)
```

### `slice_layout(parent, dim)`, `zeros(shape, dtype, layout=None)` — gfx950
`slice_layout` removes dimension `dim` of `parent`, for a row or column vector of an MFMA result.
`zeros` gives `tl.zeros` directly in `layout`.
```python
acc = tlx.zeros((BLOCK_M, BLOCK_N), tl.float32, layout=mma)
```

### `extract_slice(source, shape, offsets)` — gfx950
A static slice of a register tensor. On HIP, a source with a layout keeps it. Each sliced axis must divide
into a power-of-two count of `shape`-sized pieces, with `offsets` on a piece boundary, else
`AssertionError: unaligned slice at axis <a> ...`. A slice past the end raises `AssertionError: slice exceeds
source extent at axis <a> ...`. `shape` and `offsets` must have the rank of `source`.
```python
lo = tlx.extract_slice(a, [BLOCK_M, BLOCK_K // 2], [0, 0])
```

### `layout(shape=(thread_shape, value_shape), stride=(thread_stride, value_stride))` — not verified
A register layout in CuTe form. The low `log2(warp_size)` thread bits are lanes (64 lanes on gfx950). Without
both arguments: `AssertionError: tlx.layout requires shape= and stride= for a register layout`.

### LDS layouts for `local_alloc(layout=...)` (`types.py`)
| Layout | Kept on the buffer |
|---|---|
| `padded_shared_layout_encoding.with_identity_for(interval_padding_pairs, shape, order=None)` | Yes. A row-major map with padding: `[(interval, pad), ...]`. Dims must be powers of two. |
| `padded_shared_layout_encoding.with_bases(interval_padding_pairs, offset_bases, shape, block_bases=None)` | Yes. An explicit offset-bit map with padding. |
| `shared_linear_layout_encoding(offset_bases, block_bases=None, alignment=16)` | Yes. An explicit offset-bit map. `alignment` is a power of two. |
| `swizzled_layout(bits, base=0, shift=0, order=None)` (CuTe `Swizzle<B, M, S>`) | No. Ignored. |
| `swizzled_shared_layout_encoding(...)` | No. Ignored. It is the default LDS layout on a `gfx*` target (vector 1, no swizzle). |

A pinned layout that transposes the global data cannot take a direct-to-LDS copy. The compiler then loads
the tile through registers (`utlx_fallback_async_copy`).
```python
b_sh: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([(512, 16)], [BLOCK_K, BLOCK_N])
smem_b = tlx.local_alloc((BLOCK_K, BLOCK_N), tl.float16, 2, layout=b_sh)
```

## MMA and dot forms, FP8 and MXFP4
- On gfx950, call Triton's `tl.dot` on `tlx.local_load` results (verified, examples 02 and 03). The AMD stage
  selects the MFMA (`matrix_instr_nonkdim`, `kpack`) and then sets the LDS encodings of the dot operands
  (`utlx_insert_and_propagate_layout`).
- If A or B has an explicit layout that is not a dot-operand layout, the plugin releases A and B before
  `tl.dot` and puts the layout of `acc` on the result.
- `amd_scheduled_mfma` is `tl.dot` (§ AMD scheduling).
- FP8: gfx950 uses OCP FP8, `tl.float8e4nv` (E4M3) and `tl.float8e5` (E5M2). The verified form (example 04):
  `tl.uint8` buffers, then `tlx.local_load(view).to(tl.float8e4nv, bitcast=True)`, then `tl.dot`. FP8 buffers
  from `local_alloc` build. On a GPU they are not verified.
- MXFP4: Triton has no FP4 dtype for `local_alloc`. Keep the packed E2M1 bytes and the E8M0 scales in
  `tl.uint8` buffers. Use `tl.dot_scaled` and follow
  [../../triton/API_docs/tl_dot_scaled_gfx950.md](../../triton/API_docs/tl_dot_scaled_gfx950.md). `tl.dot_scaled`
  on `tlx.local_load` results: not verified.
- `async_dot`, `async_dot_scaled`, `async_dot_wait`, `tcgen05_commit`: NVIDIA only. `async_dot` and
  `async_dot_scaled` raise `ValueError: arch must have the form ^sm(\d+)$` on gfx950.

```python
a = tlx.local_load(a_u8[buf]).to(tl.float8e4nv, bitcast=True)
acc = tl.dot(a, tlx.local_load(b_u8[buf]).to(tl.float8e4nv, bitcast=True), acc)
```

## Warp pipeline stages (`warp_pipeline.py`, `compiler/code_generator.py`)

### `with tlx.warp_pipeline_stage(label=None, *, priority=None):` — gfx950
Marks one stage of a loop body. The plugin emits the body inline. After it, the plugin emits the Gluon stage-border
marker. The AMD `add_warp_pipeline` pass, the last pass of the `ttgir` stage, splits the loop at the borders
and adds conditional barriers, so that one warp group runs one stage ahead of the other.
- `label`: a string or `None` (then `"cluster"`), else `ValueError: label must be a string or None, got <type>`.
- `priority`: 0 to 3, else `ValueError: priority must be 0-3, got <p>`. It maps to `s_setprio`. `None` sets no
  priority. Give it as a keyword.
- There is no `scope` argument. `scope=...` raises `TypeError` (unexpected keyword argument).
- A non-`gfx*` target raises `ValueError: tlx.warp_pipeline_stage is only supported on AMD (HIP) targets`.
- The marker only sets the stage borders. Correct values need correct buffer indices and waits.
- The plugin's gfx950 GEMM kernels use 8 warps, `num_stages=1`, two stages per K step ("mfma" at priority 0,
  "mem" at priority 1), and `async_load_wait_group` outside the stages.
```python
for k in tl.range(0, n_iters - NUM_BUFFERS):
    tlx.async_load_wait_group(NUM_BUFFERS - 2)
    with tlx.warp_pipeline_stage("mfma", priority=0):
        acc = tl.dot(a_tile, b_tile, acc)
    with tlx.warp_pipeline_stage("mem", priority=1):
        ...  # async_load of the next tile, commit, local_load of the next operands
```

## Warp specialization (`async_task_utils.py`, `compiler/code_generator.py`, `warp_spec.py`) — not verified
```python
with tlx.async_tasks():
    with tlx.async_task("default"):
        ...
    with tlx.async_task(num_warps=4, num_regs=..., replicate=1):
        ...
```
- The plugin builds `ttg.warp_specialize`. Its result on gfx950 is not verified. The KernelForge cards use
  async copies and `warp_pipeline_stage` for overlap on gfx950.
- Only `with tlx.async_task(...)` blocks, or constexpr `if` guards around them, can be in `async_tasks()`.
  Else: `AssertionError: Statements inside async_tasks() must be ...`.
- Exactly one `"default"` task, else `AssertionError: Default task must be one and only one`. If all tasks are
  default, the plugin emits the body inline.
- `registers=` is an alias of `num_regs=`. `warp_group_start_id=` raises `NotImplementedError` (no upstream
  equivalent).
- `async_task_replica_id()` returns the replica index as a constexpr. Outside an async task it raises
  `AssertionError`.
- `from triton.language.extra.tlx.warp_spec import get_bufidx_phase`: `get_bufidx_phase(accum_cnt,
  NUM_BUFFERS)` returns `(accum_cnt % NUM_BUFFERS, (accum_cnt // NUM_BUFFERS) & 1)`. It is plain Triton.

## Wave-level ops and utilities (`amd_ops.py`, `utility.py`, `warp_ops.py`)
| Call | Result and constraints | gfx950 |
|---|---|---|
| `num_warps()` | The kernel `num_warps` as a constexpr. | gfx950 |
| `warp_any(pred)` | `True` if any lane of the whole workgroup (not one wave) has `pred`. | gfx950 |
| `warp_predicate(predicate, inits, body, args=(), wave_uniform=False)` | `body(*inits, *args)` where `predicate` is true, `inits` elsewhere. All lanes compute `body`. `predicate` must be bool, `inits` non-empty tensors, else `TypeError` or `ValueError`. | gfx950 |
| `dtype_of(v)` | Element dtype of a tensor, of a pointer's pointee, or of a tensor descriptor, else `ValueError`. | gfx950, verified |
| `size_of(dtype)` | Byte size as a constexpr. | gfx950 |
| `get_fp8_format_name(dtype)` | `"e4m3"` for `tl.float8e4nv`, `"e5m2"` for `tl.float8e5`, else `AssertionError`. | gfx950 |
| `is_hip()` | Host Python function: `True` when the active driver is HIP. | gfx950 (host) |
| `thread_id(axis)` | `int32` thread index. `axis` 0, 1 or 2, else `ValueError`. | Not verified |
| `clock64()` | `int64` cycle counter. | Not verified |
| `vote_ballot_sync(mask, pred)` | `int32` ballot. The result has 32 bits. A gfx950 wave has 64 lanes. | Not verified |

## NVIDIA-only names
| Names | Why |
|---|---|
| `async_dot`, `async_dot_scaled`, `async_dot_wait`, `tcgen05_commit` | Hopper wgmma or Blackwell tcgen05. Arch must be `sm<N>`. |
| `local_alloc(storage=storage_kind.tmem)`, `subslice`, `tmem_copy`, `local_load`/`local_store` on TMEM | Assert Blackwell. |
| `make_tensor_descriptor`, `allocate_tensor_descriptor`, `reinterpret_tensor_descriptor`, `async_descriptor_load`, `async_descriptor_store`, `async_descriptor_prefetch_tensor`, `async_descriptor_store_wait`, `async_store` | TMA, with NVMMA shared layouts. |
| `remote_view` | Always raises `NotImplementedError` (no `ttng.map_to_remote_buffer` upstream). |
| `remote_shmem_store`, `async_remote_shmem_store`, `cluster_barrier`, `cluster_cta_rank`, `cluster_size_1d` | CTA clusters. |
| `clc_create_context`, `clc_producer`, `clc_consumer`, `_alloc_clc_responses`, `_clc_issue`, `_clc_query` | Blackwell cluster launch control. |
| `alloc_warp_barrier`, `named_barrier_wait`, `named_barrier_arrive` | 32-lane arrive counts. Hardware named barriers. |
| `warp_redux`, `_to_mxfp8_block` | PTX inline assembly. |
| `stoch_round` | Asserts compute capability 100 or more. |
| `prefetch(pointer, level="L2", mask=None, tensormap=False)` | Emits nothing on any target. `level` must be `"L1"` or `"L2"`. |

## Types (`types.py`)
| Name | Use on gfx950 |
|---|---|
| `buffered_tensor`, `buffered_tensor_type` | The value of `local_alloc`, `local_view` and the view ops. Fields `.shape`, `.dtype`, `.type.num`, `.type.storage`, `.type.layout`. |
| `async_token` | The value of `async_load`, `buffer_load_to_local`, commit and wait. |
| `storage_kind` | `smem` (LDS on AMD), `tmem`, `smemCluster` (NVIDIA). |
| `layout_encoding`, `shared_layout_encoding` | Base classes. |
| `swizzled_shared_layout_encoding`, `padded_shared_layout_encoding`, `shared_linear_layout_encoding`, `layout` | § Layouts. |
| `storage_alias_spec_type`, `storage_alias_spec_type_class`, `reuse_group`, `reuse_group_type`, `reuse_group_ir_type` | § LDS aliasing. |
| `mbarrier`, `mbarrier_type` | The value of `alloc_barriers`. |
| `nv_mma_shared_layout_encoding`, `tensor_memory_layout_encoding`, `tensor_memory_scales_layout_encoding`, `DummyRegisterLayoutEncoding`, `DummyTMEMLayoutEncoding`, `clc_response`, `clc_response_type`, `CLCPipelineContext`, `tensor_descriptor_ptr`, `tensor_descriptor_ptr_type` | NVIDIA only. |

## AMD compile stage (`custom_stages.py`)
On a `gfx*` target the plugin replaces the `ttgir` stage of Triton kernels (not Gluon kernels):
- If the TTIR has a TLX op (`tlx.*`, `ttg.local_load`, `ttg.local_store`, `ttg.warp_specialize` and others),
  the stage skips `add_schedule_loops` and `add_pipeline`. Thus `num_stages` does not pipeline any loop of a
  TLX kernel, `tl.load` loops included. The kernel sets its own copies and waits.
- `knobs.amd.use_async_copy`: on by default for gfx950 and gfx1250. It runs `add_coalesce_async_copy` and
  `utlx_fallback_async_copy`.
- `knobs.amd.use_block_pingpong`: on by default for gfx950 when async copy is on. The pass runs only when
  `num_stages > 1`. Its effect on a hand-pipelined TLX loop: not verified.
- `knobs.amd.use_buffer_ops`: converts pointer loads, stores and async copies on `base + offsets` to buffer ops.
- `matrix_instr_nonkdim` and `kpack` go to `add_accelerate_matmul`. The stage does not read
  `schedule_hint`. Whether a later stage reads it: not verified.
- `add_warp_pipeline` runs last, so that the cleanup passes cannot remove the stage borders.
- The `llir` stage first lowers the LDS alias ops.
- The source of `custom_stages.py` is part of the compile cache key.

## Names that this build does not have
These names occur in fbtriton kernels and in some older cards. They are not in the plugin source. A kernel
that uses one fails to compile with an error that names the missing attribute.

| Name | Use instead on gfx950 |
|---|---|
| `amd_sched_group_barrier` | `warp_pipeline_stage` |
| `amd_scaled_upcast_fp4`, `amd_concat` | `tl.dot_scaled`. Triton tensor ops. |
| `amd_wmma_layout`, `async_amd_descriptor_load`, `async_amd_descriptor_wait`, `amd_cluster_arrive`, `amd_cluster_wait` | gfx1250 names. None on gfx950. |
| `warp_pipeline_stage(..., scope=...)` | `warp_pipeline_stage(label, priority=p)` |
