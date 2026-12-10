---
name: profile-tlx-kernel
description: >
  Read a TLX kernel's cost on gfx950: the AMDGCN patterns of its async copies, wait groups, LDS reads and
  warp-pipeline stages, its register and occupancy facts, and a rocprofv3 kernel trace. Use before and after
  each change to a TLX kernel.
---

# Profiling a TLX kernel

## Get the IR without a GPU
`triton.compile(ASTSource(fn, signature, constexprs, attrs), target=GPUTarget("hip", "gfx950", 64), options=...)`
returns the TTGIR in `.asm["ttgir"]` and the ISA in `.asm["amdgcn"]`. Use the entry's real constexprs and launch
options (`num_warps`, `num_stages`, `matrix_instr_nonkdim`, `waves_per_eu`). For a Gluon kernel, use
`triton.experimental.gluon._runtime.GluonASTSource`. The `TRITON_ALWAYS_COMPILE=1` and `MLIR_ENABLE_DUMP=1`
variables give the same IR from a GPU run.

## What each TLX construct looks like
| TLX source | TTGIR | AMDGCN (gfx950) |
|---|---|---|
| `tlx.buffer_load_to_local`, `tlx.async_load` | `ttg.async_copy_global_to_local` or `amdg.buffer_load_to_local` | `buffer_load_dwordx4 ... lds` (16 bytes per lane, direct to LDS) |
| `tlx.async_load_commit_group` | `ttg.async_commit_group` | no instruction |
| `tlx.async_load_wait_group(n)` | `ttg.async_wait {num = n}` | `s_waitcnt vmcnt(n x loads per group)`. A group of 2 loads with `n = 5` gives `vmcnt(10)`. |
| `tlx.local_load` of an MFMA operand | `ttg.local_load` | `ds_read_b128` (or `ds_read_b64`). A narrower read than the layout allows can mean a bank-conflict-avoidance fallback. |
| `tlx.warp_pipeline_stage(name, priority=p)` | stage regions | `s_setprio p` at each stage entry, `s_barrier` between stages |
| `tl.dot_scaled(..., "e4m3", ...)` on gfx950 | `tt.dot_scaled` | `v_mfma_f32_16x16x128_f8f6f4` or `v_mfma_f32_32x32x64_f8f6f4` |

## Read these facts first
- `.vgpr_count`, `.agpr_count`, `; Occupancy: N` (waves per SIMD), `; ScratchSize:` (spill bytes).
- The LDS bytes: `metadata.shared` of the compiled kernel.
- The count of `v_mfma` per K step, and the `ds_read` and `buffer_load ... lds` per MFMA.
- Each `s_waitcnt vmcnt(N)` in the loop. `vmcnt(0)` after the only copy means that no copy overlaps the math.

## Time it
- `rocprofv3 --kernel-trace --stats -d <dir> -o <name> -- python3 driver.py --bench-mode` gives the per-kernel
  duration. Keep profiled times apart from unprofiled benchmark times.
- `rocprofv3 --list-avail` lists the counters on this GPU. Choose the LDS bank-conflict and MFMA-busy counters from
  that list, and compare them before and after one change.
