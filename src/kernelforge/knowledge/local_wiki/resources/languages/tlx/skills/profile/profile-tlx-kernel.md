---
name: profile-tlx-kernel
description: >
  Measure and profile a TLX kernel on gfx950: time it with the forge driver, read the AMDGCN patterns of its
  async copies, wait groups and LDS reads, capture a rocprofv3 kernel trace, an ATT instruction trace and PMC
  counters, and run the shared analyzers on them. Use before and after each change to a TLX kernel.
---

# Profiling a TLX kernel

Source of truth: the uTLX plugin from triton-lang/triton-ext commit e02b02f56c2a on Triton release/3.9.x commit b7ddcf86c095, as installed in the run image.

A TLX kernel is a `@triton.jit` kernel. The profilers see one Triton dispatch with the name of the
`@triton.jit` function. This card gives only the TLX parts. The shared material is in
`local_knowledge/common_methodology/profiling/`:

| File | Use it for |
|---|---|
| `measure_protocol.md` | Warmup, repeats, noise band, same-session A/B |
| `measure_rocpc_workflow.md` | `rocpc_profile.py`, and how to write the command that you profile |
| `measure_triage.md`, `measure_roofline.md` | Classify the kernel: compute, bandwidth, occupancy or latency |
| `hotspot_analyzer.py` | Read an ATT dispatch directory: stall hotspots by instruction and source line, occupancy |
| `pmc_l2_analyzer.py` | Read PMC counter CSVs: L2 hit rate, 32-byte read fraction, over-fetch |
| `measure_bisect_regression.md` | Find the commit that made a kernel slower |

In the commands below, `<KB>` is the knowledge root, `<scratch>` is a directory outside the workspace, and
`<kernel>` is the name of the `@triton.jit` function.

## 1. Time it
The driver is the measurement. Use the driver command that your session names:
```bash
python3 driver.py                                                  # correctness, every scored case
python3 driver.py --warmup 3 --iters 20 --bench-mode               # case_ms per case, mean_ms
python3 driver.py --warmup 3 --iters 20 --bench-mode --bench-case <case_id>   # one case, if the driver supports it
```
- Follow `measure_protocol.md`. Compare two numbers only when they come from the same session.
- The first call of a TLX kernel compiles it, and a TLX compile takes seconds. The warmup must include that
  call. Each edit to the kernel source changes the cache key, so the first run after an edit compiles again.
- When a process imports the uTLX plugin (for example with `import triton.language.extra.tlx`), the plugin
  compiles every Triton kernel in that process with its own TTGIR stage. A plain Triton incumbent can give a
  different ISA in a process that imports TLX.
  Time the incumbent and the candidate with the same imports.
- Do not use profiled times as benchmark times. A profiler adds time to each dispatch.

## 2. Read the IR and the ISA
Without a GPU: `triton.compile(ASTSource(fn, signature, constexprs, attrs), target=GPUTarget("hip", "gfx950",
64), options=...)` returns the TTGIR in `.asm["ttgir"]` and the ISA in `.asm["amdgcn"]`. Use the real
constexprs and launch options of the entry (`num_warps`, `num_stages`, `matrix_instr_nonkdim`,
`waves_per_eu`). From a GPU run, use the dump variables in
`languages/triton/skills/optimize/triton_levers/triton_isa_check.md`.

Read these facts first:
- `.vgpr_count`, `.agpr_count`, `; Occupancy: N` (waves per SIMD), `; ScratchSize:` (spill bytes).
- The LDS bytes: `metadata.shared` of the compiled kernel.
- The count of `v_mfma` per K step, and the count of `ds_read` and direct-to-LDS loads per MFMA.
- Each `s_waitcnt vmcnt(N)` in the loop. `vmcnt(0)` after the only copy means that no copy overlaps the math.

## 3. What each TLX construct looks like
The uTLX plugin exports all the names in this table. `amd_sched_barrier` and `amd_iglp_opt` also exist, but
they emit no instruction. `amd_sched_group_barrier` does not exist. The call forms are in
`API_docs/language_api.md`.

| TLX source | TTGIR | AMDGCN (gfx950) |
|---|---|---|
| `tlx.local_alloc` | `ttg.local_alloc` | No instruction. Its bytes are in `metadata.shared`. |
| `tlx.async_load` | `ttg.async_copy_global_to_local`, or `amdg.buffer_load_to_local` after the buffer-op pass | `global_load_lds_dwordx4` or `buffer_load_dwordx4 ... lds` (16 bytes per lane, direct to LDS) |
| `tlx.buffer_load_to_local` | The same op as `tlx.async_load` on `base + offsets`. `amdg.buffer_load_to_local` only with `knobs.amd.use_buffer_ops`. | `buffer_load_dwordx4 ... lds` with `use_buffer_ops`, else `global_load_lds_dwordx4` |
| `tlx.async_load_commit_group` | `ttg.async_commit_group` | No instruction |
| `tlx.async_load_wait_group(n)` | `ttg.async_wait {num = n}` | `s_waitcnt vmcnt(n x loads per group)`. A group of 2 loads with `n = 5` gives `vmcnt(10)`. |
| `tlx.local_load` of an MFMA operand | `ttg.local_load` | `ds_read_b128` (or `ds_read_b64`). A narrower read than the layout allows can mean a bank-conflict-avoidance fallback. |
| `tlx.warp_pipeline_stage(name, priority=p)` | A `rocdl.sched.barrier` border marker after each stage, which the warp-pipeline pass consumes | `s_setprio p` at each stage entry, `s_barrier` between stages |
| `tlx.require_layout`, `tlx.local_load(..., layout=...)` with `tlx.amd_mfma_layout` or `tlx.dot_operand_layout` | `ttg.convert_layout`, which later passes remove where they can | `ds_write` plus `ds_read` around the MFMA if a conversion through LDS stays |
| `tl.dot_scaled(..., "e4m3", ...)` | `tt.dot_scaled` | `v_mfma_f32_16x16x128_f8f6f4` or `v_mfma_f32_32x32x64_f8f6f4` |

With the uTLX plugin on gfx950, Triton's block ping-pong schedule is on when async copy is on, and it runs
when `num_stages > 1`. Thus `s_setprio` and `s_barrier` in a uTLX kernel can come from the compiler, not from
the TLX source.

## 4. Kernel trace
Profile a command that launches the kernel on one scored case and little else (`measure_rocpc_workflow.md`,
"The command to profile"):
```bash
rocprofv3 --kernel-trace --stats -f csv -d <scratch>/trace -o tlx -- python3 <profile_cmd.py>
find <scratch>/trace -name '*_kernel_stats.csv' -o -name '*_kernel_trace.csv'
```
`-f csv` is necessary: the default output format is `rocpd`. The `*_kernel_trace.csv` file has one row per
dispatch with `Start_Timestamp`, `End_Timestamp`, `LDS_Block_Size`, `Scratch_Size`, `SGPR_Count` and
`Accum_VGPR_Count`. Compare these values with the ISA facts in section 2.

## 5. ATT instruction trace and hotspots
The ATT trace gives the stall cycles of each instruction on one CU:
```bash
rocprofv3 --att --kernel-trace -f csv --kernel-include-regex '<kernel>' --kernel-iteration-range '[2]' \
  -d <scratch>/att -o tlx -- python3 <profile_cmd.py>
find <scratch>/att -type d -name 'ui_output_agent_*_dispatch_*'          # <dispatch_dir>
python3 <KB>/common_methodology/profiling/hotspot_analyzer.py <dispatch_dir> --kernel <kernel> --topk 15 --mode both
python3 <KB>/common_methodology/profiling/hotspot_analyzer.py <dispatch_dir> --kernel <kernel> --topk 5 --mode src --detail
```
- Choose a dispatch after the compile. Make sure that the dispatch number is correct with the kernel trace.
- With `--kernel`, the analyzer reads the registers, LDS and SGPRs from the `*kernel_trace*.csv` file in
  the dispatch directory or in its parent. Without that row, it estimates the occupancy from the ISA only.
- If rocprofv3 prints `rocprof-trace-decoder library path not found`, the image has no ATT decoder. Use
  sections 2, 4 and 6.
- If the trace is empty, the selected CU did not receive a workgroup. Try a different `--att-target-cu`.
- Triton emits line information unless `TRITON_DISABLE_LINE_INFO=1`. Thus the source hotspots show the lines
  of the TLX kernel file.

Read the TLX hotspots like this:
- `VMEM-wait` on the `s_waitcnt vmcnt(N)` before the `ds_read` of a buffer slot: the async copy for that slot
  is not complete. Add a buffer slot, or issue the copy earlier. A direct-to-LDS copy is a VMEM operation,
  so its wait is `vmcnt`, not `lgkmcnt`.
- `LDS/SMEM-wait` after `ds_read`: the MFMA reads the `local_load` result too soon. Issue the reads for the next MFMA
  group earlier.
- `barrier` with high stall: one wave is late at each stage or wait boundary.
- `VMEM-load` on the direct-to-LDS loads: the VMEM queue is full.

The analyzer marks a kernel as gfx950 only when it finds a scaled or `f8f6f4` MFMA. For a gfx950 kernel
without these instructions (for example a BF16 GEMM), it reports gfx942 and uses 64 KB LDS for the LDS limit.
Calculate the LDS limit again with 160 KB.

## 6. PMC counters
PMC and ATT are different runs. Each `--pmc` run must fit in one hardware pass. Check a set before you use it:
```bash
rocprofv3-avail -d 0 pmc-check TCC_HIT_sum TCC_MISS_sum
rocprofv3 --pmc TCC_HIT_sum TCC_MISS_sum --kernel-include-regex '<kernel>' -f csv \
  -d <scratch>/pmc_l2 -o l2 -- python3 <profile_cmd.py>
rocprofv3 --pmc TCC_EA0_RDREQ_sum TCC_EA0_RDREQ_32B_sum TCC_EA0_RDREQ_DRAM_sum TCP_TCC_READ_REQ_sum \
  --kernel-include-regex '<kernel>' -f csv -d <scratch>/pmc_ea -o ea -- python3 <profile_cmd.py>
python3 <KB>/common_methodology/profiling/pmc_l2_analyzer.py \
  $(find <scratch>/pmc_l2 <scratch>/pmc_ea -name '*_counter_collection.csv') --kernel <kernel> --ideal-gb <GB>
```
- `--ideal-gb` is the minimum HBM read bytes of one dispatch, in GB. It gives the over-fetch ratio.
- The HBM byte estimate multiplies the `TCC_EA0_*` counters by `--ea-channels` (default 2). Use it as an
  estimate.
- The verdict lines of the analyzer are for a streaming decode kernel. For other kernels, read the numbers.
- For LDS bank conflicts, collect `SQ_LDS_BANK_CONFLICT` and `SQ_LDS_IDX_ACTIVE`. For MFMA use, collect
  `SQ_VALU_MFMA_BUSY_CYCLES` and `GRBM_GUI_ACTIVE`. Compare them before and after one change.
- `rocprofv3 --list-avail` lists the counters on this GPU.

## 7. Classify
For the speed-of-light and the roofline, run `python3 <KB>/common_methodology/profiling/rocpc_profile.py
[--roofline] [--kernel <index>] -- <command ...>` (`measure_rocpc_workflow.md`). Then classify with
`measure_triage.md`. Make one change, then do sections 1 and 2 again.
