# Program: optimize the TLX BF16 GEMM kernel

**GPU**: gfx950 (AMD Instinct CDNA4) — adjust `--gpu-target` to your hardware
**Backend**: tlx

## Objective

Optimize `gemm` in `gemm_kernel.py` for maximum throughput on the target GPU. Keep the result correct. The
loop gates correctness on an SNR threshold (30 dB) before it benchmarks a change.

## What the kernel does

Row-major BF16 `C = A @ B` with an FP32 accumulator, one program per 128x128 output tile.

It is written in **TLX**: a `@triton.jit` kernel that also calls `triton.language.extra.tlx`. TLX makes
the LDS buffers, the async copies from global memory to LDS and the wait groups explicit source.

The baseline is a **v0**. It copies each K tile into LDS with `tlx.async_load` and then waits for that copy
before the MFMAs. Nothing overlaps.

## Optimization ideas (not prescriptions — measure everything)

In the order of the TLX step ladder:

- **Tile and launch config.** Block sizes and `num_warps` at each scored shape.
- **Prefetch.** Issue the copies for later K tiles before the MFMAs of the current tile, and wait with a
  non-zero `async_load_wait_group` count.
- **Warp-pipeline stages.** Split the loop body into an "mfma" stage and a "mem" stage with
  `tlx.warp_pipeline_stage`, and give the "mem" stage the higher priority.
- **Program order.** Group programs along M, and keep neighbor tiles on one XCD.

Read `languages/tlx/skills/optimize/tlx_levers/reference_kernels.md` first. The gfx950 warp-pipeline GEMM
tutorial it names is the complete form of these steps. Read `.../forge_integration.md` before your first
edit.

The two scored cases behave differently. `M=256` has few output tiles and does not fill the GPU.
`M=N=K=4096` is MFMA bound. The score is the equal-weight mean of the per-case speedups.

## Modification rules

1. Keep the public `gemm(a, b)` signature. The driver imports it.
2. Keep the kernel in the Triton/TLX toolchain.
3. Do NOT edit `driver.py` or `graph_harness.py`. They are the measurement surface, and the loop blocks
   edits to them. The benchmark runs under HIP graph capture, so the kernel must stay capture-safe: no
   host syncs and no host branch on a device value.
4. Change the tracked file. Do not create a new file. A KEEP commits tracked edits only, unless the
   campaign names a new file with `--commit-new-path`.
5. Run the driver yourself before you finish. The loop then runs a canonical correctness and benchmark
   pass and keeps the change only if it is correct and faster than the current best.
