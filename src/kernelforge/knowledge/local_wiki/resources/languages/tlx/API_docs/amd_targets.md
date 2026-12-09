---
title: AMD target facts for TLX kernels — gfx950 copy widths, LDS, scaled MFMA, FP4 upcast and gfx1250 differences
kind: api_reference
gens: [gfx950, gfx1250]
updated: 2026-12-09
sources:
  - https://pytorch.org/blog/tlx-ops-bridging-kernel-research-and-real-world-performance/
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels
---

# AMD target facts for TLX kernels

Read `../../../hardware/` for the full gfx950 numbers. This card gives only the facts that change a TLX
design decision.

## gfx950 (CDNA4, MI350X and MI355X)
- Wave64. 8 XCDs. A chiplet-aware program-id remap that keeps neighbor tiles on one XCD improves L2 reuse.
  The gfx950 GEMM tutorial remaps chunks of 8 program ids.
- LDS is 160 KiB per CU. A direct-to-LDS copy moves up to 128 bits per lane. On gfx942 it is 32 bits per
  lane and LDS is 64 KiB, so gfx942 kernels load operands to registers instead.
- Inter-wave pipeline: 8 waves in two groups of 4. Both groups run alternating "mfma" and "mem" stages,
  one stage apart. Give the "mem" stage the higher priority.
- A 256x256 FP32 accumulator over 8 waves uses 128 VGPRs per lane. Register pressure limits buffers and
  prefetch depth.
- Wait for the copies of a tile in every wave group before the barrier that ends the iteration. The
  leading group reads the next tile while the other group is still in its MFMA stage.

## Scaled MFMA and FP4 upcast
- The scaled MFMA is 16x16x128 for FP8, FP6 and FP4 operands. It takes E8M0 scales from 32-bit registers
  and selects one of four bytes with opSel. Store scales so that the four bytes of a lane are adjacent.
  Then one `ds_read_b32` replaces four byte reads and a permute.
- `tl.dot_scaled` with a BF16 left operand and an MXFP4 right operand upcasts the weight tile to BF16 in
  registers (`v_cvt_scalef32_pk_bf16_fp4`) and runs the BF16 MFMA. This is the A16W4 path.
- For a few tokens per expert, an A16W4 GEMM only streams weights. `tl.dot_scaled` stages the weight tile
  through LDS and spends about 21 VALU per MFMA on the upcast. The decode engine of the reference MoE
  loads 16 bytes per lane straight to registers, swaps lanes with two permlane operations, and upcasts
  exactly.
- No TF32 matrix instruction. FP32 MFMA runs at 1/16 of the BF16 rate. For an exact FP32 product with a
  BF16 input, split each FP32 weight into three BF16 terms and accumulate three BF16 MFMAs in FP32.

## FP8 numerics
- gfx950 uses OCP FP8 (`float8_e4m3fn`). gfx942 uses FNUZ. A wrong dialect gives plausible but wrong
  values.
- An FP8 KV cache uses a per-tensor dequant scale. Apply the scale to the scores and to the output, not to
  each element load, when the math allows it.

## gfx1250 (MI450) differences
- Wave32, and WMMA instead of MFMA. Use `tlx.amd_wmma_layout`, not `tlx.amd_mfma_layout`.
- The tensor data mover copies tiles with descriptors: `tlx.async_amd_descriptor_load`,
  `tlx.async_amd_descriptor_wait`.
- Workgroup clusters: `tlx.amd_cluster_arrive`, `tlx.amd_cluster_wait`.
- Most reference kernels have a `gfx1250*.py` file next to the `gfx950*.py` file. Start a gfx1250 port
  from the gfx1250 file.
- The Hyperloom arch profile has no gfx1250 entry. Confirm the wave size and the hardware facts on the
  machine.
