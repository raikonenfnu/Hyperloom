# Program: TLX MXFP4 A4W4 MoE prefill

**GPU**: gfx950 (AMD Instinct CDNA4) — adjust `--gpu-target` to your hardware
**Backend**: tlx

## Objective

Make `moe_mxfp4` in `moe_kernel.py` fast on the scored cases. Keep the result correct. The loop gates correctness on an
SNR threshold (30 dB) before it benchmarks a change.

## What the kernel does

MXFP4 W4A4 routed MoE: 32 local experts, top-8 routing, hidden size 4096, expert intermediate size 4096. Activations round to MXFP4 before each expert GEMM, and the stage-1 output rounds to MXFP4 again. Weights use the Quark natural layout.

The baseline is a **PyTorch v0**. It is correct, but its device kernels are PyTorch and library kernels. The
scored-path rule of the `tlx` backend keeps a candidate only when the scored cases launch TLX kernels and plain
`@triton.jit` helpers that this file defines. Keep a PyTorch path only as a guarded fallback that the scored cases
do not take.

## Route

1. Read the operator card `operators/moe_mxfp4/tlx.md` in the TLX knowledge base, and `port_recipe.md`.
2. Port the TLX ops reference kernel `moe_mxfp/gfx950.py` (facebookexperimental/triton,
   `third_party/tlx/ops/kernels/`) into this file. Copy the code. Do not import it at runtime.
3. Pin the reference's config for each scored case first. Tune after the port is correct.

The gfx1250 variants are `moe_mxfp/gfx1250_w4a4.py` and `moe_mxfp/gfx1250_w4a4_decode.py`.
