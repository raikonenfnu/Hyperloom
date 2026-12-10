# Program: TLX FP8 paged attention decode

**GPU**: gfx950 (AMD Instinct CDNA4) — adjust `--gpu-target` to your hardware
**Backend**: tlx

## Objective

Make `paged_attention` in `paged_attention_kernel.py` fast on the scored cases. Keep the result correct. The loop gates correctness on an
SNR threshold (30 dB) before it benchmarks a change.

## What the kernel does

FP8-KV paged attention decode over SGLang's page-major cache `(blocks, page, kv_heads, D)`. K and V each have one FP32 dequant scale. The shapes are GQA with 16 query heads and 2 KV heads, head dim 64 and page size 16.

The baseline is a **PyTorch v0**. It is correct, but its device kernels are PyTorch and library kernels. The
scored-path rule of the `tlx` backend keeps a candidate only when the scored cases launch TLX kernels and plain
`@triton.jit` helpers that this file defines. Keep a PyTorch path only as a guarded fallback that the scored cases
do not take.

## Route

1. Read the operator card `operators/paged_attention/tlx.md` in the TLX knowledge base, and `port_recipe.md`.
2. Port the TLX ops reference kernel `paged_attn/gfx950_decode.py` (facebookexperimental/triton,
   `third_party/tlx/ops/kernels/`) into this file. Copy the code. Do not import it at runtime.
3. Pin the reference's config for each scored case first. Tune after the port is correct.

The gfx1250 variants are `paged_attn/gfx1250_decode.py` (BF16 KV) and `paged_attn_fp8/gfx1250_decode.py`
(E4M3 KV with per-KV-head scales).
