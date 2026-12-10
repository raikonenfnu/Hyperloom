---
title: MXFP4 routed MoE (A4W4 and A16W4) on TLX — authoring card
kind: sota_card
operator: moe_mxfp4
backend: tlx
gens: [gfx950, gfx1250]
dtypes: [mxfp4, bf16]
regimes: [prefill, decode]
status: experimental
updated: 2026-12-09
sources:
  - https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/moe_mxfp
---

# MXFP4 routed MoE × TLX

## TL;DR
Port `moe_mxfp/gfx950.py` for A4W4 (MXFP4 activations and weights) and `moe_mxfp/gfx950_a16w4.py` for A16W4
(BF16 activations, MXFP4 weights). Both read the Quark checkpoint layout. Both are HIP-graph capturable.

## Reference kernels (fbtriton 7d363b28, `third_party/tlx/ops/kernels/`)
| File | Arch | What it runs |
|---|---|---|
| `moe_mxfp/gfx950.py` `moe_mxfp4` | gfx950 | W4A4. The kernel quantizes the activations to MXFP4 before each GEMM. Both GEMMs use `tl.dot_scaled` on the CDNA4 scaled MFMA. Stage-1 fuses SiLU and the MXFP4 requantization of its output. |
| `moe_mxfp/gfx950_a16w4.py` `moe_mxfp4_a16w4` | gfx950 | A16W4. `tl.dot_scaled` with a BF16 left operand upcasts the weight tile to BF16 and runs the BF16 MFMA. |
| `moe_mxfp/gfx950_a16w4_decode.py` | gfx950 | The A16W4 decode engine: weights go straight to registers, with a 16-byte load per lane, permlane swaps and `v_cvt_scalef32_pk_bf16_fp4`. Same bits as the A16W4 GEMM. `moe_mxfp4_a16w4` selects it by token count. |
| `moe_mxfp/gfx1250.py` | gfx1250 | A16W4 with TDM-pipelined grouped GEMMs. The weights stay packed in LDS and decode with `tlx.amd_scaled_upcast_fp4`. |
| `moe_mxfp/gfx1250_w4a4.py`, `gfx1250_w4a4_decode.py` | gfx1250 | W4A4 on the native scaled FP4 WMMA. |
| `fused/moe_mxfp4_sort_quant/gfx950.py`, `fused/moe_router_topk_align/gfx950.py` | gfx950 | The routing and quantization pre-passes. |

## Contract
| Item | Value |
|---|---|
| Entry | `moe_mxfp4(x, topk_weights, topk_ids, w13, w13_scale, w2, w2_scale, expert_start=0, post_norm_weight=None, post_norm_eps=1e-6, post_norm_gain=0.0, out=None, cfg=None, num_experts=None, natural_weights=False, ...)` |
| `w13` | uint8 `[E, 2I, K/2]`, gate rows first in the natural (Quark) layout |
| `w13_scale` | uint8 E8M0 `[E, 2I, K/32]` |
| `w2`, `w2_scale` | uint8 `[E, H, I/2]` and `[E, H, I/32]` |
| Activation quantization (A4W4) | E2M1 with one E8M0 scale per 32 along K |
| Output | BF16. The finalize applies the optional per-expert post-norm and the routing-weighted sum. |
| Constraints | The reduction dim must be a multiple of 512. Rows must be a multiple of the engine's row block. |

## Configs and knobs
- A4W4 `pick_config(num_valid, num_experts)` keys on rows per expert, `T * topk / E`. The authors measured
  the cutoffs at H = I = 4096 on MI350X.
  - `<= 16` rows → `BLOCK_M=32, WN=8`
  - `<= 64` rows → `BLOCK_M=128, QUAD`
  - `<= 160` rows → `BLOCK_M=64, SORTED`
  - more rows → `BLOCK_M=96, SORTED, WPE=2`
- A16W4 `pick_config(num_valid)` keys on routed-slot count: `BLOCK_M=16` up to 2048 slots, then 32, 64, 128.
- Pass a config dict as `cfg` to pin an engine.

## Port steps for this operator
1. Match the task's weight layout. With `natural_weights=True`, A4W4 reads the natural Quark weights and takes
   only the scales from `prepare_w13_scales` and `prepare_w2_scales`. Do the scale preparation once, outside
   the timed call, if the task contract allows a load-time step.
2. Match the routing inputs. The task's `topk_ids` and `topk_weights` must give the same alignment as the
   reference's block alignment. Port the alignment kernel too, or the scored path calls an incumbent.
3. Match the rounding points. A16W4 rounds the stage-1 output to BF16 between the GEMMs. A4W4 requantizes it to
   MXFP4. Compare with the incumbent's rounding before you judge an SNR difference.

## Forge examples
The forge-loop examples `tlx-moe-mxfp4-prefill-forge-loop` and `tlx-moe-mxfp4-decode-forge-loop` are in `src/kernelforge/examples/`.
Each one starts from a PyTorch v0 and asks for a port of the reference kernel in this card. Its driver
makes synthetic inputs and compares the output with an independent reference.

## Pitfalls
- A16W4 and A4W4 have different numerics. Do not compare an A16W4 port with an A4W4 incumbent as a correctness
  reference without a looser tolerance and a note.
- The cutoffs come from 32 and 64 local experts at H = I = 4096. Check them at the task's expert count.
- gfx1250 code uses TDM descriptors and 32-lane waves. Do not port it to gfx950.
