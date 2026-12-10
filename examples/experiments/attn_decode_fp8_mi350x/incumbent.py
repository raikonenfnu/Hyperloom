"""Muse Spark target-verify attention on the FP8 paged KV cache: the target KernelForge optimizes.

The baseline calls the SGLang incumbent exactly as serving calls it (aiter_backend._muse_verify_attention with the
verify merge deferred, then FusedRMSNormGate.forward_verify_partials):
  full layers:    gqa_verify_flydsl    -> int64->int32 copy, muse_verify_fly, _reduce_norm_gate
  sliding layers: swa_verify_splitkv   -> _swa_verify_partials, _reduce_norm_gate
"""

from __future__ import annotations

import torch
from sglang.kernels.ops.attention.muse_verify_flydsl import gqa_verify_flydsl
from sglang.kernels.ops.attention.swa_verify_splitkv import swa_verify_splitkv
from sglang.kernels.ops.attention.verify_reduce_norm_gate import verify_reduce_norm_gate

QL = 8  # verify tokens per request
HEAD_DIM = 64
SOFTMAX_SCALE = HEAD_DIM**-0.5
NORM_EPS = 1e-5  # rms_norm_eps of the weightless output norm
WINDOW = 2047  # sliding layers: window_size (2046, 0), 2047 keys per query including itself


def verify_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seqused_k: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    gate: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    window: int,
) -> torch.Tensor:
    """Return ``sigmoid(gate) * rmsnorm(attention)`` as ``[T, H * 64]`` BF16.

    q [T, H, 64] BF16 (T = 8 * requests), k_cache / v_cache [pages, 16, KVH, 64] float8_e4m3fn (NHD pages),
    seqused_k [n] int64 (KV length including the 8 verify tokens), block_table [n, max_pages] int32,
    cu_seqlens_q [n + 1] int32, gate [T, H * 64] BF16 (a strided view of the QKV-gate projection),
    k_descale / v_descale [1] FP32, window 0 (full layer) or 2047 (sliding layer).
    """
    out = torch.empty((q.shape[0], q.shape[1] * HEAD_DIM), dtype=q.dtype, device=q.device)
    o = out.view(-1, q.shape[1], HEAD_DIM)
    if window == 0:
        state = gqa_verify_flydsl(
            q, k_cache, v_cache, o, seqused_k, block_table, SOFTMAX_SCALE, k_descale, v_descale, defer_reduce=True,
        )  # fmt: skip
    else:
        state = swa_verify_splitkv(
            q, k_cache, v_cache, o, cu_seqlens_q, QL, seqused_k, None, SOFTMAX_SCALE, True, (window - 1, 0),
            block_table, 0, None, k_descale, v_descale, num_splits=16, defer_reduce=True,
        )  # fmt: skip
    return verify_reduce_norm_gate((*state, v_descale), out.shape, out.dtype, gate.unsqueeze(1), NORM_EPS, None)
