# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""MXFP4 W4A4 routed MoE: the PyTorch v0 of the TLX MoE prefill example.

Each routed slot runs ``down(requant(silu(gate) * up))`` with ``[gate; up] = requant(x) @ w13[e]^T`` and adds it to
its token with the routing weight. ``requant`` rounds to MXFP4 (E2M1 with one E8M0 scale per 32 along K) and back,
which is what an A4W4 kernel feeds its scaled MFMAs. Weights use the Quark natural layout: ``w13`` uint8
``[E, 2I, K/2]`` (gate rows first, low nibble = even element) with E8M0 ``w13_scale`` ``[E, 2I, K/32]``, and ``w2``
uint8 ``[E, H, I/2]`` with ``w2_scale`` ``[E, H, I/32]``. This is the contract of the TLX ops kernel
``moe_mxfp/gfx950.py``.

The v0 dequantizes the weights once and caches them in FP32 (a load-time step), then runs one masked dense FP32
GEMM pair per expert. It reads no device value on the host, so the graph harness can capture it.
"""

import torch

# E2M1 magnitudes by 3-bit code; bit 3 of a code is the sign.
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Device copies of the code tables, made on the first (uncaptured) call: a host-to-device copy cannot be captured.
_TABLES: dict = {}


def _table(name: str, values: tuple, device) -> torch.Tensor:
    key = (name, str(device))
    if key not in _TABLES:
        _TABLES[key] = torch.tensor(values, device=device)
    return _TABLES[key]


def mxfp4_fake_quant(x: torch.Tensor) -> torch.Tensor:
    """Round ``x`` to MXFP4 along its last dim and back: E2M1 values, one E8M0 scale per 32 elements.

    The scale is 2^(floor(log2(amax)) - 2), so the group maximum maps into [4, 8) and saturates at 6. Values round
    to the nearest E2M1 magnitude.
    """
    shape = x.shape
    groups = x.float().reshape(*shape[:-1], shape[-1] // 32, 32)
    amax = groups.abs().amax(-1, keepdim=True).clamp(min=2.0**-126)
    scale = torch.exp2(torch.floor(torch.log2(amax)) - 2)
    grid = _table("e2m1", _E2M1, x.device)
    scaled = (groups.abs() / scale).clamp(max=6.0)
    nearest = grid[(scaled[..., None] - grid).abs().argmin(-1)]
    return (torch.sign(groups) * nearest * scale).reshape(shape)


def mxfp4_dequant(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """FP32 values of uint8 ``packed`` [..., K/2] (low nibble = even element) and E8M0 ``scales`` [..., K/32]."""
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(*packed.shape[:-1], -1).long()
    grid = _table("e2m1_signed", _E2M1 + tuple(-v for v in _E2M1), packed.device)
    values = grid[(codes & 7) + 8 * (codes >> 3)]
    exp = torch.exp2(scales.float() - 127.0).repeat_interleave(32, dim=-1)
    return values * exp


# One cached dequantization, with the packed tensor it came from. Holding that tensor keeps its memory from
# being reused by another weight tensor while the entry is in use.
_WEIGHT_CACHE: list = []


def moe_mxfp4(x, topk_weights, topk_ids, w13, w13_scale, w2, w2_scale) -> torch.Tensor:
    """Return the BF16 ``[T, H]`` MoE output for BF16 ``x`` ``[T, K]`` and ``topk_ids`` / ``topk_weights`` ``[T, k]``."""
    if not _WEIGHT_CACHE or _WEIGHT_CACHE[0] is not w13:
        _WEIGHT_CACHE[:] = [w13, mxfp4_dequant(w13, w13_scale), mxfp4_dequant(w2, w2_scale)]
    _, w13_f32, w2_f32 = _WEIGHT_CACHE
    num_experts, inter = w13.shape[0], w13.shape[1] // 2
    xq = mxfp4_fake_quant(x)
    out = torch.zeros(x.shape[0], w2.shape[1], device=x.device)
    for e in range(num_experts):
        weight = (topk_weights * (topk_ids == e)).sum(-1, keepdim=True).float()
        gate_up = xq @ w13_f32[e].T
        act = torch.nn.functional.silu(gate_up[:, :inter]) * gate_up[:, inter:]
        out += weight * (mxfp4_fake_quant(act) @ w2_f32[e].T)
    return out.bfloat16()
