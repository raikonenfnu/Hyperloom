"""Muse Spark Ulysses QKV + gate projection on FP8 rows: the target KernelForge optimizes.

``fp8_prefill_gemm`` has the signature and the contract of SGLang's
``sglang.kernels.ops.gemm.fp8_prefill_gemm.fp8_prefill_gemm``:
``out = (xq * xs[:, None]) @ (wq * ws[:, None]).T`` in BF16, with FP8 e4m3 activation rows ``xq`` [M, K],
their FP32 row scales ``xs`` [M], and ``fp8_weight = (wq [N, K] FP8 e4m3, ws [N] FP32)``.
The gfx950 specialization uses TLX. Other inputs use aiter's CK a8w8 row-wise GEMM.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import tlx
from aiter import gemm_a8w8_CK


@triton.jit
def _read_operand(view, rows: tl.constexpr, layout: tl.constexpr, transpose: tl.constexpr = False):
    swizzle: tl.constexpr = tlx.swizzled_shared_layout_encoding(
        16, 2, 8, [1, 0], 1, [1, 1], [1, 1], [1, 0]
    )
    view = tlx.local_reinterpret(view, tl.float8e4nv, (rows, 128), layout=swizzle)
    if transpose:
        view = tlx.local_trans(view)
    return tlx.local_load(view, layout=layout)


@triton.jit
def _k_offsets(rows, K: tl.constexpr):
    # The copies write linear rows. Permuting their source offsets gives
    # the LDS view used by the MFMA reads its 16-byte XOR swizzle.
    kk = tl.arange(0, 128)
    phase = ((tl.arange(0, rows.shape[0]) // 2) % 8) * 16
    offsets = rows[:, None] * K + (kk[None, :] ^ phase[:, None])
    return tl.max_contiguous(tl.multiple_of(offsets, (1, 16)), (1, 16))


@triton.jit
def _store_projection_tile(acc, XS, WS, Out, rows, cols, M: tl.constexpr, N: tl.constexpr):
    x_scale = tl.load(XS + rows, rows < M, other=0.0)
    w_scale = tl.load(WS + cols)
    result = (acc * w_scale[:, None] * x_scale[None, :]).to(tl.bfloat16).T
    tl.store(Out + rows[:, None] * N + cols[None, :], result, rows[:, None] < M)


@triton.jit
def _qkv_projection(X, W, XS, WS, Out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    # Use the LDS and interwave pipeline pattern from TLX ops mm_fp8.
    # Compute W @ X.T in two column blocks and transpose the stores.
    mma: tl.constexpr = tlx.amd_mfma_layout(4, [16, 16, 128], False, [2, 4])
    dot_w: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=16)
    dot_x: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=16)
    linear: tl.constexpr = tlx.swizzled_shared_layout_encoding(
        1, 1, 1, [1, 0], 1, [1, 1], [1, 1], [1, 0]
    )
    # Two K tiles of prefetch for X and the 128-column W block, and one
    # for the other 64 columns. The three rings occupy 160 KiB of LDS.
    x_ring = tlx.local_alloc((256, 128), tl.float8e4nv, 3, layout=linear)
    w_ring = tlx.local_alloc((128, 128), tl.float8e4nv, 3, layout=linear)
    tail_ring = tlx.local_alloc((64, 128), tl.float8e4nv, 2, layout=linear)

    pid = tl.program_id(0)
    rows = (pid // (N // 192)) * 256 + tl.arange(0, 256)
    col0 = (pid % (N // 192)) * 192
    x_off = _k_offsets(tl.minimum(rows, M - 1), K)
    w_off = _k_offsets(tl.arange(0, 128), K)
    tail_off = _k_offsets(tl.arange(0, 64), K)
    w_base = W + col0 * K
    tail_base = w_base + 128 * K
    acc = tlx.zeros((128, 256), tl.float32, layout=mma)
    tail_acc = tlx.zeros((64, 256), tl.float32, layout=mma)

    tlx.buffer_load_to_local(x_ring[0], X, x_off)
    tlx.buffer_load_to_local(w_ring[0], w_base, w_off)
    tlx.buffer_load_to_local(tail_ring[0], tail_base, tail_off)
    tlx.async_load_commit_group()
    tlx.buffer_load_to_local(x_ring[1], X + 128, x_off)
    tlx.buffer_load_to_local(w_ring[1], w_base + 128, w_off)
    tlx.async_load_commit_group()

    K_TILES: tl.constexpr = K // 128
    PIPELINED_TILES: tl.constexpr = ((K_TILES - 2) // 6) * 6
    tlx.async_load_wait_group(1)
    # Both ring indices repeat every six steps, so all LDS slots are static.
    for k0 in tl.range(0, PIPELINED_TILES, 6, num_stages=1):
        for step in tl.static_range(6):
            k = k0 + step
            with tlx.warp_pipeline_stage("prefetch_and_tail", priority=1):
                x = _read_operand(x_ring[step % 3], 256, dot_x, True)
                tail = _read_operand(tail_ring[step % 2], 64, dot_w)
                tlx.buffer_load_to_local(tail_ring[(step + 1) % 2], tail_base + (k + 1) * 128, tail_off)
                tlx.async_load_commit_group()
                kk = (k + 2) * 128
                tlx.buffer_load_to_local(x_ring[(step + 2) % 3], X + kk, x_off)
                tlx.buffer_load_to_local(w_ring[(step + 2) % 3], w_base + kk, w_off)
                tlx.async_load_commit_group()
                # The wide read uses the current slot. Scheduling it after
                # the prefetch lets the narrow dot start before it completes.
                w = _read_operand(w_ring[step % 3], 128, dot_w)
                tail_acc = tl.dot_scaled(tail, None, "e4m3", x, None, "e4m3", tail_acc)
            # The newest group contains X and wide W for k+2. Wait here so
            # both wave groups finish the copies for k+1 before its LDS reads.
            tlx.async_load_wait_group(1)
            with tlx.warp_pipeline_stage("wide_mfma", priority=0):
                acc = tl.dot_scaled(w, None, "e4m3", x, None, "e4m3", acc)

    # Drain the rings without issuing copies past the end of K.
    for k in tl.static_range(PIPELINED_TILES, K_TILES):
        tlx.async_load_wait_group(min(1, K_TILES - 1 - k))
        x = _read_operand(x_ring[k % 3], 256, dot_x, True)
        w = _read_operand(w_ring[k % 3], 128, dot_w)
        tail = _read_operand(tail_ring[k % 2], 64, dot_w)
        if k < K_TILES - 1:
            tlx.buffer_load_to_local(tail_ring[(k + 1) % 2], tail_base + (k + 1) * 128, tail_off)
            tlx.async_load_commit_group()
        if k < K_TILES - 2:
            kk = (k + 2) * 128
            tlx.buffer_load_to_local(x_ring[(k + 2) % 3], X + kk, x_off)
            tlx.buffer_load_to_local(w_ring[(k + 2) % 3], w_base + kk, w_off)
            tlx.async_load_commit_group()
        tail_acc = tl.dot_scaled(tail, None, "e4m3", x, None, "e4m3", tail_acc)
        acc = tl.dot_scaled(w, None, "e4m3", x, None, "e4m3", acc)

    _store_projection_tile(acc, XS, WS, Out, rows, col0 + tl.arange(0, 128), M, N)
    _store_projection_tile(tail_acc, XS, WS, Out, rows, col0 + 128 + tl.arange(0, 64), M, N)


def fp8_prefill_gemm(xq: torch.Tensor, xs: torch.Tensor, fp8_weight) -> torch.Tensor:
    """Return ``(xq * xs[:, None]) @ (wq * ws[:, None]).T`` as BF16 [M, N]."""
    wq, ws = fp8_weight
    if (
        xq.shape == (2032, 8192)
        and wq.shape == (18432, 8192)
        and xq.dtype == wq.dtype == torch.float8_e4m3fn
        and xs.dtype == ws.dtype == torch.float32
        and xs.numel() == 2032
        and ws.numel() == 18432
        and torch.version.hip is not None
        and xq.device.type == "cuda"
        and xq.device.index == torch.cuda.current_device()
        and all(t.device == xq.device and t.is_contiguous() for t in (xq, xs, wq, ws))
        and xq.data_ptr() % 16 == 0
        and wq.data_ptr() % 16 == 0
        and torch.cuda.get_device_properties(xq.device).gcnArchName.split(":")[0] == "gfx950"
    ):
        m, k = xq.shape
        n = wq.shape[0]
        out = torch.empty((m, n), device=xq.device, dtype=torch.bfloat16)
        grid = (triton.cdiv(m, 256) * (n // 192),)
        _qkv_projection[grid](xq, wq, xs, ws, out, m, n, k, num_warps=8, num_stages=1)
        return out
    return gemm_a8w8_CK(xq, wq, xs.view(-1, 1), ws.view(-1, 1), bias=None, dtype=torch.bfloat16)
