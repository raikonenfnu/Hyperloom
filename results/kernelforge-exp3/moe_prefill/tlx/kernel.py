"""MXFP4 prefill experts using native scaled MFMA on gfx950.

The packed GEMM layouts and double-buffered activation pipeline are adapted
from fbtriton's TLX MoE reference (7d363b28, moe_mxfp/gfx950.py).
"""

from __future__ import annotations

import types

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from sglang.srt.rocm_muse_spark import mxfp4_moe


def prepare_weights(w13: torch.Tensor, w13_scale: torch.Tensor, w2: torch.Tensor,
                    w2_scale: torch.Tensor) -> types.SimpleNamespace:
    """Pack the Quark checkpoint's byte payloads and E8M0 scales once at load time."""
    experts = types.SimpleNamespace(
        w13_weight=w13, w13_weight_scale=w13_scale, w2_weight=w2, w2_weight_scale=w2_scale,
        num_local_experts=w13.shape[0], expert_hidden_size=w2.shape[1], intermediate_size=w2.shape[2] * 2,
        tlx_weights=None,
    )
    if (
        w13.shape == (32, 8192, 2048) and w2.shape == (32, 4096, 2048)
        and w13_scale.shape == (32, 8192, 128) and w2_scale.shape == (32, 4096, 128)
        and all(w.dtype == torch.uint8 for w in (w13, w13_scale, w2, w2_scale))
        and w13.is_cuda
        and getattr(torch.cuda.get_device_properties(w13.device), "gcnArchName", "").startswith("gfx950")
    ):
        experts.tlx_weights = (
            _pack_weights(_pack_gate_rows(w13), _pack_gate_rows(w13_scale)),
            _pack_weights(_pack_down_rows(w2), _pack_down_rows(w2_scale)),
        )
    else:
        mxfp4_moe.prepare_a4w4_weights(experts, keep_native=True)
    return experts


def moe_a4w4(a1: torch.Tensor, a1_scale: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor,
             weights: types.SimpleNamespace, local_start: int, norm_weight: torch.Tensor, eps: float,
             gain: float) -> torch.Tensor:
    """Return the finalized expert output [M, H] bf16 of this rank's experts.

    a1 fp4x2 [M, H/2] and a1_scale e8m0 [M, H/32] are the row-wise MXFP4 expert input. topk_ids int32 [M, 8]
    hold global expert ids (0..255) and topk_scores float32 [M, 8] the route weights. Only ids in
    [local_start, local_start + E) contribute.
    """
    packed_weights = getattr(weights, "tlx_weights", None)
    if (
        packed_weights is not None
        and topk_ids.ndim == 2 and topk_ids.shape[1] == 8
        and a1.shape == (topk_ids.shape[0], 2048) and a1_scale.shape == (topk_ids.shape[0], 128)
        and topk_scores.shape == topk_ids.shape
        and topk_ids.dtype == torch.int32 and topk_scores.dtype == torch.float32
        and norm_weight.shape == (4096,) and norm_weight.dtype == torch.bfloat16
        and a1.element_size() == 1 and a1_scale.element_size() == 1
        and all(t.is_contiguous() for t in (a1, a1_scale, topk_scores, topk_ids, norm_weight))
        and topk_ids.numel() <= 262144
    ):
        return _run_tlx(a1, a1_scale, topk_scores, topk_ids, packed_weights, local_start, norm_weight, eps, gain)
    if not hasattr(weights, "a4w4_weights"):
        # An activation shape outside the TLX dispatch still uses the native weights.
        weights = types.SimpleNamespace(**vars(weights))
        mxfp4_moe.prepare_a4w4_weights(weights, keep_native=True)
    return mxfp4_moe.run_a4w4(None, topk_scores, topk_ids, weights, local_start, norm_weight, eps, gain,
                              quantized=(a1, a1_scale))


@triton.jit
def _mxfp4_quant(x, BM: tl.constexpr, BN: tl.constexpr):
    """Requantize FP32 activations to E2M1 with one E8M0 scale per 32 values."""
    NG: tl.constexpr = BN // 32
    # Undo the bit permutation of the gate/up weight rows. In the native
    # accumulator each lane then owns 16 consecutive channels of a group.
    x = tl.reshape(x, (BM, NG, 2, 2, 2, 4))
    x = tl.reshape(tl.trans(x, (0, 1, 4, 3, 2, 5)), (BM, NG, 32))
    amax = tl.max(tl.abs(x), axis=2)
    # Use the incumbent's mantissa offset before extracting the biased exponent.
    bits = (amax.to(tl.int32, bitcast=True) + 0x400000).to(tl.uint32, bitcast=True)
    biased = ((bits >> 23) & 0xFF).to(tl.int32)
    scale = tl.maximum(biased - 2, 0).to(tl.uint8)
    # gfx950 scaled pack: x / 2^e rounded to E2M1 (RNE, saturating), two values per byte.
    sf = tl.where(scale == 0, 0x00400000, scale.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    lo, hi = tl.split(tl.reshape(x, (BM, NG, 16, 2)))
    q_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2)),
        stride=((64, 128, 256, 512, 1024, 8, 16, 32, 2048), (1, 2, 4, 4096)))
    lo = tlx.require_layout(lo, q_layout, pin=True)
    hi = tlx.require_layout(hi, q_layout, pin=True)
    e_lo, o_lo = tl.split(tl.reshape(lo, (BM, NG, 4, 2, 2)))
    e_hi, o_hi = tl.split(tl.reshape(hi, (BM, NG, 4, 2, 2)))
    lo0, lo2 = tl.split(e_lo)
    lo1, lo3 = tl.split(o_lo)
    hi0, hi2 = tl.split(e_hi)
    hi1, hi3 = tl.split(o_hi)
    # Select a different destination byte for each pair of FP4 values.
    packed = tl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_fp4_f32 $0, $1, $5, $9\n"
        "v_cvt_scalef32_pk_fp4_f32 $0, $2, $6, $9 op_sel:[0,0,1,0]\n"
        "v_cvt_scalef32_pk_fp4_f32 $0, $3, $7, $9 op_sel:[0,0,0,1]\n"
        "v_cvt_scalef32_pk_fp4_f32 $0, $4, $8, $9 op_sel:[0,0,1,1]",
        "=&v,v,v,v,v,v,v,v,v,v", [lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3, sf[:, :, None]],
        dtype=tl.uint32, is_pure=True, pack=1)
    lower, upper = tl.split(tl.reshape(packed, (BM, NG, 2, 2)))
    return lower.to(tl.uint64) | (upper.to(tl.uint64) << 32), scale


@triton.jit
def _silu(x):
    t = tl.inline_asm_elementwise("v_exp_f32 $0, $1", "=v,v", [x * -1.4426950408889634], dtype=tl.float32, is_pure=True,
                                  pack=1)
    r = tl.inline_asm_elementwise("v_rcp_f32 $0, $1", "=v,v", [1.0 + t], dtype=tl.float32, is_pure=True, pack=1)
    return x * r


def _pack_scales(scales: torch.Tensor) -> torch.Tensor:
    """Pack two K halves for each of two 128-row replicas into one dword per lane."""
    experts, rows, groups = scales.shape
    return (scales.reshape(experts, rows // 256, 2, 4, 32, groups // 4, 2, 2)
            .permute(0, 1, 5, 3, 7, 4, 2, 6).contiguous())


def _pack_weights(payload: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Place each K128 panel's E8M0 scales immediately after its FP4 payload."""
    experts, rows, _ = payload.shape
    panels = (experts, rows // 256, 32)
    return torch.cat((
        _shuffle_weights(payload).reshape(*panels, 256 * 64),
        _pack_scales(scales).reshape(*panels, 256 * 4),
    ), dim=-1)


@triton.jit
def _activation_scale_offset(row, group, CAP: tl.constexpr):
    # Pack two K halves for each of the two 64-row replicas in a tile.
    lane = row % 32 + group % 2 * 32
    warp_m = row % 64 // 32
    tile = group // 4 * (CAP * 4) + row // 128 * 512
    return tile + (warp_m * 64 + lane) * 4 + row // 64 % 2 * 2 + group // 2 % 2


@triton.jit
def _gemm(A, AS, B, C, CS, TileInfo, Total, CAP: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, GATE: tl.constexpr, FIRST_M: tl.constexpr = 0):
    columns: tl.constexpr = (8192 if GATE else 4096) // BN
    pid = tl.program_id(0) + FIRST_M * columns
    tiles = tl.load(Total) // BM
    if FIRST_M == 0:
        if pid < tiles * columns:
            _gemm_tile(A, AS, B, C, CS, TileInfo, pid, tiles, CAP, BM, BN, GATE)
    else:
        for work in range(pid, tiles * columns, tl.num_programs(0)):
            _gemm_tile(A, AS, B, C, CS, TileInfo, work, tiles, CAP, BM, BN, GATE)


@triton.jit
def _gemm_tile(A, AS, B, C, CS, TileInfo, work, tiles,
               CAP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, GATE: tl.constexpr):
    N: tl.constexpr = 8192 if GATE else 4096
    OUT_N: tl.constexpr = BN // 2 if GATE else BN
    columns: tl.constexpr = N // BN
    group_m: tl.constexpr = 8
    # Within each group of M tiles, keep a weight panel on the same XCD.
    base_m = work // (group_m * columns) * group_m
    local = work % (group_m * columns)
    width = tl.minimum(tiles - base_m, group_m)
    m = base_m + (local // 8) % width
    n = (local // 8) // width * 8 + local % 8
    descriptor = tl.load(TileInfo + m)
    expert = descriptor & 31
    row = m * BM + tl.arange(0, BM)
    valid = tl.arange(0, BM) < (descriptor >> 5)
    k = tl.arange(0, 64)
    col = tl.arange(0, BN)

    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4, instr_shape=[32, 32, 64], transposed=True, warps_per_cta=[2, 4])
    a_layout: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=16)
    b_layout: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=16)
    as_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2)),
        stride=((4, 8, 16, 32, 64, 128, 0, 0, 256), (1, 2)))
    bs_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2)),
        stride=((4, 8, 16, 32, 64, 128, 256, 512, 0), (1, 2)))
    copy_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2)),
        stride=((64, 128, 256, 512, 1024, 16, 32, 2048, 4096), (1, 2, 4, 8)))
    a_shared: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [[1024, 32]],
        [[0, 1], [0, 2], [0, 4], [0, 8], [1, 0], [2, 0], [4, 0], [8, 0],
         [16, 0], [0, 16], [0, 32], [32, 0], [64, 0]],
        [BM, 64])
    arow = tl.arange(0, BM)[:, None]
    if GATE:
        a_off = arow * 64 + k[None, :]
    else:
        # Gate/up writes the intermediate in 32-row, 16-byte fragments.
        a_off = (arow // 32 * 2048 + k[None, :] // 16 * 512
                 + arow % 32 * 16 + k[None, :] % 16)
    a_off = tlx.require_layout(a_off, copy_layout, pin=True)
    a_off = tl.max_contiguous(tl.multiple_of(a_off, (1, 16)), (1, 16))
    A = A + m * (BM * 2048)
    a_lds = tlx.local_alloc((BM, 64), tl.uint8, 2, layout=a_shared)
    b_copy_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2)),
        stride=((64, 128, 256, 512, 1024, 16, 32, 2048, 4096), (1, 2, 4, 8, 8192)))
    b_shared: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [[1024, 32]],
        [[0, 1], [0, 2], [0, 4], [0, 8], [1, 0], [2, 0], [4, 0], [8, 0],
         [16, 0], [0, 16], [0, 32], [32, 0], [64, 0], [128, 0]],
        [BN, 64])
    b_lds = tlx.local_alloc((BN, 64), tl.uint8, 3, layout=b_shared)
    b_offset = ((col[:, None] // 32) * 2048 + (k[None, :] // 16) * 512
                + (col[:, None] % 32) * 16 + k[None, :] % 16)
    b_offset = tlx.require_layout(b_offset, b_copy_layout, pin=True)
    b_offset = tl.max_contiguous(tl.multiple_of(b_offset, (1, 16)), (1, 16))
    B_STEP: tl.constexpr = BN * (64 + 4)
    b = B + (expert * columns + n) * (32 * B_STEP)
    replicas = tl.arange(0, 4)
    as_off = tlx.require_layout(tl.arange(0, 128)[:, None] * 4 + replicas[None, :], as_layout, pin=True)
    bs_off = tlx.require_layout(tl.arange(0, 256)[:, None] * 4 + replicas[None, :], bs_layout, pin=True)
    as_off = tl.max_contiguous(tl.multiple_of(as_off, (1, 4)), (1, 4))
    bs_off = tl.max_contiguous(tl.multiple_of(bs_off, (1, 4)), (1, 4))
    a_scale_mfma: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2)),
        stride=((4, 8, 16, 32, 64, 1, 0, 0, 128), (2, 256)))
    b_scale_mfma: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2)),
        stride=((4, 8, 16, 32, 64, 1, 128, 256, 0), (2, 512)))
    acc = tlx.zeros((BM, BN), tl.float32, layout=mma)

    # Weight copies start one panel ahead of activation copies. Waiting for
    # all but the newest weight group publishes both operands for this step.
    tlx.buffer_load_to_local(a_lds[0], A, a_off, contiguity=16)
    tlx.buffer_load_to_local(b_lds[0], b, b_offset, contiguity=16)
    tlx.async_load_commit_group()
    tlx.buffer_load_to_local(b_lds[1], b + B_STEP, b_offset, contiguity=16)
    tlx.async_load_commit_group()
    for pair in tl.range(16, loop_unroll_factor=1):
        for step in tl.static_range(2):
            ki = pair * 2 + step
            sa = tlx.buffer_load(AS + ki * (CAP * 4) + m * 512, as_off, contiguity=4)
            sb = tlx.buffer_load(b + ki * B_STEP + BN * 64, bs_off, contiguity=4)
            sa = tl.reshape(tl.trans(tl.reshape(sa, (2, 2, 32, 2, 2)), (3, 0, 2, 4, 1)), (BM, 4))
            sb = tl.reshape(tl.trans(tl.reshape(sb, (4, 2, 32, 2, 2)), (3, 0, 2, 4, 1)), (BN, 4))
            sa = tlx.require_layout(sa, a_scale_mfma, pin=True)
            sb = tlx.require_layout(sb, b_scale_mfma, pin=True)
            if ki < 31:
                tlx.async_load_wait_group(1)
            else:
                # The final step has no later weight group left in flight.
                tlx.async_load_wait_group(0)
            tl.debug_barrier()
            if ki < 31:
                tlx.buffer_load_to_local(a_lds[1 - step], A + (ki + 1) * (BM * 64), a_off, contiguity=16)
                tlx.async_load_commit_group()
            if ki < 30:
                tlx.buffer_load_to_local(b_lds[(ki + 2) % 3], b + (ki + 2) * B_STEP, b_offset, contiguity=16)
                tlx.async_load_commit_group()
            av = tlx.local_load(a_lds[step], layout=a_layout)
            bv = tlx.local_load(tlx.local_trans(b_lds[ki % 3]), layout=b_layout)
            acc = tl.dot_scaled(av, sa, "e2m1", bv, sb, "e2m1", acc)

    out_col = n * OUT_N + tl.arange(0, OUT_N)
    if GATE:
        # Undo the gate/up row permutation. Each wave owns one full
        # 32-column quantization group, including both gate and up.
        gate, up = tl.split(tl.trans(tl.reshape(acc, (BM, 2, OUT_N)), (0, 2, 1)))
        q, s = _mxfp4_quant(_silu(gate) * up, BM, OUT_N)
        # The two halves of each group occupy the two half-waves. Each lane
        # stores one eight-byte fragment for each of its two rows.
        lanes = tl.arange(0, BM * (OUT_N // 16))
        half = lanes // 32 % 2
        group = lanes // 64 % 4
        row_in_tile = lanes % 32 + lanes // 256 * 32
        q = tl.reshape(tl.trans(tl.reshape(q, (4, 32, 4, 2)), (0, 2, 3, 1)), (BM * (OUT_N // 16),))
        qbase = C + m * (BM * 2048) + n * (BM * 64)
        qoff = row_in_tile // 32 * 256 + group * 64 + row_in_tile % 32 * 2 + half
        tl.store(qbase.to(tl.pointer_type(tl.uint64)) + qoff, q)
        s = tl.broadcast_to(s[:, :, None], (BM, OUT_N // 32, 2))
        s = tl.reshape(tl.trans(tl.reshape(s, (4, 32, 4, 2)), (0, 2, 3, 1)), (BM * (OUT_N // 16),))
        so = _activation_scale_offset(m * BM + row_in_tile, n * (OUT_N // 32) + group, CAP)
        tl.store(CS + so, s, half == 0)
    else:
        row_store: tl.constexpr = tlx.layout(
            shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2)),
            stride=((8, 16, 32, 64, 128, 256, 512, 1024, 2048), (1, 2, 4, 4096, 8192, 16384)))
        offsets = tlx.require_layout(row[:, None] * 4096 + out_col[None, :], row_store)
        offsets = tl.max_contiguous(tl.multiple_of(offsets, (1, 8)), (1, 8))
        # Undo the packed weight row order before storing eight contiguous
        # columns per vector.
        values = tl.reshape(acc, (BM, BN // 16, 2, 2, 4))
        values = tl.reshape(tl.trans(values, (0, 1, 3, 2, 4)), (BM, BN))
        values = tlx.require_layout(values.to(tl.bfloat16), row_store, pin=True)
        keep = tlx.require_layout(tl.broadcast_to(valid[:, None], (BM, BN)), row_store)
        tl.store(C + offsets, values, keep)


def _shuffle_weights(w: torch.Tensor) -> torch.Tensor:
    """Pack [expert, N tile, K step] panels in 2 KiB blocks in MFMA lane order."""
    E, N, KP = w.shape
    assert N % 256 == 0 and KP % 64 == 0
    return (w.reshape(E, N // 256, 8, 32, KP // 64, 4, 16)
            .permute(0, 1, 4, 2, 5, 3, 6).contiguous())


def _pack_gate_rows(t: torch.Tensor) -> torch.Tensor:
    """Place gate and up on one wave, with consecutive groups of 16 per lane."""
    experts, rows, width = t.shape
    return (t.reshape(experts, 2, rows // 256, 4, 2, 2, 2, 4, width)
            .permute(0, 2, 1, 3, 6, 5, 4, 7, 8).reshape_as(t))


def _pack_down_rows(t: torch.Tensor) -> torch.Tensor:
    """Swap column-index bits 2 and 3 for vectorized BF16 output stores."""
    experts, rows, width = t.shape
    return t.reshape(experts, rows // 16, 2, 2, 4, width).permute(0, 1, 3, 2, 4, 5).reshape_as(t)


@triton.jit
def _route_count(Ids, Counts, N: tl.constexpr, START, CHUNK: tl.constexpr):
    chunk = tl.program_id(0)
    slot = chunk * CHUNK + tl.arange(0, CHUNK)
    expert = tl.load(Ids + slot, slot < N, other=-1) - START
    counts = tl.histogram(expert, 32, (slot < N) & (expert >= 0) & (expert < 32))
    tl.store(Counts + chunk * 32 + tl.arange(0, 32), counts)


@triton.jit
def _route_prefix(Counts, Prefix, ExpertBase, ExpertCount, Total, NC: tl.constexpr,
                  BC: tl.constexpr, BM: tl.constexpr):
    # Rank each chunk's routes within its expert, then pad the expert segments.
    chunk = tl.arange(0, BC)
    expert = tl.arange(0, 32)
    offset = chunk[:, None] * 32 + expert[None, :]
    count = tl.load(Counts + offset, chunk[:, None] < NC, other=0)
    tl.store(Prefix + offset, tl.cumsum(count, axis=0) - count, chunk[:, None] < NC)
    counts = tl.sum(count, axis=0)
    padded = tl.cdiv(counts, BM) * BM
    tl.store(ExpertBase + expert, tl.cumsum(padded, axis=0) - padded)
    tl.store(ExpertCount + expert, counts)
    tl.store(Total, tl.sum(padded, axis=0))


@triton.jit
def _count_run(left_expert, left_count, right_expert, right_count):
    return right_expert, tl.where(left_expert == right_expert, left_count + right_count, right_count)


@triton.jit
def _route_scatter(Ids, Prefix, ExpertBase, ExpertCount, Sorted, TileInfo, Position,
                   N: tl.constexpr, START, CHUNK: tl.constexpr, BM: tl.constexpr,
                   PAD: tl.constexpr):
    chunk = tl.program_id(0)
    lane = tl.arange(0, CHUNK)
    slot = chunk * CHUNK + lane
    expert = tl.load(Ids + slot, slot < N, other=-1) - START
    expert = tl.where((slot < N) & (expert >= 0) & (expert < 32), expert, 32)
    # Sorting by expert and slot keeps runs contiguous for the segmented scan.
    key = tl.sort(expert * CHUNK + lane, descending=False)
    group = key // CHUNK
    _, rank = tl.associative_scan((group, tl.full((CHUNK,), 1, tl.int32)), 0, _count_run)
    local = group < 32
    base = tl.load(ExpertBase + group, local, other=0)
    prefix = tl.load(Prefix + chunk * 32 + group, local, other=0)
    dst = base + prefix + rank - 1
    src = chunk * CHUNK + key % CHUNK
    tl.store(Sorted + dst, src, local)
    tl.store(Position + src, dst, local)

    if chunk < 32:
        expert_base = tl.load(ExpertBase + chunk)
        count = tl.load(ExpertCount + chunk)
        tiles = tl.cdiv(count, BM)
        pad = count + tl.arange(0, PAD)
        tl.store(Sorted + expert_base + pad, N, pad < tiles * BM)
        for first in range(0, tiles, 128):
            block = first + tl.arange(0, 128)
            valid_rows = tl.minimum(count - block * BM, BM)
            # Store the local expert ID in the low five bits.
            descriptor = chunk | (valid_rows << 5)
            tl.store(TileInfo + expert_base // BM + block, descriptor, block < tiles)


@triton.jit
def _gather_activations(A, Scale, PackedA, PackedScale, Sorted, Total, SLOTS: tl.constexpr,
                        BM: tl.constexpr, CAP: tl.constexpr):
    first = tl.program_id(0) * 16
    if first < tl.load(Total):
        r = first + tl.arange(0, 16)
        col = tl.arange(0, 2048)
        slot = tl.load(Sorted + r)
        token = slot // 8
        live = slot < SLOTS
        q = tl.load(A + token[:, None] * 2048 + col[None, :], live[:, None], other=0)
        tile = first // BM
        off = (tile * (BM * 2048) + col[None, :] // 64 * (BM * 64)
               + r[:, None] % BM * 64 + col[None, :] % 64)
        tl.store(PackedA + off, q)
        group = tl.arange(0, 128)
        scale = tl.load(Scale + token[:, None] * 128 + group[None, :], live[:, None], other=0)
        tl.store(PackedScale + _activation_scale_offset(r[:, None], group[None, :], CAP), scale)


@triton.jit
def _finalize(Y, Norm, Score, Ids, Position, Out, START, EPS, GAIN):
    token = tl.program_id(0)
    col = tl.arange(0, 4096)
    slot = tl.arange(0, 8)
    e = tl.load(Ids + token * 8 + slot) - START
    route_mask = tl.sum(tl.where((e >= 0) & (e < 32), 1 << slot, 0), axis=0)
    acc = tl.full((4096,), 0, tl.float32)
    if route_mask != 0:
        w = tl.load(Norm + col).to(tl.float32)
        scale = (w + GAIN).to(tl.bfloat16).to(tl.float32)
        while route_mask != 0:
            k = tl.inline_asm_elementwise("v_ffbl_b32 $0, $1", "=v,v", [route_mask],
                                          dtype=tl.int32, is_pure=True, pack=1)
            r = token * 8 + k
            p = tl.load(Position + r)
            score = tl.load(Score + r)
            y = tl.load(Y + p * 4096 + col).to(tl.float32)
            yv = (y * scale).to(tl.bfloat16).to(tl.float32)
            inv = tl.rsqrt(tl.sum(yv * yv, axis=0) * (1.0 / 4096) + EPS)
            acc += yv * (score * inv)
            route_mask &= route_mask - 1
    tl.store(Out + token * 4096 + col, acc.to(tl.bfloat16))


def _run_tlx(a1, a1_scale, scores, ids, weights, local_start, norm, eps, gain):
    tokens = ids.shape[0]
    device = ids.device
    out = torch.empty((tokens, 4096), device=device, dtype=torch.bfloat16)
    if tokens == 0:
        return out

    block_m = 128
    chunk = 1024
    slots = tokens * 8
    n_chunks = triton.cdiv(slots, chunk)
    n_blocks = triton.cdiv(slots + 32 * (block_m - 1), block_m)
    cap = n_blocks * block_m
    counts = torch.empty((n_chunks, 32), device=device, dtype=torch.int32)
    prefix = torch.empty_like(counts)
    base = torch.empty((32,), device=device, dtype=torch.int32)
    size = torch.empty_like(base)
    total = torch.empty((1,), device=device, dtype=torch.int32)
    sorted_slots = torch.empty((cap,), device=device, dtype=torch.int32)
    tile_info = torch.empty((n_blocks,), device=device, dtype=torch.int32)
    position = torch.empty((slots,), device=device, dtype=torch.int32)
    _route_count[(n_chunks,)](ids, counts, slots, local_start, chunk, num_warps=4)
    _route_prefix[(1,)](counts, prefix, base, size, total, n_chunks,
                         triton.next_power_of_2(n_chunks), block_m, num_warps=8)
    _route_scatter[(max(n_chunks, 32),)](
        ids, prefix, base, size, sorted_slots, tile_info, position,
        slots, local_start, chunk, block_m, triton.next_power_of_2(block_m), num_warps=4)

    packed_a = torch.empty((cap, 2048), device=device, dtype=torch.uint8)
    packed_scale = torch.empty((32, cap, 4), device=device, dtype=torch.uint8)
    intermediate = torch.empty((cap, 2048), device=device, dtype=torch.uint8)
    inter_scale = torch.empty_like(packed_scale)
    y = torch.empty((cap, 4096), device=device, dtype=torch.bfloat16)
    _gather_activations[(cap // 16,)](
        a1.view(torch.uint8), a1_scale.view(torch.uint8), packed_a, packed_scale,
        sorted_slots, total, slots, block_m, cap, num_warps=4)
    w13, w2 = weights
    # The primary grid covers up to 49,152 rows including expert padding.
    # A second launch strides over the remaining tiles using the device count.
    grid_m = min(n_blocks, 384)
    for gate, w, a, a_scale, c, c_scale in (
        (True, w13, packed_a, packed_scale, intermediate, inter_scale),
        (False, w2, intermediate, inter_scale, y, y),
    ):
        columns = 32 if gate else 16
        _gemm[(grid_m * columns,)](
            a, a_scale, w, c, c_scale, tile_info, total,
            cap, block_m, 256, gate, num_warps=8, num_stages=1, matrix_instr_nonkdim=32)
        if grid_m < n_blocks:
            _gemm[(768,)](
                a, a_scale, w, c, c_scale, tile_info, total,
                cap, block_m, 256, gate, grid_m,
                num_warps=8, num_stages=1, matrix_instr_nonkdim=32)
    _finalize[(tokens,)](y, norm, scores, ids, position, out, local_start, eps, gain, num_warps=4)
    return out
