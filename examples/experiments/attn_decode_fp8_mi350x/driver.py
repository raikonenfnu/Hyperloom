"""Measurement driver for the Muse Spark FP8-KV target-verify attention problem."""

from __future__ import annotations

import argparse
import math
import sys

import torch
from sglang.kernels.ops.attention.muse_verify_flydsl import gqa_verify_flydsl
from sglang.kernels.ops.attention.swa_verify_splitkv import swa_verify_splitkv
from sglang.kernels.ops.attention.verify_reduce_norm_gate import verify_reduce_norm_gate

from graph_harness import cuda_graph_bench
from kernel import verify_attention

# Driver-owned scored cases: (id, window, KV lengths before the 8 verify tokens). window 0 = full-attention layer,
# 2047 = sliding-window layer. Per TP8 rank: 16 query heads, 2 KV heads, head_dim 64.
_CASES = (
    ("full_b1", 0, (50000,)),
    ("swa_b1", 2047, (50000,)),
    ("full_b2", 0, (50000, 50240)),
    ("swa_b2", 2047, (50000, 50240)),
)

# Fixed seed so every full-suite invocation builds identical inputs.
_SEED = 0
_QL, _H, _KVH, _D, _PAGE = 8, 16, 2, 64, 16
# Per-layer KV pool sizes of the profiled server (TP0 log). The full pool is past 2^31 bytes, so the FlyDSL kernel
# takes its 64-bit address path, as in serving.
_POOL_TOKENS = {0: 19161648, 2047: 3832320}
_MAX_PAGES = 1048576 // _PAGE  # page-table width: context_len / page size
_QK_SCALE = 5.4730064863875  # qk_scale_factor: q = rmsnorm(q) * qk_scale_factor
_SCALE = _D**-0.5
_EPS = 1e-5
# Calls per graph replay. One replay has ~5 us of fixed launch cost, about half of a sliding-layer call. Serving runs
# the 16 full / 46 sliding layers back to back in one graph, so the bench times 16 back-to-back calls and reports the
# time per call.
_CALLS = 16


def _make_inputs(window: int, seq_lens: tuple[int, ...], device: str) -> tuple:
    """Build the verify inputs: FP8 NHD paged KV on random pool pages, BF16 query and gate."""
    torch.manual_seed(_SEED)
    n, t = len(seq_lens), len(seq_lens) * _QL
    fp8 = torch.float8_e4m3fn
    pool_pages = _POOL_TOKENS[window] // _PAGE
    k_cache = torch.zeros(pool_pages, _PAGE, _KVH, _D, dtype=fp8, device=device)
    v_cache = torch.zeros_like(k_cache)
    seqused_k = torch.tensor(seq_lens, dtype=torch.int64, device=device) + _QL
    npages = [(s + _QL + _PAGE - 1) // _PAGE for s in seq_lens]
    pages = torch.randperm(pool_pages, device=device)[: sum(npages)].to(torch.int32)
    block_table = torch.zeros(n, _MAX_PAGES, dtype=torch.int32, device=device)
    start = 0
    for r, p in enumerate(npages):
        block_table[r, :p] = pages[start : start + p]
        start += p
    k_cache[pages.long()] = torch.randn(len(pages), _PAGE, _KVH, _D, device=device).to(fp8)
    v_cache[pages.long()] = torch.randn(len(pages), _PAGE, _KVH, _D, device=device).to(fp8)
    q = (torch.randn(t, _H, _D, device=device) * _QK_SCALE).to(torch.bfloat16)
    # The gate is the last slice of the fused [q | k | v | gate] projection, so it has the projection's row stride.
    qkv = torch.randn(t, 2 * _H * _D + 2 * _KVH * _D, device=device).to(torch.bfloat16)
    gate = qkv[:, -_H * _D :]
    cu_seqlens_q = torch.arange(0, (n + 1) * _QL, _QL, dtype=torch.int32, device=device)
    one = torch.ones(1, dtype=torch.float32, device=device)
    return q, k_cache, v_cache, seqused_k, block_table, cu_seqlens_q, gate, one, one, window


def _incumbent(q, k_cache, v_cache, seqused_k, block_table, cu_seqlens_q, gate, k_descale, v_descale, window):
    """Frozen copy of the SGLang serving call (the baseline kernel.py)."""
    out = torch.empty((q.shape[0], q.shape[1] * _D), dtype=q.dtype, device=q.device)
    o = out.view(-1, q.shape[1], _D)
    if window == 0:
        state = gqa_verify_flydsl(
            q, k_cache, v_cache, o, seqused_k, block_table, _SCALE, k_descale, v_descale, defer_reduce=True,
        )  # fmt: skip
    else:
        state = swa_verify_splitkv(
            q, k_cache, v_cache, o, cu_seqlens_q, _QL, seqused_k, None, _SCALE, True, (window - 1, 0),
            block_table, 0, None, k_descale, v_descale, num_splits=16, defer_reduce=True,
        )  # fmt: skip
    return verify_reduce_norm_gate((*state, v_descale), out.shape, out.dtype, gate.unsqueeze(1), _EPS, None)


def _reference(q, k_cache, v_cache, seqused_k, block_table, cu_seqlens_q, gate, k_descale, v_descale, window):
    """FP32 torch reference: causal (and windowed) attention, BF16 rounding, RMSNorm, sigmoid gate."""
    outs = []
    for r, kv_len in enumerate(seqused_k.tolist()):
        pages = block_table[r, : (kv_len + _PAGE - 1) // _PAGE].long()
        k = (k_cache[pages].float().reshape(-1, _KVH, _D)[:kv_len] * k_descale).repeat_interleave(_H // _KVH, 1)
        v = (v_cache[pages].float().reshape(-1, _KVH, _D)[:kv_len] * v_descale).repeat_interleave(_H // _KVH, 1)
        s = torch.einsum("thd,lhd->htl", q[r * _QL : (r + 1) * _QL].float(), k) * _SCALE
        pos = torch.arange(kv_len - _QL, kv_len, device=q.device)[:, None]
        key = torch.arange(kv_len, device=q.device)[None, :]
        mask = (key <= pos) & ((key > pos - window) if window else True)
        s = s.masked_fill(~mask[None], float("-inf"))
        outs.append(torch.einsum("htl,lhd->thd", torch.softmax(s, -1), v))
    x = torch.cat(outs).to(torch.bfloat16).float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + _EPS)
    x = x * torch.sigmoid(gate.float().view(-1, _H, _D))
    return x.reshape(-1, _H * _D).to(torch.bfloat16)


def _snr_db(reference: torch.Tensor, test: torch.Tensor) -> float:
    """Signal-to-noise ratio in dB between the reference and the kernel output."""
    reference = reference.float()
    test = test.float()
    noise = test - reference
    signal_power = torch.mean(reference * reference).item()
    noise_power = torch.mean(noise * noise).item()
    if noise_power <= 0.0:
        return 100.0
    if signal_power <= 0.0:
        return 0.0
    return 10.0 * math.log10(signal_power / noise_power)


def _close(out: torch.Tensor, ref: torch.Tensor) -> bool:
    return torch.allclose(out.float(), ref.float(), atol=3e-2, rtol=3e-2)


def _run_correctness_suite(device: str) -> int:
    snr_values = []
    allclose_values = []
    for case_id, window, seq_lens in _CASES:
        inputs = _make_inputs(window, seq_lens, device)
        out = verify_attention(*inputs)
        ref = _reference(*inputs)
        incumbent = _incumbent(*inputs)
        snr = _snr_db(ref, out)
        passed = _close(out, incumbent)
        snr_values.append(snr)
        allclose_values.append(bool(passed))
        print(f"case_snr: {case_id} {snr:.2f}")
        print(f"case_snr_incumbent: {case_id} {_snr_db(incumbent, out):.2f}")
        print(f"case_allclose: {case_id} {passed}")
        del inputs
        torch.cuda.empty_cache()
    print(f"SNR: {min(snr_values):.2f} dB")
    print(f"allclose_diagnostic: {all(allclose_values)}")
    return 0


def _run_bench(case: tuple, warmup: int, iters: int, device: str) -> int:
    # Static inputs allocated once; the graph harness replays the op on the same memory so it times GPU execution,
    # not host launch overhead. wall_ms and case_ms are per call (replay time / _CALLS).
    case_id, window, seq_lens = case
    inputs = _make_inputs(window, seq_lens, device)
    ref = _incumbent(*inputs)

    # verify_attention allocates and returns its own output, so there is no external buffer to hand the harness.
    captured: dict = {}

    def step() -> None:
        for _ in range(_CALLS):
            captured["out"] = verify_attention(*inputs)

    result = cuda_graph_bench(
        step,
        warmup=warmup,
        iters=iters,
        dirty=lambda: captured["out"].zero_(),
        verify=lambda: _close(captured["out"], ref),
    )

    # Informational only (does not match forge's wall_ms/median_ms parser).
    print(f"# bench mode: {result['mode']}")
    times = sorted(t / _CALLS for t in result["times_ms"])
    for t in times:
        print(f"wall_ms: {t:.6f}")
    print(f"case_ms: {case_id} {times[len(times) // 2]:.6f}")
    del inputs
    torch.cuda.empty_cache()
    return 0


def _run_profile(case: tuple, device: str) -> int:
    """Warm the target, then expose only its dispatches to the profiler."""
    _, window, seq_lens = case
    inputs = _make_inputs(window, seq_lens, device)
    for _ in range(3):
        verify_attention(*inputs)
    torch.cuda.synchronize()
    for _ in range(3):
        verify_attention(*inputs)
    torch.cuda.synchronize()
    return 0


def _run_bench_suite(warmup: int, iters: int, device: str) -> int:
    for case in _CASES:
        result = _run_bench(case, warmup, iters, device)
        if result != 0:
            return result
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Muse Spark FP8-KV verify attention driver")
    parser.add_argument("--bench-mode", action="store_true", help="run the wall-clock benchmark")
    parser.add_argument("--profile-run", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    # Ignore any extra flags forge may append that this driver does not use.
    args, _unknown = parser.parse_known_args()

    if not torch.cuda.is_available():
        print("error: no GPU available (torch.cuda.is_available() is False)")
        return 1

    device = "cuda"
    if args.profile_run:
        return _run_profile(_CASES[0], device)

    if args.bench_mode:
        return _run_bench_suite(args.warmup, args.iters, device)
    return _run_correctness_suite(device)


if __name__ == "__main__":
    sys.exit(main())
