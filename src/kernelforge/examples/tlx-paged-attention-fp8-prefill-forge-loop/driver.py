"""Measurement driver for the forge-loop TLX FP8 paged attention prefill example."""

from __future__ import annotations

import argparse
import math
import sys

import torch

from graph_harness import cuda_graph_bench
from paged_attention_kernel import paged_attention

# Driver-owned scored cases: (q_lens, ctx_lens) per sequence. Each sequence's queries are the last q_len of its
# context, as in chunked prefill with a cached prefix.
_CASES = (
    ((1024, 512), (4096, 2048)),
    ((2048,), (2048,)),
)


def _case_id(case) -> str:
    """Return the opaque token emitted by benchmark mode."""
    q_lens, ctx_lens = case
    return f"B{len(q_lens)}_Q{max(q_lens)}_C{max(ctx_lens)}"


# Fixed seed so every full-suite invocation builds identical inputs.
_SEED = 0

_HEAD_DIM = 64
_Q_HEADS = 16
_KV_HEADS = 2
_PAGE = 16


def _make_inputs(case, device: str):
    """Build one paged FP8 KV cache and packed BF16 queries for ``case``."""
    q_lens, ctx_lens = case
    torch.manual_seed(_SEED)
    pages_per_seq = [(ctx + _PAGE - 1) // _PAGE for ctx in ctx_lens]
    num_blocks = sum(pages_per_seq) + 4
    key_cache = (torch.randn(num_blocks, _PAGE, _KV_HEADS, _HEAD_DIM, device=device) * 2).to(torch.float8_e4m3fn)
    value_cache = (torch.randn(num_blocks, _PAGE, _KV_HEADS, _HEAD_DIM, device=device) * 2).to(torch.float8_e4m3fn)
    perm = torch.randperm(num_blocks, device=device).to(torch.int32)
    block_tables = torch.zeros(len(ctx_lens), max(pages_per_seq), device=device, dtype=torch.int32)
    start = 0
    for b, n in enumerate(pages_per_seq):
        block_tables[b, :n] = perm[start : start + n]
        start += n
    query = torch.randn(sum(q_lens), _Q_HEADS, _HEAD_DIM, device=device, dtype=torch.bfloat16)
    cu = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], device=device, dtype=torch.int32)
    ctx = torch.tensor(ctx_lens, device=device, dtype=torch.int32)
    k_scale = torch.tensor([0.05], device=device)
    v_scale = torch.tensor([0.04], device=device)
    return (
        query,
        key_cache,
        value_cache,
        k_scale,
        v_scale,
        cu,
        ctx,
        block_tables,
        max(q_lens),
        max(ctx_lens),
        _HEAD_DIM**-0.5,
    )


def _reference(query, key_cache, value_cache, k_scale, v_scale, cu, ctx, block_tables, _max_q, _max_ctx, sm_scale):
    """One sequence at a time, in FP32, with the same masking rule."""
    out = torch.empty_like(query)
    group = _Q_HEADS // _KV_HEADS
    for b in range(ctx.numel()):
        q0, q1, n = int(cu[b]), int(cu[b + 1]), int(ctx[b])
        pages = block_tables[b, : (n + _PAGE - 1) // _PAGE].long()
        k = (key_cache[pages].reshape(-1, _KV_HEADS, _HEAD_DIM)[:n].float() * k_scale).repeat_interleave(group, 1)
        v = (value_cache[pages].reshape(-1, _KV_HEADS, _HEAD_DIM)[:n].float() * v_scale).repeat_interleave(group, 1)
        scores = torch.einsum("qhd,khd->hqk", query[q0:q1].float(), k) * sm_scale
        last = torch.arange(q1 - q0, device=query.device)[:, None] + (n - (q1 - q0))
        scores = scores.masked_fill(torch.arange(n, device=query.device)[None, :] > last, float("-inf"))
        out[q0:q1] = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v).to(query.dtype)
    return out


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


def _run_correctness_suite(device: str) -> int:
    snr_values = []
    allclose_values = []
    for case in _CASES:
        inputs = _make_inputs(case, device)
        out = paged_attention(*inputs)
        ref = _reference(*inputs)
        snr = _snr_db(ref, out)
        passed = torch.allclose(out.float(), ref.float(), atol=0.05, rtol=2e-2)
        snr_values.append(snr)
        allclose_values.append(bool(passed))
        print(f"case_snr: {_case_id(case)} {snr:.2f}")
        print(f"case_allclose: {_case_id(case)} {passed}")
    print(f"SNR: {min(snr_values):.2f} dB")
    print(f"allclose_diagnostic: {all(allclose_values)}")
    return 0


def _run_bench(case: tuple, warmup: int, iters: int, device: str) -> int:
    # Static inputs allocated once; the graph harness replays the op on the same memory so it times GPU execution,
    # not host launch overhead.
    inputs = _make_inputs(case, device)
    ref = _reference(*inputs)

    # paged_attention(...) allocates and returns its own output, so there is no external buffer to hand the harness.
    captured: dict = {}

    def step() -> None:
        captured["out"] = paged_attention(*inputs)

    result = cuda_graph_bench(
        step,
        warmup=warmup,
        iters=iters,
        dirty=lambda: captured["out"].zero_(),
        verify=lambda: torch.allclose(captured["out"].float(), ref.float(), atol=0.05, rtol=2e-2),
    )

    # Informational only (does not match forge's wall_ms/median_ms parser).
    print(f"# bench mode: {result['mode']}")
    for t in result["times_ms"]:
        print(f"wall_ms: {t:.6f}")
    times = sorted(result["times_ms"])
    print(f"case_ms: {_case_id(case)} {times[len(times) // 2]:.6f}")
    return 0


def _run_profile(case: tuple, device: str) -> int:
    """Warm the target, then expose only its dispatches to the profiler."""
    inputs = _make_inputs(case, device)
    for _ in range(3):
        paged_attention(*inputs)
    torch.cuda.synchronize()
    for _ in range(3):
        paged_attention(*inputs)
    torch.cuda.synchronize()
    return 0


def _run_bench_suite(warmup: int, iters: int, device: str) -> int:
    for case in _CASES:
        result = _run_bench(case, warmup, iters, device)
        if result != 0:
            return result
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="forge-loop TLX FP8 paged attention prefill example driver")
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
        return _run_profile(_CASES[-1], device)

    if args.bench_mode:
        return _run_bench_suite(args.warmup, args.iters, device)
    return _run_correctness_suite(device)


if __name__ == "__main__":
    sys.exit(main())
