"""Measurement driver for the forge-loop TLX FP8 GEMM example."""

from __future__ import annotations

import argparse
import math
import sys

import torch

from graph_harness import cuda_graph_bench
from fp8_gemm_kernel import fp8_gemm

# Driver-owned scored cases: (M, N, K). The first is the prefill q/k/v/gate projection of Muse Spark at TP8
# (one 2032-row call of a 32512-token chunk); the second is a decode-sized M.
_CASES = (
    (2032, 18432, 8192),
    (256, 18432, 8192),
)

# Fixed seed so every full-suite invocation builds identical inputs.
_SEED = 0


def _case_id(m: int, n: int, k: int) -> str:
    """Return the opaque token emitted by benchmark mode."""
    return f"M{m}_N{n}_K{k}"


def _make_inputs(m: int, n: int, k: int, device: str) -> tuple[torch.Tensor, ...]:
    """Build E4M3 operands (B is [N, K]) and positive FP32 per-row and per-column scales."""
    torch.manual_seed(_SEED)
    a = torch.randn(m, k, device=device).clamp(-4, 4).to(torch.float8_e4m3fn)
    b = torch.randn(n, k, device=device).clamp(-4, 4).to(torch.float8_e4m3fn)
    a_scale = torch.rand(m, device=device) * 0.02 + 0.01
    b_scale = torch.rand(n, device=device) * 0.02 + 0.01
    return a, a_scale, b, b_scale


def _reference(a: torch.Tensor, a_scale: torch.Tensor, b: torch.Tensor, b_scale: torch.Tensor) -> torch.Tensor:
    return ((a.float() @ b.float().T) * a_scale[:, None] * b_scale[None, :]).to(torch.bfloat16)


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
        inputs = _make_inputs(*case, device)
        out = fp8_gemm(*inputs)
        ref = _reference(*inputs)
        snr = _snr_db(ref, out)
        passed = torch.allclose(out.float(), ref.float(), atol=0.05, rtol=2e-2)
        snr_values.append(snr)
        allclose_values.append(bool(passed))
        print(f"case_snr: {_case_id(*case)} {snr:.2f}")
        print(f"case_allclose: {_case_id(*case)} {passed}")
    print(f"SNR: {min(snr_values):.2f} dB")
    print(f"allclose_diagnostic: {all(allclose_values)}")
    return 0


def _run_bench(case: tuple[int, int, int], warmup: int, iters: int, device: str) -> int:
    # Static inputs allocated once; the graph harness replays the op on the same memory so it times GPU execution,
    # not host launch overhead.
    inputs = _make_inputs(*case, device)
    ref = _reference(*inputs)

    # fp8_gemm(...) allocates and returns its own output, so there is no external buffer to hand the harness.
    captured: dict = {}

    def step() -> None:
        captured["out"] = fp8_gemm(*inputs)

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
    print(f"case_ms: {_case_id(*case)} {times[len(times) // 2]:.6f}")
    return 0


def _run_profile(case: tuple[int, int, int], device: str) -> int:
    """Warm the target, then expose only its dispatches to the profiler."""
    inputs = _make_inputs(*case, device)
    for _ in range(3):
        fp8_gemm(*inputs)
    torch.cuda.synchronize()
    for _ in range(3):
        fp8_gemm(*inputs)
    torch.cuda.synchronize()
    return 0


def _run_bench_suite(warmup: int, iters: int, device: str) -> int:
    for case in _CASES:
        result = _run_bench(case, warmup, iters, device)
        if result != 0:
            return result
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="forge-loop TLX FP8 GEMM example driver")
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
