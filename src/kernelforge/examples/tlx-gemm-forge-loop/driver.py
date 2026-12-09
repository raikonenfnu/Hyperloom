"""Measurement driver for the forge-loop TLX GEMM example."""

from __future__ import annotations

import argparse
import math
import sys

import torch

from graph_harness import cuda_graph_bench
from gemm_kernel import gemm

# Driver-owned scored cases: (M, N, K) of a row-major BF16 GEMM.
_CASES = (
    (256, 8192, 8192),
    (4096, 4096, 4096),
)

# Fixed seed so every full-suite invocation builds identical inputs.
_SEED = 0


def _case_id(m: int, n: int, k: int) -> str:
    """Return the opaque token emitted by benchmark mode."""
    return f"M{m}_N{n}_K{k}"


def _make_inputs(m: int, n: int, k: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the GEMM operands."""
    torch.manual_seed(_SEED)
    a = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    b = torch.randn(k, n, device=device, dtype=torch.bfloat16)
    return a, b


def _reference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.float() @ b.float()).to(a.dtype)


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
        a, b = _make_inputs(*case, device)
        out = gemm(a, b)
        ref = _reference(a, b)
        snr = _snr_db(ref, out)
        passed = torch.allclose(out.float(), ref.float(), atol=1.0, rtol=2e-2)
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
    a, b = _make_inputs(*case, device)
    ref = _reference(a, b)

    # gemm(a, b) allocates and returns its own output, so there is no external buffer to hand the harness.
    captured: dict = {}

    def step() -> None:
        captured["out"] = gemm(a, b)

    result = cuda_graph_bench(
        step,
        warmup=warmup,
        iters=iters,
        dirty=lambda: captured["out"].zero_(),
        verify=lambda: torch.allclose(captured["out"].float(), ref.float(), atol=1.0, rtol=2e-2),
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
    a, b = _make_inputs(*case, device)
    for _ in range(3):
        gemm(a, b)
    torch.cuda.synchronize()
    for _ in range(3):
        gemm(a, b)
    torch.cuda.synchronize()
    return 0


def _run_bench_suite(warmup: int, iters: int, device: str) -> int:
    for case in _CASES:
        result = _run_bench(case, warmup, iters, device)
        if result != 0:
            return result
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="forge-loop TLX GEMM example driver")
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
