"""Measurement driver for the forge-loop TLX MXFP4 MoE decode example."""

from __future__ import annotations

import argparse
import math
import sys

import torch

from graph_harness import cuda_graph_bench
from moe_kernel import moe_mxfp4

# Driver-owned scored cases: (tokens,). 8 and 16 tokens are one and two requests of an 8-token verify step.
_CASES = (
    (8,),
    (16,),
)


def _case_id(case) -> str:
    """Return the opaque token emitted by benchmark mode."""
    return f"T{case[0]}"


# Fixed seed so every full-suite invocation builds identical inputs.
_SEED = 0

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


_EXPERTS = 32
_TOPK = 8
_HIDDEN = 4096
_INTER = 4096


def _quantize_weights(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack FP32 ``w`` [..., K] into MXFP4 uint8 [..., K/2] and E8M0 uint8 [..., K/32]."""
    groups = w.reshape(*w.shape[:-1], -1, 32)
    amax = groups.abs().amax(-1).clamp(min=2.0**-126)
    exp = torch.floor(torch.log2(amax)) - 2
    scaled = (groups.abs() / torch.exp2(exp)[..., None]).clamp(max=6.0)
    grid = torch.tensor(_E2M1, device=w.device)
    code = (scaled[..., None] - grid).abs().argmin(-1) + 8 * (groups < 0).long()
    code = code.reshape(*w.shape[:-1], -1).to(torch.uint8)
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    return packed, (exp + 127).to(torch.uint8)


def _make_inputs(case, device: str):
    """Build BF16 tokens, top-k routing over the local experts and MXFP4 expert weights."""
    (tokens,) = case
    torch.manual_seed(_SEED)
    x = torch.randn(tokens, _HIDDEN, device=device, dtype=torch.bfloat16)
    topk_ids = torch.stack([torch.randperm(_EXPERTS, device=device)[:_TOPK] for _ in range(tokens)]).to(torch.int32)
    topk_weights = torch.rand(tokens, _TOPK, device=device).softmax(-1)
    w13, w13_scale = _quantize_weights(torch.randn(_EXPERTS, 2 * _INTER, _HIDDEN, device=device) * 0.02)
    w2, w2_scale = _quantize_weights(torch.randn(_EXPERTS, _HIDDEN, _INTER, device=device) * 0.02)
    return x, topk_weights, topk_ids, w13, w13_scale, w2, w2_scale


def _reference(x, topk_weights, topk_ids, w13, w13_scale, w2, w2_scale):
    """One routed slot group per expert, in FP32, with the A4W4 rounding points."""
    out = torch.zeros(x.shape[0], _HIDDEN, device=x.device)
    xq = mxfp4_fake_quant(x)
    for e in range(_EXPERTS):
        rows, slots = torch.nonzero(topk_ids == e, as_tuple=True)
        if rows.numel() == 0:
            continue
        gate_up = xq[rows] @ mxfp4_dequant(w13[e], w13_scale[e]).T
        act = mxfp4_fake_quant(torch.nn.functional.silu(gate_up[:, :_INTER]) * gate_up[:, _INTER:])
        out.index_add_(0, rows, topk_weights[rows, slots, None] * (act @ mxfp4_dequant(w2[e], w2_scale[e]).T))
    return out.bfloat16()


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
        out = moe_mxfp4(*inputs)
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

    # moe_mxfp4(...) allocates and returns its own output, so there is no external buffer to hand the harness.
    captured: dict = {}

    def step() -> None:
        captured["out"] = moe_mxfp4(*inputs)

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
        moe_mxfp4(*inputs)
    torch.cuda.synchronize()
    for _ in range(3):
        moe_mxfp4(*inputs)
    torch.cuda.synchronize()
    return 0


def _run_bench_suite(warmup: int, iters: int, device: str) -> int:
    for case in _CASES:
        result = _run_bench(case, warmup, iters, device)
        if result != 0:
            return result
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="forge-loop TLX MXFP4 MoE decode example driver")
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
