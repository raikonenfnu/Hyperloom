# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The scored-path rule: the cases a candidate is scored on may launch only its backend's JIT languages.

A backend in ``SCORED_PATH_LANGUAGES`` gets two checks before a KEEP. The source check rejects a TLX import in a
backend that does not allow TLX. The launch check runs the driver's bench once with a tracer on its PYTHONPATH. The
tracer records only what the public functions of the kernel module launch, so the driver's own inputs and reference
do not count. A JIT kernel in another language, or a device kernel that no JIT function of the candidate launched
(a library or framework op), breaks the rule.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from kernelforge.evaluation.benchmark.runner import BenchRun, bench_wallclock
from kernelforge.kernel_backends.constants import SCORED_PATH_LANGUAGES, TLX_IMPORT_MARKERS

TRACE_ENV = "FORGE_SCORED_PATH_TRACE"
MODULE_ENV = "FORGE_SCORED_PATH_MODULE"
_TRACER_DIR = Path(__file__).with_name("scored_path_tracer")
# Device kernels that only copy or fill memory, or that PyTorch launches for tensor glue. They are not a library
# or framework implementation of the operator.
_GLUE_KERNEL_MARKERS = ("at::native::", "memcpy", "memset")

_REJECTION = (
    "Scored-path rule ({backend} backend): the scored cases may launch only {languages} kernels that your source "
    "defines. Call library and framework kernels (FlyDSL, aiter, CK, hipBLASLt, SGLang ops) only on a guarded "
    "fallback that the scored cases do not take. This candidate breaks the rule: {findings}. Replace these "
    "calls on the scored path, or move them behind the fallback guard."
)


class ScoredPathTraceError(RuntimeError):
    """The bench run did not leave a launch trace to judge."""


@dataclass(frozen=True)
class LaunchTrace:
    """What one bench run launched: the JIT functions with their language flags, and every device kernel name."""

    jit: dict[str, dict[str, bool]]
    kernels: list[str]


def jit_language(flags: dict[str, bool]) -> str:
    """The language of one launched JIT function, from the flags the tracer recorded."""
    if flags.get("gluon"):
        return "gluon"
    return "tlx" if flags.get("tlx") else "triton"


def trace_violations(trace: LaunchTrace, allowed: frozenset[str]) -> list[str]:
    """The launches in ``trace`` that break the rule for a backend allowing ``allowed`` languages."""
    found = [
        f"`{name}` is a {jit_language(flags)} kernel"
        for name, flags in sorted(trace.jit.items())
        if jit_language(flags) not in allowed
    ]
    found += [
        f"`{kernel}` is not a kernel that your source defines"
        for kernel in trace.kernels
        if kernel not in trace.jit and not any(marker in kernel.lower() for marker in _GLUE_KERNEL_MARKERS)
    ]
    return found


def source_violations(sources: list[Path], allowed: frozenset[str]) -> list[str]:
    """The candidate sources that import TLX when the backend does not allow it."""
    if "tlx" in allowed:
        return []
    return [
        f"`{path.name}` imports TLX"
        for path in sources
        if path.is_file() and any(marker in path.read_text(errors="replace") for marker in TLX_IMPORT_MARKERS)
    ]


async def trace_bench(driver_script: str, kernel_file: Path, *, timeout_sec: int) -> LaunchTrace:
    """Run the driver's bench once under the tracer and return what the kernel module's public entry launched."""
    with tempfile.TemporaryDirectory(prefix="forge-scored-path-") as scratch:
        out_path = Path(scratch) / "trace.json"
        python_path = os.pathsep.join(entry for entry in (str(_TRACER_DIR), os.environ.get("PYTHONPATH", "")) if entry)
        run = BenchRun(
            driver_script,
            warmup_iters=1,
            bench_iters=1,
            env={"PYTHONPATH": python_path, TRACE_ENV: str(out_path), MODULE_ENV: kernel_file.stem},
        )
        result = await bench_wallclock(run, timeout_sec=timeout_sec)
        # A crashed run can still leave a trace, and an empty one would pass the audit.
        if not result.get("success"):
            raise ScoredPathTraceError("the bench run failed")
        if not out_path.is_file():
            raise ScoredPathTraceError("the tracer wrote no output")
        try:
            data = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ScoredPathTraceError(f"unreadable trace: {exc}") from exc
    if not data["entry_calls"]:
        raise ScoredPathTraceError(f"no eager call of a public function of `{kernel_file.name}` was traced")
    return LaunchTrace(jit=data["jit"], kernels=data["kernels"])


async def audit_scored_path(
    kernel_backend: str, *, driver_script: str, kernel_file: Path, sources: list[Path], timeout_sec: int
) -> str:
    """The message for the agent when the candidate breaks the scored-path rule, else ``""``.

    ``kernel_file`` is the module whose public functions are the scored entry. ``sources`` are all the candidate
    sources the source check reads. A backend without a rule always passes. A bench run that leaves no trace fails
    the audit: an unverified scored path is not a KEEP.
    """
    allowed = SCORED_PATH_LANGUAGES.get(kernel_backend)
    if allowed is None:
        return ""
    findings = source_violations(sources, allowed)
    try:
        findings += trace_violations(await trace_bench(driver_script, kernel_file, timeout_sec=timeout_sec), allowed)
    except ScoredPathTraceError as exc:
        findings.append(f"the audit could not trace the bench run ({exc})")
    if not findings:
        return ""
    return _REJECTION.format(
        backend=kernel_backend, languages=" and ".join(sorted(allowed)), findings=", ".join(findings)
    )
