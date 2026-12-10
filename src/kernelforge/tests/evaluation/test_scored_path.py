# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The scored-path rule: per-backend languages, the source check, the launch check and the tracer."""

import asyncio
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from kernelforge.evaluation import scored_path
from kernelforge.evaluation.scored_path import (
    LaunchTrace,
    ScoredPathTraceError,
    audit_scored_path,
    source_violations,
    trace_violations,
)
from kernelforge.kernel_backends.constants import SCORED_PATH_LANGUAGES

TRITON = SCORED_PATH_LANGUAGES["triton"]
TLX = SCORED_PATH_LANGUAGES["tlx"]
KERNEL = Path("kernel.py")


def _trace(jit, kernels=()):
    return LaunchTrace(jit=jit, kernels=[*jit, *kernels])


class TestTraceViolations:
    def test_triton_backend_accepts_triton_and_gluon(self):
        trace = _trace({"gemm": {"gluon": False, "tlx": False}, "attn": {"gluon": True, "tlx": False}})
        assert trace_violations(trace, TRITON) == []

    def test_triton_backend_rejects_a_tlx_kernel(self):
        trace = _trace({"moe": {"gluon": False, "tlx": True}})
        assert trace_violations(trace, TRITON) == ["`moe` is a tlx kernel"]

    def test_tlx_backend_accepts_tlx_and_plain_triton_helpers(self):
        trace = _trace({"moe": {"gluon": False, "tlx": True}, "align": {"gluon": False, "tlx": False}})
        assert trace_violations(trace, TLX) == []

    def test_tlx_backend_rejects_a_gluon_kernel(self):
        assert trace_violations(_trace({"attn": {"gluon": True, "tlx": False}}), TLX) == ["`attn` is a gluon kernel"]

    @pytest.mark.parametrize("allowed", [TRITON, TLX])
    def test_a_library_kernel_on_the_scored_path_is_rejected(self, allowed):
        trace = _trace({}, ["Cijk_Alik_Bljk_BBS_BH_MT256x256x64", "flydsl_moe_stage1"])
        assert trace_violations(trace, allowed) == [
            "`Cijk_Alik_Bljk_BBS_BH_MT256x256x64` is not a kernel that your source defines",
            "`flydsl_moe_stage1` is not a kernel that your source defines",
        ]

    def test_pytorch_glue_and_memory_kernels_are_allowed(self):
        trace = _trace({}, ["void at::native::vectorized_elementwise_kernel<4>", "Memset (Device)", "Memcpy DtoD"])
        assert trace_violations(trace, TRITON) == []


class TestSourceViolations:
    def test_a_tlx_import_breaks_the_triton_rule(self, tmp_path):
        kernel = tmp_path / "kernel.py"
        kernel.write_text("import triton.language.extra.tlx as tlx\n")
        assert source_violations([kernel], TRITON) == ["`kernel.py` imports TLX"]

    def test_the_tlx_backend_has_no_source_rule(self, tmp_path):
        kernel = tmp_path / "kernel.py"
        kernel.write_text("import triton.language.extra.tlx as tlx\n")
        assert source_violations([kernel], TLX) == []


class TestAudit:
    def test_a_backend_without_a_rule_passes_without_a_trace(self, monkeypatch):
        async def unexpected(*_args, **_kwargs):
            raise AssertionError("traced a backend without a rule")

        monkeypatch.setattr(scored_path, "trace_bench", unexpected)
        assert (
            asyncio.run(
                audit_scored_path("flydsl", driver_script="d.py", kernel_file=KERNEL, sources=[], timeout_sec=1)
            )
            == ""
        )

    def test_a_missing_trace_fails_the_audit(self, monkeypatch):
        async def no_trace(*_args, **_kwargs):
            raise ScoredPathTraceError("the bench run failed")

        monkeypatch.setattr(scored_path, "trace_bench", no_trace)
        message = asyncio.run(
            audit_scored_path("tlx", driver_script="d.py", kernel_file=KERNEL, sources=[], timeout_sec=1)
        )
        assert "could not trace the bench run (the bench run failed)" in message

    def test_a_violation_names_the_rule_and_the_kernel(self, monkeypatch):
        async def library_trace(*_args, **_kwargs):
            return _trace({}, ["ck_moe_stage1"])

        monkeypatch.setattr(scored_path, "trace_bench", library_trace)
        message = asyncio.run(
            audit_scored_path("tlx", driver_script="d.py", kernel_file=KERNEL, sources=[], timeout_sec=1)
        )
        assert message.startswith("Scored-path rule (tlx backend): the scored cases may launch only tlx and triton")
        assert "`ck_moe_stage1` is not a kernel that your source defines" in message
        assert "guarded fallback" in message


_STUB_TRITON = """
class JITFunction:
    def __init__(self, fn, src, gluon=False):
        self.fn, self.src, self._gluon = fn, src, gluon
    def is_gluon(self):
        return self._gluon
    def run(self, *args, **kwargs):
        import torch
        torch._launched.append(self.fn.__name__)
"""

# A profiler that sees only the launches inside its window, plus one library kernel that the entry also launches.
_STUB_TORCH = """
import types
_launched = []
class _Event:
    def __init__(self, name):
        self.name, self.device_type = name, "device"
class _Profile:
    def __init__(self, activities):
        pass
    def __enter__(self):
        self.start = len(_launched)
        return self
    def __exit__(self, *exc):
        self.names = _launched[self.start:] + ["Cijk_library_gemm"]
    def events(self):
        return [_Event(name) for name in self.names]
profiler = types.SimpleNamespace(profile=_Profile, ProfilerActivity=types.SimpleNamespace(CUDA="cuda"))
autograd = types.SimpleNamespace(DeviceType=types.SimpleNamespace(CUDA="device"))
cuda = types.SimpleNamespace(is_current_stream_capturing=lambda: False, synchronize=lambda: None)
"""

_KERNEL = """
from triton.runtime.jit import JITFunction
def _moe(): pass
def _helper(): pass
def entry():
    JITFunction(_moe, "x = tlx.local_alloc()").run()
    JITFunction(_helper, "x = tl.load()").run()
"""

_DRIVER = """
from triton.runtime.jit import JITFunction
from cand import entry
def _driver_reference(): pass
JITFunction(_driver_reference, "x = tl.load()").run()
entry()
entry()
"""


def test_the_tracer_records_only_the_entry_and_keeps_the_next_sitecustomize(tmp_path):
    stubs = tmp_path / "stubs"
    (stubs / "triton" / "runtime").mkdir(parents=True)
    for package in ("triton", "triton/runtime"):
        (stubs / package / "__init__.py").write_text("")
    (stubs / "triton" / "runtime" / "jit.py").write_text(textwrap.dedent(_STUB_TRITON))
    (stubs / "torch.py").write_text(textwrap.dedent(_STUB_TORCH))
    marker = tmp_path / "next_sitecustomize_ran"
    (stubs / "sitecustomize.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
    (tmp_path / "cand.py").write_text(textwrap.dedent(_KERNEL))
    driver = tmp_path / "driver.py"
    driver.write_text(textwrap.dedent(_DRIVER))
    out = tmp_path / "trace.json"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(scored_path._TRACER_DIR), str(stubs)]),
        scored_path.TRACE_ENV: str(out),
        scored_path.MODULE_ENV: "cand",
    }

    subprocess.run([sys.executable, str(driver)], env=env, check=True, cwd=tmp_path)

    assert marker.exists()
    trace = json.loads(out.read_text())
    assert trace["jit"] == {"_moe": {"gluon": False, "tlx": True}, "_helper": {"gluon": False, "tlx": False}}
    assert trace["kernels"] == ["Cijk_library_gemm", "_helper", "_moe"]
    assert trace["entry_calls"] == 2
