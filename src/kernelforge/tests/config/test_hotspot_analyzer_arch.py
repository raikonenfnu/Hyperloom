# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The hotspot analyzer takes the GPU architecture from the run, not only from the kernel's MFMA mix."""

from __future__ import annotations

import importlib.util
from types import ModuleType, SimpleNamespace

from kernelforge.config.resources import resource_path

SCRIPT = resource_path("local_knowledge") / "common_methodology" / "profiling" / "hotspot_analyzer.py"
BF16_ISA = ["v_mfma_f32_32x32x16_bf16 a[0:15], v[0:3], v[4:7], 0", "ds_read_b128 v[8:11], v12"]


def _analyzer() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_hotspot_analyzer_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _instructions(asms):
    return [SimpleNamespace(asm=asm) for asm in asms]


def test_the_agent_info_of_the_run_names_a_gfx950_bf16_kernel(tmp_path):
    analyzer = _analyzer()
    dispatch = tmp_path / "ui_output_agent_1_dispatch_7"
    dispatch.mkdir()
    (tmp_path / "123_agent_info.csv").write_text("Node_Id,Agent_Type,Name\n0,CPU,AMD EPYC\n1,GPU,gfx950\n")

    arch = analyzer.read_agent_arch(str(dispatch))
    info = analyzer.detect_arch_and_reg_pressure(_instructions(BF16_ISA), {}, arch)

    assert arch == "gfx950"
    assert info["is_gfx950"] is True


def test_without_agent_info_a_bf16_kernel_still_reads_as_gfx942(tmp_path):
    analyzer = _analyzer()

    assert analyzer.read_agent_arch(str(tmp_path)) == ""
    assert analyzer.detect_arch_and_reg_pressure(_instructions(BF16_ISA), {})["is_gfx950"] is False
    assert analyzer.detect_arch_and_reg_pressure(_instructions(BF16_ISA), {}, "gfx950")["is_gfx950"] is True
