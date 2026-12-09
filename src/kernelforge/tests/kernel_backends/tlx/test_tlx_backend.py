# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""TLX kernel backend registration, the tlx->triton knowledge pairing, and detection."""

from __future__ import annotations

from pathlib import Path

import pytest

from kernelforge.config import Config
from kernelforge.kernel_backends.base import build_single_kernel_backend_prompt
from kernelforge.kernel_backends.constants import KERNEL_BACKENDS, resolve_language_dirs
from kernelforge.workflows.forge_loop.campaign.campaign_config import infer_kernel_backend


@pytest.fixture()
def config() -> Config:
    return Config(gpu_target="gfx950")


def test_tlx_is_a_registered_backend():
    assert "tlx" in KERNEL_BACKENDS


def test_tlx_leads_with_tlx_and_carries_triton(config):
    assert resolve_language_dirs("tlx", Path(config.local_knowledge_dir)) == ("tlx", "triton")


def test_prompt_carries_both_knowledge_layers(config):
    prompt = build_single_kernel_backend_prompt(config, "tlx")
    assert "languages/tlx" in prompt
    assert "languages/triton" in prompt


@pytest.mark.parametrize(
    "card",
    [
        "INDEX.md",
        "API_docs/programming_model.md",
        "API_docs/amd_targets.md",
        "skills/optimize/tlx_levers/overview.md",
        "skills/optimize/tlx_levers/reference_kernels.md",
        "skills/optimize/tlx_levers/forge_integration.md",
    ],
)
def test_card_exists(config, card):
    assert (Path(config.local_knowledge_dir) / "languages" / "tlx" / card).is_file(), f"missing TLX card: {card}"


_TLX_KERNEL = """
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

@triton.jit
def k(x_ptr, BLOCK: tl.constexpr):
    buf = tlx.local_alloc((BLOCK,), tl.float16, 2)
"""

_TLX_FROM_IMPORT_KERNEL = """
import triton
from triton.language.extra import tlx
"""


class TestInferKernelBackend:
    """A TLX kernel is a `@triton.jit` kernel, so TLX must be recognized ahead of Triton."""

    @pytest.mark.parametrize("source", [_TLX_KERNEL, _TLX_FROM_IMPORT_KERNEL])
    def test_a_tlx_kernel_infers_tlx(self, tmp_path, source):
        path = tmp_path / "kernel.py"
        path.write_text(source)
        assert infer_kernel_backend([path]) == "tlx"

    @pytest.mark.parametrize("fallback", ["import aiter\n", "from aiter.ops.flydsl import moe_kernels\n"])
    def test_a_tlx_kernel_with_a_production_fallback_infers_tlx(self, tmp_path, fallback):
        path = tmp_path / "kernel.py"
        path.write_text(fallback + _TLX_KERNEL)
        assert infer_kernel_backend([path]) == "tlx"

    def test_a_plain_triton_kernel_still_infers_triton(self, tmp_path):
        path = tmp_path / "kernel.py"
        path.write_text("import triton\n\n@triton.jit\ndef k(x):\n    pass  # tlx is mentioned only here\n")
        assert infer_kernel_backend([path]) == "triton"


def test_assembly_carries_the_tlx_layer_and_triton_does_not(config):
    """A Triton campaign is not steered to TLX: the Triton-vs-TLX comparison needs the two arms kept apart."""
    root = Path(config.local_knowledge_dir)
    assert "tlx" in resolve_language_dirs("assembly", root)
    assert "tlx" not in resolve_language_dirs("triton", root)


def test_triton_prompt_does_not_route_to_tlx(config):
    prompt = build_single_kernel_backend_prompt(config, "triton")
    assert "languages/tlx" not in prompt
