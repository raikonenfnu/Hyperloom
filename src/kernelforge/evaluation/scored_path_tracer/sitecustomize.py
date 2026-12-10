# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Record the JIT kernels and the device kernels that one driver run launches, for the scored-path audit.

Python imports this module at start-up when the audit puts this directory first on PYTHONPATH. It does nothing
unless FORGE_SCORED_PATH_TRACE names the output file. It runs the environment's own sitecustomize first, so a
venv that relies on one still starts the same way.
"""

import atexit
import importlib.util
import json
import os
import sys


def _run_next_sitecustomize() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    for entry in sys.path:
        directory = os.path.abspath(entry or os.curdir)
        candidate = os.path.join(directory, "sitecustomize.py")
        if directory != here and os.path.isfile(candidate):
            spec = importlib.util.spec_from_file_location("_forge_next_sitecustomize", candidate)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
            return


def _trace(out_path: str) -> None:
    import torch
    from triton.runtime.jit import JITFunction

    launches: dict[str, dict[str, bool]] = {}
    run = JITFunction.run

    def traced_run(self, *args, **kwargs):
        if self.fn.__name__ not in launches:
            launches[self.fn.__name__] = {"gluon": bool(self.is_gluon()), "tlx": "tlx." in self.src}
        return run(self, *args, **kwargs)

    JITFunction.run = traced_run
    profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
    profiler.start()

    def dump() -> None:
        profiler.stop()
        device = torch.autograd.DeviceType.CUDA
        kernels = sorted({event.name for event in profiler.events() if event.device_type == device})
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump({"jit": launches, "kernels": kernels}, handle)

    atexit.register(dump)


_run_next_sitecustomize()
if os.environ.get("FORGE_SCORED_PATH_TRACE"):
    _trace(os.environ["FORGE_SCORED_PATH_TRACE"])
