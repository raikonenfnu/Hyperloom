# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Record what the candidate's public entry launches during one driver run, for the scored-path audit.

Python imports this module at start-up when the audit puts this directory first on PYTHONPATH. It does nothing
unless FORGE_SCORED_PATH_TRACE names the output file. It runs the environment's own sitecustomize first, so a
venv that relies on one still starts the same way.

FORGE_SCORED_PATH_MODULE names the candidate's kernel module. When the driver imports it, each public function of
the module gets a wrapper. An eager call of a wrapper runs under the PyTorch profiler and ends with a device
sync, so every device kernel that the call launched is recorded. Work outside the entry (the driver's inputs, its
reference) is not recorded. A call during graph capture is not profiled: a sync there would break the capture.
"""

import atexit
import functools
import importlib.abc
import importlib.util
import inspect
import json
import os
import sys

_MAX_TRACED_CALLS = 16


def _run_next_sitecustomize() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    for entry in sys.path:
        directory = os.path.abspath(entry or os.curdir)
        candidate = os.path.join(directory, "sitecustomize.py")
        if directory != here and os.path.isfile(candidate):
            spec = importlib.util.spec_from_file_location("_forge_next_sitecustomize", candidate)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
            return


class _Trace:
    def __init__(self) -> None:
        self.jit: dict[str, dict[str, bool]] = {}
        self.kernels: set[str] = set()
        self.entry_calls = 0
        self.depth = 0

    def wrap_entry(self, fn):
        @functools.wraps(fn)
        def traced_entry(*args, **kwargs):
            import torch

            if self.depth or self.entry_calls >= _MAX_TRACED_CALLS or torch.cuda.is_current_stream_capturing():
                return fn(*args, **kwargs)
            device = torch.autograd.DeviceType.CUDA
            self.depth += 1
            try:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiler:
                    result = fn(*args, **kwargs)
                    torch.cuda.synchronize()
            finally:
                self.depth -= 1
            self.kernels.update(event.name for event in profiler.events() if event.device_type == device)
            self.entry_calls += 1
            return result

        return traced_entry

    def record_jit(self, jit_function) -> None:
        if self.depth and jit_function.fn.__name__ not in self.jit:
            self.jit[jit_function.fn.__name__] = {
                "gluon": bool(jit_function.is_gluon()),
                "tlx": "tlx." in jit_function.src,
            }

    def dump(self, out_path: str) -> None:
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump({"jit": self.jit, "kernels": sorted(self.kernels), "entry_calls": self.entry_calls}, handle)


class _WrapEntryModule(importlib.abc.MetaPathFinder):
    """Wrap the public functions of one module when it is imported."""

    def __init__(self, module_name: str, trace: _Trace) -> None:
        self.module_name, self.trace = module_name, trace

    def find_spec(self, name, path, target=None):
        if name != self.module_name:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_wrap(module) -> None:
            exec_module(module)
            for attr, value in list(vars(module).items()):
                if not attr.startswith("_") and inspect.isfunction(value) and value.__module__ == module.__name__:
                    setattr(module, attr, self.trace.wrap_entry(value))

        spec.loader.exec_module = exec_and_wrap
        return spec


def _install(out_path: str, module_name: str) -> None:
    from triton.runtime.jit import JITFunction

    trace = _Trace()
    run = JITFunction.run

    def traced_run(self, *args, **kwargs):
        trace.record_jit(self)
        return run(self, *args, **kwargs)

    JITFunction.run = traced_run
    sys.meta_path.insert(0, _WrapEntryModule(module_name, trace))
    atexit.register(trace.dump, out_path)


_run_next_sitecustomize()
if os.environ.get("FORGE_SCORED_PATH_TRACE"):
    _install(os.environ["FORGE_SCORED_PATH_TRACE"], os.environ["FORGE_SCORED_PATH_MODULE"])
