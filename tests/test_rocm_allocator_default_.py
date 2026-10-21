"""
Caching-allocator default on ROCm (docs/changes/reviews.md R-013).

exllamav3 leaves expandable segments off on a HIP torch (turboderp da7983bc): with them on, stock
PyTorch on ROCm fails empty_cache() after .item() on since-freed memory, and after an allocation
fails with out-of-memory it hands out memory that reads back as zeros
(rocm_tools/expandable_oom_check.py). EXL3_EXPANDABLE_SEGMENTS cannot turn them back on there; the
PyTorch variables still can.

Each case imports the repo's exllamav3 in a child process with a clean allocator environment and
reports whether its segments are expandable. One small allocation, no model.
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.version.hip, reason = "ROCm build only")

CHILD = r"""
import torch, exllamav3
x = torch.empty(1 << 20, device = "cuda")
segs = [s["is_expandable"] for s in torch.cuda.memory_snapshot()]
print("EXPANDABLE", "all" if all(segs) else "none" if not any(segs) else "mixed")
"""

ALLOC_VARS = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF",
              "EXL3_EXPANDABLE_SEGMENTS")


def _expandable(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ALLOC_VARS}
    # Prepend, so a gate run against an isolated build (PYTHONPATH=build/iso-X) keeps its extension
    env.update(extra, PYTHONPATH = os.pathsep.join(filter(None, [REPO, os.environ.get("PYTHONPATH")])))
    r = subprocess.run([sys.executable, "-c", CHILD], env = env, capture_output = True, text = True,
                       timeout = 300, cwd = REPO)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    line = next(l for l in out.splitlines() if l.startswith("EXPANDABLE"))
    return line


def test_default_is_off_on_rocm():
    assert _expandable() == "EXPANDABLE none"


def test_exl3_switch_does_not_enable_on_rocm():
    assert _expandable(EXL3_EXPANDABLE_SEGMENTS = "1") == "EXPANDABLE none"


@pytest.mark.parametrize("var", ["PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF"])
def test_pytorch_variable_opts_in(var):
    assert _expandable(**{var: "expandable_segments:True"}) == "EXPANDABLE all"
