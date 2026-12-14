"""
ROCm import guards on native v1.7.2:

- No legacy exllamav3/rocm_py monkeypatch package exists on the native backend.
- An unloadable precompiled exllamav3_ext (e.g. ABI mismatch / corrupt binary) raises ImportError
  instead of silently falling through to JIT compilation.
- When exllamav3_ext is absent and no ROCm GPU or PYTORCH_ROCM_ARCH is configured, ext.py raises a
  clear RuntimeError before invoking torch.utils.cpp_extension.load().

The extension cases shadow exllamav3_ext from a temporary directory in a child process. No GPU work.
"""
import os, subprocess, sys, tempfile, sysconfig
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

import pytest
import torch

pytestmark = [
    pytest.mark.nogpu,
    pytest.mark.skipif(not torch.version.hip, reason = "ROCm build only"),
]

CHILD = r"""
import sys, torch.utils.cpp_extension as ce
def no_jit(*a, **k):
    print("JIT CALLED"); sys.stdout.flush(); raise SystemExit(3)
ce.load = no_jit
try:
    import exllamav3
except ImportError as e:
    print("IMPORT ERROR:", e)
    raise SystemExit(0)
except RuntimeError as e:
    print("RUNTIME ERROR:", e)
    raise SystemExit(0)
print("IMPORTED")
"""


def _child(shadow_dir, extra_env = None):
    env = dict(os.environ, PYTHONPATH = os.pathsep.join([shadow_dir, REPO]))
    if extra_env:
        for k, v in extra_env.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    r = subprocess.run([sys.executable, "-c", CHILD], env = env, capture_output = True, text = True,
                       timeout = 300, cwd = shadow_dir)
    return r.returncode, r.stdout + r.stderr


def test_legacy_rocm_py_absent():
    assert not os.path.exists(os.path.join(REPO, "exllamav3", "rocm_py"))


def test_missing_extension_without_visible_gpu_or_arch_raises_before_jit():
    with tempfile.TemporaryDirectory() as d:
        # A pure-Python module of that name is not a precompiled extension
        open(os.path.join(d, "exllamav3_ext.py"), "w").write("")
        code, out = _child(d, {
            "HIP_VISIBLE_DEVICES": "",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTORCH_ROCM_ARCH": None,
        })
    assert "JIT CALLED" not in out, out
    assert code == 0 and "RUNTIME ERROR" in out and "PYTORCH_ROCM_ARCH" in out, out


def test_unloadable_extension_raises_import_error_without_jit():
    with tempfile.TemporaryDirectory() as d:
        # An extension file that the loader rejects, as an ABI mismatch would
        suffix = sysconfig.get_config_var("EXT_SUFFIX")
        open(os.path.join(d, "exllamav3_ext" + suffix), "wb").write(b"not an ELF file")
        code, out = _child(d)
    assert "JIT CALLED" not in out, out
    assert code == 0 and "IMPORT ERROR" in out, out
