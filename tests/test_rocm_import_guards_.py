"""
ROCm import guards (docs/fork/DECISIONS.md ADR-006, ADR-015).

- A missing extension, or one that cannot be loaded (e.g. built against another torch), is an
  ImportError with build instructions; the CUDA-only JIT fallback is never started on ROCm.
- A rocm_py patch that fails to apply is printed at import; for a correctness patch (or any patch
  under EXL3_ROCM_STRICT=1) the import raises, naming the switch that skips it.

The extension cases shadow exllamav3_ext from a temporary directory in a child process. No GPU work.
"""
import os, subprocess, sys, tempfile, sysconfig
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.version.hip, reason = "ROCm build only")

# torch.utils.cpp_extension.load must never be reached; if it is, the child says so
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
print("IMPORTED")
"""


def _child(shadow_dir):
    env = dict(os.environ, PYTHONPATH = os.pathsep.join([shadow_dir, REPO]))
    r = subprocess.run([sys.executable, "-c", CHILD], env = env, capture_output = True, text = True,
                       timeout = 300, cwd = shadow_dir)
    return r.returncode, r.stdout + r.stderr


def test_missing_extension_raises_with_guidance():
    with tempfile.TemporaryDirectory() as d:
        # A pure-Python module of that name is "not a precompiled extension"
        open(os.path.join(d, "exllamav3_ext.py"), "w").write("")
        code, out = _child(d)
    assert "JIT CALLED" not in out, out
    assert code == 0 and "IMPORT ERROR" in out and "is not installed" in out, out
    assert "build_rocm10.sh" in out


def test_unloadable_extension_raises_with_guidance():
    with tempfile.TemporaryDirectory() as d:
        # An extension file that the loader rejects, as an ABI mismatch would
        suffix = sysconfig.get_config_var("EXT_SUFFIX")
        open(os.path.join(d, "exllamav3_ext" + suffix), "wb").write(b"not an ELF file")
        code, out = _child(d)
    assert "JIT CALLED" not in out, out
    assert code == 0 and "cannot be loaded" in out and "build_rocm10.sh" in out, out


def test_patch_failure_policy(capsys, monkeypatch):
    from exllamav3 import rocm_py
    monkeypatch.delenv("EXL3_ROCM_STRICT", raising = False)
    ok = ["arch_list.maybe_set_arch_list_env -> no-op"]
    rocm_py._report_failures(ok)

    # A performance patch: printed, not fatal
    rocm_py._report_failures(ok + ["!! FAILED DSA retune patch: AttributeError: x"])
    assert "DSA retune patch" in capsys.readouterr().err

    # A correctness patch: fatal, with the switch that skips it
    with pytest.raises(RuntimeError) as e:
        rocm_py._report_failures(ok + ["!! FAILED MLA LDS fit patch: AttributeError: y"])
    assert "MLA LDS fit patch" in str(e.value) and "EXL3_ROCM_MLA_LDS_FIT=0" in str(e.value)

    # Strict mode: any failure is fatal
    monkeypatch.setenv("EXL3_ROCM_STRICT", "1")
    with pytest.raises(RuntimeError) as e:
        rocm_py._report_failures(ok + ["!! FAILED DSA retune patch: AttributeError: x"])
    assert "EXL3_ROCM_STRICT=1" in str(e.value)


def test_status_reports_failures(monkeypatch):
    from exllamav3 import rocm_py
    monkeypatch.delenv("EXL3_ROCM_STRICT", raising = False)
    s = rocm_py.status(["arch_list.maybe_set_arch_list_env -> no-op",
                        "!! FAILED DSA retune patch: AttributeError: x",
                        "!! FAILED MLA LDS fit patch: AttributeError: y"])
    assert s["applied"] == ["arch_list.maybe_set_arch_list_env -> no-op"]
    assert s["failed"] == [
        {"patch": "DSA retune patch", "error": "AttributeError: x", "correctness": False},
        {"patch": "MLA LDS fit patch", "error": "AttributeError: y", "correctness": True},
    ]
    assert s["strict"] is False
    live = rocm_py.status()
    assert live["active"] and live["applied"] and not live["failed"]


def test_real_patches_apply_cleanly():
    from exllamav3 import rocm_py
    failed = [p for p in rocm_py.apply() if p.startswith("!! FAILED")]
    assert not failed, failed
