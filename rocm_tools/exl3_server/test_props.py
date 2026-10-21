#!/usr/bin/env python3
"""/props reports the ROCm patch state (R-012). No GPU, model or pytest needed: python test_props.py

On ROCm with a library that has rocm_py.status(), "rocm_patches" carries active / strict / applied /
failed; otherwise it is null. A failure of the status call itself is reported, not raised. The
endpoint runs against a stub state; the model is never loaded."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastapi.testclient import TestClient
import server as S

S.state.model_name = "teste"
S.state.args = SimpleNamespace(model_dir = "/modelo", autosplit_max_batch_size = 4, ngram_ram = False)
client = TestClient(S.app)


def test_props_has_rocm_patches():
    from exllamav3 import rocm_py
    p = client.get("/props").json()
    assert "rocm_patches" in p
    if rocm_py.is_rocm() and hasattr(rocm_py, "status"):
        rp = p["rocm_patches"]
        assert set(rp) == {"active", "strict", "applied", "failed"}, rp
        assert rp["active"] and rp["applied"] and rp["failed"] == []
    else:
        assert p["rocm_patches"] is None


def test_status_failure_is_reported():
    from exllamav3 import rocm_py
    if not rocm_py.is_rocm() or not hasattr(rocm_py, "status"):
        return
    orig = rocm_py.status
    def broken():
        raise RuntimeError("estado indisponível")
    rocm_py.status = broken
    try:
        assert client.get("/props").json()["rocm_patches"] == {"error": "RuntimeError: estado indisponível"}
    finally:
        rocm_py.status = orig


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
