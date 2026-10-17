"""
dsa_topk on a narrowed view of a wider score static (the form the eager BC launchers use after
turboderp 03d00429 / 74d48b7a): the view keeps the backing row stride, the selection stays inside the
live prefix, picks its true top-k, and leaves the shared tail untouched. Covers the single-pass and the
split path (T >= 32768). Each case runs in its own process (EXL3_DSA_TOPK_SPLIT is read once).
"""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import pytest
import torch


def scenario(rows, k):
    from exllamav3.ext import exllamav3_ext as ext
    device = torch.device("cuda:0")
    scores = torch.full((rows, 49152), 60000, dtype = torch.half, device = device)
    indices = torch.empty(rows, k, dtype = torch.int32, device = device)
    for width in (40000, 603, 45000, 5):
        scores.fill_(60000)
        scores[:, :width] = torch.arange(width, device = device).remainder(1000).half()
        live = scores[:, :width]
        assert live.stride(0) == scores.shape[1]
        ext.dsa_topk(live, indices, k, None, 0)
        for r in range(rows):
            selected = indices[r][indices[r] >= 0].long()
            assert selected.numel() == min(k, width)
            assert (selected < width).all()
            actual = scores[r, selected].float().sort(descending = True).values
            ref = live[r].float().topk(min(k, width)).values
            torch.testing.assert_close(actual, ref, rtol = 0, atol = 0)
        assert (scores[:, width:] == 60000).all(), "selection must not touch the shared tail"
    return 4


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("k", [8, 512])
@pytest.mark.parametrize("split", ["0", "1"])
def test_live_prefix(rows, k, split):
    env = dict(os.environ, EXL3_DSA_TOPK_SPLIT = split, PYTHONPATH = os.pathsep.join(filter(None, [os.path.dirname(HERE), os.environ.get("PYTHONPATH")])))
    r = subprocess.run([sys.executable, os.path.abspath(__file__), str(rows), str(k)],
                       env = env, capture_output = True, text = True, timeout = 300)
    assert r.returncode == 0, f"exit {r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-6000:]}"
    assert json.loads(r.stdout.strip().splitlines()[-1])["checked"] == 4


if __name__ == "__main__":
    n = scenario(int(sys.argv[1]), int(sys.argv[2]))
    print(json.dumps({"checked": n}), flush = True)
    os._exit(0)
