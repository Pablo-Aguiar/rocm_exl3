"""
ext.dflash2_topk against torch.topk, accepting either side of a tie at the k-th score.

Upstream's test_dflash2.py::test_topk_cuda_matches_torch compares the kernel's index set with torch.topk's.
Its fp16 inputs are random normals times 4, so two columns of a row can hold the same fp16 logit, hence the
same score: with seed 6, row (1, 4) at k = 16 has logits 10.359375 at columns 1941 and 2022, tied at the
16th place. Either is a correct top-k; which one the kernel keeps varies between runs, so that test failed
about half the time on gfx1100, alone or in a suite (2026-10-27). This tree does not edit upstream tests:
gate_min deselects that case and runs this one, with the same inputs and checks except that ties at the
boundary may resolve either way:

- the values match torch's, sorted, to the same tolerance;
- the indices are distinct and inside the vocab, and each one's reference score equals its value;
- every index whose reference score is strictly above the k-th is kept; every kept one is at least the k-th.

The strided-slice case of the upstream test (no ties) is repeated as it is.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from exllamav3.ext import exllamav3_ext as ext

device = "cuda:0"


def test_topk_matches_torch_modulo_ties():
    torch.manual_seed(6)
    ties_seen = 0
    for k in (8, 16, 32):
        for dtype in (torch.float16, torch.float32):
            full = torch.randn(2, 8, 5120, dtype = dtype, device = device) * 4
            logits = full[:, 1:]
            vocab, scale, softcap = 5003, 1.7, 30.0
            values = torch.empty((2, 7, k), dtype = torch.float, device = device)
            indices = torch.empty((2, 7, k), dtype = torch.long, device = device)
            ext.dflash2_topk(logits, vocab, scale, softcap, values, indices)

            ref = torch.tanh(logits[..., :vocab].float() * scale / softcap) * softcap
            ref_v, ref_i = torch.topk(ref, k, dim = -1)
            assert int(indices.max()) < vocab and int(indices.min()) >= 0
            for b in range(2):
                for r in range(7):
                    got_i = indices[b, r].tolist()
                    assert len(set(got_i)) == k, (k, dtype, b, r, "duplicate index")
                    torch.testing.assert_close(values[b, r].sort().values, ref_v[b, r].sort().values,
                                               rtol = 1e-5, atol = 1e-5)
                    torch.testing.assert_close(values[b, r], ref[b, r][indices[b, r]], rtol = 1e-5, atol = 1e-5)
                    kth = ref_v[b, r, -1].item()
                    row = ref[b, r]
                    above = set(torch.nonzero(row > kth).flatten().tolist())
                    assert above <= set(got_i), (k, dtype, b, r, "a score above the k-th was dropped")
                    assert all(row[i].item() >= kth for i in got_i), (k, dtype, b, r, "kept a score below the k-th")
                    ties_seen += int((row == kth).sum().item() > 1)
    assert ties_seen >= 1, "the inputs no longer produce a boundary tie; this test would not cover one"


def test_topk_strided_slice_drain():
    # A row where the K largest all sit in one thread's strided slice (stride 1024): the block merge must
    # drain that thread's private list rather than take one entry per thread (upstream's case, no ties)
    logits = torch.zeros(1, 1, 40960, dtype = torch.float32, device = device)
    logits[0, 0, 7::1024][:16] = torch.arange(16, 0, -1, dtype = torch.float32, device = device)
    values = torch.empty((1, 1, 16), dtype = torch.float, device = device)
    indices = torch.empty((1, 1, 16), dtype = torch.long, device = device)
    ext.dflash2_topk(logits, 40960, 1.0, 0.0, values, indices)
    assert sorted(indices[0, 0].tolist()) == [7 + 1024 * i for i in range(16)]
