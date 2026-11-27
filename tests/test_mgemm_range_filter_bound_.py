"""
exl3_mgemm expert-range filtering past the 128-slot staging arrays (turboderp 4bd49462, ported to
rocm/quant/exl3_gemm_rdna.hip).

With min_index >= 0 the cooperative kernel stages the filtered selection in fixed device arrays of
MAX_INDICES (128) entries, written with no bound check, and the RDNA mgemv routes decline bundles
past 128 slots, so a larger one would overrun them. A full selection must match the per-expert
GEMMs; a larger one must be refused, and leave the device usable. Adapted from upstream's
tests/kernels/gemm/test_exl3_mgemm_sliced.py::test_range_filter_slot_limit (this tree's binding
takes the codebook multipliers as integers: mcg 0, mul1 1). Needs the GPU.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import torch
from exllamav3.ext import exllamav3_ext as ext

DEV = torch.device("cuda:0")


def _weights(k, n, bits):
    B = torch.randint(-32768, 32767, (k // 16, n // 16, 16 * bits), dtype = torch.int16, device = DEV)
    suh = torch.randn(k, device = DEV).sign().half()
    svh = torch.randn(n, device = DEV).sign().half()
    return B, suh, svh


def _ptrs(ts):
    return torch.tensor([t.data_ptr() for t in ts], dtype = torch.long, device = DEV)


def _close(a, b, tol):
    rel = ((a.float() - b.float()).pow(2).mean().sqrt() / b.float().pow(2).mean().sqrt()).item()
    assert rel < tol, f"relative rms {rel:.2e}"


def _device_still_works():
    # A launch error left pending by the call would surface in the next unrelated launch
    y = torch.ones(4, device = DEV) * 2
    torch.cuda.synchronize(DEV)
    assert y.sum().item() == 8


@pytest.mark.parametrize("num_tokens", [1, 16])
@torch.inference_mode()
def test_range_filter_slot_limit(num_tokens):
    torch.manual_seed(num_tokens)
    k, n, bits, E, first = 256, 256, 4, 4, 4
    mats = [_weights(k, n, bits) for _ in range(E)]
    tB, tsuh, tsvh = (_ptrs([m[i] for m in mats]) for i in range(3))
    for slots, ok in [(128, True), (144, False)]:
        per_token = slots // num_tokens
        x = (torch.randn(num_tokens, k, device = DEV) * 0.5).half()
        xs = x.repeat_interleave(per_token, dim = 0).view(slots, 1, k)
        idx = torch.randint(0, 2 * E, (1, slots), device = DEV)
        w = torch.rand((1, slots), device = DEV).half()
        c = torch.zeros((slots, 1, n), dtype = torch.float, device = DEV)
        a_had = torch.empty((slots, 1, k), dtype = torch.half, device = DEV)
        args = (xs, tB, c, tsuh, a_had, tsvh, idx, w, bits, -1, 0, 1, first, first + E, 0, num_tokens,
                None, None, None, None, 0)
        if not ok:
            with pytest.raises(RuntimeError, match = "expert-range filtering supports at most 128 slots"):
                ext.exl3_mgemm(*args)
            continue
        ext.exl3_mgemm(*args)
        prods = []
        for B, suh, svh in mats:
            p = torch.empty((num_tokens, n), dtype = torch.float, device = DEV)
            ext.exl3_gemm(x, B, p, suh, torch.empty_like(x), svh, 0, False, True, 0)
            prods.append(p)
        ref = torch.zeros((num_tokens, n), device = DEV)
        for j in range(slots):
            e = idx[0, j].item() - first
            if 0 <= e < E:
                ref[j // per_token] += w[0, j].float() * prods[e][j // per_token]
        # Up to 128 weighted products of mixed sign, each with its own fp16 accumulation noise
        _close(c[:num_tokens, 0], ref, tol = 2e-2)
    _device_still_works()
