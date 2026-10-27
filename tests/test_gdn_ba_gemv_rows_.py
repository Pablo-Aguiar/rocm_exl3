"""
GDN b/a GEMV (ext.gdn_ba_gemv) against a float64 matmul, including the single-pass kernel for up to 16 token rows
(turboderp d33d1869), which on ROCm accumulates with exl3_fdot2 (v_dot2 on gfx1100).

y[r, j] = sum_i x[r, i] * w_t[j, i] (+ bias[j]); x [.., k] fp16, w_t [n, k] fp16, y fp32. The single-pass kernel
runs when rows <= 16, k % 8 == 0 and x, w_t are 16-byte aligned; the strided kernel otherwise. Both reduce in a
fixed order, so results are bit-reproducible, and every element of y is written, nothing beyond it.

Cases and tolerance are upstream's (tests/kernels/recurrent/test_gdn_gemv.py after ac2702b7, a layout this tree
does not have): the error is that of fp32 summation, |err| <= (terms per lane + 7) * 2^-24 * sum_i |x_i w_i|
(+ bias), with the single-pass chains holding 8 * ceil(k / 2048) products plus the 8 warp partials. The input
validation cases of that file are left out: they test checks this tree's binding does not have.
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext

device = "cuda:0"
GUARD = 256
SENTINEL = -1232.0
U = 2.0 ** -24


def guarded_out(shape):
    n = math.prod(shape)
    buf = torch.full((n + 2 * GUARD,), SENTINEL, dtype = torch.float, device = device)
    return buf, buf[GUARD : GUARD + n].view(shape)


def assert_guards(buf):
    expect = torch.full((GUARD,), SENTINEL, dtype = buf.dtype, device = buf.device)
    assert torch.equal(buf[:GUARD], expect) and torch.equal(buf[-GUARD:], expect), "write outside y"


def gemv_reference(x, w_t, bias, terms_per_lane):
    k = x.shape[-1]
    x2 = x.reshape(-1, k).double()
    w = w_t.double()
    ref = x2 @ w.T
    mag = x2.abs() @ w.abs().T
    if bias is not None:
        ref = ref + bias.double()
        mag = mag + bias.double().abs()
    return ref, (terms_per_lane + 7) * U * mag


def ba_terms(k):
    return max(math.ceil(k / 64), 8 * math.ceil(k / 2048) + 8)


def assert_within(y, ref, bound):
    err = (y.reshape(ref.shape).double() - ref).abs()
    bad = err > bound
    assert not bad.any(), f"{int(bad.sum())} outputs outside the summation bound, max err/bound " \
                          f"{(err / bound.clamp_min(1e-300)).max().item():.2f}"


# (lead shape, k, n). Single-pass cases: a speculative verify step at Qwen3.8-27B's size (9 rows, k 5120), the
# 16-row limit, k / 8 not a multiple of the block width, k smaller than one chunk per thread, and 17 rows, the
# first count that takes the strided kernel again
BA_CASES = [
    ((1, 1), 2048, 64),
    ((1, 1), 5120, 128),
    ((4, 3), 4096, 32),
    ((8, 16), 7168, 128),
    ((2, 5), 2050, 13),
    ((1, 1), 2, 1),
    ((33,), 384, 96),
    ((9,), 5120, 96),
    ((1, 16), 4096, 64),
    ((1, 7), 2048, 48),
    ((3,), 1032, 40),
    ((2,), 8, 5),
    ((17,), 2048, 96),
]


@pytest.mark.parametrize("lead, k, n", BA_CASES)
@pytest.mark.parametrize("with_bias", [False, True])
@torch.inference_mode()
def test_gdn_ba_gemv(lead, k, n, with_bias):
    torch.manual_seed(0)
    x = torch.randn(*lead, k, dtype = torch.half, device = device)
    w_t = (torch.randn(n, k, device = device) / k ** 0.5).half()
    bias = torch.randn(n, dtype = torch.half, device = device) if with_bias else None
    buf, y = guarded_out((*lead, n))
    x_in, w_in = x.clone(), w_t.clone()

    ext.gdn_ba_gemv(x, w_t, bias, y)

    ref, bound = gemv_reference(x, w_t, bias, ba_terms(k))
    assert_within(y, ref, bound)
    assert_guards(buf)
    assert torch.equal(x, x_in) and torch.equal(w_t, w_in), "inputs modified"

    y2 = torch.empty_like(y)
    ext.gdn_ba_gemv(x, w_t, bias, y2)
    assert torch.equal(y, y2), "not bit-reproducible"


@pytest.mark.parametrize("rows", [1, 4, 9, 16])
@torch.inference_mode()
def test_gdn_ba_gemv_unaligned(rows):
    # x 4-byte but not 16-byte aligned takes the strided kernel; the aligned copy takes the single-pass one.
    # Both stay inside the bound
    torch.manual_seed(2)
    k, n = 2048, 96
    x = torch.randn(rows * k + 2, dtype = torch.half, device = device)[2:].view(rows, k)
    w_t = (torch.randn(n, k, device = device) / k ** 0.5).half()
    assert x.data_ptr() % 16 != 0
    buf, y = guarded_out((rows, n))
    ext.gdn_ba_gemv(x, w_t, None, y)
    ref, bound = gemv_reference(x, w_t, None, ba_terms(k))
    assert_within(y, ref, bound)
    assert_guards(buf)

    y_aligned = torch.empty_like(y)
    ext.gdn_ba_gemv(x.clone(), w_t, None, y_aligned)
    assert_within(y_aligned, ref, bound)
