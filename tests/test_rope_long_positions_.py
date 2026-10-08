"""
RoPE at long context (turboderp e6871da4): sin/cos of the fp32 angle position * inv_freq go through
util.cuh's sincos_accurate (exact reduction to [-pi, pi], then the fast intrinsic), so the rotation error
no longer grows with the angle. Before, __sinf/__cosf on the unreduced angle gave an absolute error of about
one fp32 ulp of the angle: 0.0012 at 32K, 0.021 at 512K and 0.068 at 1M tokens on unit vectors on gfx1100
(docs/changes/reviews.md R-008). This build compiles rocm/rope_rdna.hip, regenerated from rope.cu.

The helpers and test_rope_long_positions_match_accurate_sincos are upstream's (tests/kernels/rope/
test_rope_kernel.py at e6871da4, a layout this tree does not have); the position sweep is added here.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext

device = "cuda:0"

GPTJ, NEOX = 1, 2
EPS32 = torch.finfo(torch.float32).eps
HALF_ULP16 = 2.0 ** -11          # relative half-ulp of fp16 (round to nearest)


def default_inv_freq(rd, device, theta = 10000.0):
    return 1.0 / (theta ** (torch.arange(0, rd, 2, device = device).float() / rd))


def call_rope(q, out_q, inv_freq, k = None, out_k = None, position = 0, positions = None, position_ids = None,
              mode = NEOX, attn_factor = 1.0, q_norm = None, k_norm = None, norm_eps = 1e-6, norm_bias = 0.0,
              l4_beta = 0.0, l4_orig = 1, rotate_dims = 1, rotate_offset = 0):
    ext.rope(q, out_q, k, out_k, inv_freq, position, positions, position_ids, mode, attn_factor, q_norm, k_norm,
             norm_eps, norm_bias, l4_beta, l4_orig, rotate_dims, rotate_offset)


def ref_positions(bsz, seq, position, positions, position_ids, rotate_dims):
    """(bsz, seq, rotate_dims) int64 positions per token and rotate span"""
    if position_ids is not None:
        p = position_ids.long().cpu()
        if p.dim() == 2:
            p = p.unsqueeze(-1).expand(bsz, seq, rotate_dims)
        return p
    t = torch.arange(seq).view(1, seq)
    base = positions.long().cpu().view(bsz, 1) if positions is not None else torch.full((bsz, 1), position)
    return (t + base).unsqueeze(-1).expand(bsz, seq, rotate_dims)


def ref_angles(inv_freq, pos, bsz):
    """fp32 angles (bsz, seq, rotate_dims, rd/2): the kernel's single fp32 product, or the table entries"""
    inv = inv_freq.cpu()
    if inv.dim() == 1:
        return inv.view(1, 1, 1, -1) * pos.float().unsqueeze(-1)
    tab = inv.view(-1, inv.shape[-2], inv.shape[-1])
    if tab.shape[0] == 1:
        tab = tab.expand(bsz, -1, -1)
    b = torch.arange(bsz).view(bsz, 1, 1)
    return tab[b, pos]


def ref_norm(x, w, eps, bias):
    """Per-head RMS norm in float64 (no intermediate rounding; the bound accounts for the kernel's)"""
    x = x.double().cpu()
    x = x * torch.rsqrt(x.pow(2).mean(dim = -1, keepdim = True) + eps)
    if w is not None:
        x = x * (w.double().cpu() + bias)
    return x


def ref_rope(x, angles, mode, attn_factor, rotate_offset, rd):
    """
    x: (bsz, seq, H, hd) float64 (CPU), angles: (bsz, seq, rotate_dims, rd/2) fp32. Returns the rotated float64
    tensor and the per-element |v1| + |v2| (the magnitude the sin/cos error scales with; 0 outside the span)
    """
    out = x.clone()
    mag = torch.zeros_like(x)
    a = angles.double().unsqueeze(2)                               # (bsz, seq, 1, rdims, rd/2)
    sin = torch.sin(a) * attn_factor
    cos = torch.cos(a) * attn_factor
    for r in range(angles.shape[2]):
        o = rotate_offset + rd * r
        span = x[..., o : o + rd]
        if mode == NEOX:
            v1, v2 = span[..., : rd // 2], span[..., rd // 2 :]
            i1, i2 = slice(o, o + rd // 2), slice(o + rd // 2, o + rd)
        else:
            v1, v2 = span[..., 0::2], span[..., 1::2]
            i1, i2 = slice(o, o + rd, 2), slice(o + 1, o + rd, 2)
        s, c = sin[..., r, :], cos[..., r, :]
        out[..., i1] = v1 * c - v2 * s
        out[..., i2] = v2 * c + v1 * s
        m = v1.abs() + v2.abs()
        mag[..., i1] = m
        mag[..., i2] = m
    return out, mag


def sincos_err(angles, attn_factor):
    """Absolute sin/cos error bound of sincos_accurate (util.cuh) on the fp32 angle, independent of its size: the
    reduction to [-pi, pi] rounds once (<= 2^-23), and the intrinsic's own error there is ~2^-21.4"""
    return 2.0 ** -20 * attn_factor


def assert_within(actual, expected, bound, msg = ""):
    """|actual - expected| <= bound elementwise, actual fp16 (or anything), expected/bound float64 on CPU"""
    a = actual.double().cpu()
    assert a.shape == expected.shape, f"{msg} shape {tuple(a.shape)} vs {tuple(expected.shape)}"
    assert torch.isfinite(a).all(), f"{msg} non-finite output"
    err = (a - expected).abs()
    bad = err > bound
    if bad.any():
        i = bad.nonzero()[0].tolist()
        raise AssertionError(f"{msg} {int(bad.sum())} elements out of bound, first at {i}: "
                             f"got {a[tuple(i)].item():.6g}, expected {expected[tuple(i)].item():.6g}, "
                             f"bound {bound[tuple(i)].item():.3g}, max excess {(err - bound).max().item():.3g}")


def rope_bound(ref, mag, angles, attn_factor, extra_rel = 0.0, pre_mag = None):
    """Per-element bound: fp16 rounding of the result, sin/cos error times the pair magnitude, plus extra_rel
    relative error carried in from rounded inputs to the rotation (pre_mag: their magnitude, default mag)"""
    e = sincos_err(angles, attn_factor)
    pm = mag if pre_mag is None else pre_mag
    return HALF_ULP16 * ref.abs() + e * mag + extra_rel * pm * attn_factor + 2.0 ** -24



@torch.inference_mode()
def test_rope_long_positions_match_accurate_sincos():
    # The HF formulation computes the same fp32 angle and takes accurate sin/cos of it. Against that, the result
    # should be off only by the fp16 output rounding (plus a few fp32 ulps of the rotation arithmetic)
    hd = 128
    inv_freq = default_inv_freq(hd, device)
    pid = torch.randint(32768, 262144, (1, 256), dtype = torch.int, device = device)
    q = torch.randn(1, 256, 4, hd, dtype = torch.half, device = device)
    out = torch.empty_like(q)
    call_rope(q, out, inv_freq, position_ids = pid)
    ang = ref_angles(inv_freq, ref_positions(1, 256, 0, None, pid, 1), 1)
    ref, mag = ref_rope(q.double().cpu(), ang, NEOX, 1.0, 0, hd)
    bound = HALF_ULP16 * ref.abs() + 8 * EPS32 * mag + 2.0 ** -24
    assert_within(out, ref, bound)




@pytest.mark.parametrize("mode", [NEOX, GPTJ], ids = ["neox", "gptj"])
@pytest.mark.parametrize("position", [19, 32768, 131072, 262144, 524288, 1000000])
@pytest.mark.parametrize("rd, attn_factor", [(128, 1.0), (64, 1.0), (128, 0.5)], ids = ["full", "partial", "attn05"])
@torch.inference_mode()
def test_rope_position_sweep(mode, position, rd, attn_factor):
    hd = 128
    inv_freq = default_inv_freq(rd, device)
    q = torch.randn(1, 4, 8, hd, dtype = torch.half, device = device)
    out = torch.empty_like(q)
    call_rope(q, out, inv_freq, position = position, mode = mode, attn_factor = attn_factor)
    ang = ref_angles(inv_freq, ref_positions(1, 4, position, None, None, 1), 1)
    ref, mag = ref_rope(q.double().cpu(), ang, mode, attn_factor, 0, rd)
    assert_within(out, ref, rope_bound(ref, mag, ang, attn_factor))


@torch.inference_mode()
def test_rope_unit_vectors_at_1m():
    # The 2026-10-16 review's measurement: GPT-J pairs (1, 0) rotate to (cos, sin); max error 0.068 at
    # position 1,000,000 before the fix, against fp16 rounding (~5e-4) after it
    hd = 128
    inv_freq = default_inv_freq(hd, device)
    q = torch.zeros(1, 1, 1, hd, dtype = torch.half, device = device)
    q[..., ::2] = 1
    for pos in (19, 32768, 131072, 262144, 524288, 1000000):
        out = torch.empty_like(q)
        call_rope(q, out, inv_freq, position = pos, mode = GPTJ)
        angle = (inv_freq.cpu().float() * pos).double()
        ref = torch.stack((angle.cos(), angle.sin()), dim = -1).flatten().half()
        err = (out.cpu().flatten().float() - ref.float()).abs().max().item()
        assert err <= 1e-3, f"position {pos}: max abs error {err}"
