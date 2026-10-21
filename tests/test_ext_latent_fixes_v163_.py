"""
Regressions for the latent fixes picked from turboderp v1.6.1-v1.6.3 (PLAN F1.5), in sources the ROCm
build compiles as they are. Cases are reduced from upstream's tests/kernels/ (a layout this tree
does not have):

- 2b5223fe  rep_pen.cu: the penalty range covered one token fewer than sustain + decay. With decay 0
            the oldest token in range went unpenalised, so sustain_range = 1 penalised nothing.
- 29f43faf  sampling_basic.cu: every row of a batch drew the same Gumbel noise (Philox subsequence
            per thread only), so identical rows always sampled the same token.
- 634a54ef  dsa_topk.cu: on the split path (R <= 16, T >= 32768) a row with exactly k finite scores
            was emitted in plain index order instead of the single pass's (> v*, then == v*) order.
- f4cf98e7  frac.cu: fractional trellis tiles above K = 5.5 hold more than 32 words; pack overran its
            word array and unpack loaded only the first 32.
- 3b1163dc  quant/util.cu: count_inf_nan on an empty tensor launched a zero-block grid.
- d7441d01  stloader_cu.cu: bf16 -> fp16 into a device destination that is only 2-byte aligned
            (an odd fp16 element, or an even chunk size that is not a multiple of 4).
- 6a23fcd8  exl3_lib/quantize.py: the codebook was chosen by key presence ("mcg" in quant_args) for
            the encoder but by value for the stored marker, so {"mcg": False} encoded with mcg and
            stored no marker.

Against the kernels before these fixes (gfx1100, 2026-10-20): the rep-pen and presence/frequency
cases with decay 0, the batch-noise case and both DSA cases fail; the K = 5.5 frac round trip hangs
the GPU (pack writes past its 32-word array). The count_inf_nan and loader cases pass there: RDNA
tolerates unaligned dword loads and an empty grid, so those two fixes are latent on this part.
"""
import os, sys, tempfile
import numpy as np
import pytest
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exllamav3.ext import exllamav3_ext as ext

device = "cuda:0"


# -------------------------------------------------------------------------------------------------
# Repetition / presence / frequency penalty range (2b5223fe)

def _range_factors(past, vocab, sustain, decay):
    f = torch.zeros(vocab, dtype = torch.float64)
    n = len(past)
    for i, tid in enumerate(past):
        dist = n - i
        if dist > sustain + decay:
            continue
        fac = 1.0 if dist <= sustain else max(0.0, min(1.0, 1.0 - (dist - sustain) / decay))
        f[tid] = max(f[tid], fac)
    return f


@pytest.mark.parametrize("sustain, decay", [(1, 0), (3, 0), (5, 4), (0, 6)])
def test_rep_pen_range(sustain, decay):
    vocab, rep_p = 64, 1.5
    g = torch.Generator().manual_seed(sustain * 10 + decay)
    past = torch.randperm(vocab, generator = g)[:12]
    logits = torch.randn(1, vocab, generator = g)
    out = torch.empty(1, vocab, device = device)
    ext.apply_rep_pens(logits.to(device), out, past[None].to(device), rep_p, sustain, decay)
    v = logits[0].double()
    w = torch.where(v > 0, v / rep_p, v * rep_p)
    f = _range_factors(past.tolist(), vocab, sustain, decay)
    ref = v * (1 - f) + w * f
    torch.testing.assert_close(out[0].cpu().double(), ref, rtol = 1e-5, atol = 1e-5)


@pytest.mark.parametrize("sustain, decay", [(1, 0), (4, 0), (2, 3)])
def test_pres_freq_pen_range(sustain, decay):
    vocab, pres_p, freq_p = 32, 0.7, 0.3
    past = [3, 7, 3, 9, 7, 3, 11, 5]
    logits = torch.randn(1, vocab, generator = torch.Generator().manual_seed(1))
    out = torch.empty(1, vocab, device = device)
    ext.apply_pres_freq_pens(logits.to(device), out, torch.tensor([past], device = device),
                             pres_p, freq_p, sustain, decay)
    freq = torch.zeros(vocab, dtype = torch.float64)
    pres = torch.zeros(vocab, dtype = torch.float64)
    n = len(past)
    for i, tid in enumerate(past):
        dist = n - i
        if dist > sustain + decay:
            continue
        fac = 1.0 if decay == 0 else max(0.0, min(1.0, 1.0 - (dist - sustain) / decay))
        freq[tid] += fac * freq_p
        pres[tid] = max(pres[tid], fac)
    ref = logits[0].double() - freq - pres * pres_p
    torch.testing.assert_close(out[0].cpu().double(), ref, rtol = 1e-5, atol = 1e-5)


# -------------------------------------------------------------------------------------------------
# Gumbel sampling (29f43faf)

def test_gumbel_sample_rows_draw_independent_noise():
    rows, vocab = 4, 1000
    logits = torch.zeros(rows, vocab, dtype = torch.half, device = device)
    ids = torch.empty(rows, 1, dtype = torch.long, device = device)
    same = 0
    for seed in range(64):
        ext.gumbel_sample(logits, ids, 0, seed * 7919 + 1)
        r = ids[:, 0].tolist()
        same += len(set(r)) < rows
    # Independent rows collide with probability ~6/1000 per draw; shared noise collides every time
    assert same <= 8, f"{same}/64 draws sampled a repeated token across identical rows"


@pytest.mark.parametrize("vocab", [1001, 32001])
def test_gumbel_sample_odd_rows(vocab):
    rows = 5
    logits = torch.full((rows, vocab), -30.0, dtype = torch.half, device = device)
    target = torch.tensor([vocab - 1, 0, vocab - 2, 1, vocab // 2])
    logits[torch.arange(rows), target] = 30.0
    ids = torch.empty(rows, 1, dtype = torch.long, device = device)
    for seed in range(8):
        ext.gumbel_sample(logits, ids, 0, seed + 1)
        assert ids[:, 0].cpu().tolist() == target.tolist()


# -------------------------------------------------------------------------------------------------
# DSA top-k, split path with exactly k finite scores (634a54ef). Reference order from upstream's
# tests/kernels/dsa/test_dsa_topk_tiles.py

NEG_INF_KEY = 0x03ff


def _keys(scores):
    u = scores.cpu().contiguous().view(torch.int16).numpy().astype(np.int64) & 0xffff
    return np.where(u & 0x8000, (~u) & 0xffff, u | 0x8000)


def _ref_order(key_row, k):
    fin = np.nonzero(key_row > NEG_INF_KEY)[0]
    if len(fin) < k:
        return fin.tolist()
    vstar = np.sort(key_row[fin])[::-1][k - 1]
    gt = np.nonzero(key_row > vstar)[0].tolist()
    eq = np.nonzero(key_row == vstar)[0].tolist()
    return gt + eq[: k - len(gt)]


@pytest.mark.parametrize("T, k", [(40000, 64), (65536, 512)])
def test_dsa_topk_split_exactly_k_finite(T, k):
    R = 3
    g = torch.Generator().manual_seed(T + k)
    s = torch.full((R, T), -float("inf"))
    for r in range(R):
        idx = torch.randperm(T, generator = g)[:k]
        s[r, idx] = torch.randn(k, generator = g)
    s = s.half()
    kp = -(-k // 32) * 32
    out = torch.empty((R, kp), dtype = torch.int32, device = device)
    ext.dsa_topk(s.to(device), out, k, None, 0)
    keys = _keys(s)
    for r in range(R):
        exp = _ref_order(keys[r], k) + [-1] * (kp - k)
        assert out[r].cpu().tolist() == exp, f"row {r}: emission order differs from the single pass"


# -------------------------------------------------------------------------------------------------
# Fractional trellis pack / unpack above K = 5.5 (f4cf98e7)

def _frac_windows(idx, ka, mask):
    """Reference for unpack(pack(idx)): window i is ring bits [S(i) - 16, S(i)), MSB first, of the
    stream that holds weight i's D(i) low bits at [S(i) - D(i), S(i))"""
    d = [ka + ((mask >> (i & 15)) & 1) for i in range(256)]
    bits = []
    for i in range(256):
        v = int(idx[i]) & ((1 << d[i]) - 1)
        bits += [(v >> b) & 1 for b in range(d[i] - 1, -1, -1)]
    R = len(bits)
    out, s = [], 0
    for i in range(256):
        s += d[i]
        w = 0
        for b in range(16):
            w = (w << 1) | bits[(s - 16 + b) % R]
        out.append(w)
    return out


@pytest.mark.parametrize("ka", [1, 5, 6, 7])
def test_frac_pack_unpack_roundtrip(ka):
    mask = 0xAAAA
    bpb = 16 * ka + 8
    g = torch.Generator().manual_seed(ka)
    a, b = 2, 3
    unpacked = torch.randint(0, 1 << 16, (a, b, 256), generator = g, dtype = torch.int32).to(torch.int16)
    packed = torch.empty((a, b, bpb), dtype = torch.int16, device = device)
    ext.pack_trellis_frac(packed, unpacked.to(device), ka, mask)
    back = torch.empty((a, b, 256), dtype = torch.int16, device = device)
    ext.unpack_trellis_frac(back, packed, ka, mask)
    got = back.cpu().view(-1, 256).numpy().astype(np.int64) & 0xffff
    src = unpacked.view(-1, 256).numpy().astype(np.int64) & 0xffff
    for t in range(a * b):
        assert got[t].tolist() == _frac_windows(src[t], ka, mask), f"KA {ka}: tile {t} differs"


# -------------------------------------------------------------------------------------------------
# count_inf_nan on an empty tensor (3b1163dc)

@pytest.mark.parametrize("dtype", [torch.half, torch.float])
def test_count_inf_nan_empty(dtype):
    y = torch.tensor([5, 7], dtype = torch.long, device = device)
    ext.count_inf_nan(torch.empty(0, dtype = dtype, device = device), y)
    torch.cuda.synchronize()
    assert y.cpu().tolist() == [5, 7]
    x = torch.tensor([1.0, float("inf"), float("nan"), -float("inf")], dtype = dtype, device = device)
    y.zero_()
    ext.count_inf_nan(x, y)
    assert y.cpu().tolist() == [2, 1]


# -------------------------------------------------------------------------------------------------
# bf16 -> fp16 into 2-byte-aligned device destinations (d7441d01). Row layout: StloaderBatchColumn

F_BF16, F_CUDA = 1, 4


@pytest.mark.parametrize("mode", ["chunk", "dest"])
def test_stloader_bf16_2byte_aligned(mode, tmp_path):
    n = 1000
    g = torch.Generator().manual_seed(2)
    bf = (torch.randn(n, generator = g) * 100).bfloat16()
    bf[:6] = torch.tensor([float("inf"), -float("inf"), 0.0, -0.0, 1e6, 1e-6]).bfloat16()
    path = str(tmp_path / "bf16.bin")
    bf.view(torch.uint8).numpy().tofile(path)
    h = ext.stloader_open_file(path)
    try:
        if mode == "chunk":
            # Even chunk size that is not a multiple of 4: the second chunk starts 2 bytes past a 4-byte boundary
            dst = torch.zeros(n, dtype = torch.half, device = device)
            chunk = 1002
        else:
            # Destination at an odd fp16 element
            dst = torch.zeros(n + 1, dtype = torch.half, device = device)[1:]
            chunk = 4 * 1024 * 1024
        loads = torch.tensor([[0, 0, 2 * n, dst.data_ptr(), 2 * n, F_BF16 | F_CUDA, 0]], dtype = torch.int64)
        ext.stloader_deferred_batch([h], loads, chunk)
        torch.cuda.synchronize()
    finally:
        ext.stloader_close_file(h)
    assert torch.equal(dst.cpu().view(torch.int16), bf.to(torch.half).view(torch.int16))


# -------------------------------------------------------------------------------------------------
# Codebook selection and marker agree (6a23fcd8)

def test_codebook_marker_follows_selection():
    from exllamav3.modules.quant.exl3_lib.quantize import quant_codebook, codebook_markers
    assert quant_codebook({"K": 4}) == (False, False)
    assert quant_codebook({"K": 4, "mcg": False, "mul1": False}) == (False, False)
    assert quant_codebook({"K": 4, "mcg": True}) == (True, False)
    assert quant_codebook({"K": 4, "mul1": True, "mcg": False}) == (False, True)
    assert codebook_markers({"mcg": False}) == {}
    assert set(codebook_markers({"mcg": True})) == {"mcg"}
    assert set(codebook_markers({"mul1": True})) == {"mul1"}
    with pytest.raises(AssertionError):
        quant_codebook({"mcg": True, "mul1": True})
