"""
DeepSeek-V4 compressor state (PLAN F6.3): the chunked (stateful) compressor must reproduce the
single-shot result, sub-window buffering, Ca-overlap carry and entry positioning included, and
the stateless pass must match it on the complete windows.

tests/test_dsv4_state.py checks the same property but needs compare_deepseek_v4_hf_ (an HF
reference module that was never committed) to build a tiny checkpoint, so it cannot run here.
This test builds DSV4Compressor directly with in-memory projections and norm (the constructor
takes them as arguments), so only the compressor logic and the extension's RoPE kernel are
exercised. Shapes follow test_dsv4_state.py: CSA and indexer windows of 4 (overlapping), HCA
windows of 8, sequences down to shorter than one window.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from types import SimpleNamespace

import pytest
import torch

from exllamav3.modules.dsv4 import DSV4Compressor, DSV4CompressorState

device = "cuda:0"
HIDDEN = 256
ROPE_DIM = 64


class Proj:
    """Linear stand-in: fp16 x @ W, as the compressor's wkv / wgate return"""

    def __init__(self, w):
        self.w = w

    def forward(self, x, params):
        return x @ self.w


class Norm:
    def __init__(self, w, eps = 1e-6):
        self.w = w
        self.eps = eps

    def forward(self, x, params):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim = True) + self.eps)
        return (y * self.w.float()).half()


def make_compressor(head_dim, rate, overlapping, seed):
    g = torch.Generator(device = "cpu").manual_seed(seed)
    width = 2 * head_dim if overlapping else head_dim
    attn = SimpleNamespace(config = None, rope_head_dim = ROPE_DIM, hidden_size = HIDDEN, rms_norm_eps = 1e-6)
    wkv = Proj((torch.randn(HIDDEN, width, generator = g) / HIDDEN ** 0.5).half().to(device))
    wgate = Proj((torch.randn(HIDDEN, width, generator = g) / HIDDEN ** 0.5).half().to(device))
    norm = Norm((1 + 0.1 * torch.randn(head_dim, generator = g)).half().to(device))
    comp = DSV4Compressor(attn, "test", head_dim, rate, overlapping, None, None, wkv = wkv, wgate = wgate, norm = norm)
    comp.ape = (0.5 * torch.randn(rate, width, generator = g)).to(device)
    rope = min(ROPE_DIM, head_dim)
    inv_freq = 1.0 / (160000.0 ** (torch.arange(0, rope, 2, dtype = torch.float32) / rope))
    return comp, inv_freq.to(device)


def chunk_splits(seq, pattern):
    out, a = [], 0
    for p in pattern:
        b = min(a + p, seq)
        if b > a:
            out.append((a, b))
        a = b
    if a < seq:
        out.append((a, seq))
    return out


COMPRESSORS = {
    "csa": (128, 4, True),
    "idx": (64, 4, True),
    "hca": (128, 8, False),
}
PATTERNS = [
    (315, [100, 107, 108]),      # uneven chunks, non-aligned ends
    (313, [1] * 9 + [304]),      # decode-like single-token steps, then bulk
    (64, [3, 5, 7, 49]),         # sub-window chunks: the buffer must carry
    (7, [2, 2, 3]),              # shorter than the HCA window
]


@pytest.mark.parametrize("name", list(COMPRESSORS))
@pytest.mark.parametrize("seq, pattern", PATTERNS, ids = [f"seq{s}" for s, _ in PATTERNS])
@torch.inference_mode()
def test_chunked_matches_whole(name, seq, pattern):
    head_dim, rate, overlapping = COMPRESSORS[name]
    comp, inv_freq = make_compressor(head_dim, rate, overlapping, seed = seq)
    torch.manual_seed(5)
    x = torch.randn((1, seq, HIDDEN), dtype = torch.half, device = device)

    whole_state = DSV4CompressorState()
    whole = comp.forward(x, {}, inv_freq, whole_state)
    chunk_state = DSV4CompressorState()
    parts = []
    for a, b in chunk_splits(seq, pattern):
        e = comp.forward(x[:, a:b], {}, inv_freq, chunk_state)
        if e.shape[1]:
            parts.append(e)
    chunked = torch.cat(parts, dim = 1) if parts else whole[:, :0]
    stateless = comp.forward(x, {}, inv_freq, None)

    assert whole.shape == (1, seq // rate, head_dim)
    assert chunked.shape == whole.shape
    assert chunk_state.entry_count == whole_state.entry_count == whole.shape[1]
    # fp16 projections tile by row count, so chunked and whole runs differ by ulps (as in
    # test_dsv4_state.py); a buffering or positioning error is O(1)
    if whole.numel():
        assert (whole.float() - chunked.float()).abs().max().item() < 2e-3
        n = stateless.shape[1]
        assert (whole[:, :n].float() - stateless.float()).abs().max().item() < 2e-3


@torch.inference_mode()
def test_overlap_carry_is_used():
    # The first window of a later chunk must take its Ca half from the previous chunk: dropping
    # the carried overlap changes the result well beyond the tolerance above
    comp, inv_freq = make_compressor(128, 4, True, seed = 1)
    torch.manual_seed(6)
    x = torch.randn((1, 16, HIDDEN), dtype = torch.half, device = device)
    whole = comp.forward(x, {}, inv_freq, DSV4CompressorState())
    state = DSV4CompressorState()
    comp.forward(x[:, :8], {}, inv_freq, state)
    state._overlap = None
    second = comp.forward(x[:, 8:], {}, inv_freq, state)
    assert (whole[:, 2:3].float() - second[:, :1].float()).abs().max().item() > 1e-2
