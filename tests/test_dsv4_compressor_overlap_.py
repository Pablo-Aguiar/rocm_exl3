"""Negative control for DeepSeek-V4 overlapping compressor state carry:
dropping state._overlap between chunks must visibly alter the next chunk's output.
Complements upstream tests/modules/dsv4/test_dsv4_compressor_state.py."""

from types import SimpleNamespace

import pytest
import torch

from exllamav3.modules.dsv4 import DSV4Compressor, DSV4CompressorState

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")

HIDDEN = 256
ROPE_DIM = 64


class _Proj:
    def __init__(self, w):
        self.w = w

    def forward(self, x, params):
        return x @ self.w


class _Norm:
    def __init__(self, w, eps=1e-6):
        self.w = w
        self.eps = eps

    def forward(self, x, params):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.w.float()).half()


@torch.inference_mode()
def test_dsv4_compressor_overlap_carry_is_used():
    dev = torch.device("cuda:0")
    head_dim, rate, overlapping = 128, 4, True
    width = 2 * head_dim
    g = torch.Generator(device="cpu").manual_seed(1)
    attn = SimpleNamespace(config=None, rope_head_dim=ROPE_DIM, hidden_size=HIDDEN, rms_norm_eps=1e-6)
    wkv = _Proj((torch.randn(HIDDEN, width, generator=g) / HIDDEN**0.5).half().to(dev))
    wgate = _Proj((torch.randn(HIDDEN, width, generator=g) / HIDDEN**0.5).half().to(dev))
    norm = _Norm((1 + 0.1 * torch.randn(head_dim, generator=g)).half().to(dev))
    comp = DSV4Compressor(attn, "test", head_dim, rate, overlapping, None, None, wkv=wkv, wgate=wgate, norm=norm)
    comp.ape = (0.5 * torch.randn(rate, width, generator=g)).to(dev)
    rope = min(ROPE_DIM, head_dim)
    inv_freq = (1.0 / (160000.0 ** (torch.arange(0, rope, 2, dtype=torch.float32) / rope))).to(dev)

    torch.manual_seed(6)
    x = torch.randn((1, 16, HIDDEN), dtype=torch.half, device=dev)
    whole = comp.forward(x, {}, inv_freq, DSV4CompressorState())

    # Positive control: carrying state._overlap reproduces the whole-sequence output
    good_state = DSV4CompressorState()
    comp.forward(x[:, :8], {}, inv_freq, good_state)
    good_second = comp.forward(x[:, 8:], {}, inv_freq, good_state)
    assert (whole[:, 2:3].float() - good_second[:, :1].float()).abs().max().item() < 2e-3

    # Negative control: deliberately dropping _overlap breaks the first window of chunk 2
    bad_state = DSV4CompressorState()
    comp.forward(x[:, :8], {}, inv_freq, bad_state)
    bad_state._overlap = None
    bad_second = comp.forward(x[:, 8:], {}, inv_freq, bad_state)
    assert (whole[:, 2:3].float() - bad_second[:, :1].float()).abs().max().item() > 1e-2
