"""ROCm: native v1.7.2 GatedResidual enables the int8 WMMA tiled path on gfx11+ and releases its
fp16 up table (up_h) after load when keep_source_weights=False. Outputs must be bit-identical to
a site that kept up_h, across prefill and decode row counts, and source-weight consumers must fail
loudly when up_h has been released (L-044 / native v1.7.2)."""
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.hyperconnections import GatedResidual, _gr_mix_tiled_enable

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip),
                                reason = "ROCm GPU required")
DEVICE = torch.device("cuda:0")


def make_site(D, rank, use_combine, keep, seed = 0):
    g = torch.Generator(device = "cpu").manual_seed(seed)
    H = 4
    m = GatedResidual(config = None, key = "site", hc_mult = H, hidden_size = D,
                      rms_norm_eps = 1e-6, use_combine = use_combine)
    m.device = DEVICE
    m.norm_w_raw = (torch.randn(H * D, generator = g) * 0.1).to(DEVICE)
    down = (torch.randn(rank, H * D, generator = g) * (1.0 / (H * D) ** 0.5)).to(DEVICE)
    up = (torch.randn(H * D, rank, generator = g) * (1.0 / rank ** 0.5)).to(DEVICE)
    inject = (torch.randn(H, H * D, generator = g) * (1.0 / (H * D) ** 0.5)).to(DEVICE) if use_combine else None
    m._prepare(down, up, inject, keep_source_weights = keep)
    return m


@pytest.mark.parametrize("D, rank, use_combine", [(512, 256, True), (512, 256, False), (2048, 256, True),
                                                   (2560, 320, True)])
def test_up_released_and_outputs_identical(D, rank, use_combine):
    kept = make_site(D, rank, use_combine, keep = True)
    rel = make_site(D, rank, use_combine, keep = False)
    expect_tiled = bool(
        _gr_mix_tiled_enable and ext.HAS_GR_MIX_TILED and torch.cuda.get_device_capability(DEVICE)[0] >= 8
    )
    assert rel.tiled == expect_tiled
    assert kept.up_h is not None
    if rel.tiled:
        assert rel.up_h is None and rel.upx_h is not None
    else:
        assert rel.up_h is not None
    for R in (1, 3, 32, 33, 100, 2048):
        x = torch.randn(1, R, 4, D, generator = torch.Generator().manual_seed(R)).to(DEVICE) * 3.0
        pk, mk = kept._mix(x, cached = False)
        pr, mr = rel._mix(x, cached = False)
        assert torch.equal(mk, mr), (D, rank, use_combine, R)
        if use_combine:
            assert torch.equal(pk, pr), (D, rank, use_combine, R)
        ref_post, ref_mixed = kept._mix_ref(x)
        err = ((mr.float() - ref_mixed.view(R, D)).abs().max() / ref_mixed.abs().max()).item()
        assert err < 3e-3, (D, rank, use_combine, R, err)
    # half input (the MTP head's draft stack) takes the same paths
    xh = torch.randn(2, 40, 4, D, generator = torch.Generator().manual_seed(7)).to(DEVICE).half()
    assert torch.equal(kept._mix(xh, cached = False)[1], rel._mix(xh, cached = False)[1])


def test_source_weight_consumers_refuse_released_up():
    rel = make_site(512, 256, True, keep = False)
    if rel.up_h is not None:
        pytest.skip("up_h kept (tiled path disabled on this device)")
    x = torch.randn(1, 4, 4, 512, device = DEVICE)
    with pytest.raises(AssertionError, match = "source weights"):
        rel.get_tensors()
    with pytest.raises(AssertionError, match = "source weights"):
        rel._mix_ref(x)
    kept = make_site(512, 256, True, keep = True)
    assert set(kept.get_tensors()) == {"site.hc_norm.weight", "site.input_mix_weight_down.weight",
                                       "site.input_mix_weight_up.weight", "site.block_inject_weight.weight"}
