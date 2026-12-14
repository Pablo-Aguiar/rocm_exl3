"""fp16/fp32 GatedDeltaNet recurrent state (L-044 / native v1.7.2): checkpoint stash/unstash across
both parity rows, checkpoint size accounting, chunked prefill fp32 round-trip into fp16 storage,
and the -rs32 flag (fp16 default, fp32 opt-in, Mamba2 fp32-only).

Batched scan-replay rewind is covered in tests/kernels/recurrent/test_recurrent_rewind_batched.py.
"""
from argparse import ArgumentParser
from types import SimpleNamespace

import pytest
import torch

from exllamav3 import model_init
from exllamav3.modules.gated_delta_net import GDNLayerState
from exllamav3.modules.gated_delta_net_fn.gated_delta_rule import gated_delta_rule_fn
from exllamav3.modules.mamba2 import Mamba2

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason = "GPU required")
DEV = "cuda:0"


def _state(dtype, slots = 3, history = 4, heads = 2, dk = 32, dv = 64):
    mod = SimpleNamespace(fdim_qkv = 96, conv_kernel_size = 4, num_v_heads = heads, k_head_dim = dk, v_head_dim = dv)
    st = GDNLayerState(mod, slots, history, cache_id = 0, state_dtype = dtype)
    st.alloc(DEV)
    g = torch.Generator(device = "cpu").manual_seed(0)
    st.recurrent_state.copy_(torch.randn(st.recurrent_state.shape, generator = g).to(DEV, dtype))
    st.conv_state.copy_(torch.randn(st.conv_state.shape, generator = g).to(DEV, torch.bfloat16))
    return st


@gpu
@pytest.mark.parametrize("parity", [0, 1])
def test_stash_unstash_and_checkpoint_size_fp16(parity):
    st = _state(torch.half)
    row = 2 * 2 + parity
    s, c = st.stash(2, position = 10, parity = parity)
    assert s.dtype == torch.half and not s.is_cuda
    saved = st.recurrent_state[row : row + 1].clone()
    other = st.recurrent_state[2 * 2 + (1 - parity) : 2 * 2 + (1 - parity) + 1].clone()
    st.recurrent_state[row : row + 1].zero_()
    st.unstash(2, (s, c), position = 10, parity = parity)
    assert torch.equal(st.recurrent_state[row : row + 1], saved)
    assert torch.equal(st.recurrent_state[2 * 2 + (1 - parity) : 2 * 2 + (1 - parity) + 1], other)
    mod = st.module
    elems = mod.num_v_heads * mod.k_head_dim * mod.v_head_dim
    assert st.get_checkpoint_size() == mod.fdim_qkv * mod.conv_kernel_size * 2 + elems * 2
    assert _state(torch.float).get_checkpoint_size() == mod.fdim_qkv * mod.conv_kernel_size * 2 + elems * 4


@gpu
def test_chunked_prefill_fp16_state_round_trip():
    # Chunked (FLA) prefill scans an fp32 copy of the state and writes it back into fp16 storage
    torch.manual_seed(0)
    bsz, seqlen, kh, vh, dk, dv = 2, 64, 2, 4, 64, 64
    k_dim, v_dim = kh * dk, vh * dv
    qkv = (torch.randn(bsz, seqlen, 2 * k_dim + v_dim, device = DEV) * 0.25).bfloat16()
    g = torch.randn(bsz, seqlen, vh, device = DEV) * 0.5 - 1.0
    beta = torch.sigmoid(torch.randn(bsz, seqlen, vh, device = DEV)).bfloat16()
    init = (torch.randn(bsz, 1, vh, dk, dv, device = DEV) * 0.1).half()
    outs = {}
    for dtype in (torch.float, torch.half):
        state = init.to(dtype).clone()
        out = gated_delta_rule_fn(qkv, beta, g, state, None, False, True, kh, vh, k_dim, v_dim, dk, dv)
        outs[dtype] = (out.float(), state)
    o32, s32 = outs[torch.float]; o16, s16 = outs[torch.half]
    assert s16.dtype == torch.half
    assert torch.equal(o16, o32)                                  # same fp32 scan from the same start
    assert torch.equal(s16, s32.half())                           # one rounding on the store


@pytest.mark.nogpu
def test_rs32_flag_and_fp32_only_modules():
    from exllamav3.cache.cache import Cache

    p = ArgumentParser()
    model_init.add_args(p, cache = True)
    assert p.parse_args(["-m", "x", "-rs32"]).recurrent_state_fp32
    assert not p.parse_args(["-m", "x"]).recurrent_state_fp32

    def _make_model():
        gdn_mod = SimpleNamespace(
            layer_idx = 0, layer_state_cls = GDNLayerState,
            fdim_qkv = 96, conv_kernel_size = 4, num_v_heads = 2, k_head_dim = 32, v_head_dim = 64,
            mamba2 = False, recurrent_layers = [],
        )
        mamba_mod = SimpleNamespace(
            layer_idx = 1, layer_state_cls = GDNLayerState,
            fdim_qkv = 96, conv_kernel_size = 4, num_v_heads = 2, k_head_dim = 32, v_head_dim = 64,
            mamba2 = True, recurrent_layers = [],
        )
        class _Model:
            config = None
            loaded_tp = False
            recurrent_state_cls = None
            def __init__(self):
                self.cache_weakrefs = {}
            def get_cache_layers(self): return []
            def get_recurrent_layers(self): return [gdn_mod, mamba_mod]
            def get_layer_instances(self, idx): return [(idx, 0)]
            def get_all_modules(self): return []
        return _Model()

    c_default = Cache(_make_model(), max_num_tokens = 256, max_batch_size = 1)
    assert c_default.recurrent_layers[(0, 0)].recurrent_state.dtype == torch.half
    assert c_default.recurrent_layers[(1, 0)].recurrent_state.dtype == torch.float

    c_fp32 = Cache(_make_model(), max_num_tokens = 256, max_batch_size = 1, recurrent_dtype = torch.float)
    assert c_fp32.recurrent_layers[(0, 0)].recurrent_state.dtype == torch.float
    assert c_fp32.recurrent_layers[(1, 0)].recurrent_state.dtype == torch.float

    # Verify real Mamba2 sets self.mamba2 = True
    m2 = Mamba2(
        config = None, key = "m2", layer_idx = 0, hidden_size = 64,
        num_heads = 2, num_groups = 1, head_dim = 32, state_size = 16,
        rms_norm_eps = 1e-5, conv_kernel_size = 4,
    )
    assert m2.mamba2 is True
