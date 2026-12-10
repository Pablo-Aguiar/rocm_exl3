"""fp16 GatedDeltaNet recurrent state (b87823e6 + -rs16) outside the recurrent kernel itself: the batched
history rewind, checkpoint stash/unstash, the chunked prefill path's fp32 round trip, and the -rs16 flag."""
from argparse import ArgumentParser
from types import SimpleNamespace

import pytest
import torch

from exllamav3 import model_init
from exllamav3.modules.gated_delta_net import GDNLayerState, _collect_rewind_jobs, _dispatch_rewind_jobs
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
@pytest.mark.parametrize("dtype", [torch.float, torch.half])
@pytest.mark.parametrize("last_history, num_tokens", [(4, 1), (4, 3), (2, 2), (3, 0)])
def test_batched_rewind_matches_reference(dtype, last_history, num_tokens):
    batched, ref = _state(dtype), _state(dtype)
    _dispatch_rewind_jobs(_collect_rewind_jobs([batched], 1, last_history, num_tokens))
    ref.rewind(1, last_history, num_tokens)
    torch.cuda.synchronize()
    assert torch.equal(batched.recurrent_state, ref.recurrent_state)
    assert torch.equal(batched.conv_state, ref.conv_state)
    if num_tokens:
        assert torch.equal(batched.recurrent_state[1, 0], batched.recurrent_state[1, last_history + 1 - num_tokens])


@gpu
def test_stash_unstash_and_checkpoint_size_fp16():
    st = _state(torch.half)
    s, c = st.stash(2)
    assert s.dtype == torch.half and not s.is_cuda
    saved = st.recurrent_state[2, :1].clone()
    st.recurrent_state[2].zero_()
    st.unstash(2, (s, c))
    assert torch.equal(st.recurrent_state[2, :1], saved)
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


def test_rs16_flag_and_fp32_only_modules():
    p = ArgumentParser()
    model_init.add_args(p, cache = True)
    assert p.parse_args(["-m", "x", "-rs16"]).recurrent_state_fp16
    assert not p.parse_args(["-m", "x"]).recurrent_state_fp16
    assert Mamba2.gdn_state_dtype == torch.float
