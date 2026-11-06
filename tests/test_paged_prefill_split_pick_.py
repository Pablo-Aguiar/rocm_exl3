"""
Regression for turboderp 89c35cea: the paged prefill tile pick is cached per launch constant, and the kv split
(IS_SPLIT, a different kernel with its own shared-memory footprint) was not one of them. A pick made on an
unsplit chunk (short kv range) was reused for a later chunk of the same prompt whose kv range splits, so on a
device where the split kernel is larger the launch failed. The key now carries, per candidate q tile, whether
that chunk splits; the two chunks below must get separate picks, and both must still match a torch reference.

On gfx1100 at these head dims the split and unsplit footprints happen to be equal (32 or 64 KiB), so the
failure itself does not reproduce here; the test checks the key instead.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

import exllamav3.modules.attention_fn.triton_paged as tp
from exllamav3.constants import PAGE_SIZE

device = "cuda:0"
H, KVH, Q = 16, 2, 1024


def _chunk(past, hd, seed):
    torch.manual_seed(seed)
    T = past + Q
    pages = -(-T // PAGE_SIZE)
    kc = torch.randn((pages, PAGE_SIZE, KVH, hd), dtype = torch.half, device = device) * 0.5
    vc = torch.randn_like(kc)
    bt = torch.arange(pages, device = device, dtype = torch.int32).view(1, pages)
    sl = torch.full((1,), past, dtype = torch.int32, device = device)
    k = torch.randn((1, Q, KVH, hd), dtype = torch.half, device = device) * 0.5
    v = torch.randn_like(k)
    q = torch.randn((1, Q, H, hd), dtype = torch.half, device = device) * 0.5
    out = tp.paged_attn_triton_prefill(q, k, v, kc, vc, bt, sl, causal = True)
    # Reference on the last 64 query rows (the cache holds the appended k/v after the call)
    kk = kc.view(1, -1, KVH, hd)[:, :T].repeat_interleave(H // KVH, 2).float()
    vv = vc.view(1, -1, KVH, hd)[:, :T].repeat_interleave(H // KVH, 2).float()
    s = torch.einsum("bqhd,bkhd->bhqk", q[:, -64:].float(), kk) * hd ** -0.5
    qpos = (T - 64 + torch.arange(64, device = device)).view(64, 1)
    s = s.masked_fill(~(torch.arange(T, device = device).view(1, T) <= qpos).view(1, 1, 64, T), -float("inf"))
    ref = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s, -1), vv)
    return (out[:, -64:].float() - ref).abs().max().item() / ref.abs().max().item()


@pytest.mark.parametrize("hd", [128, 256])
def test_split_chunk_gets_its_own_pick(hd, monkeypatch):
    keys = []
    orig = tp.pick_config
    def recording(dev, name, key, candidates, probe):
        if name == "paged_attn_prefill":
            keys.append(key)
        return orig(dev, name, key, candidates, probe)
    monkeypatch.setattr(tp, "pick_config", recording)

    err_unsplit = _chunk(0, hd, 1)        # kv range 1024: never split
    err_split = _chunk(16384, hd, 2)      # kv range 17408 (>= 8192): the split heuristic splits it
    assert err_unsplit < 2e-3 and err_split < 2e-3, (err_unsplit, err_split)
    assert len(keys) == 2
    assert keys[0] != keys[1], "the split chunk reused the unsplit chunk's tile pick"
