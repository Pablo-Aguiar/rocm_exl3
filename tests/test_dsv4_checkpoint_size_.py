"""
DeepSeek-V4 recurrent checkpoint size (turboderp b995f660).

RecurrentCache evicts on the size a layer state declares, so get_checkpoint_size() must bound what
stash() copies at every position: the SWA ring slice is min(ring_rows, position) rows, not just
`window` rows, plus the full compressor / indexer buffers and overlap snapshots. Built on meta
tensors from the module geometry; no GPU or model needed.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from types import SimpleNamespace as NS
from exllamav3.cache.dsa import DSV4LayerState

pytestmark = pytest.mark.nogpu


def _module(layer_type):
    # DeepSeek-V4-Flash geometry: head_dim 576 (rope 64), SWA window 128
    m = NS(head_dim = 576, rope_head_dim = 64, layer_type = layer_type, sliding_window = 128, compressor = None)
    if layer_type in ("csa", "hca"):
        m.compress_rate = 4 if layer_type == "csa" else 128
        m.compressor = NS(wkv = NS(out_features_unpadded = 2 * 576))
        m.index_head_dim = 128
        m.indexer = NS(wkv = NS(out_features_unpadded = 2 * 128))
    return m


def _stashed_bytes(state, position):
    # What stash(slot, position) copies, from the tensor shapes alone
    ring = state.ring[0, :min(state.ring_rows, position)]
    n = ring.numel() * ring.element_size()
    for t in state._tensors()[1:]:
        n += t[0].numel() * t.element_size()
    return n


@pytest.mark.parametrize("layer_type", ["swa", "csa", "hca"])
def test_checkpoint_size_bounds_stash(layer_type):
    state = DSV4LayerState(_module(layer_type), max_batch_size = 1, max_history = 16, cache_id = 0)
    declared = state.get_checkpoint_size()
    # Below the window, between window and ring, past the ring
    positions = [1, state.window - 1, state.window + 1, state.ring_rows - 1, state.ring_rows,
                 state.ring_rows + 1, 4 * state.ring_rows]
    for p in positions:
        assert _stashed_bytes(state, p) <= declared, f"position {p}"
    # The bound is tight at a full ring
    assert _stashed_bytes(state, state.ring_rows) == declared


def test_swa_ring_counted_in_full():
    state = DSV4LayerState(_module("swa"), max_batch_size = 1, max_history = 16, cache_id = 0)
    assert state.ring_rows > state.window
    assert state.get_checkpoint_size() == state.ring_rows * 576 * 2
