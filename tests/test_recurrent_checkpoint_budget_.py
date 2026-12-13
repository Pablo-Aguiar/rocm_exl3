"""
Recurrent checkpoint budget (turboderp 09318079).

RecurrentCache.put() evicts until the incoming checkpoint fits. A checkpoint larger than the whole
budget (-rcs below one state's size, -rcs 0 included) never fits: before the fix put() evicted every
stored checkpoint and then raised KeyError from popitem() on the empty cache, inside the generator.
It now skips that checkpoint and leaves the stored ones alone.

The two cases are upstream's, from tests/cache/test_recurrent_cache.py (a layout this tree does not
have), with the helpers they need. No GPU or model needed.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from exllamav3.cache import recurrent
from exllamav3.cache.recurrent import RecurrentCache, host_pool

pytestmark = pytest.mark.nogpu


@pytest.fixture(autouse = True)
def fresh_pool(monkeypatch):
    # host_pool is process-global: start every test from an empty free list and freed-bytes counter
    monkeypatch.setattr(recurrent, "_freed_bytes", 0)
    host_pool.free.clear()
    yield
    host_pool.free.clear()


class FakeState:
    """Stand-in for a recurrent layer state: stash() copies two tensors into pooled host buffers."""

    def __init__(self, position, rows = 64):
        self.position = position
        self.rows = rows
        self.checkpoint_size = 2 * rows * 1024 * 2

    def stash(self):
        return {
            "position": self.position,
            "checkpoint_size": self.checkpoint_size,
            "a": recurrent.host_copy(torch.ones(self.rows, 1024, dtype = torch.float16)),
            "b": recurrent.host_copy(torch.ones(self.rows, 1024, dtype = torch.float16)),
        }


def make_cache(max_size = 10 * 1024**2):
    return RecurrentCache(SimpleNamespace(loaded_tp = False), max_size)


@pytest.mark.parametrize("budget", [0, 4095, 4096])
def test_put_budget_boundary(budget, monkeypatch):
    state = FakeState(position = 256, rows = 1)  # 4096-byte checkpoint
    cache = make_cache(budget)
    stash = Mock(wraps = state.stash)
    monkeypatch.setattr(state, "stash", stash)
    cache.put("checkpoint", state)
    if budget < 4096:
        stash.assert_not_called()
        assert not cache and cache.current_size == 0
    else:
        stash.assert_called_once_with()
        assert cache["checkpoint"]["checkpoint_size"] == cache.current_size == 4096


def test_put_oversized_preserves_existing_checkpoint():
    cache = make_cache(4096)
    cache.put("existing", FakeState(position = 256, rows = 1))
    saved, metrics = cache["existing"], cache.metrics.copy()
    incoming = SimpleNamespace(checkpoint_size = 4097, stash = Mock())
    cache.put("oversized", incoming)
    incoming.stash.assert_not_called()
    assert list(cache) == ["existing"] and cache["existing"] is saved
    assert cache.current_size == 4096
    assert cache.metrics == metrics
