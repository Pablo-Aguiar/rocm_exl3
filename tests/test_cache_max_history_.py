"""Generator recurrent cache max_history guards (L-044 / native v1.7.2).

Native v1.7.2 inlines max_history sizing in model_init.init() and enforces in Generator.__init__
that target and recurrent draft caches carry enough history for the configured speculative pass
length (num_draft_tokens, n-gram draft default, hybrid_draft_tokens) and that num_draft_tokens >= 0.
"""

from types import SimpleNamespace

import pytest

import exllamav3.generator.generator as generator_mod

pytestmark = pytest.mark.nogpu


def _draft(default = 4, recurrent = False, dflash = False):
    caps = {"default_draft_size": default}
    if recurrent:
        caps["recurrent_states"] = True
    if dflash:
        caps["dflash_draft"] = True
    return SimpleNamespace(caps = caps)


def _make_generator(monkeypatch, max_history, recurrent = True, **kw):
    monkeypatch.setattr(generator_mod, "PageTable", lambda gen, cache: SimpleNamespace(max_pages = 1))
    model = SimpleNamespace(config = SimpleNamespace(vocab_size = 1000), caps = {"recurrent_states": recurrent})
    cache = SimpleNamespace(max_history = max_history, max_num_tokens = 256, owner_serial = 0,
                            reset_states = lambda: None)
    return generator_mod.Generator(model = model, cache = cache, tokenizer = None, **kw)


def _passes_guard(monkeypatch, max_history, **kw):
    """True when construction gets past the history/draft-token guard (fails later on stub objects)."""
    try:
        _make_generator(monkeypatch, max_history, **kw)
    except ValueError as e:
        if "max_history >=" in str(e) or "num_draft_tokens must be" in str(e):
            return False
    except Exception:
        pass
    return True


def test_generator_refuses_short_recurrent_history(monkeypatch):
    monkeypatch.setattr(generator_mod, "PageTable", lambda gen, cache: SimpleNamespace(max_pages = 1))
    model = SimpleNamespace(config = SimpleNamespace(vocab_size = 1000), caps = {"recurrent_states": True})
    cache = SimpleNamespace(max_history = 2, max_num_tokens = 256, owner_serial = 0, reset_states = lambda: None)
    draft = _draft(4)
    draft_cache = SimpleNamespace(max_num_tokens = 256, max_history = 4, owner_serial = 0,
                                  reset_states = lambda: None)
    with pytest.raises(ValueError, match = "max_history >= 4"):
        generator_mod.Generator(model = model, cache = cache, tokenizer = None, draft_model = draft,
                                draft_cache = draft_cache, num_draft_tokens = 4)


def test_generator_guard_boundaries(monkeypatch):
    draft = lambda d = 4, **k: dict(
        draft_model = _draft(d, **k),
        draft_cache = SimpleNamespace(max_num_tokens = 256, max_history = d, owner_serial = 0,
                                      reset_states = lambda: None),
    )
    assert _passes_guard(monkeypatch, 2, num_draft_tokens = 2, **draft())          # equal is enough
    assert not _passes_guard(monkeypatch, 2, num_draft_tokens = None, **draft(4))  # default 4 > 2
    assert not _passes_guard(monkeypatch, 3, num_draft_tokens = 0, **draft(4))     # 0 means default
    assert not _passes_guard(monkeypatch, 3, ngram_match_min = 2)                  # n-gram drafts 4
    assert _passes_guard(monkeypatch, 4, ngram_match_min = 2)
    assert not _passes_guard(monkeypatch, 7, hybrid_draft_tokens = 8, **draft(4))  # hybrid raises floor
    assert _passes_guard(monkeypatch, 8, hybrid_draft_tokens = 8, **draft(4))
    assert _passes_guard(monkeypatch, 0, recurrent = False, num_draft_tokens = 4, **draft())
    assert not _passes_guard(monkeypatch, 4, num_draft_tokens = -1, **draft())


def test_generator_refuses_short_recurrent_draft_cache_history(monkeypatch):
    draft_cache = SimpleNamespace(max_num_tokens = 256, max_history = 1, owner_serial = 0,
                                  reset_states = lambda: None)
    assert not _passes_guard(
        monkeypatch, 4, num_draft_tokens = 2,
        draft_model = _draft(4, recurrent = True), draft_cache = draft_cache,
    )
    draft_cache_ok = SimpleNamespace(max_num_tokens = 256, max_history = 2, owner_serial = 0,
                                     reset_states = lambda: None)
    assert _passes_guard(
        monkeypatch, 4, num_draft_tokens = 2,
        draft_model = _draft(4, recurrent = True), draft_cache = draft_cache_ok,
    )
    # DFlash recurrent drafters manage their own draft cache replay and are exempt from draft_cache.max_history
    draft_cache_zero = SimpleNamespace(max_num_tokens = 256, max_history = 0, owner_serial = 0,
                                       reset_states = lambda: None)
    assert _passes_guard(
        monkeypatch, 4, num_draft_tokens = 2,
        draft_model = _draft(4, recurrent = True, dflash = True), draft_cache = draft_cache_zero,
    )


def test_model_init_max_history_formula_satisfies_generator_guard(monkeypatch):
    # Mirror model_init.init() max_history sizing and verify it never under-sizes Generator's floor
    for ndt in (None, 0, 1, 2, 3, 6):
        for d in (None, 1, 4, 15):
            for ngram in (0, 2):
                for hybrid in (0, 8):
                    if d is not None and ngram:
                        continue
                    draft_model = _draft(d) if d is not None else None
                    h = max(
                        0,
                        draft_model.caps.get("default_draft_size", 4) if draft_model else 0,
                        ndt or 0,
                        4 if (ngram and not ndt) else 0,
                        hybrid or 0,
                    )
                    kw = dict(num_draft_tokens = ndt, ngram_match_min = ngram, hybrid_draft_tokens = hybrid)
                    if draft_model is not None:
                        kw.update(
                            draft_model = draft_model,
                            draft_cache = SimpleNamespace(max_num_tokens = 256, max_history = h,
                                                          owner_serial = 0, reset_states = lambda: None),
                        )
                    assert _passes_guard(monkeypatch, h, **kw), (ndt, d, ngram, hybrid, h)
