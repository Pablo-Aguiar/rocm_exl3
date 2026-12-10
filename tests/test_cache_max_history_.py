"""cache_max_history follows the draft length the Generator resolves, and the Generator refuses a
recurrent cache whose history is shorter than its draft (fix/gdn-history-ndt)."""

from argparse import Namespace
from types import SimpleNamespace

import pytest

import exllamav3.generator.generator as generator_mod
from exllamav3.model_init import cache_max_history


def _draft(default = 4):
    return SimpleNamespace(caps = {"default_draft_size": default})


@pytest.mark.parametrize("ndt, draft, ngram, min_len, expected", [
    (2, _draft(4), 0, None, 2),        # -ndt below the drafter default: the default no longer wins
    (6, _draft(4), 0, None, 6),
    (None, _draft(4), 0, None, 4),     # no -ndt: the drafter's default
    (0, _draft(3), 0, None, 3),        # -ndt 0 with a drafter means "default" in the Generator
    (None, None, 3, None, 4),          # n-gram without -ndt drafts 4
    (2, None, 3, None, 2),
    (0, None, 3, None, 0),             # n-gram with -ndt 0 drafts nothing
    (5, None, 0, None, 0),             # -ndt without any drafter is ignored by the Generator
    (2, _draft(4), 0, 3, 3),           # min_draft_len still raises the floor
])
def test_cache_max_history(ndt, draft, ngram, min_len, expected):
    args = Namespace(num_draft_tokens = ndt, ngram_match_min = ngram)
    assert cache_max_history(args, draft, min_len) == expected


def test_cache_max_history_without_draft_args():
    # Parsers built without add_draft_model_args have neither attribute
    assert cache_max_history(Namespace()) == 0


def test_generator_refuses_short_recurrent_history(monkeypatch):
    monkeypatch.setattr(generator_mod, "PageTable", lambda gen, cache: SimpleNamespace(max_pages = 1))
    model = SimpleNamespace(config = SimpleNamespace(vocab_size = 1000), caps = {"recurrent_states": True})
    cache = SimpleNamespace(max_history = 2, max_num_tokens = 256)
    draft = SimpleNamespace(caps = {"default_draft_size": 4})
    with pytest.raises(ValueError, match = "max_history >= 4"):
        generator_mod.Generator(model = model, cache = cache, tokenizer = None, draft_model = draft,
                                draft_cache = SimpleNamespace(max_num_tokens = 256), num_draft_tokens = 4)


def _make_generator(monkeypatch, max_history, recurrent = True, **kw):
    monkeypatch.setattr(generator_mod, "PageTable", lambda gen, cache: SimpleNamespace(max_pages = 1))
    model = SimpleNamespace(config = SimpleNamespace(vocab_size = 1000), caps = {"recurrent_states": recurrent})
    cache = SimpleNamespace(max_history = max_history, max_num_tokens = 256)
    return generator_mod.Generator(model = model, cache = cache, tokenizer = None, **kw)


def _passes_guard(monkeypatch, max_history, **kw):
    """True when construction gets past the history guard (it fails later on the stub objects)"""
    try:
        _make_generator(monkeypatch, max_history, **kw)
    except ValueError as e:
        if "max_history >=" in str(e) or "num_draft_tokens must be" in str(e):
            return False
    except Exception:
        pass
    return True


def test_generator_guard_boundaries(monkeypatch):
    draft = lambda d = 4: dict(draft_model = SimpleNamespace(caps = {"default_draft_size": d}),
                               draft_cache = SimpleNamespace(max_num_tokens = 256))
    assert _passes_guard(monkeypatch, 2, num_draft_tokens = 2, **draft())          # equal is enough
    assert not _passes_guard(monkeypatch, 2, num_draft_tokens = None, **draft(4))  # default 4 > 2
    assert not _passes_guard(monkeypatch, 3, num_draft_tokens = 0, **draft(4))     # 0 means default
    assert not _passes_guard(monkeypatch, 3, ngram_match_min = 2)                  # n-gram drafts 4
    assert _passes_guard(monkeypatch, 4, ngram_match_min = 2)
    assert _passes_guard(monkeypatch, 0, recurrent = False, num_draft_tokens = 4, **draft())
    assert not _passes_guard(monkeypatch, 4, num_draft_tokens = -1, **draft())


def test_model_init_and_generator_agree(monkeypatch):
    # The history model_init sizes is exactly what the Generator drafts: enough (h passes the guard)
    # and not more than needed (h - 1 is refused), for every argument combination
    for ndt in (None, 0, 1, 2, 3, 6):
        for d in (None, 1, 4, 15):
            for ngram in (0, 2):
                if d is not None and ngram:
                    continue
                args = Namespace(num_draft_tokens = ndt, ngram_match_min = ngram)
                kw = dict(num_draft_tokens = ndt, ngram_match_min = ngram)
                if d is not None:
                    kw.update(draft_model = _draft(d), draft_cache = SimpleNamespace(max_num_tokens = 256))
                h = cache_max_history(args, kw.get("draft_model"))
                assert _passes_guard(monkeypatch, h, **kw), (ndt, d, ngram, h)
                if h > 0:
                    assert not _passes_guard(monkeypatch, h - 1, **kw), (ndt, d, ngram, h)
