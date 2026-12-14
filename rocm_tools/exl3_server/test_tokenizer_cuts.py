#!/usr/bin/env python3
"""compat.guard_long_input_cuts: long prompts tokenize as the whole text does.

    EXL3_TEST_MODEL_DIRS=/models/Qwen-exl3 python test_tokenizer_cuts.py

The unit tests run anywhere. The real ones need a checkpoint's tokenizer (nothing is loaded to a
device) and are skipped without EXL3_TEST_MODEL_DIRS. They build a chat-shaped prompt of about 80k
characters whose code has indented blank lines, the case that made v1.6.7's parallel cuts change
the ids, and check through the installed library's Tokenizer.encode, as the server calls it, that
the ids equal the single-pass encoding and that the next turn of the conversation keeps them as
its prefix (what the prefix cache needs). Run in its own process: the guard changes a module
global of the installed library."""

import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compat


def fake_module(**attrs):
    return types.SimpleNamespace(_CHUNK_MIN_CHARS = 32768, **attrs)


def test_unchecked_cuts_are_disabled():
    m = fake_module(_split_chunks = lambda text: [text])
    note = compat.guard_long_input_cuts(m)
    assert note and "one pass" in note, note
    assert m._CHUNK_MIN_CHARS == sys.maxsize


def test_checked_cuts_are_left_alone():
    m = fake_module(_split_chunks = lambda text: [text], _cut_positions = lambda text: [])
    assert compat.guard_long_input_cuts(m) is None
    assert m._CHUNK_MIN_CHARS == 32768
    m = fake_module(_cut_positions = lambda text: [])
    assert compat.guard_long_input_cuts(m) is None
    assert m._CHUNK_MIN_CHARS == 32768


def test_library_without_long_input_path():
    m = types.SimpleNamespace()
    assert compat.guard_long_input_cuts(m) is None
    assert not hasattr(m, "_CHUNK_MIN_CHARS")


CODE = "".join(f"def f{i}(x):\n    return x + {i}\n    \n# comment line {i} with words\n" for i in range(1200))


def history(turns: int) -> str:
    s = ""
    for t in range(turns):
        user = f"Review this:\n{CODE}" if t == 0 else "and now?"
        s += f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\nOk, turn {t}.\n \nDone.<|im_end|>\n"
    return s


def prompt(turns: int) -> str:
    return history(turns) + "<|im_start|>assistant\n"


def model_dirs() -> list[Path]:
    raw = os.environ.get("EXL3_TEST_MODEL_DIRS", "")
    return [Path(p) for p in raw.split(os.pathsep) if p]


def test_real_prompt_matches_single_pass():
    dirs = model_dirs()
    if not dirs:
        print("skip test_real_prompt_matches_single_pass (no EXL3_TEST_MODEL_DIRS)")
        return "skipped"
    from exllamav3 import Config, Tokenizer
    note = compat.guard_long_input_cuts()
    print(f"     guard: {note or 'not needed (library checks its cuts, or has no long-input path)'}")
    one, two = prompt(1), prompt(2)
    assert len(one) > 65536, len(one)
    for d in dirs:
        tok = Tokenizer.from_config(Config.from_directory(str(d)))
        enc = lambda text: tok.encode(text, encode_special_tokens = True).flatten().tolist()
        ids1, ids2, past = enc(one), enc(two), enc(history(1))
        whole = tok.tokenizer.encode(one, add_special_tokens = False).ids
        assert ids1 == whole, f"{d.name}: ids differ from the single-pass encoding"
        # Turn 1's messages end at <|im_end|>\n before a special token: both prompts start with them
        assert ids1[:len(past)] == past and ids2[:len(past)] == past, \
            f"{d.name}: the next turn does not keep the first turn's tokens as its prefix"
        print(f"     {d.name}: {len(ids1)} tokens, equal to single pass, prefix kept")


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    skipped = 0
    for name, fn in tests:
        if fn() == "skipped":
            skipped += 1
        else:
            print(f"ok  {name}")
    print(f"{len(tests) - skipped} tests passed, {skipped} skipped")
