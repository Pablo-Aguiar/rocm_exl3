#!/usr/bin/env python3
"""Tests for messages.py. No GPU, model or pytest needed: python test_messages.py"""

import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastapi import HTTPException
from messages import normalize_messages, substitute_placeholders

PNG_A = b"\x89PNG\r\n\x1a\nAAAA"
PNG_B = b"\x89PNG\r\n\x1a\nBBBB"


def data_url(b: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(b).decode()}"


def image_part(b: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": data_url(b)}}


def raises_400(fn) -> str:
    try:
        fn()
    except HTTPException as e:
        assert e.status_code == 400, e.status_code
        return e.detail
    raise AssertionError("expected HTTPException(400)")


def test_text_only_unchanged():
    msgs, imgs = normalize_messages([
        {"role": "system", "content": "Seja breve."},
        {"role": "user", "content": [{"type": "text", "text": "Olá, "}, {"type": "text", "text": "mundo"}]},
    ])
    assert msgs == [{"role": "system", "content": "Seja breve."}, {"role": "user", "content": "Olá, mundo"}]
    assert imgs == []


def test_images_in_document_order():
    msgs, imgs = normalize_messages([
        {"role": "user", "content": [image_part(PNG_A), {"type": "text", "text": "e esta?"}]},
        {"role": "assistant", "content": "Um gato."},
        {"role": "user", "content": [{"type": "text", "text": "compare com"}, image_part(PNG_B)]},
    ])
    assert imgs == [PNG_A, PNG_B]
    assert msgs[0]["content"] == [{"type": "image"}, {"type": "text", "text": "e esta?"}]
    assert msgs[2]["content"] == [{"type": "text", "text": "compare com"}, {"type": "image"}]
    assert msgs[1] == {"role": "assistant", "content": "Um gato."}


def test_bare_string_image_url():
    _, imgs = normalize_messages([{"role": "user", "content": [{"type": "image_url", "image_url": data_url(PNG_A)}]}])
    assert imgs == [PNG_A]


def test_rejects_remote_url():
    part = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    assert "data:" in raises_400(lambda: normalize_messages([{"role": "user", "content": [part]}]))


def test_rejects_bad_base64():
    part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@"}}
    raises_400(lambda: normalize_messages([{"role": "user", "content": [part]}]))


def test_rejects_non_base64_data_url():
    part = {"type": "image_url", "image_url": {"url": "data:image/png,abc"}}
    raises_400(lambda: normalize_messages([{"role": "user", "content": [part]}]))


def test_rejects_image_in_system():
    raises_400(lambda: normalize_messages([{"role": "system", "content": [image_part(PNG_A)]}]))


def test_rejects_video():
    part = {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}
    raises_400(lambda: normalize_messages([{"role": "user", "content": [part]}]))


def test_assistant_reasoning_split():
    msgs, _ = normalize_messages([{"role": "assistant", "content": "<think>hmm</think>\n\nResposta"}])
    assert msgs[0] == {"role": "assistant", "content": "Resposta", "reasoning_content": "hmm"}


def test_tool_fields_pass_through():
    calls = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"x\": 1}"}}]
    msgs, _ = normalize_messages([
        {"role": "assistant", "content": None, "tool_calls": calls},
        {"role": "tool", "tool_call_id": "c1", "name": "f", "content": "42"},
    ])
    assert msgs[0]["content"] == ""
    assert msgs[0]["tool_calls"] == [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"x": 1}}}]
    assert calls[0]["function"]["arguments"] == "{\"x\": 1}"      # request left untouched
    assert msgs[1] == {"role": "tool", "content": "42", "tool_call_id": "c1", "name": "f"}


def test_tool_call_arguments_forms():
    def args_of(a):
        msgs, _ = normalize_messages([{"role": "assistant", "content": "",
                                       "tool_calls": [{"function": {"name": "f", "arguments": a}}]}])
        return msgs[0]["tool_calls"][0]["function"]["arguments"]
    assert args_of({"y": 2}) == {"y": 2}
    assert args_of("") == {} and args_of(None) == {}
    raises_400(lambda: args_of("{not json"))
    raises_400(lambda: args_of("[1, 2]"))


def test_substitute_placeholders_in_order():
    ph = "<|vision_start|><|image_pad|><|vision_end|>"
    out = substitute_placeholders(f"a{ph}b{ph}c", ph, ["<A>", "<B>"])
    assert out == "a<A>b<B>c"


def test_substitute_placeholders_count_mismatch():
    raises_400(lambda: substitute_placeholders("a<p>b", "<p>", ["<A>", "<B>"]))


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok   {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {e!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
