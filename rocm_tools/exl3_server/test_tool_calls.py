#!/usr/bin/env python3
"""Tests for tool_calls.py. No GPU, model or pytest needed: python test_tool_calls.py"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool_calls import ToolCallParser, parse_call, _schema_types

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}, "metric": {"type": "boolean"},
        "coords": {"type": "object"}, "tags": {"type": "array"}, "ratio": {"type": ["number", "null"]}}}}},
    {"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {
        "query": {"type": "string"}}}}},
]


def run(text: str, parallel: bool = True, pieces: list[int] | None = None) -> tuple[str, list]:
    """Feed text in every given piece size (default: all sizes 1..len) and check they agree.
    Returns (content, [(name, arguments dict)]); call ids are random, so they are not compared."""
    results = set()
    for size in pieces or range(1, len(text) + 1):
        p = ToolCallParser(TOOLS, parallel)
        content, calls = "", []
        for i in range(0, len(text), size):
            d = p.feed(text[i:i + size])
            content += d.get("content", "")
            calls += d.get("tool_calls", [])
        d = p.flush()
        content += d.get("content", "")
        calls += d.get("tool_calls", [])
        assert [c["index"] for c in calls] == list(range(len(calls))), calls
        assert all(c["id"].startswith("call_") and c["type"] == "function" for c in calls)
        results.add((content, json.dumps([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls])))
    assert len(results) == 1, f"chunking changed the result: {results}"
    content, calls = results.pop()
    return content, [tuple(c) for c in json.loads(calls)]


XML_CALL = ("<tool_call>\n<function=get_weather>\n<parameter=city>\nLisboa\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>")


def test_plain_content_untouched():
    assert run("Olá, tudo bem?\n\nSim.") == ("Olá, tudo bem?\n\nSim.", [])


def test_single_xml_call():
    assert run(XML_CALL) == ("", [("get_weather", {"city": "Lisboa", "days": 3})])


def test_content_before_call():
    content, calls = run("Vou verificar o tempo.\n\n" + XML_CALL)
    assert content == "Vou verificar o tempo."
    assert calls == [("get_weather", {"city": "Lisboa", "days": 3})]


def test_two_calls_and_trailing_layout():
    second = "<tool_call>\n<function=search>\n<parameter=query>\nchuva em Lisboa\n</parameter>\n</function>\n</tool_call>"
    content, calls = run(XML_CALL + "\n" + second + "\n")
    assert content == ""
    assert calls == [("get_weather", {"city": "Lisboa", "days": 3}), ("search", {"query": "chuva em Lisboa"})]


def test_parallel_false_keeps_first():
    second = "<tool_call>\n<function=search>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>"
    assert run(XML_CALL + "\n" + second, parallel = False, pieces = [1, 7, 1000]) == \
        ("", [("get_weather", {"city": "Lisboa", "days": 3})])


def test_typed_values():
    body = ("<function=get_weather>\n<parameter=metric>\nTrue\n</parameter>\n<parameter=coords>\n"
            "{\"lat\": 38.7, \"lon\": -9.1}\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n"
            "<parameter=ratio>\nnull\n</parameter>\n<parameter=city>\n42\n</parameter>\n</function>")
    assert parse_call(body, _schema_types(TOOLS)) == ("get_weather", {
        "metric": True, "coords": {"lat": 38.7, "lon": -9.1}, "tags": ["a", "b"], "ratio": None, "city": "42"})


def test_multiline_string_value_kept():
    body = "<function=search>\n<parameter=query>\nlinha 1\n\nlinha 2\n</parameter>\n</function>"
    assert parse_call(body, _schema_types(TOOLS)) == ("search", {"query": "linha 1\n\nlinha 2"})


def test_unknown_function_and_param_stay_strings():
    body = "<function=other>\n<parameter=n>\n5\n</parameter>\n</function>"
    assert parse_call(body, _schema_types(TOOLS)) == ("other", {"n": "5"})


def test_hermes_json_call():
    text = "<tool_call>\n{\"name\": \"search\", \"arguments\": {\"query\": \"exl3\"}}\n</tool_call>"
    assert run(text) == ("", [("search", {"query": "exl3"})])


def test_malformed_call_is_content():
    text = "Antes <tool_call>isto não é uma chamada</tool_call> depois"
    assert run(text) == ("Antes<tool_call>isto não é uma chamada</tool_call> depois", [])


def test_unterminated_call_at_eos_still_parsed():
    text = "<tool_call>\n<function=search>\n<parameter=query>\nabc\n</parameter>\n</function>\n"
    assert run(text) == ("", [("search", {"query": "abc"})])


def test_unterminated_garbage_returned_as_content():
    assert run("x <tool_call>sem fim") == ("x<tool_call>sem fim", [])


def test_partial_tag_lookalike_is_text():
    assert run("a <tool_cal b") == ("a <tool_cal b", [])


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
