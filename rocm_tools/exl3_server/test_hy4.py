#!/usr/bin/env python3
"""Hy4 (Tencent Hy4-flash) dialect: reasoning split, native tool call parsing, ChatOutput, template
kwargs, history. Needs torch and the library (ChatOutput cases), no GPU or model: python test_hy4.py

The template tests need the checkpoint's chat template (Tencent Hy license, not copied here):
EXL3_TEST_HY4_DIR=/models/Hy4-flash-exl3 python test_hy4.py (skipped without it)."""

import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import hy4
from hy4 import (CALL_CLOSE, CALL_OPEN, CALLS_CLOSE, CALLS_OPEN, KEY_CLOSE, KEY_OPEN, THINK_CLOSE, THINK_OPEN,
                 VALUE_CLOSE, VALUE_OPEN, Hy4ToolCallParser)
from messages import normalize_messages
from reasoning import ReasoningSplitter
import server as S

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}, "units": {"type": ["string", "null"]},
    "opts": {"type": "object"}}}}},
         {"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {
             "path": {"type": "string"}, "content": {"type": "string"}}}}}]


def call(name, **args):
    body = "".join(f"{KEY_OPEN}{k}{KEY_CLOSE}{VALUE_OPEN}{v}{VALUE_CLOSE}" for k, v in args.items())
    return f"{CALL_OPEN}{name}{body}{CALL_CLOSE}"


TRICKY = "def f():\n    return '<b>' + \"</tool_call>\" + '<parameter=x>'\n"
ANSWER = "Need the weather.\n" + THINK_CLOSE + "Checking." + CALLS_OPEN + \
    call("get_weather", city="Lisboa", days="3", units="null", opts='{"a": [1, 2]}') + \
    call("write_file", path="a.py", content=TRICKY) + CALLS_CLOSE
EXPECTED_CALLS = [("get_weather", {"city": "Lisboa", "days": 3, "units": None, "opts": {"a": [1, 2]}}),
                  ("write_file", {"path": "a.py", "content": TRICKY})]


def merge_calls(deltas):
    """tool_calls deltas -> [(name, arguments dict)]"""
    acc = {}
    for d in deltas:
        e = acc.setdefault(d["index"], {"name": "", "arguments": ""})
        e["name"] += d.get("function", {}).get("name", "")
        e["arguments"] += d.get("function", {}).get("arguments", "")
    return [(e["name"], json.loads(e["arguments"])) for _, e in sorted(acc.items())]


def pieces(text, cuts):
    cuts = sorted(set(c for c in cuts if 0 < c < len(text)))
    return [text[a:b] for a, b in zip([0] + cuts, cuts + [len(text)])]


def run(chunks, stream, opened=True, tools=TOOLS, parallel=True):
    """What ChatOutput does for Hy4 (reasoning_format auto): (reasoning, content, calls)."""
    sp, tp = ReasoningSplitter(opened, THINK_OPEN, THINK_CLOSE), Hy4ToolCallParser(tools, parallel, stream)
    reasoning, content, deltas = "", "", []
    for i, c in enumerate(list(chunks) + [None]):
        r, a = sp.feed(c) if c is not None else sp.flush()
        reasoning += r
        out = tp.feed(a) if a else {}
        if c is None:
            tail = tp.flush()
            out["content"] = out.get("content", "") + tail.get("content", "")
            out.setdefault("tool_calls", []).extend(tail.get("tool_calls", []))
        content += out.get("content", "")
        deltas += out.get("tool_calls", [])
    return reasoning, content, merge_calls(deltas)


# --- the parser -------------------------------------------------------------------------------
def test_reasoning_and_calls_any_chunking():
    rnd = random.Random(7)
    splits = [[k] for k in range(0, len(ANSWER), 3)] + [rnd.sample(range(len(ANSWER)), 25) for _ in range(40)]
    for stream in (False, True):
        for cuts in splits + [[], list(range(len(ANSWER)))]:
            r, c, calls = run(pieces(ANSWER, cuts), stream)
            assert (r, c, calls) == ("Need the weather.", "Checking.", EXPECTED_CALLS), (stream, cuts[:3], r, c, calls)


def test_values_are_data():
    # Qwen's tags and odd keys inside Hy4 values/keys are just text
    for stream in (False, True):
        text = "x" + THINK_CLOSE + CALLS_OPEN + call("write_file", path="x>y", content="A</tool_call>B") + CALLS_CLOSE
        r, c, calls = run(pieces(text, range(0, len(text), 5)), stream)
        assert (c, calls) == ("", [("write_file", {"path": "x>y", "content": "A</tool_call>B"})]), (stream, c, calls)
        text = "x" + THINK_CLOSE + call("get_weather", **{"x>y": "1"})
        assert run([text], stream)[2] == [("get_weather", {"x>y": "1"})]


def test_call_considered_while_reasoning_is_not_a_call():
    text = "Maybe " + CALLS_OPEN + call("get_weather", city="Porto") + CALLS_CLOSE + " no." + THINK_CLOSE + "Resposta"
    for stream in (False, True):
        r, c, calls = run(pieces(text, range(0, len(text), 4)), stream)
        assert calls == [] and c == "Resposta" and "get_weather" in r, (stream, r, c, calls)
    # An unpaired <tool_calls> while reasoning does not swallow the answer
    text = "cite " + CALLS_OPEN + " only" + THINK_CLOSE + "Answer."
    assert run([text], True)[1] == "Answer."


def test_streamed_values_go_out_before_the_call_ends():
    tp = Hy4ToolCallParser(TOOLS, stream=True)
    out = tp.feed(CALL_OPEN + "write_file" + KEY_OPEN + "content" + KEY_CLOSE + VALUE_OPEN + "line one\nline")
    args = "".join(d["function"].get("arguments", "") for d in out.get("tool_calls", []))
    assert out["tool_calls"][0]["function"]["name"] == "write_file", out
    assert args == '{"content": "line one\\nline', args


def test_eos_inside_a_call():
    head = "x" + THINK_CLOSE + CALLS_OPEN + CALL_OPEN + "get_weather" + KEY_OPEN + "city" + KEY_CLOSE
    for stream in (False, True):
        # Value cut short: kept; key without a value: dropped; a second key in the gap does not merge
        assert run([head + VALUE_OPEN + "Por", "to"], stream)[2] == [("get_weather", {"city": "Porto"})]
        assert run([head], stream)[2] == [("get_weather", {})], stream
        assert run([head + KEY_OPEN + "days" + KEY_CLOSE + VALUE_OPEN + "2" + VALUE_CLOSE], stream)[2] == \
            [("get_weather", {"days": 2})]
        assert run(["x" + THINK_CLOSE + CALL_OPEN + "get_weather"], stream)[2] == [("get_weather", {})]


def test_outer_close_before_inner_and_text_after():
    text = "x" + THINK_CLOSE + CALLS_OPEN + CALL_OPEN + "get_weather" + KEY_OPEN + "city" + KEY_CLOSE + VALUE_OPEN \
        + "Faro" + VALUE_CLOSE + CALLS_CLOSE + "Depois."
    for stream in (False, True):
        assert run(pieces(text, range(0, len(text), 3)), stream)[1:] == ("Depois.", [("get_weather", {"city": "Faro"})])


def test_answer_without_tools_or_reasoning():
    text = "Plain answer with <b>html</b>, <tool_call> as text and a < sign."
    for cuts in ([], range(len(text))):
        assert run(pieces(text, cuts), True, opened=False, tools=None)[:2] == ("", text)
    assert run(["Olá!"], False, opened=False) == ("", "Olá!", [])


def test_parallel_false_keeps_first_call():
    text = "x" + THINK_CLOSE + call("get_weather", city="A") + call("get_weather", city="B")
    for stream in (False, True):
        assert run([text], stream, parallel=False)[2] == [("get_weather", {"city": "A"})]


# --- ChatOutput -------------------------------------------------------------------------------
class FakeJob:
    """Counters as the library's Job has them: tokens sampled so far and forced tokens queued."""

    def __init__(self):
        self.injected = []
        self.new_tokens = 0
        self.rq_new_tokens = 0
        self.forced_ids = None
        self.forced_index = 0

    def constrain_output_now(self, text):
        self.injected.append(text)
        self.forced_ids = torch.zeros((1, 1), dtype=torch.long)
        self.forced_index = 0


class FakeTokenizer:
    """One token per piece: ids index self.vocab (pieces are registered as the chunks are built)."""

    def __init__(self, tail):
        self.tail = tail
        self.vocab = []

    def decode(self, ids, decode_special_tokens=False):
        return [self.tail]

    def get_id_to_piece_list(self, include_special_tokens=False):
        return self.vocab

    def single_id(self, piece):
        if piece not in self.vocab:
            self.vocab.append(piece)
        return self.vocab.index(piece)

    def ids(self, pieces):
        return [self.single_id(piece) for piece in pieces]


GEN_PROMPT = "<｜hy_middle:opensource｜>" + THINK_OPEN


def chat(chunks, tail=GEN_PROMPT, rf="auto", stream=True, control_at=None, tools=TOOLS, prefix=None, lag=0,
         **req):
    """ChatOutput over chunks; a chunk is a text (one token), a list of pieces (one token each) or
    (pieces, text) for a text that differs from the pieces (UTF-8 repaired, special tokens left out).
    lag: tokens the job has sampled beyond what the server has received when /control comes."""
    tok = FakeTokenizer(tail)
    S.state.tokenizer = tok
    S.state.msg_format, S.state.control_ids, S.state.tag_dialect = None, None, hy4.NAME
    S.state.reasoning_default = "none"
    body = S.ChatCompletionRequest(messages=[{"role": "user", "content": "x"}], stream=stream, tools=tools,
                                   reasoning_format=rf, **req)
    body._hy4_prefix = prefix
    job = FakeJob()
    out = S.ChatOutput(body, torch.tensor([[1, 2, 3]], dtype=torch.long), job)
    acc = {}
    for k, chunk in enumerate(chunks):
        parts, text = chunk if isinstance(chunk, tuple) else (chunk if isinstance(chunk, list) else [chunk], None)
        r = {"text": "".join(parts) if text is None else text, "token_ids": torch.tensor([tok.ids(parts)], dtype=torch.long)}
        job.new_tokens += len(parts)
        S.merge_delta(acc, out.feed(r))
        if control_at == k:
            job.new_tokens += lag
            assert out.end_reasoning()
            job.new_tokens -= lag
    S.merge_delta(acc, out.flush())
    calls = merge_calls(acc.pop("tool_calls", []))
    return acc, calls, job, out


def test_chat_output_auto_and_raw():
    chunks = pieces(ANSWER, range(0, len(ANSWER), 6))
    for stream in (False, True):
        acc, calls, _, out = chat(chunks, stream=stream)
        assert acc == {"reasoning_content": "Need the weather.", "content": "Checking."}, acc
        assert calls == EXPECTED_CALLS and out.made_tool_calls
        # reasoning_format none: the output verbatim (the opening tag was the prompt's), calls still parsed
        # from the answer only
        acc, calls, _, _ = chat(chunks, rf="none", stream=stream)
        assert acc == {"content": "Need the weather.\n" + THINK_CLOSE + "Checking."}, acc
        assert calls == EXPECTED_CALLS
    acc, calls, _, _ = chat(["Maybe " + call("get_weather", city="Porto") + THINK_CLOSE, "Resposta"], rf="none")
    assert calls == [] and acc["content"].endswith(THINK_CLOSE + "Resposta"), acc


def test_budget_end_injects_hy4_tag_and_never_leaks():
    # The injected tag closes the reasoning
    acc, _, job, out = chat(["plan", " more", THINK_CLOSE, "A", "B"], control_at=1)
    assert job.injected == [hy4.BUDGET_END] and acc == {"reasoning_content": "plan more", "content": "AB"}, acc
    # The model closed the block itself before the injected tag (2 tokens late) arrived: dropped, by position
    acc, _, _, _ = chat(["plan", [THINK_CLOSE, "A"], [THINK_CLOSE, "B"]], control_at=0, lag=2)
    assert acc == {"reasoning_content": "plan", "content": "AB"}, acc
    # Natural close and injected tag in the same chunk
    acc, _, _, _ = chat(["plan", [THINK_CLOSE, "A", THINK_CLOSE, "B"]], control_at=0, lag=2)
    assert acc == {"reasoning_content": "plan", "content": "AB"}, acc
    # Text that differs from the pieces: a character repaired across two tokens, an EOS not decoded
    acc, _, _, _ = chat(["plan", ([THINK_CLOSE, "\ufffd", "\ufffd", THINK_CLOSE, "ok"],
                                  THINK_CLOSE + "🚀" + THINK_CLOSE + "ok")], control_at=0, lag=3)
    assert acc == {"reasoning_content": "plan", "content": "🚀ok"}, acc
    acc, _, _, _ = chat(["plan", ([THINK_CLOSE, "A", THINK_CLOSE, "<eos>"], THINK_CLOSE + "A" + THINK_CLOSE)],
                        control_at=0, lag=2)
    assert acc == {"reasoning_content": "plan", "content": "A"}, acc
    # After the injection closed the block, a later literal tag in a tool argument is data
    w = CALLS_OPEN + CALL_OPEN + "write_file" + KEY_OPEN + "content" + KEY_CLOSE + VALUE_OPEN
    acc, calls, _, _ = chat(["plan", THINK_CLOSE, w, "A", THINK_CLOSE, "B", VALUE_CLOSE + CALL_CLOSE + CALLS_CLOSE],
                            control_at=0)
    assert calls == [("write_file", {"content": "A" + THINK_CLOSE + "B"})], (acc, calls)
    # Not reasoning (no_think prompt): nothing to end
    _, _, job, out = chat(["Hi"], prefix=THINK_OPEN + THINK_CLOSE)
    assert not out.end_reasoning() and job.injected == []


def test_raw_mode_is_verbatim():
    # Empty block in one piece, whitespace, spaces-only output: as generated
    assert chat([THINK_OPEN + THINK_CLOSE + "ok"], rf="none", prefix="", tools=None)[0] == \
        {"content": THINK_OPEN + THINK_CLOSE + "ok"}
    assert chat(["    return 1\n", "  "], rf="none", prefix=THINK_OPEN + THINK_CLOSE, tools=None)[0] == \
        {"content": "    return 1\n  "}
    # Continuing raw reasoning: no second opening tag, spaces kept
    acc = chat([" world", THINK_CLOSE + " done"], rf="none", prefix=THINK_OPEN + "Hello", tools=None)[0]
    assert acc == {"content": " world" + THINK_CLOSE + " done"}, acc


def test_continuations():
    # Long reasoning being continued: the state comes from the prefix, not from the prompt's last tokens
    long = THINK_OPEN + "x " * 6000
    acc, calls, _, _ = chat([" more " + call("get_weather", city="Porto"), THINK_CLOSE + "Answer"], prefix=long)
    assert calls == [] and acc["content"] == "Answer" and acc["reasoning_content"].startswith(" more"), acc
    # A literal open tag quoted in a closed answer does not reopen the block
    acc, _, _, _ = chat([" more."], prefix=THINK_OPEN + "p" + THINK_CLOSE + "We write " + THINK_OPEN + " like this")
    assert acc == {"content": " more."}, acc
    # Continuing a tool call cut inside a value: the whole call comes out, streamed or not
    pre = THINK_OPEN + "p" + THINK_CLOSE + CALLS_OPEN + call("get_weather", city="A")[:-len(CALL_CLOSE)] \
        + CALL_OPEN + "get_weather" + KEY_OPEN + "days" + KEY_CLOSE + VALUE_OPEN + "2" + VALUE_CLOSE \
        + KEY_OPEN + "city" + KEY_CLOSE + VALUE_OPEN + "Lis"
    for stream in (False, True):
        acc, calls, _, _ = chat(["bo", "a" + VALUE_CLOSE + CALL_CLOSE + CALLS_CLOSE], prefix=pre, stream=stream)
        assert calls == [("get_weather", {"days": 2, "city": "Lisboa"})] and "content" not in acc, (stream, acc, calls)
    # The prefix's finished calls are not this response's: indexes start at 0, no tool_calls finish without calls
    p = hy4.Hy4ToolCallParser(TOOLS, stream=True)
    p.prime(pre)
    deltas = p.feed("bo")["tool_calls"] + p.feed("a" + VALUE_CLOSE + CALL_CLOSE + CALLS_CLOSE).get("tool_calls", [])
    assert {d["index"] for d in deltas} == {0}, deltas
    done = THINK_OPEN + "p" + THINK_CLOSE + CALLS_OPEN + call("get_weather", city="A") + CALLS_CLOSE + "Now "
    for stream in (False, True):
        acc, calls, _, out = chat(["checking."], prefix=done, stream=stream)
        assert acc == {"content": "checking."} and calls == [] and not out.made_tool_calls, (stream, acc, calls)
    # parallel_tool_calls false: the call open in the prefix is the one returned, a later one is dropped
    two = THINK_OPEN + "p" + THINK_CLOSE + CALLS_OPEN + call("get_weather", city="A") + CALL_OPEN + "get_weather" \
        + KEY_OPEN + "city" + KEY_CLOSE + VALUE_OPEN + "Lis"
    for stream in (False, True):
        acc, calls, _, _ = chat(["boa" + VALUE_CLOSE + CALL_CLOSE + call("write_file", path="a") + CALLS_CLOSE],
                                prefix=two, stream=stream, parallel_tool_calls=False)
        assert calls == [("get_weather", {"city": "Lisboa"})], (stream, acc, calls)
    # A '<' held between calls in the prefix is not sent again
    for stream in (False, True):
        acc, _, _, _ = chat([" more" + CALLS_CLOSE], prefix=THINK_OPEN + "p" + THINK_CLOSE + CALLS_OPEN + "note <",
                            stream=stream)
        assert acc == {"content": "more"}, (stream, acc)
    # A '<' the prefix ends with, inside a value, is still the value's when no tag follows
    cut = THINK_OPEN + "p" + THINK_CLOSE + CALLS_OPEN + CALL_OPEN + "write_file" + KEY_OPEN + "content" + KEY_CLOSE \
        + VALUE_OPEN + "if a <"
    for stream in (False, True):
        acc, calls, _, _ = chat([" 10:" + VALUE_CLOSE + CALL_CLOSE + CALLS_CLOSE], prefix=cut, stream=stream)
        assert calls == [("write_file", {"content": "if a < 10:"})], (stream, acc, calls)


def test_values_and_keys_are_data():
    for stream in (False, True):
        text = "x" + THINK_CLOSE + CALLS_OPEN + call("write_file", path="a", content="A" + CALL_CLOSE + CALLS_CLOSE + "B") \
            + CALLS_CLOSE + "after"
        assert run([text], stream)[1:] == ("after", [("write_file", {"path": "a", "content": "A" + CALL_CLOSE + CALLS_CLOSE + "B"})])
        text = "x" + THINK_CLOSE + call("get_weather", **{" city ": "1", "city": "2"})
        assert run(pieces(text, range(0, len(text), 2)), stream)[2] == [("get_weather", {" city ": "1", "city": "2"})]
        # Words between calls keep their spaces whatever the chunking
        text = "x" + THINK_CLOSE + CALLS_OPEN + call("get_weather", city="A") + "duas palavras" + call("get_weather", city="B") + CALLS_CLOSE
        for cuts in ([], range(len(text))):
            assert run(pieces(text, cuts), stream)[1] == "duas palavras", (stream, cuts)


class ColdTokenizer:
    """Like exllamav3's: no HF tokenizer until the first render; the template refuses effort "none"."""

    def __init__(self, template):
        self.hf_tokenizer = None
        self.template = template
        self.rendered = []

    def single_id(self, s):
        return 120029 + hy4.TAGS.index(s) if s in hy4.TAGS else None

    def hf_render_chat_template(self, msgs, add_generation_prompt=True, **kw):
        if self.hf_tokenizer is None:
            self.hf_tokenizer = SimpleNamespace(chat_template=self.template)
        if kw.get("reasoning_effort") not in (None, "high", "no_think"):
            raise ValueError("reasoning_effort error")
        self.rendered.append(kw)
        return "ok"


def test_startup_check_maps_ctk_on_a_cold_tokenizer():
    tpl = "{%- set HYTK = ':opensource' %} <think <arg_key <tool_calls reasoning_effort"
    for effort, mapped in (("none", "no_think"), ("low", "high")):
        S.state.tokenizer = ColdTokenizer(tpl)
        S.state.default_template_kwargs = {"reasoning_effort": effort}
        S.check_chat_template(SimpleNamespace(chat_format="auto"))
        assert S.state.tokenizer.rendered == [{"reasoning_effort": mapped}], S.state.tokenizer.rendered
    S.state.tokenizer = ColdTokenizer("other template")
    try:
        S.check_chat_template(SimpleNamespace(chat_format="auto"))
        raise AssertionError("a non-Hy4 template with a bad default must still fail")
    except ValueError:
        pass
    # -chf hy4 trusts the vocabulary, as resolve_chat_format does: a customized template is mapped too
    S.state.tokenizer = ColdTokenizer("other template")
    S.state.default_template_kwargs = {"reasoning_effort": "none"}
    try:
        S.check_chat_template(SimpleNamespace(chat_format="hy4"))
        assert S.state.tokenizer.rendered == [{"reasoning_effort": "no_think"}], S.state.tokenizer.rendered
    finally:
        S.state.default_template_kwargs = {}


# --- template kwargs, prompt, history -----------------------------------------------------------
def test_template_kwargs():
    k = hy4.template_kwargs
    assert k({"enable_thinking": True}, {"enable_thinking": True}, None) == {"reasoning_effort": "high"}
    assert k({"enable_thinking": False}, {"enable_thinking": False}, "high") == {"reasoning_effort": "no_think"}
    assert k({"reasoning_effort": "no_think"}, {"reasoning_effort": "no_think", "enable_thinking": True}, None) == \
        {"reasoning_effort": "no_think"}
    assert k({}, None, "low") == {"reasoning_effort": "high"}
    assert k({}, None, "none") == {"reasoning_effort": "no_think"}
    assert k({}, None, None) == {}
    assert k({"reasoning_effort": "none"}, None, None) == {"reasoning_effort": "no_think"}    # -ctk default
    assert k({"enable_thinking": False}, None, "high") == {"reasoning_effort": "high"}       # request field wins
    assert k({"enable_thinking": None, "x": 1}, {}, None) == {"x": 1}


def test_prompt_opens_reasoning_and_history():
    mid = "<｜hy_middle:opensource｜>"
    assert hy4.prompt_opens_reasoning("user" + mid + "hi" + mid + THINK_OPEN)
    assert not hy4.prompt_opens_reasoning(mid + THINK_OPEN + THINK_CLOSE)
    assert hy4.prompt_opens_reasoning(mid + THINK_OPEN + "Plan so far")               # continued reasoning
    assert not hy4.prompt_opens_reasoning(mid + THINK_OPEN + "p" + THINK_CLOSE + "Ans")
    assert not hy4.prompt_opens_reasoning(THINK_OPEN + "old turn" + mid + "user text")
    msgs, _ = normalize_messages([{"role": "assistant", "content": THINK_OPEN + "plan" + THINK_CLOSE + "Done."}], "hy4")
    assert msgs[0]["reasoning_content"] == "plan" and msgs[0]["content"] == "Done.", msgs
    msgs, _ = normalize_messages([{"role": "assistant", "content": THINK_OPEN + "open plan"}], "hy4")
    assert msgs[0]["content"] == THINK_OPEN + "open plan" and "reasoning_content" not in msgs[0], msgs
    assert hy4.continued_message({"content": "", "reasoning_content": "Plan"}) == {"content": THINK_OPEN + "Plan"}
    assert hy4.continued_message({"content": "Ans", "reasoning_content": "P"}) == \
        {"content": THINK_OPEN + "P" + THINK_CLOSE + "Ans"}


class FakeVocab:
    def __init__(self, vocab):
        self.vocab = vocab

    def __call__(self, s):
        return self.vocab.get(s)


def test_detect():
    vocab = {t: 120029 + i for i, t in enumerate(hy4.TAGS)}
    tpl = ("{%- set HYTK = ':opensource' %}{%- set t = '<think{}>' %}{%- set a = '<arg_key{}>' %}"
           "{%- set c = '<tool_calls{}>' %} reasoning_effort")
    assert hy4.detect(FakeVocab(vocab), tpl)
    assert not hy4.detect(FakeVocab(vocab), tpl.replace(":opensource", ""))         # another dialect's spelling
    assert not hy4.detect(FakeVocab(vocab), "plain template")
    assert hy4.detect(FakeVocab(vocab), None, check_template=False)
    assert not hy4.detect(FakeVocab({**vocab, THINK_OPEN: None}), tpl)


# --- the real template ------------------------------------------------------------------------
def template():
    d = os.environ.get("EXL3_TEST_HY4_DIR")
    return (Path(d) / "chat_template.jinja").read_text() if d else None


def render(raw, add_generation_prompt=True, **kw):
    from transformers.utils.chat_template_utils import render_jinja_template
    msgs, _ = normalize_messages(raw, "hy4")
    out, _ = render_jinja_template([msgs], chat_template=template(), add_generation_prompt=add_generation_prompt, **kw)
    return out[0]


def test_template_reasoning_switch():
    if template() is None:
        print("SKIP test_template_reasoning_switch: EXL3_TEST_HY4_DIR is not set")
        return
    user = [{"role": "user", "content": "hi"}]
    on = render(user, **hy4.template_kwargs({}, {"enable_thinking": True}, None))
    off = render(user, **hy4.template_kwargs({}, {"enable_thinking": False}, None))
    assert hy4.prompt_opens_reasoning(on) and on.endswith(THINK_OPEN), on[-80:]
    assert not hy4.prompt_opens_reasoning(off) and off.endswith(THINK_OPEN + THINK_CLOSE), off[-80:]
    assert "reasoning_effort:no_think" in off and "reasoning_effort:high" in on
    # -ctk {"reasoning_effort": "none"} renders once mapped (the startup check maps it too)
    assert "reasoning_effort:no_think" in render(user, **hy4.template_kwargs({"reasoning_effort": "none"}, None, None))


def test_template_tool_round_trip_and_continue():
    if template() is None:
        print("SKIP test_template_tool_round_trip_and_continue: EXL3_TEST_HY4_DIR is not set")
        return
    tc = {"id": "c1", "type": "function", "function": {"name": "get_weather",
                                                        "arguments": '{"city": "Lisboa", "days": 3}'}}
    p = render([{"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "", "reasoning_content": "Need the tool.", "tool_calls": [tc]},
                {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 20}'}], tools=TOOLS,
               **hy4.template_kwargs({}, {"enable_thinking": True}, None))
    written = (CALLS_OPEN + CALL_OPEN + "get_weather" + KEY_OPEN + "city" + KEY_CLOSE + VALUE_OPEN + "Lisboa"
               + VALUE_CLOSE + KEY_OPEN + "days" + KEY_CLOSE + VALUE_OPEN + "3" + VALUE_CLOSE + CALL_CLOSE + CALLS_CLOSE)
    assert THINK_OPEN + "Need the tool." + THINK_CLOSE + written in p, p[-600:]
    assert '{"temp": 20}' in p and "<tools>" in p and p.endswith(THINK_OPEN), p[-200:]
    assert run(["Need the tool." + THINK_CLOSE + written], True)[2] == [("get_weather", {"city": "Lisboa", "days": 3})]
    # Continuing an assistant turn in the middle of its reasoning keeps the block open
    msgs = [{"role": "user", "content": "hi"}, hy4.continued_message({"role": "assistant", "content": "",
                                                                       "reasoning_content": "Plan"})]
    from transformers.utils.chat_template_utils import render_jinja_template
    out, _ = render_jinja_template([msgs], chat_template=template(), continue_final_message=True,
                                   raw_last_assistant=True, reasoning_effort="high")
    assert out[0].endswith("assistant<｜hy_middle:opensource｜>" + THINK_OPEN + "Plan"), out[0][-120:]
    assert hy4.prompt_opens_reasoning(out[0])


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok   {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
