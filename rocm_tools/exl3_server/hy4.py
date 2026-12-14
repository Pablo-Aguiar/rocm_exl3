"""
Hy4 (Tencent Hy4-flash) output dialect.

Hy4's chat template marks reasoning and tool calls with its own tags (all single, non-special
tokens, so they arrive in the decoded text):

    <think:opensource>reasoning</think:opensource>answer
    <tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource>
    <arg_value:opensource>Lisboa</arg_value:opensource></tool_call:opensource></tool_calls:opensource>

The server splits the reasoning off first (ReasoningSplitter with these tags), so a call the model
only considers while reasoning never becomes a tool call, and then Hy4ToolCallParser reads the
calls in the answer. Names, keys and values are data: a value is whatever lies between its tags
(the template writes string values verbatim and other values as JSON), converted to the type the
tool's schema declares like the Qwen parser does. Streamed calls go out as they are written (id and
name, then the arguments JSON in pieces), as in tool_calls.py.

Reasoning is switched by the template variable reasoning_effort ("high" or "no_think");
template_kwargs() maps enable_thinking (what clients such as DSH send) and OpenAI's
reasoning_effort onto it.
"""

import json
import uuid

from reasoning import _partial_suffix, split_reasoning
from tool_calls import _convert, _is_text, _schema_types

NAME = "hy4"
SUFFIX = ":opensource"
THINK_OPEN = f"<think{SUFFIX}>"
THINK_CLOSE = f"</think{SUFFIX}>"
CALLS_OPEN = f"<tool_calls{SUFFIX}>"
CALLS_CLOSE = f"</tool_calls{SUFFIX}>"
CALL_OPEN = f"<tool_call{SUFFIX}>"
CALL_CLOSE = f"</tool_call{SUFFIX}>"
KEY_OPEN = f"<arg_key{SUFFIX}>"
KEY_CLOSE = f"</arg_key{SUFFIX}>"
VALUE_OPEN = f"<arg_value{SUFFIX}>"
VALUE_CLOSE = f"</arg_value{SUFFIX}>"
TAGS = (THINK_OPEN, THINK_CLOSE, CALLS_OPEN, CALLS_CLOSE, CALL_OPEN, CALL_CLOSE,
        KEY_OPEN, KEY_CLOSE, VALUE_OPEN, VALUE_CLOSE)
TURN_MIDDLE = f"<｜hy_middle{SUFFIX}｜>"       # between a turn's role and its body

# Injected when a thinking budget runs out: the template puts the answer right after the tag
BUDGET_END = THINK_CLOSE

NO_THINK = "no_think"
THINK = "high"
_OFF_EFFORTS = ("none", "off", "minimal", NO_THINK)


def detect(single_id, template: str | None, check_template: bool = True) -> bool:
    """Whether the vocabulary has the Hy4 tags as single tokens and (with check_template) the
    template writes them: the tag suffix, the argument tags and the reasoning_effort switch."""
    for tag in TAGS:
        try:
            if single_id(tag) is None:
                return False
        except Exception:
            return False
    if not check_template:
        return True
    return template is not None and all(mark in template for mark in (SUFFIX, "<arg_key", "<tool_calls",
                                                                       "<think", "reasoning_effort"))


def template_kwargs(kwargs: dict, request_kwargs: dict | None, request_effort: str | None) -> dict:
    """The template's reasoning_effort from what the request asked, most specific first: the request's
    chat_template_kwargs (reasoning_effort, then enable_thinking), OpenAI's reasoning_effort field, then
    the -ctk defaults in kwargs (enable_thinking, then reasoning_effort). kwargs is the merged set the
    template gets (defaults updated with the request's). Values outside {"high", "no_think"} would make
    the template raise, so they are mapped onto the two."""
    out = dict(kwargs)
    request_kwargs = request_kwargs or {}
    if "reasoning_effort" in request_kwargs:
        effort = request_kwargs["reasoning_effort"]
    elif request_kwargs.get("enable_thinking") is not None:
        effort = THINK if request_kwargs["enable_thinking"] else NO_THINK
    elif request_effort:
        effort = request_effort
    elif out.get("enable_thinking") is not None:
        effort = THINK if out["enable_thinking"] else NO_THINK
    else:
        effort = out.get("reasoning_effort")
    out.pop("enable_thinking", None)
    if effort is None:
        out.pop("reasoning_effort", None)      # the template's default ("high")
    else:
        out["reasoning_effort"] = NO_THINK if str(effort).lower() in _OFF_EFFORTS else THINK
    return out


def generation_prefix(kwargs: dict, add_generation_prompt: bool) -> str:
    """What the template's generation prompt opens the assistant turn with: an open think tag
    (reasoning_effort high, the default) or an empty block (no_think)."""
    if not add_generation_prompt:
        return ""
    return THINK_OPEN + THINK_CLOSE if kwargs.get("reasoning_effort") == NO_THINK else THINK_OPEN


def prompt_opens_reasoning(tail: str) -> bool:
    """Whether the prompt ends inside an open reasoning block: the generation prompt with
    reasoning_effort high, or an assistant turn being continued in the middle of its reasoning.
    tail is the end of the prompt decoded with special tokens; only the last turn's body counts."""
    body = tail[tail.rfind(TURN_MIDDLE) + len(TURN_MIDDLE):] if TURN_MIDDLE in tail else tail
    return body.rfind(THINK_OPEN) > body.rfind(THINK_CLOSE)


def split_history(text: str) -> tuple[str | None, str]:
    """Raw assistant history (a client that keeps the model's output): (reasoning, answer) when
    the text has a closed Hy4 reasoning block, else (None, text) unchanged."""
    return split_reasoning(text, THINK_OPEN, THINK_CLOSE)


def continued_message(msg: dict) -> dict:
    """The last assistant message of a continue_final_message request, as the raw text the model
    is continuing (the template renders it verbatim with raw_last_assistant): its reasoning, if
    the client sent it apart, goes back inside the think tags, left open when no answer followed."""
    reasoning, content = msg.pop("reasoning_content", None), msg.get("content") or ""
    if reasoning:
        msg["content"] = THINK_OPEN + reasoning + (THINK_CLOSE + content if content else "")
    return msg


class RawSplitter:
    """
    reasoning_format "none": the output goes to the client verbatim, but tool calls must still be read
    from the answer only. feed(text) -> (raw, answer): raw is the reasoning block with its tags, exactly
    as generated; answer is what follows the block (for the tool call parser). A leading think tag opens
    a block only before any other output, as in ReasoningSplitter.
    """

    def __init__(self):
        self.state = "start"
        self.buf = ""

    def feed(self, text: str) -> tuple[str, str]:
        self.buf += text
        raw = answer = ""
        while True:
            if self.state == "start":
                s = self.buf.lstrip()
                if not s or (THINK_OPEN.startswith(s) and s != THINK_OPEN):
                    break
                if s.startswith(THINK_OPEN):
                    cut = len(self.buf) - len(s) + len(THINK_OPEN)
                    raw += self.buf[:cut]
                    self.buf, self.state = self.buf[cut:], "reasoning"
                else:
                    self.state = "answer"
                continue
            if self.state == "reasoning":
                i = self.buf.find(THINK_CLOSE)
                if i >= 0:
                    raw += self.buf[:i + len(THINK_CLOSE)]
                    self.buf, self.state = self.buf[i + len(THINK_CLOSE):], "answer"
                    continue
                hold = _partial_suffix(self.buf, THINK_CLOSE)
                raw += self.buf[:len(self.buf) - hold]
                self.buf = self.buf[len(self.buf) - hold:]
                break
            answer += self.buf
            self.buf = ""
            break
        return raw, answer

    def flush(self) -> tuple[str, str]:
        buf, self.buf = self.buf, ""
        return (buf, "") if self.state == "reasoning" else ("", buf)

    @property
    def in_reasoning(self) -> bool:
        return self.state == "reasoning"


# Tags each parser state acts on; any other tag there is plain text of that state. A value ends only at
# its own closing tag (the template always writes it): a call's closing tags inside a value are data
_SIGNIFICANT = {
    "text": (CALLS_OPEN, CALL_OPEN),
    "calls": (CALL_OPEN, CALLS_CLOSE),
    "name": (KEY_OPEN, VALUE_OPEN, CALL_CLOSE, CALLS_CLOSE, CALL_OPEN),
    "key": (KEY_CLOSE, VALUE_OPEN, CALL_CLOSE, CALLS_CLOSE, CALL_OPEN),
    "call": (KEY_OPEN, VALUE_OPEN, CALL_CLOSE, CALLS_CLOSE, CALL_OPEN),
    "value": (VALUE_CLOSE,),
}


class Hy4ToolCallParser:
    """
    Incremental extractor with ToolCallParser's interface: feed(text) / flush() return delta
    fields, "content" for text and "tool_calls" (OpenAI delta form) for calls. Runs on the answer
    only (after the reasoning split). Text that may still turn into a tag is held back, as is
    whitespace that may separate the answer from a call, so the result does not depend on
    chunking; streamed and non-streamed output carry the same arguments. A key whose value never
    started is dropped; a call left open at the end (EOS, length) is closed with what it has.
    With parallel=False only the first call is returned.
    """

    def __init__(self, tools: list[dict] | None, parallel: bool = True, stream: bool = False):
        self.schema = _schema_types(tools)
        self.parallel = parallel
        self.stream = stream
        self.buf = ""
        self.state = "text"
        self.in_calls = False
        self.between = ""           # text inside <tool_calls> between calls: layout unless it has words
        self.calls = 0
        self._reset_call()

    def _reset_call(self):
        self.name = ""
        self.key = None             # the key read last, waiting for its value
        self.key_text = ""
        self.value = ""
        self.types = set()
        self.args = {}
        self.index = None           # None until the name is complete; -1 = call dropped (parallel=False)
        self.id = None
        self.vkey = None            # the key of the value being read (None: value dropped)
        self.text_value = False     # that value streams as a JSON string
        self.out = []               # streamed entries of the current feed
        self.params = 0

    # --- emission ------------------------------------------------------------------------------
    def _args(self, text: str):
        if self.index is None or self.index < 0 or not self.stream or not text:
            return
        if self.out and self.out[-1]["index"] == self.index and "id" not in self.out[-1]:
            self.out[-1]["function"]["arguments"] += text
        else:
            self.out.append({"index": self.index, "function": {"arguments": text}})

    def _start(self):
        """The name is complete: the call gets its index (and, streamed, its first delta)."""
        if self.index is not None:
            return
        self.name = self.name.strip()
        if not self.name or (self.calls and not self.parallel):
            self.index = -1
            return
        self.index = self.calls
        self.calls += 1
        self.id = f"call_{uuid.uuid4().hex[:24]}"
        if self.stream:
            self.out.append({"index": self.index, "id": self.id, "type": "function",
                             "function": {"name": self.name, "arguments": ""}})

    def _open_value(self):
        self._start()
        key, self.key = self.key, None
        self.state = "value"
        self.value = ""
        if key is None:                 # a value without a key: read and dropped
            self.vkey = None
            return
        self.vkey = key
        self.types = self.schema.get(self.name, {}).get(key, set())
        self.text_value = _is_text(self.types)
        self._args(("{" if not self.params else ", ") + json.dumps(key, ensure_ascii = False) + ": "
                   + ('"' if self.text_value else ""))
        self.params += 1

    def _close_value(self):
        self.state = "call"
        if self.vkey is None:
            return
        value = _convert(self.value, self.types)
        self.args[self.vkey] = value
        self._args('"' if self.text_value else json.dumps(value, ensure_ascii = False))

    def _close_call(self) -> list[dict]:
        if self.state == "value":
            self._close_value()
        self._start()
        entries = []
        if self.index is not None and self.index >= 0:
            if self.stream:
                self._args("{}" if not self.params else "}")
            else:
                self.out.append({"index": self.index, "id": self.id, "type": "function",
                                 "function": {"name": self.name,
                                              "arguments": json.dumps(self.args, ensure_ascii = False)}})
        entries, self.out = self.out, []
        self._reset_call()
        self.state = "calls" if self.in_calls else "text"
        return entries

    # --- parsing -------------------------------------------------------------------------------
    def _text(self, piece: str) -> str:
        """State text that is not a tag; returns the part that is answer content."""
        st = self.state
        if st == "name":
            self.name += piece
        elif st == "key":
            self.key_text += piece
        elif st == "value":
            self.value += piece
            if self.vkey is not None and self.text_value:
                self._args(json.dumps(piece, ensure_ascii = False)[1:-1])
        elif st == "calls":
            self.between += piece
        return ""

    def _between(self) -> str:
        """Text inside <tool_calls> other than layout is kept, whole (a tag or the end decides)."""
        text, self.between = self.between, ""
        return text.strip()

    def _tag(self, tag: str) -> list[dict]:
        st = self.state
        if tag == CALLS_OPEN:               # only in "text"
            self.in_calls, self.state = True, "calls"
            return []
        if tag == CALL_OPEN:
            entries = self._close_call() if st in ("name", "key", "call", "value") else []
            self.state = "name"
            return entries
        if tag in (CALL_CLOSE, CALLS_CLOSE):
            entries = self._close_call() if st in ("name", "key", "call", "value") else []
            if tag == CALLS_CLOSE:
                self.in_calls, self.state = False, "text"
            return entries
        if tag == KEY_OPEN:
            self._start()
            self.key, self.key_text, self.state = None, "", "key"
            return []
        if tag == KEY_CLOSE:                # only in "key"; keys are data, spaces included
            self.key, self.state = self.key_text, "call"
            return []
        if tag == VALUE_OPEN:
            if st == "key":                 # no </arg_key>: the key ends at its value
                self.key = self.key_text
            self._open_value()
            return []
        if tag == VALUE_CLOSE:              # only in "value"
            self._close_value()
            return []
        return []

    def feed(self, text: str) -> dict:
        self.buf += text
        content, calls = "", []
        while True:
            tags = _SIGNIFICANT[self.state]
            hits = [(i, t) for t in tags if (i := self.buf.find(t)) >= 0]
            if hits:
                i, tag = min(hits)
                before = self.buf[:i]
                if self.state == "text":
                    # Whitespace between the answer and a call (or between calls) is template layout
                    content += before.rstrip() if before.strip() else ""
                else:
                    content += self._text(before)
                    if self.state == "calls":
                        content += self._between()
                self.buf = self.buf[i + len(tag):]
                calls += self._tag(tag)
                continue
            hold = max(_partial_suffix(self.buf, t) for t in tags)
            body = self.buf[:len(self.buf) - hold]
            if self.state == "text":
                hold += len(body) - len(body.rstrip())
                emit = self.buf[:len(self.buf) - hold]
                if self.calls and not emit.strip():
                    emit = ""               # nothing but layout after a call
                content += emit
            else:
                content += self._text(body)
            self.buf = self.buf[len(self.buf) - hold:]
            break
        calls += self.out
        self.out = []
        out = {"content": content} if content else {}
        if calls:
            out["tool_calls"] = calls
        return out

    def flush(self) -> dict:
        buf, self.buf = self.buf, ""
        content, calls = "", []
        if self.state == "text":
            if not (self.calls and not buf.strip()):
                content = buf
        else:
            self._text(buf)
            if self.state == "calls":
                content = self._between()
            else:
                calls = self._close_call()      # cut off at EOS or the length limit
        self.state, self.in_calls = "text", False
        out = {"content": content} if content else {}
        if calls:
            out["tool_calls"] = calls
        return out

    def prime(self, text: str):
        """Read the answer the prompt already holds (continue_final_message) without returning it: the
        client has it. A call left open there continues; streamed, its id, name and the arguments
        written so far go out with the next output, so the client sees the whole call."""
        # Replayed as parallel: a call still open in the prefix is this response's even after finished ones
        stream, parallel, self.stream, self.parallel = self.stream, self.parallel, False, True
        self.feed(text)
        self.stream, self.parallel = stream, parallel
        self.out = []
        self.between = ""                   # text between calls: the client has it
        if self.state in ("text", "calls"):
            # Held text (layout, or a '<' that may start a tag) is the client's already; the tags are single
            # tokens, so model output is never cut inside one.
            # Inside a call it is kept: a '<' that turns out not to start a tag is still part of the value
            self.buf = ""
        # Calls the prefix completed are not this response's: indexes and finish_reason count from here
        open_call = self.index is not None and self.index >= 0
        if open_call:
            self.index = 0
        self.calls = 1 if open_call else 0
        if not stream or not open_call:
            return
        self.out.append({"index": self.index, "id": self.id, "type": "function",
                         "function": {"name": self.name, "arguments": ""}})
        parts = [json.dumps(k, ensure_ascii = False) + ": " + json.dumps(v, ensure_ascii = False)
                 for k, v in self.args.items()]
        self.params = len(parts)
        head = "{" + ", ".join(parts) if parts else ""
        if self.state == "value" and self.vkey is not None:
            head += ("{" if not parts else ", ") + json.dumps(self.vkey, ensure_ascii = False) + ": "
            self.params += 1
            if self.text_value:
                head += '"' + json.dumps(self.value, ensure_ascii = False)[1:-1]
        self._args(head)

    @property
    def made_calls(self) -> bool:
        return self.calls > 0
