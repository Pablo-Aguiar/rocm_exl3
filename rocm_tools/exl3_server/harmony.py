"""
OpenAI Harmony (gpt-oss) support for chat completions: output parsing and history normalization.

Harmony structures a whole response as messages (https://github.com/openai/harmony, the cookbook's
openai-harmony.md):

    <|start|>{header}<|message|>{body}<|end|>

The header holds the role, an optional recipient (" to=functions.get_weather", in the role slot or
after the channel), the channel ("<|channel|>analysis" / "commentary" / "final") and an optional
content type (" json", "<|constrain|>json"). The prompt ends with "<|start|>assistant", so the
model's output starts inside the first header. <|end|> ends a message and the model continues with
the next one; <|return|> (done) and <|call|> (tool call) end the turn and are stop tokens, so their
text never reaches this module.

Routing per message (plan of record: docs/plans/harmony-integration.md, §5.1):

    recipient functions.X, X a declared tool   -> one OpenAI tool_calls entry (arguments = body)
    recipient functions.X otherwise             -> content, as raw text (nothing is lost)
    any other recipient (built-ins: python...)  -> reasoning_content, as raw text
    analysis channel                            -> reasoning_content
    final, commentary preamble, unknown channel -> content

Control tokens are recognized by token id, not by text alone: the job emits each chunk's text
together with its token ids, and a control string in the text counts only when it matches the next
control id of that chunk. A model that spells "<|end|>" with ordinary tokens (explaining Harmony,
say) writes text. Without ids (history, prompt priming) every control string counts.

Message bodies are passed through byte-exact. No torch, transformers or fastapi imports, so the
tests run anywhere (test_harmony.py).
"""

import json
import re
import uuid

START = "<|start|>"
END = "<|end|>"
MESSAGE = "<|message|>"
CHANNEL = "<|channel|>"
CONSTRAIN = "<|constrain|>"
RETURN = "<|return|>"
CALL = "<|call|>"
CONTROL = (START, END, MESSAGE, CHANNEL, CONSTRAIN, RETURN, CALL)
# Tokens a vocabulary must have, as single tokens, to be treated as Harmony
REQUIRED = (START, END, MESSAGE, CHANNEL, RETURN, CALL)

# Injected to end the analysis (thinking budget, /control): close the message, open the final one
BUDGET_END = END + START + "assistant" + CHANNEL + "final" + MESSAGE

_CONTROL_RE = re.compile("|".join(re.escape(c) for c in CONTROL))
_RECIPIENT_RE = re.compile(r"\bto=([^\s<]+)")
_CHANNEL_RE = re.compile(re.escape(CHANNEL) + r"\s*([A-Za-z0-9_.\-]+)")
# A header this long without <|message|> is not a header: it is returned as content
MAX_HEADER = 512
SEPARATOR = "\n\n"      # between two messages that go to the same field


def detect(single_id, template: str | None) -> dict[int, str] | None:
    """Control token id -> string when the model is Harmony, else None. single_id(str) returns a
    token's id or None. Needs every REQUIRED token in the vocabulary and <|channel|> in the chat
    template (Muse-Glimmer, for one, has <|start|> and <|message|> but no channels)."""
    if not template or CHANNEL not in template or MESSAGE not in template:
        return None
    ids = {}
    for t in CONTROL:
        try:
            i = single_id(t)
        except Exception:
            i = None
        if i is None:
            if t in REQUIRED:
                return None
            continue
        ids[int(i)] = t
    return ids


_MESSAGE_HEADER_RE = re.compile(re.escape(CHANNEL) + r"[^<]{0,%d}" % 512 + re.escape(MESSAGE))


def control_strings_in(text: str) -> bool:
    """Whether text contains any Harmony control string."""
    return bool(_CONTROL_RE.search(text))


def looks_like_harmony(text: str) -> bool:
    """Whether stored assistant text is raw Harmony output (it starts with a header, or holds a
    "<|channel|>...<|message|>" header). An answer that only mentions the tokens is left alone:
    history has no token ids to tell real control tokens from text."""
    t = text.lstrip()
    return t.startswith(CHANNEL) or t.startswith(START) or bool(_MESSAGE_HEADER_RE.search(text))


def split_events(text: str, ids=None, control_ids: dict[int, str] | None = None,
                 pieces: list[str] | None = None) -> list[tuple[str, str]]:
    """Text as ("text", s) / ("ctrl", token) events. With the chunk's token pieces (when they add up
    to the text, i.e. no UTF-8 repair happened in it) the split is exact, token by token. Otherwise,
    with ids, a control string counts only when it matches the next control id among them, in order
    (a control spelled with ordinary tokens before a real one of the same kind, in one multi-token
    chunk, is the one case this misreads). Without ids every control string counts."""
    if pieces is not None and ids is not None and control_ids is not None and \
            len(pieces) == len(ids) and "".join(pieces) == text:
        out = []
        for i, piece in zip(ids, pieces):
            if i in control_ids and piece == control_ids[i]:
                out.append(("ctrl", piece))
            elif piece:
                if out and out[-1][0] == "text":
                    out[-1] = ("text", out[-1][1] + piece)
                else:
                    out.append(("text", piece))
        return out
    expected = None
    if ids is not None and control_ids is not None:
        expected = [control_ids[i] for i in ids if i in control_ids]
    out, pos, k = [], 0, 0
    for m in _CONTROL_RE.finditer(text):
        c = m.group(0)
        if expected is not None:
            if k >= len(expected) or expected[k] != c:
                continue        # spelled with ordinary tokens: literal text
            k += 1
        if m.start() > pos:
            out.append(("text", text[pos:m.start()]))
        out.append(("ctrl", c))
        pos = m.end()
    if pos < len(text):
        out.append(("text", text[pos:]))
    return out


def parse_header(header: str) -> tuple[str | None, str | None]:
    """(recipient, channel) of a header such as "assistant to=functions.f<|channel|>commentary json"
    or "assistant<|channel|>commentary to=functions.f <|constrain|>json"."""
    r = _RECIPIENT_RE.search(header)
    c = _CHANNEL_RE.search(header)
    return (r.group(1) if r else None), (c.group(1) if c else None)


def _tool_names(tools: list[dict] | None) -> set[str]:
    names = set()
    for tool in tools or []:
        fn = tool.get("function", tool) if isinstance(tool, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            names.add(fn["name"])
    return names


class HarmonyParser:
    """
    Incremental Harmony output parser. feed(text, ids) / flush(eos_token) return delta fields:
    "reasoning_content", "content" and "tool_calls" (OpenAI delta form), empty ones omitted.

    tools: the request's active tools (None: no tool calls are returned; a call the model makes
    anyway comes back as content). parallel=False keeps only the first call. stream=True sends a
    call as it is written (id and name when its header closes, then the body as argument pieces);
    otherwise each call is returned whole and checked to be a JSON object, falling back to content.
    raw=True is reasoning_format "none": everything but tool calls goes to content verbatim, markup
    included. history=True (parse_history) drops recipient messages instead of returning them.
    """

    def __init__(self, control_ids: dict[int, str] | None = None, tools: list[dict] | None = None,
                 parallel: bool = True, stream: bool = False, raw: bool = False, history: bool = False):
        self.control_ids = control_ids
        self.declared = _tool_names(tools) if tools else None
        self.parallel = parallel
        self.stream = stream
        self.raw = raw
        self.history = history
        self.state = "expect"           # "expect" (between messages), "header", "body"
        self.header = ""                # header text, control strings included
        self.raw_pending = ""           # what the model wrote of the current header
        self.route = None               # "reasoning", "content", "tool", "drop"
        self.channel = None
        self.recipient = None
        self.call = None                # the open tool call: {"index", "id", "name"}
        self.body = ""                  # tool call body
        self.calls = 0
        self.builtin_calls: list[str] = []      # recipients routed to reasoning, for the log
        self.eos_token = None
        self.priming = False
        self.inject_pending = False
        self.expect_ws = ""
        self.written = {"reasoning_content": False, "content": False}
        self.boundary = {"reasoning_content": False, "content": False}
        self._out: dict = {}

    # -- public ------------------------------------------------------------------------------

    def prime(self, prompt_tail: str):
        """Bring the parser up to the end of the prompt: the text after its last <|start|> (usually
        "<|start|>assistant", or "...<|channel|>final<|message|>PREFIX" when continuing a message).
        Nothing is emitted."""
        self.priming = True
        try:
            for kind, s in split_events(prompt_tail):
                self._event(kind, s)
        finally:
            self.priming = False
            self.raw_pending = ""
            self._out = {}

    def feed(self, text: str, ids=None, pieces: list[str] | None = None) -> dict:
        """One emitted chunk: its text, its token ids and, if available, each token's piece."""
        if ids is not None and not isinstance(ids, list):
            ids = [int(i) for i in ids]
        for kind, s in split_events(text, ids, self.control_ids if ids is not None else None, pieces):
            self._event(kind, s)
        return self._take()

    def flush(self, eos_token: str | None = None) -> dict:
        """End of the generation. eos_token: the stop token's text (<|return|>, <|call|>), if any."""
        self.eos_token = eos_token
        if self.state == "header":
            # Cut inside a header (max_tokens): not a message yet, dropped. Except text with no
            # header structure at all (a model ignoring the format): that is content
            if self.raw and self.raw_pending:
                self._emit("content", self.raw_pending)
            elif CHANNEL not in self.header and CONSTRAIN not in self.header and \
                    _RECIPIENT_RE.search(self.header) is None and self.raw_pending.strip():
                self.boundary["content"] = True
                self._emit("content", self.raw_pending)
            self._reset_header()
            self.state = "expect"
        elif self.state == "body":
            self._close()
            self.state = "expect"
        self.inject_pending = False
        return self._take()

    @property
    def in_reasoning(self) -> bool:
        """Inside an analysis message body (the reasoning proper, not a built-in tool call)."""
        return self.state == "body" and self.route == "reasoning" and self.recipient is None

    @property
    def in_reasoning_header(self) -> bool:
        return self.state == "header" and self._header_channel() == "analysis" and \
            _RECIPIENT_RE.search(self.header) is None

    @property
    def may_reason(self) -> bool:
        """In a header that can still become an analysis message (no recipient, and the channel is
        analysis or not written yet): a request to end the reasoning waits for its body."""
        if self.state != "header" or _RECIPIENT_RE.search(self.header):
            return False
        channel = self._header_channel()
        return channel is None or "analysis".startswith(channel)

    def can_inject(self) -> bool:
        """Whether BUDGET_END can be injected now: only in an analysis body, once."""
        return self.in_reasoning and not self.inject_pending

    def mark_injected(self):
        """BUDGET_END was queued; its tokens are still to come. A tool call that opens before they
        land is suppressed (the injection would end up inside it)."""
        self.inject_pending = True

    @property
    def made_calls(self) -> bool:
        return self.calls > 0

    # -- internals ---------------------------------------------------------------------------

    def _take(self) -> dict:
        out, self._out = self._out, {}
        return {k: v for k, v in out.items() if v}

    def _emit(self, field: str, text: str):
        if self.priming or not text:
            return
        if self.boundary[field] and self.written[field]:
            text = SEPARATOR + text
        self.boundary[field] = False
        self.written[field] = True
        self._out[field] = self._out.get(field, "") + text

    def _emit_call(self, entry: dict):
        if self.priming:
            return
        calls = self._out.setdefault("tool_calls", [])
        if "id" not in entry and calls and calls[-1]["index"] == entry["index"]:
            calls[-1]["function"]["arguments"] += entry["function"]["arguments"]
        else:
            calls.append(entry)

    def _field(self, route: str) -> str:
        if self.raw and route != "tool":
            return "content"
        return "reasoning_content" if route == "reasoning" else "content"

    def _header_channel(self) -> str | None:
        return parse_header(self.header)[1]

    def _reset_header(self):
        self.header = ""
        self.raw_pending = ""

    def _start_header(self, header: str, raw: str):
        self.state = "header"
        self.header = header
        self.raw_pending = raw
        self.expect_ws = ""

    def _event(self, kind: str, s: str):
        if self.state == "expect":
            if kind == "ctrl":
                if s == START:
                    self._start_header("", START)
                elif s == CHANNEL:
                    # A channel without <|start|>: an implicit assistant header
                    self._start_header("assistant" + CHANNEL, CHANNEL)
                elif self.raw:
                    self._emit("content", s)
                return
            if not s.strip():
                if self.raw:
                    self._emit("content", s)
                else:
                    self.expect_ws += s
                return
            # Text outside any message: content
            ws, self.expect_ws = self.expect_ws, ""
            self._open("content", None, None)
            self._emit("content", ws + s)
            return

        if self.state == "header":
            if kind == "text" or s in (CHANNEL, CONSTRAIN):
                self.header += s
                self.raw_pending += s
                if kind == "text" and len(self.header) > MAX_HEADER:
                    # Not a header after all: return it as content
                    raw = self.raw_pending
                    self._open("content", None, None)
                    self._emit("content", raw)
                return
            if s == MESSAGE:
                self._open_from_header()
                return
            if s == START:
                if self.raw and self.raw_pending:
                    self._emit("content", self.raw_pending)
                self._start_header("", START)
                return
            # <|end|>, <|return|>, <|call|> inside a header: drop it
            if self.raw:
                self._emit("content", self.raw_pending + s)
            self._reset_header()
            self.state = "expect"
            return

        # body
        if kind == "text" or s in (MESSAGE, CONSTRAIN):
            self._body_text(s)
            return
        if s in (END, RETURN, CALL):
            self._close(end_token = s)
            self.state = "expect"
            return
        self._close()
        if s == START:
            self._start_header("", START)
        else:           # <|channel|>: the next message without <|end|><|start|>
            self._start_header("assistant" + CHANNEL, CHANNEL)

    def _open_from_header(self):
        recipient, channel = parse_header(self.header)
        raw_header = self.raw_pending
        self._reset_header()
        if channel == "final":
            self.inject_pending = False
        if recipient is not None:
            name = recipient[len("functions."):] if recipient.startswith("functions.") else recipient
            function = recipient.startswith("functions.") or \
                (self.declared is not None and recipient in self.declared)
            if self.history:
                self._open("drop", channel, recipient)
            elif function and self.declared is not None and name in self.declared and not self.priming:
                if self.calls and not self.parallel:
                    self._open("drop", channel, recipient)
                elif self.inject_pending:
                    self._open("held_tool", channel, recipient, name = name, raw_header = raw_header)
                else:
                    self._open("tool", channel, recipient, name = name, raw_header = raw_header)
            elif function:
                self._open("content", channel, recipient)
                self._emit("content", raw_header + MESSAGE)
            else:
                # A built-in tool (python, browser.*): not run here. Its body (the code or query) is
                # part of the reasoning; the header is not, so no markup reaches the field
                self.builtin_calls.append(recipient)
                self._open("reasoning", channel, recipient)
                if self.raw:
                    self._emit("content", raw_header + MESSAGE)
            return
        route = "reasoning" if channel == "analysis" else "content"
        self._open(route, channel, None)
        if self.raw:
            self._emit("content", raw_header + MESSAGE)

    def _open(self, route: str, channel: str | None, recipient: str | None,
              name: str | None = None, raw_header: str = ""):
        self.state = "body"
        self.route = route
        self.channel = channel
        self.recipient = recipient
        self.expect_ws = ""
        if route in ("reasoning", "content") and not self.raw:
            self.boundary[self._field(route)] = True
        if route == "held_tool":
            self.call = {"name": name, "raw_header": raw_header}
            self.body = ""
        if route == "tool":
            self.call = {"index": self.calls, "id": f"call_{uuid.uuid4().hex[:24]}", "name": name,
                         "raw_header": raw_header}
            self.calls += 1
            self.body = ""
            if self.stream:
                self._emit_call({"index": self.call["index"], "id": self.call["id"], "type": "function",
                                 "function": {"name": name, "arguments": ""}})

    def _body_text(self, s: str):
        if self.route == "held_tool":
            self.body += s
        elif self.route == "tool":
            self.body += s
            if self.stream:
                self._emit_call({"index": self.call["index"], "function": {"arguments": s}})
        elif self.route != "drop":
            self._emit(self._field(self.route), s)

    def _close(self, end_token: str | None = None):
        if self.route == "held_tool":
            # Opened while an injection was pending. Cut by the injected <|end|>: discarded. The job
            # ended at <|call|> before the injection landed: a complete call, returned whole
            call, body = self.call, self.body
            self.call, self.body = None, ""
            if end_token is None and self.eos_token == CALL:
                self.call = {"index": self.calls, "id": f"call_{uuid.uuid4().hex[:24]}",
                             "name": call["name"], "raw_header": call["raw_header"]}
                self.calls += 1
                self.body = body
                stream, self.stream = self.stream, False
                try:
                    self._close_call()
                finally:
                    self.stream = stream
        elif self.route == "tool":
            self._close_call()
        elif self.raw and end_token is not None and self.route != "drop":
            self._emit("content", end_token)
        self.route = None
        self.channel = None
        self.recipient = None

    def _close_call(self):
        call, self.call = self.call, None
        body, self.body = self.body, ""
        if self.stream:
            return          # already sent as it was written
        try:
            args = json.loads(body.strip()) if body.strip() else {}
        except (json.JSONDecodeError, ValueError):
            args = None
        if not isinstance(args, dict):
            # Not a JSON object: give the message back as content, and the call slot back
            self.calls -= 1
            self.boundary["content"] = not self.raw
            self._emit("content", call["raw_header"] + MESSAGE + body)
            return
        self._emit_call({"index": call["index"], "id": call["id"], "type": "function",
                         "function": {"name": call["name"],
                                      "arguments": json.dumps(args, ensure_ascii = False)}})


def parse_history(text: str) -> tuple[str, str]:
    """(thinking, content) of an assistant message stored with its raw Harmony output, as clients
    that keep the raw text send it back. Recipient messages (tool calls) are dropped: the client's
    tool_calls field carries those. Never raises."""
    if not looks_like_harmony(text):
        return "", text
    p = HarmonyParser(history = True)
    if text.lstrip().startswith(CHANNEL):
        # Stored without the "<|start|>assistant" the prompt supplied
        p.prime(START + "assistant")
    out = p.feed(text)
    rest = p.flush()
    thinking = out.get("reasoning_content", "") + rest.get("reasoning_content", "")
    content = out.get("content", "") + rest.get("content", "")
    return thinking, content
