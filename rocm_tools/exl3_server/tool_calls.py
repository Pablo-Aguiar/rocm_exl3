"""
Tool call extraction for chat completions (OpenAI tool_calls from model output).

Models are told about tools by their chat template (the request's "tools" go to it) and answer
with tool calls inside <tool_call>...</tool_call>. Two bodies are understood:

- Qwen3-Coder / Qwen3.5+ XML (what the Qwen3.8 template asks for):
      <tool_call>
      <function=get_weather>
      <parameter=city>
      Lisboa
      </parameter>
      </function>
      </tool_call>
  Parameter values are text; they are converted to the JSON type the tool's schema declares
  (string values stay verbatim, other types are parsed as JSON), like vLLM's qwen3_coder parser.

- Hermes JSON (Qwen2.5 / Qwen3): <tool_call>{"name": ..., "arguments": {...}}</tool_call>

ToolCallParser works incrementally on the content stream (after reasoning was split off):
text before a call stays content, each complete call becomes one OpenAI tool_calls entry, and
anything that does not parse is passed through as content rather than lost.
"""

import json
import re
import uuid

OPEN_TAG = "<tool_call>"
CLOSE_TAG = "</tool_call>"

_FUNCTION_RE = re.compile(r"<function=([^>\n]+)>(.*?)</function>", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>(.*?)</parameter>", re.S)


def _partial_suffix(buf: str, tag: str) -> int:
    """Length of the longest suffix of buf that is a proper prefix of tag."""
    for n in range(min(len(buf), len(tag) - 1), 0, -1):
        if tag.startswith(buf[-n:]):
            return n
    return 0


def _schema_types(tools: list[dict] | None) -> dict[str, dict[str, set[str]]]:
    """function name -> parameter name -> declared JSON types."""
    out = {}
    for tool in tools or []:
        fn = tool.get("function", tool) if isinstance(tool, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            continue
        props = (fn.get("parameters") or {}).get("properties") or {}
        types = {}
        for pname, pschema in props.items():
            t = pschema.get("type") if isinstance(pschema, dict) else None
            if isinstance(t, str):
                types[pname] = {t}
            elif isinstance(t, list):
                types[pname] = {x for x in t if isinstance(x, str)}
            elif isinstance(pschema, dict) and any(k in pschema for k in ("anyOf", "oneOf")):
                alts = pschema.get("anyOf") or pschema.get("oneOf") or []
                types[pname] = {a.get("type") for a in alts if isinstance(a, dict) and isinstance(a.get("type"), str)}
            else:
                types[pname] = set()
        out[fn["name"]] = types
    return out


def _convert(value: str, types: set[str]):
    """A parameter's text as the JSON value its schema declares. Strings (and parameters with no
    declared type) stay verbatim; other types parse as JSON, falling back to the text."""
    if not types or types == {"string"}:
        return value
    s = value.strip()
    if "boolean" in types and s.lower() in ("true", "false"):
        return s.lower() == "true"
    if "null" in types and s.lower() in ("null", "none"):
        return None
    try:
        parsed = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return value
    if isinstance(parsed, str) and "string" not in types:
        return value
    if "integer" in types and isinstance(parsed, float) and parsed.is_integer() and "number" not in types:
        return int(parsed)
    return parsed


def parse_call(body: str, schema: dict[str, dict[str, set[str]]]) -> tuple[str, dict] | None:
    """(name, arguments) of one <tool_call> body, or None if it does not parse."""
    s = body.strip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
        except (json.JSONDecodeError, ValueError):
            return None
        name, args = obj.get("name"), obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (json.JSONDecodeError, ValueError):
                return None
        if not isinstance(name, str) or not isinstance(args, dict):
            return None
        return name, args
    m = _FUNCTION_RE.fullmatch(s) or _FUNCTION_RE.search(s)
    if m is None:
        # A body cut short by the stop token can miss its </function>
        m2 = re.fullmatch(r"<function=([^>\n]+)>(.*)", s, re.S)
        if m2 is None:
            return None
        name, inner = m2.group(1).strip(), m2.group(2)
    else:
        name, inner = m.group(1).strip(), m.group(2)
    types = schema.get(name, {})
    args = {}
    for pm in _PARAM_RE.finditer(inner):
        pname, value = pm.group(1).strip(), pm.group(2)
        # The template wraps each value in one newline on either side
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        args[pname] = _convert(value, types.get(pname, set()))
    return name, args


class ToolCallParser:
    """
    Incremental extractor. feed(text) / flush() return delta fields: "content" for plain text
    and "tool_calls" (OpenAI delta form, one complete call per entry) for each call that closed.
    Text that may still turn into <tool_call> is held back, as is whitespace that may turn out
    to separate the content from a call, so the result does not depend on chunking. With
    parallel=False only the first call is returned; later ones are dropped.
    """

    def __init__(self, tools: list[dict] | None, parallel: bool = True):
        self.schema = _schema_types(tools)
        self.parallel = parallel
        self.buf = ""
        self.in_call = False
        self.calls = 0

    def _emit(self, body: str) -> tuple[dict | None, str]:
        """(tool_calls entry, fallback content) for one complete body."""
        parsed = parse_call(body, self.schema)
        if parsed is None:
            return None, OPEN_TAG + body + CLOSE_TAG
        if self.calls and not self.parallel:
            return None, ""
        name, args = parsed
        entry = {
            "index": self.calls,
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii = False)},
        }
        self.calls += 1
        return entry, ""

    def feed(self, text: str) -> dict:
        self.buf += text
        content, calls = "", []
        while True:
            if self.in_call:
                i = self.buf.find(CLOSE_TAG)
                if i < 0:
                    break
                entry, fallback = self._emit(self.buf[:i])
                if entry:
                    calls.append(entry)
                content += fallback
                self.buf = self.buf[i + len(CLOSE_TAG):]
                self.in_call = False
                continue
            i = self.buf.find(OPEN_TAG)
            if i >= 0:
                before = self.buf[:i]
                # Whitespace between the answer and a call (or between calls) is template layout
                content += before.rstrip() if before.strip() else ""
                self.buf = self.buf[i + len(OPEN_TAG):]
                self.in_call = True
                continue
            hold = _partial_suffix(self.buf, OPEN_TAG)
            body = self.buf[:len(self.buf) - hold]
            hold += len(body) - len(body.rstrip())
            emit = self.buf[:len(self.buf) - hold]
            if self.calls and not emit.strip():
                emit = ""      # nothing but layout after a call
            content += emit
            self.buf = self.buf[len(self.buf) - hold:]
            break
        out = {"content": content} if content else {}
        if calls:
            out["tool_calls"] = calls
        return out

    def flush(self) -> dict:
        buf, self.buf = self.buf, ""
        if self.in_call:
            # Unterminated call (stopped at EOS): parse what is there, else return it as text
            self.in_call = False
            entry, fallback = self._emit(buf)
            if entry:
                return {"tool_calls": [entry]}
            fallback = fallback[:-len(CLOSE_TAG)]
            return {"content": fallback} if fallback else {}
        if self.calls and not buf.strip():
            return {}
        return {"content": buf} if buf else {}

    @property
    def made_calls(self) -> bool:
        return self.calls > 0
