# Plan: Muse-Glimmer output format, and exact injection tracking (L-037)

- **Status:** approved by the maintainer on 2026-11-10 ("make a plan for these problems and go
  ahead with it") and implemented the same day (L-037), branch `feat/server-glimmer` based on
  `develop` `e38bf069`. §6 records the implementation against this plan.
- **Follows:** [harmony-integration.md](harmony-integration.md) (L-036). That plan left two items
  open:
  - Muse-Glimmer, out of scope;
  - finding L1 of its final review, a blank-line break when an injected end of reasoning lands
    after the model has already opened its answer.

## 1. Problems

### P1 Muse-Glimmer

Muse-Glimmer-30B is not Harmony: it has no `<|channel|>`. Facts, from the model's `chat_template.jinja`,
its tokenizer, and the 2026-11-10 runs:

- **Messages:** each is `<|start|>{role}[ to={recipient}]<|message|>{body}` followed by an end token.
  - `<|eom|>` (200007) ends a message, and the model goes on.
  - `<|eot|>` (200008) ends the turn. It is a stop token from `generation_config.json`, as is
    `<|end_of_text|>`.
- **Assistant recipients:**
  - `to=self`: reasoning;
  - `to=user`: the answer;
  - `to={tool}`: a call, whose body is `<atem:function_calls><atem:invoke name="X"><atem:parameter
    name="k">v</atem:parameter>...</atem:invoke></atem:function_calls>`. Scalars are written
    as-is, lists and objects as JSON. The format's own system prompt says it is "parsed with
    regular expressions".
- **Generation prompt:** `<|start|>assistant`.
- **Tool results:** `<|start|>tool NAME<|message|><tool_output name="NAME">...</tool_output><|eot|>`.
- **What the template reads:**
  - `reasoning_content`;
  - `tool_calls` with arguments as a mapping (every call rendered);
  - the tool name, found from `tool_call_id`;
  - the `reasoning_strength` kwarg (default `high`).
- **The server today (plain format):**
  - `content` comes back as ` to=self<|message|>...reasoning...<|eom|><|start|>assistant to=user<|message|>answer`;
  - no `reasoning_content`, no tool calls;
  - a client that resends that content puts the markup into the prompt as real control tokens,
    because the rendered prompt is encoded with special tokens on.
- **The tokenizer** ships a `response_template` (HF chat parsing) with the same routing. It is not
  used, for the reasons recorded in harmony-integration.md §4: a pinned transformers version, text
  lost outside regions, and no token-id guard.

### P2 Injection position (L1)

- **The injection:** the thinking budget and `/v1/chat/completions/control` end the reasoning by
  injecting the format's closing tokens with `job.constrain_output_now`.
- **The lag:** the server sees the job's output a few tokens late (results queued, accepted drafts).
  So the model may already have opened its own answer when the injected tokens arrive.
- **What goes wrong:** the parser then reads the injected `<|end|><|start|>assistant<|channel|>final<|message|>`
  as the start of a second answer and inserts a blank line.
- **Why L-036 could not fix it:** the injected tokens are indistinguishable from the model's own
  by id.
- **The fix:** they are distinguishable **by position**.
  - The job counts every token it samples: `Job.new_tokens`, plus `rq_new_tokens` across requeues
    (`exllamav3/generator/job.py` ~695, ~1104).
  - `constrain_output_now` queues the ids so the next samples are exactly those ids (`job.py`
    ~496-543, ~607-636).
  - So at the call, the injected tokens are sample positions `[n, n + len)`.
  - `ChatOutput` counts the tokens it receives, so it knows which received tokens are injected.

## 2. Design

### 2.1 One parser, two format descriptors (`harmony.py`)

The L-036 parser already does everything the recipient format needs:
- header and body states;
- control tokens recognized by piece and id;
- raw mode;
- an injection window;
- held calls;
- prompt priming;
- history parsing.

Its format-specific parts move into a `MessageFormat` descriptor:

| Field | Harmony | Glimmer |
|---|---|---|
| control strings | `<|start|>` `<|end|>` `<|message|>` `<|channel|>` `<|constrain|>` `<|return|>` `<|call|>` | `<|start|>` `<|message|>` `<|eom|>` `<|eot|>` |
| required single tokens (detection) | start, end, message, channel, return, call | start, message, eom, eot |
| template marker (detection) | `<|channel|>` and `<|message|>` | `<|eom|>` and `to=`, no `<|channel|>` |
| ends a message (more follow) | `<|end|>` | `<|eom|>` |
| ends the turn (stop tokens) | `<|return|>`, `<|call|>` | `<|eot|>` |
| turn end that completes a call | `<|call|>` | `<|eot|>` (also `<|eom|>` as a message end) |
| header controls / implicit header | `<|channel|>`, `<|constrain|>` / a bare `<|channel|>` | none |
| routing | functions.X → call; other recipient → built-in (reasoning); analysis → reasoning; else content | `to=self` → reasoning; `to=user` or none → content; other recipient → call |
| tool body | JSON object; streamed as argument deltas | ATEM invokes (one or more); returned whole when the message closes |
| end of reasoning (budget, control) | `<|end|><|start|>assistant<|channel|>final<|message|>` | `<|eom|><|start|>assistant to=user<|message|>` |
| history: reasoning field, effort kwarg | `thinking`, `reasoning_effort` | `reasoning_content`, `reasoning_strength` |

- **Naming:** `HarmonyParser` stays as the name (now `MessageParser` with `HARMONY` as the default
  format), so L-036's tests and records keep working.
- **ATEM parsing:** this is the only new parsing code. Each `<atem:invoke name="X">` up to
  `</atem:invoke>` (or the next invoke, or the end) becomes one call. Each parameter value is
  converted by the tool's JSON schema, as `tool_calls.py` does for Qwen XML: string parameters stay
  verbatim, other types parse as JSON. A parameter the schema does not type is parsed as JSON when
  it parses, else kept as text, which follows the model's `response_template` (`allow_non_json`).
  A message to a tool whose body has no invoke falls back to content, as in L-036.
- **No argument streaming on Glimmer:** a call is sent whole when its message ends, as Hermes JSON
  calls already are.

### 2.2 Server and history

- **Detection:** `resolve_chat_format` tries Harmony, then Glimmer. `-chf` gains `glimmer`.
- **`state.harmony` becomes** `state.msg_format` + `state.control_ids`. `/props` `chat_format`
  reports `glimmer`.
- **Unchanged from L-036 and shared by both formats:**
  - the `-rf` default `auto`;
  - forced special-token decoding;
  - priming;
  - the DRY breakers;
  - the stop-string check;
  - the turn-end stop tokens;
  - `continue_final_message` on the reasoning field;
  - the `reasoning_effort` mapping.
- **`messages.py`, Glimmer:**
  - `reasoning_content` stays the field the template reads;
  - assistant content that looks like raw Glimmer output (starts with `to=` or `<|start|>`, or
    holds `to=X<|message|>`) is split back into reasoning and answer;
  - no `</think>` splitting.
- **Not needed on Glimmer:**
  - instruction merging: the template renders every system message;
  - multi-call interleaving: the template renders every call.

### 2.3 Injection tracking (P2)

- **At injection:** `ChatOutput` records the job's sampled-token count (`job.job.rq_new_tokens +
  job.job.new_tokens`) and the injected id count.
- **Each chunk:** it computes how many of the chunk's tokens fall in that window and passes the
  per-token flags to the parser.
- **In the parser:**
  - **Injected tokens that land in an answer body (the model already moved on):** dropped. The
    answer continues, so there is no new message and no blank line.
  - **Anywhere else (the reasoning, the normal case, or a call held while pending):** processed as
    today.
  - **`inject_pending` clears** when the window has been fully received. It no longer clears on the
    first answer header, so a call the model opens after the injection streams again.
- **Fallback:** without the count (a job object without the attributes), or on the
  UTF-8-repair path where tokens cannot be mapped to text, L-036's behaviour applies.

## 3. Steps

| Step | Change | Tests | Done when |
|---|---|---|---|
| 1 | `MessageFormat`, `HARMONY`, `GLIMMER`, ATEM parsing, generic parser; `detect(fmt, ...)`, `parse_history(text, fmt)`, `looks_like(fmt, text)` | `test_harmony.py` unchanged and passing; new `test_glimmer.py` (CPU, CI): every chunking, with pieces and ids only | both pass |
| 2 | Injection window: per-token `injected` flags in `feed`, `injection_done()` | `test_harmony.py` + `test_glimmer.py` cases: injection landing in the answer leaves no break; normal case unchanged; held call while pending | pass |
| 3 | `server.py`: state rename, detection, `-chf glimmer`, `ChatOutput` with the format's budget end and the injection count, effort kwarg per format, continuation field per format | `test_chat_output.py` (golden plain unchanged; Harmony cases unchanged; Glimmer cases; injection count from a fake job) | pass |
| 4 | `messages.py` Glimmer history | `test_messages.py` cases; `test_glimmer_template.py` with the Muse-Glimmer template as a fixture (Apache-2.0) | pass |
| 5 | `harmony_live_check.py` handles both formats | Muse-Glimmer and gpt-oss: parser = token-id oracle | 0 mismatches |
| 6 | Live: API matrix on Muse-Glimmer (format-aware), the Harmony matrix again, the budget and control on both | matrices pass; decode unchanged | pass |
| 7 | Docs: L-037, TRACEABILITY, TESTING, KNOWN_ISSUES (Muse-Glimmer row, L1 resolved), READMEs, both plans; final independent review; gate tier 1; commit, merge, push | — | criteria met |

## 4. Acceptance

1. **Muse-Glimmer with no request flags:**
   - reasoning comes back in `reasoning_content` and the answer in `content`, with no markup;
   - declared tools come back as `tool_calls`, with arguments typed by the schema;
   - both in stream and non-stream mode.
2. **Muse-Glimmer history:**
   - raw content, `reasoning_content` and tool results all render without markup in the prompt;
   - turns 2 and 3 answer correctly.
3. **Budget and control:**
   - they end Muse-Glimmer's reasoning, and the answer follows;
   - on both formats an injection that lands in the answer adds no break.
4. **Unchanged:**
   - the L-036 tests, the plain golden, and the gpt-oss matrix and live check;
   - Qwen3.8-27B speed is not affected (no plain-path change).
5. **Tests and records:** gate tier 1 passes, the CI tests run without torch, and the docs are
   updated.

## 5. Out of scope

- Muse-Glimmer vision and video input: the server's `-vision` path was not built for its processor.
- Glimmer's recipient namespaces beyond the tool name (`tns.*` in the system prompt). The call's
  name is the invoke's `name`, which is the tool's full name.

## 6. Implementation record (2026-11-10)

**Deviations from §2, from the final independent review:**

- **Glimmer routing:** with tools declared, every recipient other than `self`/`user` is a tool
  message. The invoke names, filtered by the declared tools, decide. The model's system prompt
  lists recipients as `tool.*`, and its `response_template` ignores the recipient.
- **Cut Glimmer calls:** a call cut by `max_tokens` or a stop string comes back as content
  (`MessageFormat.complete_calls_only`), since an unclosed invoke may lack parameters. A call the
  model ends at `<|eot|>` or `<|eom|>` counts, even with an unclosed invoke.
- **Held calls (tracked injection):** a held call closed by the model's own (non-injected)
  message end is returned. Only a call cut by the injected end is discarded.
- **Window end:** the server splits a chunk at the window's end, so the pending state ends at the
  exact token.
- **Cut headers:** a header cut by the end of the job never leaks `<|start|>assistant` or a
  partial ` to=`.
- **Glimmer history:** text sent next to tool calls is kept in `reasoning_content`, and a history
  trimmed of its leading space parses.
- **Live check:** `harmony_live_check.py`'s oracle has its own routing and ATEM regexes again
  (independent of `harmony.py`).

**Measured on the GPU:**
- Muse-Glimmer API 24/24, decode 42.95 t/s.
- gpt-oss API 24/24, decode 22.98 t/s.
- Live checks with the independent oracle: TESTING.

**Verification gap:** no live run forces the lag case, where the injection lands in an answer that
is already open. That case is covered by the CPU tests and by the review's lag simulator, against
the library's sampling order.
