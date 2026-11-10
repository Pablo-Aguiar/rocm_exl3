# Plan: native OpenAI Harmony support in exl3_server

- **Status:** implemented on 2026-11-10 (L-036), branch `feat/server-harmony` based on `develop`
  `ae16bf9b`. §13 records what the implementation changed against this plan and the results; the
  rest of this file is the plan as approved.
- **Index:** linked from [../fork/PLAN.md](../fork/PLAN.md) ("Harmony").

## 1. Context

`exl3_server` (`rocm_tools/exl3_server`) serves gpt-oss-120b, but its output parsing only knows
`<think>` (reasoning.py) and `<tool_call>` (tool_calls.py). Today on gpt-oss:

- every Harmony header and the whole analysis channel arrive in `content`;
- tool calls never come back as `tool_calls`;
- the second turn fails with HTTP 400 for any client that sends the assistant content back, which
  includes the bundled llama.cpp WebUI.

Goal: correct and verifiable Harmony support for chat completions, covering:

- reasoning;
- the final answer;
- function tool calls;
- multi-turn history;
- streaming;
- the thinking budget and stop-thinking control.

Non-Harmony models must see no change, and nothing below the server layer changes.

Decisions already taken by the maintainer (2026-11-10):

- Harmony models parse by default when `-rf` is not given.
- Muse-Glimmer is out of scope, because it uses its own format, not Harmony.

## 2. Diagnosis (verified facts, with evidence)

### 2.1 Pipeline today

| Concern | Where | Behaviour |
|---|---|---|
| Model and tokenizer load | `server.py` ~1696 `model_init.init`; `exllamav3/tokenizer/tokenizer.py` | Stop ids: config EOS plus generation_config EOS (`tokenizer.py` ~197-216; `server.py` ~1711-1717) |
| Template detection | `server.py` ~1725-1737 | Renders a probe once, sets `has_chat_template`. No format detection beyond that. |
| Prompt rendering | `server.py` `chat_prompt_ids` ~641 | Uses `tokenizer.hf_chat_template` / `hf_render_chat_template` (transformers `apply_chat_template`). Kwargs come from `-ctk`, then request `chat_template_kwargs`, then `tools`. `continue_final_message` is supported. |
| Message normalization | `messages.py` `template_message` ~98 | Assistant reasoning goes to `reasoning_content`. `split_reasoning` runs on a literal `</think>` in any assistant content. Tool-call arguments are parsed into a dict. |
| Generation and stop | `server.py` `make_job` ~438, `stop_conditions_for` ~383 | `decode_special_tokens` comes from the request (default False). |
| Streamed text | `generator/job.py` ~852 (`get_id_to_piece_list`), `emit` ~722 | Held text and held `token_ids` are flushed together. A stop token's piece is not emitted. Pieces of specials in the raw vocab (all Harmony tokens) are literal text even with `decode_special_tokens=False`. |
| Output parsing | `server.py` `ChatOutput` ~742 | `ReasoningSplitter` runs when `reasoning_format != "none"`, then `ToolCallParser` runs on the content when tools are active. The budget and `/control` inject `REASONING_BUDGET_END` via `job.constrain_output_now`, which encodes with special tokens (`job.py` ~496-526). |
| API | `server.py` ~1076-1188 | Streaming and non-streaming. `finish_reason` ~410: `length` / `tool_calls` / `stop`. |
| WebUI | `exl3_webui/server.mjs` `translate()` (field whitelist); built llama.cpp bundle | Sends `reasoning_format: "auto"` (or `"none"`). Resends `content`, `reasoning_content` and `tool_calls` in history. The effort menu sends `enable_thinking` and `thinking_budget_tokens` (512/2048/8192/-1). `supportsThinking` is detected from the template text; gpt-oss matches through `reasoning_effort`. |

### 2.2 gpt-oss model facts (gpt-oss-120b, EXL3 3.00bpw)

- **Tokens, all special:**

  | Token | Id |
  |---|---|
  | `<|startoftext|>` | 199998 |
  | `<|endoftext|>` | 199999 |
  | `<|return|>` | 200002 |
  | `<|constrain|>` | 200003 |
  | `<|channel|>` | 200005 |
  | `<|start|>` | 200006 |
  | `<|end|>` | 200007 |
  | `<|message|>` | 200008 |
  | `<|call|>` | 200012 |

  This matches o200k_harmony.
- **Stop set:** generation_config EOS is `[200002, 199999, 200012]`. The server stops on `<|return|>` and `<|call|>` (the spec's assistant-action set). `<|end|>` is correctly not a stop. Server log 2026-11-10 (maintainer notes): `stop: stop_token <|return|>`.
- **Template (`chat_template.jinja`):**
  - The template builds the system message itself, with the `reasoning_effort` kwarg (default medium) and `builtin_tools`.
  - `messages[0]` with role system or developer becomes the developer `# Instructions`.
  - The history reasoning field is **`thinking`**.
  - The template **raises** when content or thinking contains `<|channel|>analysis<|message|>` or `<|channel|>final<|message|>`.
  - It raises when a tool-call message has both content and thinking.
  - It renders only `tool_calls[0]`.
  - A tool result is rendered as `content|tojson`, with the author taken from the last call.
  - CoT is kept only on tool-call messages that no later final answer follows.
  - The generation prompt is `<|start|>assistant`.

### 2.3 Defects reproduced on the CPU

Rendering went through `messages.normalize_messages` and transformers 5.18 with the real template.

| # | Input | Result |
|---|---|---|
| D1 | Assistant content resent raw (`<|channel|>analysis<|message|>…<|end|><|start|>assistant<|channel|>final<|message|>…`) | `TemplateError`, so HTTP 400 "Chat template rendering failed". This breaks turn 2 in the WebUI. |
| D2 | `reasoning_content` on an assistant tool-call message | Ignored: the analysis before the call is lost (the spec says to keep it) |
| D3 | Two `tool_calls` in one assistant message | Only the first is rendered, and the second tool result is attributed to the first function's name |
| D4 | `developer` followed by `system` at the start | The second message is silently dropped |
| D5 | Assistant content with a literal `</think>` (a non-think model) | `split_reasoning` moves the text before it to reasoning, which the template then drops |
| D6 | `continue_final_message` | Renders `…<|start|>assistant<|channel|>final<|message|>PREFIX`. The output parser must start inside the final body. |
| D7 | Output today | Headers in `content`, no `reasoning_content`, no `tool_calls`; finish_reason `stop` even when the model stopped at `<|call|>` |

### 2.4 Existing related work (no duplication)

- **`examples/chat_console.py` `Streamer_harmony` and `examples/chat_templates.py` `PromptFormat_gptoss`** (upstream turboderp): a console renderer and a hand-written prompt format. No API mapping, no tool calls, and the recipient in the role slot is lost. These are not reusable as a server parser.
- **tabbyAPI `HarmonyStreamParser` (`endpoints/OAI/utils/stream_parser.py`, upstream `a35cdc9`/`e632af4`)**: the same routing idea, used here as a **behavioural reference only**. tabbyAPI is AGPL-3.0, so no code is copied.
- **transformers 5.18 `utils/chat_parsing.ResponseParser`**: a generic, template-driven streaming parser. gpt-oss ships no `response_template`; evaluated in §4.
- **Muse-Glimmer:** not Harmony. It has no `<|channel|>`; it uses `to=self`/`to=user` recipients, `<|eom|>`/`<|eot|>` and `<atem:invoke>`. It is out of scope. The 2026-11-10 docs that call it Harmony are wrong and are corrected in step 0.

### 2.5 Harmony specification (references)

- **Sources:** <https://github.com/openai/harmony> (Apache-2.0, `docs/python.md`, `docs/rust.md`, `src/registry.rs`) and <https://github.com/openai/openai-cookbook/blob/main/articles/openai-harmony.md>.
- **Message:** `<|start|>{header}<|message|>{content}<|end|>`.
- **Header:** role, then optional ` to=recipient`, optional `<|channel|>name`, optional content type (` json` or `<|constrain|>json`). The recipient may sit in the role slot or after the channel.
- **Channels:**
  - analysis: CoT, not shown to end users;
  - commentary: function calls, and preambles without a recipient, which are user-visible;
  - final: the answer.
- **Stops:** `<|return|>` (done) and `<|call|>` (tool call) are the assistant-action stops. In history, `<|return|>` is stored as `<|end|>`.
- **History:** drop earlier analysis after a final answer, and keep it in tool-call chains.
- **Tool result:** `<|start|>functions.NAME to=assistant<|channel|>commentary<|message|>OUTPUT<|end|>`.
- **Built-in tools:** `browser.*` and `python`, on the analysis channel.
- **Ambiguities in the spec:** `<|constrain|>json` vs `<|constrain|> json`; which stop set an engine should use; how partial tokens are handled.

## 3. Facts, hypotheses, open questions

- **Verified:** §2.1–2.3.
- **Hypotheses (need the GPU check, step 6):**
  - H1: gpt-oss emits tool calls in either header form.
  - H2: it never writes `<|channel|>` as ordinary BPE text inside content.
  - H3: forcing `decode_special_tokens=True` changes no streamed text for gpt-oss.
- **Open:** see §11.

## 4. Approaches compared

| | A. HF template for rendering + small output layer | B. Harmony as its own template/prompt format | C. Independent message/event layer (openai-harmony renderer + StreamableParser) |
|---|---|---|---|
| Prompt rendering | Model's own template (authoritative, already used) | Hand-written renderer, duplicating the template | openai-harmony render |
| Output parsing | New incremental parser, same delta interface as today | Same parser needed | Token-level, official |
| Dependencies | none | none | `openai-harmony` wheel plus tiktoken vocab download (network, sha-checked) |
| Regression risk | Harmony-only branch | Two renderers that can drift | New dependency and a second tokenizer, in both prompt and history |
| Verdict | **Chosen** | Rejected: duplicates the template, and drift is a correctness risk | Rejected: network and dependency, a second tokenizer next to exllamav3's, more surface |

**Variant A':** reuse transformers' `ResponseParser` with a gpt-oss `response_template` shipped by the server. **Rejected:**

- the module is new (2026) and the ROCm 10 requirements pin 5.17.0;
- text outside regions goes to a null sink and is lost silently, where the server's rule is that unparsed text is returned as content;
- tool arguments are parsed only on close, with no live argument streaming.


## 5. Architecture (chosen)

- **Rendering:** unchanged. The model's template does the rendering; messages.py only feeds it the fields the template expects.
- **New `rocm_tools/exl3_server/harmony.py`, the only new module.** It imports no torch or transformers, so its tests run in CI. It holds:
  - `detect(single_id, template_text)`.
  - `HarmonyParser`, which consumes `(text, token_ids)` chunks exactly as the job emits them. Control tokens are recognised by **id, in order**: a control string in the text counts only when it matches the next control id in the same chunk; anything else is literal text (review M1). Header text between control ids is parsed as text.
  - `parse_history()` and the history-normalization helpers.
  - `BUDGET_END = "<|end|><|start|>assistant<|channel|>final<|message|>"`.
- **`server.py`:**
  - `chat_format` is resolved at load: `--chat_format auto|harmony|plain`, default auto. `plain` doubles as the runtime rollback switch.
  - The `-rf` default is resolved per format.
  - `ChatOutput` gets one output interface instead of six `splitter is not None` checks (review H2).
  - Harmony jobs force `decode_special_tokens=True`.
  - The parser is primed from the prompt tail.
  - `/props`, `template_caps` and the DRY breakers are updated.
- **`messages.py`:** a `chat_format` parameter, used by both `/v1/chat/completions` and `/apply-template`, turns on Harmony history normalization.
- **No changes to:**
  - the library, kernels, generator, KV cache, drafting/MTP or the loop detector;
  - the WebUI build. Only the proxy whitelist gains `reasoning_effort`.

### 5.1 Output routing (per Harmony message)

| Header | Goes to |
|---|---|
| recipient `functions.X`, X declared in `tools`, tools active | OpenAI `tool_calls` entry: name X, arguments = message body |
| recipient `functions.X`, tools inactive or X undeclared | content, raw message text (nothing lost) |
| other recipient (`python`, `browser.*`: built-ins, never declared by this server) | reasoning_content, raw; logged (review M8) |
| channel `analysis`, no recipient | reasoning_content |
| channel `final`, `commentary` without recipient (preamble), unknown channel | content |

- **Message ends:**
  - `<|end|>`: the next header follows. A bare `<|channel|>` without `<|start|>` counts as an implicit assistant header, and plain text there goes to content.
  - The job ends: `eos_triggering_token_id` tells `<|return|>` from `<|call|>` and from anything else.
- **Bodies are byte-exact:** no whitespace trimming (review M4).
- **Header cut by `max_tokens`:** the header text is dropped.
- **Body cut by `max_tokens`:**
  - streaming has already sent the body;
  - non-stream, a tool body that is not valid JSON falls back to content, as the server already does;
  - finish is `length`.
- **`reasoning_format`:**
  - `"none"` re-emits the analysis verbatim, markup included, into content (raw, llama.cpp semantics), but tool calls are **still parsed** (review H1).
  - Any other value uses the routing above.
  - Default when `-rf` is not given: `auto` for Harmony, `none` otherwise (maintainer decision, 2026-11-10). This needs the argparse default to become `None`.
- **Streaming tool calls:** `id` + `name` once the header closes on `<|message|>`, then the raw JSON body as argument deltas. Non-stream validates the JSON at close.
- **finish_reason:** `tool_calls` only when a call was emitted. A `<|call|>` to a built-in or undeclared tool gives `stop`.
- **Budget and `/control`:**
  - inject `BUDGET_END` only while in a recipient-less analysis **body**;
  - during an analysis header, defer to its `<|message|>`;
  - keep `injection_pending` until the injected id sequence is seen;
  - if a recipient header opens while pending, suppress that partial call (review M3).

### 5.2 History normalization (Harmony mode only)

- **Assistant content:** if it contains any Harmony control string, or starts header-less with `<|channel|>`, run `parse_history`. That splits it into thinking, content and tool_calls, and drops recipient messages that have no matching `tool_calls`. It never raises (review M6).
- **Reasoning:** `reasoning_content` (or parsed analysis) goes into the template's **`thinking`** field (fixes D2).
- **`split_reasoning`:** not applied (fixes D5 for gpt-oss).
- **Tool-call message with both content and thinking:** merge into `thinking + "\n\n" + content`, because the template raises on both (review L1).
- **Several `tool_calls` in one assistant message:** split into single-call assistant messages, each followed by its `tool` result. Matching is by `tool_call_id`, falling back to order; a contradiction gives HTTP 400 (fixes D3, review L3).
- **System/developer messages:**
  - leading `system`/`developer` messages are merged into one (fixes D4);
  - later ones get a warning in the log and the template's behaviour otherwise (review L4).
- **`continue_final_message` when the last assistant message has thinking and empty content:** pass `continue_final_message="thinking"`, so the model resumes inside the analysis (review M5). This needs a transformers version that accepts a field name: 5.18 does, 5.17 must be checked.
- **Optional (review L2):** pass a JSON tool result as the parsed value, so `|tojson` renders raw JSON as the spec shows instead of a quoted string. Off by default until the step-6 comparison.

## 6. Implementation steps

- **Branch:** `feat/server-harmony` from `develop`.
- **Commits:** one per step, **only once commits are authorized**.
- **Rollback:**
  - each step is revertible on its own with `git revert`;
  - at runtime, `--chat_format plain` turns the whole feature off.

| Step | Goal | Files / functions | Changes | Depends on | Risk | Tests | Done when | Rollback |
|---|---|---|---|---|---|---|---|---|
| 0 | Correct the record, publish the plan | `docs/fork/KNOWN_ISSUES.md`, `docs/fork/TESTING.md` (2026-11-10 rows), new `docs/plans/harmony-integration.md`, `docs/fork/PLAN.md` | Muse-Glimmer is not Harmony (own format, out of scope); gpt-oss state described as D1–D7; plan linked | — | none | `check_private_info.py` | Docs say what §2 says | revert |
| 1 | Parser core | new `harmony.py`: `detect`, `HarmonyParser.feed(text, ids)` / `flush(eos_token_id)`, `in_reasoning`, `can_inject`, `parse_history` | §5.1 routing; id-ordered control matching; header grammar (recipient in the role slot or the channel slot, ` json` / `<|constrain|>json`); rf-none mode; injection window | — | Isolated: nothing imports it yet | new `test_harmony.py` (CI + gate tier 1), §7 | All §7 parser cases pass at every token-boundary chunking | delete the file |
| 2 | One output interface in `ChatOutput`, no behaviour change | `server.py` `ChatOutput`, stream loop ~1113, non-stream ~1166, `chat_control` ~1203, `describe` | `reasoning_active`, `in_reasoning`, `made_tool_calls`, `can_end_reasoning()`, `end_reasoning()` on the output object; the plain path stays `ReasoningSplitter` + `ToolCallParser` | 1 | Regression in the existing reasoning, tool and control paths | existing `test_reasoning`, `test_tool_calls`, `test_messages`; new tier-1 `test_chat_output.py` replays recorded Qwen-style chunk streams (think, XML tool call, budget, control) and asserts the deltas match before and after | Golden deltas byte-identical; gate tier 1 passes | revert |
| 3 | Wire Harmony into chat completions | `server.py`: argparse (`--chat_format`, `-rf` default None), load-time resolution and log; `make_job` forces `decode_special_tokens=True` for Harmony chat jobs; prompt-tail priming (last `<|start|>` id in `ids`, decoded with specials); `finish_reason` from the parser; `/props` `chat_format` and `template_caps` (parallel False for Harmony); DRY breakers + Harmony control ids; a stop string equal to a control string gets 400; top-level `reasoning_effort` → template kwarg unless already set. `exl3_webui/server.mjs`: whitelist `reasoning_effort` | 1, 2 | Wrong detection on another model; `-rf` default change | `test_chat_output.py` Harmony cases (fake job chunks); `test_props.py` (chat_format, caps); detection on token fixtures: gpt-oss true, Muse-Glimmer and Qwen false; WebUI `server.test.mjs` (whitelist) | Harmony deltas correct for every §7 case; plain golden unchanged | `--chat_format plain`, or revert |
| 4 | History normalization | `messages.py` `normalize_messages(raw, chat_format)`, `template_message`; both call sites (`chat_prompt_ids`, `apply_template`) | §5.2 | 1 | History corruption | `test_messages.py` asserts unchanged, plus Harmony dict cases (CI). New tier-1 `test_harmony_template.py` renders through transformers with a fixture copy of the Apache-2.0 gpt-oss template (attribution header). It checks: D1 inputs no longer raise; `thinking` is kept before calls; multi-call interleave; merged system/developer; the turn N+1 prompt starts with the turn N prompt up to the assistant message | D1–D6 reproducers all fixed; plain-format `normalize_messages` output identical | revert |
| 5 | Continuation; optional tool-result JSON | `messages.py` / `chat_prompt_ids` (`continue_final_message="thinking"`); optional flag for L2 | Last two items of §5.2 | 4 | transformers 5.17 lacks the string form | version probe test; fallback = continue the content, documented | On 5.18 the prime lands in the analysis body; 5.17 behaviour documented | revert |
| 6 | Real-model validation | new `rocm_tools/harmony_live_check.py` (library level, `-m` plus model_init flags) | Generates with the server's own prompt code; compares the parser's result with an independent **token-id oracle** (the generated ids split on control ids); checks `eos_triggering_token_id`; drives the server for the API cases | 3, 4 | GPU risk (the gpt-oss decode path was fixed in L-035) | §7 GPU matrix | Oracle and parser agree on every message; API matrix passes | — |
| 7 | Docs, final review, acceptance | `server.py` docstring (lines 25-35), `exl3_server/README.md`, `exl3_webui/README*.md`, `KNOWN_ISSUES`, `TESTING`, `TOOLS` (live check), `docs/changes/local.md` L-036, `TRACEABILITY`, status of `docs/plans/harmony-integration.md` | Usage (`--chat_format`, per-format `-rf`, `reasoning_effort`), limitations, measured results; final adversarial review; acceptance check | 1–6 | — | `check_private_info.py`; gate tier 1 | §8 criteria met, or each miss stated | — |

**Out of scope:**

- **Left out of this change:**
  - executing built-in tools (python, browser);
  - the Responses API;
  - Muse-Glimmer;
  - a native Harmony renderer or the openai-harmony dependency;
  - grammar-constrained JSON for `<|constrain|>json`;
  - `tool_choice` "required" or a named function;
  - `/v1/completions`, which is raw by design, as in llama.cpp.
- **Separate item (review L7):** `split_reasoning` also corrupts a literal `</think>` on other non-think models. Fixing it changes every model, so it stays out of this change.

## 7. Test matrix

**CPU tests (CI and gate tier 1):**

- Input is `(text, ids)` chunks cut at **token boundaries**, from a fake Harmony vocabulary of control ids plus ordinary pieces.
- Every split into consecutive token groups (1..n tokens per chunk) must give identical deltas.
- The order in which deltas are emitted is checked too.

| Area | Cases |
|---|---|
| Simple turn | analysis→final; final only; empty final; refusal text; `<|start|>assistant` between messages; bare `<|channel|>` after `<|end|>`; plain text after `<|end|>` |
| Channels | analysis, final, commentary preamble, unknown channel; analysis with recipient (built-in) → reasoning |
| Tool calls | role-slot recipient (`assistant to=functions.x<|channel|>commentary json<|message|>`); channel-slot (`<|channel|>commentary to=functions.x <|constrain|>json<|message|>`); `<|constrain|> json` with a space; preamble + call; undeclared function; tools inactive; `tool_choice` none; invalid JSON (stream vs non-stream); call cut by max_tokens; eos `<|call|>` vs `<|return|>` vs `<|endoftext|>` |
| Robustness | literal `<|channel|>` / `<|end|>` built from ordinary tokens inside final and analysis (must stay text); header cut by max_tokens (dropped); chunk with more control ids than control strings (stop-string end) |
| Streaming | header split across chunks; tool arguments streamed in order; no markup in deltas in `auto` mode |
| rf none | analysis and markup verbatim in content; tool calls still parsed |
| Budget / control | injection only in an analysis body; deferred from a header; pending window; partial call suppressed if a recipient opens while pending; `can_end_reasoning` false in final or a tool body |
| Priming | prompt tail `<|start|>assistant`; `…<|channel|>final<|message|>PREFIX` (continue content); `…<|channel|>analysis<|message|>PREFIX` (continue thinking) |
| History (dicts, CI) | raw stored output, with and without the leading header; `reasoning_content`→`thinking`; preamble merge; multi-call split by id and by order; contradiction → 400; leading system+developer merge; non-Harmony messages unchanged |
| History (template, tier 1) | D1–D6 reproducers render without raising and with the expected structure; turn-to-turn prefix property; tool result → continuation renders `<|start|>assistant` |
| Detection / props | gpt-oss true; Muse-Glimmer, Qwen3.8 and Laguna false; `--chat_format` overrides; `/props.chat_format`; caps |
| Non-Harmony regression | existing server tests unchanged; golden `ChatOutput` replay identical (think split, XML/Hermes calls, budget, control) |

**Real-model tests (GPU, step 6, never the only proof):**

- **gpt-oss-120b `-mcl 26`:**
  - `harmony_live_check.py`: oracle vs parser on ~10 prompts (reasoning, tool call, long answer).
  - Single turn, stream and non-stream.
  - 3-turn chat with the raw content resent (D1), and with `reasoning_content` resent.
  - get_weather tool round trip (call → result → final), stream and non-stream.
  - finish_reason `tool_calls`, `stop` and `length`.
  - `thinking_budget_tokens` 64, and `/control` reasoning_end mid-analysis.
  - `continue_final_message`, `-rf none`, n=2 non-stream.
  - `reasoning_effort` low and high: the prompt contains `Reasoning: high`.
  - Live WebUI: 2 turns plus a tool call.
  - Decode speed equal to today's 22.7 t/s within ADR-011's ±5%.
- **Qwen3.8-27B (`-mtp`):**
  - reasoning, XML tool call, budget and control give the same deltas as before;
  - speed unchanged.
- **Laguna-S-2.1:** short chat smoke test.
- **Muse-Glimmer:** detection reports plain, and the output is unchanged from 2026-11-10.

A plausible-looking answer is not proof. The live check compares against token ids. The API
checks assert structure: fields, finish_reason and tool-call JSON. The history checks assert the
rendered prompt.

## 8. Acceptance criteria

1. With gpt-oss and no request flags, chat completions return:
   - analysis in `reasoning_content`, final in `content`, with no Harmony markup;
   - function calls as `tool_calls` with `finish_reason: "tool_calls"`;
   - all of this in both stream and non-stream mode.
2. Multi-turn works when the client resends raw content, `reasoning_content`, or `tool_calls` + `tool` results:
   - no HTTP 400;
   - the rendered prompt follows the spec's history rules as far as the template allows (§11 lists the gaps).
3. The budget and `/control` end the analysis, and the model then answers in final with no corrupted tool call.
4. The live check shows parser and token-id oracle agreeing on every generated message.
5. Non-Harmony models are unaffected:
   - golden `ChatOutput` deltas are identical;
   - the existing tests pass;
   - the Qwen3.8-27B and Laguna smoke tests behave as before.
6. Decode speed on gpt-oss and Qwen3.8-27B is within ±5% (ADR-011).
7. Gate tier 1 passes, and the CI tests pass with only fastapi installed.
8. The step-7 docs are updated, and every untested or incomplete item is stated.

## 9. Known risks

| Risk | Mitigation |
|---|---|
| A future upstream piece-list or decode change hides specials | Forced `decode_special_tokens=True` and the id-based parser; tier-1 test that the gpt-oss control pieces round-trip |
| Template variants (other gpt-oss fine-tunes) | Detection needs both the tokens and `<|channel|>` in the template; `--chat_format` override; history helpers fill only documented template fields |
| Analysis is dropped from history after a final answer, so each turn re-prefills from that point | Inherent to Harmony, as with Qwen dropping `<think>`; documented |
| The re-rendered tool header differs from what the model wrote (`to=` before vs after the channel), so KV reuse ends at the call | Inherent to the template; documented |
| The `-rf` default changes for Harmony models | Maintainer decision; README and `/props` state it |
| transformers 5.17 vs 5.18 (`continue_final_message` as a string) | Version probe; documented fallback |
| Stop strings or banned strings that match control text | Stop strings equal to a control string are rejected; banned-string caveat documented |
| DRY penalizing repeated headers | Control ids added to the breakers in Harmony mode |

## 10. Adversarial review record (2026-11-10)

An independent review checked the v1 design against the code. Each finding and what changed:

| ID | Sev | Finding | Change in the plan |
|---|---|---|---|
| H1 | high | With `-rf none` (the server default) tool calls would never be parsed on Harmony | §5.1: the parser always runs for Harmony; rf only decides where the analysis goes; `-rf` default resolved per format |
| H2 | high | Six `splitter is not None` sites (budget, `running_chats`/control, non-stream `reasoning_content`, `describe`) would silently skip Harmony | Step 2: one output interface, with a golden no-change test |
| M1 | med | Text-level parsing misreads control strings that the model spells with ordinary tokens | Id-ordered control matching per chunk (verified: text and ids are flushed together) |
| M2 | med | With `decode_special_tokens=False` the UTF-8 repair decode deletes control tokens | Forcing True is mandatory (verified: `tokenizer.py` `decode_` → `skip_special_tokens=True`) |
| M3 | med | Injection lags by several tokens (drafts) and can land in a tool header | Injection window, deferral, pending state |
| M4 | med | Trimming bodies changes history and KV reuse | Bodies byte-exact |
| M5 | med | `continue_final_message` after a cut inside analysis froze the analysis | `continue_final_message="thinking"` (verified in 5.18; 5.17 still to check) |
| M6 | med | History detection limited to the two strings the template checks | Any control string triggers `parse_history`; a header-less start is accepted |
| M7 | med | Harmony control ids are not DRY breakers (verified: no default breaker occurs in their pieces) | Added in Harmony mode |
| M8 | med | Built-in or undeclared recipients end on `<|call|>` with empty content | Routing table in §5.1; finish `stop`; logged |
| L1–L6, L8 | low | Preamble loss; tool result `tojson`; parallel caps; later system messages; stop strings; `reasoning_effort` whitelist; `/apply-template` diverging | Folded into §5.2 and steps 3–5 |
| L7 | low | `split_reasoning` also affects every non-think model | Out of this change; recorded as a separate item |

**Rejected in the review:** reusing transformers' `ResponseParser`, because:

- the ROCm 10 requirements pin transformers 5.17;
- it needs the `regex` package, which CI lacks;
- gpt-oss ships no response spec;
- text outside regions is lost;
- tool arguments are not streamed;
- there is no id guard.

## 11. Open questions and pending items

- **Hypotheses H1–H3 (§3):** settled only by step 6.
- **transformers 5.17 and `continue_final_message` as a field name:** checked in step 5.
- **Tool-result rendering:** the template's `|tojson` produces a quoted string where the spec shows raw JSON. The optional L2 path is decided after a step-6 comparison on a tool round trip.
- **Gaps the template forces, which the server cannot fix without its own renderer:**
  - one call per assistant message;
  - the CoT-retention rule as the template implements it;
  - system identity and date set by the template.
- **Muse-Glimmer:** future, separate item. `harmony.py` keeps the routing in a table, so a second recipient-style format can reuse the machinery.

## 12. Evidence for the diagnosis (reproducible, CPU only)

- **D1–D6:** rendering scripts through `messages.normalize_messages` and transformers 5.18 with the model's `chat_template.jinja`, run 2026-11-10. Step 4 turns them into tests.
- **D7:** maintainer notes, `rocm_exl3-work-2026-11-10/compat` (`out_gptoss_fix.txt`, `srv_gptoss_fix.log`).

## 13. Implementation record (2026-11-10)

Deviations from the plan:

- **Exact split by token pieces (added).** The id-ordered matching of §5 can misread a control
  string written with ordinary tokens when a real control token of the same kind follows it in one
  multi-token chunk. `ChatOutput` therefore also passes each token's piece
  (`get_id_to_piece_list(True)`), and when the pieces add up to the chunk's text the split is exact,
  token by token. Id-ordered matching remains the fallback for chunks whose text went through the
  job's UTF-8 repair. `test_harmony.py` feeds every chunking both ways.
- **`/control` before the analysis header names its channel.** A request that arrives while the
  header can still become an analysis message (`HarmonyParser.may_reason`) is accepted and waits for
  the body; if the message turns out to be something else, nothing is injected.
- **CLI flag:** `-chf` / `--chat_format`.
- **`/props`** also reports `reasoning_format_default`.
- **L2 (tool results as parsed JSON) not implemented.** In the live tool round trip, gpt-oss used a
  result rendered by the template's `|tojson` correctly ("21" degrees in its answer), so upstream's
  rendering stays. Recorded in KNOWN_ISSUES.
- **transformers 5.17 checked:** `continue_final_message` with a field name exists in 5.17.0 as in
  5.18 (`chat_template_utils.py`, same code), so step 5 needs no fallback.

Final adversarial review (independent pass over the implemented diff, including 60k fuzzed token
sequences at every chunking): no high-severity finding. Fixed:

- **M1:** a built-in tool call's header went to `reasoning_content` and came back in history as
  `thinking`, which the template refuses (HTTP 400). Now only the body goes to reasoning, and
  reasoning sent back with markup is parsed.
- **M2:** history parsing fired on any control string, so an answer that only mentions
  `<|end|>` was corrupted. Now it parses only text that looks like raw output (`looks_like_harmony`).
- **M3:** a `-ctk` `reasoning_effort` overrode the request's field. The request now wins, unless
  its own `chat_template_kwargs` set the key.
- **L2:** a complete call written in lagged tokens while an injection was pending was dropped. It is
  now held and returned if the job ends at `<|call|>`.
- **L3:** duplicate call ids and mixed id/no-id results now return 400.
- **L4:** plain text after `<|start|>assistant` with no header structure was lost at the end. It is
  now content.
- **L5:** stop strings that contain a control string return 400; `<|return|>`/`<|call|>` are
  dropped.
- **L8:** `<|return|>`/`<|call|>` are added to the stop tokens when `generation_config.json` lacks
  them.
- **L6, L7:** README and KNOWN_ISSUES wording.

Recorded, not fixed here: **L1**. `inject_pending` cleared on the first final header. If the model
opened its own final answer just before the injected tokens landed, the answer got a blank-line
break: the injected header is indistinguishable from the model's own by token id. Cosmetic. Fixed
later by position tracking (L-037, [glimmer-and-injection.md](glimmer-and-injection.md)). Tests added for
each fix (test_harmony 30, test_messages 21, test_chat_output 13, including the server's piece path).

Hypotheses (§3):

- **H1 (header forms):** both forms parse in the CPU tests. In the live runs gpt-oss's calls were
  parsed and agreed with the token-id oracle; which form it wrote was not logged.
- **H2 (markup as ordinary text):** not observed. The live probe could not produce it, because
  control strings typed in a user message are tokenized as control tokens (KNOWN_ISSUES, all
  models). The guard is covered by the CPU tests.
- **H3 (`decode_special_tokens=True` changes no streamed text):** consistent with every live case;
  the oracle decodes with special tokens and agreed with the parser on all of them.

Results: TESTING "Harmony (gpt-oss) on exl3_server, 2026-11-10".

Live WebUI: after the merge, `exl3_webui/tests/real-browser.mjs` (new) drove the real WebUI in a
headless browser against gpt-oss, served from the reinstalled package. It covered two turns with
reasoning, history resent, and a browser tool call with its permission prompt, with no markup on
the page. It passed (TESTING).
