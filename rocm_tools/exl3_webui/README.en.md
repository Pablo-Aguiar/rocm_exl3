# llama.cpp WebUI for EXL3 (English)

English companion to [README.md](README.md), which is the Portuguese original. The original
stays authoritative for wording; this file carries the same content. Details of the pinned
upstream revision and of each adaptation are in [UPSTREAM.md](UPSTREAM.md). Dated test runs
are in [VALIDATION.md](VALIDATION.md). Both of those are in Portuguese.

The WebUI is a separate process on **http://127.0.0.1:3954**. Its backend defaults to
**http://127.0.0.1:3953**. It never loads models, never uses the GPU, and does not modify the
Python code, the ROCm dependencies, the EXL3 server or the llama.cpp checkout.

## Preparation (explicit)

Requirements:

- Git;
- Node.js ≥ 22 and npm;
- a local llama.cpp checkout that contains the revision recorded in `UPSTREAM.md`.

Preparation uses the network only to fetch npm dependencies. At run time, only Node's built-in
modules are used.

```bash
./rocm_tools/exl3_webui/prepare.sh                 # default checkout: $LLAMA_CPP_DIR or ~/llama.cpp
./rocm_tools/exl3_webui/prepare.sh /path/llama.cpp # another source checkout
```

The build lands in `.cache/ui/dist`. If an earlier build exists, it is kept in
`.cache/prepare-*/previous-ui`. The launcher never installs dependencies or rebuilds on its own.

## Running

The usual way is to let the EXL3 server start the UI, as llama-server does. Once the model is
loaded, `server.py` starts the auxiliary on port 3954, and stops it when the server itself ends
(Ctrl+C, a crash or `kill`). Options go through `server.py`:

```bash
python rocm_tools/exl3_server/server.py -m MODEL -cs 32768 -vision \
    -webui_tools all -webui_tools_root /path/to/project   # optional: server tools
# -webui_port N, -webui_mcp_proxy; -no_webui does not start the UI
```

If `node` is missing, `prepare.sh` has not been run, or the port is taken, the server prints a
`!!` line and keeps serving the API. `run.sh` still runs the UI on its own, for another backend or
when you do not want it tied to the server:

```bash
./rocm_tools/exl3_webui/run.sh
./rocm_tools/exl3_webui/run.sh --backend http://127.0.0.1:OTHER_PORT --port 3954
./rocm_tools/exl3_webui/run.sh --mcp-proxy                          # proxy for MCP servers without CORS
./rocm_tools/exl3_webui/run.sh --tools all --tools-root /path/to/project  # server tools (below)
```

After loading another model, reload the page: `/v1/models` and `/props` are read again (name,
context, template). There is no model registry. The auxiliary stays up across model switches.
While the EXL3 server is down, the page stays available, reports it, and reconnects. With
`run.sh`, Ctrl+C stops only the auxiliary; other clients keep using port 3953 directly.

## Parameters and authentication

- **Sampling.** In Settings → Sampling & Penalties, empty fields inherit the server's defaults.
  The server does not publish its sampling defaults, so the UI does not invent values.
  - `Repeat penalty` maps to `repetition_penalty`.
  - `Repeat last N` maps to `penalty_range`.
  - Empty, zero or negative output limits inherit the backend's available limit.
- **Custom JSON.** Settings → Developer → Custom JSON accepts, for example:
  `{"chat_template_kwargs":{"enable_thinking":false},"seed":42,"stop":["END"]}`.
- **Forwarded fields.** Only the server applies the chat template. The auxiliary forwards the
  fields accepted by the server's `ChatCompletionRequest`/`SamplingFields`, including `tools`,
  `tool_choice` and `parallel_tool_calls`, and drops llama.cpp-only fields. Accepted extensions
  include XTC, DRY, `logit_bias`, `banned_strings`, `decode_special_tokens` and
  `continue_final_message`. The exact list is in `server.mjs` (`translate()`).
- **API key.** Set it under Settings → General → API Key or on the authentication screen. It is
  passed as `Authorization`. Backend HTTP errors are preserved, including FastAPI's `detail`.
- **Reasoning.** It works as in llama.cpp:
  - The UI asks for `reasoning_format: "auto"`. The server returns `<think>` as
    `reasoning_content`, shown in a collapsible **Reasoning** block, and the history resends it in
    that field.
  - **+ → Reasoning** offers Default, Off (`enable_thinking: false`), Low, Medium and High
    (budgets of 512, 2048 and 8192 tokens), and Max.
  - **Skip reasoning** ends the block mid-way.
  - Each reply shows tokens, time and t/s.
  - Settings → Developer can turn parsing off, or keep reasoning out of the context.
  - gpt-oss (Harmony) and Muse-Glimmer: the reasoning shows as **Reasoning** and the answer as the message; the
    effort menu works through `thinking_budget_tokens` (its Off choice sends `enable_thinking`, which these
    templates ignore).
- **Tools.** They work as in llama.cpp:
  - The UI sends the enabled tools, the server returns `tool_calls`, and the UI runs them and
    continues. That is the agentic loop, up to Settings → Agentic → Agentic turns.
  - The first call of each tool asks for permission.
  - Available tools: the browser tools `get_datetime` and `get_info`. With Settings → Developer →
    JavaScript sandbox, also `run_javascript`, a Web Worker in an isolated iframe with a time limit,
    optionally with nerdamer for symbolic math.
- **Server tools.** Start the auxiliary with `--tools` and a required `--tools-root`:
  - `all` enables `read_file`, `file_glob_search`, `grep_search`, `write_file`, `edit_file` and
    `get_info`.
  - Paths are confined to the root. `~` is the root, and relative paths resolve against the
    conversation's working directory or the root. `..`, outside absolute paths and symlinks that
    leave the root are refused.
  - `exec_shell_command` runs `sh -c` with your permissions and is **not** confined. It is
    therefore excluded from `all` and must be named. Do not use "Always allow" for it.
  - `/tools` accepts only JSON requests from the page itself (same origin, local host). Without
    `--tools` it returns 403, as llama-server does.
- **MCP.**
  - Add remote servers (Streamable HTTP, SSE, WebSocket) under **+ → MCP Servers**. The browser
    connects directly, so servers need CORS.
  - For servers without CORS, start the auxiliary with `--mcp-proxy` and tick **Use proxy**.
    Requests then go through `/cors-proxy`, which:
    - allows only GET/POST to `http(s)`;
    - forwards only `x-llama-server-proxy-header-*` headers;
    - refuses requests from other origins.
- **Images.**
  - With the server started with `-vision`, the UI offers image attachments.
  - On attach, images above 2 MP are downscaled in the browser (Settings → General → Maximum
    image resolution; 0 disables), which also applies the EXIF rotation of phone photos.
  - The history stores the downscaled version.
  - The whole history is resent every turn, and the auxiliary refuses requests above 64 MiB.
- **Streaming.** SSE passes through unchanged. Stopping or closing the page closes the upstream
  connection. There is no automatic retry, no stream resume and no automatic titles.
- **Storage.** History and settings live in the browser's storage, per origin. Use
  Import/Export to move conversations. On the first image the UI asks for persistent storage.
  If the quota fills, the UI reports it; delete old conversations that have images.

## Verification

```bash
node --test rocm_tools/exl3_webui/tests/server.test.mjs rocm_tools/exl3_webui/tests/tools.test.mjs
python rocm_tools/exl3_server/test_reasoning.py
python rocm_tools/exl3_server/test_messages.py
python rocm_tools/exl3_server/test_tool_calls.py
EXL3_TEST_CHROMIUM=/usr/bin/google-chrome-stable node rocm_tools/exl3_webui/tests/browser.mjs
```

The mocked tests use no GPU and no real models. Evidence goes to `test-results/`.

Two opt-in tests use the model the EXL3 server already has loaded, and never load or change one.
`tests/real-smoke.mjs` sends two turns and a cancelled stream through a running WebUI. `tests/real-browser.mjs`
drives the WebUI in a headless browser against the server: two turns with reasoning, and a browser
tool call with the permission prompt. It checks that no format markup reaches the page:

```bash
EXL3_BACKEND_URL=http://127.0.0.1:3953 EXL3_TEST_CHROMIUM=<chrome or chromium binary> \
  node rocm_tools/exl3_webui/tests/real-browser.mjs
```

## Removal

Stop `run.sh` and remove `rocm_tools/exl3_webui`. To drop only dependencies and build
artefacts, remove its `.cache` folder and run `prepare.sh` again before the next use. To erase
history, clear the site data in the browser, exporting it first if you want to keep it.
