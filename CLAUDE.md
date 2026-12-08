# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A ROCm/RDNA fork of turboderp's ExLlamaV3 (tracking upstream **v1.5.3**; the fork is `CarouselAether/rocm_exl3`, remote `upstream`). The package is still `exllamav3`. Local work lives on topic branches (see "Branches" below): library fixes, turboderp backports, and additions to the bundled OpenAI-compatible server (`rocm_tools/exl3_server/`) and its llama.cpp-WebUI front end (`rocm_tools/exl3_webui/`).

**Documentation map: [`docs/README.md`](docs/README.md).** Read it before planning work. It covers:
- the layers (turboderp v1.5.3, CarouselAether's port, this `develop`) and the platform matrix: `docs/fork/OVERVIEW.md`;
- every change with its evidence: `docs/changes/`;
- the open findings: `docs/changes/reviews.md`;
- the current plan: `docs/fork/PLAN.md`, which supersedes earlier plans kept outside the repo;
- the `rocm_py` patch catalogue: `docs/fork/PATCHES.md`;
- the fork's environment variables: `docs/fork/ENV_VARS.md`;
- testing, including the GPU-reset risk on this desktop GPU: `docs/fork/TESTING.md`.

Keep `docs/changes/` and `docs/fork/TRACEABILITY.md` current with every change.

The reference test machine is a single AMD Radeon RX 7900 XT (gfx1100, 20 GB) using the ROCm 10 pip SDK in `.venv/` (Python 3.14, torch `+rocm10.0`, `hipcc` lives in `.venv/bin`).

Notes about one workstation (where the models, the llama.cpp checkout and the work-log folders live) go in `CLAUDE.local.md` at the repo root, which is gitignored. Tracked files carry no personal data and no paths specific to one workstation (`rocm_tools/check_private_info.py` runs in CI); the reference hardware above and generic tool locations are fine.

## The core constraint: the sibling rule

**Do not edit upstream C++/CUDA sources.** All ROCm kernel work lives in `exllamav3/exllamav3_ext/rocm/` as `*_rdna.hip` "siblings" of the upstream files they replace. `setup.py`'s `HIPBuildExtension` drives `hipcc` directly on the pristine sources (no torch hipify):
- `-include rocm/hip_compat.hip.h` injects the CUDA→HIP compat layer into every TU.
- `-I rocm/cuda_shim` comes before torch's includes, so `<cuda_fp16.h>`, `<ATen/cuda/...>` and similar resolve to the HIP equivalents.
- `ROCM_EXCLUDE` in `setup.py` drops the upstream originals that have siblings, plus `parallel/` (no tensor parallelism on ROCm) and the inline-PTX `quant/comp_units/`, which are replaced by `rocm/quant/comp_units_rdna/`.

Python divergences follow the same idea. They are monkeypatches in `exllamav3/rocm_py/`, applied by `rocm_py.apply()` at the end of `exllamav3/__init__.py`, and do nothing when `torch.version.hip` is None. Each patch has an `EXL3_ROCM_*` off switch, listed in the module docstring of `rocm_py/__init__.py`. A patch that fails to apply must report `!! FAILED` rather than be swallowed. Any unavoidable edit to an upstream-owned `.py` must be logged in `rocm_patches/UPSTREAM_PY_CHANGES.md` with the reason, the change, and how to verify it. The README's "What this fork changes" lists the whole permitted diff surface against `v1.5.3`.

Exception (verbatim backports): a fix taken from turboderp is applied with `git cherry-pick -x` to the upstream file itself whenever the ROCm build compiles that file as it is (not in `ROCM_EXCLUDE`). It also goes to the `_rdna` sibling only when the file is replaced. Do **not** create a new sibling to carry an upstream fix. This applies to `libtorch/*.cpp`, `dsv4_compress.cu`, `util.cuh`, `dsa_topk.cu` and the `generator/*.cu` kernels, which are compiled as-is. `fix/reduce-lane0-store` (`reduction.cuh`, a block-reduce race upstream also fixed) and `fix/turboderp-backports` use this exception. See `docs/fork/ARCHITECTURE.md` §2 and ADR-001.

`exllamav3/exllamav3_ext/rocm/RDNA_NOTES.md` is the maintainer reference. It covers the switches table, WMMA operand order `(B, A, C)`, the 64 KB LDS budget, why each sibling differs from its upstream file, the HIP-graph gating, the upstream-sync procedure and the verification tool list. Kernel comments that say `see RDNA_NOTES "X"` point at a heading there. `exllamav3/exllamav3_ext/rocm/README.md` explains the shim and exclusion mechanics.

## Branches

- `main`: mirror of `upstream/main` (`CarouselAether/rocm_exl3`). Never commit to it; update with `git fetch upstream && git switch main && git merge --ff-only upstream/main`.
- Topic branches start from `main`, one subject each, and stay independent of each other:
  - `fix/reduce-lane0-store`: kernel block-reduce race (library);
  - `fix/rocm-hip-graphs-default`: HIP graphs off by default (library, `graph_rdna.hip`, `rocm_py`, RDNA_NOTES);
  - `feat/exl3-server-webui`: `rocm_tools/` only (server, WebUI) and this file.
  - `fix/cpu-moe-fp16-overflow`: CPU-offload prefill fp32 down projection and ROCm-safe host-to-device copies (turboderp `2b8d462`, `6b972df`), plus `rocm_tools/nan_trace.py`;
  - `fix/turboderp-backports`: fixes cherry-picked from turboderp's `master` after v1.5.3, logged in `rocm_patches/UPSTREAM_BACKPORTS.md`;
  - `fix/server-generation-errors`: generation failures reach the client as an error event / 500 (server and WebUI).
  - `fix/server-moe-cpu-pin`: by default the server pins CPU MoE workers (`EXL3_MOE_CPU_PIN=1`) and, without `-mct`, runs one worker per physical core with the host on their SMT siblings. Both were measured faster here; the reserved host core cost 13-23% of prefill.
  - `fix/draft-confidence-nonfinite`: a NaN draft score (MTP drafter) cuts the draft window and is logged instead of failing the generator.
  - `fix/rocm-qsa-stale-scores`: `rocm_py` clears the stale QSA score tail (`EXL3_ROCM_QSA_TAIL`), plus `rocm_tools/qsa_select_check.py`. The patch was retired by `fix/retire-qsa-tail` on 2026-10-20; the tool stays.
  - `fix/stream-tool-calls`, `feat/webui-autostart`, `feat/webui-image-storage`: server/WebUI follow-ups to `feat/exl3-server-webui`.
  - `fix/local-paths`: paths after the 2026-10-08 reformat.
  - `docs/claude-md-backports`: this file's updates; `docs/fork-consolidation`: the `docs/` tree.
  - `backup/feat-exl3-server-webui-2026-10-05`: pre-rewrite snapshot, not merged. Its content is on `develop` (`docs/changes/local.md` L-016).
  - 2026-10-17 (PLAN F1–F4):
    - `fix/turboderp-backports-v163`: backports after v1.6.0, `Graph::disabled` in `graph_rdna.hip` and their tests. It is based on `fix/turboderp-backports`, which is published and therefore not amended.
    - `fix/rocm-hip-graphs-comments`, based on `fix/rocm-hip-graphs-default`.
    - `fix/rocm-import-guards`: the `ext.py` JIT guard and the `rocm_py` failure policy.
    - `fix/hipcc-probe-lds`.
    - `fix/server-dry-robustness`, based on `fix/server-generation-errors`.
    - `docs/2026-10-17-fixes`.
  - 2026-10-20:
    - `fix/retire-qsa-tail`, based on `fix/rocm-qsa-stale-scores`: removes the `EXL3_ROCM_QSA_TAIL` patch (plus `20e310ec` on `fix/rocm-import-guards`, its correctness-table entry).
    - `feat/gate-min`: `bench/gate_min.sh`, the portable minimum gate (PLAN F0.4).
    - `fix/webui-browser-auth-race`, based on `feat/exl3-server-webui`: `browser.mjs` waits for the authenticated request.
    - `docs/2026-10-20-qsa-gate`, based on `docs/2026-10-17-fixes`.
    - `fix/turboderp-backports-f15`, based on `fix/turboderp-backports-v163`: the PLAN F1.5 latent fixes and their tests.
    - `fix/generator-sampling-containment`, based on `fix/turboderp-backports-f15`: one job's sampling failure is contained to it (PLAN F5).
    - `feat/f6-test-infra`: WMMA golden verified on gfx1100, DSv4 compressor state test, `check_exclude_sync.py` and the no-GPU CI workflow (PLAN F6); `feat/gate-min` also gained the WMMA step.
    - `docs/2026-10-20-f15-f16`, based on `docs/2026-10-20-qsa-gate`.
  - 2026-10-21: `feat/server-props-rocm-patches`, based on `feat/exl3-server-webui` (`/props` `rocm_patches`; `rocm_py.status()` is on `fix/rocm-import-guards`); `docs/2026-10-21`, based on `docs/2026-10-20-f15-f16`; `fix/turboderp-image-token-id` (turboderp `cc29deed`), based on `fix/turboderp-backports-f15`; `fix/rocm-expandable-segments-off` (turboderp `da7983bc` allocator hunk, R-013), based on `main`; `fix/server-allocator-note`, based on `feat/exl3-server-webui`; `fix/server-vram-headroom` (R-019), based on `feat/exl3-server-webui`; `docs/2026-10-21-allocator`, based on `docs/2026-10-21`; PLAN F9: `fix/public-paths` (server/WebUI docs and `prepare.sh` default), based on `fix/local-paths`; `feat/ci-private-info` (`check_private_info.py` in CI), based on `feat/f6-test-infra`; `docs/2026-10-21-f9`, based on `docs/2026-10-21-allocator`.
  - 2026-10-27: `fix/turboderp-backports-f15b` (the second F1.5 group), based on `fix/turboderp-backports-f15`; `fix/turboderp-backports-v165` (the v1.6.4-v1.6.5 fixes, `UPSTREAM_BACKPORTS.md` "After v1.6.3"), based on `fix/turboderp-backports-f15b`; `docs/2026-10-27` (that triage, F9 README, licenses and release notes), based on `docs/2026-10-21-f9`.
  - 2026-10-27, second round: `perf/gdn-ba-gemv-rows` (turboderp `d33d1869` and the `exl3_fdot2` compat helper), based on `main`; `perf/cpu-moe-paired-avx` (the CPU-kernel half of the CPU MoE series, PLAN F7.4/F7.5), based on `develop`; `fix/cpu-moe-host-affinity-restore` (R-015), based on `fix/turboderp-backports-v165`; `fix/gate-dflash2-topk-ties`, based on `feat/gate-min`; `docs/2026-10-27b`, based on `docs/2026-10-27`. `perf/batched-readback` (turboderp `288d0434` + `afd64978`, measured no gain here) is kept but **not** merged. `fix/turboderp-sampling-conventions` (top-P convention, PLAN F8.7), based on `fix/turboderp-backports-v165`; `docs/2026-10-27c`, based on `docs/2026-10-27b`.
  - 2026-12-07 (L-043, Qwen4-35B-A3B): `feat/row-table-and-ngram-dim` (`a4ef8836`, RowTable fixes, 128-D n-gram, `ngram_lock`), `fix/rocm-fp32-routing` (`494edd29` + `a7126b7f` ported to `rocm/routing_rdna.hip`), `fix/turboderp-backports-v170` (`3843db68`, `14f23418`, `f7e6a55c`, `5980e873`, `933d91dd`), all based on `fix/turboderp-backports-v167`, plus `docs/2026-12-07-qwen4`; then `fix/qwen4-mtp-flat-norm` (`180bd976` MTP hunk, v1.7.1), `fix/qwen4-review-r2` (Codex review rounds 2–6) and `docs/2026-12-07-qwen4-verificacao`.
  - Tags `archive/feat-hwlog` and `archive/feat-hwlog-docs` keep the dropped hwlog commits (L-016).
  - Test against an isolated build (`python setup.py build_ext --build-temp build/iso-temp-X --build-lib build/iso-X`, then `PYTHONPATH=$PWD/build/iso-X`) so that the installed extension the server uses stays untouched.
- `develop`: `main` plus a `merge --no-ff` of every topic branch. It is what gets built and run; never commit to it directly.
- New work: `git switch -c feat/<subject> main` (or `fix/`), one commit per logical change with tests passing, then merge into `develop`. After `main` moves, rebase unpublished topic branches onto it (or merge `main` into published ones) and rebuild `develop`.
- Remotes: `origin` is `Pablo-Aguiar/rocm_exl3`; `upstream` is fetch-only (its push URL is disabled), as is `turboderp` (`turboderp-org/exllamav3`, the original project; v1.6.0 has its own ROCm backend). Backport turboderp fixes with `git cherry-pick -x` and record each in `rocm_patches/UPSTREAM_BACKPORTS.md`; fixes to sources the ROCm build replaces go to the `_rdna` sibling too.
- Commit subjects: `component: summary` in English, as upstream does; the body says why.

## Build

```sh
. .venv/bin/activate.fish            # shell is fish
rocm_tools/build_rocm10.sh           # scrubs /opt/rocm from env, points ROCM_PATH/ROCM_HOME at the wheel SDK, pip install --no-build-isolation .
rocm_tools/build_rocm10.sh -e        # editable install
MAX_JOBS=8 PYTORCH_ROCM_ARCH=gfx1100 rocm_tools/build_rocm10.sh   # limit parallelism / pin arch
```

- `--no-build-isolation` is mandatory: the extension must compile against the torch that will run it.
- The current venv has a **non-editable** install, with the package and `exllamav3_ext*.so` in site-packages. Scripts run as `python examples/x.py` or `python rocm_tools/.../x.py` import that installed copy, not the repo tree. After editing `exllamav3/**/*.py`, reinstall (or switch to `-e`) before testing through those scripts.
- Fast compile check without a full build: `rocm_tools/hipcc_probe.sh <file.cu>` or `--all` (`GPU_ARCH=gfx1201` for other archs).
- Build env: `EXL3_BACKEND=rocm|cuda`, `EXL3_RDNA_MOE_TILESIZE_K=16` (the first bisect step if fused MoE output looks wrong), `EXL3_SKIP_ROCM_VERSION_CHECK` (not advised).

## Tests

**Server and WebUI work (no GPU or model needed):**
```sh
python rocm_tools/exl3_server/test_tool_calls.py      # plain scripts, not pytest
python rocm_tools/exl3_server/test_reasoning.py
python rocm_tools/exl3_server/test_messages.py
node --test rocm_tools/exl3_webui/tests/server.test.mjs rocm_tools/exl3_webui/tests/tools.test.mjs
node --test --test-name-pattern '<regex>' rocm_tools/exl3_webui/tests/tools.test.mjs   # single test
EXL3_TEST_CHROMIUM=~/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome node rocm_tools/exl3_webui/tests/browser.mjs  # no system Chrome here; Brave is not supported
```

**Library and kernels (`tests/`):**
- Upstream tests hardcode `cuda:1` / `cuda:2`. Don't edit them; rewrite device strings in a scratch copy, as `bench/run_gates.sh` does.
- Single test: `python -m pytest tests/test_sampler.py::<name> -q`.
- Several `tests/test_*.py` are `main()` scripts that pytest reports as "no tests collected". Run those directly: `test_reconstruct_had.py`, `test_dsa_kernels.py`.
- Known-broken or CUDA-only tests are listed in RDNA_NOTES "Test status on RDNA". A `TypeError: incompatible function arguments` there is upstream staleness, not a port bug.
- `test_dflash2.py::test_topk_cuda_matches_torch` fails about half the time on a top-k boundary tie in its own inputs (not a kernel bug); `gate_min` runs `tests/test_dflash2_topk_ties_.py` instead. Known flakes: `test_mla_dsa.py::test_dsa_selection[300]` and the 4/8-bit cached-quant MLA-DSA tolerances (TESTING.md).

**Numerics verification for kernel changes:**
- Same-arithmetic refactors are checked bit for bit: save on the old build, compare on the new (`rocm_tools/decode_bitwise.py` / `mgemv_bitwise.py` with `--save ref.pt` / `--compare ref.pt`).
- Legitimate reorderings use `rocm_tools/decode_agree.py`.
- Greedy decoding is not run-to-run deterministic on this port (split-K atomics). Don't compare outputs as strings.
- Decode timing has ~5% run-to-run noise. Repeat measurements before trusting a gain under 5%.

`bench/regress.sh` and `bench/run_gates.sh` source the upstream maintainer's `exlproject/` folder (`/home/carousel/Desktop/exlproject`: thermal guard, env, references), and so do `bench/run_ppl.sh`, `bench/run_counters.sh`, `bench/regress.py` and `bench/regress_ref/ref.json`. That folder doesn't exist on this machine, so those scripts won't run here unmodified. Every non-portable tool is listed in `docs/fork/TOOLS.md`. The portable minimum gate is `bench/gate_min.sh` (TESTING tiers 1-4, one pytest module per process; `--tiers`, `-o logdir`, `-m model`; `PYTHONPATH=build/iso-X` gates an isolated build). `bench/REGRESS.md` documents the tolerances.

## Running

```sh
python rocm_tools/exl3_server/server.py -m /path/to/models/<model>-exl3 -cs 32768 -ngram 2 -dds   # :3953
python rocm_tools/exl3_server/server.py -m <dir> -cs 32768 -mtp -ndt 2                       # MTP-head models
python rocm_tools/exl3_server/server.py -m <dir> -cs 32768 -vision -webui_tools all -webui_tools_root /path/to/project   # also starts the WebUI on :3954 (-no_webui: don't)
rocm_tools/exl3_webui/run.sh [--backend URL] [--mcp-proxy] [--tools all --tools-root DIR]   # WebUI on its own, :3954
python examples/chat.py -m <dir> -mode <prompt_mode>
python convert.py -i <in> -o <out> -w <work> -b <bpw>     # untested on RDNA
```

Always pass `-cs`: the default cache size is the model's max context, which can be 256K–1M. Don't pass `-asnf`: it lets a configuration that doesn't fit VRAM load, and it then segfaults in the HIP runtime (server README). Model and sampler flags come from `exllamav3.model_init.add_args`, shared with `examples/chat.py`. The README's Server section has the full flag table.

## Server / WebUI architecture

- **`exl3_server/server.py`**: a single-file FastAPI app built around one `Generator`.
  - Request models (`SamplingFields` → `ChatCompletionRequest` / `CompletionRequest`) map to exllamav3 samplers and jobs (`make_sampler`, `make_job`). DRY sampling is in `dry_sampler.py`.
  - The prompt is built with the model's own chat template. Message normalisation is in `messages.py`.
  - `ChatOutput` post-processes streamed text: `reasoning.py` splits `<think>` into `reasoning_content` when `reasoning_format: "auto"`, and `tool_calls.py` is an incremental parser that turns tool-call blocks into OpenAI `tool_calls`.
  - Endpoints: OpenAI `/v1/chat/completions` and `/v1/completions`, llama.cpp-native `/completion`, `/props`, `/tokenize`, `/apply-template`, and `/v1/chat/completions/control` (skip reasoning).
  - The process exits with `os._exit` because of the known native teardown segfault after a model load (RDNA_NOTES "Teardown segfault").
- **`exl3_webui/`**: a Node (>= 22) proxy with no runtime dependencies, which never loads models or touches the GPU.
  - `prepare.sh` runs `git archive` on a **pinned** llama.cpp revision's `tools/ui` (from a local checkout: its argument, else `LLAMA_CPP_DIR`, else `~/llama.cpp`). It then applies `adapt.mjs` and builds into `.cache/ui/dist` (gitignored).
  - `adapt.mjs` patches the upstream Svelte sources with anchor checks and TypeScript AST edits that fail loudly when an anchor goes missing. Keep that fail-fast style when adding adaptations, and record them in `UPSTREAM.md`.
  - `server.mjs` serves the UI and proxies to the EXL3 server. Its `translate()` whitelists request fields: a new server-side field must be added both there and in the Python Pydantic models. It also serves `/cors-proxy` (with `--mcp-proxy`) and `/tools` (with `--tools`).
  - `tools.mjs` implements llama-server's server tools, confined to `--tools-root`, except `exec_shell_command`, which must be named explicitly.
  - `/tools` and `/cors-proxy` accept only same-origin requests from localhost.
  - The WebUI docs (`README.md`, `UPSTREAM.md`, `VALIDATION.md`) and the user-facing strings it adds are in **Portuguese**. Keep that. `README.en.md` is the English companion: update it together with `README.md`. Fork docs under `docs/` are in English (ADR-016). Commit messages are in English and use a `component: summary` subject. Commits written with an AI assistant end with its `Co-Authored-By:` trailer, and turboderp cherry-picks keep upstream's message, trailers included (`docs/fork/DEVELOPMENT.md` "AI co-authors").
