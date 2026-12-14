# CLAUDE.md

Contributor guide for this repository (`Pablo-Aguiar/rocm_exl3`).

## What this is

A ROCm-validated fork of [turboderp's ExLlamaV3](https://github.com/turboderp-org/exllamav3) based
on tag **v1.7.2** (`896a4f12`, native ROCm backend, 190 unmodified C++/HIP translation units, 81
architectures). The Python package remains `exllamav3`. The fork adds:

- targeted Python hardening across **9 upstream files** in `exllamav3/`
  ([`rocm_patches/UPSTREAM_PY_CHANGES.md`](rocm_patches/UPSTREAM_PY_CHANGES.md));
- the bundled OpenAI-compatible server (`rocm_tools/exl3_server/`) and llama.cpp WebUI
  (`rocm_tools/exl3_webui/`);
- the portable 4-tier test gate (`bench/gate_min.sh`) and fork documentation (`docs/`).

**Documentation map: [`docs/README.md`](docs/README.md).** Keep `docs/changes/local.md`,
`docs/fork/TRACEABILITY.md`, and `rocm_patches/UPSTREAM_PY_CHANGES.md` current when changing
`exllamav3/`.

Reference test machine: single AMD Radeon RX 7900 XT (`gfx1100`, 20 GB), Linux, ROCm 10.0 pip SDK
(HIP 7.15), Python 3.14, torch `2.13.0+rocm10.0.0`. Workstation-specific paths belong only in the
gitignored `CLAUDE.local.md`; tracked files carry no personal data or local paths
(`rocm_tools/check_private_info.py` runs in CI).

## Upstream diff discipline

- **Zero C++/HIP/CUDA diffs against `v1.7.2` (`896a4f12`).** Keep `exllamav3/exllamav3_ext/`
  verbatim so future upstream tag syncs stay clean (`git diff --stat 896a4f12 -- exllamav3/exllamav3_ext/` must stay empty unless explicitly decided).
- **Python edits under `exllamav3/`** must stay minimal, platform-neutral, covered by regression
  tests, and logged in `rocm_patches/UPSTREAM_PY_CHANGES.md` with clear removal criteria.

## Branches and commits

- `main`: fetch-only mirror of `upstream/main` (`CarouselAether/rocm_exl3`). Never commit to it.
- `develop`: integration branch (`merge --no-ff` from topic branches). Never commit to it directly.
- Remotes: `origin` (`Pablo-Aguiar/rocm_exl3`), `turboderp` (`turboderp-org/exllamav3`, fetch-only),
  `upstream` (`CarouselAether/rocm_exl3`, fetch-only).
- Commit subjects: `component: summary` in English, body explaining why and what was tested.
- Co-authors: keep `Co-Authored-By:` for **human** co-authors only (do not add AI assistant
  `Co-Authored-By:` trailers; cherry-picks from upstream keep upstream's original commit message).

## Build

```sh
rocm_tools/build_rocm10.sh          # scrubs /opt/rocm, uses venv ROCm 10 SDK, pip install --no-build-isolation .
rocm_tools/build_rocm10.sh -e       # editable install
MAX_JOBS=8 PYTORCH_ROCM_ARCH=gfx1100 rocm_tools/build_rocm10.sh
```

- `--no-build-isolation` is mandatory so `exllamav3_ext` compiles against the active `torch`.
- A non-editable install copies `exllamav3/` and `exllamav3_ext*.so` into `site-packages`. After
  editing `exllamav3/**/*.py`, reinstall (or use `-e`) before testing via scripts.

## Tests

**No-GPU checks (server, WebUI, static, privacy):**
```sh
python rocm_tools/check_private_info.py
bench/gate_min.sh --tiers 12            # tier 2 runs WMMA golden on GPU; tier 1 is CPU-only
node --test rocm_tools/exl3_webui/tests/server.test.mjs rocm_tools/exl3_webui/tests/tools.test.mjs
```

**Full portable GPU gate (`bench/gate_min.sh`):**
```sh
bench/gate_min.sh --tiers 1234 -o /path/to/logdir
bench/gate_min.sh --tiers 3 --only-module test_requeue_strings.py -o /path/to/logdir
```

- Tier 3 runs one pytest process per module (`-m "not model"`) directly on the repo across flat
  `tests/test_*.py` and upstream single-GPU subdirs (no scratch copy needed).
- Single test: `python -m pytest tests/test_requeue_strings.py -q`.
- **Desktop GPU note:** long monolithic GPU stress modules (such as `tests/modules/embedding/test_embedding_table.py`) can starve an active desktop compositor/browser on a shared display GPU; run heavy GPU gates when the desktop is idle, with timeouts and `journalctl -k` checks.
- Greedy decoding is not bitwise deterministic across runs due to split-K atomics; compare logits/KL
  (`rocm_tools/decode_agree.py`) rather than raw strings, and repeat alternating A/B runs for timing
  (±5% decode noise; ADR-011).

## Running the server and WebUI

```sh
python rocm_tools/exl3_server/server.py -m /path/to/model-exl3 -cs 32768 -mtp -ndt 2
python rocm_tools/exl3_server/server.py -m /path/to/model-exl3 -cs 128000 -cq 4 -vision -webui_tools all -webui_tools_root /path/to/dir
rocm_tools/exl3_webui/run.sh [--backend URL] [--mcp-proxy] [--tools all --tools-root DIR]
```

Always pass `-cs` (default is model max context, up to 256K–1M). Never pass `-asnf`.

## Server and WebUI architecture

- **`rocm_tools/exl3_server/`**: FastAPI server (`server.py`) around a single `Generator`, with
  `messages.py` (chat template normalization), `reasoning.py` (`<think>` split), `tool_calls.py`
  (incremental XML/Hermes tool parser), `harmony.py` (OpenAI Harmony / Muse-Glimmer), `hy4.py`
  (Hy4 `<thought>` + `<tool_call>`), `dry_sampler.py`, and `compat.py`. Exits with `os._exit`.
- **`rocm_tools/exl3_webui/`**: dependency-free Node 22+ proxy over a pinned llama.cpp Svelte UI
  (`prepare.sh` + `adapt.mjs` anchor-checked edits). New server request fields must be added to both
  the Python Pydantic models and `server.mjs` `translate()`. User-facing WebUI docs (`README.md`,
  `UPSTREAM.md`, `VALIDATION.md`) stay in Portuguese with English companion `README.en.md`; fork
  docs under `docs/` are in English (ADR-016).
