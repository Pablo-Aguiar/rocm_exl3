# Fork overview

This repository (`Pablo-Aguiar/rocm_exl3`) is a ROCm-validated fork of
[turboderp's ExLlamaV3](https://github.com/turboderp-org/exllamav3) bundling an OpenAI-compatible
server, the llama.cpp WebUI, and targeted Python library hardening. The Python package name remains
`exllamav3`.

## Repository layers

| Layer | Reference | Maintainer | Content |
|---|---|---|---|
| **Upstream engine (current)** | tag `v1.7.2` (`896a4f12`) | [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) | Core inference engine, 81 model architectures, and native ROCm C++/HIP backend (190 TUs, unmodified here). |
| **Fork layer (`develop`)** | `v1.7.2` + fork commits (`L-045`–`L-051`) | Pablo Aguiar (`origin`) | 9 hardened Python files in `exllamav3/`, bundled server (`rocm_tools/exl3_server/`), llama.cpp WebUI (`rocm_tools/exl3_webui/`), portable GPU gate (`bench/gate_min.sh`), and documentation (`docs/`). |
| **Legacy ROCm layer (archived)** | `main` (`5226de53`, based on `v1.5.3`) | [CarouselAether/rocm_exl3](https://github.com/CarouselAether/rocm_exl3) | Original RDNA port, `rocm_py` patches, server origin, and tools. Superseded by upstream's native ROCm backend (`ADR-008`, 2026-12-14); `main` stays untouched as mirror. |

Change records live in [../changes/](../changes/README.md), chronological history in
[HISTORY.md](HISTORY.md), and upstream divergences in [DIVERGENCES.md](DIVERGENCES.md).

## Relationship to upstream projects

- **turboderp-org/exllamav3** (remote `turboderp`, fetch-only): engine base (`v1.7.2` `896a4f12`).
  No upstream C++/HIP/CUDA file is edited here. All 9 modified Python files are tracked with removal
  criteria in [`rocm_patches/UPSTREAM_PY_CHANGES.md`](../../rocm_patches/UPSTREAM_PY_CHANGES.md).
- **CarouselAether/rocm_exl3** (remote `upstream`, fetch-only): mirrored on `main` (`5226de53`);
  origin of the fork's server, tools, and early ROCm work.
- **llama.cpp:** the WebUI under `rocm_tools/exl3_webui/` is built from a pinned llama.cpp revision
  (`6a1a922d…`); see [`rocm_tools/exl3_webui/UPSTREAM.md`](../../rocm_tools/exl3_webui/UPSTREAM.md).
- **`rocm_wmma_gemm`** (Adel Johar, MIT) and **Flash Linear Attention** (MIT): vendored upstream
  under `exllamav3/exllamav3_ext/rocm/vendor/rocm_wmma_gemm/` and `exllamav3/vendor/fla/`.

## Platform matrix

| Platform | Status | Evidence |
|---|---|---|
| **gfx1100** (RX 7900 XT, 20 GB), Linux, ROCm 10.0 pip SDK (HIP 7.15), torch `2.13.0+rocm10.0.0`, Python 3.14 | **Validated daily target** | `gate_min.sh` tiers 1–4 PASS (7,411 pytest cases, WMMA golden 27/27, WMMA GEMM 56/56); live validation and alternating A/B on `Qwen3.8-27B`, `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, and `Hy4-flash B3` ([TESTING.md](TESTING.md)). |
| **gfx1101, gfx1102, gfx1150, gfx1151, gfx1200, gfx1201** | **Upstream native ROCm (untested here)** | Built and supported by upstream v1.7.2; not exercised on hardware in this fork. |
| **CUDA** | **Upstream untouched** | Zero C++/CUDA diffs from `v1.7.2`; not exercised here. |
| **Windows / multi-GPU TP / RDNA conversion** | **Not validated here** | Arena unit tests simulate Windows only; multi-GPU TP and `convert.py` are untested on RDNA here. |

## What runs where

- **Library & extension (`exllamav3/`, `exllamav3_ext`):** upstream v1.7.2 native ROCm build
  (`setup.py` + `exllamav3/util/cuda_flags.py`) plus the 9 hardened Python files.
- **Server (`rocm_tools/exl3_server/`):** FastAPI OpenAI- and llama.cpp-compatible server supporting
  `<think>`, Hy4 (`<thought>`), OpenAI Harmony (`gpt-oss`), and Muse-Glimmer, plus vision and tool
  calling. Launches the WebUI by default.
- **WebUI (`rocm_tools/exl3_webui/`):** dependency-free Node 22+ proxy over the built llama.cpp UI,
  with workspace-confined tools and optional MCP CORS proxy.
- **Verification (`bench/gate_min.sh`, `rocm_tools/`):** portable 4-tier gate (server/WebUI, static
  + WMMA golden, 200 pytest modules, WMMA GEMM).

## Where to go next

| Goal | Document |
|---|---|
| Install and run | [`README.md`](../../README.md), [`rocm_tools/exl3_server/README.md`](../../rocm_tools/exl3_server/README.md) |
| Release summary and migration notes | [RELEASE_NOTES.md](RELEASE_NOTES.md) |
| Upstream Python delta | [`rocm_patches/UPSTREAM_PY_CHANGES.md`](../../rocm_patches/UPSTREAM_PY_CHANGES.md), [DIVERGENCES.md](DIVERGENCES.md) |
| Testing and measurements | [TESTING.md](TESTING.md) |
| Known issues and limits | [KNOWN_ISSUES.md](KNOWN_ISSUES.md) |
| Decisions and workflow | [DECISIONS.md](DECISIONS.md), [DEVELOPMENT.md](DEVELOPMENT.md) |
