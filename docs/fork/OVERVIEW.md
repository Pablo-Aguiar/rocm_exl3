# Fork overview

This repository is a ROCm/RDNA build of [turboderp's ExLlamaV3](https://github.com/turboderp-org/exllamav3).
The Python package is still `exllamav3`. Three layers make up the tree. Most confusion about
"what this fork changes" comes from treating them as one, so every other document names the
layer it talks about.

| Layer | Git range | Maintainer | Content |
|---|---|---|---|
| **0: upstream base** | tag `v1.5.3` (`d3739fd3`, 2026-09-27) | turboderp | The CUDA project. |
| **A: ROCm port** | `v1.5.3..main` (105 commits; `main` = `upstream/main` = `5226de53`, 2026-10-02) | [CarouselAether/rocm_exl3](https://github.com/CarouselAether/rocm_exl3) | Shim, kernel siblings, `rocm_py` patches, server, tools, bench. Developed on gfx1151 (Strix Halo). |
| **B: this fork** | `main..develop` (117 commits, 2026-10-03 to 2026-10-12) | Pablo Aguiar (`origin` = `Pablo-Aguiar/rocm_exl3`) | Bug fixes found on gfx1100, 49 turboderp backports, server and WebUI features, documentation. Developed on an RX 7900 XT (gfx1100). |

Records of every significant change, layer by layer, are in [../changes/](../changes/README.md).
The chronological story is in [HISTORY.md](HISTORY.md). Divergences from upstream, file by
file, are in [DIVERGENCES.md](DIVERGENCES.md).

## Relationship to upstream projects

- **turboderp-org/exllamav3** (remote `turboderp`, fetch-only).
  - Layer A tracks its tags: v1.3.0 → v1.4.1 → v1.4.4 → v1.5.0 → v1.5.3.
  - Layer B cherry-picks its fixes made after v1.5.3.
  - At the 2026-10-17 fetch, turboderp `master` is `a3bfbfd0` (v1.6.3). It is 265 commits
    (235 non-merge) past v1.5.3. Develop carries 49 of them as `cherry-pick -x` (50
    "cherry picked from" lines).
  - **turboderp v1.6.0 ships its own native ROCm backend.** It uses a different layout, but the
    same directory name `exllamav3_ext/rocm/`. Whether to keep layer A or move to that backend is
    an open decision (ADR-008 in [DECISIONS.md](DECISIONS.md)).
- **CarouselAether/rocm_exl3** (remote `upstream`, fetch-only).
  - `main` has not moved since `5226de53` (2026-10-02).
  - The `rdna4` branch (`b5151ad0`, gfx12 WMMA) and the `rocm-10` branch (`97063b3a`) are not
    merged here.
- **llama.cpp.** The WebUI under `rocm_tools/exl3_webui` is built from a pinned llama.cpp
  revision (`6a1a922d…`); see [`rocm_tools/exl3_webui/UPSTREAM.md`](../../rocm_tools/exl3_webui/UPSTREAM.md).
- **rocm_wmma_gemm** (Adel Johar, MIT, `ea3aa74`) is vendored under
  `exllamav3_ext/rocm/vendor/`.

## Platform matrix

Evidence labels are defined in [../changes/README.md](../changes/README.md).

| Platform | Status | Evidence |
|---|---|---|
| gfx1100 (RX 7900 XT, 20 GB), ROCm 10 pip SDK, HIP 7.15, torch 2.15 nightly, Python 3.14, Linux | **Daily use by this fork** | Validated: server/WebUI suites, ~1000 pytest cases, CPU MoE half-rate checks (2026-10-16). Proven in serving: Qwen3.8-27B, Qwen3.8-Flash-Next (with `-mcl`, `-mtp`, `-vision`). |
| gfx1151 (Strix Halo, Radeon 8060S), ROCm 7.2.4 and ROCm 10 wheels | Layer A's development platform | Reported: 879-test gates, PPL baselines, a regression suite, performance tables. Not re-run here. |
| gfx1101, gfx1200, gfx1201 | Compile-only | Reported: `hipcc_probe --all` 134/134 (`dcc2f053`). RDNA4 runs MoE on the per-expert path (C-010). |
| gfx1150 | Unknown | turboderp `cf15c604` reports grid-barrier hangs in its own GEMM grid sizing. This fork's GEMM grids never exceed one block per WGP; the MoE kernel sizes its grid from the occupancy query (capped at 2 per WGP), so on a hang try `EXL3_ROCM_MOE_BPS=1` (UPSTREAM_BACKPORTS "F1.6"). |
| Windows | Not validated | Arena tests simulate Windows only. |
| Tensor parallelism | Not available on ROCm | `parallel/` is excluded from the build. |
| CUDA | Builds upstream's code path untouched | Reported by layer A (source counts). Not exercised by this fork. |

## What runs where

- **Library:** `exllamav3/`, upstream code plus the `rocm_py` patches applied at import.
- **Extension:** `exllamav3_ext`, built by `setup.py`'s `HIPBuildExtension`. Upstream sources are
  compiled as-is, except the 20 `ROCM_EXCLUDE` entries, which are replaced by `rocm/*_rdna.*`
  siblings. See [ARCHITECTURE.md](ARCHITECTURE.md).
- **Server:** `rocm_tools/exl3_server/server.py`, an OpenAI- and llama.cpp-compatible HTTP
  server. It starts the WebUI auxiliary (`rocm_tools/exl3_webui/server.mjs`) by default.
- **Tools and gates:** `rocm_tools/` and `bench/`. Many still assume CarouselAether's machine; see
  [TOOLS.md](TOOLS.md) and [TESTING.md](TESTING.md).

## Where to go next

| Goal | Document |
|---|---|
| Build and install | [`README.md`](../../README.md) ("Install"), [DEVELOPMENT.md](DEVELOPMENT.md) |
| Understand the ROCm mechanisms | [ARCHITECTURE.md](ARCHITECTURE.md), [`RDNA_NOTES.md`](../../exllamav3/exllamav3_ext/rocm/RDNA_NOTES.md) |
| Turn a fork behaviour off | [ENV_VARS.md](ENV_VARS.md), [PATCHES.md](PATCHES.md) |
| Diagnose a crash or NaN | [KNOWN_ISSUES.md](KNOWN_ISSUES.md) |
| Sync with upstream | [DEVELOPMENT.md](DEVELOPMENT.md), [`UPSTREAM_BACKPORTS.md`](../../rocm_patches/UPSTREAM_BACKPORTS.md) |
| Next steps | [PLAN.md](PLAN.md) |
