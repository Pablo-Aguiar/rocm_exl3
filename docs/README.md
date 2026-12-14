# Fork documentation

This directory holds the fork's documentation. `doc/` (singular) belongs to upstream ExLlamaV3 and
is kept as upstream ships it.

## Start here

| If you want to… | Read |
|---|---|
| see what changed in the current v1.7.2 native ROCm line | [fork/RELEASE_NOTES.md](fork/RELEASE_NOTES.md) |
| understand the repository layout, upstreams, and platform matrix | [fork/OVERVIEW.md](fork/OVERVIEW.md) |
| inspect the 9 Python files modified over upstream v1.7.2 | [../rocm_patches/UPSTREAM_PY_CHANGES.md](../rocm_patches/UPSTREAM_PY_CHANGES.md) |
| diagnose a crash, NaN, or known limitation | [fork/KNOWN_ISSUES.md](fork/KNOWN_ISSUES.md) |
| run the test gates safely on a desktop GPU | [fork/TESTING.md](fork/TESTING.md) |
| build, branch, and sync with upstream tags | [fork/DEVELOPMENT.md](fork/DEVELOPMENT.md) |
| check architecture and process decisions (ADRs) | [fork/DECISIONS.md](fork/DECISIONS.md) |

## Reference and archive

| Document | Content |
|---|---|
| [changes/](changes/README.md) | Change records: `L-` (this fork, up to L-051), `C-` (CarouselAether legacy layer), `R-` (review findings) |
| [fork/TRACEABILITY.md](fork/TRACEABILITY.md) | Problem → cause → solution → commit → test → status |
| [fork/DIVERGENCES.md](fork/DIVERGENCES.md) | Upstream divergence summary (current v1.7.2 surface + archived v1.5.3 inventory) |
| [fork/PLAN.md](fork/PLAN.md) | Technical plan and phase status |
| [fork/HISTORY.md](fork/HISTORY.md) | Chronology from the legacy v1.5.3 fork to the native v1.7.2 line |
| [fork/ARCHITECTURE.md](fork/ARCHITECTURE.md), [fork/PATCHES.md](fork/PATCHES.md), [fork/ENV_VARS.md](fork/ENV_VARS.md) | Legacy v1.5.3 ROCm architecture, retired `rocm_py` patches, and environment variables |
| [fork/TOOLS.md](fork/TOOLS.md), [fork/DOC_AUDIT.md](fork/DOC_AUDIT.md) | Tool inventory and documentation audit history |
| [history/reviews.md](history/reviews.md) | Historical October 2026 review records |
| [RDNA_WMMA.md](RDNA_WMMA.md) | RDNA3 WMMA layout and precision rules |

## Elsewhere in the tree

| Document | Content |
|---|---|
| [`rocm_tools/exl3_server/README.md`](../rocm_tools/exl3_server/README.md) | Bundled OpenAI-compatible server flags and endpoints |
| [`rocm_tools/exl3_webui/README.en.md`](../rocm_tools/exl3_webui/README.en.md) | Bundled llama.cpp WebUI guide (Portuguese companion: `README.md`) |
| [`rocm_patches/UPSTREAM_PY_CHANGES.md`](../rocm_patches/UPSTREAM_PY_CHANGES.md) | Exact Python edits over upstream v1.7.2 and removal criteria |
| [`rocm_patches/UPSTREAM_BACKPORTS.md`](../rocm_patches/UPSTREAM_BACKPORTS.md) | Historical cherry-pick log from the legacy v1.5.3 line |
| [`CLAUDE.md`](../CLAUDE.md) | Quick contributor guide (build, tests, server/WebUI structure) |

## Conventions

- **Evidence labels:** Proven, Validated, Reported, Upstream-confirmed, Hypothesis, Experimental,
  Unknown ([changes/README.md](changes/README.md)).
- **SHAs:** eight characters; upstream SHAs name the turboderp commit.
- **Language:** English for repository docs (`docs/`); WebUI user docs carry Portuguese originals
  with English companions (ADR-016).
