# Fork documentation

This directory is the fork's documentation. `doc/` (singular) is upstream ExLlamaV3's and is
left as upstream ships it.

## Start here

| If you want to… | Read |
|---|---|
| know what this repository is (three layers, platforms, upstreams) | [fork/OVERVIEW.md](fork/OVERVIEW.md) |
| know what to work on next | [fork/PLAN.md](fork/PLAN.md) (supersedes earlier plans) |
| understand how the ROCm build, siblings, `rocm_py`, HIP graphs and CPU MoE offload work | [fork/ARCHITECTURE.md](fork/ARCHITECTURE.md) |
| turn a fork behaviour off | [fork/ENV_VARS.md](fork/ENV_VARS.md), [fork/PATCHES.md](fork/PATCHES.md) |
| diagnose a crash, NaN or slowdown | [fork/KNOWN_ISSUES.md](fork/KNOWN_ISSUES.md) |
| run tests safely | [fork/TESTING.md](fork/TESTING.md) |
| build, branch, sync with upstream | [fork/DEVELOPMENT.md](fork/DEVELOPMENT.md) |

## Reference

| Document | Content |
|---|---|
| [changes/](changes/README.md) | One record per significant change: layer A (`C-`), this fork (`L-`), open review findings (`R-`) |
| [fork/TRACEABILITY.md](fork/TRACEABILITY.md) | Problem → cause → solution → commit → test → state, plus the gaps in the record |
| [fork/DIVERGENCES.md](fork/DIVERGENCES.md) | Every upstream-owned file that differs from v1.5.3, by origin and kind, and its state against turboderp `master` |
| [fork/RELEASE_NOTES.md](fork/RELEASE_NOTES.md) | What `develop` adds to CarouselAether's `main`, one line per change record |
| [fork/HISTORY.md](fork/HISTORY.md) | Chronology from the legacy fork to today |
| [fork/DECISIONS.md](fork/DECISIONS.md) | Architecture and process decisions (ADR-001…) |
| [fork/TOOLS.md](fork/TOOLS.md) | Tools missing from RDNA_NOTES' table; non-portable assumptions |
| [fork/DOC_AUDIT.md](fork/DOC_AUDIT.md) | Stale statements found and fixed, candidates for deletion, remaining gaps |
| [history/reviews.md](history/reviews.md) | The October 2026 reviews and where their evidence lives |
| [RDNA_WMMA.md](RDNA_WMMA.md) | WMMA layout rules (layer A) |

## Elsewhere in the tree

| Document | Content |
|---|---|
| [`exllamav3/exllamav3_ext/rocm/RDNA_NOTES.md`](../exllamav3/exllamav3_ext/rocm/RDNA_NOTES.md) | Maintainer reference cited by kernel comments: switches, hardware facts, why each sibling differs, perf records, sync procedure, verification tools |
| [`exllamav3/exllamav3_ext/rocm/README.md`](../exllamav3/exllamav3_ext/rocm/README.md) | Shim and exclusion mechanics |
| [`rocm_patches/UPSTREAM_BACKPORTS.md`](../rocm_patches/UPSTREAM_BACKPORTS.md) | turboderp commits after v1.5.3: applied, pending, not applicable |
| [`rocm_patches/UPSTREAM_PY_CHANGES.md`](../rocm_patches/UPSTREAM_PY_CHANGES.md) | Edits to upstream Python files |
| [`rocm_tools/README.md`](../rocm_tools/README.md), [`rocm_tools/exl3_server/README.md`](../rocm_tools/exl3_server/README.md), [`rocm_tools/exl3_webui/README.en.md`](../rocm_tools/exl3_webui/README.en.md) | Tools, server, WebUI |
| [`bench/REGRESS.md`](../bench/REGRESS.md) | Layer A's regression suite (gfx1151, needs `exlproject/`) |
| [`CLAUDE.md`](../CLAUDE.md) | Agent and contributor quick guide for this workstation |

## Conventions

- **Layers:** **0** turboderp v1.5.3, **A** CarouselAether's port (`main`), **B** this fork
  (`develop`).
- **Evidence labels:** Proven, Validated, Reported, Upstream-confirmed, Hypothesis,
  Experimental, Unknown ([changes/README.md](changes/README.md)).
- **Shas:** eight characters; turboderp shas name the upstream commit, not the local
  cherry-pick.
- **Language:** English. The WebUI's Portuguese documents are kept, with English companions
  (ADR-016).
