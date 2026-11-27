# Documentation audit (2026-10-17)

This page records what the consolidation found wrong or stale in the existing documentation, and
what was done about each item. It also lists candidates for deletion, which have **not** been
deleted: removing anything needs the maintainer's approval. Finally, it lists code comments that
are stale, to be fixed in PLAN F4, because this consolidation changed documentation only.

## 1. Contradictions and stale statements

| # | Where | Problem | Resolution |
|---|---|---|---|
| 1 | `README.md` "What this fork changes"; `CLAUDE.md` | "seven upstream files differ… that is the whole surface", while `develop` differs in 85 upstream-owned paths | README now separates layer A (7 files) from `develop` (85 paths) and points to DIVERGENCES |
| 2 | `README.md` | "`rocm_patches/` has the patch export for the Python edits": no such file | Replaced by a pointer to `UPSTREAM_PY_CHANGES.md` |
| 3 | `RDNA_NOTES.md` "Syncing" | "No upstream `.py` file carries a ROCm edit (only the two-line hook)", contradicting `UPSTREAM_PY_CHANGES.md` | Corrected, original wording noted |
| 4 | `RDNA_NOTES.md` Switches + Qwen3.8 table | `EXL3_ROCM_ROUTER_STD_MR` listed as on, retired at v1.5.3 | Marked retired |
| 5 | `setup.py:150–155`, `graph_rdna.hip:2–3` | "capture/replay on from 7.14 / ROCm 10"; the actual default is off on every runtime | **Code comment, PLAN F4** |
| 6 | `setup.py:165–168` | "rocm_py routes bsz ≤ MAX_BSZN MoE decode to the fused exl3_moe"; the default is the mgemm route + `moe_decode` | **Code comment, PLAN F4** |
| 7 | `rocm_py/__init__.py:617–619, 658, 766, 788` | Messages say "mgemm NaNs" / "exl3_moe unvalidated", contradicting their own retirement notes | **Code messages, PLAN F4** |
| 8 | `RDNA_NOTES.md` "ROCm wheel stack", `rocm/README.md` header | "Production stays on system ROCm 7.2.4" vs README "ROCm 10 recommended" | Annotated as the 2026-08-27 verdict, superseded; rocm/README notes ROCm 10 and gfx1100 |
| 9 | `rocm_tools/README.md`, `README.md`, `RDNA_NOTES.md` | Source count 117 / ~130 / 134 | rocm_tools README updated to 134; README's "~130" left as approximate |
| 10 | `rocm_tools/README.md` | "Nothing is hardcoded to one machine" | Corrected; list in TOOLS.md |
| 11 | `rocm_tools/README.md` | Narrow-kv tile selected "explicitly in triton_paged.py"; that edit was dropped | Corrected (`EXL3_ROCM_PREFILL_HD128`) |
| 12 | `rocm_tools/README.md` | "The RDNA_NOTES table covers every script" | Corrected; the missing tools are in TOOLS.md |
| 13 | `rocm/README.md` | Exclusion list misses `routing.cu`, `hc_mix.cu`, `routing_gemm.cu`, `hc_mix_tiled.cu` | Added; full table in ARCHITECTURE |
| 14 | `README.md` | "Vision/multimodal is untested", while validated with `-vision` on gfx1100 | Corrected, with the R-003 caveat |
| 15 | `README.md` flag table | `-tp*` flags listed while TP is unavailable | Annotated |
| 16 | `rocm_tools/exl3_server/README.md` | 2026-08 gfx1151 verdict "skip -mtp/DFlash" vs the current README | Marked superseded, with current numbers |
| 17 | `RDNA_NOTES.md` "Model bring-up" | Laguna BF16 drafter "a net loss" vs README 35.4 vs 34.2 t/s | Annotated with the later numbers |
| 18 | `README.md` flag table | Missing `-rf`, `-vision`, `-vmp`, `-no_webui`, `-webui_*` | Added |
| 19 | `CLAUDE.md` | "two library fixes"; branch list missing six merged branches and the backup | Corrected |
| 20 | `CLAUDE.md` | Names only two scripts that need `exlproject/` | Corrected; TOOLS.md |
| 21 | `bench/run_gates.sh:2`, `rocm_tools/attn_check.py:138`, `rocm_py/__init__.py:530` | Cite `PLAN.md` and `ROCM724_CHECK.md`, which are not in the repo (CarouselAether's private `exlproject/`) | **Code comments, PLAN F4/F9**: say "maintainer's notes (not in repo)" |
| 22 | `rocm_tools/README.md:114`, `UPSTREAM_PY_CHANGES.md` | Cite branch `opt/dflash-drafter`, which exists only on CarouselAether's side | Left as historical names (the branch's result is commit `3a4502d5`) |
| 23 | `docs/RDNA_WMMA.md` | Line citations pinned to `97063b3`; `setup.py:288` moved | Note added at the top |
| 24 | `rocm/README.md` Status | "regression suite green on six models" vs `REGRESS.md` listing metrics without reference (thermal-killed) | **Open**: both are layer A's gfx1151 statements; not verifiable here |
| 25 | `README.md` Install | Clone URL `CarouselAether/rocm_exl3`, while this fork's origin is `Pablo-Aguiar/rocm_exl3` | **Closed 2026-11-27**: the README clones `Pablo-Aguiar/rocm_exl3` at `develop`, the repository's default branch |
| 26 | `rocm_tools/exl3_webui/UPSTREAM.md:6` | Named the maintainer's original llama.cpp checkout path | **Corrected 2026-10-21** (L-024): no path; `prepare.sh` takes the checkout from its argument, `LLAMA_CPP_DIR` or `~/llama.cpp` |
| 27 | `RDNA_NOTES.md` QSA section | "Not audited" for the MLA/DSA full-width top-k | Updated: confirmed for MLA (R-005), with the upstream fix |
| 28 | `rocm_tools/hipcc_probe.sh:47–55` | Says it mirrors setup.py's LDS table but uses 90 KB for gfx110x/gfx120x | **Script, PLAN F6** (R-017) |

## 2. Redundancy

Overlapping documents were kept on purpose. Each one points to a single owner of the material:

| Topic | Owner | Pointers from |
|---|---|---|
| Kernel and performance switches | RDNA_NOTES "Switches" | ENV_VARS.md (adds the rest) |
| Verification tools | RDNA_NOTES "Verification tools" | TOOLS.md (adds the missing ones and portability), rocm_tools/README |
| Exclusion reasons | `setup.py` comments | ARCHITECTURE table, rocm/README |
| Backport list | UPSTREAM_BACKPORTS.md | change records L-012…L-014, DIVERGENCES |
| Server flags | README "Server" | server README, CLAUDE.md |
| Branch workflow | DEVELOPMENT.md | CLAUDE.md (agent-oriented copy) |

## 3. Candidates for deletion (nothing deleted)

| Candidate | Kind | Why it could go | Why it might stay |
|---|---|---|---|
| `build/exllamav3_ext.so.bak-before-gatefix` | ignored build artefact | Stray backup of an old build | Only value is bisecting that build; unknown which commit it is |
| `rocm_tools/exl3_webui/.cache/dist-backup-2026-10-10/`, `.cache/prepare-zPjhHJnR/` | ignored WebUI build leftovers (part of the 1.5 GB `.cache`) | A previous UI build and a leftover staging dir | The backup allows a quick UI rollback |
| `rocm_tools/exl3_webui/test-results/` | ignored test evidence (2026-10-02..05) | Old browser-test output | It is the evidence behind `VALIDATION.md` |
| branch `backup/feat-exl3-server-webui-2026-10-05` | git branch | Its content is on `develop` (8/10 commits patch-equivalent; the other two split or moved, L-016) | Cheap to keep; deleting is irreversible once the reflog expires |
| `bench/regress_ref/ref.json`, `REF.md` | tracked | Reference values from gfx1151, with ~60 `/home/carousel` paths, unusable here | They document layer A's acceptance thresholds; a new gfx1100 reference should be added beside them, not replace them |
| `CLAUDE.md` (in a public repo) | tracked | Agent-specific, with machine paths | Useful contributor guide. **Decided 2026-11-27: kept** (machine notes stay in the ignored `CLAUDE.local.md`) |
| the review folder's `scratch/` (`rocm_exl3-review-2026-10-16/`, outside the repo) | adapted test copies with symlinks into the live checkout | Not a frozen copy, so misleading as evidence | Shows how the 2026-10-16 suite was adapted (TESTING reproduces the recipe) |

Things that must **not** be deleted:

- the review logs;
- the external review reports;
- the Claude and Codex session records;
- the maintainer's `dsh` serving logs (the only gfx1100 serving numbers; outside the repo);
- the private `exllamav3` validation artefacts (outside the repo).

The opposite risk: `feat/hwlog` (`192e2a4c`) and `adf6ae5f` exist only in the reflog and will be
garbage-collected eventually. Tag them if they should survive (PLAN F0).

## 4. Documentation gaps that remain

- The original engineering diary of layer A after `847eab47` (CarouselAether's private notes).
- gfx1100 performance tables comparable to the README's gfx1151 table. A regression reference
  for gfx1100 does not exist.
- A user-facing English troubleshooting page for the WebUI (`VALIDATION.md`/`UPSTREAM.md` are
  Portuguese only).
- The content of CarouselAether issues #1, #2, #4 and #7, cited by commits.
