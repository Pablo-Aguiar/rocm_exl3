# History of the fork

A chronological reconstruction from `git log`, the reflog, the commit bodies, and the dated notes
the maintainers kept outside the repository. Change IDs refer to [../changes/](../changes/README.md).
Where the evidence ends, this page says so instead of filling the gap.

## Before 2026-08: the legacy fork

An earlier ROCm fork of exllamav3 **v0.0.29** existed. It patched kernels and five upstream
Python modules in place, routed decode through an RDNA GEMV, and had a MultiLinear guard and a
fused-MoE guard that disabled working kernels. "Quantization never worked" on it (commit
`8c93762b`). Its repository and author are **not recorded** in this tree. The
`rocm_tools/ROCM_PORT_MAP.md` that compared it with upstream v1.3.0 was removed in `847eab47`
and is readable with `git show 847eab47^:rocm_tools/ROCM_PORT_MAP.md`.

## Phase A1 (2026-08-01 to 08-13): the new port, on gfx1151

- **Shim and build** (C-001, C-002). The compile count went from 31/50 to 43/50, then to 44/50
  with the `rope_rdna` sibling (C-006).
- **Kernel siblings** (C-005), with the three split-K defects that had produced the NaNs the
  legacy guards papered over.
- **`rocm_py`** (C-004); the legacy guards were deliberately not carried.
- **First docs.** `PHASE4.md` was written and removed again within days (`8c93762b`, `a407bd65`).
- **Rebase onto upstream v1.4.1** (`4b36ebcb`): the port was rewritten onto the tag. That is why
  author dates precede the parent commit dates.
- **Decode investigation** (C-007, C-008): from 7.6 to ~20.8 t/s on Laguna. It came with three
  public retractions: the shape-3 artifact, the "fp32 GEMV is slower" claim, and the
  "exl3_moe in decode" claim. Software pipelining was tried and reverted (`8ecd2f7b`).
- **ROCm 7.13 wheel test** (`92f9d941`): stay on system 7.2.4; dual-runtime `dlopen` fix (C-003).

## Phase A2 (2026-08-17 to 08-28): server, graphs, DSA

- **Bundled server** (`ace41102`) and its disconnect-poll fix (C-031).
- **HIP graphs disabled on ROCm 7.2.4** (C-009), with probes that prove the defect is in the
  runtime.
  - The "multi-turn coherency collapse" that triggered the investigation was a client sampler
    setting (an unbounded `penalty_range`).
  - The 7.14 retest found graphs correct but flat (`70b0600c`, `67d90468`, `bb260729`).
- **Merge of upstream v1.4.4** (`c6d632a4`, `0d12c3e3`).
- **DSA split retune** (C-011).

## Phase A3 (2026-09-20 to 09-23): v1.5.0, ROCm 10, decode work

- **Merge of v1.5.0** (`5ef77ec7`), shipped before it was compiled on RDNA.
  - Validated a few days later (`311ff549`), which also added the RDNA4 trap fallback (C-010).
  - The sync hid a 2× MoE decode regression, found and fixed in `88d40eb7` (C-012).
- **ROCm 10 / HIP 7.15**: graphs gated on from 7.14 (`6879e412`).
- **hgemm narrow-N** (C-013), **launch fusion** (C-014), **multi-row GEMV for MTP** (C-015).

## Phase A4 (2026-09-26 to 10-02): "Phase 0" harness and the perf stack

- **Kickoff interview.** The maintainer's agent workflow started with a question log (Q-1…Q-13),
  kept in `ENGINEER_QUESTIONS.md` and moved out in `847eab47`. Decisions that still matter are in
  [DECISIONS.md](DECISIONS.md):
  - plain decode is the primary metric;
  - the extension follows the sibling rule, while Python hooks may be more liberal;
  - the last-page recurrent split is kept;
  - upstream numerics are followed at v1.5.3.
- **Bench harness, gates, PPL baselines and the WMMA golden gate** (C-033).
  - Baseline `97063b3`: pp512 112.8, tg128 18.02 t/s on DS4.
  - A thermal trip on 2026-09-26 led to `thermal_guard` and the boost-off rule (`5226de53`).
- **Perf stack.** Each item was A/B-gated and is bit-identical or within PPL tolerance:
  - WMMA GEMM backend (C-016);
  - MQA DSA decode and prefill (C-017, C-020);
  - GEMV tiles core (C-018);
  - pipelined MoE (C-019);
  - decode leftovers (C-021);
  - GatedResidual (C-022);
  - buffer-ops and the n-gram lock (C-023);
  - prefill tiles (C-024).
- **Merge of v1.5.3** (`1d637b50`) with sibling re-sync (C-025), half-integer fast paths (C-026),
  MLA fixes for GLM-5.3 (C-027, C-028), DFlash draft rows (C-029).
- **Lean repository** (`847eab47`): working logs and results moved to the maintainer's private
  folder; RDNA_NOTES condensed from 2,863 to 1,133 lines (C-034).
- **Issue fixes from users**:
  - `--offload-arch` on the link (#4);
  - the 64 KB LDS budget (#1);
  - the ROCm 10 pinned stack;
  - prefill splits from a gfx1100 user report (C-030).

## Phase B1 (2026-10-03 to 10-06): this fork starts on gfx1100

- **2026-10-03.**
  - Lane-0 block-reduce fix (L-001), found on Qwen3.8-Flash-Next decode.
  - Server features: tool calls, WebUI tools, MCP, phone photos (L-006, L-007). The first
    version was on `feat/exl3-server-webui`.
- **2026-10-05.**
  - That branch was rewritten into one commit per feature. The pre-rewrite tip is kept as
    `backup/feat-exl3-server-webui-2026-10-05`, and nothing in it is missing from `develop`.
  - HIP graphs off by default after long-serving faults (L-002).
  - `develop` created from `main` at `871dce33`.
- **2026-10-06.** QSA stale score tail (L-008): GPU faults within a minute of serving
  Qwen3.8-Flash-Next.

## Phase B2 (2026-10-08 to 10-12): reformat, backports, serving tune-up

- **2026-10-08.** The machine was reformatted.
  - The repo moved to a new local path; `fix/local-paths` (`37677bd4`, L-015).
  - The first `develop` merge of that branch (`bdae0248`) was reset and redone as `e048fabd`.
- **2026-10-09.**
  - Comparison with turboderp v1.6.0, which now has native ROCm.
  - The QSA/MLA fix was written for the maintainer's private copy of upstream (outside this
    repo; see L-008).
- **2026-10-10.** An ASGI error report started a chain of fixes:
  - `fix/cpu-moe-fp16-overflow` (L-003);
  - `fix/server-generation-errors` (L-009);
  - `fix/turboderp-backports`, with 46 cherry-picks and the triage document (L-013, L-014);
  - `fix/server-moe-cpu-pin` (L-010);
  - `fix/draft-confidence-nonfinite` (L-004).

  Branches were rebased onto `5226de53` and amended, and `develop` was rebuilt by merges. Earlier
  merge commits (`3e6d8b89`, `e3ccbb21`, `a4147551`, `be59ea2f`, `bd99a7bb`, `6f13ef59`,
  `02f390b9`) were discarded by `reset: moving to origin/develop`.
- **2026-10-11.** `feat/hwlog` (`192e2a4c`) and doc commit `adf6ae5f` were merged into
  `develop`. They were removed on 10-12 by a reset to `origin/develop`, at the maintainer's
  request (L-016).
- **2026-10-12.**
  - The Swift-Qwen loop was traced to half-integer CPU MoE; `c42ff710` backported (L-012). A
    first pick on a short-lived `fix/cpu-moe-frac` was abandoned.
  - The prefill drop was traced to the host-core reservation, fixed with one worker per physical
    core (L-011).
  - Last push: `origin/develop` = `6c0caa0d`. `develop` was then 2 commits ahead (`6aefe660`,
    `906a7929`), and still is.
- **2026-10-13/14.** The server was integrated into an external agent harness (DSH). This is the
  source of the serving numbers in [OVERVIEW.md](OVERVIEW.md); none of it is in this repo.

## Phase B3 (2026-10-16 to 10-17): reviews and consolidation

- **2026-10-16.** A review of `906a7929` (run by another agent):
  - eight findings;
  - ~1000 tests run on adapted copies;
  - documented outside the repo.

  One of its runs (pytest plus `repro_rope.py`) caused a GPU page fault, then an MES hang and a
  MODE1 reset that took the desktop session down. After the reset, the GPU stayed at 100% busy
  until reboot. See TESTING "GPU-hang risk".
- **2026-10-17.**
  - A critical re-review corrected the impact and trigger of two findings, added five, and
    found methodological errors in the review's plan ([../changes/reviews.md](../changes/reviews.md)).
  - Remotes fetched: turboderp `master` moved to `a3bfbfd0` (v1.6.3, 62 new commits since
    `38ea06a5`).
  - This documentation was written on `docs/fork-consolidation`.

## Phase B4 (2026-10-17): first plan phases implemented

- **Fixes applied:**
  - The clean upstream cherry-picks of PLAN F1: CPU MoE reload, DSv4 checkpoint size, QSA/MLA
    eager bound with `ef55f38b`.
  - RoPE accurate sin/cos (F2).
  - Server DRY bounds, breakers, validation and `/health` (F3).
  - The JIT guard and patch failure policy (F4).
  - The probe's LDS table.
- **New regression:** the selection test showed that the upstream QSA/MLA fix was inert in the
  fork's graphs-off mode. The fork had copied `96838c94`'s default but not its `Graph::disabled`
  mechanism (R-018). It was applied, with the sibling setting the flag.
- **Validation:**
  - every new test fails on the old code and passes on the new;
  - the per-module suite on the integration build is clean apart from known, pre-existing items;
  - QSA bounds hold on Qwen3.8-Flash-Next with the Python patch off;
  - Qwen3.8-27B decode is bit-identical across the graph-mechanism change;
  - PPL on 8K rows: 5.406462 → 5.406321.
- **Process:** all testing used isolated extension builds under `build/iso-*`, so the installed
  extension the maintainer serves with stayed untouched.

## Phase B5 (2026-10-20): plan F0, F1.5, F1.6 and F5 closed, QSA_TAIL retired

- `develop` and the 2026-10-17 topic branches pushed to `origin` (with the maintainer's approval);
  the dropped hwlog commits kept as tags `archive/feat-hwlog` and `archive/feat-hwlog-docs`.
- The installed extension was rebuilt from `develop` for the first time since 2026-10-12, so the
  served build now has the 2026-10-17 fixes.
- `EXL3_ROCM_QSA_TAIL` retired after the model-level check passed with it off and on (L-008).
- `bench/gate_min.sh`, the first gate that runs on this machine (L-017); a race in the WebUI
  browser test fixed along the way (L-018).
- R-014 triaged: not affected on Triton 3.8; the hint became an optimization candidate (F7.8).
- PLAN F1.5: 11 latent turboderp fixes picked with tests (L-019); the old fractional trellis kernel
  hung the GPU at K = 5.5. F1.6 (`cf15c604`) found not applicable to this fork's GEMM grids.
- PLAN F5: a sampling failure in one job no longer stops the generator (L-020).

## Publication preparation (2026-11-27)

Before the repository was made ready to publish, this fork's own commits were rewritten to drop
the machine paths early commits had carried (the maintainer's home and data-disk directories),
with `git filter-repo --replace-text` limited to the commits not in CarouselAether's `main`,
turboderp's branches or the release tags, so those keep their hashes and signatures. The trees
are unchanged; commit messages and the hashes cited in the docs were updated to the new
commits. The old-to-new map is kept with the maintainer's notes.

## Gaps in the record

- **The full engineering diary of layer A** (`RESULTS.md`, `PROFILE.md`,
  `ENGINEER_QUESTIONS.md`, `bench/results/`, the pre-condensation RDNA_NOTES, `exlproject/PLAN.md`).
  The first four are readable in git history before `847eab47`. `exlproject/PLAN.md` and the
  maintainer's later notes are not available.
- **The legacy v0.0.29 fork.** Only its effects are described.
- **Root cause of the ROCm 10 graph-replay NULL-read faults** (L-002): unknown.
- **Root cause of the NaN in the MTP drafter** (L-004): unknown; seen once.
- **The original `bincount` failure that started L-003**: never reproduced locally.
- **Which test caused the 2026-10-16 GPU reset**: not isolated.
- **Measured gains of layer A on gfx1100**: never re-measured here. The README's numbers are
  gfx1151 numbers.
