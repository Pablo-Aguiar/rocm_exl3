# Architecture and process decisions

These are short decision records. Each one gives the date, the status, the decision, the reason,
and the records that implement or depend on it.

Status values:

- **Accepted**: the decision is in force.
- **Proposed**: decided, not yet implemented.
- **Open**: still to be decided.
- **Superseded**: replaced by a later decision.

### ADR-001 Do not edit upstream C++/CUDA for ROCm; replace with siblings
- **Date / status:** 2026-08 (layer A) / Accepted.
- **Decision:**
  - An upstream source that cannot build or run correctly on RDNA is excluded in `ROCM_EXCLUDE`.
  - It is replaced by an `exllamav3_ext/rocm/**/<name>_rdna.*` sibling that exports the same
    symbols.
- **Exception (backports):** a turboderp fix is applied verbatim, with `git cherry-pick -x`, to
  upstream-owned files that the ROCm build compiles as they are. It is repeated in the sibling
  only when the file is replaced. The exception is used by `fix/reduce-lane0-store` and
  `fix/turboderp-backports`.
- **Why:**
  - Upstream files stay byte-comparable, so a sync is a merge plus a sibling update.
  - A backport stays recognisable as upstream's commit.
- **Consequences:** fixes to `libtorch/*.cpp`, `dsv4_compress.cu`, `util.cuh`, `dsa_topk.cu` and
  the sampling kernels are cherry-picks, not new siblings. The 2026-10-16 plan got this wrong
  (see [../changes/reviews.md](../changes/reviews.md)).

### ADR-002 Python divergences are import-time patches (`rocm_py`)
- **Date / status:** 2026-08-08 (`76d41c55`) / Accepted.
- **Decision:**
  - ROCm Python changes are monkeypatches applied at the end of `exllamav3/__init__.py`.
  - Each has an `EXL3_ROCM_*` switch.
  - Unavoidable edits to upstream `.py` files are logged in `rocm_patches/UPSTREAM_PY_CHANGES.md`.
- **Refinement:** the 2026-09-26 kickoff, Q-6, allows ROCm hooks in Python driver files when
  needed. The hook-insertion script it mentions (`exlproject/rocm_py_patches.sh`) is not in this
  repository.
- **Why:** each divergence carries its own reason and off switch, and the shared code diffs clean.

### ADR-003 Drive hipcc directly; no torch hipify
- **Date / status:** 2026-08-01 (`eb3ad4fa`, `263271aa`) / Accepted.
- **Why:**
  - hipify leaves graph/driver types unmapped.
  - hipify double-substitutes the compat macros.
  - A CUDA build stays on upstream's path untouched.

### ADR-004 HIP graphs off by default on every runtime
- **Date / status:** 2026-10-05 (`270bd6c2`) / Accepted.
- **Supersedes:** layer A's gating, which ran graphs from HIP 7.14 (`6879e412`).
- **Why:**
  - NULL-read memory faults appeared in long serving with graphs on: faults after 222k decode
    tokens, against 423k tokens clean with graphs off.
  - Graphs bring no decode gain on this hardware (C-009).
  - turboderp made the same change (`96838c94`).
- **Re-enable:** `EXL3_ROCM_HIP_GRAPHS=1`, for A/B on new runtimes.
- **Mechanism (amended 2026-10-17):** off means `Graph::disabled` (upstream's flag, `96838c94`),
  not only the sibling's passthrough. Upstream eager-path fixes rely on BC sites seeing
  `graph == nullptr` (R-018).

### ADR-005 Machine-tuned CPU MoE defaults live in the server, not the library
- **Date / status:** 2026-10-10/12 (`5c7fe156`, `9004b3d0`) / Accepted.
- **Decision:**
  - The library keeps upstream's CPU MoE defaults.
  - `exl3_server` pins workers (`EXL3_MOE_CPU_PIN=1`) and, without `-mct`, runs one worker per
    physical core.
- **Why:**
  - Both choices were measured faster on this machine: decode 28.7 vs 24.7 t/s, prefill 878 vs
    711 t/s.
  - The library default should not encode one machine.
- **Revisit:** when backporting turboderp `b28e19da`, which restores pinning on Linux.

### ADR-006 No HIP JIT; fail with guidance when the ROCm extension is missing
- **Date / status:** 2026-10-17 / Accepted, implemented in `d0398fb8`.
- **Decision:**
  - On ROCm, `exllamav3/ext.py` must not start `torch.utils.cpp_extension.load` when no compiled
    extension is importable.
  - It raises an error that points to `rocm_tools/build_rocm10.sh` and
    `--no-build-isolation`.
  - The same applies when an extension is present but fails to import (ABI mismatch after a torch
    update).
- **Why:**
  - The JIT path ignores `ROCM_EXCLUDE`, the siblings and the shim (R-006).
  - Implementing a HIP JIT would duplicate `setup.py`.

### ADR-007 Tensor parallelism is not supported on ROCm
- **Date / status:** 2026-08 / Accepted.
- **Why:** `parallel/` relies on CUDA IPC and inline PTX. It is excluded and stubbed.
- **Consequence:** turboderp TP commits are not backported.
- **Open item:** the `-tp` flags still appear in the README flag table (DOC_AUDIT).

### ADR-008 Base of the public fork: CarouselAether's layer or turboderp's native ROCm backend
- **Date / status:** 2026-10-17 / **Open** (PLAN F8).
- **Background:**
  - turboderp v1.6.0 ships its own ROCm backend under the same directory name
    (`exllamav3_ext/rocm/`), with a different layout.
  - Staying on CarouselAether's layer means continuing to port turboderp fixes by hand, 235
    commits behind at v1.6.3.
  - Moving to turboderp's backend would drop or re-port about 25 performance records (C-008 …
    C-026) and the `rocm_py` patches.
- **Input required:**
  - a file-by-file diff of turboderp `exllamav3_ext/rocm/` against the fork's siblings;
  - performance and correctness on gfx1100 for both;
  - which C-records upstream already covers.
- **Evidence so far (2026-11-23, outside this repository):** the bundled server, adapted to run
  on turboderp's official v1.6.7 ROCm wheels, served Qwen3.8-27B with MTP on gfx1100 at the same
  decode speed, MTP acceptance and prefill as this fork, with about 365 MiB less VRAM; its API and
  WebUI checks passed. Two of this fork's library fixes are missing there (L-020 sampling
  containment, L-004 NaN draft score), so the server recreates a stopped generator instead. Not
  compared: MoE models with CPU offload, quality (KL), other GPUs. This covers the "performance on
  gfx1100" input for one dense model only.
- **Speed, measured properly (2026-11-28, TESTING "Speed against the parent repositories"):** on
  Qwen3.8-27B, alternated runs, three per arm, official v1.6.7 decodes 2.4-2.6% faster without
  drafting (44.4 against 43.4 t/s), on its own torch 2.13 and on this fork's torch 2.15 alike, so the
  gap is in its newer code, not in the torch build or the flags. With MTP the two are level (fork
  97.7, official 97.1-98.8 t/s): this fork's MTP acceptance is higher (0.720 against 0.695). This
  fork is 3% faster than CarouselAether's `main` without drafting and 6% faster with MTP. The kernel
  behind the gap is not identified: neither torch's profiler nor `rocprofv3` traces this torch build.
- **Constraint until decided:** keep layer A, and keep backporting.

### ADR-009 Follow upstream numerics at syncs
- **Date / status:** 2026-09-29 (Q-13) / Accepted.
- **Decision:** at the v1.5.3 sync, keep upstream's deterministic router math, GDN prefill fp16 and
  paged-decode split/combine.
- **A/B handles kept:**
  - `EXL3_ROCM_ROUTER_DET=0`;
  - `EXL3_GDN_PROJ_FP32=1`;
  - `EXL3_GDN_CONV_TOKEN_MAJOR=0`.
- **Also decided:** keep both warmups in the server.

### ADR-010 Keep the last-page recurrent prefill split
- **Date / status:** 2026-09-27 (Q-12) / Accepted.
- **Why:** regenerating or continuing deep into a conversation matters more than first-prompt
  speed. Without the split, any prompt under 32K would be re-prefilled entirely.

### ADR-011 Measurement discipline
- **Date / status:** 2026-08 → 2026-10-17 / Accepted.
- **Rules:**
  - Plain decode is the primary metric; MTP is reported alongside it (Q-4).
  - Decode noise is about 5%. A claimed gain needs:
    - repeated, alternated runs;
    - a median above 5% on the target;
    - no regression above 5% on controls.
  - Same-arithmetic refactors must be bit-identical (`decode_bitwise.py`, `mgemv_bitwise.py`).
  - Legitimate reorderings use `decode_agree.py`.
  - Coverage is verified before timing (C-007).
  - Greedy outputs are never compared as strings: split-K atomics make them run-to-run
    non-deterministic.

### ADR-012 Correct before optimizing
- **Date / status:** 2026-10-17 / Accepted.
- **Decision:**
  - Correctness and compatibility phases (PLAN F0–F6) come before any optimisation (F7).
  - An optimisation needs a corrected baseline recorded first.

### ADR-013 Engineering logs outside the repository; technical facts inside
- **Date / status:** 2026-09-30 (`847eab47`); amended 2026-10-17 / Accepted.
- **Decision:**
  - Bulky dated logs and benchmark result files stay out of git (`bench/results/` is ignored).
  - Every fact that justifies code must be in the repository: in RDNA_NOTES, a change record or
    this directory.
- **Why:** the 2026-09-30 move left the reasons for several decisions reachable only from
  CarouselAether's private folder or from git history. This consolidation copies the facts in.

### ADR-014 One upstream commit per cherry-pick, never in bulk
- **Date / status:** 2026-10-10 / Accepted.
- **Rules:**
  - Each backport is a `git cherry-pick -x` of one turboderp commit, triaged first in
    `UPSTREAM_BACKPORTS.md`.
  - Follow-ups that fix a backported commit are picked together. Example: `74d48b7a` needs
    `ef55f38b`.
- **Why:**
  - Some upstream changes target components absent from this fork, such as the ROCm backend and TP.
  - Replaced sources need the fix in the sibling too.

### ADR-015 Patch failures: always visible, fatal only for correctness patches
- **Date / status:** 2026-10-17 / Accepted, implemented in `99b11a15`; `/props` exposure pending.
- **Decision:**
  - `rocm_py` always warns on `!! FAILED`.
  - A failure is fatal at import only for patches of kind **C** ([PATCHES.md](PATCHES.md)), or for
    every patch under `EXL3_ROCM_STRICT=1`.
  - Patch status is exposed in the server's `/props`.
- **Rejected alternative:** making every enabled patch fatal. A perf patch that breaks after an
  upstream sync would then stop the library from importing.

### ADR-016 Documentation language and location
- **Date / status:** 2026-10-17 / Accepted.
- **Decision:**
  - Fork documentation is in English, under `docs/`; `doc/` stays upstream's.
  - The WebUI's Portuguese documents and UI strings are kept as written, with English companions.
  - Machine-specific instructions are marked as such in `CLAUDE.md`.
