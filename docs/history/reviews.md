# Reviews of October 2026

This is a summary of the two reviews of `develop` at `906a7929` and of how far their evidence
goes. The findings themselves are change records R-001…R-017 in
[../changes/reviews.md](../changes/reviews.md). The consolidated plan is
[../fork/PLAN.md](../fork/PLAN.md).

The original artefacts are kept outside the repository, on the maintainer's machine, in
the review folder `rocm_exl3-review-2026-10-16/`. They are written in Portuguese and include local
paths, which is why the repository does not copy them (ADR-013). What follows lists them so
that the evidence can be found.

## 2026-10-16 review

- **Who:** an automated coding agent (OpenAI Codex), working on a copy of the tests in
  `/tmp/rocm-exl3-review`. That copy no longer exists; the folder above holds what remains.
- **Scope:**
  - code review;
  - comparison with the turboderp commits available locally (fetched up to `38ea06a5`);
  - test runs.
- **No code was changed.**
- **Output:**
  - `RELATORIO.md`: eight findings, R-001…R-008;
  - `PLANO_IMPLEMENTACAO.md`: a two-stage plan, now superseded;
  - `LEIA_PRIMEIRO.md`: how to resume, and how to read each log.
- **Decisions recorded with the user:**
  - fix before optimizing (ADR-012);
  - on ROCm, refuse the JIT with guidance instead of implementing a HIP JIT (ADR-006).
- **Incident:** one run (pytest plus `repro_rope.py`) caused a GPU page fault, then an MES hang
  and an amdgpu MODE1 reset, which killed the desktop session. After the reset the GPU stayed at
  100% busy until reboot. The test responsible was not isolated (TESTING "GPU-hang risk").

### Artefacts and what each one supports

| File | Supports | Caveat |
|---|---|---|
| `repro_cpu.py`, `repro_cpu.log` | R-001, R-002, R-003, R-004 (**Proven**) | Fake objects, no model |
| `repro_rope.py`, `rope.log` | R-008 (**Proven**) | Imports the repo checkout via `sys.path` with the installed extension |
| `jit_probe.log` | R-006 | Compiler intercepted, no real JIT run |
| `memops_probe.log` | R-007 (`resolved=false`) | — |
| `gates.log` | Suite part 1: 679 PASSED / 26 SKIPPED lines, 4 failures | Ended in a pytest `INTERNALERROR`, so failure messages are missing |
| `remaining.log` | Suite part 2: 339 passed, 2 failed (allocator), 3 skipped | Run with `-q`, so the module list is not recorded |
| `allocator_0.log`, `allocator_1.log` | The overflow cases pass in fresh processes, in both modes | Does not explain the cumulative failure (R-013) |
| `norm.log` | The RMSNorm > int32 case passes alone | — |
| `gdn2047.log`, `gdn2049.log` / `gdn_chunked_compare.log` | Out of memory inside `assert_close` / passes when compared in chunks | — |
| `mla.log` / `mla_fixed_fixture.log` | Stale `FakeSTC` / passes with `get_codebook_marker` | — |
| `windows_original_quiet.log` | 8 passed, 21 skipped | `windows_test_harness.log` came from a discarded adaptation; it is not evidence |
| `cpu_moe_half.log` | L-012 validation | — |
| `test_*.py.log`, `webui.log` | Server 44, WebUI 25 | — |
| `smoke_qwen27b.log`, `chat_qwen27b.log` | Generation and 2-job concurrency on Qwen3.8-27B | The raw-prompt run repeated `A:`; the chat-template run is clean. Not a quality, PPL or performance measurement. |
| `scratch/tests/` | How the suite was adapted | Symlinks into the live checkout, so this is not a frozen baseline |

## 2026-10-17 critical re-review

A re-check of every finding against the code and the upstream commits, carried out by Claude.

**Confirmed:**

- all eight findings;
- for R-001 and R-002, the upstream commit messages confirm the hang and the `IndexError`.

**Corrected:**

- **R-003:** worse impact than reported (all later requests fail), but a narrower organic
  trigger (on Qwen-VL the token before an image is `<|vision_start|>`). A client can still
  force it.
- **R-006:** the likely outcome is a failed compile, not a wrong extension. The ABI-mismatch
  case is uncovered.
- **R-007:** not only a performance matter. HIP's non-cyclic wait makes 32-bit flags unsafe.
- **R-013:** the discriminating experiment (the long run with expandable segments off) was never
  run.

**Added:**

- R-009, breaker followers penalized;
- R-010, `/health`;
- R-011, the breaker cache;
- R-015, host affinity;
- R-016, gates not run.

**Plan errors:**

- sibling ports proposed for files that are compiled as-is (ADR-001);
- stage 1 is mostly clean cherry-picks, which was tested with `--no-commit` and a reset;
- the sampler containment item was too large for stage 1;
- making every patch fatal contradicts the documented design (ADR-015);
- memops need a measurement first.

## 2026-10-17 consolidation

The consolidation fetched turboderp to `a3bfbfd0` (v1.6.3) and triaged 114 new commits
(UPSTREAM_BACKPORTS "After v1.6.0"). It added:

- **R-014:** turboderp `6b3d0fe8` suggests that C-028's divisibility-only hint can be
  finite-but-wrong.
- **R-017:** the `hipcc_probe.sh` LDS table.
- **A dependency:** `74d48b7a` needs `ef55f38b`.

It also wrote the `docs/` tree.
