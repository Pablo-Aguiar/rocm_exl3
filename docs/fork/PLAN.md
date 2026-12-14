# Technical plan

**Status:** adopted 2026-10-17. This plan supersedes the 2026-10-16 implementation plan
(`PLANO_IMPLEMENTACAO.md`, kept outside the repository) and every earlier plan as the reference
for next steps. Progress is tracked in the table below.

**Baseline:** `develop` `906a7929`, or this documentation merged on top of it. Upstream state at
planning time:

- turboderp `master` `a3bfbfd0` (v1.6.3);
- CarouselAether `main` `5226de53`.

**Principles:**

- Correct before optimizing (ADR-012).
- Prefer verbatim upstream commits over local code (ADR-001, ADR-014).
- Use one topic branch per phase item, merged into `develop` with `--no-ff` after its acceptance
  criteria pass.
- Do not push or publish without explicit approval.
- Every item updates its change record, [TRACEABILITY.md](TRACEABILITY.md) and, when a
  cherry-pick is involved, `UPSTREAM_BACKPORTS.md`.

Item kinds:

| Code | Kind |
|---|---|
| **BUG** | Bug fix |
| **ARCH** | Architectural or process improvement |
| **OPT** | Optional optimization |
| **INV** | Investigation |

## Progress

| Phase | State (updated 2026-12-14) |
|---|---|
| **Native v1.7.2 modernization (ADR-008 / F8.1)** | **Done (2026-12-14, L-045–L-051):** rebased onto turboderp `v1.7.2` (`896a4f12`) native ROCm backend with **0 C++/HIP diffs** and **9 hardened Python files** (`rocm_py` retired). Added Hy4-flash server dialect (`hy4.py`), ported per-job error containment, terminal/requeue banned-string checks, cache ownership guards, and `RowTable`/`mlock` `SIGINT` hardening. Validated on gfx1100: `gate_min.sh` tiers 1–4 PASS (7,411 pytest passed, WMMA golden 27/27, WMMA GEMM 56/56), all 4 local models (`Hy4-flash B3`, `Qwen3.8-27B`, `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`) functional + A/B within ±1.6% of official v1.7.2 and +5–17% decode / +451–1,511 MiB free VRAM over legacy `develop` (`b5536591`). `R-015` resolved. |
| F0 | **Done** (2026-10-20). Baseline recorded (`baseline.txt` in the log folder). `develop` and the topic branches pushed to `origin`; the dropped hwlog commits kept as tags `archive/feat-hwlog` and `archive/feat-hwlog-docs`. Portable gate `bench/gate_min.sh` (L-017): on `develop` it reproduces the 2026-10-17 per-module counts. |
| F1.1–F1.3 | **Done**, plus R-018 (`96838c94` + `Graph::disabled`), which F1.3 needed. Installed extension rebuilt from `develop` on 2026-10-20; QSA_TAIL **retired** (`a8c9493c`) after `qsa_select_check.py` passed with it off and on. |
| F1.4 | **Closed, not affected** (2026-10-20): on Triton 3.8 / gfx1100 the bare, div16 and div16 + `pointer_range_32` absorb compiles are all exact (R-014). The hint's LDS/spill reduction moved to F7.8. `6b3d0fe8` is not cherry-picked: it needs `f8807350` (turboderp's native ROCm backend). |
| F1.5 | **Done** (2026-10-20): 11 of the 13 commits picked (L-019), `0f685aa9` not applicable; three fork tests (50 cases). Second group (2026-10-27, L-025): the six clean Python-only candidates picked; `a70e8d9c`/`b30145cf`/`8b0a7b50` not applicable, `25402630` waits for F8.4 and `c8680a7b` for L-003. |
| F1.7 | **Done** (2026-10-27, L-025): turboderp v1.6.4 and v1.6.5 (`a3bfbfd0..cdc785db`, 58 commits) triaged; 11 fixes picked (3 with conflicts resolved, one ported to a sibling, one generated sibling regenerated), the rest classified in `UPSTREAM_BACKPORTS.md` "After v1.6.3". New performance candidates are F7.9. |
| F1.8 | **Done** (2026-11-06, L-030, L-031): turboderp v1.6.6 (`cdc785db..bd1f5191`, 57 commits; 26 of them PR 449, merged with `-s ours`, no content) triaged; 4 clean picks, the registry half of `394e4d8b`, the loop detector (F8.7); `9f888055` evaluated, not adopted (F7). The rest classified in `UPSTREAM_BACKPORTS.md` "After v1.6.5". Next triage from `bd1f5191`; `turboderp/dev` past it looked at the same day, `89c35cea` taken early (L-032). |
| F1.9 | **Done** (2026-11-27, L-039, L-040): turboderp v1.6.7 (`bd1f5191..8c593e4e`, 28 commits) and `dev` to `2d79ab55` triaged; the long-prompt tokenizer fix taken early from `dev` (it costs the served models their prefix cache in long conversations), `43263f24`, `0c325eff`. Three kernel candidates wait for a qwen4_exp or CPU-MoE model to validate on (`494edd29` fp32 routing, `63efe980` QSA fp32 scores, `35192fc8`+`045838d3` idle CPU-MoE workers): `UPSTREAM_BACKPORTS.md` "After v1.6.6". GPU round **done** (2026-11-27, the maintainer's go-ahead; TESTING "GPU round, 2026-11-27"): `4bd49462` ported to the RDNA sibling (L-040, the same overrun there), its test 2/2, merged; the rebuilt extension (`d945bb53…`) gate tiers 2-4 PASS, no speed difference on the served Qwen3.8-27B config, installed; L-038 live on Muse-Glimmer 8/8 and API 24/24. Next triage from `8c593e4e`. |
| F1.6 | **Closed, not applicable** (2026-10-20): the sibling GEMM/MGEMM grids never exceed one block per WGP. The MoE kernel's occupancy-sized grid (capped at 2 per WGP, `EXL3_ROCM_MOE_BPS=1` forces 1) is the remaining analogue on other parts. |
| F2 | **Done** |
| F3 | **Done**, including the live check (2026-10-21): DRY + image requests against a `-vision` server, and R-003's forcing case, leave it healthy. |
| F4 | **Done** (the `/props` patch status since 2026-10-21: `rocm_py.status()`, server field `rocm_patches`) |
| F5 | **Done** (2026-10-20, L-020): sampling failures contained per job; `rocm_tools/sampling_containment_check.py`. |
| F6 | **Done** (2026-10-20, branch `feat/f6-test-infra`; R-013 fixed 2026-10-21, `fix/rocm-expandable-segments-off`): R-017; WMMA golden verified bit-identical on gfx1100 and run by `gate_min` tier 2 (F6.2); DSv4 compressor state test without the HF module (F6.3); R-013 cause proven, a stock PyTorch expandable-segments bug; on 2026-10-21 a second failure (unbacked memory after an out-of-memory) decided it, and expandable segments are off on ROCm, +530 MB on the served config (F6.4); CI workflow for tier 1 and the static checks, first GitHub run green on 2026-10-21 (F6.5). |
| F7 | F7.4 and F7.5 **done** (2026-10-27, L-027): the CPU-kernel half of the CPU MoE series, Flash-Next prefill +29.7%, decode +8.7%, MTP +20.3%; pinning is the library default. F7.9: `d33d1869` **adopted** (L-026, Qwen3.8-27B decode +3.75%), `288d0434` + `afd64978` **tried, no gain** (UPSTREAM_BACKPORTS). v1.6.6 `9f888055` (BlockSparseMLP sync) **not adopted** (2026-11-06): only batches of 9-256 rows reach it, and it double-adds fused experts with `EXL3_MOE_FUSED_DET=0`. F7.9's QC staging and MTP hot vocabulary **evaluated, not ported** (2026-11-06): 244 MiB at the served 128k context on Qwen3.8-27B only (Flash-Next prefills through QSA), and a ~5% ceiling on Qwen3.8-27B only (UPSTREAM_BACKPORTS "Evaluated on 2026-11-06"). The rest of F7.4 (fused handoff `5aaf6579`, expert placement) **evaluated, not ported** (2026-11-06): both reach `-mcs` only, which loses to `-mcl 41` with MTP at the same VRAM (prefill -8%, MTP -4%), and the host-side handoff it removes is ~1% of a token (UPSTREAM_BACKPORTS "Evaluated on 2026-11-06, not ported (PLAN F7.4)"). Open: F7.1, F7.2, F7.3, F7.6, F7.7, F7.8. |
| F8 | F8.3 **closed, not reproduced** on ROCm 10 (2026-10-27); F8.6 done; F8.7 **partly done** (2026-10-27, L-029): the top-P convention and the top-K tail adopted, `3ef546ea` (YaRN) not needed by the served models, fair scheduling left out; the v1.6.6 loop detector **adopted** (2026-11-06, L-031). Open: F8.1, F8.2 (needs RDNA4 hardware), F8.4, F8.5. |
| Harmony | **Done** (2026-11-10, L-036): native OpenAI Harmony support (gpt-oss) in `exl3_server`: reasoning, final answer, function tool calls, multi-turn history, streaming, thinking budget. Plan of record, with diagnosis, test matrix and adversarial review: [../plans/harmony-integration.md](../plans/harmony-integration.md). |
| Muse-Glimmer | **Done** (2026-11-10, L-037): the Muse-Glimmer recipient format (`to=self` / `to=user` / ATEM tool calls) through the Harmony parser, and exact tracking of injected end-of-reasoning tokens (the L-036 review's L1). Plan: [../plans/glimmer-and-injection.md](../plans/glimmer-and-injection.md). |
| Review 2026-12-01 | **Done** (2026-12-01, L-041, L-042): a review of `develop` `5dc04e71` (WebUI, server, Python, HIP). Fixed: five WebUI defects (the MCP proxy as a page of the UI origin, hard links out of the tools root, a blocking `grep_search`, the stream's truncation marker, a test that missed resent reasoning) and R-020..R-027 plus two Python defects; R-028 accepted (upstream code, one compute stream here). Open by choice: no cap on jobs queued across requests. GPU smoke 11/11 (TESTING "Review fixes, 2026-12-01"). |
| Qwen4-35B-A3B | **Done** (2026-12-07, L-043): focused Phase 1 backport (`feat/row-table-and-ngram-dim`, `fix/rocm-fp32-routing`, `fix/turboderp-backports-v170`): `RowTable` + quantized `embed_tokens` + 128-D n-gram + `ngram_lock`, fp32 routing in `rocm/routing_rdna.hip` + `hgemm` fp32 prefill, Qwen4/Qwen4-MoE/VL archs + QSA `PASS=192` + FLA 3.8 + Qwen4 chat template (#669). Codex review `rocm-exl3-qwen4-rev` approved after six rounds; `gate_min` tiers 1–4 PASS on the final `develop`; Qwen4 MTP flat-norm hunk of `180bd976` (v1.7.1). Live 256K run: needle found, vision + tools ok; at the same settings decode ~8% faster than official v1.7.0 and ~1.3 GiB less VRAM free (open); v1.7.1 not triaged (decodes ~25% slower than v1.7.0 on this setup); optional Phase 2 perf commits deferred. |
| VRAM vs official (L-044) | **Done** (2026-12-09): the ~1.3 GiB gap of L-043 located (GDN history +950 MiB, `GatedResidual` `up_h`/`fn_h` +651 MiB) and cut to 156 MiB with MTP (`-rs16`) or 490 MiB (fp32) at unchanged decode (+8–9% over official). Open: `fn_h` (needs the norm weight in the decode kernel, `366463dc`), the re-advance rework (`3a8e2fb8`), Hy4-Flash (triage in the work-log folder `rocm_exl3-work-2026-12-09/`). |
| F9 | **Done** (2026-10-21 and 2026-10-27, L-024): personal and machine paths gone from tracked files except the justified upstream ones, `CLAUDE.local.md` for machine notes, a CI check (`rocm_tools/check_private_info.py`), the fork's commits rewritten to the GitHub noreply address. Licenses, README identity and clone URL, release notes done on 2026-10-27 ([RELEASE_NOTES.md](RELEASE_NOTES.md); README "License"). Prepared on 2026-11-27: this fork's commits rewritten without the machine paths early ones carried (HISTORY "Publication preparation"), DOC_AUDIT 25 closed, the GitHub repository holding `develop` (its default branch) and `main` only. Made public on 2026-11-29. |

## Order and dependencies

```
F0 baseline & safety ─┬─> F1 clean upstream fixes ──> F2 RoPE ──┐
                      ├─> F3 server robustness ───────────────────┼─> F6 test infra ─> F7 optimizations
                      └─> F4 import/build/observability ─> F5 ────┘                    F8 investigations (any time after F0)
                                                                                       F9 publication prep (after F1–F6)
```

---

## F0 Baseline and safety (ARCH) — prerequisite

- **Objective:** a reproducible starting point, and no lost work or desktop crashes during
  testing.
- **Problems:** R-016; the GPU-reset incident (TESTING); the unpushed `develop` (2 commits ahead
  of `origin/develop`).
- **Changes:**
  1. Record the baseline as in TESTING "Recording results": commit, extension sha256, versions,
     GPU.
  2. Decide whether to push `develop` and `docs/fork-consolidation`. This needs the
     maintainer's approval.
  3. Decide whether to keep `feat/hwlog` (reflog-only, `192e2a4c`) under a tag before the
     reflog expires (L-016).
  4. Create a **portable minimum gate**, `bench/gate_min.sh` or a parameterised
     `run_gates.sh`:
     - tiers 1–4 of TESTING;
     - repo and Python discovered, not hard-coded;
     - the arch taken from `rocminfo`;
     - model paths as arguments;
     - the Windows-simulation tests in their own process;
     - module list, exit codes and environment written to a log named by commit.

     Keep `run_gates.sh`'s `logdir` argument.
- **Files:** `bench/`, possibly `rocm_tools/`.
- **Acceptance:**
  - the gate runs on gfx1100 from a clean checkout without `/home/carousel` paths;
  - it reproduces the 2026-10-16 counts within known flakes;
  - it writes the log.
- **Risks:** GPU reset during the run. Run it from a console, with timeouts.

## F1 Clean upstream fixes (BUG)

- **Objective:** apply the upstream fixes that cherry-pick cleanly and fix confirmed defects.
- **Items, each on its own branch:**

  | # | Commits | Problem | Notes |
  |---|---|---|---|
  | F1.1 | `677a1bda` + `6584919d` | R-001, R-002 CPU MoE reload | Plus a regression test: reload the same config with fewer, more and no offloaded layers, first with a fake worker, then real cycles in a subprocess with a timeout; also change `-mct` between loads (R-015). Make `shutdown()`/`cpu_unload()` idempotent after a partial init. |
  | F1.2 | `b995f660` | R-004 DSv4 checkpoint size | A meta-tensor unit test like `repro_cpu.py`: positions below the window, between window and ring, past ring fill. Eviction under budget. |
  | F1.3 | `03d00429` + `74d48b7a` + `ef55f38b` | R-005, L-008 | Verbatim; no sibling (ADR-001). Port the design of the maintainer's private regression tests: long → short → long contexts, a poisoned tail, pooled/unpooled, q_len 1 and 3, graphs off/on. Run `qsa_select_check.py` with `EXL3_ROCM_QSA_TAIL=0` and with it on. **Retire** the QSA_TAIL patch in a separate commit once the C++ path passes both runs. |
  | F1.4 | `6b3d0fe8` (triage first) | R-014 MLA absorb | Compare the current DIV16 hint against `6b3d0fe8`'s divisibility + `pointer_range_32` on gfx1100 against an fp32 reference (upstream adds `test_mla_absorb_attrs.py`). Adopt upstream's version if it is exact on Triton 3.8 here. |
  | F1.5 | `634a54ef`, `f4cf98e7`, `29f43faf`, `2b5223fe`, `d7441d01`, `c926de98`, `3b1163dc`, `6a23fcd8`, `22fb7b72`, `0f685aa9`, `2e70f3e5`, `b0c700ce`, `09318079` | latent upstream fixes in files compiled as-is | Triage each against this tree (`UPSTREAM_BACKPORTS.md` "After v1.6.0"). Pick in small groups by subsystem (sampling, DSA, GDN, quantizer, loader, generator/cache) and run the matching tests. |
  | F1.6 | `cf15c604` | gfx1150 grid-barrier hang | Check whether `exl3_kernel_map_rdna.hip`'s occupancy-based grid sizing has the same exposure on gfx1100. Apply the `coop_autotune.cu` half verbatim and port the `exl3_gemm.cu` half to the sibling, only if applicable. |

- **Upstream dependencies:** the commits listed. The F1.5 tests may live in turboderp's new
  `tests/<subsystem>/` layout and need adapting.
- **Acceptance:**
  - every reproducer from the 2026-10-16 review (`repro_cpu.py`) passes;
  - new regression tests fail on the old code and pass on the new;
  - the F0 gate stays green;
  - Qwen3.8-27B and Qwen3.8-Flash-Next (`-mcl`, `-mtp`) serve a 10-turn session.
- **Risks:**
  - `74d48b7a` without `ef55f38b` regresses the DSA-on-MLA workspace.
  - Retiring QSA_TAIL before the C++ fix is validated reopens L-008 faults.

## F2 RoPE precision (BUG)

- **Problem:** R-008.
- **Changes:**
  - cherry-pick `e6871da4`;
  - resolve the test conflict by adapting `test_rope_long_positions_match_accurate_sincos` into
    the fork's flat `tests/`;
  - `util.cuh` and `dsv4_compress.cu` verbatim;
  - regenerate `rope_rdna.hip` by its recipe (upstream `rope.cu` + the `= {}` substitution + the
    lane-0 guard).
- **Acceptance:**
  - the upstream bound 2^-20 × attn_factor against fp64 sin/cos of the same fp32 angle, at
    positions 19 to 1,000,000;
  - GPTJ and NeoX, partial rotation and attn factor covered;
  - `repro_rope.py` max error ≤ 0.001 on fp16 unit vectors;
  - `test_rope` unchanged;
  - DSv4 compress test passes.
- **Risks:** small decode numerics shift. PPL check on one long-context model.

## F3 Server robustness (BUG, `rocm_tools/` only)

- **Problems:** R-003, R-009, R-010, R-011.
- **Changes:**
  1. **Decide R-009** (breaker followers penalized or not). Recommendation: align with the
     library and the text-generation-webui reference (never penalize breakers), and say so in the
     changelog.
  2. In the DRY step:
     - treat negative and out-of-vocabulary IDs as sequence breakers;
     - never let them be candidates;
     - bound candidates to `[0, dim)`.

     Do not drop the IDs and concatenate the text around them.
  3. Validate DRY and XTC parameters at request parse time (non-finite values, ranges, breaker
     list length) and return HTTP 400.
  4. `/health` reports a latched `generator.error` (HTTP 503).
  5. Cap `_breaker_cache` (LRU).
- **Acceptance:**
  - `[10,20,1e9,10,20]` with dim 128 produces no index error;
  - an image token breaks matches;
  - text penalties are unchanged, except the R-009 decision;
  - after an injected sampler failure, `/health` is unhealthy;
  - a DRY + image request against a real `-vision` model completes, and a later request works.
- **Tests:** a new `rocm_tools/exl3_server/test_dry.py` (plain script, like the others); extend
  `test_errors.py`.

## F4 Import, build and observability (ARCH + BUG)

- **Problems:** R-006, R-012; stale code comments (DOC_AUDIT §3).
- **Changes:**
  1. `exllamav3/ext.py`: on ROCm, raise before `load()` when the extension is missing or fails to
     import. The message names `rocm_tools/build_rocm10.sh` and `--no-build-isolation` and
     includes the import error. Log the edit in `UPSTREAM_PY_CHANGES.md`. CUDA JIT and a valid
     ROCm import must be unchanged (ADR-006).
  2. `rocm_py`, following ADR-015:
     - warn on every `!! FAILED`;
     - add a `fatal` flag per **C** patch;
     - add `EXL3_ROCM_STRICT=1`;
     - expose the status in `describe()` and in the server's `/props`.
  3. Fix the stale comments and messages:
     - `setup.py:150–155` and `graph_rdna.hip:2–3` (graphs on from 7.14);
     - `setup.py:165–168` (coop routing);
     - `rocm_py:617–619, 658, 766, 788` ("NaN", "unvalidated").
- **Acceptance:**
  - no compiler is invoked when the extension is absent or broken;
  - a simulated patch failure is visible and fatal only for C patches or under strict mode;
  - a valid import is unchanged.
- **Tests:** import tests in subprocesses (extension absent, ABI-mismatch simulated, patch failure
  simulated).

## F5 Per-job containment of sampling failures (ARCH)

- **Objective:** an exception in one job's sampling (outside `reap_failed_job`) must not latch
  `AsyncGenerator.error` for everyone.
- **Changes:**
  - a `SamplerJobError` (or validation-error class) routed through `Generator.reap_failed_job`
    in the normal **and** speculative paths;
  - preserve the alignment of jobs, logits and batch state when a job is dropped;
  - free pages and recurrent state.

  Native GPU errors stay fatal. `generator.py` is upstream-owned: prefer upstreaming, or log the
  edit.
- **Acceptance:**
  - an injected local sampler failure reaches its client;
  - concurrent jobs finish;
  - a later request works;
  - no page leak (cache stats).
- **Risks:** touching the generator core. Keep it on its own branch.

## F6 Test infrastructure (ARCH + INV)

- **Changes:**
  1. Fix `hipcc_probe.sh`'s LDS table (R-017).
  2. Run the WMMA golden gate on gfx1100. Check first whether the golden file is arch-specific.
  3. Add a DSv4 state test that does not need the uncommitted HF module.
  4. **Allocator experiment (R-013):**
     - repeat the long sequence with `EXL3_EXPANDABLE_SEGMENTS=0`;
     - if clean, minimise the sequence;
     - report upstream if it reproduces on stock torch.

     Do not change the default without a demonstrated cause.
  5. CI on GitHub Actions for:
     - tier 1 (server/WebUI);
     - static checks: `gen_det_siblings --check`, and that `ROCM_EXCLUDE` agrees with
       `hipcc_probe.sh`.

     There is no hosted AMD runner, so GPU tiers stay local.
- **Acceptance:** CI green on a PR; the allocator experiment recorded in R-013 either way.

## F7 Optional optimizations (OPT), after a corrected baseline

Each item needs:

- the A/B protocol of ADR-011: same models, flags and prompts; warmup; five alternated
  repetitions; prefill, decode, latency per token and memory measured;
- a median gain above 5% on the target, with no control regressing by more than 5%;
- numeric validation.

If an item fails these, record it as tried, with the numbers, and keep the baseline.

| # | Item | Notes |
|---|---|---|
| F7.1 | DRY on the GPU (library `SS_DRY`) | After F3. Map the semantics first: `dry_range` 0 = whole context vs the server's 0 = off; match cap 2048 vs 64; base < 1 disables. Penalty parity against the corrected CPU step. |
| F7.2 | **Closed 2026-10-27, not worth it (R-007): ceiling 1.3% of a decode token.** HIP stream memops for the CPU MoE handoff | Measure the ceiling first (rocprof time in flag kernels) and check `hipDeviceAttributeCanUseStreamWaitValue`. Port the **64-bit** flag protocol of `fefe485d`/`6681a7e5` to every consumer (Python layout, sibling, worker, watchdog) with a rebuild; keep the kernel fallback and `EXL3_MOE_MEMOPS=0`; test wrap at 2^32. |
| F7.3 | turboderp `dd39a01`, `656b3f7`, `9434365`/`3861ca0` | Left for evaluation in the v1.6.0 triage |
| F7.4 | **Kernel half done 2026-10-27 (L-027); the rest evaluated, not ported, 2026-11-06 (`-mcs` only, see UPSTREAM_BACKPORTS).** turboderp CPU MoE series after v1.6.1 (`5aaf6579`, `21cfd60f`, `f50a86df`, `e4a928f9`, `82cebdf1`, `752ad63f`, `72534307`, `345eca1c`, `f35b51cc`, `2e375998`/`cc2ebee1`/`145b2cac`/`77ddae2b`/`c1214ed5`) | Several touch `cpu/moe_handoff.cu`, which is replaced here, so the sibling needs work. Benchmark on the i9-9980XE. |
| F7.5 | **Done 2026-10-27 (L-027): applied; the server override stays as an explicit statement.** `b28e19da` (pinning on by default on Linux) | Then decide whether the server override (L-010) is still needed |
| F7.6 | `0f8cf2c3` (K=2 dense quantizer in 64 KB) | Quantization speed only; dense specialisations are disabled in `quantize_rdna.hip` |
| F7.8 | `_mla_absorb_kernel` pointer hint on Triton ≥ 3.8 | R-014 triage: the unhinted compile (what runs on Triton 3.8, C-028 inert) uses 64 KB LDS and 204–321 spills at GLM-5.3 shapes; div16 gives 32 KB and 41–81, same error. Extend C-028 to all Triton versions if an MLA A/B (GLM-5.3, Mistral-Small-4) shows a gain. |
| F7.9 | turboderp v1.6.4–v1.6.5 performance and drafting work | Triage 2026-10-27 (`UPSTREAM_BACKPORTS.md` "After v1.6.3", features and performance). The likeliest gains on the served models: `5705f07b` (Qwen MTP hot vocabulary), `ab3e7b91`/`56ffdaea` (quantized-cache prefill staging, with `-cq`), `d33d1869` (GDN b/a GEMV), `d4117b7b` (AVX512-BW CPU MoE kernels). |
| F7.7 | Leads inherited from layer A | Not re-measured on gfx1100: DS4 `dsv4_attn.cpp` launch count; QC-pool spills in the DSA kernels; K2 decode VALU; hc_apply fold into GatedResidual; GDN launch fusion; fla `recompute_w_u_fwd_kernel` spills; `_mla_decode_split_kernel` scratch. See RDNA_NOTES. |

## F8 Investigations (INV), may run in parallel once F0 is done

| # | Question | Output |
|---|---|---|
| F8.1 | **ADR-008:** keep CarouselAether's layer, or move to turboderp's native ROCm backend? | A file-by-file diff of `exllamav3_ext/rocm/`; the C-records upstream covers; gfx1100 A/B on 3 models; a recommendation |
| F8.2 | `upstream/rdna4` `b5151ad0` (gfx12 WMMA) | Merge or not; needs RDNA4 hardware to validate |
| F8.3 | Native teardown SIGSEGV | **Closed 2026-10-27, not reproduced**: twelve normal exits on ROCm 10 / HIP 7.15 returned 0 (KNOWN_ISSUES). Reopen if it shows up on another runtime |
| F8.4 | NaN in the MTP drafter (L-004) | Use `EXL3_NAN_CHECK` (turboderp `25402630`, backport candidate) to catch the first occurrence |
| F8.5 | The ROCm 10 graph-replay faults (L-002) | Only if graphs are ever wanted again |
| F8.6 | `cc29deed` vs the server's `image_token_id` fallback (`c080e6e9`) | **Done** 2026-10-21: `cc29deed` applied; the fallback is redundant on `develop` but kept (UPSTREAM_BACKPORTS) |
| F8.7 | **Partly done 2026-10-27 (L-029).** Behaviour-changing upstream sampling commits (`7b3e6898` top-P convention, `8048567a` top-K tail, `3ef546ea` YaRN scale), and since v1.6.4 the fair prefill/decode scheduling (`b0d0d368`, `2ece09d1`) | Adopt or not; this changes outputs or the latency of concurrent requests |

## F9 Publication preparation (ARCH), no publishing

- **Licenses:**
  - turboderp MIT (LICENSE);
  - the vendored `rocm_wmma_gemm` (MIT; `vendor/rocm_wmma_gemm/LICENSE` is present; mention it in
    the README);
  - the llama.cpp WebUI (MIT; built from a pinned revision, not vendored);
  - attribution to CarouselAether.
- **Remove personal and machine paths** (the maintainer's home and data-disk paths, `/home/carousel`) from the
  docs, script defaults and `bench/regress_ref/ref.json`. Also mark gfx1151 references as such.
- **README:**
  - this fork's identity, and the clone URL of the public repository;
  - the platform matrix;
  - performance numbers labelled by machine.
- **Repository hygiene:**
  - decide what to do with `CLAUDE.md` in a public repository (decided 2026-11-27: kept as the
    contributor guide; machine notes stay in the ignored `CLAUDE.local.md`);
  - remove the WebUI's local paths;
  - write release notes from the change records.
- **Acceptance:** a grep for personal paths and e-mail addresses in tracked files comes back clean
  or with justified entries; licenses are complete.
