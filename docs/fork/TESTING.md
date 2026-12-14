# Testing and validation

This page is about what to run, what each test proves, what is known to fail, and how to record
results. Per-kernel verification tools are listed in RDNA_NOTES "Verification tools". Their
portability is covered in [TOOLS.md](TOOLS.md).

## GPU-hang risk: read first

On this machine the GPU also drives the desktop. A faulting HIP kernel can cause:

- a GPU page fault;
- then an MES hang;
- then an amdgpu **MODE1 reset**, which kills the graphical session.

This happened on **2026-10-16** during a pytest run plus `repro_rope.py`. The test that caused
it was not isolated. After the reset, `gpu_busy_percent` stayed at 100% with no owning process
until reboot.

Precautions:

- **Close work before running kernel tests or reproducers.**
- Run long suites from a text console or over SSH when possible.
- Put a `timeout` on every GPU command.
- Run reproducers of hangs and faults in a **subprocess with a timeout**.
- Never run `rocm_tools/stream_wedge_check.hip`: it hangs ROCm 7.2.4 by design.
- Never run PMC counter collection on MoE kernels: it deadlocks them (C-033).
- Profilers need a trivial canary capture first.
- After a reset, check `journalctl -k` for `GPU reset begin` / `MES failed`. Reboot if the GPU
  stays 100% busy.

## Test tiers

| Tier | Needs | Command | Proves |
|---|---|---|---|
| 1. Server and WebUI | Python env; Node ≥ 22; no GPU, no model | `python rocm_tools/exl3_server/test_{tool_calls,reasoning,messages,errors}.py`; `node --test rocm_tools/exl3_webui/tests/server.test.mjs rocm_tools/exl3_webui/tests/tools.test.mjs`; `EXL3_TEST_CHROMIUM=/usr/bin/google-chrome-stable node rocm_tools/exl3_webui/tests/browser.mjs` | Request/response contracts, parsers, proxy rules |
| 2. Build & static checks | ROCm SDK / `/opt/rocm` | `bench/gate_min.sh --tiers 2` (`extension_sources` 190-TU parity vs `896a4f12`, no `rocm_py`, 81 architectures, `check_private_info.py`, `wmma_gate --design-check` and bit-exact `--golden`) | Native ROCm build inputs match upstream tag; no private paths; WMMA helpers are bit-exact against golden |
| 3. Kernel and library pytest | GPU, built extension | `bench/gate_min.sh --tiers 3` (1 module per process, `-m "not model"` across flat `tests/test_*.py` + upstream single-GPU subdirs) | Fork contracts and upstream kernel/module numerics against references |
| 4. Scripted reference checks | GPU | `bench/gate_min.sh --tiers 4` (`rocm_tools/wmma_gemm_check.py --quick`; `test_reconstruct_had.py` and `test_dsa_kernels.py` are now pytest modules under `tests/kernels/` in tier 3) | WMMA GEMM vs hipBLAS and fp64 reference |
| 5. Bitwise and agreement gates | GPU, a model, references saved on the old build | `rocm_tools/decode_bitwise.py --save ref.pt` / `--compare ref.pt`; `mgemv_bitwise.py`; `decode_agree.py` | Same-arithmetic refactors bit-identical; reorderings agree |
| 6. Model-level checks | GPU, models | `rocm_tools/qsa_select_check.py`, `cpu_moe_half_check.py`, `nan_trace.py`, `chat_probe.py` (human-judged), `eval/ppl.py` | End-to-end correctness on real weights |
| 7. Performance | GPU, models, quiet machine | `bench/run_bench.py`, `rocm_tools/bench_model.py`, `bench_mtp.py` | Throughput; see ADR-011 |

## Running the pytest suite on one GPU

On the native v1.7.2 candidate, `bench/gate_min.sh --tiers 3` runs directly against the repository
(no scratch copy or `cuda:[1-9]` rewrite needed; `tests/generator/test_pipeline_ordering.py` uses
`cuda:1`/`cuda:2` intentionally for CPU multi-device stage-planning tests). One pytest process runs
per module with `-m "not model"` and `MOD_TIMEOUT=1800`:

1. Flat fork tests (`tests/test_*.py`, 34 modules): mandatory positive collection (`rc=5` fails).
2. Upstream single-GPU subdirs (`tests/{cache,generator,tokenizer,loader,model_setup,moe_cpu,graph,kernels,modules}`):
   `tests/e2e` and `tests/parity` require model weights, `tests/tp` requires multiple GPUs,
   `tests/conversion` is untested on RDNA, and `tests/mla_query_lifetime_cpu` has a stale upstream
   stub missing `self.sinks`.
3. `tests/moe_cpu/test_pinned_arena_windows.py` simulates Windows by patching `os.name` and stays
   isolated in its own process.
4. On a 20 GB card, `tests/kernels/recurrent/test_gated_delta_rule.py` at 2047/2049 tokens with
   `history=True` runs out of memory inside `torch.testing.assert_close`, not in the kernel, so
   those 4 cases are deselected in `bench/gate_min.sh` (`DESELECT`). Other deselected upstream
   cases (missing `@pytest.mark.model`, stale stubs in `test_disk_cache` /
   `test_swap_sweep_inference_mode` / `test_dflash2`, exact fp16 k=16 tie covered by
   `test_dflash2_topk_ties_.py`, and the 1-ulp rank-64 tie-flip on row 77 of
   `test_mla_dsa_full_shared_and_export_sub_chunk`) are documented inline in `bench/gate_min.sh`.
5. Record the module list, every exit code, `journalctl -k`, and the environment (`env.txt`).

The installed package is **non-editable** (site-packages). Before testing changes, rebuild, or
use `build_rocm10.sh -e`. Check which `exllamav3` and `exllamav3_ext` are imported:

```sh
python -c 'import exllamav3, exllamav3_ext; print(exllamav3.__file__, exllamav3_ext.__file__)'
```

## Known failures and flakes

| Test | Behaviour | Status |
|---|---|---|
| `test_dflash2.py::test_topk_cuda_matches_torch` | about one run in two, alone too (2026-10-27) | **cause proven**: its seeded fp16 inputs hold an exact tie at the k-th score (row (1, 4), k = 16, columns 1941 and 2022), which the kernel may resolve either way; the test compares index sets. `gate_min` deselects it and runs `tests/test_dflash2_topk_ties_.py` (same cases, ties allowed either way) |
| `test_mla_dsa.py::test_dsa_selection[300]` | flaky | known (RDNA_NOTES) |
| `test_triton_paged_overflow.py` (two cases) | `empty_cache()` → `hipErrorInvalidValue` / `HIPCachingAllocator` assert after a long sequence; pass in a fresh process in both allocator modes | **R-013**, fixed 2026-10-21: PyTorch expandable-segments bug (`.item()` then `empty_cache()`); expandable segments are now off on ROCm |
| `test_mla_dsa.py::test_dsa_cached_quant_decode[4]`, `[8]`, `test_dsa_cached_quant_prefill[4]` | relative error just above the tolerance (2.6–4.5e-2 against 2.5e-2 at 4 bits, 6.6e-3 against 6e-3 at 8), about one module run in five | known (2026-10-27): same rate on `develop` and on the 2026-10-27 integration; split-K non-determinism against a fixed tolerance |
| `test_ext_norm_.py::test_rms_norm_rows_times_dim_beyond_int32` | fails whenever a 4096-wide case runs first in the same process (`hipErrorInvalidValue` in its final `empty_cache()`), passes alone | R-013, fixed 2026-10-21 (expandable segments off on ROCm); 3/3 passed with them off before the fix |
| `rocm_tools/exl3_server/test_dry.py::test_dry_ranges` | fails when it runs after `test_chat_output.py` in one process (it reads `state.args` fields that module leaves out); passes alone | known (2026-12-01), same on `develop` before the review fixes; a test-isolation defect, not a server bug |
| `TypeError: incompatible function arguments` | upstream test staleness, not a port bug | known (RDNA_NOTES) |
| Native teardown SIGSEGV after a model load | process exits after its work is done; tools use `os._exit` | known, harmless, not validated as clean unload |

## Last recorded results

From the 2026-10-16 review on `906a7929`. Logs are outside the repo, listed in
[../history/reviews.md](../history/reviews.md).

| Run | Result |
|---|---|
| Server | 44 passed (tool calls 17, reasoning 8, messages 13, errors 6) |
| WebUI | 25 passed |
| Suite part 1 | 679 passed, 4 failed, 26 skipped (log line counts); stopped by `INTERNALERROR` |
| Suite part 2 | 339 passed, 2 failed (allocator cleanup), 3 skipped |
| Windows arena tests, `-q` | 8 passed, 21 skipped (simulation, not real Windows) |
| GDN 2047/2049, chunked comparison | 2 passed |
| MLA with updated FakeSTC | passed |
| Paged overflow, isolated, both allocator modes | 3 passed each |
| CPU MoE 1.5–4 bpw | 12 comparisons passed, row error 1.49–1.81% (limit 4%) |
| Qwen3.8-27B 3 bpw, chat template, 2 concurrent jobs | completed, max 4-gram repetition 0.01 |

These runs did **not** include:

- a rebuild of the extension;
- `wmma_gate` or `mgemv_check`;
- `test_reconstruct_had.py` or `test_dsa_kernels.py`;
- other GPUs or tensor parallelism;
- conversion;
- PPL or performance.

The layer A baseline on gfx1151 was 879 passed / 11 skipped at `97063b3`, later 985 passed / 30
skipped at v1.5.3 (RDNA_NOTES). That baseline is not comparable: different machine, different
exclusions.

## Results of 2026-10-17 (integration of PLAN F1–F4)

Build: `integration/2026-10-17` (`develop` plus the five fix branches), compiled in isolation
into `build/iso-integ`. The baseline is the installed extension (built 2026-10-12 from
`0b46612a`). Logs are in the work-log folder (`rocm_exl3-work-2026-10-17/`, outside the repo).

**New tests:**

- 76 cases in 6 files, all passing:
  - `test_bc_sparse_selection_bounds_.py`
  - `test_dsa_topk_live_prefix_.py`
  - `test_rope_long_positions_.py`
  - `test_cpu_moe_reload_state_.py`
  - `test_dsv4_checkpoint_size_.py`
  - `test_rocm_import_guards_.py`
- Plus `rocm_tools/exl3_server/test_dry.py` (10 cases).
- Each was also run against the old code. Every file fails there in the cases it targets; a few
  cases pass on both builds because they pin behaviour that did not change.

**Per-module suite:** one module per process, 1800 s timeout each (`run_suite.sh` in the log
folder).

- Every module passed except the items below. This covers:
  - `test_mla.py` (54) and `test_mla_dsa.py` (12);
  - `test_sampler.py` (157), `test_kv_quant.py` (81), `test_rope*`;
  - the CPU MoE tests;
  - the `test_reconstruct_had.py` and `test_dsa_kernels.py` scripts (ALL PASS).
- Items that did not pass:
  - `test_ext_norm_.py`: 1 failure (R-013). Identical on the baseline; passes alone.
  - `test_dflash2.py::test_topk_cuda_matches_torch`: flaky on both builds (4/8 module runs on the
    baseline, 1/8 on the new build).
  - `test_gated_delta_rule.py`: the 2047/2049 `True` cases fail by out-of-memory in
    `assert_close`, on both builds. One run hung, which is recorded in R-013 and did not
    reproduce.
- Modules that collect nothing are main() scripts, need models, or skip themselves.

**Server and WebUI:**

- server 17 + 8 + 13 + 6 + 10 tests;
- WebUI node suite 25.

**Model level:**

- `qsa_select_check.py`, Qwen3.8-Flash-Next `-mcl 40`, `EXL3_ROCM_QSA_TAIL=0`: PASS, 3468 sparse
  steps, with no GPU kernel errors.
- `decode_agree.py`, Qwen3.8-27B, 3 prompts × 128 tokens:
  - Baseline vs baseline is bit-identical.
  - The new build vs a variant without the `Graph::disabled` change is bit-identical.
  - The new build vs the baseline differs, from the RoPE change: prompt 1 diverges at a near-tie
    (top-2 gap 0.016), and on the 3K prompt the top-10 logit difference reaches 11.8 with
    identical tokens.
- Perplexity on 34 local 8192-token rows (`eval/eval_texts`; `datasets` is not installed, so
  `wikitext` was not used): 5.406462 → 5.406321.

**Speed, Qwen3.8-27B:** `bench_model.py`, 3 alternated rounds × 4 repeats, cache 16K, medians.

| | pp512 | pp2048 | pp8192 | decode |
|---|---|---|---|---|
| baseline | 458.4 | 1115.4 | 1288.4 | 42.9 |
| new | 458.3 | 1115.9 | 1290.6 | 42.9 |
| new without `Graph::disabled` | 458.5 | 1115.5 | 1289.0 | 42.9 |

All differences are within ±0.2%.

**Speed, Qwen3.8-Flash-Next 3.05 bpw:** `bench/run_bench.py --extra -mcl 40`,
`EXL3_MOE_CPU_PIN=1`, 2 alternated rounds × 3 runs.

| | pp512 | pp2048 | tg128 |
|---|---|---|---|
| baseline | 252.8 / 246.4 | 649.4 / 651.4 | 30.10 / 30.18 |
| new | 255.4 / 259.2 | 654.4 / 654.2 | 30.00 / 30.01 |

- pp2048: +0.6%.
- tg128: −0.4%, consistent across both rounds and within the 5% bar. Recorded as an observation:
  the `Graph::disabled` path runs MoE BC sites with `graph == nullptr`.
- pp512 spreads are 8–17% on both builds, which is not a comparison.

## Results of 2026-10-20 (installed rebuild, QSA_TAIL retired, portable gate)

The installed extension was rebuilt from `develop` `a858f1dd` (sha256 `ba4be63f…`, identical
when rebuilt again at `dc7776c9`). Logs are in the work-log folder (`rocm_exl3-work-2026-10-17/`).

- `qsa_select_check.py`, Qwen3.8-Flash-Next `-mcl 40`: PASS with `EXL3_ROCM_QSA_TAIL=0` and with it
  on, 3468 sparse steps each. The patch was then retired (L-008).
- `bench/gate_min.sh --browser` on `develop` `dc7776c9` (installed package, QSA_TAIL removed):
  - tier 1: server 10 + 6 + 13 + 8 + 17, WebUI node 25;
  - tier 2: `hipcc_probe.sh --all` 134/134 for gfx1100, `gen_det_siblings --check` ok;
  - tier 3: every module matches the 2026-10-17 per-module counts. `test_ext_norm_.py` failed its
    known R-013 case and passed it alone; `test_dflash2.py` passed;
  - tier 4: both scripts ALL PASS.
- `browser.mjs` failed its API-key step on every Brave run and 1 in 4 Chromium runs (a race in the
  test, L-018). With the fix, 6/6 Brave runs pass, and `gate_min.sh --tiers 1 --browser` passes
  on `develop` `018b8161`. Brave is the only Chromium browser installed here; the gate uses
  Playwright's own Chromium (`~/.cache/ms-playwright/chromium-*`) instead.
- R-014 triage (`_mla_absorb_kernel`, Triton 3.8.0): bare, div16 and div16 + `pointer_range_32`
  compiles all within 1.2e-4 of fp32 at GLM-5.3 shapes and 6.1e-5 at Mistral-Small-4 shapes, no
  non-finite value in 20 launches each.

## Results of 2026-10-20/21 (PLAN F1.5, F5, F6)

Logs in the work-log folder (`rocm_exl3-work-2026-10-17/`).

- **Isolated build of `fix/turboderp-backports-f15`** (`build/iso-f15`): the three new test files,
  50 cases, pass (`f15_newtests_iso.log`). The old kernels: see L-019 (the K = 5.5 frac round
  trip hung the GPU, GFX 100% / memory 1%, cleared by killing the process, no reset).
- **Integration** `integration/2026-10-20` (`develop` + F1.5 + F5), isolated build
  `build/iso-integ`, `gate_min.sh` (`gate_min_integ_2026-10-20/`): tiers 2–4 match the
  2026-10-20 counts except `test_gated_delta_rule.py`, where the two OOM cases ran because
  `TMPDIR` pointed inside the worktree (pytest took the worktree as rootdir and the
  `--deselect` ids missed); tier 1's WebUI tests failed for the same reason and for the missing
  `.cache/ui`. Fixed in the gate (`050528ac`), reproduced and checked.
- **Coherence**, Qwen3.8-27B, chat-formatted prompt, `DefaultSampler` (seed 1234) and argmax, 160
  tokens: installed `develop` build and the integration build give identical, coherent text
  (`chat_smoke_*.log`). `gen_smoke.py`'s raw completion prompt makes this chat model repeat `A:`
  on both builds; it is not a useful smoke prompt for it.
- **F5**: `sampling_containment_check.py` on Qwen3.8-27B, 6 of 6 (`f5_containment_new*.log`);
  5 of 6 fail on the old code (`f5_containment_old.log`).
- **WMMA gate on gfx1100**: 27/27 math, bit-identical to the gfx1151 golden
  (`wmma_gate_gfx1100_vs_gfx1151golden.log`).
- **R-013**: `r013_2026-10-20/` (logs and reproducers).
- **`develop` `1735bb50`, installed rebuild** (sha256 `ec74a119…`; before: `ba4be63f…`),
  `gate_min.sh --browser -m Qwen3.8-27B` (`gate_min_develop_1735bb50/`): **PASS**.
  - Tier 1: server 10 + 6 + 13 + 8 + 17, WebUI 25, browser 16 checks.
  - Tier 2: `hipcc_probe` 134/134, `gen_det_siblings` ok, WMMA gate 27/27.
  - Tier 3: every module as on 2026-10-20, plus `test_dsv4_compressor_state_` 13,
    `test_ext_latent_fixes_v163_` 21, `test_recurrent_checkpoint_budget_` 4,
    `test_recurrent_state_allocation_` 25 and `test_sampling_error_class_` 14. The only failure is
    `test_ext_norm_`'s R-013 case, which passes alone.
  - Tier 4: both scripts ALL PASS; smoke rc 0.
- **Live DRY + image (PLAN F3)**, 2026-10-21, `develop` installed build, Qwen3.8-27B with
  `-cs 16384 -vision` (`f3_dry_vision_client.py`, `f3_dry_vision_*.log`): an image of a red circle
  and a blue square with `dry_multiplier 0.8, dry_base 1.75, dry_allowed_length 2,
  dry_penalty_last_n -1`, non-streamed and streamed, both name both shapes and colours; R-003's
  forcing request (`continue_final_message` ending in `<|vision_start|>`) returns 200; `/health`
  stays ok and a follow-up request answers.

## Gates that exist but cannot run here unmodified

- `bench/run_gates.sh` sources `/home/carousel/Desktop/exlproject/benv.sh`. Its WMMA gate step
  builds with `GPU_ARCH=gfx1151` and CarouselAether's `.venv10` SDK path.
- `bench/regress.sh`, `run_ppl.sh` and `run_counters.sh` need `exlproject/`, which provides:
  - `thermal_guard.py`;
  - a 112 GB systemd scope;
  - CPU-boost sysfs control;
  - references.

The portable minimum gate is `bench/gate_min.sh` (PLAN F0.4, L-017). It covers tiers 1–4 as
described in "Running the pytest suite on one GPU": repo, Python and arch discovered, one pytest
module per process with a timeout, known flakes accepted only if they pass alone, and
`env.txt`/`summary.txt` written to `build/gate/<commit>` (or `-o DIR`). `--tiers 13` selects
tiers, `--browser` adds `browser.mjs`, `-m DIR` adds a `gen_smoke.py` run per model, and
`PYTHONPATH=build/iso-X` gates an isolated build (put the tree first as well,
`PYTHONPATH=$PWD:$PWD/build/iso-X`, when its Python differs from the installed package). Tier 2
also builds and runs the WMMA gate against `rocm_tools/wmma_gate.golden` (F6.2). Keep `TMPDIR`
outside any git checkout: the WebUI `grep_search` test lists files with `git ls-files
--exclude-standard`, so a temp dir inside an ignored path such as `build/` finds nothing.

## Results of 2026-10-27 (PLAN F1.5 second group, F1.7: v1.6.4–v1.6.5)

Build: `integration/2026-10-27` (`62848102`, `develop` plus `fix/turboderp-backports-f15b` and
`fix/turboderp-backports-v165`), compiled in isolation (sha256 `899be34a…`, 16 min at
`MAX_JOBS=16`). Logs in the work-log folder (`rocm_exl3-work-2026-10-27/`). L-025.

| Run | Result |
|---|---|
| `gate_min`, tiers 1–4, `PYTHONPATH=<tree>:<tree>/build/iso-1027` | **PASS**: server 66, WebUI node 25, browser 16 checks; tier 3 clean; tier 4 ALL PASS |
| Tier 2 | `hipcc_probe` 134/134, `gen_det_siblings --check` ok, WMMA 27/27 |
| New fork tests | 17 cases pass; 9 of them fail on the code before the picks |
| `test_mla_dsa.py`, 10 module runs per build | integration 10/10 clean; `develop` 2/10 with a cached-quant tolerance failure (new row under "Known failures") |
| Qwen3.8-27B, MTP `-ndt 2`, chat template | coherent; argmax text identical to 2026-10-21; ten turns identical to the baseline |

A first gate run set only `PYTHONPATH=<tree>/build/iso-1027`: the extension was new but the
package came from site-packages (`env.txt` shows it), so tests that only `sys.path.append` the
tree ran the old Python. That run is not counted; the note in "Portable gate" above applies
whenever the tree's Python differs from the installed one. It also lacked the WebUI's built
`.cache/ui` (gitignored), which a fresh worktree does not have: link it from the main checkout
for `--browser`.

## Results of 2026-10-27, second round (PLAN F7.4, F7.5, F7.9, R-015, F8.3)

Build: `integration/2026-10-27b` (`develop` plus `perf/gdn-ba-gemv-rows`, `perf/cpu-moe-paired-avx`,
`fix/cpu-moe-host-affinity-restore` and `fix/gate-dflash2-topk-ties`), extension built in isolation
(sha256 `bbe1dc3a…`; the same C++ as `perf-int/B`). The installed extension is `develop` `04eeb588`
(sha256 `73c1aa54…`), rebuilt the same day. Logs and bench scripts in `rocm_exl3-work-2026-10-27/`.

| Run | Result |
|---|---|
| `gate_min`, tiers 1–4, tree first on `PYTHONPATH` | every module green except `test_dflash2.py::test_topk_cuda_matches_torch` (a boundary tie in its inputs, see "Known failures"); with that case deselected and `test_dflash2_topk_ties_.py` in its place, PASS |
| Tier 2 | `hipcc_probe` 134/134, `gen_det_siblings --check` ok, WMMA 27/27 |
| New tests | `test_gdn_ba_gemv_rows_.py` 30, `test_moe_cpu_core_order_.py` 2, 4 new cases in `test_moe_cpu_host_affinity_.py`, `test_dflash2_topk_ties_.py` 2 |
| CPU MoE | tier test: `bw` bit-identical to `avx2` on 352 cases; `cpu_moe_half_check.py` PASS (1.49–1.81%) |
| A/B (ADR-011, five alternated runs per arm) | Qwen3.8-27B: `d33d1869` decode +3.75%, MTP +1.6–3.7%; batched readback −0.05% to −0.5% (not adopted). Flash-Next `-mcl 41`: CPU MoE series prefill +29.7%, decode +8.7%, MTP +20.3% |
| Chat smoke, Flash-Next `-mcl 41 -mtp` | coherent; ten turns word-for-word the baseline's |
| Teardown (F8.3) | twelve normal exits, rc 0 |

`test_batch_readback_equivalence_.py` (on `perf/batched-readback` only): eight cases equal to the
serial loop, including seeded streams cut by rejections.

Sampling conventions (L-029), isolated build of `integration/2026-10-27c`: `gate_min` tier 3 for
`test_sampler.py` (157), `test_fused_sampler_.py` (247 passed, 30 empty-input cases skipped),
`test_ext_sampling_edges_.py` and `test_ext_latent_fixes_v163_.py`: PASS. Run outside the gate's scratch
copy, `test_sampler.py` fails 149 cases on any build: it hardcodes `cuda:1` / `cuda:2`.

R-007 ceiling: `r007_flagbench.hip` (work-log folder), 5.25 µs per flag write + satisfied wait, 10.8–11.2 µs
for the four flag kernels after a layer. `rocprofv3 --kernel-trace` passed its canary but died with SIGSEGV
in LLVM's `DenseMap` before a CPU-offload model loaded; no device wedge followed.

## Results of 2026-11-06 (PLAN F1.8: v1.6.6; L-030, L-031)

Tree: `integration/2026-11-06` (`develop` plus `fix/turboderp-backports-v166`,
`fix/turboderp-loop-detect`, `fix/cpu-moe-split-registry-order`, `fix/server-test-shared-state` and
the docs branch), first on `PYTHONPATH`. Every change is Python, so the installed extension
(`develop` `dc189f0d`, sha256 `8f10ad69…`) was used and no build was made. Tier 2 (hipcc probe,
WMMA), tier 4 (`test_reconstruct_had.py`, `test_dsa_kernels.py`) and tier 3's kernel modules were
not rerun: no compiled source or kernel-facing Python changed, and on this desktop GPU a faulting
kernel can reset the session.

| Run | Result |
|---|---|
| `gate_min --tiers 1` | **PASS**: server 66, WebUI node 23 |
| `pytest rocm_tools/exl3_server/` in one process | 66 passed. Before `fix/server-test-shared-state`, `test_dry.py::test_dry_ranges` failed on `develop` too: `test_props.py` replaced the server's stub `state.args` at import, after `test_dry.py` had installed its own (`AttributeError: ... 'penalty_range'`). Per-module runs, as in `gate_min`, never showed it |
| `gate_min --tiers 3`, the modules for the touched areas | **PASS**: `test_split_registry_order_` 3, `test_cpu_moe_reload_state_` 3, `test_job_cache_edge_` 10, `test_job_params` 3, `test_generator_checkpoint_intervals` 6, `test_moe_cpu_split_defer_guard_` 3, `test_moe_cpu_tiers_` 1, `test_moe_cpu_pool_` 1, `test_moe_cpu_core_order_` 2, `test_moe_cpu_host_affinity_` 23, `test_sampler` 157, `test_fused_sampler_` 247 (30 skipped) |
| `tests/generator/test_loop_detect.py` (upstream) | 8 passed |
| Loop detector live, Qwen3.8-27B, `-cs 8192` | greedy raw-completion loop: `loop_detected` at 1030 new tokens with the detector on, the 2000-token cap with it off. Chat prompts with it on (a 60-line numbered list, a 480-token story, a request to repeat a sentence forever that the model answered once): ended on their stop token |

`89c35cea` (L-032), from `turboderp/dev`, on `fix/turboderp-paged-split-pick`: the new
`tests/test_paged_prefill_split_pick_.py` 2 passed (2 failed before the fix, on the key assertion),
`test_triton_paged_hdpad.py` + `test_triton_paged_overflow.py` 61 passed, and Qwen3.8-27B `-cs 16384
-cq 6` prefilled 12288 tokens in 1024-token chunks with every chunk launched, before and after.

`9f888055` was not timed: the dispatch in `BlockSparseMLP.forward` sends batches of up to `MAX_BSZN`
(8) rows to `run_bszN`, so the path it changes is not reached by single-user decode or the MTP
verify (C-007); see UPSTREAM_BACKPORTS "After v1.6.5".

## VRAM and cache-quality measurements of 2026-11-06 (L-033, L-034)

On `develop` with the installed extension (no build). Scripts and logs: maintainer notes,
`rocm_exl3-work-2026-11-06/{vram,cq,f74}`.

| Run | Result |
|---|---|
| VRAM census, served flags, 100k-token prompt (`census.py`) | Qwen3.8-27B: vision 0.25 GiB, weights with MTP head ~10.3 GiB, `-cq 6` cache at 128k 3.37 GiB, prefill transient peak 0.71 GiB (2 x 250 MiB of paged K/V staging). Qwen3.8-Flash-Next `-mcl 41`: vision 0.375 GiB, weights ~13.5 GiB, cache 1.79 GiB, transient 0.30 GiB (no paged staging: QSA). Both: 1.25-1.31 GiB reserved but unallocated after the load |
| Server, free after warmup / request peak (`server_vram.sh`, 69k tokens) | 27B: 1894 MiB / 19.19 GiB before L-033, 2768 / 18.59 with it, 3044 / 18.50 with L-034, 5280 / 16.05 with L-033 and `-ambs 1`. Flash-Next: 2465 / 18.28, 3205 / 17.55, 3551 / 17.46 |
| `-ambs 1` concurrency, 27B | three simultaneous requests, all HTTP 200, served one after the other (3.6, 6.4, 8.5 s) |
| Flash-Next `-mcl 41/40/39`, 3 alternated runs | 15.32 / 16.20 / 17.07 GiB after load; prefill 3356 / 3406 / 3441, decode 29.73 / 30.03 / 30.32, MTP 42.9 / 42.4 / 43.6 t/s: ~1% per layer for ~0.88 GiB |
| Quantized cache vs fp16 cache, 27B (`cq_quality.py`, 8 windows ending at 58-64k tokens of `pride_prejudice_mod.txt`, 32 greedy tokens each) | KL(fp16 ‖ cq) over the common-context steps, mean / max: `-cq 8` 0.00008 / 0.0007, top-1 0.996, 7 of 8 windows identical to the end; `-cq 6` 0.00046 / 0.0035, 0.992, 6 of 8; `-cq 4` 0.0063 / 0.165, 0.971, 3 of 8 (four diverge within 8-14 tokens) |

## Other EXL3 models, 2026-11-10 (L-035)

The local work since 2026-10 was tuned on Qwen3.8-27B and Qwen3.8-Flash-Next. This sweep runs
the maintainer's other EXL3 models on `develop` `b25aceb0` (installed extension, no build) through
the real server (`-no_webui`, one process per model): 3 coherence prompts, 4k-token prefill x2,
256-token decode x2, one long prompt, `timings_per_token` on; free VRAM after warmup and
`rocm-smi` peak recorded, kernel log checked. No GPU fault in any run. Scripts and logs:
maintainer notes, `rocm_exl3-work-2026-11-10/compat`.

| Model | Flags | Free after warmup | Prefill / decode t/s | Long prompt | Output |
|---|---|---|---|---|---|
| gemma-4-31b-it 3.00bpw mul1 | `-cs 16384 -cq 4` | 2604 MiB | 899 / 35.9 | 15.7k tokens: 688 / 30.0, peak 19.22 GiB | correct |
| Muse-Glimmer-30B 3.00bpw | `-cs 32768` | 9038 MiB | 1367 / 43.3 | — | correct; its own recipient-format markup (`to=self`, `<|eom|>`, not Harmony) in `content` (KNOWN_ISSUES) |
| Laguna-S-2.1 3.50bpw | `-cq 6 -mcl 35` | 1245 MiB | 672 / 24.5 | peak 19.89 GiB | correct |
| Mistral-Small-4-119B 4.03bpw | `-mcl 28` | 4118 MiB | 540 / 26.3 | 21k tokens: 517 / 18.0 | correct |
| gpt-oss-120b 3.00bpw | `-mcl 26` | 4786 MiB | 674 / 22.7 | 19.4k tokens: 751 / 22.0, peak 16.75 GiB | garbage before L-035; correct after |
| gemma-4-26B-A4B-it 6.10bpw | — | — | — | — | does not fit: mcg weights 20.9 GiB without vision, `-mcl` needs mul1 |
| Step-3.7-Flash 2.52bpw | — | — | — | — | does not fit: mcg, 64 GB of weights |

- gemma-4-31b keeps full-length K/V on its 50 sliding-window layers (16 KV heads x 256, ~0.86
  MiB/token at fp16): `-cs 32768` fails with "Insufficient VRAM in split for model and cache";
  `-cs 16384 -cq 4` fits.
- `moe_decode_route_check.py` (L-035): gpt-oss before the fix FAIL; after, 10 GPU MoE layers pass;
  Laguna-S-2.1 12 layers pass through the mgemm route (rel err ~7e-4).

Settings A/B on the same server harness, alternated:

| Run | Free after warmup | Prefill / decode t/s | Long prompt prefill / decode |
|---|---|---|---|
| gemma-4-31b, load chunk from `-pcs` (L-033), x2 | 2624, 2604 MiB | 899.9 / 35.86, 901.6 / 35.94 | 692.4 / 30.02, 701.6 / 30.10 |
| gemma-4-31b, `-chunk_size 4096` (before L-033), x2 | 2626, 2626 MiB | 899.7 / 35.96, 900.2 / 35.93 | 700.3 / 30.08, 697.7 / 30.06 |
| gemma-4-31b, `EXL3_ROCM_HIP_GRAPHS=1` | 2244 MiB | 894.4 / 36.04 | 700.0 / 30.13 |
| Mistral-Small-4, L-033 | 4098 MiB | 540.0 / 26.38 | 516.7 / 18.00 |
| Mistral-Small-4, `-chunk_size 4096` | 3960 MiB | 539.8 / 26.40 | 516.5 / 18.00 |

Neither L-033 nor graphs off costs speed on these models (every difference under 0.5%, far
inside ADR-011's 5%). L-033 saves nothing on gemma-4-31b and 138 MiB on Mistral-Small-4; graphs
on cost 380 MiB on gemma-4-31b for no gain.

## Harmony (gpt-oss) on exl3_server, 2026-11-10 (L-036)

Branch `feat/server-harmony` (based on `develop` `0531ce25`), installed extension, the tree first on
`PYTHONPATH`. Plan of record and test matrix: [../plans/harmony-integration.md](../plans/harmony-integration.md).
Scripts and logs: maintainer notes, `rocm_exl3-work-2026-11-10/harmony`.

| Run | Result |
|---|---|
| `test_harmony.py` (CPU, CI) | 30/30: every token-boundary chunking, with pieces and with ids only |
| `test_chat_output.py` (tier 1) | 13/13. The plain-path golden (`<think>` split, XML tool call stream/non-stream, `-rf none`, budget, control) was recorded from the old code and stays byte-identical |
| `test_messages.py` (CI) | 21/21 (the 13 earlier cases unchanged) |
| `test_harmony_template.py` (tier 1, real gpt-oss template) | 8/8: defects D1–D6 fixed, turn-to-turn prompt prefix kept |
| `gate_min.sh --tiers 1` | PASS |
| `rocm_tools/harmony_live_check.py`, gpt-oss-120b `-cs 16384 -mcl 26`, greedy | 8/8 cases: parser = token-id oracle (answers, Portuguese, `reasoning_effort` high, two tool calls ending at `<|call|>`, raw history) |
| API matrix, same server (`api_matrix.py`) | 24/24: no flags → `reasoning_content` + `content` without markup (stream and non-stream); `-rf none` raw; turns 2-3 with raw content and with `reasoning_content` resent (HTTP 200, correct answers); get_weather round trip non-stream and stream (`finish_reason: tool_calls`, JSON arguments, answer uses the result); calls parsed under `-rf none`; `length`; `thinking_budget_tokens` 48; `/control` mid-analysis (cut after 63 chars, answer follows); `continue_final_message`; `reasoning_effort` low/high (60 / 2746 reasoning chars); n=2; control-token stop → 400; `/props` `chat_format: harmony` |
| gpt-oss decode | 22.92 t/s (22.98 in the first run, 22.7 before the change; Tabby 21.9) |
| Qwen3.8-27B `-cs 32768 -cq 6 -mtp -ndt 3`, new vs `develop`, alternated x2 | same answers and tool arguments, draft acceptance 215/555 both, decode 66.87 / 66.78 vs 66.80 / 66.82 t/s |
| Laguna-S-2.1 `-cq 6 -mcl 35`, Muse-Glimmer-30B | answer; `/props` `chat_format: plain`; Muse output as before |

After the merge (`develop` `e7b620f7`), with the package reinstalled from it (`build_rocm10.sh`,
1077 s; Python identical to the tree, extension sha256 unchanged at `8f10ad69…` since only Python
changed after 2026-10-27), the server started **without** `PYTHONPATH`, WebUI on:

| Run | Result |
|---|---|
| `gate_min.sh --tiers 1`, installed package | PASS (same counts as above) |
| `exl3_webui/tests/real-browser.mjs` (headless Chromium, the real WebUI build, gpt-oss) | PASS. Turn 1: answer, reasoning in its collapsible block, no markup. Turn 2: history resent with `reasoning_content`, HTTP 200, correct answer. Browser tool `get_datetime`: permission prompt, result sent back, answer. No page errors. Decode 22.5 t/s, prefill 159-164 t/s on turns 2-3 (prefix reused) |
| `exl3_webui/tests/real-smoke.mjs` | PASS: two turns, SSE, cancellation |

## Muse-Glimmer and injection tracking, 2026-11-10 (L-037)

Branch `feat/server-glimmer`, the tree first on `PYTHONPATH`. Plan of record:
[../plans/glimmer-and-injection.md](../plans/glimmer-and-injection.md). Scripts and logs: maintainer
notes, `rocm_exl3-work-2026-11-10/harmony`.

| Run | Result |
|---|---|
| `test_harmony.py` (CI) | 34/34 (the 30 L-036 cases unchanged; tracked injection in the answer: no break; normal case; untracked fallback; history starting with a recipient) |
| `test_glimmer.py` (CI) | 18/18: every token-boundary chunking; schema-typed ATEM values; two invokes; namespaced recipients; undeclared, unparsable and cut calls as content; raw mode; injection window; a held call closed by the model's own `<|eom|>`; cut headers; priming; history (also trimmed); detection |
| `test_chat_output.py` (tier 1) | 17/17 (window ending inside a chunk included): the plain golden still byte-identical; Glimmer reasoning, answer and calls (stream and not), budget, `reasoning_strength`, continuation field, detection; injection window through a job that exposes the counters, on both formats |
| `test_messages.py`, `test_glimmer_template.py` (real Muse-Glimmer template) | 22/22, 4/4 (text next to Glimmer tool calls kept in the reasoning) |
| `harmony_live_check.py`, Muse-Glimmer-30B `-cs 16384`, greedy (oracle with its own routing and ATEM parsing, after the review) | 8/8 = token-id oracle (two tool calls ending at `<|eot|>`; the model copied a `<|message|>` control token into its reasoning, kept as text) |
| API matrix, Muse-Glimmer | 24/24 (budget cut at 49 tokens, control at 24, tool round trip, raw and `reasoning_content` history over three turns, n=2, `<|eom|>` stop → 400); decode 42.95 t/s; again after the review fixes: 24/24, 42.72 t/s |
| gpt-oss-120b `-mcl 26` | live check 8/8 (also with the independent oracle, after the review), API matrix 24/24, decode 22.98 t/s |
| `gate_min.sh --tiers 1` | PASS |
| `exl3_webui/tests/real-browser.mjs`, Muse-Glimmer, after the merge (`develop` `2ee84a83`; library unchanged since `e7b620f7`, so the installed package needed no rebuild), server without `PYTHONPATH` | PASS: two turns with reasoning in its block, history resent with `reasoning_content`, `get_datetime` browser tool call and answer, no markup; decode 42.7 t/s |

## Fixes from the 2026-11-11 audit (L-038)

Branch `fix/server-format-robustness` (based on `develop` `8ff8c347`), CPU only, the tree first on
`PYTHONPATH`. Audit report and its addendum: maintainer notes, `rocm_exl3-work-2026-11-11`. Every
new case was also run against the code before the fix and failed there.

| Run | Result |
|---|---|
| `test_harmony.py` (CI) | 34/34 (unchanged) |
| `test_glimmer.py` (CI) | 22/22: injected end after a UTF-8 repair drops the held call, the model's own end in a repaired chunk keeps it; injection landing in the answer inside a repaired chunk leaves no break; `split_events()` fallback marks (mis-sized marks = unknown provenance); nullable string ATEM parameter stays a string |
| `test_chat_output.py` (tier 1) | 18/18: the audit's A1 reproducer through `ChatOutput`, stream and non-stream, plus the own-end variant |
| `test_messages.py` (CI) | 23/23: history answers that start with or quote the markup kept verbatim on both formats and fields; raw whole and cut messages still parsed |
| `test_tool_calls.py` (CI) | 18/18: union-type matrix (`["string","null"]`, `anyOf`/`oneOf`) through `_convert`, `parse_call`, `run` and `run_stream` |
| `test_harmony_template.py`, `test_glimmer_template.py` (real templates) | 8/8, 4/4 |
| Other server scripts (dry, errors, headroom, load chunk size, props, reasoning) | pass |
| `exl3_webui` `node --test` | 25/25 |
| `check_private_info.py` | clean |

Live pass on Muse-Glimmer on 2026-11-27 (section "GPU round, 2026-11-27"): 8/8, API 24/24. The audit's
B2 (a requeue while the injection drains) was closed on 2026-11-27 as not reachable from the server
(L-038): `rocm_tools/exl3_server/test_job_contract.py` 3/3, and it fails when `make_job` is given a
requeue budget.

## Long-prompt tokenizer cuts, 2026-11-27 (L-039, PLAN F1.9)

CPU only, tree first on `PYTHONPATH`. Evidence in the work-log folder `rocm_exl3-work-2026-11-27/tokenizer/`.

| Check | Before (`develop` `7238fe86`) | After (`fix/turboderp-backports-v167`) |
|---|---|---|
| `tests/tokenizer/test_chunking.py` + `test_tokenizer_decode_specials.py` | — | 97 passed |
| `tests/chunk_cut_fuzz.py`, Qwen3.8-27B / Muse-Glimmer-30B / Mistral-Small-4 | — | 0 disagree on each |
| `tests/bench_chunk.py --traps`, Qwen3.8-27B, 32k / 128k tokens | 25164 / 118868 mismatched ids | 0 / 0 |
| `bench_chunk.py` encode time at 128k (happy path / traps) | 54 / 44 ms | 56 / 43 ms |
| `tok_cut_chat.py`: chat-shaped 80k-char prompt, next turn's reused prefix | 7955 of 32697 | 32695 of 32696 |
| `tok_cut.py`: 74k-char code prompt, Qwen3.8-27B / Muse-Glimmer-30B | 6329 / 5518 reused | 25289 / 21799 (all but the last token) |

**Installed package.** Reinstalled from `develop` `df6c4547` with `MAX_JOBS=8 PYTORCH_ROCM_ARCH=gfx1100
rocm_tools/build_rocm10.sh` (rc 0). The extension it built differs from the installed one
(sha256 `13e4d909…` vs `8f10ad69…`, 304 bytes larger, code layout differs) although no extension
source, `setup.py` or toolchain package changed since `8f10ad69…` was built (2026-10-27) and
rebuilt bit-identical (2026-11-10, without those two variables). That build was never run on the
GPU, so the validated `8f10ad69…` was put back and the new one kept in the work-log folder
(`install/build-df6c4547-not-used/`); the dist-info `RECORD` hash of the `.so` is stale. A second
build as a wheel, without the two variables, gave the same `13e4d909…`: the build is deterministic
and the variables are not the cause. The system packages the host code compiles against changed
after 2026-11-10 (pacman log: python 3.14.9 → 3.14.10, gcc and gcc-libs 16.2.1 r23 → r501, glibc,
clang/llvm 23.1.4 → 23.1.5), the likely cause. The new build was validated on the GPU and installed
the same day (next section). With the installed copy and no `PYTHONPATH`:
`tok_cut_chat.py` 32695/32696; `gate_min --tiers 1` PASS (13 server scripts, WebUI node 25/25);
the standalone server's no-GPU suite (outside this repository) 20/20.

## GPU round, 2026-11-27 (L-040; L-039's rebuilt extension; L-038 live)

gfx1100 (RX 7900 XT), Python 3.14.10, the ROCm 10 pip SDK. Branch `fix/rocm-mgemm-range-filter-bound`
`7311de93` built as a wheel (`MAX_JOBS=6 PYTORCH_ROCM_ARCH=gfx1100`, the `build_rocm10.sh`
environment, rc 0, ~15 min); its extension, sha256 `d945bb53…`, is `13e4d909…` (section above)
plus the L-040 check. Runs with `PYTHONPATH=<extension dir>:<branch tree>` unless noted. CPU
package power read from RAPL during the round: 85 W on average, 171 W at most (the maintainer's
200 W ceiling for long runs was not reached). No GPU reset, page fault or MES error in the kernel
log. Evidence in the work-log folder `rocm_exl3-work-2026-11-27/gpu-round/`.

| Run | Result |
|---|---|
| `tests/test_mgemm_range_filter_bound_.py` | 2/2 (1 and 16 tokens): 128 slots match the per-expert GEMMs, 144 are refused with the new message, the device stays usable. Not run against the old extension: there the 144-slot case writes past the staging arrays on the GPU |
| A/B on the served Qwen3.8-27B config (`-cs 128000 -cq 4 -chunk_size 1024 -mtp -ndt 3`), `ab_run.sh`, 3 alternated runs per arm, installed `8f10ad69…` vs `d945bb53…` | prefill +0.10%, decode +0.04% (43.5 t/s), MTP +0.11% (98.6 t/s), acceptance 0.720 on both: no difference |
| `gate_min.sh --tiers 234 -m Qwen3.8-27B` | PASS: 65 steps with rc 0 and no failure, `test_dflash2.py` with its listed deselect; the smoke text is byte-identical to the 2026-10-27 gate's |
| `harmony_live_check.py`, Muse-Glimmer-30B `-cs 16384`, greedy | 8/8 = token-id oracle, the same cases and lengths as on 2026-11-10 |
| API matrix on a Muse-Glimmer server (the 2026-11-10 script with the format's tokens as an argument: raw `to=self<|message|>`, stop `<|eom|>`, `/props` `glimmer`) | 24/24, decode 42.73 t/s (42.7 on 2026-11-10). With the gpt-oss tokens the three format-specific checks fail as expected (21/24, kept as `api_matrix_muse_gptoss-checks.out`) |

**Installed package.** After the merge (`develop` `dbe7b2ba`) the wheel was installed
(`pip install --no-deps --force-reinstall`); its Python is file-for-file the `develop` tree's, and
the extension is now `d945bb53…` (the replaced `.so` and dist-info are in `gpu-round/install-before/`).
From the installed package, no `PYTHONPATH`: the MGEMM test 2/2; `gate_min --tiers 1` PASS.

## Speed against the parent repositories, 2026-11-28

Question: is this fork slower than turboderp's official ROCm build or CarouselAether's port? The
2026-11-23 comparison (one run per side, eleven short requests: 85.7 against 83.6 t/s) could not
tell. Qwen3.8-27B 3.0 bpw, `-cs 128000 -cq 4 -chunk_size 1024 -mtp -ndt 3`; `ab_bench.py` (ADR-011),
arms alternated, three runs each, medians, one process per run. Arms: this fork as installed
(`develop`, extension `d945bb53…`, torch 2.15.0.dev); official v1.6.7 from its ROCm wheel (torch
2.13.0, the standalone server's venv); official v1.6.7 built from the tag against this fork's torch;
CarouselAether `main` `5226de53` built against this fork's torch; this fork with the decode
attention at 8 warps / 1 stage (turboderp `a8fe5980`'s ROCm setting). Evidence in the work-log
folder `rocm_exl3-work-2026-11-28/speed/`.

| Arm | prefill t/s | decode t/s | MTP t/s | MTP acceptance |
|---|---|---|---|---|
| this fork | 7030 | 43.36 | 97.74 | 0.720 |
| this fork, decode attention 8 warps / 1 stage | 7032 | 43.37 | 97.50 | 0.720 |
| official v1.6.7, torch 2.13 | 7017 | 44.40 (+2.4%) | 97.10 | 0.695 |
| official v1.6.7, torch 2.15 | 7046 | 44.48 (+2.6%) | 98.76 | 0.695 |
| CarouselAether `main` (separate run of three arms) | 7089 | 41.97 (-3.2%) | 91.80 (-6.0%) | 0.683 |

The spreads do not overlap: the official build decodes ~2.5% faster without drafting, on either
torch, so the cause is in v1.6.7's code, not in the torch build or the flags. The attention launch
shape is not it either (head_dim 256 at a 512-token context). With MTP, this fork's higher
acceptance makes up the gap. Which kernel or host path accounts for it is not known: torch's
profiler records no device activity with this torch build, and `rocprofv3` (1.3.5) crashes the
process at start-up (SIGSEGV in LLVM). The README no longer compares speeds with the official build.

## Review fixes, 2026-12-01 (L-041, L-042)

The fixes from the 2026-12-01 review of `develop` `5dc04e71` (WebUI, server, Python; findings in
[../changes/reviews.md](../changes/reviews.md) "2026-12-01"), each re-checked by the reviewer.
gfx1100 (RX 7900 XT), the installed extension `d945bb53…`; the server runs from the tree.
Evidence in the work-log folder `rocm_exl3-work-2026-12-01/`.

| Run | Result |
|---|---|
| WebUI, `node --test tests/server.test.mjs tests/tools.test.mjs` | 28/28; the new checks fail on the previous `server.mjs`/`tools.mjs` (proxy, stream marker, hard link) and the grep test hangs there |
| `rocm_tools/exl3_server/test_review_2026_12_01.py` (CPU) | 17/17; 14 of the first 15 fail on the previous code |
| `tests/test_review_2026_12_01_.py` (CPU) | 2/2; both fail on the previous code |
| Server CPU suites (Harmony, Glimmer, messages, chat output, tool calls, reasoning, props, DRY) | all pass except `test_dry_ranges` in the combined order (known, above) |
| GPU smoke, Qwen3.8-27B 3.00 bpw with the served flags (`-vision -cs 128000 -pcs 1024 -cq 6 -ambs 1 -mcl 41 -mtp -ndt 2 -dds`) | 11/11: chat; `n=2` with summed usage; stream with the final usage chunk; `n=0`, `n=99`, `max_tokens=0`, `max_completion_tokens=0` and an empty prompt refused with 400; completions `n=2`; `/health` ok before and after. MTP drafts accepted, no amdgpu fault in the kernel log |

Not run: the browser suites, and a real device error in prefill (the R-020 exit path is
checked on CPU with a stub generator).

## VRAM against official v1.7.0, 2026-12-09 (L-044)

Qwen4-35B-A3B 5.13bpw, `-vision -cs 262144 -cq 6 -mcl 21 -ndt 2`, gfx1100. Evidence in the work-log folder
`rocm_exl3-work-2026-12-09/` (`vram-census/`, `ab-gdn-hist/`, `gdn-fp16/`, `ab-vram-b2/`).

| Run | Result |
|---|---|
| Census, same load and server warmup in both engines (`vram_accounting()`) | fork +1315 MiB: GDN state +950, `GatedResidual` `up_h` + `fn_h` +651, fragmentation and runtime −190 |
| History sized by `-ndt` | −460 MiB; decode unchanged (5 alternating rounds: 0.00% without MTP, −0.8% with MTP, within noise) |
| Official / fork fp32 / fork `-rs16`, 4 rotating rounds | free 2608 / 2118 / 2452 MiB; decode with MTP 72.8 / 79.2 / 79.3 t/s, without 54.9 / 58.4 / 58.7 t/s |
| fp16 state quality, 128K, step-0 KL against fp32 | Qwen4 0.00045 (fp32 vs fp32 noise 0.00046); Qwen3.8-27B 0.0042 (fp32 vs fp32 0) |
| Unit tests | `test_cache_max_history_.py` 13/13, `test_gr_up_release_rocm_.py` 5/5, `test_gdn_state_fp16_.py` 11/11, `test_gated_delta_rule.py` 35 + the 4 known out-of-memory cases |

## Native v1.7.2 validation, 2026-12-14

Base: turboderp `v1.7.2` (`896a4f12`), clean non-editable wheel (`exllamav3_ext` unmodified
upstream C++ extension `7121a040…`, 288 `.py` files verified bit-for-bit outside the repo, 81/81
architectures). Platform: gfx1100 (RX 7900 XT 20 GB), i9-9980XE (36 LPs), 62.5 GiB RAM, Python
3.14.10, torch `2.13.0+rocm10.0.0`, HIP `7.15.26333`, `EXL3_GRAPHS=0`, `EXL3_ROCM_HIP_GRAPHS=0`,
cgroup `MemoryMax` (24/32/52 GiB) with `MemorySwapMax=0`, 5 Hz memory/VRAM monitor, `journalctl -k`
verified clean (**0 kernel alerts**) after every GPU run. Evidence in work-log folders
`rocm_exl3-work-2026-12-13/modernizacao/m3c/` and `rocm_exl3-work-2026-12-13/modernizacao/m4/`.

### Gate Tiers 1–4

| Tier | Result |
|---|---|
| 1. Server & WebUI | 22 server suites + 26 Node WebUI tests PASS |
| 2. Static & WMMA golden | 190 ROCm TUs match `896a4f12`, 81 architectures, no `rocm_py`, `check_private_info` clean, `wmma_design` 27/27, `wmma_gate --golden` **27/27 bit-exact** |
| 3. Kernel & library pytest | **200 modules, 7,411 passed, 865 skipped, 105 deselected, 0 failures** (full pass on `b160e5c1`), plus targeted re-verification on the post-review hardening wheel (`1.7.2+rocmexl3.5`, `640006b2`): Tiers 1–2 PASS, all 17 modified/added Tier 3 modules PASS (incl. `test_routing_f32_contracts_.py` 1/1, `test_dsv4_compressor_overlap_.py` 1/1, `test_qwen4_review_r2_.py` 28/28, `test_requeue_strings.py` 155/155, `test_cache_slot_ownership.py` 13/13, and `test_embedding_table.py` 64/64) |
| 4. WMMA GEMM check | `rocm_tools/wmma_gemm_check.py --quick` **56/56 PASS** |

### Live model validation on all four local models

- **Hy4-flash B3** (`-cs 131072 -cq 8 -mcs 475 -mcpa -pcs 3072 -mtp -ndt 2 -dds`, 52 GiB cgroup,
  seeded flat split profile, paired against official `v1.7.2` `0823867e…`):
  - Geometry: 4,008.0 MiB paged KV cache, 4 slots, 0 rings, extension SHA verified in server + MoE
    worker.
  - 22-point float64 logit sweep (511–4,097 tokens × 2 passes, identical IDs): 22/22 finite,
    `argmax == emitted` 22/22, `cand → of172` `KL_med = 0.198`, `KL_max = 4.845` (within `of172`
    self-variance `KL_max = 4.861`; `cand` self-variance `KL_med = 0.0605`, `KL_max = 2.075`).
  - Needles: ~40K (`ORCHID=583194`, `LANTERN=726405`, `cache_n=40,565`) **2/2 PASS**; ~125K
    (`CITADEL=914283` at 124,567 tokens, `MERIDIAN=482917` + 256-tok decode at 124,599 tokens +
    post-125K recovery) **3/3 PASS**.
  - Operational checks on candidate: streaming + `include_usage`, mid-stream disconnect + recovery,
    concurrent batch, controlled 400 error, live terminal stop-string non-leak (stream + non-stream):
    **5/5 PASS**.
  - Memory: `VRAM_min = 2,731–2,738 MiB` (above the 2,568 MiB historical gate; paired `of172`
    2,719–2,724 MiB), `OOM = 0`, exact idle VRAM return (`633 → 633 MiB`).
- **Qwen functional matrix** (`Qwen3.8-27B` 24 GiB, `Qwen4-35B-A3B` 32 GiB, `Qwen3.8-Flash-Next`
  52 GiB, `-vision -ntsamp` profile, paired `cand` + `of172`):
  - **42/42** (`21/21 cand` + `21/21 of172`) exact responses (2 real JPEGs `BARN`/`LAKE`, tool call
    `BX791` + return `63842`, thinking `off`/`on`/`override` = `17`) and **42/42** verified
    effective `ComboSampler` parameter tuples; **15/15** operational checks on `cand` (5 per model,
    incl. live terminal stop-string non-leak); `OOM = 0`, zero `/dev/shm` leaks, exact VRAM return.
- **Deep probes**:
  - **L-049 real-GPU MTP + `banned_strings` + requeue** (`Qwen3.8-27B`, `-cs 16384 -cq 4 -mtp -ndt 3`,
    `recurrent_checkpoint_interval=256`, `max_rq_tokens=256`): **PASS** on both `b160e5c1` and
    `640006b2` (3 requeues, 88 rewinds, 322 holds, 0 leaks, `pages=64 ref=0` and `rec_slots=4/4`
    intact across follow-up, prefix reuse, and mid-generation cancel).
  - **L-044 GDN `fp16` vs `-rs32` quality & VRAM** (`Qwen3.8-27B`, `-cs 128000 -cq 4 -mtp -ndt 3`,
    5 depths 512–98,000 × 2 passes): default `fp16` saves **576 MiB** VRAM (`VRAM_min` 4,914 vs
    4,340 MiB) with **10/10** top-1 match (`KL_med = 6.25e-5`, `KL_max = 1.13e-4`) and **2/2**
    ~100K needles (`SOLSTICE=619482`, `EQUINOX=375194`).
  - **R-015 CPU MoE unload & host affinity** (`Qwen4-35B-A3B` `-mcl 24`, `Qwen3.8-Flash-Next`
    `-mcl 45 -mct 18`): worker exits cleanly (`1 → 0`), `shm_leaked = []`, host affinity restored
    (`36 → 2 → 36` and `36 → 18 → 36` LPs).

### Alternating A/B throughput (ADR-011)

**Paired control (`cand b160e5c1` vs official `v1.7.2` `896a4f12`, same torch `2.13.0+rocm10.0.0`):**

| Model | Non-MTP decode (t/s) | MTP greedy (t/s) | Long prefill (t/s) | Long decode (t/s) | Min free VRAM (MiB) |
|---|---|---|---|---|---|
| Hy4-flash B3 (~125K) | 21.54 vs 21.51 (+0.16%) | 25.88 vs 26.07 (−0.73%) | 526.4 vs 514.3 (+2.35%) | 19.47 vs 19.10 (+1.94%) | 2,738 vs 2,724 |
| Qwen3.8-27B (~100K) | 45.44 vs 45.48 (−0.09%) | 103.64 vs 102.14 (+1.47%) | 786.1 vs 784.5 (+0.20%) | 44.04 vs 43.96 (+0.18%) | 4,684 vs 4,684 |
| Qwen4-35B-A3B (~100K) | 65.60 vs 65.60 (+0.00%) | 88.51 vs 87.84 (+0.76%) | 1,871.7 vs 1,860.4 (+0.61%) | 67.51 vs 68.00 (−0.72%) | 4,161 vs 4,142 |
| Qwen3.8-Flash-Next (~100K) | 33.48 vs 32.95 (+1.61%) | 46.33 vs 45.59 (+1.62%) | 605.6 vs 602.9 (+0.45%) | 36.20 vs 35.70 (+1.40%) | 5,303 vs 5,305 |

**Separate comparison vs legacy production fork (`develop b5536591`, torch `2.15.0.dev20261002`, ext `e8fa2f33…`):**

| Model | Non-MTP decode | MTP greedy | ~100K prefill | ~100K decode | Free VRAM delta |
|---|---|---|---|---|---|
| Qwen3.8-27B | 45.44 vs 43.16 (+5.28%) | 103.64 vs 96.33 (+7.59%) | 786.1 vs 746.2 (+5.35%) | 44.04 vs 35.10 (+25.47%) | +1,511 MiB (4,684 vs 3,173) |
| Qwen4-35B-A3B | 65.60 vs 56.03 (+17.08%) | 88.51 vs 79.41 (+11.46%) | 1,871.7 vs 1,913.0 (−2.16%) | 67.51 vs 61.84 (+9.17%) | +451 MiB (4,161 vs 3,710) |
| Qwen3.8-Flash-Next | 33.48 vs 31.53 (+6.18%) | 46.33 vs 45.66 (+1.47%) | 605.6 vs 621.7 (−2.59%) | 36.20 vs 35.05 (+3.28%) | +890 MiB (5,303 vs 4,413) |

## Recording results

Every validation claimed in a change record or PR should come with:

- the commit (and `-dirty` state);
- the package and extension paths actually imported, and the extension's sha256;
- Python, torch, HIP and Triton versions;
- GPU and arch;
- the relevant `EXL3_*` variables;
- the exact command, the module list, exit codes and exclusions;
- the log file name.

Logs go outside git; facts go into the record (ADR-013). Never overwrite earlier evidence.
Name new logs by commit.
