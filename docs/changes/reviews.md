# Change records: open findings from the 2026-10 reviews

Two reviews of `develop` at `906a7929` found defects that are **not fixed yet**. Each one is
recorded here so the plan ([../fork/PLAN.md](../fork/PLAN.md)) can cite it:

- the 2026-10-16 review, with eight findings (R-001…R-008). Its recommendations and stated
  limits also gave R-012 (silent patch failures) and R-013 (the allocator failure);
- the 2026-10-17 critical re-review, which corrected the impact of R-003, R-006, R-007 and
  R-013 and added five findings: R-009, R-010, R-011, R-015, R-016;
- the 2026-10-17 consolidation, which added R-014 and R-017;
- the 2026-10-21 R-013 follow-up, which added R-019.

What each review did, what evidence it left and how far that evidence goes is in
[../history/reviews.md](../history/reviews.md).

The reviews' original artefacts are kept outside the repository, in the maintainer's review folder
(`rocm_exl3-review-2026-10-16/`):

- `RELATORIO.md`;
- `PLANO_IMPLEMENTACAO.md`;
- the logs;
- `repro_cpu.py` and `repro_rope.py`.

Below, "review log X" refers to a file in that folder.

The environment for both reviews was the same:

- RX 7900 XT (gfx1100, 20 GB);
- Python 3.14;
- torch `2.15.0.dev20261002+rocm10.0`;
- HIP `7.15.26333`.

Each heading carries the severity agreed after the re-review.

## 2026-12-01 review (Codex, through the maintainer's bancada)

An adversarial review of `develop` at `5dc04e71` by OpenAI Codex, in its own clone, with no GPU runs
(CPU tests only). Scope: `rocm_tools/exl3_webui`, `rocm_tools/exl3_server`, and the Python and HIP
changes since `906a7929`. Reports are kept outside the repository with the bancada's agent logs.

- **WebUI:** fixed in L-041 (proxy navigation, hard links, catastrophic regex, stream truncation
  marker, browser-test assertion). Finding 3 (a path swapped for a link between check and open) is
  an accepted limit, written in L-041.
- **Server:** fixed in L-042 (decisions by the maintainer: a global generator failure ends the
  process with an error code; late Harmony system/developer messages are merged into the opening
  instructions):
  - R-020 a device error during prefill or page allocation is reaped as one failed job, and the
    generator keeps serving on possibly invalid state (High);
  - R-021 `n` has no bound: a large `n` creates that many jobs synchronously (High);
  - R-022 Harmony drops `system`/`developer` messages after the first turn with only a log line
    (High);
  - R-023 a failure while building `ChatOutput` leaves an enqueued job with no consumer (Medium);
  - R-024 Harmony matches a single tool result to its call without checking the id (Medium);
  - R-025 `n=0`, `max_tokens<=0`, `max_completion_tokens=0` and empty token prompts reach asserts
    or return empty successes (Medium);
  - R-026 `usage` counts only the last choice when `n > 1` (Medium);
  - R-027 with `include_usage`, usage rides on the last choice chunk instead of a final chunk with
    `choices: []` (Low).
- **Python:** two findings, fixed in L-042 (a fatal `rocm_py` patch failure hidden on a repeat
  `apply()`; a stop string leaking back after the Unicode repair of held pieces).
- **HIP:** one finding, older than the reviewed range: `dsa_topk` shares its candidate/count
  workspace across calls on the same device; two calls on different streams could overwrite each
  other (`dsa_topk.cu`). R-028, **accepted, not changed**: the file is upstream's (turboderp,
  `7d82b7db` onwards), and in this fork `dsa_topk` runs only on the compute stream (the other
  streams are the CPU-MoE copy streams in `moe_cpu_host.py`), so two concurrent calls on different
  streams do not happen. Its comment ("stream-ordered, so sharing one buffer is safe") holds for
  one stream only. Revisit if a caller starts using several compute streams.
- The reviewer confirmed R-010 fixed (`/health` returns 503 since `a31239b7`).

## Status (2026-10-17)

Fixed on branches merged into `develop` on 2026-10-17. Validation logs are outside the
repository, in the maintainer's work-log folder (`rocm_exl3-work-2026-10-17/`).

| ID | State | Fix | Validation |
|---|---|---|---|
| R-001, R-002 | **Fixed** | `677a1bda`, `6584919d` (fix/turboderp-backports-v163) | **Validated**: `tests/test_cpu_moe_reload_state_.py` (fails 2 of 3 cases on the old code) |
| R-003, R-009, R-010, R-011 | **Fixed** | `a31239b7` (fix/server-dry-robustness) | **Validated**: `rocm_tools/exl3_server/test_dry.py` (8 of 10 cases fail on the old code); server and WebUI suites green |
| R-003, generator side (PLAN F5) | **Fixed** 2026-10-20 | `c69d1cd9` (fix/generator-sampling-containment) | **Validated**: `rocm_tools/sampling_containment_check.py` on Qwen3.8-27B, 6 of 6 cases (sampler, background and sync filter, n-gram speculative, async, device error stays fatal); on the old code 5 of 6 fail, with `AsyncGenerator.error` latched and 3 pages and 3 recurrent slots leaked. `tests/test_sampling_error_class_.py`. |
| R-004 | **Fixed** | `b995f660` | **Validated**: `tests/test_dsv4_checkpoint_size_.py` (fails 4 of 4 on the old code) |
| R-005 | **Fixed**, after R-018 | `03d00429`, `74d48b7a`, `ef55f38b`, `96838c94` + `435850ee` | **Validated**: `tests/test_bc_sparse_selection_bounds_.py`, 19 cases incl. graphs off; **Proven** on Qwen3.8-Flash-Next with `EXL3_ROCM_QSA_TAIL=0`: 3468 sparse steps, all selections inside the context |
| R-006 | **Fixed** | `d0398fb8` (fix/rocm-import-guards) | **Validated**: `tests/test_rocm_import_guards_.py` (the old code reaches the JIT) |
| R-008 | **Fixed** | `e6871da4` (+ `rope_rdna.hip` regenerated) | **Validated**: `tests/test_rope_long_positions_.py`, 38 cases up to 1M positions; PPL on 34 local 8K-token rows, Qwen3.8-27B: 5.406462 → 5.406321 |
| R-012 | **Fixed** (`/props` since 2026-10-21) | `99b11a15`, `4c9c5f42` (`rocm_py.status()`), `5229567a` (`/props` `rocm_patches`) | **Validated**: `tests/test_rocm_import_guards_.py`, `rocm_tools/exl3_server/test_props.py` |
| R-017 | **Fixed** | `cd3fa172` (fix/hipcc-probe-lds) | script check |
| R-018 | **Fixed** | `435850ee` | see R-018 |
| R-014 | **Closed, not affected** (2026-10-20) | — (hint as optimization: PLAN F7.8) | **Validated**: absorb variants against fp32 on gfx1100 / Triton 3.8 (see R-014) |
| R-016 | **Partly fixed** (2026-10-20) | `bench/gate_min.sh` (L-017); WMMA golden on gfx1100 (L-021) | **Validated**: reproduces the 2026-10-17 counts; WMMA golden bit-identical on gfx1100 and run by tier 2 since 2026-10-20 (F6.2). Only `mgemv_check` remains (needs the DS4 model) |
| R-019 | **Mitigated** 2026-10-21: expandable segments off on ROCm (R-013) removes the trigger; the server checks the VRAM left after warmup | `886794a9`, `c875e974` + `3ee39855` (fix/server-vram-headroom) | **Validated**: the garbage config is refused at startup with segments on (135 MiB free) and the served config starts (1187 MiB free); `rocm_tools/exl3_server/test_headroom.py` (10 cases) |
| R-007 | **Closed, not worth porting** 2026-10-27 | — (PLAN F7.2) | **Measured**: the 1-thread flag kernels cost about 11 µs of GPU time per offloaded layer (up to four per layer), 0.45 ms per token at `-mcl 41`, 1.3% of a Flash-Next decode token; that is the ceiling of what stream memops could save |
| R-015 | **Fixed** 2026-10-27 | `f85f33d1` (fix/cpu-moe-host-affinity-restore, L-028) | **Validated**: 4 cases in `tests/test_moe_cpu_host_affinity_.py` |
| R-013 | **Fixed** 2026-10-21 (expandable segments off on ROCm, upstream `da7983bc`) | `886794a9` (fix/rocm-expandable-segments-off), `e97a6ce4` (server note) | **Validated**: `tests/test_rocm_allocator_default_.py` (2 of 4 cases fail on the old code); `rocm_tools/expandable_oom_check.py` 3/4 trials corrupt on, 0/4 off; served config fits off (A/B below) |

## Findings

### R-001 CPU MoE hand-off sequence state survives `shutdown()` (High)

- **Problem:** `MoeCpuHost.shutdown()` resets the layer registry. It does not reset any of these:
  - `seq`, `wseq`;
  - `next_slot`, `next_wslot`;
  - `slot_last_seq`, `wslot_prev_seq`.
- **Mechanism:**
  - The host object is kept on `config.moe_cpu_hosts` and reused by the next load of the same
    config.
  - `ensure_started()` creates a new shared-memory segment with zeroed flags.
  - The first submit then waits on `consumed >= 99` for a slot that the new worker never wrote.
- **Impact:** the first forward after `unload()` + `load()` does not return. Upstream confirms
  this.
- **Components:** `exllamav3/model/moe_cpu_host.py` (`shutdown`).
- **Fix:** turboderp `677a1bda`, which cherry-picks cleanly onto `develop` (tested 2026-10-17
  with `--no-commit` and reset).
- **Evidence:**
  - **Proven:** the reproducer shows the retained state, `seq=100`, `slot_last_seq[0]=99` and
    `wslot_prev_seq[0]=49` after `shutdown()`. Review log `repro_cpu.log`.
  - **Upstream-confirmed:** the hang itself was not provoked locally.

### R-002 `cpu_unload()` keeps the module's `cpu_host` (Medium)

- **Problem:** after `cpu_unload()`, `_autosplit_worst_case()` still finds `cpu_host` and
  `cpu_layer_idx` on the module.
- **Impact:** reloading with fewer offloaded layers queries a stale index. That gives either an
  `IndexError` or another layer's sizes.
- **Fix:** turboderp `6584919d` (one line). It cherry-picks cleanly.
- **Evidence:** **Proven** (review log `repro_cpu.log`) and **Upstream-confirmed**.

### R-003 Server DRY treats multimodal IDs as vocabulary indices (High)

- **Problem:** in `rocm_tools/exl3_server/dry_sampler.py`, `SS_DRY.run()` calls
  `scatter_reduce_` on candidate IDs and never bounds them to `[0, state.dim)`.
  - The history can contain image-embedding IDs (`FIRST_MM_EMBEDDING_INDEX = 1e9`).
  - `Job.prepare_sampling_past_ids()` does not filter them out.
- **Impact, as corrected by the re-review:**
  - The exception is raised in sampling. Sampling is outside `Generator.reap_failed_job`.
  - `AsyncGenerator._run_iteration` therefore latches `self.error`. **Every later request then
    fails** until the server restarts, and `/health` still answers ok (see R-010).
- **Trigger:** narrower than the synthetic reproducer suggests.
  - An image ID becomes a candidate only if the current last token equals the token right before
    an image block, with a match of at least `allowed_length`.
  - On Qwen-VL the block starts with the real token `<|vision_start|>`. Organic generation almost
    never ends on it.
  - A client can still force it:
    - the chat path encodes rendered text with `encode_special_tokens=True`;
    - so a `continue_final_message` whose content ends in `<|vision_start|>` is enough.
  - This is a client-triggerable denial of service, so the severity stays High.
- **Fix (planned):**
  - treat out-of-vocabulary and negative IDs as sequence breakers;
  - never use them as candidates;
  - keep text behaviour.
- **Live check (2026-10-21):** the forcing request above against a `-vision` server returns 200
  and the server keeps serving (TESTING "Results of 2026-10-20/21").
- **Fixed:** the DRY side in `a31239b7` (2026-10-17). The generator side in `c69d1cd9`
  (2026-10-20, PLAN F5): any ordinary exception in one job's masks or sampling now reaches that
  job only, through `reap_failed_job`; device errors stay fatal.
- **Evidence:** **Proven.** The sequence `[10,20,1000000000,10,20]` with vocabulary 128 and
  `allowed_length=2` raises `RuntimeError: index 1000000000 is out of bounds` (review log
  `repro_cpu.log`).

### R-004 DeepSeek-V4 checkpoints under-declare their RAM (Medium)

- **Problem:** `DSV4LayerState.get_checkpoint_size()` counts `window` ring rows, while `stash()`
  copies up to `ring_rows` rows.
- **Example:** at `window=128` and `head_dim=576` the ring has 768 rows.
  - Declared: 147,456 bytes.
  - Copied: up to 884,736 bytes.
  - The gap is 737,280 bytes per layer per checkpoint.
- **Impact:** `RecurrentCache` evicts based on the declared size. Upstream reports that a full
  cache of V4-Flash checkpoints overruns `recurrent_cache_size` by more than a third.
- **Fix:** turboderp `b995f660`. It cherry-picks cleanly.
- **Evidence:** **Proven** with meta tensors, without loading a model (review log
  `repro_cpu.log`). Also **Upstream-confirmed**.
- **Coverage note:** `bench/run_gates.sh` excludes `test_dsv4_state.py` and `test_dsv4_cached.py`,
  because they depend on an uncommitted HF reference module. The area therefore has no regression
  test.

### R-005 Stale scores in the single-job MLA/DSA sparse path (High on DSA models)

- **Problem:** `BC_MLAttention::run_gr` in `libtorch/mla_attention.cpp` passes the full static
  `s.scores` to `dsa_topk_gr` on eager single-row calls.
  - This happens both with pooling and without it.
  - The scoring kernel writes only `[0, t_scan)`.
- **Misleading comment:** the comment at `mla_attention.cpp:613` says the opposite. turboderp's
  fix corrects that comment.
- **Coverage gap:** L-008's Python patch protects only the BC/QSA path, not this one.
- **Impact:** a shorter context after a longer one can select stale scores and indices beyond the
  context. This is the same failure mode as L-008.
- **Fix:**
  - `03d00429` + `74d48b7a`. Both apply cleanly and verbatim, because
    `libtorch/attention.cpp` and `libtorch/mla_attention.cpp` are compiled as-is on ROCm.
  - **Plus `ef55f38b`**, which fixes a workspace regression introduced by `74d48b7a`.
  - Then retire `EXL3_ROCM_QSA_TAIL` (done 2026-10-20, `a8c9493c`).
- **Evidence:**
  - **Upstream-confirmed.**
  - Static analysis only: not validated end-to-end on a quantized sparse-MLA model.
  - The maintainer's private exllamav3 copy has an equivalent C++ fix with regression tests. They
    passed 38–44 times on gfx1100 on 2026-10-10, and a control build without the fix failed. That
    test design can be ported.

### R-006 The JIT fallback in `ext.py` ignores the ROCm build (Medium/Low)

- **Problem:** when `exllamav3_ext` is not importable as a compiled module,
  `exllamav3/ext.py` collects every `.c`, `.cpp` and `.cu` file and calls
  `torch.utils.cpp_extension.load`.
- **What it misses:**
  - the `ROCM_EXCLUDE` list;
  - the `.hip` siblings;
  - the forced include of `hip_compat`.
- **Evidence:** **Proven** by intercepting the compiler (review log `jit_probe.log`): 191
  sources, zero `.hip` files.
- **Impact, as corrected:**
  - The likely result is a long compile that then fails on the inline PTX, not a silently wrong
    extension.
  - On a torch nightly the more likely failure is different: the `.so` exists but has an
    incompatible ABI, so `import exllamav3_ext` raises `ImportError` and the JIT is never
    reached. Neither case gives the user actionable guidance.
- **Decision (2026-10-17):**
  - Do not implement a HIP JIT.
  - On ROCm, fail before compiling, with a message that points to
    `rocm_tools/build_rocm10.sh`.
  - Cover the ABI-mismatch case in the same message.

### R-007 CPU MoE stream memops resolve the NVIDIA driver API (perf opportunity, with a correctness trap)

- **Problem:** `rocm/cpu/moe_handoff_rdna.hip` looks up `cuStreamWaitValue32` and
  `cuStreamWriteValue32` in `libcuda.so`.
  - On ROCm the lookup never resolves, so the code always uses the 1-thread flag kernels.
  - `EXL3_MOE_MEMOPS=1` does not change that.
  - **Proven** by review log `memops_probe.log`: `resolved=false`.
- **Correctness trap:**
  - CUDA's 32-bit wait compares cyclically.
  - HIP's `hipStreamWaitValue*` "GTE" compares as plain unsigned `>=`.
  - So a wrapped 32-bit flag would wake the GPU early and it would read a stale slot.
  - turboderp's port of HIP memops needed `fefe485d`/`6681a7e5` (64-bit flags) to avoid exactly
    that.
- **Status:** the current fallback is correct; enabling memops is the risky part.
- **Closed 2026-10-27, not worth porting.** Ceiling measured with a HIP microbenchmark
  (`r007_flagbench.hip` in the 2026-10-27 work-log folder; `rocprofv3` died in LLVM before the
  model loaded): a write plus a satisfied wait is 5.25 µs of GPU time, and the four flag kernels
  after a layer's work add 10.8–11.2 µs. `moe_cpu_host.py` launches up to four per offloaded layer
  per forward (wait consumed, write data_ready, wait done, write consumed), so `-mcl 41` spends
  about 0.45 ms per token there, 1.3% of a 34 ms Flash-Next decode token, before subtracting what
  the memops themselves would cost and what overlaps the CPU experts. Below ADR-011's 5% bar,
  with the 32-bit wrap trap above as the risk.
- **Planned approach:**
  - Before porting, measure the time spent in `moe_flag_wait`/`write` with rocprof. The expected
    gain is likely below the 5% bar.
  - Check `hipDeviceAttributeCanUseStreamWaitValue`.
  - `fefe485d` does not cherry-pick cleanly, because it depends on turboderp's ROCm plumbing in
    `0ca49f29`.

### R-008 RoPE angle reduction accuracy at long context (Medium)

- **Problem:** `rocm/rope_rdna.hip` passes unreduced angles to `__sinf`/`__cosf`.
- **Evidence:** **Proven** by review logs `rope.log` and `repro_rope.py`, on gfx1100 with GPTJ,
  `head_dim=128`, theta 10000 and unit vectors. Maximum absolute error by position:

  | Position | Max abs error |
  |---|---|
  | 19 | 0 |
  | 32,768 | 0.00122 |
  | 131,072 | 0.00528 |
  | 262,144 | 0.0106 |
  | 524,288 | 0.0209 |
  | 1,000,000 | 0.0679 |

  The reference uses the same fp32-rounded angle, with sin and cos in fp64. These are rotation
  errors, not a quality loss measure.
- **Fix:** turboderp `e6871da4` adds `sincos_accurate` (Cody–Waite reduction) in `util.cuh`.
- **How to apply it:**
  - `util.cuh` and `dsv4_compress.cu` are compiled as-is: apply verbatim.
  - `rope_rdna.hip` must be regenerated.
  - The cherry-pick conflicts only on the test, which lives in `tests/kernels/rope/`. That
    directory does not exist in this fork.
  - Adapt upstream's `test_rope_long_positions_match_accurate_sincos` (bound 2^-20) rather than
    using an ad-hoc tolerance.

### R-009 The server DRY step penalizes breaker tokens (Medium; behaviour)

- **Problem:** `SS_DRY._row_penalties` can return a breaker token (`"\n"`, `":"`, `"\""`, `"*"`)
  as a candidate and penalize it.
- **What the references do:**
  - The library's DRY never penalizes breakers: `generator/dry.cu:122`, documented in
    `generator/sampler/custom.py`.
  - The reference text-generation-webui implementation skips breaker followers.
- **Impact:** after repeated text the server suppresses newlines and other breakers, which
  changes formatting.
- **Why it matters for the plan:** the server claims "same semantics as llama.cpp", so this must
  be decided before:
  - the R-003 fix ("keep text behaviour");
  - any GPU DRY parity test (PLAN F7).
- **Evidence:** code reading on 2026-10-17; not measured on outputs.

### R-010 `/health` reports ok while the generator is dead (Medium)

- **Problem:** `server.py` `health()` returns `{"status": "ok"}` unconditionally, even after
  `AsyncGenerator.error` has latched.
- **Impact:** a supervisor or the WebUI cannot detect a server that only returns errors.
- **Fix (planned):** report `generator.error`.

### R-011 `_breaker_cache` is unbounded and costly per request (Low)

- **Problem:** the cache key is the client-supplied breaker list.
  - Every new list scans the whole vocabulary in the request path.
  - The cache is never evicted.
- **Fix (planned):** cap the cache and validate the breaker list length.

### R-012 Failed `rocm_py` patches are invisible to library users (Medium)

- **Problem:** `exllamav3/__init__.py` calls `_apply_rocm_patches()` and discards the returned
  list, which includes the `!! FAILED …` lines. A failed correctness patch is then silent unless
  the host prints `describe()`.
  - Correctness patches include `SMEM_LIMIT`, `MLA_LDS_FIT` and the bszN reroute (`QSA_TAIL`
    until its retirement on 2026-10-20).
- **Planned policy:**
  - Always warn.
  - Make a failure fatal only for correctness patches (column C in
    [../fork/PATCHES.md](../fork/PATCHES.md)), or for every patch under `EXL3_ROCM_STRICT=1`.
  - Expose the patch status in `/props`.
  - Making every enabled patch fatal is rejected: it would turn a failed perf patch after an
    upstream sync into a startup failure.

### R-013 Cumulative allocator failure in long test runs (cause: PyTorch expandable segments on ROCm; fixed by leaving them off)

- **Problem:** after a long sequence of tests, two `torch.cuda.empty_cache()` calls failed:
  - `hipErrorInvalidValue`;
  - an internal `HIPCachingAllocator` assert, `maybe_handle.has_value()`.

  Review log `remaining.log`, two cases in `test_triton_paged_overflow.py`.
- **What is known:**
  - The same cases passed in fresh processes in both allocator modes (review logs
    `allocator_0.log` and `allocator_1.log`).
  - The long run used the fork default, `expandable_segments:True`. That is upstream's default
    too.
- **Hypothesis:** the assert points at the expandable-segments path. The discriminating
  experiment has not been run: repeat the *long* sequence with `EXL3_EXPANDABLE_SEGMENTS=0`.
- **New evidence (2026-10-17):**
  - `test_ext_norm_.py` fails `test_rms_norm_rows_times_dim_beyond_int32` with
    `hipErrorInvalidValue` **every time the whole module runs**, with the old and the new build
    alike (2 of 2 runs each). The test passes alone.
  - This is a 2-second deterministic reproducer of a cumulative state problem: start the
    investigation here.
  - Separately, one full `test_gated_delta_rule.py` run on the new build stopped on its
    `2049-True` case until the 30-minute timeout. The kernel log showed four `sq_intr` wave errors
    19 s into the run, with no reset.
  - Two later full runs (new build and baseline) and isolated runs of the large cases behaved
    identically on both builds: the `2047-True` and `2049-True` cases fail by out-of-memory in
    `assert_close`, as in the 2026-10-16 review, with no hang and no `sq_intr`.
  - The hang did not reproduce. It is recorded, not explained.
- **Related loss of evidence:** a `test_ext_norm_.py::test_rms_norm_rows_times_dim_beyond_int32`
  failure in the same long run lost its error text when pytest crashed with `INTERNALERROR`.
  The pytest crash came from a test that patches `os.name` to `nt`. That failure belongs to the
  same unexplained bucket.
- **Cause found (2026-10-20, PLAN F6.4): a stock PyTorch bug in expandable segments on ROCm.**
  **Proven** with torch alone, no exllamav3 import (torch `2.15.0.dev20261002+rocm10.0`, HIP
  7.15.26333, gfx1100):

  ```python
  import torch
  torch.cuda.memory._set_allocator_settings("expandable_segments:True")
  s = torch.ones((), device = "cuda"); s.item(); del s
  torch.cuda.empty_cache()   # hipErrorInvalidValue ("CUDA error: invalid argument")
  torch.cuda.empty_cache()   # maybe_handle.has_value() INTERNAL ASSERT FAILED, HIPCachingAllocator.cpp:1044
  ```

  - These are exactly the two signatures above. Any later `empty_cache()` asserts; kernels and
    allocations keep working, but cached memory is no longer released.
  - The trigger is `.item()` on a tensor whose block is then freed before `empty_cache()`.
    `.cpu()`, `.tolist()`, a copy into pinned memory, or keeping the tensor alive do not trigger
    it. Allocation size does not matter (one element to 4 GiB).
  - It fails the same way whether the setting comes from the runtime setter (what exllamav3
    uses), `torch._C._accelerator_setAllocatorSettings`, `PYTORCH_CUDA_ALLOC_CONF` or
    `PYTORCH_HIP_ALLOC_CONF`, and never with expandable segments off.
  - `test_ext_norm_.py` (whole module): 3 of 3 runs fail with segments on, 3 of 3 pass with
    `EXL3_EXPANDABLE_SEGMENTS=0`. The minimal trigger there is any one 4096-wide case (whose
    `assert_close` calls `.item()`) followed by the large case, which ends in `empty_cache()`.
  - `test_triton_paged_overflow.py` alone passes in both modes, consistent with needing an
    earlier `.item()` in the same process.
  - Reproducers: `r013_min3.py`/`r013_min4.py`/`r013_env.py` in the work-log folder
    (`r013_2026-10-20/`).
- **Impact on exllamav3:** `util.memory.free_mem()` calls `torch.cuda.empty_cache()` at the end
  of every `Model.load()`, at the start of a load when memory is already allocated (a reload in
  the same process), on autosplit OOM fallback, and many times in conversion. After any `.item()`
  on since-freed memory, those calls can raise. A single-model server load is not affected in
  practice (it has run daily); a reload in the same process or a conversion run can be.
- **Second failure, inside inference (2026-10-21): memory reads back as zeros after an
  out-of-memory.** **Proven** with torch alone (`rocm_tools/expandable_oom_check.py`):
  - With expandable segments on, fill the device until an allocation raises
    `OutOfMemoryError` (the allocator logs `expandable_segments: memory mapping failed with OOM`),
    free everything, then `torch.ones(64M)`: 0.3–3.7M elements read back 0 in 11 of 17 trials
    across four scripts, and 2 more trials segfaulted. With them off: 0 of 13 bad.
  - `.item()` is not needed; without the out-of-memory no trial was bad (0 of 6). Part of the
    segment is apparently recorded as mapped while it has no physical backing: writes vanish and
    reads return zeros.
  - **Why it matters for serving:** the generator contains an out-of-memory raised while
    sampling to its own job (`_is_job_local_error`, PLAN F5), and the server keeps serving after
    a failed request (fix/server-generation-errors). After an inference-time OOM, later requests
    could compute on that memory with no error. A sized server config should not OOM, but nothing
    in the stack prevents it: the server's `AsyncGenerator` keeps the default `max_batch_size`
    (256), so on an attention-only model concurrent jobs can exceed the `-ambs` budget the
    autosplit measured (hybrid models are held to `-ambs` by their recurrent-state slots), and an
    image adds an encoder pass.
- **VRAM and speed cost of turning them off (2026-10-21)**, Swift-Qwen3.8-Flash-Next 3.25 bpw,
  `-vision -cs 128000 -pcs 1024 -cq 6 -ambs 1 -mcl 41 -mtp -ndt 2 -dds`, two server loads per mode,
  three requests per size:

  | | on | off |
  |---|---|---|
  | VRAM after load / after requests | 20.36 / 20.46 GB | 20.89 / 20.99 GB |
  | Load time | 131–135 s | 128–137 s |
  | Decode, 512 tokens (median) | 27.8 t/s | 27.7 t/s |
  | Prefill 2K / 8K (median) | 691 / 822 t/s | 702 / 795 t/s |

  Speed differences are inside the run-to-run ranges. Off costs about 530 MB: the served config
  still fits (about 470 MB free of 21.46 GB), a tighter one (`-mcl 40` with MTP) may need one more
  CPU layer. Logs: `seg_ab_2026-10-21/` in the work-log folder.
- **Decision and fix (2026-10-21):** the maintainer's criterion was to keep them on unless they
  degrade quality or cause bugs during inference; the out-of-memory corruption is such a bug, so
  they are off on ROCm. The fix takes upstream's own default, `da7983bc` ("Avoid enabling
  expandable_segments on HIP Torch"), allocator hunk only (`886794a9`).
  - `EXL3_EXPANDABLE_SEGMENTS` no longer enables them on ROCm (as upstream);
    `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` still opts in, with both failures above.
  - The server keeps loading the vision encoder first, for that opt-in (`e97a6ce4`).
  - Re-enable criterion: `rocm_tools/expandable_oom_check.py` reports 0 bad trials on a new torch
    or ROCm, and the four-line `empty_cache` reproducer above passes.
  - The `free_mem()` guard was not taken: it would hide the first failure and not the second.
  - The PyTorch report (both reproducers) is still not filed.

### R-018 The upstream eager top-k bound was inert with the fork's graphs-off passthrough (High; found 2026-10-17)
- **Problem:** after cherry-picking `03d00429` / `74d48b7a` / `ef55f38b`, the new selection-bounds test
  still failed 6 of its 8 graphs-off cases. QSA, MLA and pooled MLA selected entries past the
  context, for example tokens 160..191 at a 160-token context.
- **Root cause:** **Proven** by code reading and the test.
  - The upstream fix narrows the top-k scan only when `run_gr()` gets `graph == nullptr`.
  - Upstream's BC `run()` passes `nullptr` on the first call of a slot, and on every call when
    `Graph::disabled` is set. That disable mechanism came with turboderp `96838c94` ("ROCm: Disable
    graphs by default").
  - This fork had disabled graphs differently (L-002, `270bd6c2`): `graph_rdna.hip` left
    `disabled = false` and ran a passthrough. Every call after the first therefore still handed
    `run_gr()` a non-null `Graph*`, and the scan stayed full-width.
  - The fork had recorded `96838c94` as "already in this fork (≈ 270bd6c2)". For this fix the two
    are **not** equivalent.
- **Fix:**
  - cherry-pick `96838c94`, so `attention.cpp` and `mla_attention.cpp` honour `Graph::disabled`;
  - `graph_rdna.hip` now sets `disabled = !hip_graphs_enabled()` (`435850ee`).

  Every BC site (attention, MLA, MLP, MoE, GDN, DSv4) then takes upstream's disabled-graph path.
- **Side effects checked:**
  - Qwen3.8-27B greedy decode is **bit-identical** with and without the `disabled` change (an A/B
    build differing only in that line).
  - Decode/prefill speed: see the A/B in `docs/fork/TESTING.md`.
- **Consequence:** the rocm_py `EXL3_ROCM_QSA_TAIL` patch is now redundant with the C++ fix. It
  stayed on as a safety net until the installed extension was rebuilt; it was retired on
  2026-10-20 (`a8c9493c`) after `qsa_select_check.py` passed with it off and on (PLAN F1.3).

### R-019 A nearly full GPU with expandable segments on returns garbage or faults (High; found 2026-10-21)
- **Problem:** Swift-Qwen3.8-Flash-Next 3.25 bpw with `-vision -cs 128000 -cq 6 -mcl 41 -mtp -ndt 2
  -dds` and the default `-ambs` (4), expandable segments on (the inherited default then):
  - one load faulted in warmup: `Memory access fault by GPU ... on address 0x97000. Reason: Page
    not present`, with kernel-log page faults at 0x0, 0x1000, 0x19000 and 0x1a000;
  - six later loads of the same config started, with 14–30 MiB of VRAM free once serving
    (`rocm-smi`: 21.43–21.45 of 21.46 GB used). Two of them were sent requests: **every answer was garbage, with no error** ("Say hello in
    Portuguese" → `'akseacaracaracar…'`, the image description → `'ipto  _OW    oner…'`),
    `/health` stayed `ok`, and the first decode accepted 33 of 516 MTP drafts.
- **What separates it:**

  | free VRAM while serving (`rocm-smi`) | expandable segments | outcome |
  |---|---|---|
  | 14–30 MiB (the server itself at the edge) | on | garbage 2/2; one earlier warmup fault |
  | 70 and 120 MiB (another process holding 750 / 600 MiB, `-mcl 42`) | on | correct |
  | 860 MiB (`-mcl 42`), 1.2 GiB (`-cs 32768`) | on | correct |
  | about 50 MiB (another process holding 250 MiB, `-mcl 42`) | off | correct |

  The same config at `-mcl 42` or with a smaller cache is correct, so the model path is not at
  fault. `AMD_LOG_LEVEL=1` showed no runtime error beyond `Cannot get amd_mem_obj for ptr`, which
  a correct run logs as often, and torch logged no `memory mapping failed`.
- **Mechanism (Hypothesis, not proven):** the HIP runtime allocates outside torch's pool (device
  code loaded on a kernel's first launch, scratch, kernel arguments), and with expandable
  segments torch maps exactly what it uses, so a full device leaves the runtime nothing. Two
  torch-only observations point the same way: with expandable segments off and 34 MiB free, a
  first `torch.topk` failed with `invalid device function` or crashed in 2 of 4 tries (none with
  162 MiB or more free); and R-013's out-of-memory corruption shows that expandable segments on
  ROCm can leave memory unbacked without an error. The server notes' `0x1000` faults with HIP
  graphs on (exl3_server README) have the same signature; they are not explained by this either.
- **Impact:** silent wrong output on a server that looks healthy. Only reachable with expandable
  segments on, which is now opt-in on ROCm (R-013), and a configuration the autosplit accepts by a
  hair: its headroom check counts torch's cached pool, which the runtime cannot use, and the MTP
  head and draft cache load after it without a recheck. The served config (`-ambs 1`) keeps about
  1.2 GiB free and was correct throughout.
- **Fix:** R-013's default removes the trigger. The server now prints the VRAM left free after
  warmup and warns below 256 MiB (`EXL3_SERVER_MIN_FREE_VRAM_MB`, 0 disables); with expandable
  segments on under ROCm it refuses to start instead (`c875e974`). The check reads
  `torch.cuda.mem_get_info` right after warmup, which on the failing config gave 135 MiB (the
  14–30 MiB above is `rocm-smi` once requests ran). The 256 MiB floor is a margin above that
  reading, not a measured threshold.
- **Not done:**
  - the library's autosplit headroom (upstream `model_ls.py`) still counts torch's cached pool;
    `examples/chat.py` and other library users get no check;
  - the server checks once, at startup; free VRAM can drop further once requests run;
  - with expandable segments off it only warns: a server at about 50 MiB was correct, but a
    torch-only first launch at 34 MiB was not, so a lower hard floor may be needed there.
- **Logs:** `fault_2026-10-21/` and `seg_ab_2026-10-21/` in the work-log folder.

### R-014 The MLA absorb pointer hint may be incomplete on gfx1100 (Hypothesis)

- **What C-028 does:** it adds `tt.divisibility=16` to the AOT `_mla_absorb_kernel` on
  Triton < 3.8.
- **What upstream found:** turboderp `6b3d0fe8` (2026-10-13) measured three variants on gfx1100
  with Triton 3.7.1:

  | Pointer specialization | Result |
  |---|---|
  | bare | NaN |
  | divisibility only | "finite but wrong by ~0.4 in rare elements" |
  | divisibility + `pointer_range_32` | exact |

- **Open questions:**
  - Whether this fork's stack (Triton 3.8 on ROCm 10) is affected is **Unknown**.
  - C-028 is inert there.
  - CarouselAether validated Triton 3.8 on gfx1151.
- **Planned approach:** triage `6b3d0fe8` (it touches `bc_attn.py` and `bc_mla.py`) and check
  numerically on gfx1100.
- **Result (2026-10-20): not affected.** The three compiles, run 20 times each against an fp32
  reference on gfx1100 with Triton 3.8.0:

  | Shape | Variant | LDS | Spills | max abs error |
  |---|---|---|---|---|
  | GLM-5.3 (H 64, NoPE 256, D_c 512), BLOCK_M 16 / 64 | bare | 64 KB | 204 / 321 | 1.20e-4 / 1.21e-4 |
  | same | div16 | 32 KB | 41 / 81 | same |
  | same | div16 + `pointer_range_32` | 32 KB | 41 / 81 | same |
  | Mistral-Small-4 (H 32, NoPE 64, D_c 256) | all three | 16 / 8 KB | 0 | 6.0e-5 |

  No non-finite values. The miscompile is specific to Triton 3.7.1. `6b3d0fe8` cannot be
  cherry-picked as is: its `pointer_range_32` parameter comes from `f8807350`, turboderp's native
  ROCm backend (ADR-008). The lower LDS and spill count of the hinted compile is PLAN F7.8.
  Script and log: `absorb_triage_b0d8a283.log` in the log folder.

### R-015 CPU MoE host affinity is per-process and never restored (Low)

- **Problem:** `_apply_host_affinity` confines the host process once per process, by design.
  After unloading an offload model the host stays confined.
- **Test gap:** reload tests for R-001/R-002 should cover:
  - changing `-mct` between loads;
  - unloading the offload model completely.
- **Status (2026-10-27): fixed** (L-028). The last live host's `shutdown()` restores the pre-pin
  mask and forgets the placement, so a reload with another `-mct` plans afresh; the cases are in
  `tests/test_moe_cpu_host_affinity_.py`.

### R-016 Gates and suites that the reviews did not run (coverage gap)

The 2026-10-16 run excluded the same ten modules that `bench/run_gates.sh` excludes, plus
`test_build_sam.py` because `zstandard` was missing. These were also not run:

- the gate steps `mgemv_check` (needs the DS4 model) and `wmma_gate`;
- `test_reconstruct_had.py` and `test_dsa_kernels.py`, which have checks outside pytest
  collection.

The `wmma_gate` build is hard-coded to `gfx1151` and to CarouselAether's SDK path, so the WMMA
golden comparison has never been run on gfx1100.

**Status (2026-10-20): partly fixed.** `bench/gate_min.sh` (L-017) runs tiers 1–4, including the two
scripts and the Windows-simulation module in its own process. The WMMA golden comparison was
verified on gfx1100 the same day and runs in tier 2 (F6.2, L-021). `mgemv_check` (needs DS4)
remains.

### R-017 `hipcc_probe.sh` does not mirror the build's LDS budget (Low; tooling)
- **Problem:** the probe says it "mirrors setup.py's GPU_ARCH_SMEM table". That is no longer true:
  - The probe still passes `SMEM_MAX_BYTES=92160` (90 KB) for gfx1100/1101/1102/1200/1201
    (`rocm_tools/hipcc_probe.sh:51–55`).
  - `setup.py` has used 65536 for every RDNA arch since `14cb4922` (2026-10-01, issue #1).
- **Impact:** a probe "ok" on gfx1100 compiles with a different `EXL3_RDNA_SMEM_MAX` than the real
  build. That applies to the sibling-port checks of L-013 (`c5a48604`, `d0d14dc8`). The real build
  was not re-run for those commits, so their validation is weaker than it reads.
- **Fix (planned):** align the table (PLAN F6). Until then, use a full build as the compile check
  for gfx1100.
- **Evidence:** code reading, 2026-10-17.

## Corrections to the 2026-10-16 plan (methodology)

These do not describe defects in the code. They were errors in the earlier plan, and they are
kept so the reasoning is not lost.

1. **The sibling rule was misapplied.**
   - The plan said to port upstream fixes into new `_rdna` siblings for `mla_attention.cpp`,
     `attention.cpp` and `dsv4_compress.cu`, and to add a "ROCm shared helper" for RoPE.
   - None of those files is in `ROCM_EXCLUDE`; they are compiled as-is.
   - The fork's backport policy (UPSTREAM_BACKPORTS.md) applies upstream changes to such files
     verbatim with `git cherry-pick -x`. Only replaced sources (here `rope.cu` → `rope_rdna.hip`)
     need a sibling port.
   - New siblings would have added exclusions and divergence for no reason.
2. **Most of stage 1 is clean cherry-picks.**
   - These apply cleanly: `677a1bda`, `6584919d`, `b995f660`, `03d00429`, `74d48b7a`.
   - These conflict: `e6871da4`, because its test path does not exist here; and
     `fefe485d`/`6681a7e5`, because they depend on `0ca49f29`.
   - `74d48b7a` needs `ef55f38b`.
3. **The sampler-failure containment item was too large for stage 1.**
   - Containment per job changes `generator.py`, which is upstream-owned, including the
     speculative paths. The R-003 fix alone removes the known cause.
   - Split it in two:
     - request-time validation plus `/health`;
     - per-job containment via the existing `reap_failed_job`, on its own branch.
4. **Making every enabled patch fatal contradicts the documented design.** See R-012.
5. **The memops ROI.** Measure first (R-007).
6. **The allocator.** The isolated runs cannot discriminate a cumulative failure (R-013).
7. **Evidence hygiene.**
   - The 2026-10-16 report's counts (680 passed / 27 skipped) do not match `gates.log`, which
     has 679 PASSED and 26 SKIPPED lines.
   - `remaining.log` was run with `-q` and does not record which modules ran.
   - Future runs record the module list and the exit codes.
