# Change records: local `develop` layer (layer B)

Source: `git log main..develop` (117 commits, 2026-10-03 to 2026-10-12), the topic-branch
commit bodies, `rocm_patches/UPSTREAM_BACKPORTS.md`, and the measured notes the maintainer kept
outside the repository (cited as "maintainer notes, 2026-10-xx"; the facts are reproduced here,
the notes themselves are not part of the repo). Platform: **gfx1100** (RX 7900 XT 20 GB,
i9-9980XE 18 cores, CachyOS, ROCm 10 pip SDK, Python 3.14, torch `2.15.0.dev+rocm10.0`).

`develop` is `main` plus a `--no-ff` merge of each topic branch. Every record below is active on
`develop` (HEAD `8b138be8`, 2026-11-10; L-036 merged the same day) unless its status says otherwise. Branch history (rewrites, resets,
abandoned work) is in [../fork/HISTORY.md](../fork/HISTORY.md).

## Library correctness

### L-001 Block-reduce lane-0 store (`reduction.cuh`)
- **Problem:** Qwen-Next style MoE models (Qwen3.8-Flash-Next) drifted into incoherence during
  decode while prefill stayed correct; decode PPL 11.6% above prefill on the qbench trace.
- **Root cause:** after the final `shfl_down` reduction only lane 0 holds the sum, but every lane of
  warp 0 stored to `shared[0]`; on RDNA a partial sum wins. `add_sigmoid_gate_proj` (the bsz ≤ 32
  shared-expert gate, i.e. decode) then applied a near-random gate. Same class as C-006.
- **Components:** `exllamav3_ext/reduction.cuh` (`block_reduce_sum_broadcast_f`), an upstream file
  compiled as-is on ROCm.
- **Upstream difference:** the same fix exists upstream as turboderp `96d4db13` (#427); the fork's
  commit is not patch-identical (extra comment). `73d8fc6d` (`__syncthreads` after reading the
  result) is backported on top (`e158b53a`).
- **Solution:** only lane 0 stores.
- **Commits:** `93e2f589` (branch `fix/reduce-lane0-store`).
- **Validation:** **Reported** in the commit (decode PPL gap); no dedicated regression test in the
  repo. **Upstream-confirmed** by `96d4db13`.
- **Status:** active. Redundant with upstream once the fork rebases onto a turboderp base that has
  `96d4db13` (DIVERGENCES).

### L-002 HIP graphs off by default on every runtime
- **Problem:** long serving sessions on ROCm 10 (HIP 7.15) died with "Memory access fault … on
  address 0x1000" (TCP reads of pages 0x0–0x2000, a NULL base pointer) on Qwen3.8-27B (with and
  without MTP) and Qwen3.8-Flash-Next, at any cache size or quantization.
- **Root cause:** **Unknown.** Graph capture/replay is implicated by the A/B below; the fault
  mechanism inside the runtime or the graph patch path was not isolated. The QSA stale-score bug
  (L-008) is a separate cause of similar faults in eager mode.
- **Impact:** stability; no measurable decode cost on these models.
- **Components:** `rocm/graph_rdna.hip` (decision), `rocm_py` `describe()`, server.
- **Upstream difference:** turboderp `96838c94` made the same default change upstream, but
  through `Graph::disabled`, so BC sites run with `graph == nullptr`. This fork's passthrough
  kept a non-null `Graph*`, which made upstream's later eager-path fixes inert. Corrected on
  2026-10-17 (R-018, `96838c94` + `435850ee`). Greedy decode on Qwen3.8-27B is bit-identical
  between the two mechanisms.
- **Solution:** every BC step eager unless `EXL3_ROCM_HIP_GRAPHS=1`. The server also sets
  `EXL3_ROCM_HIP_GRAPHS=0` unless already set (`d8395ae0`), so it is safe on library builds that
  still default graphs on.
- **Commits:** `270bd6c2`, `1d60ca07` (branch `fix/rocm-hip-graphs-default`), `d8395ae0`
  (`feat/exl3-server-webui`). Supersedes the 7.14 gating of C-009.
- **Validation:** **Proven** by A/B: a 2-user long-generation load faulted after 222k decode tokens
  with graphs on and ran 423k tokens clean with them off, at the same speed (42.3 vs 40.7 t/s on
  long replies). Later serving logs on gfx1100 (2026-10-13/14, Qwen3.8-27B, `-mtp -ndt 3`,
  128k context) show "HIP graphs off" and 60–115 t/s decode on short replies (maintainer notes).
- **Risks / limits:** `setup.py:150–155` and the `graph_rdna.hip` header still say "on from 7.14"
  (stale comments, PLAN F4).
- **Status:** active.

### L-003 ROCm-safe host-to-device copies and CPU-offload fp32 down projection
- **Problem:** Qwen3.8-Flash-Next at `-mcl 38` on long prompts failed in `torch.bincount`
  ("bincount only supports 1-d non-negative integral inputs") during MoE prefill.
- **Root cause (two, both upstream-confirmed):** (a) the CPU-offload stream path wrote every
  projection in fp16 and ran the output-side Hadamard in place; on models with massive activations
  a 128-block exceeds fp16 range → inf → NaN → the router's top-k picks no expert and leaves −1
  (turboderp `2b8d462c`). (b) HIP reads the source of a non-blocking copy from pageable memory when
  the stream reaches it, not before the call returns; five sites copied temporaries built on the
  spot, which could be freed first (turboderp `6b972df1`, helper from `0ca49f29`).
- **Components:** `model/moe_cpu_host.py`, `modules/block_sparse_mlp.py`,
  `modules/block_sparse_mlp_cpu.py`, `modules/moe_batch_recon.py`, `modules/sliding_attn.py`,
  `util/device_copy.py`.
- **Solution:** backports, the second adapted (only `host_to_device` from `0ca49f29`).
- **Commits:** `5ed0e8f2`, `5d734553`, `4acbc940` (`rocm_tools/nan_trace.py`) on
  `fix/cpu-moe-fp16-overflow`.
- **Validation:** **Upstream-confirmed.** The original bincount failure was **never reproduced**
  locally; the confounders found while chasing it are L-012, L-014 and the `-asnf` note in
  KNOWN_ISSUES (maintainer notes, 2026-10-10/12).
- **Status:** active.

### L-004 Draft confidence ignores non-finite scores
- **Problem:** with the Qwen3.8-Flash-Next MTP head under `-mtp -dds`, a NaN draft score raised
  `cannot convert float NaN to integer` in `math.floor` inside `Generator.iterate()`
  (`iterate_draftmodel_mtp_gen`), outside per-job containment. `AsyncGenerator` latched the error and
  every later request failed until restart.
- **Root cause:** the drafter produced non-finite logits (seen once after a long tool-heavy session,
  not reproduced). Why the drafter produced NaN is **Unknown**.
- **Solution:** a non-finite score estimates 0.0 (window cut there; the target verifies every draft
  token anyway) and `add_label` drops it; the first occurrence and every 100th are logged.
- **Components:** `generator/draft_confidence.py` (upstream file; logged in
  `rocm_patches/UPSTREAM_PY_CHANGES.md`).
- **Commits:** `fecd40e0`, `6743907f` (`fix/draft-confidence-nonfinite`).
- **Validation:** **Validated**: `tests/test_draft_confidence_nonfinite.py`.
- **Upstream difference:** "the same code is in turboderp's master" per the commit; upstream
  `25402630` (EXL3_NAN_CHECK) later added a fail-fast check on non-finite target logits.
- **Status:** active.

## Bundled server and WebUI

### L-006 Server features: draft window budget, reasoning, vision, tool calls
- **Problem / solution, one per commit:**
  - `afb5cc73` a job reserves `max_new + 1 + num_draft_tokens`; without `max_tokens` the server
    asked for the whole remaining context, so drafting requests did not fit and failed with 500.
  - `4777529c` `reasoning_content`, `thinking_budget_tokens`, `/v1/chat/completions/control`
    (llama.cpp semantics), `timings_per_token`.
  - `310c69b5` `-vision`: the vision encoder loads **before** the text model, because with
    expandable segments `Model.load()`'s `empty_cache` fails on ROCm once the text model is
    resident; image embeddings cached per sha256 (LRU 32) so prefix caching survives turns; `-vmp`.
  - `c080e6e9` image placeholder falls back to `config.json`'s `image_token_id` (Qwen3.5/3.8 dense
    `Qwen3_5VLConfig` lacks the attribute). Upstream `cc29deed` ("Qwen3-VL: Read image_token_id in
    base config class") likely makes this fallback redundant — **Hypothesis**, not checked.
  - `e443295f` OpenAI tool calling (Qwen3-Coder XML and Hermes JSON bodies, incremental parser).
  - `33dfe773` stream tool-call arguments as they are written (llama-server shape).
  - `06d768ca` EXIF orientation applied before encoding.
  - `443eb239` log how a chat output ended.
- **Components:** `rocm_tools/exl3_server/{server,messages,reasoning,tool_calls}.py`.
- **Validation:** **Validated** by `rocm_tools/exl3_server/test_{tool_calls,reasoning,messages,errors}.py`
  (44 tests passed on 2026-10-16, review logs); manual checks on Qwen3.8-Flash-Next and
  Qwen3.8-27B per the commits.
- **Status:** active. Open defects in the server's DRY step: R-003, R-009, R-010, R-011.

### L-007 llama.cpp WebUI front end (`rocm_tools/exl3_webui`)
- **Solution:** `prepare.sh` extracts the WebUI of a pinned llama.cpp revision (`6a1a922d…`),
  `adapt.mjs` applies anchor-checked edits that fail loudly on a mismatched revision, `server.mjs`
  is a dependency-free Node proxy with a request-field whitelist. Tools and agentic loop
  (`52a96301`), JS sandbox and nerdamer (`a77afa47`), remote MCP with an opt-in, same-origin-only
  CORS proxy (`94f972b1`), server tools confined to `--tools-root` with real-path checks (against paths the model gets
  wrong; limits in L-041) and the shell excluded from "all" (`462e45d4`), image caps and quota errors (`06d768ca`, `90faf0a0`),
  autostart with the server and `--parent-pid` (`9cefe142`, `44b36bd8`), mid-stream error display
  (`172109f3`), startup errors (`46ac93ce`).
- **Validation:** **Validated**: `node --test` proxy suite and Playwright browser suite (25 tests on
  2026-10-16); dated runs in [`rocm_tools/exl3_webui/VALIDATION.md`](../../rocm_tools/exl3_webui/VALIDATION.md).
- **Risks / limits:** documentation is Portuguese only (DOC_AUDIT); machine-specific path defaults
  (generalised on 2026-10-21, L-024).
- **Status:** active.

### L-008 QSA sparse decode: stale score tail (GPU faults in serving)
- **Problem:** Memory access fault / GPU hang within ~1 minute of serving Qwen3.8-Flash-Next
  (CarouselAether issue #7). Measured 2026-10-06: the first request after warmup (2415 tokens,
  t_scan 603) selected 317 of 512 blocks ≥ t_scan, up to page 16 of a 16-wide block table.
- **Root cause:** `BC_Attention::run_gr` ran the sparse top-k over the slot's full static score width;
  the scoring kernel writes only `[0, t_scan)`. With graphs off every step is eager, so top-k also
  scanned scores a longer context (or the warmup) left behind, selected blocks past the context, and
  the gather read block-table entries past the row. Selections inside the context were silently wrong
  too.
- **Solution:** `rocm_py` tracks, per score backing, the highest column that can hold a finite score
  and fills `[t_scan, high)` with −inf when the context shrinks (`EXL3_ROCM_QSA_TAIL`). C++ untouched.
- **Commits:** `8008e65d`, `c88b1504` (`rocm_tools/qsa_select_check.py`) on `fix/rocm-qsa-stale-scores`.
- **Upstream difference:** turboderp fixed the C++ selection bound directly: `03d00429` (QSA, #494),
  `74d48b7a` (MLA path) and `ef55f38b` (workspace regression introduced by `74d48b7a`). The
  maintainer's private exllamav3 copy carries an independent C++ fix with 38–44 regression tests
  (validated on gfx1100 2026-10-10, maintainer notes).
- **Validation:** **Proven** by `qsa_select_check.py` (model-level bounds check).
- **Risks / limits:** covers only the BC/QSA path; the single-job MLA/DSA path still scans the full
  width (R-005).
- **Status:** **retired 2026-10-20** (`a8c9493c` on `fix/retire-qsa-tail`; `20e310ec` drops its
  entry from the correctness table on `fix/rocm-import-guards`). The C++ fix is applied (R-005,
  R-018). On the installed extension rebuilt from `develop` `a858f1dd` (sha256 `ba4be63f…`),
  `qsa_select_check.py` on Qwen3.8-Flash-Next `-mcl 40` passed with `EXL3_ROCM_QSA_TAIL=0` and with
  it on: 3468 sparse steps each, every selection inside the context.

### L-009 Generation failures reported to the client
- **Problem:** a job whose generation raised escaped the stream generator: uvicorn printed an ASGI
  traceback, the server logged a false "Client disconnected", the client saw a stream that stopped.
- **Solution:** streams end with an llama-server-shaped `{"error": …}` event (no `[DONE]`),
  non-streamed requests return 500 with the same body, `n > 1` cancels sibling jobs; WebUI shows it.
- **Commits:** `365bc804`, `172109f3` (`fix/server-generation-errors`).
- **Validation:** **Validated**: `rocm_tools/exl3_server/test_errors.py`.
- **Limits:** relies on `Generator.reap_failed_job`; errors outside it (e.g. sampler, R-003) still
  kill the shared generator, and `/health` does not report it (R-010).
- **Status:** active.

### L-010 Server pins CPU MoE workers by default
- **Problem:** upstream `63a1957f` turned worker pinning off by default on Linux. On this machine
  Qwen3.8-Flash-Next at `-mcl 38 -mct 18` decoded 24.7 t/s unpinned vs 28.7 pinned (three 256-token
  runs each, separate starts; 28.65 with `EXL3_MOE_CPU_WIDE=0`).
- **Solution:** the server sets `EXL3_MOE_CPU_PIN=1` unless set; the library keeps upstream's
  default.
- **Commits:** `5c7fe156` (`fix/server-moe-cpu-pin`), measurement in UPSTREAM_BACKPORTS (`3b686838`).
- **Upstream difference:** turboderp `b28e19da` (2026-10-10) restored pinning by default on Linux
  ("Addresses #471"). Backported on 2026-10-27 (L-027): the library now pins by default too, and
  the server's override is kept as an explicit statement of the measured choice.
- **Validation:** **Proven** (A/B above, maintainer notes).
- **Status:** active.

### L-011 Server: one CPU MoE worker per physical core
- **Problem:** after the backports, prefill dropped 13% (Qwen3.8-Flash-Next `-mcl 40 -mtp`,
  2048 tokens: 465 vs 531 t/s); decode was unchanged.
- **Root cause:** **Proven**: the backported host-core reservation (`fa822cf6` / `63a1957f`) sized the
  pool to physical cores minus one (17 instead of 18). Reverting `5ed0e8f2` or `5d734553` changed
  nothing; `-mct 18` restored prefill (2048: 526–536 t/s).
- **Solution:** without `-mct` the server takes one worker per physical core and the library puts
  the host on the workers' SMT siblings.
- **Commits:** `9004b3d0`.
- **Validation:** **Proven**: server check with a 2219-token prompt, 878 t/s prefill with 18 workers vs
  711 with 17 (maintainer notes, 2026-10-12).
- **Status:** active.

## Backports from turboderp (adapted or with a local story)

### L-012 Half-integer CPU MoE (`c42ff710`)
- **Problem:** `Swift-Qwen3.8-Flash-Next-exl3-3.25bpw_hq_ng5` (3.5 bpw experts in layers 0–11 and
  37–47) ended its turn right after `<think>` or looped under `-mcl`.
- **Root cause:** **Proven**: without `c42ff710`, CPU MoE read a 3.5 bpw trellis (last dim 56) as
  `K = 56 // 16 = 3` (`block_sparse_mlp_cpu.py` `dims_of`, `moe_cpu_host.py` `16 * K`) and decoded
  the experts to garbage with no error. The triage had filed `c42ff710` as performance work.
- **Commits:** `ed16da2e` (cherry-pick), `6be7a25f`, `bcb8260d` (`rocm_tools/cpu_moe_half_check.py`),
  `0b1fbadb`; an earlier pick on a short-lived `fix/cpu-moe-frac` branch (`4bc3f612`) was
  abandoned.
- **Validation:** **Validated**: `cpu_moe_half_check.py`, 12 comparisons at 1.5–4 bpw, native and
  swizzled, row error 1.49–1.81% vs a 4% limit (review log `cpu_moe_half.log`, 2026-10-16); 10 probe
  runs and agentic tool runs clean, 75.5% draft acceptance (maintainer notes, 2026-10-12).
- **Quick check for affected quants:** `bits_per_weight` values 1.5, 2.5 or 3.5 in
  `quantization_config.json`.
- **Status:** active.

### L-013 Backports ported into ROCm siblings
`031966be` → `eeb05195` (`exl3_moe_rdna.hip`), `45ce228e` → `422f1172`
(`quantize_tiles_kernel_rdna.hip.h`), `c74bb35b` → `c5a48604` (`rope_rdna.hip` regenerated),
`cc50bbb2` → `d0d14dc8` (multi-row GEMV tail read in three sibling headers; upstream's own RDNA
kernels had the same code). **Validated**: `hipcc_probe` on gfx1100 for each, and
`test_gemv_multirow_tail.py`. The probe compiles gfx1100 with a 90 KB LDS budget, while the real
build uses 64 KB (R-017), so the compile evidence is weaker than "ok" suggests.

### L-014 Remaining verbatim backports
41 patch-identical cherry-picks on `fix/turboderp-backports` (generator, sampler, cache, loader,
modules, architectures, conversion, CPU MoE loading and affinity, `ROCPROFILER_REGISTER_ENABLED=0`).
Full table and reasons in [UPSTREAM_BACKPORTS.md](../../rocm_patches/UPSTREAM_BACKPORTS.md).
The host-core reservation (`fa822cf6`/`63a1957f`) caused the prefill drop of L-011.

### L-019 Latent upstream fixes after v1.6.0 (PLAN F1.5)
- **Problem:** 13 turboderp fixes from v1.6.1–v1.6.3 in code the ROCm build compiles or runs as
  it is: penalty range, Gumbel batch noise, DSA top-k order, fractional trellis packing, loader
  alignment, codebook marker, sticky runtime errors, recurrent state rollback, checkpoint budget,
  GDN `beta_scale`, held-text repair.
- **Solution:** 11 `cherry-pick -x` on `fix/turboderp-backports-f15` (based on
  `fix/turboderp-backports-v163`); `c926de98` and `b0c700ce` with conflicts resolved, `09318079`
  without its test file. `0f685aa9` is not applicable (it fixes `batched_scan_replay` and the
  pool round trip of `3a8e2fb8`, neither in this tree). Table and reasons in
  [UPSTREAM_BACKPORTS.md](../../rocm_patches/UPSTREAM_BACKPORTS.md) "Applied on 2026-10-20".
- **Commits:** `194d36d2`…`e53ec9c5` (picks), `46c87e8b` (tests).
- **Validation:** **Validated**: three fork tests, 50 cases, pass on an isolated build. On the old
  code the penalty (decay 0), batch-noise and DSA cases fail, 19 of 25 allocation and 3 of 4
  budget cases fail, and the K = 5.5 frac round trip **hung the GPU** until the process was
  killed (no reset). The count_inf_nan and loader cases pass on the old kernels: RDNA tolerates
  unaligned dword loads, so those two fixes are latent here.
- **Not applied (F1.6):** `cf15c604`. This fork's GEMM and MGEMM grids never exceed one block per
  WGP; the MoE kernel's occupancy-sized grid is the remaining analogue (UPSTREAM_BACKPORTS
  "F1.6").

### L-020 Sampling failures contained per job (PLAN F5)
- **Problem:** an exception in one job's filter masks, past IDs or sampling escaped
  `Generator.iterate()`; `AsyncGenerator` latched it and every later request failed (R-003's
  generator side).
- **Solution:** `iterate_gen` records the failure per job, keeps the job's batch row for the rest
  of the round, and reaps it through `reap_failed_job` before releasing completed jobs. Device
  errors and BaseExceptions still escape. Upstream-owned file; logged in
  `rocm_patches/UPSTREAM_PY_CHANGES.md`.
- **Commits:** `c69d1cd9` on `fix/generator-sampling-containment` (based on
  `fix/turboderp-backports-f15`, whose `generator.py` matches `develop`).
- **Validation:** **Validated**: `rocm_tools/sampling_containment_check.py` on Qwen3.8-27B (hybrid,
  recurrent state), 6 of 6; the n-gram case verified 34 draft tokens in the surviving jobs. On
  the old code 5 of 6 fail, with the error latched and 3 of 32 pages and 3 of 4 state slots
  leaked. `tests/test_sampling_error_class_.py` (14 cases, no GPU).

### L-025 turboderp fixes picked on 2026-10-27 (PLAN F1.5 second group, F1.7)
- **Problem:** the second F1.5 group was triaged but not applied, and turboderp released v1.6.4
  and v1.6.5 (58 commits after `a3bfbfd0`). The fixes that apply here include a drafting job
  that could ask for pages past the end of the cache (or be refused with a long prompt), a
  sampler stack that uploaded the whole context every token for an identity penalty, tokenizer
  chunking that changed token ids around double-CRLF and special tokens, unchecked expert ids
  from a hash-routing table, and static device workspaces freed after the allocator at exit.
- **Solution:**
  - `fix/turboderp-backports-f15b` (based on `fix/turboderp-backports-f15`): six clean
    Python-only picks (`8962e94a`, `716533ae`, `a6183fc7`, `313ae53a`, `ba2feb28`,
    `9b1afa63`); conversion, FP8-source loading and tooling.
  - `fix/turboderp-backports-v165` (based on `fix/turboderp-backports-f15b`): `c72d9ad1`,
    the tokenizer series `7b336ce7` + `b470a67d` + `33435f22`, `c9a57ae8`, `350debfa`,
    `0ed2aed3`, `58abfb28`, `dc832daf`, `b8273e27`, `1407bceb`. Conflicts resolved in
    `c9a57ae8` (the `ngram.cu` hunk targets a kernel rewrite this tree does not have; the
    routing clamp also goes to `rocm/routing_rdna.hip`), `b8273e27` (`num_draft_tokens` for
    upstream's `max_draft_tokens`) and `1407bceb` (no LFM2-VL). `350debfa`'s `routing_gemm.cu`
    change is carried into the generated `rocm/routing_gemm_rdna.hip` by `gen_det_siblings.py`.
  - Two upstream messages carried AI co-author trailers (`a6183fc7`, `dc832daf`); they were
    dropped and each message says so (the rule then; since 2026-11-06 picks keep them).
  - The other 47 commits are classified in
    [UPSTREAM_BACKPORTS.md](../../rocm_patches/UPSTREAM_BACKPORTS.md) "After v1.6.3": feature and
    performance work for F7.9, a scheduling behaviour change for F8.7, multi-device fixes,
    architectures this tree does not have, CI and bumps.
- **Commits:** `4658ab54`…`732fa1fb` (F1.5 second group); `ead3eafe`…`1cc11b4a` (picks),
  `2b623239` (tests).
- **Validation:** **Validated** on `integration/2026-10-27` (`62848102`: `develop` + both branches),
  extension built in isolation (sha256 `899be34a…`):
  - fork tests: `test_job_cache_edge_.py` 10 cases (5 fail on the old code) and
    `test_latent_fixes_v165_.py` 7 cases (4 fail on the old code); upstream's
    `tests/tokenizer/` 16 and `tests/mla_query_lifetime_cpu/` pass;
  - `gate_min` tiers 1–4 PASS with the tree's package first on `PYTHONPATH` (tier 2:
    `hipcc_probe` 134/134, `gen_det_siblings --check`, WMMA 27/27);
  - Qwen3.8-27B with MTP (`-ndt 2`): chat-template answers coherent, the argmax answer
    word-for-word the 2026-10-21 one, a ten-turn conversation identical to the same script on
    the baseline; the real tokenizer's chunked encode of a 34K-character CRLF/special-token text
    equals the one-shot encode in both special-token modes;
  - `cuda_sync_active()` on ROCm: `_cuda_hasPrimaryContext` exists, reports no context before
    first use and waits for queued work.
  - Not covered: the routing clamp and the n-gram/hash-table checks need a malformed checkpoint;
    `350debfa`'s exit-time behaviour (F8.3) was not measured.

### L-026 GDN b/a GEMV in one pass for up to 16 rows (turboderp `d33d1869`, PLAN F7.9)
- **Problem:** the GatedDeltaNet b/a projection re-read its weights once per token row, so an MTP
  verify step (`-ndt 3`: four rows) paid four passes over them.
- **Solution:** `d33d1869` verbatim (`gdn.cu`, compiled as-is). It calls `exl3_fdot2` under
  `USE_ROCM`, a helper of turboderp's own ROCm backend that this tree lacks; the fork adds it to
  `rocm/hip_compat.hip.h`, on the hardware dot2 where the target has it (`v_dot2acc_f32_f16` on
  gfx1100) and two fmas otherwise.
- **Commits:** `a54dcf03` (helper), `752bb673` (pick), `05b06b65` (test); branch
  `perf/gdn-ba-gemv-rows`.
- **Validation:** **Validated**: `tests/test_gdn_ba_gemv_rows_.py` (30 cases against float64
  within upstream's bound). Qwen3.8-27B decode +3.75%, MTP +1.6–3.7%, prefill unchanged, five
  alternated runs per arm with non-overlapping ranges (UPSTREAM_BACKPORTS "Applied on 2026-10-27
  (PLAN F7.4, F7.5, F7.9)", which also says why a gain under ADR-011's 5% bar is adopted).

### L-027 CPU MoE kernel series: paired AVX512-BW kernels and two-dispatch decode (PLAN F7.4, F7.5)
- **Problem:** CPU expert offload is the decode and prefill bottleneck of Qwen3.8-Flash-Next at
  `-mcl 41`. turboderp's v1.6.1–v1.6.5 CPU kernel work (planar AVX2 layouts, split-K, two pool
  dispatches per token, L3-aware core order, paired AVX2/AVX512-BW kernels) was not in this tree.
- **Solution:** eight picks on `perf/cpu-moe-paired-avx` (based on `develop`): `cc2ebee1`,
  `145b2cac`, `77ddae2b`, `b28e19da`, `f50a86df`, `21cfd60f`, `d4117b7b`, `abdb6331`. Conflicts only
  in `moe_unswizzle.cu` (taken as upstream's) and in tests (upstream's `tests/moe_cpu/` layout and
  `testlib` are not carried; the fork's tests cover the kernel). `b28e19da` makes pinning the
  library's Linux default, which the server already forced (L-010).
- **Commits:** `373d6a3c`…`aed5f5f8`.
- **Validation:** **Validated**: `bw` bit-identical to `avx2` on 352 tier-test cases,
  `cpu_moe_half_check.py` at K 1.5–4 with the pre-series error, every `test_moe_cpu*` /
  `test_cpu_moe*` module green, a ten-turn conversation identical to the baseline. Flash-Next
  (`-mcl 41 -mct 18 -mtp -ndt 2`, 18 pinned workers, avx512-bw): prefill +29.7%, decode +8.7%,
  MTP +20.3%, acceptance unchanged.
- **Not covered:** the AVX2 planar layout runs only on CPUs without AVX-512, which this machine
  cannot exercise beyond the tier test's capped `avx2` runs.

### L-028 Host CPU mask restored after the last offload host stops (R-015)
- **Problem:** `_apply_host_affinity` confined the host process once per process; after the
  offload model was unloaded it stayed confined, and a reload with another `-mct` kept the first
  placement.
- **Solution:** live hosts are counted; the last `shutdown()` restores the pre-pin mask and
  forgets the plan. Hosts started alongside (MTP head, draft model) still share the placement.
- **Commits:** `f85f33d1` (`fix/cpu-moe-host-affinity-restore`, based on
  `fix/turboderp-backports-v165`).
- **Validation:** **Validated**: four cases in `tests/test_moe_cpu_host_affinity_.py` (last
  shutdown restores, reload replans, an unstarted host is not counted, a restore failure is
  reported).

### L-029 Top-P includes the token that crosses P (turboderp `8048567a`, `7b3e6898`; PLAN F8.7)
- **Problem:** this tree's top-P kept tokens while the cumulative mass stayed at or below P, so the
  token whose probability crosses P was dropped (with every token tied with it); the convention of
  transformers and llama.cpp is the smallest set whose mass reaches P, the crossing token included.
- **Solution:** `8048567a` (top-K: tokens 32 nats or more below the max are not ordered; docstring
  on ties) then `7b3e6898` (the crossing token kept, ties at the cutoff kept and down-weighted
  together), on `fix/turboderp-sampling-conventions` (based on `fix/turboderp-backports-v165`).
  `sampling_fused.cu` is compiled as-is. Upstream's change to `test_sampler.py` applies to this
  tree's copy; its `tests/kernels/sampling/test_fused_sampler.py` is carried as
  `tests/test_fused_sampler_.py` with its helper module, the 30 empty-input cases skipped (they
  need `347e80c7`, whose policy this tree lacks: a zero-row launch ends the process here).
- **Commits:** `8c05abfb`, `0b2190ca`, `0250fb04`, plus the skip.
- **Validation:** **Validated** on an isolated build: `test_fused_sampler_.py` 247 passed (63 of
  them fail on the old kernel), `test_sampler.py` 157, the fork's sampling tests green; Qwen3.8-27B
  chat with the default sampler coherent, ten turns identical to the baseline. Behaviour change:
  with top-P set, one more token (the crossing one) stays eligible.
- **Not taken (F8.7):** `3ef546ea` (YaRN scale): the served Qwen3.8 models use `rope_type:
  default`. `b0d0d368` / `2ece09d1` (fair prefill/decode scheduling): changes concurrent latency,
  left for a server that serves several users.

### L-030 turboderp v1.6.6 fixes; split-registry order (turboderp `394e4d8b`, #573; PLAN F1.8)
- **Problem:** with `--moe_cpu_split` and `--mtp` the MTP head, which shares the main model's config
  and loads first, put its split layer first in `infer_params.moe_cpu_swap_modules`. The first entry
  counts the steps of the dynamic-placement sweep, so the sweep counted the head's draft forwards (N
  per step, none in the verify forward) instead of decode steps.
- **Solution:** the registry half of `394e4d8b`: `register_split_module` keeps "text" modules first,
  in load order (`fix/cpu-moe-split-registry-order`). The rest of that commit reworks promote-on-miss,
  which this tree lacks. Alongside, four clean picks on `fix/turboderp-backports-v166`: `8e96f7a2`
  (`malloc_trim()` per expert block in conversion), `a90ce4a5` (DS4 chat template), `07eff46a` and
  `76f54161` (tooling). The rest of `cdc785db..bd1f5191` is classified in `UPSTREAM_BACKPORTS.md`.
- **Commits:** `1c6e7d7f`; `e53d6700`, `216f401c`, `27db3348`, `3eec552f`.
- **Validation:** **Validated**: `tests/test_split_registry_order_.py` (3 cases; the old code has no
  such function, so they cannot run there), CPU MoE modules of tier 3 green. Not run live with
  `-mcs -mtp` on a model.

### L-031 Loop detector replaced (turboderp `805caee9`; PLAN F8.7)
- **Problem:** upstream rewrote loop detection: no fixed window, primed with the prompt so that
  transcribing distinct prompt items is not a loop, kept across requeues; `stop_on_loop` takes a
  bool or a dict and treats the old `(window_size, min_reps)` tuple as `True`. Taken alone, the
  server's `-lw N -lmr M` would have kept parsing while N and M stopped meaning anything.
- **Solution:** `805caee9` + `a0932069` (its test) on `fix/turboderp-loop-detect`; `exl3_server`
  now passes a bool (`-lw` above 0 turns it on, `-lmr` is ignored), with the help text and both
  READMEs saying what the detector waits for. Off by default in the server, as before. `chat.py`
  takes upstream's change: always on, `-lw`/`-lmr` gone.
- **Commits:** `bda909f5`, `a8eafdfa`, `351831ce`.
- **Validation:** **Validated**: upstream's test 8/8; on Qwen3.8-27B a greedy raw-completion loop ended
  with `loop_detected` at 1030 new tokens and ran to the 2000-token cap with the detector off; a
  60-line numbered list and a 480-token story finished on their stop token with it on. Behaviour
  change: the detector fires much later than a 300-token window (1024 tokens of exact repetition,
  8192 tokens and 8 copies of near repetition).

### L-032 Paged prefill tile pick ignored the kv split (turboderp `89c35cea`, from `dev`)
- **Problem:** `paged_attn_triton_prefill` caches its tile pick per launch constant, and the kv split
  was not one: the split kernel (`IS_SPLIT`) is compiled separately and can need more shared memory,
  so a pick made on an unsplit chunk (short kv range) could be reused for a later split chunk of the
  same prompt and fail to launch.
- **Solution:** upstream's fix, picked early from `turboderp/dev` with the conflict resolved
  (`fix/turboderp-paged-split-pick`): `kv_splits(block_m)` out of `prepare()`, and the pick key
  gains the split flag of each candidate q tile.
- **Commits:** `7ca0e884`.
- **Validation:** **Validated**, latent here: on gfx1100 the split and unsplit footprints are equal
  at the served head dims (EXL3_TRITON_SMEM_DEBUG: 32768 B for hd 256 with `-cq 6`, 65536 B for
  hd 256 fp16 at 128x32), and a 12k-token prefill in 1024-token chunks on Qwen3.8-27B `-cq 6`
  launched every chunk with and without the fix. `tests/test_paged_prefill_split_pick_.py` (2
  cases, GPU) fails on the old key; `test_triton_paged_hdpad.py` and `test_triton_paged_overflow.py`
  61 passed.

### L-033 Server: load-time chunk size follows `-pcs` (VRAM)
- **Problem:** the server left model_init's `-chunk_size` at its 4096 default and only raised it to
  `-pcs`. The load's autosplit measuring forward and `Model.warmup`'s longest pass run at that size,
  and their transient peak stays reserved in torch's pool for the server's lifetime, while the
  Generator never runs a forward longer than `-pcs` (1024 in the served configurations).
- **Root cause:** **Proven** by a VRAM census (maintainer notes, `rocm_exl3-work-2026-11-06/vram`):
  after the load, 1.25-1.31 GiB of torch's pool was reserved but unallocated on both served models,
  and the load's peak (`max_memory_allocated`) sat 0.65-0.70 GiB above the steady state;
  `-chunk_size 1024` removed most of it.
- **Solution:** without `-chunk_size` the server uses `-pcs` (`load_chunk_size`); an explicit value
  below `-pcs` is still raised to it.
- **Commits:** `87d8e3c6` (`fix/server-load-chunk-size`, based on `develop`).
- **Validation:** **Validated** on the real server with the served flags (`server_vram.sh`, one
  69k-token request each), old behaviour forced with `-chunk_size 4096`:
  Qwen3.8-27B (`-vision -cs 128000 -cq 6 -pcs 1024 -mtp -ndt 3 -dds`) free after warmup 1894 to
  2768 MiB, device peak in the request 19.19 to 18.59 GiB; Qwen3.8-Flash-Next (`... -mcl 41 -mtp
  -ndt 2`) 2465 to 3205 MiB, 18.28 to 17.55 GiB. Flash-Next census at 100k tokens: prefill 478
  vs 480 t/s, decode 39.4 vs 38.7 t/s (one run each). `test_load_chunk_size.py` (3 cases).
  The smaller load chunk exposed L-035 on gpt-oss (a layout-dependent read past the input).
- **Related, a setting, not a change:** `-ambs` (server default 4) is also the recurrent-state
  slot count of the cache. Qwen3.8-27B with the flags above at `-ambs 1`: 5280 MiB free after
  warmup instead of 2768, device peak 16.05 GiB instead of 18.59; three concurrent requests all
  completed, one after the other (3.6, 6.4, 8.5 s). The default stays: it decides how many requests
  run at once.
- **Where the freed VRAM is not worth spending:** Qwen3.8-Flash-Next `-cs 128000 -cq 6 -mtp -ndt 2`,
  3 alternated runs per arm (`run_mcl.sh`, medians): `-mcl 41` 15.32 GiB after load, prefill 3356,
  decode 29.73, MTP 42.9 t/s; `-mcl 40` 16.20 GiB, 3406, 30.03, 42.4; `-mcl 39` 17.07 GiB, 3441
  (+2.5%), 30.32 (+2.0%), 43.6 (+1.5%). Each layer moved back to the GPU costs ~0.88 GiB for ~1%,
  so `-mcl 41` stays the served setting.
- **Status:** active.

### L-034 Server: empty allocator segments released after warmup (VRAM)
- **Problem:** after the load and the warmup the caching allocator still held whole segments with
  nothing in them (VRAM census: 0.33 GiB on Qwen3.8-Flash-Next and 0.34 GiB on Qwen3.8-27B after
  the load, with L-033 in place).
- **Solution:** `release_cached_vram()` (`gc.collect()`, `torch.cuda.empty_cache()`) between warmup
  and the headroom check; skipped with expandable segments on, where `empty_cache()` fails on ROCm
  once a model is resident (R-013). Segments that hold any live block stay.
- **Commits:** `70be0a05` (`fix/server-release-after-warmup`, based on `develop`).
- **Validation:** **Validated** on the real server with the served flags (`server_vram.sh`, one
  69k-token request), against L-033 alone: Qwen3.8-27B free after warmup 2768 to 3044 MiB, idle
  device use 17.92 to 17.56 GiB, request peak 18.59 to 18.50 GiB; Qwen3.8-Flash-Next 3205 to 3551
  MiB, 17.55 to 17.12 GiB, 17.55 to 17.46 GiB. The prefill transients take back most of what is
  released, so the gain is mostly at idle.
- **Status:** active.

### L-035 gpt-oss decoded to garbage through the ROCm MoE decode route
- **Problem:** gpt-oss-120b (`-mcl 26`) answered with word salad on the server and in the library
  (greedy chat generation, `max_batch_size 1`); prefill-only paths were correct. Found by the
  2026-11-10 sweep of the maintainer's other EXL3 models (TESTING).
- **Root cause:** **Proven.** rocm_py replaces `BC_BlockSparseMLP.run_bszN` (bsz 1..8 decode) with
  layer A's per-token `exl3_mgemm` route (C-012, `88d40eb7`). The route covers what upstream's
  quantized fast paths cover (`support_quant_paths`: no per-expert biases, silu/gelu or gateless
  relu2, unpadded dims). Since `58d4d732` upstream's `run_bszN` also takes gpt-oss (swiglu_oai,
  biases, hidden 2880 padded to 2944), and the route has none of the three: it reads the unpadded
  input at the padded width, so the result depends on whatever follows the input in memory.
  Layer 26 against the dense per-expert path: relative error 38 with a 1024-token load chunk, 1.8
  with 4096 (same input, repeatable). L-033 (load chunk follows `-pcs`) changed the allocator
  layout and turned a quietly wrong decode into garbage; it did not cause it.
- **Solution:** `_forward_mgemm_route` hides `bc` when `support_quant_paths` is False, so those
  modules decode through the dense per-expert path, the one upstream runs for them at every other
  batch size. Models the route covers are unchanged.
- **Commits:** `437a26d1` (`fix/rocm-moe-decode-unsupported`, based on `develop`).
- **Validation:** **Validated.** `rocm_tools/moe_decode_route_check.py` (new) replays recorded
  decode inputs of every GPU MoE layer at bsz 1-3 against the dense path: old code FAIL (rel err
  5.5 at bsz 1, shape error at bsz 2); fixed, gpt-oss 10 layers, 0 failures; Laguna-S-2.1 (silu,
  route still taken) 12 layers, 0 failures, rel err ~7e-4. Library greedy output identical with
  load chunk 1024 and 4096, and coherent (analysis then final channel). Server, `-mcl 26`: prefill
  674 / 671 t/s, decode 22.7 / 22.8 t/s, 19.4k-token prompt 751 / 22.0 t/s, 4786 MiB free after
  warmup, peak 16.75 GiB (Tabby on the upstream checkout: 21.9 t/s decode).
- **Status:** active.

### L-036 Server: OpenAI Harmony (gpt-oss) output and history
- **Problem:** on gpt-oss the server returned every Harmony header and the whole analysis channel in
  `content`. Tool calls were never returned as `tool_calls` (finish `stop` even at `<|call|>`). A
  client that sends the assistant content back, as the bundled WebUI does, got HTTP 400 on the next
  turn: the template refuses `<|channel|>` markup in history. Other history defects:
  `reasoning_content` ignored, so the analysis before a tool call was lost; a second tool call's
  result attributed to the first function; a second leading system message dropped; a literal
  `</think>` split out of an answer. Found by the 2026-11-10 sweep (TESTING); reproduced on the CPU
  through the real template.
- **Root cause:** the server parsed only `<think>` and `<tool_call>`. Harmony structures the whole
  response as messages (`<|start|>{header}<|message|>{body}<|end|>`, channels analysis /
  commentary / final, recipients for tool calls), and the gpt-oss template reads reasoning from
  `thinking`, one call per message, and only `messages[0]` as instructions.
- **Solution:** plan of record [../plans/harmony-integration.md](../plans/harmony-integration.md).
  - **`rocm_tools/exl3_server/harmony.py`** (no torch): detection from the vocabulary and the
    template, and an incremental parser over the job's chunks. Control tokens are recognized by
    token piece and id, so markup the model writes as text stays text. Analysis goes to
    `reasoning_content`, final and preambles to `content`, `functions.X` (declared) to `tool_calls`.
  - **`ChatOutput`:** one output interface for both formats. The parser always runs on Harmony;
    `reasoning_format "none"` keeps the analysis, with its markup, in the content. Harmony chat
    jobs decode with special tokens, so the job's UTF-8 repair cannot drop control tokens.
  - **Thinking budget and `/control`:** they inject
    `<|end|><|start|>assistant<|channel|>final<|message|>`, only in an analysis body.
  - **`messages.py` history:** `thinking`, raw output split back, multi-call messages interleaved
    with their results, leading system/developer merged.
  - **Request and CLI:** `continue_final_message` on `thinking`; `-chf/--chat_format`; `-rf`
    default `auto` on Harmony (maintainer decision, `none` elsewhere); `reasoning_effort` request
    field; `/props` `chat_format`.
  - **Other server changes:** DRY breakers include the control tokens; stop strings with control
    text are refused; `<|return|>`/`<|call|>` are ensured as stop tokens.
  - **WebUI proxy:** whitelists `reasoning_effort`.
- **Commits:** `e76191ca` (parser), `02a24b2b` (history), `f2fe11df` (server), `6891e21b` (live check), `2718a532` (docs), branch `feat/server-harmony`.
- **Validation:** **Validated.** CPU:
  - `test_harmony.py` 30: every token-boundary chunking, with pieces and ids only;
  - `test_chat_output.py` 13: a golden replay of the plain path recorded from the old code,
    byte-identical; Harmony cases; load-time resolution; `/props`; the stop check;
  - `test_messages.py` 21;
  - `test_harmony_template.py` 8: defects D1–D6 through the real template;
  - gate tier 1 PASS.

  GPU, gpt-oss-120b `-mcl 26`:
  - `rocm_tools/harmony_live_check.py`: parser = token-id oracle on 8 cases;
  - API matrix 24/24: stream and non-stream, 3-turn history raw and with `reasoning_content`,
    tool round trip, budget, control, `continue_final_message`, `-rf none`, n=2;
  - decode 22.92 t/s on the final code (22.7 before).

  Laguna-S-2.1 and Muse-Glimmer: detected as plain, outputs as before. After the merge, with the
  package reinstalled: the WebUI in a headless browser (`exl3_webui/tests/real-browser.mjs`, new)
  showed two turns with reasoning and a browser tool call, with no markup; `real-smoke.mjs` passed.

  Qwen3.8-27B `-mtp`, alternated against `develop`:
  - same answers and tool arguments;
  - same draft acceptance;
  - decode 66.87/66.78 vs 66.80/66.82 t/s.

  An independent review of the diff, with 60k fuzzed sequences, led to the M1–M3 and L2–L8 fixes
  (plan §13).
- **Limits:** KNOWN_ISSUES "Harmony (gpt-oss) on `exl3_server`".
- **Status:** active.

### L-037 Server: Muse-Glimmer output and history; exact injection tracking
- **Problem:** two issues.
  - Muse-Glimmer-30B uses its own recipient format, not Harmony. On it the server returned
    ` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...` in `content`, with no
    reasoning and no tool calls. A client resending that content put the markup into the prompt as
    real control tokens.
  - L-036's review finding L1: when the end of reasoning was injected (thinking budget,
    `/control`) after the model had already opened its answer, the injected header started a
    second answer message, and the answer gained a blank-line break.
- **Root cause:**
  - The server knew Harmony only.
  - The injected tokens equal the model's own by id. They differ only by position: they are the
    samples right after every token sampled at the injection (`Job.new_tokens` + `rq_new_tokens`;
    `constrain_output_now` queues them first), and the server receives output a few tokens late.
- **Solution:** plan of record [../plans/glimmer-and-injection.md](../plans/glimmer-and-injection.md).
  - **`harmony.py`:** `MessageFormat` descriptors (`HARMONY`, `GLIMMER`) and one `MessageParser`
    (L-036's `HarmonyParser`, generalized). The Glimmer descriptor routes `to=self` to reasoning,
    `to=user` to the answer and `to=TOOL` to ATEM tool calls (`<atem:invoke>`, values typed by the
    tool's schema).
  - **`ChatOutput`:** records the injection's sample window around `constrain_output_now` and marks
    the injected tokens per chunk. The parser drops injected tokens that land in an open answer,
    and the pending state ends when the window is received.
  - **Server:** state `msg_format` + `control_ids`; `-chf glimmer`; per-format effort variable
    (`reasoning_strength`), continuation field, stop-string check and turn-end tokens.
  - **`messages.py`:** Glimmer history.
  - **`harmony_live_check.py`:** both formats.
- **Commits:** `db2066da` (formats, parser), `7abb1ba2` (server), `cb09b718` (history), `74be9b37` (live check), `7a9d43e4` (docs), branch `feat/server-glimmer`.
- **Validation:** **Validated.**
  - **CPU:**
    - `test_harmony.py` 34 (L-036's 30 unchanged, plus tracked injection);
    - `test_glimmer.py` 18, every chunking;
    - `test_chat_output.py` 17: plain golden still byte-identical; Glimmer end to end;
      injection window through a counting job on both formats, including a window that ends
      inside a chunk;
    - `test_messages.py` 22;
    - `test_glimmer_template.py` 4, real Muse-Glimmer template: raw history clean, tool round
      trip, continuation, `reasoning_strength`.
  - **GPU, Muse-Glimmer-30B `-cs 16384`:**
    - live check: parser = token-id oracle on 8 cases (2 tool calls ending at `<|eot|>`);
    - API matrix 24/24 (budget cut at 49 tokens, control at 24, tool round trip, three-turn raw
      history, n=2);
    - decode 42.95 t/s (43.3 on 2026-11-10 before).
  - **GPU, gpt-oss-120b:** live check 8/8, API matrix 24/24, decode 22.98 t/s.
- **Review:** an independent review compared the old and new parsers on 60k random Harmony sequences
  (0 differences) and checked the window against the library: `iterate()` is synchronous on the
  event loop, and each sample pairs the forced token with the counter, drafts included, so the
  window is exact. Fixed after it:
  - a trimmed Glimmer history (`to=self...` without the leading space) lost its reasoning;
  - a Glimmer call cut by `max_tokens` came back as a call (possibly missing parameters); it is now
    content;
  - namespaced recipients (`to=tool.function`) were not calls;
  - a held call closed by the model's own `<|eom|>` was dropped;
  - the window's end inside a multi-token chunk was found one chunk late;
  - a cut header leaked `<|start|>assistant`;
  - Glimmer text next to tool calls was lost from history;
  - the live-check oracle reused the parser's tables.

  Recorded in KNOWN_ISSUES and not fixed here: `["string", "null"]` parameters converted to numbers
  (`tool_calls.py`, also the Qwen path; fixed in L-038).
- **Status:** active.

### L-038 Server: fixes from the 2026-11-11 audit of L-036/L-037
- **Problem:** an independent audit of `develop` `8ff8c347` (report kept outside the repository, in
  the maintainer's work-log folder `rocm_exl3-work-2026-11-11/`, with an addendum from a second
  check) found three defects, each reproduced without a GPU:
  - **A1 (high):** a tool call that the model opened while an injected end of reasoning was pending
    (held), and that the injected `<|eom|>`/`<|end|>` then cut, came back as `tool_calls` when the
    chunk holding that end went through the job's UTF-8 repair (the model cut inside a multi-byte
    character). The call was missing the parameter the injection cut, or had none.
  - **A2 (medium):** history answers that start with `to=` or `<|start|>` reached the next prompt
    empty ("to=example is an ordinary assignment"), and answers quoting raw output lost the markup.
    Before L-036 they passed through unchanged.
  - **A3 (medium):** a parameter typed `["string", "null"]` with the text `12345` came back as the
    number 12345 (Qwen XML and Glimmer ATEM calls; KNOWN_ISSUES since L-037).
- **Root cause:**
  - A1: after a UTF-8 repair a chunk's pieces no longer add up to its text, and `split_events()`
    fell back to id-ordered matching that marked every event as the model's own. `_close()` read
    "not injected" as "the model's own end" and returned the held call.
  - A2: `MessageFormat.looks_like()` took a leading header or a header anywhere as raw output, and
    `parse_history()` dropped whatever did not parse as messages.
  - A3: `_convert()` returned the parsed JSON without checking its type against the declared ones.
- **Solution:**
  - **A1, `harmony.py`:** the fallback gives the k-th matched control the k-th control token's mark
    (the repair changes characters, never which token a control is), and a text run its tokens'
    mark when they agree. Marks that cannot be lined up with the ids give an unknown provenance
    (`None`), which `_close()` never takes as the model's own end. A model token right after the
    injected run ends the injection, as `ChatOutput`'s split does for chunks it can split.
  - **A2, `harmony.py`:** recognition before transformation. The whole text must be a run of
    messages (`_whole_messages`): each header fits the format's header syntax and ends at
    `<|message|>`, with only whitespace between messages. It may open inside a body closed by a
    message end (a reasoning field stored with markup) and end in a cut header. Anything else
    stays verbatim.
  - **A3, `tool_calls.py`:** with string among the declared types, the text becomes another value
    only when its JSON is a declared non-string type; otherwise it stays verbatim. True/False/None
    spellings only when string is not declared; bool is not an integer. Fixed in the shared helper,
    so both the Qwen and the Glimmer paths change.
- **Commits:** `163a658e` (A1), `1d7e1058` (A2), `ccc0cece` (A3), branch
  `fix/server-format-robustness` (based on `develop`).
- **Validation:** **Validated** (CPU; no GPU run, the changes are in the server's Python parsing).
  - The new tests fail on the old code and pass on the new:
    - `test_glimmer.py` 22 (+4: provenance across the repair, unknown marks, the model's own end
      still kept, an injection landing in the answer inside a repaired chunk, fallback event marks,
      nullable string);
    - `test_chat_output.py` 18 (+1: the audit's reproducer through `ChatOutput`, streaming and not);
    - `test_messages.py` 23 (+1: 11 texts kept verbatim in content and reasoning, on both
      formats; raw output, whole and cut, still split);
    - `test_tool_calls.py` 18 (+1: a 28-case union-type matrix, `anyOf`/`oneOf`, whole and
      streamed Qwen calls).
  - Unchanged and passing: `test_harmony.py` 34, both template tests (8 and 4), the other server
    scripts, the WebUI node tests 25/25.
  - The header syntax accepts every assistant message the real gpt-oss and Muse-Glimmer templates
    render (reasoning, answer and tool call messages).
- **B2 (2026-11-27): closed, not reachable.** The audit asked for an integrated test forcing a
  requeue while the injection drains. A server job cannot requeue: a job requeues only past its
  `max_rq_tokens` budget, `make_job` passes none, and the default budget (`max_new_tokens + 1 +`
  the draft window, `rq_margin` = the window) is never exceeded before the job ends at
  `max_new_tokens`. The other mechanism that moves sample positions, a banned-string rewind, cannot
  cross an injection either: `constrain_output_now()` accepts the held text and drops the rewind
  checkpoint. `test_job_contract.py` (3 tests) pins both facts; a mutated `make_job` with
  `max_rq_tokens = 512` fails it.
- **Not done:** a live run on the GPU.
- **Status:** active.

### L-039 turboderp v1.6.7 picks; long-prompt tokenizer cuts (turboderp `51040b65`, `641c26f8`, from `dev`; PLAN F1.9)
- **Problem:** in a long conversation the server re-prefilled most of the prompt at every turn
  when the text held a whitespace-only line (an indented blank line in pasted code). A chat-shaped
  80k-character prompt on Qwen3.8-27B reused 7955 of its 32697 tokens on the next turn, so about
  25k tokens were prefilled again.
- **Root cause:** inputs past 32768 characters are cut at newline runs about every 16k characters
  and encoded as one parallel batch. A cut after `"\n"` inside `"\n    \n"` (one token to the Qwen
  tokenizers) gives ids that differ from the whole text's. The cut points move as the prompt
  grows, so the prefix cache stops matching at the first bad cut. The per-tokenizer probe text
  (#564) could not foresee every whitespace kind. Present in v1.6.7 too; fixed on `turboderp/dev`.
- **Solution:** upstream's fix, picked early: each candidate cut is checked on a 256-character
  window of its own text and dropped if the window's ids change; `641c26f8` adds a whitespace
  guard. With them: `43263f24` (QSA selection weights released on unload) and `0c325eff`
  (`chat.py` aggregate t/s). Triage of the rest: `UPSTREAM_BACKPORTS.md` "After v1.6.6".
- **Commits:** `5792057d`, `5c050c33`, `318679b4` (upstream's tools moved to the flat `tests/`),
  `2067ec89`, `a3cf3cbf`; branch `fix/turboderp-backports-v167` (based on `develop`).
- **Validation:** **Validated** (CPU; the change is tokenization only, no GPU run).
  - `tests/tokenizer/test_chunking.py` (upstream's, extended by the pick) and
    `test_tokenizer_decode_specials.py`: 97 passed.
  - `tests/chunk_cut_fuzz.py` on Qwen3.8-27B, Muse-Glimmer-30B and Mistral-Small-4: 0 of the
    corpus disagree.
  - `tests/bench_chunk.py` on Qwen3.8-27B, 32k and 128k tokens: `--traps` 25164 and 118868
    mismatched ids before, 0 after; encode time 43-56 ms at 128k before and after.
  - Server-shaped reproducer (chat template text, `encode_special_tokens=True`, one more turn):
    prefix reused 7955/32697 before, 32695/32696 after. Scripts and outputs in the work-log folder
    `rocm_exl3-work-2026-11-27/tokenizer/`.
  - Not run: `43263f24` on a QSA model (none on disk); it is one attribute reset in `unload()`.
  - The package reinstalled for it rebuilt the extension (`13e4d909…`, system headers changed);
    that build, with L-040, was validated on the GPU and installed the same day (L-040).

### L-040 MGEMM expert-range filtering bounded to its staging arrays (turboderp `4bd49462`; PLAN F1.9)
- **Problem:** with expert-range filtering (`min_index >= 0`, the CPU-split expert maps of `-mcs`),
  a routed bundle of more than 128 slots made `exl3_mgemm` write past two device arrays.
- **Root cause:** the cooperative kernel stages the filtered indices and weights in
  `v_indices`/`v_weights[128]`, written up to `max(bszm_in, bszm_out)` with no bound check. The RDNA
  mgemv routes decline bundles past 128 slots, so such a bundle reaches the cooperative kernel. The
  RDNA sibling (`rocm/quant/exl3_gemm_rdna.hip`, which the ROCm build compiles instead of
  `exl3_gemm.cu`) has the same arrays as upstream's.
- **Solution:** upstream's host-side check, ported to the sibling: range filtering past 128 slots is
  refused with an error. Upstream's test adapted to this binding as
  `tests/test_mgemm_range_filter_bound_.py`.
- **Commits:** `7311de93`; branch `fix/rocm-mgemm-range-filter-bound`, merged at `dbe7b2ba`.
- **Validation:** **Validated** on gfx1100 (TESTING "GPU round, 2026-11-27").
  - The test 2/2 (1 and 16 tokens): 128 slots match the per-expert GEMMs, 144 are refused, the
    device stays usable. Not run against the old extension, where it would overrun on the GPU.
  - `gate_min --tiers 234` PASS on the rebuilt extension; served Qwen3.8-27B config A/B against
    the previous extension: no difference (within 0.11%, same MTP acceptance).
  - Not run: a `-mcs` model reaching more than 128 slots (none on disk that runs safely).

### L-041 WebUI: fixes from the 2026-12-01 review (Codex, `docs/changes/reviews.md`)
- **Problem:** five defects in `rocm_tools/exl3_webui` found by the 2026-12-01 review of `develop`
  (`5dc04e71`):
  - with `--mcp-proxy`, a navigation to `/cors-proxy?url=…` (a pasted link) rendered remote HTML
    as a page of the UI origin, whose script could call `/tools` and, when enabled, the shell;
  - a hard link inside `--tools-root` let `write_file` change a file whose other name is outside it
    (reproduced by the reviewer);
  - a catastrophic `grep_search` pattern from the model (`^(a+)+$` on 35 `a` and `!`) blocked the
    event loop, and every other request with it;
  - a truncated shell output looked complete in the stream (the marker was only in the
    non-stream answer);
  - the real-browser test passed without the history resending `reasoning_content`, which the
    README promises.
- **Solution:** the proxy refuses navigations (`Sec-Fetch-Mode: navigate`, or a destination other
  than `empty`) and sends `Content-Security-Policy: sandbox`, `nosniff` and `attachment` on proxied
  responses, for browsers without `Sec-Fetch-*` too; `write_file`/`edit_file` refuse a file with
  more than one hard link (reading stays allowed); `grep_search` matches in a worker thread that is
  ended at a 20 s deadline; the stream ends with `[output truncated]` like the plain answer; the
  test asserts the resent reasoning.
- **Commits:** `789f9e30`; branch `fix/webui-review-2026-12-01`.
- **Validation:** **Validated**: `node --test tests/server.test.mjs tests/tools.test.mjs` 27/27 on
  2026-12-01 (two new tests, two extended). Against the previous `server.mjs`/`tools.mjs` the new
  checks fail (proxy, stream marker, hard link) and the grep test hangs until the runner's timeout.
  Not run: the browser suites (`browser.mjs`, `real-browser.mjs`) and a real browser following a
  pasted proxy link.
- **Risks / limits:** the tools root guards against paths the model gets wrong. A process that swaps
  a checked directory for a link between the check and the open (review finding 3) is out of
  scope: with `exec_shell_command` enabled, as in the maintainer's served config, nothing is
  confined anyway. L-007's "confined to `--tools-root`" reads with this limit.
- **Re-check (2026-12-01):** the reviewer confirmed the five fixes and found that a failing grep
  worker answered as a search with 0 matches (e.g. a host started with `--input-type=module`,
  inherited by the worker). The worker now gets `execArgv: []` and any failure or early exit is an
  error (`0bc09c87`); `node --test` server + tools 28/28, the new test fails on the previous
  `tools.mjs`.
- **Status:** active.

### L-042 Server and Python fixes from the 2026-12-01 review (R-020..R-027 and two more)
- **Problem:** the 2026-12-01 review of `develop` (`5dc04e71`) found, in the server: R-020..R-027
  (`docs/changes/reviews.md`); in the Python changes: a fatal `rocm_py` patch failure that stopped
  being fatal on a repeat `apply()`, and a stop string that leaked back into the completion when
  the final emit repaired a character split across held pieces (`"\ufffdSTOP"` → `"STOP"` in the
  text; the repair came from upstream `7c2f08db`).
- **Solution:**
  - R-020: device errors in prefill and page allocation propagate like those of sampling
    (`_is_job_local_error`); the server then exits with code 3 after a 2 s grace, for a supervisor
    to restart it clean (maintainer's decision); `-kof` keeps the previous 503 behaviour;
  - R-021/R-025: `n` in 1..`-maxn` (default 16), `max_tokens` and `max_completion_tokens` >= 1,
    checked before any job exists; `max_completion_tokens=0` no longer dropped by `or`; empty
    prompts refused;
  - R-022: late Harmony system/developer messages are appended to the opening instructions,
    marked as sent later (maintainer's decision);
  - R-023: a failure while building `ChatOutput` cancels the jobs already enqueued;
  - R-024: a single tool call's result is matched by id like several calls';
  - R-026/R-027: usage sums all choices; with `include_usage`, a final chunk with `choices: []`;
  - `rocm_py.apply()` raises the fatal failure again on repeat calls; `repair_held_text()` cuts the
    repaired text at the stop string again.
- **Commits:** `811d16ab` (Python), `80d3bbd2` (server, generator); branch
  `fix/server-python-review-2026-12-01`.
- **Validation:** **Validated** on CPU: `rocm_tools/exl3_server/test_review_2026_12_01.py` 15/15
  (14 fail on the previous code), `tests/test_review_2026_12_01_.py` 2/2 (both fail on the
  previous code); the server's CPU suites (Harmony, Glimmer, messages, chat output, tool calls,
  reasoning, props, DRY) 146/147 in one run, the failure being `test_dry_ranges`, which fails the
  same way on `develop` in that order (it reads `state.args` fields that `test_chat_output` leaves
  out; it passes alone). Not run: anything on the GPU, so the R-020 path (a real device error in
  prefill) is checked by reading only.
- **Re-check (2026-12-01):** the reviewer confirmed R-020..R-027 and the two Python fixes, and
  found two Harmony edges, now refused with 400: an image in a system/developer message whose
  instructions have to be merged (it vanished from the prompt while still counted; gpt-oss reads
  no images), and two tool results for one `tool_call_id`. Accepted limit: no global cap on
  pending jobs across requests (`-maxn` bounds one request); a single-user server.
- **GPU smoke (2026-12-01):** Qwen3.8-27B 3.00 bpw with the maintainer's served flags (`-vision
  -cs 128000 -pcs 1024 -cq 6 -ambs 1 -mcl 41 -mtp -ndt 2 -dds`) on gfx1100: 11/11 checks (chat,
  `n=2` with summed usage, stream with the final usage chunk, the four refused counts, empty
  prompt, completions `n=2`, `/health` ok before and after); MTP drafts accepted; no amdgpu
  fault in the kernel log. Script and log in the maintainer's work folder
  (`rocm_exl3-work-2026-12-01/`). The R-020 path itself (a real device error in prefill) was not
  provoked.
- **Status:** active.

### L-043 Qwen4-35B-A3B support (RowTable, quantized embeddings, 128-D n-gram, fp32 routing, Qwen4 arch, FLA 3.8)
- **Problem:** Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`, quantized with exllamav3 1.6.9)
  could not load on this fork: its checkpoint uses a 128-D hashed n-gram table (the fork hardcoded
  `ROW_DIM = 160` in `ngram_embedding.py` and `ngram.cu`), trellis+Hadamard quantized
  `embed_tokens` (`.trellis` + `.signs`, K=6), `router_dtype = torch.float` on 256-expert
  `BlockSparseMLP`, and `partial_rotary_factor = 0.25` (`PASS = 192` non-power-of-two pass-through
  lanes in QSA pooling).
- **Solution:** three focused topic branches based on `fix/turboderp-backports-v167` (avoiding
  unrelated DeepSeek-V4.1 and HYV4-Flash architectures):
  - **`feat/row-table-and-ngram-dim`** (`9cc35080`..`6a530b12`): backported `a4ef8836` (`RowTable`,
    `TableEmbedding`, generalized `ngram.cu` up to `MAX_RING_DIM = 256` with Walsh-Hadamard
    rotation; compiles as-is on ROCm, <= 1.3 KB LDS), `a70e8d9c`, `b30145cf`, `8b0a7b50`, the
    remaining `c9a57ae8` `head` clamp in `ngram.cu`, the minimal `head_dim` generalization from
    `3e9ead26` in `ngram_embedding.py`, and `rocm_py/ngram_lock.py` support for `RowTable`
    (`m.table.stores`).
  - **`fix/rocm-fp32-routing`** (`77f0b397`..`3bd062eb`): backported `494edd29` and `a7126b7f`
    (fp32 router projection + `routing_std_topk_kernel<S>` + `ext.hgemm` fp32 prefill path for
    `bsz > 64`), ported to `rocm/routing_rdna.hip` (ADR-001; `rocm/hgemm_rdna.hip` already supports
    fp32 outputs).
  - **`fix/turboderp-backports-v170`** (`45c5227c`..`e1883481`): backported `3843db68` (Qwen4
    architectures + `PS_W`/`ps_ok` masks in `qsa_triton.py`), `14f23418` (`qwen4` chat template),
    `f7e6a55c` (literal control tokens #669), `5980e873` (FLA Triton 3.8.0 `K`/`V` autotune keys),
    and `933d91dd` (generated page colliding with pending prefill page). The `f7e6a55c` pick
    (`b34a1f3c`) keeps its upstream author (Qlunee, #669) and `Co-authored-by: turboderp` trailer.
  - **`fix/qwen4-mtp-flat-norm`** (`8b4c749a`): partial backport of upstream `180bd976` (v1.7.1),
    `qwen4_exp_mtp.py` hunk only: `Qwen4ExpMTPInputLayer` normalizes the trunk's pre-collapse
    stream stack as one flat RMS over `hc_mult * hidden_size` (it was per stream; Codex checked it
    against `GemmaRMSNorm` over the flattened width: max error 0, the old formula differed in
    45,936 of 49,152 elements). The `GatedResidual` `export_state` deferral of the same commit
    feeds DFlash2 drafters, not MTP, and needs `link_sites`/`next_site` (`366463dc`): left out.
  - **`fix/qwen4-review-r2`** (`92a90a7c`..`ef0a5a46`): fixes from review rounds 2–6 (below):
    rank-2 shards on every `RowTable` load path; staging sets never left held without an owner
    (`_make_room`/`_take_pin` split, upload event recorded on failure also with `synced=True`,
    set retired when the event cannot be recorded); `ngram_lock` rolls back exactly the ranges it
    locked, on any failure; `exllamav3/util/sigint.py` `defer_sigint()` defers Ctrl+C across the
    two acquire-and-record steps; `routing_std_logits` requires exactly `num_experts` bias/scale
    values (both backends); `ngram_hash_cpu` checks its output buffers; empty unquantized
    `TableEmbedding.decode` keeps its dtype. `tests/test_qwen4_review_r2_.py`: 22 cases.
- **Review (`bancada`, `rocm-exl3-qwen4-rev`, `gpt-6.2-astra/high`):** round 1 found two real P1
  generator bugs (sampling containment `sampled is None` crashing `prefetch_tokens` in
  `generator.py`, and missing `self.pipeline_flush()` from `933d91dd` in `job.py`) plus six P2
  and one P3 robustness items (`TableEmbedding` `U == 0` in mixed multimodal batches, `RowTable`
  staging rollback and shard validation, `ngram.cu` / `routing_rdna.hip` input/contiguity/device
  checks, `ngram_lock` pre-validation, Linux-only test import). All nine were fixed with direct
  regression tests. Intentionally left out: `convert.py` / `quantize_rdna.hip` 128-D PLE
  conversion from source (conversion is untested on RDNA) and `/e --think` in `examples/chat.py`
  (example script only; the pick adapts `chat.py` to `prompt_format.thinktag()`, since this tree
  has no `inject_thinktag()`). The first attempt at round 2 hit the Codex usage quota, and the
  branches had already been merged into `develop`; the fixes from the later rounds landed on top
  through their own branches.
  Round 2 (on `8b4c749a`) confirmed both P1 fixes and approved the MTP backport, and found six P2
  and one P3 gaps in the round-1 fixes (`RowTable` rank and failure-path ownership, `ngram_lock`
  rollback on interrupts, bias/scale sizes, `ngram_hash_cpu` outputs, empty-decode dtype).
  Rounds 3–5 found recovery gaps in those fixes themselves (a failed `mlock` could undo an earlier
  lock of the process; Ctrl+C windows between taking a resource and recording its owner;
  `defer_sigint` with a C-installed handler, `SIG_DFL` and repeated signals; a wait inside the
  deferred block). Round 6 approved `92a90a7c..849910e1` with no P0–P2 (one P3 test-only note,
  applied in `ef0a5a46`).
- **Validation** (gfx1100; work-log folders `rocm_exl3-work-2026-12-07/fork-qwen4/` and
  `rocm_exl3-work-2026-12-07/verificacao/`):
  - Before review round 2: `check_exclude_sync.py` (190 sources, 0 disagreements),
    `check_private_info.py` clean, `hipcc_probe.sh` ok on gfx1100 and gfx1201; `gate_min.sh`
    tiers 1–4 PASS on `9537d83a`, the pre-review integration commit (no longer on any branch);
    a live 256K run (below) on an extension built before the round-1 native fixes.
  - `gate_min.sh` tiers 1–4 PASS on `8b4c749a` (round-1 fixes + MTP backport, installed
    extension built from the same C++), through the bancada job `rocm-exl3-gate`.
  - Round 2–6 fixes: isolated build `build/iso-r2` (C++ of `bea42c13`, unchanged since):
    54/54 in `test_qwen4_review_r2_.py`, `test_row_table_and_ngram_dim_.py`,
    `test_routing_std_f32_.py`, `test_job_page_collision_.py`, `test_ext_routing_.py`. Every new
    case was checked to fail on the code it guards against.
  - `gate_min.sh` tiers 1–4 PASS on the final `develop` (`28324c55`, merges of both branches) with
    the extension built from it and installed (sha256 `17ac80b3…`), through `rocm-exl3-gate`.
  - Live Qwen4-35B-A3B 5.13bpw, same server config on all four (`-vision -cs 262144 -cq 6 -mcl 21
    -mtp -ndt 2 -dds`, Alibaba sampling; bancada job `rocm-exl3-qwen4-ab`, 3 prompts × (1 greedy
    + 2 sampled) × 1024 tokens, then a 246,794-token needle): official v1.7.0 / official v1.7.1 /
    this fork before / after the MTP fix. MTP acceptance, greedy: 0.637 / 0.638 / 0.628 / 0.625;
    sampled: 0.553 / 0.597 / 0.586 / 0.603 (6 requests each, noisy): the flat-norm fix shows no
    measurable acceptance change on this checkpoint. VRAM free after warmup: 2471 / 2305 / 1138 /
    1272 MiB: **this fork leaves about 1.2 GiB less VRAM free than official at the same settings**
    (2026-12-07 earlier: 1209 vs 2588 MiB), cause not yet located. Needle found on 1.7.1 and both
    fork builds, no OOM. Decode/prefill t/s of that run are not comparable: the desktop was in
    interactive use during it (earlier figures of 64–67 vs 59–60 t/s compared different prompts
    and lengths).
  - Speed, idle desktop, same job on the final install (`28324c55`), run twice in opposite order
    (A B C, then C B A): decode with Alibaba sampling 69.2 / 68.5 t/s on official v1.7.0,
    50.7 / 52.0 on official v1.7.1, **76.0 / 72.8 on this fork** (greedy: 71.3 / 72.2, 53.7 / 53.1,
    79.2 / 77.3); prefill at 246,794 tokens 2063 / 2092, 2128 / 2126, 2001 / 2069 t/s. VRAM free
    after warmup 2608 / 2422 / 1292 MiB. MTP acceptance within run-to-run noise of each other
    (0.57–0.65). So with `-mcl 21` the fork decodes about 8% faster than v1.7.0 and leaves about
    1.3 GiB less VRAM; v1.7.1 decodes about 25% slower than v1.7.0 here (not investigated; it
    reworked the CPU MoE dispatch, `7419e47d`/`168729ed`, which `-mcl 21` leans on).
  - Final install, live: 9 prompts + 246K needle found, no errors (`rocm-exl3-qwen4-final`).
- **Status:** active.

### L-044 VRAM: recurrent history sized by -ndt, GatedResidual up table released, opt-in fp16 GDN state
- **Problem:** at the same settings (Qwen4-35B-A3B 5.13bpw, `-vision -cs 262144 -cq 6 -mcl 21 -mtp -ndt 2`) this
  fork left about 1.3 GiB less VRAM free than official exllamav3 v1.7.0 (L-043). A census with
  `util.memory.vram_accounting()` in both engines (same load and server warmup) put the whole 1315 MiB on two
  items: the GatedDeltaNet recurrent state, +950 MiB (fp32, `max_history + 1` states per slot, with
  `max_history` taken from the MTP head's `default_draft_size` of 4 even at `-ndt 2`; upstream keeps one fp16
  state per slot plus the replay inputs since `3a8e2fb8`/`02446529`), and two fp16 tables per `GatedResidual`
  site that upstream does not keep, +651 MiB (`up_h`, 324 MiB, and the norm-folded `fn_h`, 329 MiB; upstream
  releases `up_h` behind its tiled int8 path and dropped `fn_h` in `366463dc`).
- **Solution:**
  - **`fix/gdn-history-ndt`:** `model_init.cache_max_history()` sizes the history by the draft length the
    `Generator` resolves (`-ndt` when given, else the drafter's default; n-gram: `-ndt` when given, else 4); the
    `Generator` refuses a recurrent cache with less history than its draft (upstream v1.7.0's check) and a
    negative `-ndt`; `eval/longctx.py` passes `-ndt` to its `Generator`; `rocm_tools/bench_mtp.py` sizes its
    cache the same way. Qwen4 at `-ndt 2`: 3 states per slot instead of 5, −480 MiB.
  - **`fix/gr-up-from-upx`:** `rocm_py` releases `GatedResidual.up_h` after `_prepare` where its prefill branch
    (`_gr_mix_rdna`) serves every R above `FUSED_MAX_R`, and that branch rebuilds the table from `upx_h` (the same
    values repacked for the fused decode pair; an exact, transient 4 MiB copy per site). Outputs are bit-identical.
    `_require_source_weights` also checks `up_h`, so `get_tensors`/`_mix_ref`/`tp_export` refuse a released table
    with the guard's message. Conversion keeps it; `EXL3_ROCM_GR_KEEP_UP=1` restores the old behaviour. −324 MiB.
  - **`fix/gdn-state-fp16`:** upstream `b87823e6` picked verbatim (opt-in fp16 GDN state: kernels templated on the
    state type, rewind and checkpoints by element size, fp32 scan in chunked prefill) and exposed as `-rs16`
    (`model_init`, so also the server). Not the default: see the quality numbers below. `02446529` (fp16 by default,
    `-rs32`) was written on top of `3a8e2fb8` (re-advance instead of history) and does not apply here.
    `bench/gate_min.sh` deselects the out-of-memory 2047/2049-token cases in both dtypes.
- **Not done:** `fn_h` (329 MiB) stays: dropping it needs the decode kernel to apply the norm weight itself
  (`366463dc`, a change to `rocm/hc_mix_rdna.hip`); the re-advance rework (`3a8e2fb8` and followers) is a larger
  port of code the fork has diverged on.
- **Review:** Antigravity (`gemini-4-neon-high`, plan mode; the Codex quota ran out that day), two rounds. Round 1:
  no high findings; fixed the stale gate deselect ids, the source-weight guard, `eval/longctx.py`, `bench_mtp.py`
  and test coverage; two upstream-verbatim items (a bool dtype snapshot in the graph replay guard, a `config = None`
  dereference) left as they are (no bf16 state and no graphs on ROCm; TP passes the dtype explicitly). Round 2
  confirmed the fixes and those two decisions; its three low findings (an agreement test that did not go through
  the `Generator`, `bench_mtp.py` still over-sizing, fp16 coverage outside the kernel) were fixed.
- **Validation** (gfx1100; work-log folder `rocm_exl3-work-2026-12-09/`, subfolders `vram-census/`,
  `ab-gdn-hist/`, `gdn-fp16/`, `ab-vram-b2/`):
  - CPU: `tests/test_cache_max_history_.py` 13/13 (fails on the previous code). GPU: `tests/test_gr_up_release_rocm_.py`
    5/5 (4 + 1 skipped with `EXL3_ROCM_GR_KEEP_UP=1`); `tests/test_gdn_state_fp16_.py` 11/11;
    `test_gated_delta_rule.py` (device patched to `cuda:0`) 35 passed, the four failures being the known
    out-of-memory 2047/2049 cases in both dtypes; recurrent/GDN fork tests 73/73.
  - Census after warmup, history fix alone: 18711 vs 19171 MiB device use (−460 MiB), GDN state 720 vs 1200 MiB.
  - A/B, history fix alone vs the installed `develop` (5 alternating rounds, greedy, `-mcl 21`): decode without MTP
    58.28 vs 58.31 t/s (median paired difference 0.00%, range ±0.24%), with MTP 79.12 vs 79.05 t/s (−0.8%,
    −2.9..+3.3%, acceptance noise). The extra history bought no speed.
  - A/B, official v1.7.0 (O) / this change in fp32 (P) / with `-rs16` (H), 4 rotating rounds, `-mcl 21`: VRAM free
    after warmup with MTP 2608 / 2118 / 2452 MiB (1292 before this change); decode with MTP 72.8 / 79.2 / 79.3 t/s
    (+8.3% and +9.3% over official, paired medians), without MTP 54.9 / 58.4 / 58.7 t/s (+6.3%, +6.9%). With MTP
    and `-rs16` the fork is 156 MiB from official's free VRAM and 9% faster.
  - fp16 state quality, 128K tokens of natural text, 4 windows × 32 greedy tokens, KL against an fp32 run:
    Qwen4-35B-A3B (`-mcl 21 -cq 6`) step-0 KL 0.00045 against 0.00046 between two fp32 runs (the CPU MoE path is not
    bit-reproducible run to run): not measurable. Qwen3.8-27B (`-cq 4`, deterministic: fp32 vs fp32 KL 0) step-0
    KL 0.0042 mean, 0.0027 over the common steps, top-1 0.961: about what a cq6 → cq4 cache costs on that model
    (0.00046 → 0.0063, 2026-11-06). Hence opt-in.
  - Observation, not caused by this change: greedy outputs of the served Qwen4 differ from run to run with
    `-mcl 21` in both arms (with and without MTP).
- **Status:** active.

## Documentation and process

### L-015 Contributor documentation and local paths
`b5b186e0`, `0c7acb06`, `8b773548`, `cc6cadf4` (`-asnf` hides a VRAM overflow), `33416269`,
`f62499bb`, `6aefe660` (CLAUDE.md); `37677bd4` (local paths after the 2026-10-08 reformat;
generalised on 2026-10-21, L-024);
`46d24f0e`, `3b686838`, `6be7a25f` (UPSTREAM_BACKPORTS); `6996194c`, `0b1fbadb` (README diff-surface
notes).

### L-016 Work that is not on `develop`
- `feat/hwlog` (`192e2a4c`, "rocm_tools: hwlog.sh, sensor and board-alarm log") and doc commit
  `adf6ae5f` were merged into `develop` on 2026-10-11 and dropped by a reset to `origin/develop` on
  2026-10-12 at the maintainer's request. Since 2026-10-20 they are kept as the annotated tags
  `archive/feat-hwlog` and `archive/feat-hwlog-docs` (pushed to `origin`).
- `backup/feat-exl3-server-webui-2026-10-05`: pre-rewrite version of `feat/exl3-server-webui`;
  8 of 10 commits are patch-equivalent to `develop`, the other two were split or moved
  (`ec743d5c` → `afb5cc73`/`4777529c`/`310c69b5`/`3c8f635f`; `1efd343f` → `d8395ae0` +
  `fix/rocm-hip-graphs-default`). Nothing found missing.
- `upstream/rdna4` `b5151ad0` (CarouselAether, gfx12 WMMA) is not merged anywhere (C-010).

### L-017 Portable minimum gate (`bench/gate_min.sh`)
- **Problem:** `run_gates.sh`, `regress.sh` and the WMMA gate source the original maintainer's
  `exlproject/` and build for gfx1151, so no gate ran here (R-016, PLAN F0.4).
- **Solution:** `bench/gate_min.sh` runs TESTING tiers 1–4 with nothing machine-specific: repo and
  Python discovered, arch from `rocminfo`, models as `-m`. Tests run from a scratch copy
  (`cuda:N` → `cuda:0`, FakeSTC fixes), one pytest module per process with a timeout; a known
  flake counts only if it passes when rerun alone; the two GDN 2047/2049 history cases are
  deselected (OOM in `assert_close`). Logs: `env.txt`, one per step, `summary.txt`.
- **Commits:** `f6908c4b`, `fd91a051` on `feat/gate-min`.
- **Validation:** **Validated** on `develop` `dc7776c9`: reproduces the 2026-10-17 per-module counts
  (TESTING "Results of 2026-10-20").
- **Limits:** no WMMA golden comparison and no `mgemv_check` (F6.2, DS4 model).

### L-018 WebUI browser test: API-key step raced the mock
- **Problem:** `tests/browser.mjs` failed at "API key entry and authenticated generation" on every
  Brave run and on 1 in 4 Chromium runs: the last logged chat request was the previous step's.
- **Cause:** the test asserted on the mock's request log as soon as Regenerate was visible, before
  the authenticated request was logged.
- **Solution:** poll for it (`expect.poll`, as elsewhere in the test).
- **Commits:** `e10edd30` on `fix/webui-browser-auth-race` (based on `feat/exl3-server-webui`).
- **Validation:** **Validated**: 6/6 Brave runs and `gate_min.sh --tiers 1 --browser` pass.

### L-021 Test infrastructure (PLAN F6)
- **WMMA golden on gfx1100 (F6.2):** the gate refused any arch but gfx1151. On gfx1100 its math
  check passes all 27 cases, and a `--record` run gives bit-identical output for every case. The
  golden's arch line now lists the archs verified (`gfx1151 gfx1100`); `gate_min.sh` tier 2 builds
  and runs the gate. `build_wmma_gate.sh` no longer defaults to the original maintainer's scratch
  path. Commits `83f45be6` (`feat/f6-test-infra`), `b852365e` (`feat/gate-min`).
- **DSv4 compressor state (F6.3):** `tests/test_dsv4_compressor_state_.py` builds
  `DSV4Compressor` with in-memory projections, so the chunked-vs-whole check of
  `test_dsv4_state.py` runs without its uncommitted HF helper. 13 cases; four mutations of
  `DSV4CompressorState` fail 6 to 11 of them. Commit `d7537407`.
- **Allocator (F6.4):** R-013's cause proven, a stock PyTorch bug (see reviews.md R-013). Fixed
  on 2026-10-21 (L-022).
- **CI (F6.5):** `.github/workflows/fork-checks.yml` runs the det-sibling check, the new
  `rocm_tools/check_exclude_sync.py` (ROCM_EXCLUDE vs the probe regex, 181 sources), the
  torch-free server tests and the WebUI node tests on `develop` and its pull requests. Every step
  passed locally in a fresh venv; not yet run on GitHub (the branch is not pushed). Commit
  `17494b4f`.

### L-022 Expandable segments off on ROCm (R-013)
- **Problem:** with PyTorch's expandable segments on (the inherited exllamav3 default), stock
  PyTorch on ROCm fails `empty_cache()` after `.item()` on freed memory, and after an
  out-of-memory leaves part of the segment unbacked, so later allocations read back zeros. The
  generator and server keep running after an inference-time out-of-memory.
- **Solution:** upstream's own default, `da7983bc` (allocator hunk only): on a HIP torch
  exllamav3 does not enable them. `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` opts in.
- **Cost:** about 530 MB of VRAM on the served Qwen3.8-Flash-Next config, no measurable speed
  change (reviews.md R-013 has the A/B).
- **Commits:** `886794a9` and `83d9b478` (review fixes to the test and tool) on
  `fix/rocm-expandable-segments-off` (based on `main`); `e97a6ce4` on
  `fix/server-allocator-note` (based on `feat/exl3-server-webui`), the `load_vision` note.
- **Validation:** **Validated**: `tests/test_rocm_allocator_default_.py` (4 cases; the default and
  the inert switch fail on the old code); `rocm_tools/expandable_oom_check.py` 3/4 bad on, 0/4 off.

### L-023 Server VRAM headroom check (R-019)
- **Problem:** with expandable segments on, a server whose autosplit left 14–30 MiB free after
  warmup answered every request with garbage and no error, and `/health` said `ok`.
- **Solution:** after warmup the server prints the driver-free VRAM per GPU, warns below 256 MiB
  (`EXL3_SERVER_MIN_FREE_VRAM_MB`, 0 disables), and refuses to start when expandable segments are
  on under ROCm.
- **Commits:** `c875e974` and `3ee39855` (review fixes: only the GPUs in use, the allocator
  setting read directly, the variable validated before the load, the `-no_warmup` label) on
  `fix/server-vram-headroom` (based on `feat/exl3-server-webui`).
- **Validation:** **Validated**: `rocm_tools/exl3_server/test_headroom.py` (10 cases; the old code
  lacks the check); the garbage config is refused at startup (135 MiB free), the served config
  starts with 1187 MiB free.

### L-024 No personal data in tracked files (PLAN F9)
- **Problem:** tracked files named the maintainer's home, data disk, projects folder and llama.cpp
  checkout (`CLAUDE.md`, the server and WebUI READMEs, `prepare.sh`'s default, several fork docs),
  and the fork's commits carried a personal e-mail address.
- **Solution:**
  - placeholders in the examples (`/path/to/models`, `/caminho/do/projeto`, the repository root);
    `prepare.sh` takes the llama.cpp checkout from its argument, `LLAMA_CPP_DIR` or `~/llama.cpp`
    and says so when that is not the top of a checkout holding the pinned revision;
  - the docs name the review and work-log folders only as "outside the repository";
  - machine notes move to a gitignored `CLAUDE.local.md` (Claude Code's documented place for
    personal project instructions); `CLAUDE.md` stays tracked, as the project's shared
    instructions;
  - `rocm_tools/check_private_info.py`, run by CI, rejects home and mount paths outside upstream's
    public conventions (`/home/carousel/`, `/mnt/str/`, `/mnt/models/`, `/mnt/temp/`) and e-mail
    addresses at personal providers outside the upstream calibration data;
  - commits use the GitHub noreply address (`71328281+Pablo-Aguiar@users.noreply.github.com`,
    repo-local git config). The fork's 250 own commits (everything not reachable from `main`,
    `upstream/*`, `turboderp/*` or the release tags) were rewritten to it with `git filter-repo
    --mailmap`, author and committer e-mail only: trees, parents, names and dates verified equal
    for all 250, `main` and the upstream tags unchanged (their GitHub signatures stay valid). Fork
    commit hashes cited in these records were remapped in the same step (233 citations). A
    second, message-only pass removed what the metadata still carried: the AI co-author trailer
    on one commit (the rule then was not to credit AI tools in commits; reversed on 2026-11-06, see
    `docs/fork/DEVELOPMENT.md` "AI co-authors") and the workstation paths in
    two commit messages. 101 commits changed hash again and 57 citations followed. Files in older
    commits keep the paths they had; rewriting their trees was not worth it for paths that are
    not secrets.
- **Justified entries that stay:** `/home/carousel/...` in CarouselAether's `bench/` scripts and
  `bench/regress_ref/ref.json` (upstream-owned, already public; TOOLS.md lists them); turboderp's
  `/mnt/str/...` example paths; e-mail-like strings inside the upstream calibration text; the
  maintainer's GitHub identity (`Pablo-Aguiar`) as the owner of `origin`.
- **Not covered by the check:** home-relative paths (`~/...`; most are generic), commit metadata.
- **Validation:** **Validated**: `rocm_tools/check_private_info.py` clean on `develop` and its
  `--self-test` (13 cases).

### L-045 Native ROCm and Hy4-flash

- **Status.** Experimental on `feat/modernizacao-172`. The service and release branches use their existing builds.
- **Base.** Integrate turboderp v1.7.2 (`896a4f12`) over `develop` (`b5536591`). Use the package,
  native HIP sources, source selector and build system from the tag together. The old Python patch
  layer and hand-maintained kernel replacements belong to the legacy line. The CI comparison pins the
  selector, build script and registry to the audited tag. Review that baseline on each update.
- **Build.** Use a fresh Python 3.14 environment with the ROCm 10 development SDK, torch 2.13
  for gfx1100, setuptools, wheel and ninja. Set `ROCM_HOME` and `ROCM_PATH` to the SDK root.
  Build on disk in a disposable copy of the candidate (torch generates files next to the sources).
  Run `PYTORCH_ROCM_ARCH=gfx1100 python setup.py egg_info --tag-build=+rocmexl3.3 bdist_wheel`
  in that environment. Install the resulting wheel outside the checkout. Verify the distribution
  version, loaded extension, architecture registry and the Python package directory before serving.
- **Server.** Apply the MIT-licensed standalone server changes from `0ff8db7` through `8f68d229`
  (Pablo Aguiar, based on CarouselAether's server). Reconcile the fork's request limits,
  cancellation, multiple choices, final usage event, Harmony history and fatal-exit policy.
  The SSE response owns cancellation until its iterator starts. Recovery is opt-in and requires
  successful shutdown of the previous generator. DDS rejects non-finite confidence values in
  sequential and block drafting (L-004). The Hy4 template, reasoning and native tool tags use `hy4.py`.
- **Checks.** Run the server's plain-script tests independently, and run
  `test_review_2026_12_01.py` with pytest. Tier 1 checks that each required script reports passes. Exercise full-cache Hy4-flash text generation,
  prefix reuse, streaming, disconnect and a subsequent request. Keep circular MLA experimental.
  Remaining work includes downstream patch review and the four-model release matrix.
- **Validated on gfx1100, 2026-12-13.** 81 installed registry entries matched the tag.
  The CPU run passed 273 server checks and four draft-confidence cases. Hy4-flash B3
  generated text with and without MTP. Both profiles streamed, cancelled and served another
  request. With MTP and DDS the second long prompt reused 40,565 of 40,582 tokens and both
  archive codes matched. The worker and server loaded the same extension. The memory tracker
  warned about one shared segment on each shutdown. Both names disappeared after cleanup.
  Per-job sampling error containment (L-020) was still missing at this milestone.

### L-046 Restore per-job sampling containment on v1.7.2
- **Problem.** The engine update dropped L-020. A sampler or filter error in the middle
  request reached all three consumers and poisoned the next request. The failed async run
  retained three of 32 cache pages and three of four recurrent slots.
- **Solution.** Preserve one row per decoding job through batched readback and serial draft
  verification. Skip failed jobs in the sparse head, confidence updates and recurrent carry.
  Immediately on failure, restore the valid prefix length and discard speculative writes
  before the next request can adopt a page hash published in this round. Keep shared prefix references.
  Reap each failed job once before releasing completed jobs. Device faults and non-finite
  forward logits still escape because a shared cache may be compromised.
- **Tests.** `tests/test_sampling_error_class_.py` and `tests/test_sampling_containment_cpu_.py`
  exercise the classifier and row ordering. The fork's CPU tests use the tag's `nogpu`
  marker. Generator stubs model the current draft budget, pipeline and paired state.
  On gfx1100 with Qwen3.8-27B the previous six-scenario check failed five cases on
  `00b28b8a`. The extended `rocm_tools/sampling_containment_check.py` passed seven of
  seven including the n-gram filter case. Both failures occurred at the second position of
  a four-token window with three active requests. The classifier follows explicit causes
  and implicit exception contexts. `tests/test_sampling_failed_pages.py` covers page boundaries, shared pages and
  cache salts. Real DFlash and multi-device inference still need testing.

### L-047 Check text constraints on the final token
- **Problem.** The length limit and filter completion flushed text before checking stop
  and banned strings. A banned character split across several tokens could leave a partial
  byte sequence in the response after rollback.
- **Solution.** Preserve special stop-token precedence. Decode held pieces together and
  resolve complete strings before emitting the final event. A completed stop string cuts
  the text at the marker. A completed ban on the final token suppresses the offending
  span and ends the job, avoiding an unbounded resampling loop. With budget left, the
  existing retry mechanism applies. Track the held character from its first token so the
  sequence, filter and probability buffers rewind together.
- **Tests.** `tests/test_terminal_strings.py` covers terminal and nonterminal sampling,
  filters, requeue at the limit, page boundaries and UTF-8. The CPU API harness checked
  80 responses across the native, text and chat endpoints with and without streaming.
  It found 40 exposed markers at the limit before the fix and none afterwards. A further
  72 checks used the Hy4 tokenizer with prescribed samples.
- **Limits.** A ban coinciding with filter completion can leave truncated structured
  output even though the event keeps the original end reason. The native token list
  retains sampled stop IDs as before. Nonterminal requeues under banned strings are
  handled in L-049. This evidence covers text generation only.

### L-048 Isolate errors during filter activation and scheduling
- **Problem.** A filter raising during attach, reset or background worker selection
  could stop every consumer of an asynchronous generator.
- **Solution.** Activate before claiming batch and cache resources. Charge fairness
  skips only after a successful start. Use the sampling error classifier for
  filter scheduling, drain outstanding filter work and keep each failed row in
  place through the round. Device failures still terminate the generator.
- **Tests.** `tests/test_filter_activation.py` exercises both admission orders,
  recurrent and plain caches, worker selection, outstanding futures and fatal
  errors. The external async reproduction checks both the neighboring request
  and a subsequent request on the same generator. All 43 new CPU checks passed.
  On gfx1100 the Qwen3.8-27B run passed all seven L-020 scenarios and three
  additional async cases for attach, reset and background worker selection.
- **Limits.** Applications must retire the generator after a fatal error. Filter
  callbacks must return or raise so outstanding work can be joined.

### L-049 Keep banned-string checks across a requeue and defer page publication
- **Problem.** A token at the requeue boundary bypassed banned-string matching, and
  carrying a partial match or split UTF-8 character into the next segment's prompt
  made it impossible to rewind (AUD-23). Independently, completing a cache page on a
  token still pending a banned-string check could publish and deduplicate onto a
  neighboring job's shared page before a rewind truncated it (256 to 255) or cleared
  an unreferenced cached page with the same hash; settling a pending split-character
  hold (`settle_checkpoint`) could also expose that page or drop finalized deferred
  pages on partial advance (`j < last`).
- **Solution.** Under active banned strings, decide nonterminal requeues after text
  checks: clean tokens requeue immediately, while an open partial match or split
  UTF-8 character stays in the current segment using a bounded reserve
  (`min(reserve, spare, remaining)`) and checking room for the next forward pass plus
  a full draft window (`segment_has_room`). When room runs out, rewind the whole hold
  (after adopting repaired UTF-8 text for `suppressed_text`) so no unprotected partial
  prefix is emitted and resampling excludes the hold's opening token; a rewind and a
  requeue never consume the same draft window. Hold pages completed by an unchecked
  token in `unchecked_pages` (checked before `checkpoint["offset"] > 0`), publish
  `deferred_pages` before `unchecked_pages` on EOS/requeue, and publish finalized
  `deferred_pages` when `settle_checkpoint` advances past a completed page. After any
  non-terminal rewind (direct match or `hold()` fallback), restored `held_*` buffers
  still pass through stop-string checking before deciding whether to emit, so a held
  partial stop-string prefix is preserved with its metadata across resamples. Without
  banned strings, page-aligned scheduling and allocation are unchanged.
- **Tests.** `tests/test_requeue_strings.py` (153 cases) and
  `tests/test_terminal_strings.py` (131 cases) cover page boundaries, split UTF-8,
  adversarial fallback resamples, shared and cached pages, `stop_token` hash chaining,
  partial `settle_checkpoint` advances, metadata (`return_probs`, `return_top_tokens`,
  `return_logits`), multi-segment filter replay, MTP margin and bounded reserves (284
  CPU checks passed; 19 regression checks failed against the pre-review draft). On the
  desktop executor: 455 fork + 116 upstream CPU cases, 36 audit checks, 8/8 concurrent
  shared-page checks, 630/630 boundary combinations (234 requeues, 0 errors; 38
  differences on `e451f0af`), 80 API + 72 Hy4 tokenizer cases, Tier 1 server + WebUI
  PASS, and 10/10 Qwen3.8-27B GPU scenarios with 0 kernel alerts. Cross-reviewed and
  approved by Claude Opus 5.5 (`high`, `exl3-m3-rev23-claude2`).
- **Limits.** A deferred hold can delay a requeue past the aligned recurrent/MTP
  checkpoint boundary, missing exact stash reuse on the next segment. Calling
  `set_banned_strings()` mid-segment on a job queued without banned strings carries no
  hold reserve until the next requeue, so holds at the boundary are suppressed more
  aggressively (without leaking). Live GPU verification with `Generator.iterate()` and
  real MTP drafting (`Qwen3.8-27B`, `-mtp -ndt 3`, `recurrent_checkpoint_interval=256`,
  `max_rq_tokens=256`) passed in M4 (3 requeues, 88 banned-string rewinds, 322 holds,
  0 leaks, page table and recurrent slots intact across follow-up, prefix reuse and
  mid-generation cancel; work-log `rocm_exl3-work-2026-12-13/modernizacao/m4/`).

### L-050 Guard recurrent slot ownership, idle flushes, and constructor validation
- **Problem.** After closing or superseding a `Generator` / `AsyncGenerator` over a
  reused `Cache`, a late `cancel()`, `clear_queue()`, `idle_work()` or direct
  `state.free()` from the retired owner could return a recurrent slot already
  reassigned to the replacement owner (duplicating `free_list` entries and colliding
  active slots, AUD-17) or flush overwritten VRAM pages to the disk tier. In addition,
  `Generator.__init__` incremented `cache.owner_serial` before validating
  `num_draft_tokens`, `max_chunk_size`, `max_history`, `disk_cache_dir`, checkpoint
  intervals and `draft_confidence`, invalidating a live owner on a rejected
  construction (AUD-18, AUD-20).
- **Solution.** Stamp each allocated recurrent state in `Cache` with a generation
  incremented by `reset_states()`, and make `Cache.release_state()` idempotent and
  generation-checked. Add `Generator._owns_cache()` (covering `cache` and
  `draft_cache`) and `_closed` guards in `cancel()`, `clear_queue()`, `enqueue()`,
  `iterate()`, `has_idle_work()`, `flush_cache_to_disk()` and `close()`; make `close()`
  release every remaining resource even if an earlier step raises and leave a
  replacement generator's `model.pipeline` intact. Guard `AsyncGenerator.cancel()` on
  `not self._closed` while still waking parked consumers (AUD-14). Validate
  `num_draft_tokens >= 0`, `max_chunk_size >= PAGE_SIZE`, `draft_cache is not cache`,
  `disk_cache_dir`, `max_history`, positive page-aligned checkpoint intervals, and
  `draft_confidence` (rejecting `draft_cache is cache` even when `draft_model is None`)
  before claiming ownership, clean up partially allocated host resources if a later
  constructor step fails, run `_flush_to_disk_inner()` under `@torch.inference_mode()`
  so `close()` outside inference mode can flush inference-mode CPU cache slots, and
  clear `draft_sample_pinned` in `close()`.
- **Tests.** `tests/test_cache_slot_ownership.py` (11 CPU cases: late cancel,
  `clear_queue`, double release, async close + replacement + consumer wake-up, fatal
  error, failed constructors, `draft_cache` ownership, superseded idle flush, partial
  `close()` error): 11/11 passed (7/8 initial cases failed on `16f9edec`; fatal-error
  control passed on both). Full CPU generator suite: 579 passed, 0 failed. Cross-
  reviewed and approved by Claude Opus 5.5 (`high`, `exl3-m3-rev-aud17`), whose P2/P3
  suggestions (`has_idle_work`, `draft_confidence`, `draft_cache is not cache`,
  partial-init/close cleanup) were applied and covered by tests.
- **Limits.** `Generator.close()` drops remaining jobs without returning their
  recurrent slots to `cache.free_list` (a replacement `Generator` calls
  `cache.reset_states()` automatically; callers reusing a `Cache` directly without a
  new `Generator` must call `cache.reset_states()` first).

### L-051 Port L-043 RowTable, TableEmbedding, and host-lock interrupt hardening
- **Problem.** On the native v1.7.2 base, `TableEmbedding.decode()` crashed with a
  zero-element reshape error on mixed multimodal batches containing an image-only row
  (`U == 0`); `RowTable` lacked 2D shard shape/dtype validation, Ctrl+C (`SIGINT`)
  protection around staging-set ownership, upload-event recording on decode/upload
  failures, and multi-handle C++ gather draining on error or `SIGINT` in
  `_retire_decode`, `_gather_rows`, `_gather_rows_async`, `prefetch_decode`, and
  `lookup`; and `util.memory.lock_host_tensors()` / `RowTable.open(..., lock=True)`
  lacked `SIGINT` rollback for partially locked ranges.
- **Solution.** Restored `exllamav3/util/sigint.py` (`defer_sigint`); added `U == 0` /
  `ids.numel() == 0` guards in `TableEmbedding` (`exllamav3/modules/embedding.py`);
  added 2D shard and shape/dtype assertions, `_make_room`/`_take_pin` split preserving
  v1.7.2's `_decode_pending`, `_wait_handles`/`_drain_handles` with pop-before-wait
  semantics and `failed`-entry draining, `defer_sigint()` around staging-set,
  `ngram_gather_start_cpu`, `_gather_rows` handle handoff (with `finally` draining),
  and host-lock ownership transitions, invalidate and drain failed `_decode_pending`
  entries in `_retire_decode()` on concurrent short-read + `SIGINT`, and record upload
  events (or retire unguarded pins) on failure paths in `exllamav3/modules/row_table.py`; added
  `defer_sigint()` + `BaseException` rollback to `lock_host_tensors()` in
  `exllamav3/util/memory.py`. Adapted `tests/test_qwen4_review_r2_.py` and
  `tests/test_row_table_and_ngram_dim_.py` to native `memory.lock_host_tensors`,
  `RowTable.open(lock=True)` and unmodified upstream C++.
- **Tests.** GPU desktop run (`rocm-exl3-m3c-l043`): `tests/test_qwen4_review_r2_.py`
  25/25, `tests/test_row_table_and_ngram_dim_.py` 12/12,
  `tests/modules/embedding/test_row_table_tp_export.py` 12 passed (2 skipped on low
  `RLIMIT_MEMLOCK`), `tests/modules/embedding/test_embedding_table.py` 64/64,
  `tests/test_cache_slot_ownership.py` 11/11. Cross-reviewed and approved by Claude
  Opus 5.5 (`high`, `exl3-m3-rev-l043`), whose P2-1 (`defer_sigint` around
  `ngram_gather_start_cpu` + `handles.append`) and P3-1 (`failed` flag on concurrent
  short-read + `SIGINT`) suggestions were applied and re-tested.
- **Limits.** Upstream C++ (`exllamav3/exllamav3_ext/`) remains unmodified to keep the
  native 190-TU build identical to `896a4f12`: `routing_std_logits` checks only dim 0
  of `bias`/`per_expert_scale` (not 1D rank) and `ngram_dequant` does not assert
  cross-device `out` mismatch (Python callers allocate `out` on `rows.device`).
