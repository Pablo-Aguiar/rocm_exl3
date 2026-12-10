# Backports from turboderp-org/exllamav3 after v1.5.3

This fork tracks CarouselAether/rocm_exl3, which sits on turboderp's v1.5.3. Turboderp's
`master` has moved on: 131 commits as of `151539c` (2026-10-07), released as v1.5.4 and v1.6.0.
v1.6.0 also brings turboderp's own ROCm backend, which folds in this fork's RDNA work under a
different layout. This file records which of those commits this fork carries and why the rest
were left out. It was triaged on 2026-10-10 against CarouselAether `main` at `5226de5`.

**Triage state:**

| Range | Triaged | Section |
|---|---|---|
| `v1.5.3..151539c` (v1.6.0) | 2026-10-10 | Applied / Not applied below |
| `151539c..a3bfbfd0` (v1.6.3) | 2026-10-17 | "After v1.6.0" near the end of this file |
| `a3bfbfd0..cdc785db` (v1.6.5) | 2026-10-27 | "After v1.6.3" near the end of this file |
| `cdc785db..bd1f5191` (v1.6.6) | 2026-11-06 | "After v1.6.5" near the end of this file |
| `bd1f5191..8c593e4e` (v1.6.7), and `turboderp/dev` to `2d79ab55` | 2026-11-27 | "After v1.6.6" below |
| Targeted Qwen4-35B-A3B set (`a4ef8836`..`v1.7.0` + `f7e6a55c` from `dev`) | 2026-12-07 | "Applied on 2026-12-07 (Qwen4-35B-A3B)" at the end of this file |

The next full triage still starts at `8c593e4e` (v1.6.7) for the non-Qwen4 commits in v1.6.8–v1.7.0. Its procedure is in `docs/fork/DEVELOPMENT.md`.

The upstream remote is fetch-only:

```sh
git remote add turboderp https://github.com/turboderp-org/exllamav3
git remote set-url --push turboderp DISABLED
git fetch turboderp --tags
git log --oneline v1.5.3..turboderp/master
```

How the commits were applied:

- Each backport is `git cherry-pick -x` of one upstream commit, so the upstream sha stays in the
  message and a later merge of upstream sees the same change.
- Upstream-owned files take upstream's change verbatim. That includes the C++/CUDA sources the
  ROCm build compiles as they are (`reduction.cuh`, `cache/q_cache_kernels.cuh`, `cpu/`), which
  is the same exception `fix/reduce-lane0-store` uses.
- When the ROCm build replaces an upstream source with a `rocm/*_rdna.*` sibling, the fix goes to
  the sibling as well, in the same commit.

## Applied

On branch `fix/cpu-moe-fp16-overflow`. These two are the crash fixes; see that branch's commits:

| upstream | change |
|---|---|
| `2b8d462` | CPU-offload stream prefill writes the down projection in fp32 and gate/up in `interm_dtype`. The fp16 output-side Hadamard could overflow to inf on models with massive activations; the NaN then reaches the router, top-k leaves `-1`, and `torch.bincount` fails. |
| `6b972df` (+ `host_to_device` from `0ca49f2`) | On HIP, a non-blocking copy from pageable memory reads the source when the stream reaches it. Five call sites copied freshly built temporaries this way: expert pointer tables, counts, fused-tier tables, batched-reconstruct metadata and sliding-attention cache lengths. They now stage through pinned memory. |

On branch `fix/turboderp-backports`:

| area | upstream commits |
|---|---|
| Generator / jobs | `81b2ae3` requeue keeps rq_new_tokens; `78d0dbd` clone rewind state; `2ce6f02` deferred page hashing; `82051fe` logit mask in step with filters; `75f9e97` AsyncGenerator enqueue failure; `112bdfb` + `52cb858` requeue a drafting job on a page boundary; `8583d65` MTP hash edge case (prompt length % PAGE_SIZE == 1); `0662fac` `Generator.close()` |
| Sampling | `f94127d` SS_Sample_mn returns token ids |
| Modules | `f851c03` BlockSparseMLP out_state_ / folded scale; `cf33343` MLP out_size in bsz1 graph; `b955925` GatedMLP interm_div graph path; `56033bf` attention zero-head bookkeeping; `ddfa7f2` GDN uneven split; `eed8731` + `a9f12b3` GDN o_proj bias replay |
| Architectures | `dd8c080` Qwen3.8 image MRoPE (matters with `-vision`); `e44757c` MRoPE interleaved/contiguous fix + GLM4V-MoE cap; `9f2f6f8` GLM4V ViT; `1f53b4e` Qwen3.5 flat layer_types; `54ff68b` MuseGlimmer sliding window; `d43947e` Olmo3; `254d857` Spark2.5; `98ed6b1` DSv4 init |
| Cache / loader / tokenizer | `16b7059` QCache off-by-one with sliding window, plus its test (matters with `-cq`); `0949983` cache layer counts; `2dffb5b` HostPool for GDN/PLE checkpoints, which recovers memory glibc does not trim; `bd25774` optional tensors; `80baa28` faster load; `891503c` empty batch encode dtype |
| CPU MoE offload | `0f62eed` wide GEMV for saturated layers; `0020805` + `dbdd7d2` bound host memory while loading the arena; `fa822cf` + `63a1957` reserve a host core, pinning off by default on Linux (upstream measured +15% decode on Qwen3.8-Flash-Next with offload). Conflict: only the `-mct` help text. On this machine (i9-9980XE, 18 cores, `-mcl 38 -mct 18`) unpinned decode ran 24.7 t/s and pinned 28.7 (old build, pinned, no host core: ~27.4), so `exl3_server` sets `EXL3_MOE_CPU_PIN=1` by default (branch `fix/server-moe-cpu-pin`); the library keeps upstream's Linux default. |
| CPU MoE, half-integer rates | `c42ff71` CPU MoE (`-mcl`/`-mcs`) on 1.5 / 2.5 / 3.5 bpw experts. Before it, `block_sparse_mlp_cpu.py` took K as `tile_width // 16`, so a 3.5 bpw trellis (tile 56) was read as K = 3 and the experts decoded to garbage with no error. Seen on `Swift-Qwen3.8-Flash-Next-exl3-3.25bpw_hq_ng5` (experts of layers 0-11 and 37-47 at 3.5 bpw): the reasoning ended after one sentence or looped. The CPU kernel (`cpu/moe_mul1.cpp`), `moe_unswizzle.cu` and the Python side are compiled or run as-is. The CUDA MoE instances it adds are excluded on ROCm: `exl3_moe_rdna.hip` already has its own half-integer instances (`*_pipe`), and the upstream ones are perf only (uniform half rates used to take the runtime-K kernel, which is correct). Verify with `rocm_tools/cpu_moe_half_check.py` (CPU kernel at K 1.5-4, native and swizzled, against GPU reconstruct; ~1.5% row error is the int8 activation rounding). After the fix, Swift with `-mcl 40` (with and without `-mtp -cq 6`) reasoned normally in 20 probe runs and finished its tool-calling runs. |
| Kernels, compiled as-is | `73d8fc6` `__syncthreads` after reading the block-reduce result (`reduction.cuh`) |
| Kernels, ported to siblings | `c74bb35` RoPE divergent `__syncthreads` (`rope_rdna.hip` regenerated); `cc50bbb` multi-row GEMV out-of-bounds read of A's tail rows (upstream's RDNA kernel; same code in `exl3_gemv_*_rdna`); `031966b` `exl3_moe_gather` with no rows (`exl3_moe_rdna.hip`); `45ce228` quantizer int overflow (`quantize_tiles_kernel_rdna.hip.h`) |
| ROCm runtime | `95de0ad` `ROCPROFILER_REGISTER_ENABLED=0` unless set: with profiler registration on, an HSA thread spins one core at 100% for the life of the process |
| Conversion | `151539c` chunked `preapply_had_r` (hipBLASLt fp32 row-limit bug); `ac1dcda` assert dim; `a7ef903` `tie_word_embeddings` |
| Other | `5752795` DFlash2 striding at bsz > 1 |

Already in this fork:

- `96d4db1` (lane-0 block-sum store) is on `fix/reduce-lane0-store`.
- `96838c9` (HIP graphs off by default): the *default* was matched by `fix/rocm-hip-graphs-default`
  (`270bd6c2`), but not the mechanism. That mattered: upstream's later eager-path fixes key on
  `Graph::disabled`. The commit itself was applied on 2026-10-17; see "Applied on 2026-10-17" and
  `docs/changes/reviews.md` R-018.
- `79d0b81` (prefill split fix, row-tiled KV append) corresponds to CarouselAether `1132e76` (`EXL3_ROCM_PREFILL_SPLITS`, `EXL3_ROCM_KV_UPDATE_ROWS`), which is in `main`.

## Applied on 2026-10-17

On branch `fix/turboderp-backports-v163`, which is based on `fix/turboderp-backports`. Each
commit is a `git cherry-pick -x`. Upstream-owned files take the change verbatim; the replaced
`rope.cu` also goes to its sibling.

| upstream | change | notes |
|---|---|---|
| `677a1bda` | CPU MoE: reset hand-off sequence state on shutdown | clean; test `tests/test_cpu_moe_reload_state_.py` |
| `6584919d` | CPU MoE: clear the module's worker reference on unload | clean; same test |
| `b995f660` | DSv4: count the whole SWA ring in the checkpoint size | clean; test `tests/test_dsv4_checkpoint_size_.py` |
| `03d00429`, `74d48b7a`, `ef55f38b` | QSA / MLA eager top-k bounded to the scored width; DSA-on-MLA workspace | clean; tests `tests/test_bc_sparse_selection_bounds_.py`, `tests/test_dsa_topk_live_prefix_.py` |
| `96838c94` | ROCm: disable graphs by default (`Graph::disabled`, BC `run()` passes `nullptr` when disabled) | clean. The `graph.cu` part is not compiled on ROCm; the fork's sibling sets the flag in `435850ee`. Without it the previous row is inert with graphs off. |
| `e6871da4` | RoPE: accurate sin/cos | test file conflict: `tests/kernels/rope/` does not exist here, so the test is carried as `tests/test_rope_long_positions_.py`; `rocm/rope_rdna.hip` regenerated |

Local commits on the same branch: `435850ee` (graph_rdna marks a non-capturing graph disabled),
`161d22a9` and `52b40d30` (tests).

## Applied on 2026-10-20 (PLAN F1.5)

On branch `fix/turboderp-backports-f15`, which is based on `fix/turboderp-backports-v163`. Each
commit is a `git cherry-pick -x`; every file involved is compiled or run as-is on ROCm, so no
sibling changes. Upstream's tests live in its `tests/<subsystem>/` layout (09a15b54), which this
tree does not have, so the cases that cover these fixes are carried as three fork tests:
`tests/test_ext_latent_fixes_v163_.py` (kernels and the codebook marker),
`tests/test_recurrent_state_allocation_.py` and `tests/test_recurrent_checkpoint_budget_.py`.

| upstream | change | notes |
|---|---|---|
| `634a54ef` | DSA top-k: a row with exactly k finite scores on the split path (R <= 16, T >= 32768) is emitted in the single pass's order | clean |
| `29f43faf` | Gumbel sample: no misaligned `half2` loads on odd-length rows; one Philox subsequence per (row, thread) | clean. Before it every row of a batch drew the same noise, so identical rows always sampled the same token. |
| `2b5223fe` | repetition / presence / frequency penalty range covered one token fewer than `sustain + decay` | clean. With decay 0 the oldest token in range was skipped: `sustain_range = 1` penalised nothing. |
| `f4cf98e7` | fractional trellis pack/unpack above 32 words per tile | clean. Not only an out-of-bounds read here: with the old kernels the K = 5.5 round trip (44 words) **hung the GPU** (GFX 100%, memory 1%) until the process was killed. K = 1.5 was fine. Conversion only: `quantize.py` calls `pack_trellis_frac`, and `unpack_trellis_frac` has no Python caller; decode uses the GEMM kernels. |
| `3b1163dc` | `count_inf_nan`: empty input returns, dtype checked, launch error checked | clean |
| `6a23fcd8` | quantizer: codebook selection by value everywhere (`quant_codebook`, `codebook_markers`) | clean. `{"mcg": False}` used to encode with mcg (key presence) and store no marker (value). |
| `d7441d01` | loader: bf16 → fp16 into 2-byte-aligned device destinations | clean |
| `22fb7b72` | GatedDeltaNet eager path: `beta_scale` after the sigmoid | clean; latent (every released model has `beta_scale = 1.0`), no test |
| `2e70f3e5` | generator: hold text while it contains U+FFFD anywhere, repair held pieces at the end of a job | clean; the hold bound (`stop_string_max_length + 20`) is already in this tree, no test |
| `c926de98` | `cuda_host.cpp`: consume the sticky error of every failed runtime call | conflict: `cuda_device_get_attribute`'s `USE_ROCM` branch is from turboderp's ROCm port (`f8807350`); kept this tree's call and added `consume_error`. TP/arena paths only. |
| `b0c700ce` | recurrent state allocation rollback (#508) | conflict: `Generator.new_recurrent_state` / `PairedState` come from `7de419b7` (draft-model recurrent state), not in this tree. Kept the `cache.py` hunks (allocators return the slot when the state constructor raises) and the `job.py` hunk (the rewind path clears its reference before allocating the replacement, so a failed allocation no longer frees the old state twice). |
| `09318079` | recurrent checkpoint cache skips a checkpoint larger than its whole budget | test-file conflict only. Before it, `-rcs` below one checkpoint (including `-rcs 0`) evicted every stored checkpoint and then raised `KeyError` from `popitem()` inside the generator. |

Not applied:

| upstream | why |
|---|---|
| `0f685aa9` | Both halves target code this tree does not have. The `v_split` fix is in `batched_scan_replay` (#506), which came with `3a8e2fb8`; this tree's Mamba2 launch already uses `blocks(bsz, num_v_heads, 1)`. The register-resident state slice fixes the per-token pool round trip `3a8e2fb8` introduced (#505); this tree's `scan_body` predates it. Revisit with F7 if `3a8e2fb8` is ever taken. |

## Applied on 2026-10-27 (PLAN F1.5, second group)

On branch `fix/turboderp-backports-f15b`, based on `fix/turboderp-backports-f15`. The six clean,
Python-only candidates from the second group of the F1.5 triage table, each a `git cherry-pick -x`
without conflicts. They are conversion, FP8-source loading and tooling fixes: none of them runs
when a model already in EXL3 format is served, so no fork test was added; upstream's own test for
`716533ae` (`tests/mla_query_lifetime_cpu/`, CPU only) came with it and passes.

| upstream | change | notes |
|---|---|---|
| `8962e94a` | conversion: config update during compile wrote an unused, misleading value | clean |
| `716533ae` | sparse MLA: release the unused NoPE query storage before attention | clean, with its CPU test |
| `a6183fc7` | Linear: FP8 block scales applied per part when a weight is loaded from several keys (q/k/v) | clean. Its message carried an AI co-author trailer and a session link, dropped per the commit rule of the time (reversed 2026-11-06); the message says so. |
| `313ae53a` | Linear: FP8 source weights whose dims are not divisible by 128 | clean |
| `ba2feb28` | `sc_measure`: pass each row's input ids to every forward (#518) | clean |
| `9b1afa63` | qbench: streaming FP8 dequant for odd tensor dims | clean |

Still not applied from that group: `a70e8d9c`, `b30145cf`, `8b0a7b50` (need `a4ef8836`),
`25402630` (with F8.4) and `c8680a7b` (with L-003), for the reasons given in the table below.

## Applied on 2026-10-27 (v1.6.4 and v1.6.5)

On branch `fix/turboderp-backports-v165`, based on `fix/turboderp-backports-f15b`. The fork tests
are `tests/test_job_cache_edge_.py` and `tests/test_latent_fixes_v165_.py`; upstream's tests for
these fixes need its model registry and `tests/<subsystem>/` layout.

| upstream | change | notes |
|---|---|---|
| `c72d9ad1` | `cuda_sync_active()` syncs the devices holding a primary context instead of reading allocator statistics per device | clean |
| `7b336ce7` + `b470a67d` + `33435f22` | tokenizer: no backend thread pool for long inputs, chunking only when a probe shows it is exact, DSv4 short-prompt padding; special-token mode kept across the probe (#545); chunk boundaries around double-CRLF tokens (#564) | clean in sequence; `b470a67d`'s test lands in `tests/tokenizer/` (16 cases, no GPU) |
| `c9a57ae8` | n-gram embedding and block-sparse MLP: reject a bias table or hash-routing table that does not match the config; clamp the expert id in `routing_sel_norm_kernel` (#525, #526) | conflict: this tree's `ngram_dequant_kernel` predates the aux/rotate rewrite the `ngram.cu` hunk bounds, so that hunk is dropped and the loader assert covers the bias rows. `routing.cu` is replaced on ROCm, so its clamp also goes to `rocm/routing_rdna.hip`. |
| `350debfa` | the routing-GEMM and DSA top-k static workspaces are never destroyed, so no tensor is freed from a static destructor after the allocator is gone | clean. `routing_gemm.cu` is replaced by the generated `rocm/routing_gemm_rdna.hip`; it was regenerated with `gen_det_siblings.py` in the same commit. Upstream saw the crash under `cudaMallocAsync` with TP; whether it is one cause of the native teardown SIGSEGV here (F8.3) is not established. |
| `0ed2aed3`, `58abfb28` | `-hq` promotion (`select_hq_bits`) for the QSA indexer input and for Laguna's attention | clean. Conversion only: `select_hq_bits` raises a module's `q_priority` in the bit allocation; models already converted load and run unchanged. |
| `dc832daf` | sampler: the past-ids and torch-seed flags are taken from the simplified steps, so an identity step no longer uploads the whole context every token (#557) | clean. Its message carried an AI co-author trailer (`opencode`), dropped per the commit rule of the time (reversed 2026-11-06). |
| `b8273e27` | job: the response is capped at the room the cache leaves past the prompt and the draft window, and the last requeue segment is cut to the cache | conflict: this tree names the window `num_draft_tokens` (upstream `max_draft_tokens`, from its hybrid draft). Before it a chunked job asked for pages past the end of the cache, and a long prompt with a draft window could be refused. `exl3_server` already capped its own budget the same way (`token_budget`, L-006) and sets no `max_rq_tokens`, so this matters to library callers. |
| `1407bceb` | `list_tensors()` accepts a prefix with a trailing separator | conflict: the `lfm2_vl.py` hunk is dropped (no LFM2-VL here). This tree's `dflash2.py` passed `"candidate_selector."`, which matched nothing, so a DFlash2 compile left those tensors out silently. |

## Applied on 2026-10-27 (PLAN F7.4, F7.5, F7.9), with A/B measurements

Measured per ADR-011: one process per run, five alternated runs per arm, warmup, the served flags
(Qwen3.8-27B `-cs 128000 -cq 4 -mtp -ndt 3`; Swift-Qwen3.8-Flash-Next `-cs 128000 -cq 6 -ambs 1 -mcl 41
-mct 18 -mtp -ndt 2`, `EXL3_MOE_CPU_PIN=1`), prefill on 4096 natural-text tokens, plain decode of 256 tokens
after 512, MTP decode on three chat prompts. Medians; the bracket is the range of the five runs. Logs and
the bench scripts in the work-log folder (`rocm_exl3-work-2026-10-27/ab/`).

**`perf/gdn-ba-gemv-rows`** (based on `main`):

| upstream | change | notes |
|---|---|---|
| `d33d1869` | GDN b/a GEMV for up to 16 token rows in one pass over the weights | `gdn.cu` is compiled as-is, but calls `exl3_fdot2` under `USE_ROCM`, a helper of turboderp's own ROCm backend; the fork adds it to `rocm/hip_compat.hip.h` (commit `a54dcf03`), lowering to `v_dot2acc_f32_f16` on gfx1100 and `v_dot2` on gfx1030/gfx1201 (checked in the ISA), so the upstream file is picked verbatim. Test: `tests/test_gdn_ba_gemv_rows_.py` (30 cases, upstream's float64 bound, guards, bit-reproducibility). |

Qwen3.8-27B: decode 42.14 → 43.72 t/s (**+3.75%**, ranges 42.08–42.16 and 43.70–43.79), MTP +1.6% to
+3.7% per prompt, prefill −0.35% (noise), acceptance unchanged. Below ADR-011's 5% bar, adopted anyway:
the bar stands for a 5% noise level, the measured spread here is 0.2% and the runs do not overlap; the
change is upstream's verbatim (ADR-001), and the numerics stay inside the fp32 summation bound.

**`perf/cpu-moe-paired-avx`** (based on `develop`; F7.4): the CPU-kernel half of the CPU MoE series, in
order `cc2ebee1`, `145b2cac`, `77ddae2b`, `b28e19da`, `f50a86df`, `21cfd60f`, `d4117b7b`, `abdb6331`.
Every file involved is compiled or run as-is (`cpu/moe_mul1.cpp`, `moe_unswizzle.cu`, `moe_cpu_host.py`,
`moe_cpu_affinity.py`); after the picks `moe_mul1.cpp` is upstream's at `abdb6331` plus this tree's input
checks.

| upstream | change | notes |
|---|---|---|
| `cc2ebee1` | planar AVX2 expert layouts | conflict in `moe_unswizzle.cu` resolved to upstream's version at that commit; upstream's `tests/moe_cpu/`, `tests/kernels/moe/` and `testlib` are not carried |
| `145b2cac`, `77ddae2b` | AVX2 K3 two-row specialisation, generalised to m = 2 and 3 | clean |
| `b28e19da` | pinning on by default on Linux, no topology subprocess (PLAN F7.5) | test conflict: applied to the fork's `test_moe_cpu_host_affinity_.py`. The server's `EXL3_MOE_CPU_PIN=1` (L-010) is now the library default too; kept, it is harmless and documents the choice. |
| `f50a86df` | round-robin core order across L3 domains, two pool dispatches per token, atomic counters between phases, pool cleanup on unload | `tests/moe_cpu/test_core_order.py` carried as `tests/test_moe_cpu_core_order_.py`; the fork's pool stress test kept as it is |
| `21cfd60f` | split-K GEMV with work stealing | clean; the split itself runs only on the VBMI tier (`split_k_ok`), the two-dispatch decode it brings runs on every SIMD tier |
| `d4117b7b` + `abdb6331` | paired AVX2 and AVX512-BW kernels; clang preprocessor fix | clean. Upstream measured them unhelpful on VNNI/VBMI; this machine (i9-9980XE, Skylake-X) is AVX512-BW without VNNI, exactly the tier they target |

Swift-Qwen3.8-Flash-Next (41 layers of experts on the CPU, 18 pinned workers, avx512-bw), both arms
with `d33d1869`: prefill 2639 → 3423 t/s (**+29.7%**), decode 26.83 → 29.16 t/s (**+8.7%**), MTP 35.7 →
42.9 t/s (**+20.3%**, every prompt +20–21%), acceptance unchanged (0.891). Correctness: the fork's tier
test puts `bw` bit-identical to `avx2` on 352 cases (176 swizzled) and the scalar fp32 reference within
1.6%; `cpu_moe_half_check.py` passes at K 1.5–4, native and swizzled, with the same 1.49–1.81% row error
as before the series; a ten-turn conversation is word-for-word the baseline's.

Still not applied from F7.4: `2e375998` (a wider version of `cc2ebee1` that also changes the replaced
`exl3_moe.cu` and `reconstruct.cu`), `5aaf6579` (fused handoff, in the replaced `cpu/moe_handoff.cu`),
the expert-placement series (`e4a928f9`, `82cebdf1`, `752ad63f`, `72534307`, `345eca1c`, `f35b51cc`,
`a98ece6f`), `10617057` (load bottlenecks, needs that series) and `c1214ed5` (quantizer, F7.6).

## Applied on 2026-10-27 (PLAN F8.7, sampling conventions)

On branch `fix/turboderp-sampling-conventions`, based on `fix/turboderp-backports-v165` (L-029).

| upstream | change | notes |
|---|---|---|
| `8048567a` | top-K: tokens 32 nats or more below the max are not ordered; docstring on top-P ties | test-file conflict only (upstream's `tests/kernels/` layout) |
| `7b3e6898` | top-P includes the token that crosses P; ties at the cutoff kept and down-weighted together | same; its `test_sampler.py` change applies here, and `tests/kernels/sampling/test_fused_sampler.py` is carried as `tests/test_fused_sampler_.py` |

`3ef546ea` (YaRN) and the fair scheduling commits stay in the F8.7 table: the served models do not use
YaRN, and the scheduling change trades concurrent latency.

## Applied on 2026-11-06 (v1.6.6)

Three branches, each based where the files it touches were last changed. Validated on
`integration/2026-11-06` (TESTING "Results of 2026-11-06").

On `fix/turboderp-backports-v166`, based on `fix/turboderp-sampling-conventions`, each a clean
`git cherry-pick -x`:

| upstream | change | notes |
|---|---|---|
| `8e96f7a2` | `convert.py`: `malloc_trim()` after every expert block | conversion only |
| `a90ce4a5` | `chat.py`: no double `<think>` in the DS4 template | `examples/` only |
| `07eff46a` | `model_diff`: per-layer error with `--keep_b` | tooling |
| `76f54161` | `sc_trace`: calibration traces from an API server (new `eval/api_source.py`) | tooling |

On `fix/turboderp-loop-detect`, based on `perf/cpu-moe-paired-avx` (PLAN F8.7, L-031):

| upstream | change | notes |
|---|---|---|
| `805caee9` + `a0932069` | the new loop detector, with its test (`tests/generator/test_loop_detect.py`, 8 cases, no GPU) | clean. `stop_on_loop` is `bool \| dict`; the legacy tuple means `True`. `exl3_server` follows in a fork commit: `-lw N` (N > 0) switches the detector on, `-lmr` is accepted and ignored. Off by default, as before. |

On `fix/cpu-moe-split-registry-order`, based on `perf/cpu-moe-paired-avx` (L-030):

| upstream | change | notes |
|---|---|---|
| `394e4d8b` (#573), registry half | `register_split_module`: main-model split layers lead `moe_cpu_swap_modules` | partial: the `_PromoteState` rework, the atexit profile save and upstream's test are left out (this tree has neither promote-on-miss nor `save_expert_stats`). Fork test `tests/test_split_registry_order_.py`. |

## Evaluated on 2026-11-06, not ported (PLAN F7.9)

Both measured against the served configurations before any port, per ADR-011/012.

| upstream | what it would bring here | why not now |
|---|---|---|
| `fde1b37c` + `3a513ac9`, then `ab3e7b91` / `56ffdaea` (quantized-cache prefill staging) | A fixed staging scratch capped at `EXL3_QC_STAGING_PAGES` (256 pages = 64k tokens), sliced beyond that. This tree already sizes the scratch per call to the referenced window (power-of-two pages, never past the pool) and does not keep a pool-sized static. At `-cs 128000 -cq 6` the peak would go from 500 to 256 MiB on Qwen3.8-27B (4 kv heads x 256; the VRAM census of the same day measured 2 x 250 MiB of K/V staging in a 100k-token prefill); below 64k tokens nothing changes. Qwen3.8-Flash-Next does not reach this path: its prefill attention is QSA, and the census shows no paged staging there (an earlier estimate of 250 to 128 MiB for it was wrong). `56ffdaea`'s 8-warp tiles are `not ROCM`, and `turing/fa75.cu` is sm_75 only, so no speed change is expected. | 244 MiB at the served context, on Qwen3.8-27B only, which keeps 2.8 GiB free after warmup with the served flags (5.2 GiB at `-ambs 1`, L-033), and the port is 12 conflict hunks in the attention path of every `-cq` prefill plus `bindings.cpp` (a rebuild). Revisit if VRAM at long context becomes the limit, or if a later `triton_paged.py` fix needs the slices to apply. |
| `5705f07b` (Qwen MTP hot vocabulary) | A reduced draft `lm_head` over selected 128-token groups and GPU copies of their input embeddings, for the Qwen3.5-family MTP (`qwen3_5_mtp.py`). Measured on Qwen3.8-27B `-mtp -ndt 2` (`-cs 16384`, greedy, 400 tokens x 3): the full head costs 0.925 ms per draft row, 2.00 drafts per 30.1 ms verify step (89.6 t/s, acceptance 0.851), so the head is 6.1% of the step; a 65,536-token head saves at most ~4.6%, plus at most ~1% for the draft step's embedding round trip (embeddings prefer the CPU here), minus any acceptance lost to tokens outside the map. | Ceiling about 5%, the ADR-011 bar, for ~0.5-0.8 GB of VRAM and a block map built per workload. It does not cover Qwen3.8-Flash-Next, whose MTP is `qwen4_exp_mtp.py`, and its full head there is ~1.8% of the step. Conflicts in `qwen3_5_mtp.py` (the TP-aware `lm_head_argmax`), `generator.py` (draft-stats recording) and `__init__.py`. |

## Evaluated on 2026-11-06, not ported (PLAN F7.4)

`5aaf6579` (fused split handoff) changes `submit_issue_fused` / `submit_collect_fused` only, which
run for `-mcs` (per-layer split). Whole-layer offload (`-mcl`, the served Qwen3.8-Flash-Next
configuration) takes `submit_issue`, which it does not touch. So two questions were measured
before any port: is `-mcs` a better operating point than `-mcl 41`, and how much of a `-mcs`
decode token is the host-side handoff. Qwen3.8-Flash-Next 3.05 bpw, `-cs 128000 -cq 6 -mct 18
-mtp -ndt 2`, 18 pinned workers, one run per arm (maintainer notes, `rocm_exl3-work-2026-11-06/f74`):

| arm | VRAM after load | prefill t/s | decode t/s | MTP t/s | MTP acceptance |
|---|---|---|---|---|---|
| `-mcl 41` | 15.33 GiB | 3276 | 28.98 | 41.4 | 0.833 |
| `-mcs 437` (MTP head split too) | 14.60 GiB | 2990 | 26.67 | 34.1 | 0.793 |
| `-mcs 437`, MTP head kept on the GPU (scratch patch) | 15.35 GiB | 3014 (-8%) | 30.25 (+4.4%) | 39.7 (-4.2%) | 0.793 |

`-mcs 437` keeps 75 of 512 experts per layer on the GPU, the same VRAM as `-mcl 41` once the MTP
head is excluded. With `-mtp`, `-mcs` also splits the MTP head (it shares the config) and starts a
second 18-thread worker on the same cores. There is no flag to keep the head whole (`-dmcl` covers
`-mcl` only).

Host side of `-mcs 437` plain decode (`host_share.py`, 3 x 256 tokens): 33.8 ms per token, of which
`Model.forward` returns after 30.4 ms; the Python handoff is 45 us per issue and 27 us per collect,
48 of each, 3.46 ms per token. Busy-waiting an extra 30 us in every issue (+1.45 ms of host time
per token) made the token 0.27 ms slower (33.80 to 34.07 ms): the host mostly waits on the GPU
queue, so about a fifth of host time saved reaches the token.

| upstream | what it would bring here | why not now |
|---|---|---|
| `5aaf6579` | one extension call per half of the split handoff (job descriptor, consumed wait, issue kernel, data-ready flag; done wait, collect, consumed flag), with the job ring check in C++ | Reaches `-mcs` only, which loses to `-mcl 41` with MTP at the same VRAM. Even under `-mcs` it removes at most ~1.5 ms of host time per token, of which ~0.3 ms (~1%) reaches the token. The port needs `moe_handoff.cu` adapted to this tree's 32-bit flags (no `seq_hi`, no `moe_flag_t`), the same pair in `moe_handoff_rdna.hip`, and a rebuild. |
| expert placement (`e4a928f9`, `82cebdf1`, `752ad63f`, `72534307`, `345eca1c`, `f35b51cc`, `a98ece6f`, then `10617057`) | better hot/cold placement for `-mcs` | Same reach: `-mcs` only. Worth it only if it closes the 8% prefill and 4% MTP gap to `-mcl 41`; revisit together with `5aaf6579` and an option to keep the MTP head whole under `-mcs`. |

## Tried on 2026-10-27, not adopted

| upstream | change | result |
|---|---|---|
| `288d0434` + `afd64978` | batched speculative-window token readback (one pinned stage and one synchronize per window instead of one per position) | Ported onto this tree's accept loop (branch `perf/batched-readback`, kept, not merged), with `EXL3_NO_BATCH_READBACK` as an A/B switch. Equivalent: `tests/test_batch_readback_equivalence_.py` gives the serial loop's sequences for greedy and seeded sampling with n-gram and MTP drafts, including windows cut by rejections. No gain here: Qwen3.8-27B MTP −0.05% to −0.5%, plain decode −0.02% (upstream measured +4–5% on an RTX 4090). On this ROCm stack the per-position readback costs nothing measurable. |

## Applied on 2026-10-21 (PLAN F8.6)

On branch `fix/turboderp-image-token-id`, based on `fix/turboderp-backports-f15`.

| upstream | change | notes |
|---|---|---|
| `cc29deed` | `Config` reads `image_token_id` (or `image_token_index`) in the base class | clean. Qwen3.5/3.8 dense (`Qwen3_5VLConfig`) had no `image_token_id`, so `Tokenizer.hf_chat_template(..., embeddings=...)` raised `AttributeError` there; Qwen3.8-27B now reads 248056. The server's fallback (`c080e6e9`) becomes redundant on `develop` but stays: it keeps `feat/exl3-server-webui` working against a library without this commit, and it reports a missing id as a 500. |

## Applied on 2026-10-21 (R-013)

On branch `fix/rocm-expandable-segments-off`, based on `main`.

| upstream | change | notes |
|---|---|---|
| `da7983bc` (allocator hunk of `__init__.py` only) | `_default_allocator_settings()` returns early on a HIP torch: no expandable segments on ROCm | The rest of `da7983bc` is upstream's ROCm port and stays out (see "Not applied"); its `_default_triton_backend()` hunk is a separate subject and was not taken. Stock PyTorch on ROCm fails `empty_cache()` with expandable segments on and hands out unbacked memory after an out-of-memory (reviews.md R-013). Commit `886794a9`, with `tests/test_rocm_allocator_default_.py` and `rocm_tools/expandable_oom_check.py`. |

## F1.6: `cf15c604` (gfx1150 grid-barrier hang), not applied

`cf15c604` clamps turboderp's ROCm GEMM autotune grid, which it sized as WGPs ×
`cudaOccupancyMaxActiveBlocksPerMultiprocessor` (3 on gfx1150) under a spinning device barrier,
to one block per WGP. The `coop_autotune.cu` half adds only `EXL3_DEBUG_AUTOTUNE` prints.

This fork's GEMM sibling does not have that exposure:

- `exl3_gemm_rdna.hip` sizes autotune candidates as `MIN(max_slices, num_sms)` with no occupancy
  factor (`num_sms` is the WGP count, times `EXL3_RDNA_SMS_MULT`, default 1).
- `exl3_mgemm` keeps `num_sms × concurrency <= total_sms` on both the fixed and the autotune path
  (`coop_autotune.cu` enumerates `concurrency = total_sms / num_sms`).
- Both launch with `cudaLaunchCooperativeKernel` and `grid.sync()`; the device-side
  `group_barrier` is compiled only for `__CUDA_ARCH__ > 890`.
- `exl3_kernel_map_rdna.hip` queries occupancy only to score shapes, not to size grids.

So grids never exceed one block per WGP, which is the state `cf15c604` clamps to.

The remaining analogue is the MoE kernel (`exl3_moe_rdna.hip`): a plain launch whose group
barriers spin, sized `num_sms × moe_blocks_per_sm` where the latter is the occupancy query capped
at 2. That is verified on gfx1100 (every MoE model served here) but would have the same failure
on a part where the query over-reports; `EXL3_ROCM_MOE_BPS=1` forces one block per WGP. Recorded
for gfx1150 in `docs/fork/OVERVIEW.md`.

## Not applied

| reason | upstream commits |
|---|---|
| Upstream's ROCm port: the fork has its own siblings, build and `rocm_py` | `da7983b` (except the allocator hunk, applied on 2026-10-21) `0ca49f2` (except `host_to_device`) `25aa7cb` `f880735` `551356e` `8f39dce` `f1cf869` `926c6f8` `1c9faa2` `44f6474` `233f890` `a8fe598` `d68e8fb` `1c0c0ad` `9c10acc` `1426f1c` `a3e4cac` |
| Tensor parallelism (not available on ROCm) | `94b69de` `6b4e247` `7933814` `9665f7e` `d6fc208` `8114c49` `a530c6c` `0701bde` `3105ded` `f1cfbee` |
| CUDA-only paths | `d078844` (int8 GEMV; the ROCm sibling is a stub) `3bbc777` + `cea301b` (CUDA GEMM tiles) `2f2b3e6` + `fa61934` (graph-path compile hint for the decode kernels; HIP graphs are off by default here) `b68373d` (asserts in `activation.cu`) `9edac21` `116fae6` `d8380c2` (Windows) |
| Cooperative MoE (`exl3_moe_coop` is a stub on ROCm) | `e2d2475` |
| Features, not fixes | trellis embedding (`865554e` `df4fe48` `7c14d29` `234f396` `9c7ac3b` `0ef5b01` `a4cb5ec` `230f721` `a4ef883`); quantization (`73f28bc` `38a8262` `cb366f1`); `3ff6eac` Transformers 5; `402cd17` sampler swap; `5cf4a72` MiMo skip config; `366463d` GatedResidual tables; `1921ee3` DSA staged pool |
| Larger performance work, worth a separate evaluation | `dd39a01` dense (query, head) layout for paged decode split/combine, one KV pass per kv head in speculative verify; `656b3f7` Triton paged decode splits the sliding window; `9434365` + `3861ca0` single pinned arena for CPU cache tier and ViT |
| Examples, docs, tests, bumps, merges | `dacdf6a` `63b6880` `449e7cb` `21c3127` `de0537d` `6025383` `49c8036` `817904e` `dbdd8cf` `298f304` `16a4979` `6dd749b` `c7f56ae` `886ac03` `4ad62b6` `af76d21` `c8b34df` `8dfdca5` `2504557` `f485a9c` `625069a` |

Not audited: whether turboderp's v1.6.0 versions of the RDNA kernels differ from this fork's
siblings beyond `cc50bbb`. Upstream's large ROCm commits have no per-change descriptions.
A file-by-file diff of `exllamav3_ext/rocm/` is the next step if v1.6.0 is ever considered as
a base.

## After v1.6.0: `151539c..a3bfbfd0` (v1.6.1 to v1.6.3), triaged 2026-10-17

The range holds 114 non-merge commits. Nothing in it is applied yet. Each verdict below is the
input to `docs/fork/PLAN.md`, and phase numbers (F1…F8) refer to that plan.

"Clean" or "conflicts" records the result of `git cherry-pick --no-commit` onto `develop`
`906a7929`, followed by a reset, on 2026-10-17. A file "compiled as-is" is not in
`ROCM_EXCLUDE`. Per ADR-001 such a fix is picked verbatim, without a sibling port.

### Apply: correctness fixes that affect this fork (PLAN F1/F2)

Status 2026-10-17: everything in this table is applied except `6b3d0fe8` (see "Applied on 2026-10-17").

| upstream | change | notes |
|---|---|---|
| `677a1bda` | CPU MoE: reset hand-off sequence state on shutdown | clean; R-001 |
| `6584919d` | CPU MoE: clear the module's worker reference on unload | clean; R-002 |
| `b995f660` | DSv4: count the whole SWA ring in the checkpoint size | clean; R-004 |
| `03d00429` + `74d48b7a` + `ef55f38b` | QSA / MLA: bound the eager top-k to the scored width; DSA-on-MLA workspace regression fix | both clean; `ef55f38b` must come with `74d48b7a`; then retire `EXL3_ROCM_QSA_TAIL`; R-005 |
| `e6871da4` (+ `53ea1d86`) | RoPE: accurate sin/cos (`util.cuh`, `dsv4_compress.cu`, `rope.cu`) | **conflicts** on its test (`tests/kernels/rope/` does not exist here); the `rope_rdna.hip` sibling must be regenerated; `53ea1d86` is the MSVC `__sincosf` follow-up; R-008 |
| `6b3d0fe8` | BC-MLA: absorb-kernel miscompile on gfx1100 (divisibility + `pointer_range_32`) | overlaps the fork's `EXL3_ROCM_MLA_ABSORB_DIV16`; verify numerically first; R-014 |

### Triage, then apply: latent fixes in code compiled as-is (PLAN F1.5)

Status 2026-10-20: the first 13 rows are done; see "Applied on 2026-10-20". The rows from
`8962e94a` on were triaged the same day, not applied:

- `a70e8d9c`, `b30145cf`, `8b0a7b50`: not applicable. `modules/row_table.py` came with
  `a4ef8836` (token-embedding quantization and disk streaming), which this tree does not have.
- `25402630`: a behaviour change (one device sync on each job's first token and an exception on
  non-finite logits by default) whose message names toggles this tree does not have
  (`EXL3_BC_*`, `EXL3_GRAPHS`). Evaluate with F8.4; with F5 the exception would reach only the
  job.
- `c8680a7b`: adds a binding with no caller here; evaluate with its users and L-003.
- Clean, low-risk candidates (Python only): `8962e94a`, `716533ae`, `a6183fc7`, `313ae53a`,
  `ba2feb28`, `9b1afa63`. `a6183fc7`'s upstream message carries a `Co-Authored-By` trailer for an
  AI assistant, which the commit rule of the time dropped when it was picked (the rule changed on
  2026-11-06: picks now keep upstream's trailers).

| upstream | change |
|---|---|
| `634a54ef` | DSA top-K edge case when total == k (`dsa_topk.cu`) |
| `f4cf98e7` | quantization: out-of-bounds read for fractional K > 5.5 (`quant/frac.cu`) |
| `29f43faf` | gumbel sample kernel: misaligned `half2` loads (`generator/sampling_basic.cu`) |
| `2b5223fe` | penalty-range off-by-one (`generator/rep_pen.cu`) |
| `d7441d01` | loader: 2-byte-aligned destinations with bf16→fp16 (`stloader_cu.cu`) |
| `c926de98` | CUDA host util: consume the sticky error (`cuda_host.cpp`) |
| `3b1163dc` | conversion: empty tensor in `count_inf_nan` (`quant/util.cu`) |
| `6a23fcd8` | quantizer: codebook marker logic |
| `22fb7b72` | GatedDeltaNet: `beta_scale` in the eager path (latent) |
| `0f685aa9` | GDN/Mamba: 4-way split in `batched_scan_replay` (#505, #506) (`gdn.cu`) |
| `2e70f3e5` | generator: combine token pieces without a trailing replacement char |
| `b0c700ce` | recurrent state allocation rollback (#508) |
| `09318079` | skip recurrent checkpoints that exceed the cache budget |
| `8962e94a` | conversion: config update during compile |
| `716533ae` | release unused NoPE query storage before sparse MLA attention |
| `a70e8d9c`, `b30145cf`, `8b0a7b50` | RowTable (n-gram): host-memory check, capacity-buffer replacement order, staging release on failed lookups |
| `a6183fc7`, `313ae53a` | Linear: FP8 source weights (block scales per part; dims not divisible by 128) |
| `ba2feb28`, `9b1afa63` | `sc_measure` input ids; qbench FP8 dequant |
| `c8680a7b` | explicit `cudaMemcpyAsync` for pinned buffers torch does not recognise. Related to the HIP pageable-copy fix (L-003); evaluate together. |
| `25402630` | generator: fail fast on non-finite logits (`EXL3_NAN_CHECK`). Observability; useful for F8.4. |

### Needs a sibling port or a ROCm-specific decision

| upstream | change | why not verbatim |
|---|---|---|
| `fefe485d`, `6681a7e5` | 64-bit CPU MoE hand-off flags on ROCm | **conflicts**: depends on `0ca49f29` (turboderp's ROCm plumbing); `cpu/moe_handoff.cu` is replaced here; must be ported into `moe_handoff_rdna.hip` and every layout consumer together; R-007, F7.2 |
| `cf15c604` | gfx1150: clamp grid-barrier GEMM grids to guaranteed co-residency | `coop_autotune.cu` is compiled as-is, while `quant/exl3_gemm.cu` is replaced; check whether `exl3_kernel_map_rdna.hip` has the same exposure; F1.6 |
| `0f78c652` | kernels: more input validation (ROCm) | touches turboderp's own `exllamav3_ext/rocm/quant/exl3_gemv_rdna.cu`, which does not exist here; port the checks to `exl3_gemv_rdna.hip` if wanted |
| `347e80c7`, `ad3502d9` | extensions: consistent empty-input policy, raise instead of `exit()` on CUDA/HIP errors, input validation | touch many sources, including 15 and 7 excluded ones; pick the compiled-as-is part and port the rest selectively |
| `0f8cf2c3`, `c1214ed5` | quantize_tiles: K=2 dense kernel in 64 KB LDS on ROCm; limit specialisations | `quant/quantize.cu` is replaced and the dense specialisations are disabled in `quantize_rdna.hip`; quantization speed only; F7.6 |
| `4c6a7da5`, `e8da92fd` | unwind CUDA graph capture with scoped cleanup; persistent BLAS workspace with ATen fallback | touch `graph.cu` / `hgemm.cu`, which are replaced; graphs are off here (ADR-004) |
| `8fd05d53` | #493 follow-up: hoist env var check, document flags | touches `quant/exl3_gemm.cu` (replaced) |
| `ec72130d` | #515/#419 follow-up: Ling MTP, grouped-top-K routing kernel, head-wise MLA gate in graph-captured decode | touches `routing.cu` (replaced); feature, plus a graph-path fix that does not apply with graphs off |
| `60c01623` | Triton multi-architecture autotune cache workaround (#495) | vendored fla kernels; relevant only for multi-arch hosts; evaluate |

### Behaviour changes: decide before applying (PLAN F8.7)

| upstream | change |
|---|---|
| `7b3e6898` | top-P convention now includes the first token that crosses the threshold |
| `8048567a` | drop the top-K tail when the K-th token is 32 nats below the max |
| `3ef546ea` | YaRN scale handling matches transformers 5.17 (except Mistral-4) |
| `02446529`, `b87823e6` | GDN/KDA recurrent state stored in fp16 by default (and the earlier opt-in). **`b87823e6` applied 2026-12-09** (L-044) as the opt-in `-rs16`; `02446529` needs `3a8e2fb8` (re-advance) |
| `b28e19da` | CPU MoE: restore default pinning on Linux, no topology subprocess (#471); interacts with the server override `5c7fe156` |
| `cc29deed` | Qwen3-VL: read `image_token_id` in the base config; **applied 2026-10-21** (PLAN F8.6), the server fallback `c080e6e9` kept |

### Features and performance: evaluate separately (PLAN F7)

| area | upstream commits |
|---|---|
| CPU MoE (several touch the replaced `cpu/moe_handoff.cu`) | `2e375998`, `cc2ebee1`, `145b2cac`, `77ddae2b`, `5aaf6579`, `e4a928f9`, `752ad63f`, `72534307`, `f50a86df`, `21cfd60f`, `82cebdf1`, `345eca1c`, `f35b51cc`, `f86f27d3`, `058b8630` (MSVC) |
| Recurrent / drafting | `3a8e2fb8`, `c1136a02`, `e72a906d`, `7de419b7` |
| Cache | `bea81f48`, `2caf2775`, `1cfd5a43`, `1ac6d127` (disk cache tier, experimental); `fde1b37c` + `3a513ac9` (QCache fixed staging buffer and its regression fix: pick together or not at all); `983f0ffd` (scratch distinction moved to the tensor cache) |
| Attention | `017b4408` (#439 follow-up, sliding window rework) |
| Architectures | `a7b05152`, `c0a19b15`, `bd4da327` (Ling 3.x) |
| Conversion | `44c7e81b`, `1d90befe` |

### Not applicable

| reason | upstream commits |
|---|---|
| Tensor parallelism (not available on ROCm) | `d0fbf77a`, `706f695e`, `9cc3bd15`, `fb313b38`, `04000ae9`, `ee649a6a`, `e98785b9`, `e14c16d6` |
| CUDA-only (Turing) | `4d8525c8` |
| CI, build caches, Windows CI | `d82b3862`, `f59b8011`, `28361faa`, `ddc19067`, `38ea06a5`, `fea92fd7`, `6e343d8f`, `a3bfbfd0` |
| Tests only (upstream reorganised `tests/` into subsystem directories; adapt individual tests when picking the fix they cover) | `09a15b54`, `b6494d6e`, `bb448151`, `c49cbebc`, `61237631`, `ede394eb` |
| Docs and bumps | `c106d3fc`, `ef3bbd2f` (DRY docstring), `f45b8451`, `4c842731`, `448f5ea7` |
| Windows host lock | `64908769` |

## After v1.6.3: `a3bfbfd0..cdc785db` (v1.6.4 and v1.6.5), triaged 2026-10-27

The range holds 58 non-merge commits (`5705f07b` is dated 2026-08-21 but reached `master` in this
range). Applied ones are listed in "Applied on 2026-10-27 (v1.6.4 and v1.6.5)". "Clean" or
"conflicts" is `git cherry-pick --no-commit` onto `develop` `c0cf4029`.

### Not applied: follow-ups of commits not taken

| upstream | follows |
|---|---|
| `abdb6331` | `d4117b7b` (clang preprocessor fix in the new AVX2 paired kernels) |
| `70d6662e`, `9299fd7f` | `51d1e799` (device-side attention staging) |
| `afd64978`, `087f035e`, `81bd3a52` | `288d0434` / `85cae3e7` (batched speculative readback, draft row ceiling) |
| `2d51dd4b` | `b0d0d368` / `2ece09d1` (`prefill_cooldown`) |
| `a6bcdc76` | `47d42fea` (sparse draft head) |

### Not applied: multi-device only

| upstream | change | why |
|---|---|---|
| `ab0e8743` | Linear: set the current device when pinning (vision offload to `cuda:1+`) | conflicts with earlier upstream changes to `linear.py`; no effect on one GPU |
| `537a1548` | pinned arena: sync only active devices on unregister | conflicts; no effect on one GPU |
| `f157fc0b`, `6faa0493` | TP shared-memory arena overflow (#530) | tensor parallelism is not available on ROCm |

### Features and performance: evaluate separately (PLAN F7.9)

| area | upstream commits |
|---|---|
| Drafting | `5705f07b` (Qwen MTP hot vocabulary: the served Qwen3.8 models use `-mtp`), `47d42fea` + `a6bcdc76` (sparse draft head, on-device MTP loop, new `sparse_head.cu`), `f0dd8f6b` (DFlash budget; touches `libtorch/attention.cpp` and `mlp.cpp`, compiled as-is) |
| Generator | `51d1e799` + `70d6662e` + `9299fd7f` (staging, new `generator/staging.cpp`), `288d0434` + `afd64978` + `087f035e` (batched readback), `85cae3e7` + `81bd3a52` (draft row ceiling) |
| Attention | `ab3e7b91` / `56ffdaea` (the same change: the quantized-cache prefill staging scratch capped at `EXL3_QC_STAGING_PAGES`, sliced prefill; the Triton half runs on ROCm, `turing/fa75.cu` is CUDA-only). Relevant with `-cq`; consider with `fde1b37c` + `3a513ac9` from the v1.6.3 table. |
| Kernels compiled as-is | `d33d1869` + `ac2702b7` (GDN b/a GEMV for up to 16 rows in one pass, `gdn.cu`), `ca518f52` (final residual add folded into the next RMSNorm) |
| CPU MoE (F7.4) | `d4117b7b` + `abdb6331` (AVX2 / AVX512-BW paired kernels; the i9-9980XE has AVX512-BW), `10617057` (load bottlenecks; conflicts in `moe_cpu_host.py`), `a98ece6f` (deferred load with a saved expert profile; needs the split-statistics series), `7cfc36f8` (per-expert path threshold) |
| Conversion | `c60b33be` (MoE capture split by VRAM, packed Hessians) |

### Behaviour changes: decide before applying (PLAN F8.7)

| upstream | change |
|---|---|
| `b0d0d368`, `2ece09d1` (+ `2d51dd4b`) | fair scheduling between prompt ingestion and generation: changes latency for concurrent requests in the server |

### Not applicable

| reason | upstream commits |
|---|---|
| Architectures not in this tree | `a25723e3`, `92a96eb9` (LFM2.5-VL); `bab54533`, `d66b363f`, `56663604`, `7b92e459`, `b00efcd6`, `f8166e1d`, `dfc0802e` (Nemotron 3.5 Bolt, Omni, Super-VL); `e7af3420` (Gemma4 assistant, new shared-KV kernels) |
| CI, tests only, eval, docs and bumps | `d902b61d`, `71207219`, `1a94d7a7`, `4b1af9d4`, `935d4e99`, `da68d57d`, `cdc785db` |

## After v1.6.5: `cdc785db..bd1f5191` (v1.6.6), triaged 2026-11-06

The range holds 57 non-merge commits. 26 of them belong to PR 449 (DeepSeek-V4.1), which reached
`master` through `ce26f33b`, a merge with `-s ours` whose tree is the first parent's: none of their
content is on `master`. Turboderp ported V4.1 separately in `a720b3aa`. "Clean" or "conflicts" is
`git cherry-pick --no-commit` onto `develop` `dc189f0d`. Applied ones are listed in "Applied on 2026-11-06
(v1.6.6)".

### Applied

`8e96f7a2`, `a90ce4a5`, `07eff46a`, `76f54161` (clean), `805caee9` + `a0932069` (behaviour change, below),
and the registry half of `394e4d8b` (below).

### Evaluated, not adopted

| upstream | change | why |
|---|---|---|
| `9f888055` | BlockSparseMLP: the expert counts by `scatter_add_` instead of `torch.bincount` (which syncs to size its output), and the all-fused path up to `fused_rows` tokens instead of `fused_rows` assignments | clean, Python only, but it changes nothing the served models run: that code is the path for batches above `MAX_BSZN` (8) rows, so single-user decode and the MTP verify (bsz 1 and 3) go through `run_bszN` and never reach it, and a 1024-token prefill chunk still reads the counts back. The gain is for concurrent batches of 9-256 rows. It also brings a hazard: a second planning-and-`run_fused` block runs whenever `scratch` is `None`, which with `EXL3_MOE_FUSED_DET=0` adds the fused experts' contribution to the output twice (read from the code, not run; with the default, `scratch` exists whenever fused work does). Still the same on `turboderp/dev` (2026-11-04). Not timed: coverage (C-007) showed the target path is not reached. Revisit with concurrent serving, without that block. |

### Needs adaptation (done: registry half applied)

| upstream | change | why |
|---|---|---|
| `394e4d8b` (#573) | CPU-MoE: promote-on-miss once per step from the main model | conflicts: this tree has no `_PromoteState` (promote-on-miss arrived upstream after the commits F7.4 took). Its root cause is here too: the first module in `moe_cpu_swap_modules` drives `_split_swap_tick`, and the registry is not ordered by component, so an MTP head with a dynamic split layer that registers first counts draft forwards instead of decode steps. Here that only moves the sweep cadence (the sweep waits for the generator's drained hook), so the fix would be the registry ordering alone (`register_split_module`'s sort on `cpu_component`). Only with `-mcs` and `-mtp` together (PLAN F7.4). |

### Behaviour changes: decide before applying (PLAN F8.7)

| upstream | change |
|---|---|
| `805caee9` + `a0932069` (**adopted** 2026-11-06, L-031) | new loop detector (`generator/loop_detect.py` rewritten, primed with the prompt, kept across requeues) and its test. Clean. `stop_on_loop` becomes `bool \| dict`, and the legacy `(window_size, min_reps)` tuple is treated as `True`: `exl3_server`'s `--loop_window` / `--loop_min_reps` and `chat.py`'s flags would stop meaning anything. Taking it needs the server to map its flags to `LoopDetector` arguments or drop them. |

### Not applied: follow-ups of commits not taken

| upstream | follows |
|---|---|
| `16c695e5` | `288d0434` (batched speculative readback, tried and not adopted on 2026-10-27); conflicts |
| `ccc4c21f`, `1119e3f9` | `0625bce2` (see Conversion below): `1119e3f9` brings back the out-of-place `preapply_had_*` beside in-place `preapply_had_*_` variants (`0625bce2` had made every caller in place) and moves `refit_scales`' `b_` after the output-scale step it had been computed before; `ccc4c21f` fixes a `reconstruct` caller of the renamed helpers. Never take `0625bce2` without both. |

### Not applied: no effect on the reference hardware

| upstream | change | why |
|---|---|---|
| `f0dfd2ac` + `ee1bfb46` | CPU-MoE: AVX2 fractional kernels (1.5/2.5/3.5 bpw), opt-in fractional halfword-plane packing (`EXL3_MOE_CPU_FRACTIONAL_SWIZZLE`) and its GPU inverse in `moe_unswizzle.cu` | only the `avx2` tier changes; the i9-9980XE runs the AVX-512 tiers, whose layout policy the commit leaves alone. Conflicts in `moe_cpu_host.py` and in upstream's `tests/<subsystem>/` files. Worth a port for CPUs without AVX-512 (PLAN F7.4). |
| `37f0e547` (#576) | CPU-MoE: page-lock a pinned arena chunk only after the worker has filled it | the corruption is Windows-only (the WDDM driver's per-page registration probe rewrites each page's first byte). Conflicts: this tree predates the pinned-budget fallback (`arena_registered`) it builds on. |

### Conversion: evaluate separately

| upstream | change | notes |
|---|---|---|
| `0625bce2` + `1119e3f9` + `ccc4c21f` | in-place, row-chunked Hadamard pre-apply and a `refit_scales` that recomputes `H W` per chunk instead of keeping it (lower peak memory) | conflicts in `quantize.py`. Take the three together. |
| `ca45ec6f`, `256287f3`, `aaa9537b`, `65e039cb` | affinity-weighted Hessians for block-sparse experts (`--moe_affinity_eps`), capture-only fast path when every expert is active | conflicts in `convert_model.py` and `block_sparse_mlp.py` |
| `b658e643` | FP4/FP8 source weights kept quantized during the capture pass (new `dequant_blocks.cu`, compiled as-is), no swap on unified memory | needs the affinity series; conflicts |

### Not applicable

| reason | upstream commits |
|---|---|
| PR 449, merged with `-s ours` (no content on `master`) | `7d6cd18f`, `d23b3139`, `35da16eb`, `c72580b4`, `c37880f9`, `590a4735`, `728cbd08`, `a0082a03`, `29d8be67`, `e4ef5aa5`, `1cae181a`, `ce26903f`, `9afc0dd9`, `e4cf5413`, `945c6d01`, `1d548b9d`, `10ace0b9`, `8d1a0244`, `86236d5d`, `39028589`, `c934e352`, `eda9ec70`, `64e1ca42`, `8ca1dba5`, `735438b0`, `d45e8961` |
| Architectures not in this tree | `a720b3aa`, `baad2d81`, `a8acd22c`, `5eae3d35` (DeepSeek-V4.1; they also refactor shared DSv4, `ple`, `hyperconnections` and `hc_mix.cu` code, which on ROCm is `rocm/hc_mix_rdna.hip`); `9d155a75`, `c38542d8` (LFM3, LFM3-VL); `07015a36` (Gemma4 assistant autosplit) |
| Disk cache tier (`generator/disk_cache.py`) not in this tree | `38a12522`, `2d3b72cd` |
| Eval and bumps | `775ca254` (qbench; conflicts), `bd1f5191` |

## On `turboderp/dev` past v1.6.6: `bd1f5191..0c325eff`, looked at 2026-11-06

Not on `master` yet (`master` is still `bd1f5191`), so the next triage still starts at `bd1f5191`;
it re-checks these when they land. Only the correctness fix that this tree runs was taken early.
"Clean" or "conflicts" is `git cherry-pick --no-commit` onto `develop` `453b7c7a`.

| upstream | change | verdict |
|---|---|---|
| `89c35cea` | Triton paged prefill: the tile pick's cache key gains the kv split (`IS_SPLIT` is another kernel with its own footprint), so a pick made on an unsplit chunk is not reused for a split one | **applied** on `fix/turboderp-paged-split-pick` (based on `fix/turboderp-backports-v166`), conflict resolved: this tree predates the staging slices of `56ffdaea`. Latent on gfx1100 at the served head dims, where both kernels need the same shared memory (L-032). |
| `85c27f0a`, `1806631c`, `346d4c0a` | generator: pipelined prefill (all models, multimodal embeddings except `exact_spans`) | feature; conflicts in `generator.py`, `job.py`, `model_ls.py`, `gated_delta_net.py`, `recurrent.py`. Evaluate with F7 when on `master`. |
| `2f663dab` | generator: rolling checkpoints for recurrent models | feature; matters for prompt-cache reuse on the served Qwen3.8 models (GDN layers). Conflicts as above; evaluate with the pipelined prefill. |
| `2770ae98` | `convert.py`: multi-device tensor copies and scale search on one stream | multi-device conversion; conflicts in `quant/fp16.py` (needs `b658e643`) |
| `56aac68f` | `convert.py`: scaled Hessians by default | conversion behaviour; conflicts (needs the v1.6.6 conversion series) |
| `d5d7a924` | qbench API arguments, noise injection fix | eval; conflicts (needs `775ca254`) |
| `0c325eff` | `chat.py`: aggregate t/s with `/n` | clean; `examples/` only, take with the next triage |

## After v1.6.6: `bd1f5191..8c593e4e` (v1.6.7), triaged 2026-11-27

28 non-merge commits; `89c35cea` among them was applied early on 2026-11-06 (L-032, section above). `turboderp/dev` past v1.6.7 (to `2d79ab55`, 23 commits) was looked at the
same day; the one fix this tree runs into was taken early from it. "Clean" or "conflicts" is
`git cherry-pick --no-commit` onto `develop` `7238fe86` plus the tokenizer picks. Files the ROCm
build replaces (`setup.py` `ROCM_EXCLUDE`) need a port to their `_rdna` sibling. Applied ones are
L-039 and L-040.

### Applied (L-039, branch `fix/turboderp-backports-v167`)

| upstream | change | notes |
|---|---|---|
| `51040b65` + `641c26f8` (from `dev`) | tokenizer: each long-input cut (inputs past 32768 characters are cut at newline runs and encoded as one parallel batch) is checked against the tokenizer on a window of its own text; a failing cut is dropped | **affects the served models.** A whitespace-only line (`"\n    \n"`, one token to Qwen) at a cut gave chunked ids that differ from the whole text's, so the next turn of a long conversation reused only the prefix before the first bad cut: 7955 of 32697 tokens on Qwen3.8-27B, a chat-shaped 80k-character prompt. Clean; upstream's two tools moved from `tests/tools/` to the flat `tests/` (`318679b4`). |
| `43263f24` | QSA: the indexer's lazily created selection weights are released on unload | clean; Python. Only matters for unload/layer streaming of a QSA model. |
| `0c325eff` | `examples/chat.py`: aggregate t/s with `/n` | clean (left over from the 2026-11-06 `dev` look) |

### Applied (L-040, branch `fix/rocm-mgemm-range-filter-bound`)

| upstream | change | notes |
|---|---|---|
| `4bd49462` | MGEMM: refuse expert-range filtering past the 128-slot index buffer | **the sibling has the same overrun** (`v_indices`/`v_weights[128]` in `exl3_gemm_kernel_rdna.hip.h`, and the RDNA mgemv routes decline past 128 slots, so the cooperative kernel gets them). The check ported to `rocm/quant/exl3_gemm_rdna.hip`, upstream's test adapted as `tests/test_mgemm_range_filter_bound_.py`: 2/2 on gfx1100 (2026-11-27). Reached by `-mcs` only. |

### Candidates, not applied yet

They need a rebuild, and a model that this machine no longer has on disk (no qwen4_exp EXL3 model,
no CPU-MoE model that runs safely: Mistral-Small-4 with CPU MoE ended in a kernel panic on
2026-11-23).

| upstream | change | what it needs |
|---|---|---|
| `494edd29` | MoE routing on the fp32 router projection for qwen4_exp (512 experts: the 10th/11th logit margin is routinely below fp16 resolution) | `routing.cu` is replaced by `rocm/routing_rdna.hip`: port there; `block_sparse_mlp_routing.py` conflicts. Validate with a KL or agreement run on a qwen4_exp model. |
| `63efe980` | QSA: indexer scores fp32 through the top-k (ties at the `block_topk` boundary otherwise) | `dsa_topk.cu` is compiled as-is, conflicts in it and in `dsa_triton.py`; +16 MiB slab. Same model as above. |
| `35192fc8` + `045838d3` | CPU-MoE idle workers: 100 us naps for ~50 ms, then 10 ms (upstream: 200% → 2% CPU when idle) | `moe_handoff.cu` → `rocm/cpu/moe_handoff_rdna.hip` (same 50 us loop there, port by hand); `moe_mul1.cpp` as-is (conflicts unless taken with the first); `parallel/` is n/a. Check that the first token after an idle gap is not later. |

### Not applied

| reason | upstream commits |
|---|---|
| CUDA register allocation (ptxas, sm_86/89); the ROCm GEMV is `rocm/quant/exl3_gemv_rdna.hip` | `ff88a8de`, `b85c615a` |
| Feature not in this tree: pipelined prefill, rolling checkpoints (evaluate together with F7; rolling checkpoints would let a GDN model resume a conversation from its last page instead of its last 2048-token checkpoint) | `85c27f0a`, `2f663dab`, `1806631c`, `346d4c0a`; `dev`: `f001dea1` (their fixes) |
| Requeue budget of MTP jobs: only with `max_rq_tokens`, which `exl3_server` never sets (default budget = whole response) | `dev`: `b7818454`, `2e5cf6b8`, `8d7d4672`, `45f9857e` |
| Regression of the sliced staging window (`56ffdaea`), which this tree does not have | `dev`: `627c8710` |
| Code not in this tree: disk cache tier, SharedKVAttention, Gemma4 assistant, CPU-MoE promote-on-miss | `27dbad01`, `22413280`, `dce3ebe8`, `366614db`, `2bd99700`; `dev`: `2d79ab55`, `12027944`, `c9818079`, `a2b0e036`, `250464d6`, `ae786698`, `de36bb9f`, `6eb5d633`, `77129aa6` |
| Muse-Glimmer DFlash assistant (bidirectional draft block): no assistant model here; `sliding_attn.py` conflicts | `777740cd` |
| Architectures not in this tree | `10575f40` (Gemma2 config key); `dev`: `3e9ead26`, `8b55acdc` (Hy4-Flash) |
| Conversion (evaluate separately) | `2770ae98`, `56aac68f`, `315bdcbf`, `3c0e8223`; `dev`: `b3356e85` |
| Eval and bumps | `d5d7a924`, `f5675ccf`, `8c593e4e`; `dev`: `f31c4204`, `db26d5d8`, `40d3fc1e` |

## Applied on 2026-12-07 (Qwen4-35B-A3B, L-043)

Focused backport set bringing `Qwen4MoeForConditionalGeneration` (and the dense/causal Qwen4
variants) to this fork without pulling in unrelated v1.6.8–v1.7.0 architectures (DeepSeek-V4.1,
HYV4-Flash, Inkling2). Merged into `develop` on 2026-12-07. Codex review `rocm-exl3-qwen4-rev`
(`gpt-6.2-astra/high`) took six rounds, the last approving; which commit each gate and live run
covered is in L-043 (`docs/changes/local.md`). Work-log folders `rocm_exl3-work-2026-12-07/fork-qwen4/`
and `rocm_exl3-work-2026-12-07/verificacao/`.

### `feat/row-table-and-ngram-dim` (based on `fix/turboderp-backports-v167`)

| upstream | change | notes |
|---|---|---|
| `a4ef8836` | Embedding: token-embedding quantization (trellis + Hadamard `.trellis`/`.signs`) and disk streaming (`RowTable`, generalized `ngram.cu` up to `MAX_RING_DIM = 256`) | `ngram.cu` compiles as-is on ROCm (~1.3 KB LDS, no inline PTX). Conflict in `quantize.py`: dropped the conversion-only `out_hessian_diag`/`sensitivity_out_scales` hunks (no callers here). Required by Qwen4-35B-A3B's quantized `embed_tokens` (K=6, 8x256 groups) and 128-D n-gram decoder. |
| `a70e8d9c`, `b30145cf`, `8b0a7b50` | RowTable: host-memory check (#469), capacity-buffer order (#467), staging release on failed lookups (#466) | Clean on `row_table.py` (previously skipped only because `RowTable` was absent). |
| `c9a57ae8` (remaining `ngram.cu` hunk) | Clamp `head` index in `ngram_dequant_kernel` (#525) | Previously deferred because `ngram.cu` predated `a4ef8836`; now applied verbatim (`99e71bde`). |
| `3e9ead26` (minimal `ngram_embedding.py` port) | Generalize `NGramEmbedding` from hardcoded `ROW_DIM=160` to `self.head_dim` (multiple of 16, <= 256) | Avoids pulling in 46 files of HYV4-Flash (`e1b3569c`). Logged in `UPSTREAM_PY_CHANGES.md`. Note: `convert.py` / `quantize_rdna.hip` conversion of 128-D PLE tables from source remains unsupported (conversion is untested on RDNA). |

Fork follow-ups on the same branch: `2a070359` (`rocm_py/ngram_lock.py` reads `m.table.stores` for `-ngl`), `6edc02e5` (`tests/test_row_table_and_ngram_dim_.py`), and `5f33b747`..`6a530b12` (Codex review fixes: skip `sampled is None` in `Generator.iterate_gen` `prefetch_tokens`, handle `U == 0` in `TableEmbedding` for mixed multimodal batches, `RowTable` staging rollback and shard validation, `head_vocab_sizes > 0` / `dim > 0` / device checks in `ngram.cu`, pre-validation in `ngram_lock.py`, Linux-only import guard in tests).

### `fix/rocm-fp32-routing` (based on `fix/turboderp-backports-v167`)

| upstream | change | notes |
|---|---|---|
| `494edd29` | BlockSparseMLP: optional fp32 routing (`router_dtype = torch.float`, `routing_gemv_f32_kernel`, `routing_gemm_f32_kernel`, `routing_std_topk_kernel<S>`) | Dropped Ling 3.x `routing_ds3_group*` hunks; declared and bound `routing_gemv_f32`; ported to `rocm/routing_rdna.hip` (ADR-001). Test adapted as `tests/test_routing_std_f32_.py` (including Qwen4's `(2048, 256, 8)` shape). |
| `a7126b7f` | BlockSparseMLP: extend `routing_std_logits` to fp32 scores + optional `bias`; project prefill logits (`bsz > 64`) with `ext.hgemm` when not in TP mode | `rocm/hgemm_rdna.hip` already supports fp32 output (`c.dtype() == at::kFloat`). Ported to `rocm/routing_rdna.hip`. Fork follow-up `3bd062eb` adds 2D rank, contiguity, and device validation in `routing_std_logits` and `routing_proj_f32` (Codex review). |

### `fix/turboderp-backports-v170` (based on `fix/turboderp-backports-v167`)

| upstream | change | notes |
|---|---|---|
| `3843db68` | Add `Qwen4ForConditionalGeneration`, `Qwen4ForCausalLM`, `Qwen4MoeForConditionalGeneration`, `Qwen4MoeForCausalLM` | Conflict in `qsa_triton.py`: kept the fork's per-token pool loop and took `PS_W` + `ps_ok` masks for non-power-of-two pass-through lanes (`partial_rotary_factor = 0.25`, `PASS = 192`). Omitted `GatedResidual.link_sites` (belongs to `366463dc`). |
| `14f23418` | `examples/chat.py`: add `qwen4` template | Clean. |
| `f7e6a55c` (from `dev`) | Fix literal control tokens in Qwen4 chat messages (#669) | Dropped Windows/CI build hunks; in `examples/chat.py`, used `prompt_format.thinktag()[0] is not None` (no `inject_thinktag()` method in this tree). Includes `tests/tokenizer/test_qwen4_chat_format.py`. |
| `5980e873` | FLA: Triton 3.8.0 autotune cache-key updates (`K`, `V` in `chunk_h.py`, `gla_chunk.py`) | Dropped NVIDIA Blackwell `warp8_race` hunks in `chunk_o.py` and `utils.py` (depend on `60c01623`). |
| `933d91dd` | Generator: handle generated page hash colliding with a pending prefill page | Follow-up `456f4653` (Codex review P1) removed `self.pipeline_flush()`, which belongs to upstream's pipelined prefill (`85c27f0a`, absent here), and added `tests/test_job_page_collision_.py`. |

### `fix/qwen4-mtp-flat-norm` (based on `develop`, from v1.7.1)

| upstream | change | notes |
|---|---|---|
| `180bd976` (`qwen4_exp_mtp.py` hunk only) | Qwen4 MTP: `pre_fc_norm_hidden` as one flat RMS across `hc_mult * hidden_size` (was per stream) | `8b4c749a`, author turboderp. Left out: the `GatedResidual` `export_state` deferral of the same commit (`model_ls.py`, `model_tp_fn.py`, `hyperconnections.py`, `transformer.py`), which feeds DFlash2 drafters and needs `link_sites`/`next_site` (`366463dc`). No measurable MTP acceptance change on Qwen4-35B-A3B 5.13bpw (L-043). |

Fork follow-up on its own branch: `fix/qwen4-review-r2` (`92a90a7c`..`ef0a5a46`), review rounds 2–6
(L-043).

### Deferred (Phase 2 candidates)

On Qwen4-35B-A3B at `-vision -cs 262144 -cq 6 -mcl 21 -mtp -ndt 2 -dds` (idle desktop, two passes,
L-043) this fork decodes about 8% faster than official v1.7.0 (72.8–76.0 vs 68.5–69.2 t/s sampled),
prefills within a few percent (2001–2069 vs 2063–2092 t/s at 246K tokens), and leaves about 1.3 GiB
less VRAM free (1292 vs 2608 MiB, cause not located). The optional Phase 2 commits remain deferred: `63efe980` (QSA indexer fp32),
`3e9ead26` `RWF_NOWAIT` n-gram gather, `d5e632bf` (fused PLE decode), and `234633e8` (union-grouped
QSA sparse prefill). The remaining ~90 non-Qwen4 commits in `v1.6.7..v1.7.0` await a separate triage.

v1.7.1 (2026-12-07, 95 commits after v1.7.0; `f7e6a55c` is among them) is not triaged; only the
`180bd976` hunk above is applied. Candidates touching Qwen4 or ROCm for that triage: `ff0303e4`
(RDNA few-row form of the fp32 router projection), `62814625` (ROCm latent OOB read), the
"Subdivided forward for long seqs" series (`c3ab9a37`, `ec5f4369`, `364196e1`, `8dfe2a2f`,
`62b82f83`, `f0303109` and the rest; long-prefill VRAM) with `2ed39fa8`, `ef1997ef` and `777e57b1`
(PLE prefill), `d148eb2f` and the rest of `180bd976` (`GatedResidual` export for DFlash2), and
`12bfa394` (ROCm port of recent CUDA optimizations). Official v1.7.1 decodes about 25% slower than
v1.7.0 on that Qwen4 setup (50.7–52.0 vs 68.5–69.2 t/s); its CPU MoE rework (`7419e47d`, `168729ed`,
`1f35b2f0`, `c5cc9620`) needs measuring before any of it comes here.

