# Traceability matrix

Each row reads: problem → cause → solution → commit → test → state. The details are in the
change record named by the ID, under [../changes/](../changes/README.md).

**Evidence** labels: **P** = Proven here, **V** = Validated by a named test, **R** = Reported by
the original author (gfx1151), **U** = Upstream-confirmed, **H** = Hypothesis, **X** =
Experimental, **?** = Unknown.

**State** values: **A** = active on `develop`, **S** = superseded, **P** = pending (not fixed),
**R** = to retire.

## Layer A: CarouselAether port

| ID | Problem | Cause | Solution | Commits | Test / evidence | State | Ev. |
|---|---|---|---|---|---|---|---|
| C-000 | ExLlamaV3 is CUDA-only | PTX, CUDA libraries | New port over turboderp tags | `4b36ebcb` `0d12c3e3` `5ef77ec7` `1d637b50` `f40f315a` | per-sync compile + pytest + coherence | A | R |
| C-001 | Upstream C++ won't build on RDNA | CUDA headers/types; hipify gaps | Force-included shim, header redirection, direct hipcc | `eb3ad4fa` `9d76ab27` | `hipcc_probe --all` 134/134 | A | R |
| C-002 | Silent wrong builds / iGPU crash / gfx1201 load failure | Version, torch, link, LDS assumptions | setup.py guards, `--offload-arch`, 64 KB LDS, ROCm 10 stack | `263271aa` `70b0600c` `a47edbe0` `14cb4922` `871dce33` | cold install; `exl3_stack_check` | A | R |
| C-003 | Triton launch error 709 / driver error | Second HIP runtime loaded | Prefer loaded runtime (`RTLD_NOLOAD`) | `92f9d941` `70b0600c` | DS4 coherent | A | R |
| C-004 | In-place .py edits made rebases ambiguous | — | `rocm_py` import-time patches | `76d41c55` | `describe()` | A | R |
| C-005 | Fused MoE NaN | 3 split-K defects in siblings | Fixed siblings | `a1773410` | `moe_ref32.py` 0.0008–0.004% | A | R |
| C-006 | `test_rope` 30 failed | lane race on norm store | lane-0 guard in `rope_rdna.hip` | `7d21fc88` `a1773410` | `test_rope` 64 passed | A | R |
| C-007 | Forced tile "19% faster" | Truncated columns | Reject non-dividing tiles | `eb56b7dd` `0c5b5b21` | coverage check in `bench_mgemm.py` | A | R |
| C-008 | Decode at 20–27% of roofline | GEMM tiles for m = 1, capture guard, coop occupancy | GEMV paths, split-K, barrier-free core | `ae1855d5` `e639593c` `f69507b3` `5db0ab75` `b9c8a701` `05d8a333` | `gemv_check` 54, `mgemv_check` | A | R |
| C-009 | Graph replay corruption, capture hang (7.2.4) | ROCm runtime (probes) | Graphs eager; later on from 7.14 | `acd954ca` `6879e412` | graph probes; `chat_probe.py` | S by L-002 | R |
| C-010 | gfx12 ISel failure | No gfx12 WMMA encoding | Trap + per-expert MoE | `311ff549` `14cb4922` | compile-only | A | X |
| C-011 | DSA stalls | 2050 spills | Retune | `bfe7867a` | `test_mla_dsa` | A | R |
| C-012 | 2× MoE decode regression at v1.5.0 | coop kernel not ported | v1.4.4 mgemm route proxy | `88d40eb7` | fp32 ref 0.02–0.10% | A | R |
| C-013 | Gate GEMM 15% of decode | rocBLAS narrow-N | Split-K GEMV sibling | `612cccf0` `15124721` | `exl3_stack_check` | A | R |
| C-014 | 1961 launches/token | separate rotation kernels | Fused prologue/epilogue | `4cbba968` | `mgemv_bitwise`, `decode_bitwise` | A | R |
| C-015 | MTP net loss | verify on coop GEMM | Multi-row GEMV | `847a571c` `dd7a6700` | `multirow_check` 123 | A | R |
| C-016 | fp32-output GEMM without matrix cores | hipBLAS kernel choice | Vendored WMMA GEMM | `5386cd0b` | `wmma_gemm_check` 127 (gfx1151 only) | A | R/X on gfx1100 |
| C-017 | DSA decode 16% of decode | q as resident WMMA operand | MQA Triton kernel | `3cf11c5a` | `test_dsa_kernels` | A | R |
| C-018 | GEMV VALU-bound | decode ALU ops | Tiles core | `f7ac6ec8` | bitwise gates | A | R |
| C-019 | MoE prefill 44 GB/s | mainloop | Pipelined mainloop | `03d98f9e` | bitwise, PPL | A | R |
| C-020 | DSA prefill spills | — | MQA prefill kernel | `c6c19ca9` | `test_dsa_kernels`, PPL | A | R |
| C-021 | Router / hc_mix / MoE launch costs | — | Router + hc_mix siblings, batched MoE decode | `b22b243a` | bitwise all-on/off | A | R |
| C-022 | GatedResidual 27% of decode | — | Rows-dots kernel, fused gate-mean | `d365a4f4` | bitwise | A | R |
| C-023 | GQA decode 256 VGPR + scratch | missing Triton attrs | Buffer-op attrs; n-gram lock | `6684d1d2` | `decode_bitwise` | A | R |
| C-024 | hd-256 prefill spills | — | Tiles via `rocm_py` | `7eefda8b` `f40f315a` | PPL +0.074% | A | R |
| C-025 | v1.5.3 sync; det router PTX selected on RDNA | CC ≥ 8 reported | Re-sync; declining siblings | `f40f315a` | gates | A | R |
| C-026 | Half-rate weights off fast paths | — | Pseudo width `16+K` | `6775e353` `44ecc92d` | `isa_diff`, `half_gemv_check` | A | R |
| C-027 | GLM-5.3 won't load | 69632 B LDS | Smaller tiles | `822fd46e` | load + A/B | A | R |
| C-028 | MLA garbage on Triton 3.7 | AOT miscompile without alignment | 16-byte pointer hint | `0c98974c` | `test_mla.py::test_mla_nope_decode_matches_prefill` | A (see R-014) | R |
| C-029 | Draft lm_head on unused rows | — | `draft_rows` | `3a4502d5` | Laguna A/B | A | R |
| C-030 | Prefill collapse past 2K (gfx1100 report) | split heuristic double count | Real-kv splits; row-tiled KV append | `1132e768` | NLL A/B | A (R vs `79d0b817`) | R |
| C-031 | No bundled server; disconnects lost | uvicorn ASGI ≥ 2.4 | Server; background disconnect poll | `ace41102` `4a7442ea` `67c3bdfd` | raw-socket probe | A | R |
| C-032 | Port claims not re-checkable | — | Verification and measurement tools | `32abf0f9` `21e5169b` `bbda1167` `6a12be11` | each tool's own check | A | R |
| C-033 | No reproducible perf/gates | — | bench harness, gates, regress | `67d25b5a` `4bf6bc28` `256807c5` | 879 passed (gfx1151) | A, non-portable | R |
| C-034 | — | — | Logs moved out of repo | `847eab47` | — | historical | — |
| C-035 | — | — | Docs, retractions | see record | — | historical | — |

## Layer B: this fork

| ID | Problem | Cause | Solution | Commits | Test / evidence | State | Ev. |
|---|---|---|---|---|---|---|---|
| L-001 | Qwen-Next decode incoherent | lane race in block reduce | Lane-0 store | `93e2f589` (+`e158b53a`) | decode PPL gap closed (commit) | A (R vs `96d4db13`) | R/U |
| L-002 | NULL-read faults in long serving | graph replay (mechanism unknown) | Graphs off everywhere; server forces off | `270bd6c2` `d8395ae0` | 222k vs 423k tokens A/B | A | P |
| L-003 | bincount on −1 experts | fp16 overflow; pageable non-blocking copies | fp32 down proj; pinned staging | `5ed0e8f2` `5d734553` | `nan_trace.py`; original failure not reproduced | A | U |
| L-004 | Generator latched on NaN draft score | NaN drafter logits (cause unknown) | Non-finite → 0, logged | `fecd40e0` `6743907f` | `test_draft_confidence_nonfinite.py` | A | V |
| L-006 | Missing server features | — | Reasoning, vision, tools, streaming args | `afb5cc73`…`33dfe773` | server tests (44 passed 2026-10-16) | A | V |
| L-007 | No browser UI | — | llama.cpp WebUI proxy | `3c8f635f`…`172109f3` | node + Playwright (25 passed) | A | V |
| L-008 | GPU faults serving Qwen3.8-Flash-Next | full-width top-k over stale scores | Fill stale tail with −inf (Python), superseded by the C++ bound (R-005/R-018) | `8008e65d` `c88b1504`; retired `a8c9493c` | `qsa_select_check.py` (PASS on the installed build with the patch off and on, 2026-10-20) | S (retired 2026-10-20) | P |
| L-009 | Generation errors looked like disconnects | exception escaped stream | Error event / 500 | `365bc804` `172109f3` | `test_errors.py` | A | V |
| L-010 | Unpinned decode 24.7 vs 28.7 t/s | scheduler on this CPU | Server pins by default | `5c7fe156` | A/B ×3 | A | P |
| L-011 | Prefill −13% after backports | 17 vs 18 workers | One worker per physical core | `9004b3d0` | 878 vs 711 t/s | A | P |
| L-012 | Swift quant loops under `-mcl` | 3.5 bpw read as K=3 | Backport `c42ff710` | `ed16da2e` `bcb8260d` | `cpu_moe_half_check.py` | A | V |
| L-013 | Upstream fixes to replaced sources | — | Ported to siblings | `eeb05195` `422f1172` `c5a48604` `d0d14dc8` | `hipcc_probe`, `test_gemv_multirow_tail.py` | A | V |
| L-014 | Upstream fixes after v1.5.3 | — | 41 verbatim cherry-picks | see BACKPORTS | upstream tests (in the suite) | A | U |
| L-019 | Latent upstream fixes after v1.6.0 (PLAN F1.5) | — | 11 cherry-picks (2 with conflicts resolved); `0f685aa9` n/a; `cf15c604` n/a (F1.6) | `194d36d2`…`e53ec9c5` `46c87e8b` | 3 fork tests, 50 cases; old frac kernel hangs the GPU at K = 5.5 | A | V |
| L-021 | WMMA gate arch-locked; DSv4 state untested; no CI | golden recorded on gfx1151; test needs an uncommitted module | verified gfx1100 bits; stub-built compressor test; no-GPU CI | `83f45be6` `b852365e` `d7537407` `17494b4f` | gate 27/27 on gfx1100; 13 cases + mutations; CI steps run locally | A | V |
| L-020 | One job's sampling failure kills the generator | sampling outside `reap_failed_job` | Per-job containment in `iterate_gen` | `c69d1cd9` | `sampling_containment_check.py` 6/6 (old: 5 fail, error latched, pages leaked) | A | V |
| L-025 | turboderp fixes after F1.5: second F1.5 group; v1.6.4–v1.6.5 | drafting job past the cache edge, identity sampler uploading past ids, tokenizer chunking, unchecked hash-routing ids, static workspaces freed at exit, others | 17 cherry-picks (3 with conflicts resolved, routing clamp ported to the sibling, generated sibling regenerated); 47 commits classified | `4658ab54`…`732fa1fb` `ead3eafe`…`1cc11b4a` `2b623239` | 2 fork tests, 17 cases (9 fail on the old code); tokenizer 16; gate on an isolated build | A | V |
| L-026 | GDN b/a GEMV re-read weights per row (MTP verify) | one pass per row | `d33d1869` verbatim + `exl3_fdot2` in the compat layer | `a54dcf03` `752bb673` `05b06b65` | 30-case float64 test; 27B decode +3.75% (A/B) | A | V |
| L-027 | CPU MoE decode/prefill bound by the CPU kernels | no paired AVX512-BW kernels, five-phase decode | 8 turboderp picks (planar AVX2, split-K, two dispatches, L3 order, paired kernels, pinning default) | `373d6a3c`…`aed5f5f8` | tier test bit-identical; half check; Flash-Next prefill +29.7%, decode +8.7%, MTP +20.3% | A | V |
| L-028 | Host stayed confined after the offload model was unloaded (R-015) | placement once per process | last host's shutdown restores the mask | `f85f33d1` | 4 cases | A | V |
| L-029 | Top-P dropped the token crossing P | `cumsum <= p` convention | upstream convention (crossing token kept) + top-K tail | `8c05abfb` `0b2190ca` `0250fb04` | fused sampler 247 (63 fail on old), sampler 157 | A | V |
| L-030 | Split-placement sweep counted MTP draft forwards (`-mcs -mtp`); v1.6.6 fixes | unordered swap registry, MTP head loads first | registry half of `394e4d8b`; 4 clean v1.6.6 picks; 57 commits classified | `1c6e7d7f` `e53d6700` `216f401c` `27db3348` `3eec552f` | 3-case registry test; tier 3 CPU MoE modules | A | V |
| L-032 | Paged prefill tile pick reused across unsplit and split chunks | pick key without the kv split | split flag per candidate tile in the key (`89c35cea`, from `dev`) | `7ca0e884` | 2-case key test (fails on old); paged tests 61; 12k chunked prefill on 27B `-cq 6` | A | V |
| L-033 | Server held 0.7-0.9 GiB of VRAM it never used | load-time chunk size left at 4096 with `-pcs 1024` | `-chunk_size` follows `-pcs` unless given | `87d8e3c6` | server VRAM A/B on both served models; 3-case unit test | A | V |
| L-034 | Empty allocator segments kept after warmup | load and warmup transients | `empty_cache()` after warmup, not with expandable segments | `70be0a05` | server VRAM A/B on both served models | A | V |
| L-035 | gpt-oss decoded to garbage on ROCm | mgemm decode route taken for swiglu_oai, biased, padded experts | route only where `support_quant_paths`; dense per-expert path otherwise | `437a26d1` | `moe_decode_route_check.py` (old FAIL; gpt-oss 10 and Laguna 12 layers pass); server coherent at 22.7 t/s | A | V |
| L-036 | gpt-oss on the server: markup in content, no tool calls, HTTP 400 on turn 2 | server parsed only `<think>`/`<tool_call>`; template reads `thinking`, one call per message | `harmony.py` parser (piece/id control matching), one `ChatOutput` interface, Harmony history normalization | `e76191ca` `02a24b2b` `f2fe11df` `6891e21b` | test_harmony 30, test_chat_output 13 (golden plain), test_messages 21, template 8; live oracle 8/8, API 24/24; Qwen A/B unchanged | A | V |
| L-037 | Muse-Glimmer markup in content, no tool calls; injected reasoning end splitting the answer (L1) | server knew Harmony only; injected tokens equal the model's by id | `MessageFormat` descriptors + one parser; injection window by sample position | `db2066da` `7abb1ba2` `cb09b718` `74be9b37` | test_harmony 33, test_glimmer 15, test_chat_output 16, test_messages 22, template 4; Muse live 8/8, API 24/24; gpt-oss live 8/8, API 24/24 | A | V |
| L-038 | Audit 2026-11-11: held tool call cut by the injected end returned after a UTF-8 repair (A1); history answers starting with or quoting markup emptied (A2); `["string", "null"]` value made a number (A3) | repair fallback dropped injected marks; prefix-based raw-history detection; converted type not checked | marks kept per control token, unknown provenance never the model's own end; whole-text structural recognition; declared-type check in `_convert` | `163a658e` `1d7e1058` `ccc0cece` | test_glimmer 22, test_chat_output 18, test_messages 23, test_tool_calls 18 (new cases fail on old); test_harmony 34; templates 8 and 4; Muse live 8/8, API 24/24 (2026-11-27) | A | V |
| L-039 | Long conversations re-prefilled most of the prompt each turn | a parallel-encode cut inside a whitespace-only line changes the ids | each cut checked on a window of its own text (`51040b65`, `641c26f8`, from `dev`); QSA unload (`43263f24`) | `5792057d` `5c050c33` `318679b4` `2067ec89` `a3cf3cbf` | test_chunking 97; chunk_cut_fuzz 3 models 0 disagree; bench `--traps` 0 mismatches (118868 before); server-shaped prompt reuse 32695/32696 (7955 before) | A | V |
| L-040 | `exl3_mgemm` range filtering past 128 slots wrote past two device arrays (`-mcs`) | RDNA sibling stages the filtered selection in `[128]` arrays with no bound check | upstream's check (`4bd49462`) ported to `exl3_gemm_rdna.hip` | `7311de93` | `test_mgemm_range_filter_bound_.py` 2/2 on gfx1100; gate tiers 2-4 PASS on the rebuilt extension | A | V |
| L-041 | WebUI: proxy navigation ran remote HTML in the UI origin; hard link escaped the tools root on write; slow regex blocked the server; stream hid truncation | proxy served remote content as a document; real-path check does not see hard links; regex on the event loop; marker only in the plain answer | refuse navigations + CSP sandbox/nosniff/attachment; refuse writing multi-link files; grep in a worker with a deadline; marker in the stream | `789f9e30` | `node --test` server + tools 27/27 | A | V |
| L-042 | Server: device error in prefill reaped as one job; unbounded `n`; late Harmony instructions dropped; orphan job on ChatOutput failure; single tool result unchecked; bad counts reach asserts; usage of `n>1` and `include_usage` shape. Python: repeat `apply()` hid a fatal patch failure; stop string leaked after the Unicode repair | containment and validation gaps; state not latched; repair re-decoded the stop string | propagate device errors + exit 3 (`-kof`); `-maxn` and count checks; merge late instructions; cancel on failure; id check; summed usage + final usage chunk; latched fatal; re-cut at the stop string | `811d16ab` `80d3bbd2` | CPU: 15/15 + 2/2 new (fail on old code); server suites 146/147 (pre-existing order failure) | A | V |
| L-043 | Qwen4-35B-A3B failed to load (`expected 160-D embedding rows, got 128`, quantized `embed_tokens`, fp32 routing, `PASS=192` QSA) | hardcoded 160-D n-gram, missing `RowTable`/trellis embedding, no fp32 routing in `routing_rdna.hip`, missing Qwen4 arch/PS_W | `a4ef8836`+RowTable fixes+`head_dim` port+`ngram_lock`; `494edd29`+`a7126b7f` in `routing_rdna.hip`; `3843db68`+`14f23418`+`f7e6a55c`+`5980e873`+`933d91dd`; Codex review fixes (6 rounds); `180bd976` MTP hunk | `9cc35080`..`6a530b12` `77f0b397`..`3bd062eb` `45c5227c`..`e1883481` `8b4c749a` `92a90a7c`..`ef0a5a46` | `gate_min` tiers 1–4 PASS on `8b4c749a` and on the final `develop` (L-043); 54/54 targeted tests on the round 2–6 build; live Qwen4-35B-A3B 256K: vision+tools ok, 246K needle found, decode ~8% faster than official v1.7.0 at `-mcl 21` (72.8–76.0 vs 68.5–69.2 t/s), ~1.3 GiB less VRAM free | A | V |
| L-044 | Fork left ~1.3 GiB less VRAM free than official v1.7.0 on Qwen4 at the same settings | GDN history sized by the MTP head's default (5 fp32 states per slot at `-ndt 2`); `GatedResidual` kept `up_h` and `fn_h` on ROCm | history from the resolved draft length + `Generator` guard; `up_h` released (rebuilt from `upx_h` in prefill); `b87823e6` as opt-in `-rs16` | `9aa412af` `e55fef2b` `4e5b70db` `f1ceb855` `32635f79` `54016f9d` `33f7ee62` `9af8c9bf` `e2578234` | census both engines; A/B 4–5 rounds: free 1292 → 2118 (fp32) / 2452 MiB (`-rs16`) vs official 2608, decode +8–9% over official unchanged; fp16 KL at 128K: Qwen4 at noise, 27B 0.004; unit tests 13 + 5 + 11 | A | V |
| L-045 | Hy4-flash unavailable | Legacy engine registry and server dialect | Native v1.7.2 base and server integration | `00b28b8a` | 81 architectures, 277 CPU checks, Hy4 full cache at ~40K and ~125K, 22-point logit sweep, alternating A/B | A | V |
| L-046 | A sampler failure stops unrelated requests | L-020 missing after the engine merge | Keep the failed row until cleanup | `e451f0af` | CPU injection tests, `sampling_containment_check.py` 7/7 on Qwen3.8-27B | A | V |
| L-047 | Final token bypasses string checks | Premature flush and incomplete character checkpoint | Check constraints before final emission and rewind all held pieces | `e451f0af` | `test_terminal_strings.py` 131/131, 80 API and 72 Hy4 tokenizer cases | A | V |
| L-048 | Filter activation stops unrelated requests | Unhandled exceptions during admission and worker selection | Isolate local errors and drain filter work | `0d4c58fa` | `test_filter_activation.py` 43/43, 10 scenarios on Qwen3.8-27B | A | V |
| L-049 | Banned strings bypass requeue; rewind truncates shared page or emits held stop prefix | Requeue decided before text checks; page hashed before banned check; restored hold emitted before stop check | Defer requeue and page publication until checked; full-hold rewind fallback; keep stop check after rewind | `16f9edec` `d1002ac0` | `test_requeue_strings.py` 155/155, 630 boundary sweep, 8/8 shared-page check, live GPU MTP probe on Qwen3.8-27B | A | V |
| L-050 | Late cancel corrupts new owner's recurrent slots; bad ctor breaks owner; `close()` flush outside inference mode | Unchecked `release_state`/`cancel`/`idle_work`; early `owner_serial` bump; missing `@torch.inference_mode()` on flush | Generation-checked `release_state`; `_owns_cache`/`_closed` guards; validate before takeover; inference-mode flush | `2fc5fb57` `d1002ac0` | `test_cache_slot_ownership.py` 13/13, 550+ CPU generator cases | A | V |
| L-051 | Empty multimodal `TableEmbedding` crash; `RowTable`/host-lock SIGINT and failure-path leaks | Missing `U==0` guard, 2D checks, `defer_sigint`, multi-handle drain, upload-event guard and `mlock` rollback | Restore `util/sigint.py`; harden `TableEmbedding`, `RowTable` (`_make_room`/`_take_pin`, `_wait_handles`, `_retire_decode`, `_gather_rows`, `_decode_pending`, `lookup`), and `lock_host_tensors` | `b9bdf378` `d1002ac0` | `test_qwen4_review_r2_` 28/28, `test_row_table_and_ngram_dim_` 12/12, upstream embedding 76/76 | A | V |
| L-031 | Loop detector: fixed window, flags would go silent with upstream's API | `(window, min_reps)` tuple | upstream detector; server `-lw` as a switch, `-lmr` ignored | `bda909f5` `a8eafdfa` `351831ce` | upstream test 8/8; live Qwen3.8-27B loop stopped at 1030 tokens, no false stop | A | V |
| L-015 | Docs out of date after reformat | — | CLAUDE.md, paths, BACKPORTS docs | see record | — | A | — |
| L-017 | No gate runs on this machine | `run_gates.sh` tied to exlproject/gfx1151 | `bench/gate_min.sh` | `f6908c4b` `fd91a051` | reproduces 2026-10-17 counts | A | V |
| L-018 | WebUI browser test fails (Brave always, Chromium 1/4) | asserted before the request was logged | poll for it | `e10edd30` | 6/6 Brave runs | A | V |
| L-024 | Personal data and workstation paths in tracked files and commit metadata | docs, examples and defaults written for one machine; personal git e-mail | placeholders, `LLAMA_CPP_DIR`, gitignored `CLAUDE.local.md`, CI `check_private_info.py`, fork commits rewritten to the noreply e-mail (250, trees verified), then an AI co-author trailer and machine paths dropped from commit messages | `10bc43c3` `dabb151d` `3d3cab3a` `91451366` `5b820804` `98000d78` | check clean on `develop`; `--self-test` 13 cases | A | V |
| L-016 | — | — | hwlog dropped; backup branch | `192e2a4c` `adf6ae5f` | — | tags `archive/feat-hwlog`, `archive/feat-hwlog-docs` (2026-10-20) | — |

## Open findings

| ID | Problem | Cause | Planned solution | Upstream | Test to add | State | Ev. |
|---|---|---|---|---|---|---|---|
| R-001 | Hang after reload with CPU MoE | seq state survives shutdown | Reset state | `677a1bda` | reload cycles in a subprocess with timeout | Fixed `677a1bda` | V |
| R-002 | IndexError / wrong sizes on reload | stale `cpu_host` | Clear on unload | `6584919d` | same | Fixed `6584919d` | V |
| R-003 | Generator dies (DoS) with DRY + images | MM IDs as indices; sampling outside per-job containment | Bound candidates; IDs as breakers; contain sampling failures per job (F5) | — | DRY + MM unit test; `sampling_containment_check.py` | Fixed `a31239b7` `c69d1cd9` | V |
| R-004 | Checkpoint RAM over budget | ring rows under-counted | Count real tensors | `b995f660` | meta-tensor unit test | Fixed `b995f660` | V |
| R-005 | Stale scores in MLA/DSA single-job | full-width top-k | Narrow scan in C++ | `03d00429` `74d48b7a` `ef55f38b` | long→short contexts, pooled/unpooled, poisoned tail | Fixed `03d00429` `74d48b7a` `ef55f38b` `96838c94` `435850ee` | V |
| R-006 | Confusing JIT on ROCm | ext.py ignores ROCm build | Error with guidance | — | import with ext absent / ABI mismatch | Fixed `d0398fb8` | V |
| R-007 | Memops never used | NVIDIA symbol names | Measure, then port 64-bit HIP memops | `fefe485d` `6681a7e5` | rocprof ceiling; wrap test | P (F7) | P |
| R-008 | RoPE error up to 0.068 at 1M | unreduced angle | `sincos_accurate` | `e6871da4` | upstream long-position test | Fixed `e6871da4` | V |
| R-009 | Server DRY penalizes breakers | candidate filter missing | Align with library | — | breaker-follower unit test | Fixed `a31239b7` | V |
| R-010 | `/health` ok on dead generator | unconditional | Report error | — | server test | Fixed `a31239b7` | V |
| R-011 | Unbounded breaker cache | client-keyed cache | Cap + validate | — | unit test | Fixed `a31239b7` | V |
| R-012 | Failed patches silent | list discarded | Warn; C fatal or strict mode | — | simulated failure | Fixed `99b11a15` `4c9c5f42` `5229567a` | V |
| R-013 | `empty_cache` assert after long runs | stock PyTorch (ROCm) expandable-segments bug: `.item()` on a since-freed block, then `empty_cache()` | Expandable segments off on ROCm (upstream `da7983bc` allocator hunk); a second failure, unbacked memory after an out-of-memory, decided it | `886794a9`, `e97a6ce4` | `tests/test_rocm_allocator_default_.py` (2/4 fail on the old code); `expandable_oom_check.py` 3/4 bad on, 0/4 off; served config fits off (+530 MB) | V | V |
| R-019 | Nearly full GPU with expandable segments on: garbage or a GPU fault | runtime allocations outside torch's pool fail on a device torch maps to the last MiB (Hypothesis) | Trigger removed by R-013's default; server refuses to start below 256 MiB free with segments on, warns otherwise | `886794a9`, `c875e974`, `3ee39855` | `test_headroom.py` (10 cases); garbage config refused at 135 MiB, served config 1187 MiB free | V (mitigation) | P (mechanism) |
| R-014 | MLA absorb may be finite-but-wrong | divisibility without pointer_range | Triage | `6b3d0fe8` | fp32 reference on gfx1100: all variants exact on Triton 3.8 | Closed, not affected (hint: F7.8) | V |
| R-015 | Host affinity stays confined | per-process by design | Resolved on native v1.7.2 (`model.unload()` restores affinity) | native v1.7.2 | reload/unload checks on Qwen4-35B-A3B and Qwen3.8-Flash-Next (36→2→36 and 36→18→36 LPs) | Resolved (native v1.7.2) | V |
| R-016 | Gates not run on gfx1100 | non-portable scripts | Portable gate | `f6908c4b` `fd91a051` | `gate_min.sh` reproduces 2026-10-17 counts | Partly fixed (WMMA golden done in F6.2; `mgemv_check` needs DS4) | V |
| R-018 | QSA/MLA eager bound inert with graphs off | graph_rdna passthrough hands run_gr a non-null Graph* | `96838c94` + `Graph::disabled` in the sibling | `96838c94` | `tests/test_bc_sparse_selection_bounds_.py` (graphs off) | Fixed `435850ee` | V |
| R-017 | Probe compiles gfx110x with 90 KB LDS | probe table not updated with `14cb4922` | Align with setup.py | — | probe vs build flag diff | Fixed `cd3fa172` | V |

## Gaps that could not be reconstructed

1. **Layer A's dated engineering log.** `exlproject/notes`, `exlproject/PLAN.md` and later results
   live outside every repository. Only the copies in git history before `847eab47` are readable.
2. **The legacy v0.0.29 fork.** Repository and author are unknown.
3. **Root causes still unknown:** the ROCm 10 graph-replay fault (L-002), the MTP drafter NaN
   (L-004), the cumulative allocator failure (R-013), the GPU reset during the 2026-10-16 review,
   and the native teardown segfault.
4. **The original `bincount` failure behind L-003.** It was never reproduced, so the fix is
   upstream-confirmed rather than proven here.
5. **Layer A's measurements on gfx1100.** Not repeated. Every C-record performance number is a
   gfx1151 number.
6. **Upstream turboderp's ROCm backend vs this fork's siblings.** Not diffed.
7. **Issue numbers cited by layer A** (#1, #2, #4, #7). They refer to CarouselAether's tracker;
   their content was not retrieved.
