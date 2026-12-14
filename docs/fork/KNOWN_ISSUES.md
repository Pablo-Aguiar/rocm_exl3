# Known issues, limitations and troubleshooting

## Native v1.7.2 candidate

- A fatal allocation or forward error can leave partial state or outstanding filter
  work. Close the generator and create another instance before serving new requests.
  L-048 covers job-local filter errors. It does not provide recovery after a device fault.
- Under banned strings across a requeue (L-049), calling `set_banned_strings()`
  mid-segment on a job queued without banned strings carries no hold reserve until the
  next requeue (holds at the boundary are suppressed rather than leaked), and a hold
  that defers a requeue past an aligned boundary can miss exact recurrent/MTP stash
  reuse on the next segment. Live GPU verification with `Generator.iterate()` + MTP
  (`-mtp -ndt 3`, `recurrent_checkpoint_interval=256`, `max_rq_tokens=256`,
  `Qwen3.8-27B`) passed in M4 (3 requeues, 88 banned-string rewinds, 322 holds, 0
  leaks, intact page table and recurrent slots including mid-generation cancel).
- `Generator.close()` drops remaining active jobs without returning their recurrent
  slots to `cache.free_list` (L-050). Creating a replacement `Generator` resets slots
  automatically; callers reusing a `Cache` directly without a new `Generator` must
  call `cache.reset_states()` first.
- On ROCm the candidate leaves expandable segments disabled by default. Unlike
  the earlier L-022 implementation, `EXL3_EXPANDABLE_SEGMENTS=1` explicitly enables
  them unless overridden by `PYTORCH_HIP_ALLOC_CONF` / `PYTORCH_ALLOC_CONF`. Leave
  `EXL3_EXPANDABLE_SEGMENTS` unset on the validated profiles (the server headroom
  guard L-023 still refuses low-headroom starts when expandable segments are active).
- `TableEmbedding` `U==0`, `RowTable` rank/SIGINT/failure-path ownership and
  host `mlock` rollback are restored in L-051; unmodified upstream C++ still checks
  only dim 0 of `routing_std_logits` bias/scale (not 1D rank or `scores` contiguity),
  validates `routing_gemv_f32` by element count (`numel == R * k`) rather than
  `hidden.size(-1) == k`, and omits a cross-device check in `ngram_dequant` (Python
  callers pass contiguous `(bsz, hidden_dim)` tensors and allocate `out` on
  `rows.device`).
  The legacy L-022 and L-044 tests have been reconciled to the native v1.7.2 APIs;
  live M4 measurements on `Qwen3.8-27B` confirm default `fp16` GDN recurrent state
  saves 576 MiB VRAM vs `-rs32` (`VRAM_min` 4,914 vs 4,340 MiB) with 10/10 top-1
  agreement up to 98K tokens (`KL_med = 6.25e-5`, `KL_max = 1.13e-4`) and 2/2 ~100K
  needle matches.
- Paired M4 A/B benchmarks on all four local models (gfx1100, torch `2.13.0+rocm10.0.0`)
  match official `v1.7.2` within ±1.6% across non-MTP decode, MTP decode, and 100K–125K
  prefill/decode, and show no >5% regression against the legacy `develop` (`b5536591`)
  fork (`~100K` prefill within −2.6%, decode +1.5% to +25.5%, +451 to +1,511 MiB free
  VRAM). Deferred performance ports (C-024, C-029, L-027) remain intentionally unported.
  The older platform notes below describe the previous backend unless verified on the
  native candidate.

## Limitations by design

| Area | State | Reference |
|---|---|---|
| Tensor parallelism | Not available on ROCm. `parallel/` is excluded and stubbed. The `-tp` flags exist but cannot work. | ADR-007 |
| int8 GEMV, `hgemm_f16acc`, `exl3_moe_coop` | Disabled stubs. `rocm_py` reroutes the coop MoE decode. | ARCHITECTURE §2 |
| RDNA4 (gfx12) | Compile-only. MoE uses the per-expert path. The gfx12 WMMA port (`upstream/rdna4` `b5151ad0`) is not merged. | C-010 |
| WMMA GEMM backend on gfx1100 | Uses the vendored library's gfx1100 table, which is untested on hardware | C-016 |
| HIP graphs | Off by default. `EXL3_ROCM_HIP_GRAPHS=1` is for experiments only. | ADR-004 |
| Quantization / conversion on RDNA | Untested in this fork. The dense quantizer specialisations are not ported. | C-005, `quantize_rdna.hip` header |
| Sliced mgemm, batched reconstruct, MoE row-tile tiers | Off; unvalidated on RDNA | PATCHES |
| WMMA fp32 accumulation | Not IEEE-exact on gfx11. This is a property of the silicon, guarded by a golden-file gate. | `docs/RDNA_WMMA.md` §8 |
| Windows | Not validated | OVERVIEW |
| Greedy determinism | Split-K atomics make greedy outputs non-deterministic between runs | ADR-011 |
| Harmony (gpt-oss) on `exl3_server` | Supported since L-036 (`rocm_tools/exl3_server/harmony.py`). Limits: one tool call per response (the model stops at `<|call|>`); built-in tools (`python`, `browser.*`) are not run, their calls come back as reasoning; the template renders tool results as JSON strings (`|tojson`), not raw as in the Harmony cookbook; a turn's analysis is dropped from later prompts after its final answer (Harmony's rule) and a tool call re-renders in the template's header form, so the prefix cache re-prefills from there each turn; system/developer messages after the first turn are merged into the opening instructions, marked as sent later (L-042; before, the template dropped them), and such a merge is refused with 400 when the instructions carry an image; `banned_strings` that match control text break the format; the WebUI's reasoning Off (`enable_thinking`) does nothing on gpt-oss. In the output a control string written with ordinary tokens is told apart by token piece and id; the one miss is a multi-token chunk that went through the job's UTF-8 repair or was cut by a stop string and also holds a real control token of the same kind. History has no token ids: assistant text is parsed as Harmony only when the whole text is raw output (whole messages with well-formed headers, possibly opening inside a body or ending in a cut header); anything else, such as an answer that quotes the markup, is kept verbatim (L-038). An end of reasoning injected after the model already opened its answer is dropped by position (L-037), also in a chunk that went through the UTF-8 repair (L-038); the exception is a job without the sampling counters, where the answer can still get a blank-line break. Stop words that occur in headers (`final`, `assistant`) end the response inside a header. | [../plans/harmony-integration.md](../plans/harmony-integration.md), TESTING 2026-11-10 |
| `exl3_server` job queue | Meant for one user. `-maxn` (default 16) bounds the choices of one request, but nothing caps the jobs queued across concurrent requests (accepted in the 2026-12-01 review). | L-042 |
| Generator failure in `exl3_server` | A failure not contained to one request (decode, drafting, a device error in prefill) ends the process with code 3 after a 2 s grace, so a supervisor restarts it clean; with `-kof` it stays up and answers 503 until restarted. | L-042, R-020 |
| Control-token text in request messages | The rendered prompt is encoded with special tokens on, so a user or system message that contains a special token's text (`<|channel|>`, `<think>`, `<|im_end|>`) reaches the model as that token. All models; seen while testing Harmony (2026-11-10). | — |
| Muse-Glimmer on `exl3_server` | Supported since L-037 (same parser as Harmony). Limits: tool calls are sent whole when their message ends, not streamed piece by piece; with tools declared, any recipient other than `self`/`user` is a tool message and the `<atem:invoke>` names decide (filtered by the declared tools); a call cut by `max_tokens` or a stop string comes back as content, never as a call; history is parsed as Glimmer only when the whole text is raw output (whole messages, as for Harmony; L-038), and text sent next to tool calls is kept in the reasoning (its template renders only reasoning and calls there); the server's `-vision` path is not built for its image/video processor. | [../plans/glimmer-and-injection.md](../plans/glimmer-and-injection.md) |
| CPU MoE offload (`-mcl`) | Needs mul1 codebook weights, as upstream. mcg models whose weights exceed the GPU (gemma-4-26B-A4B 6.10bpw, 20.9 GiB without vision; Step-3.7-Flash 2.52bpw, 64 GB) cannot run on 20 GiB. The CPU kernel (`cpu/moe_mul1.cpp`) relies on mul1 being affine in a byte-sum, which turns the expert GEMM into int8 dot products; mcg has no such form. Use a mul1 quant to offload, or a lower bpw that fits the GPU (gemma-4-26B-A4B at ~4 bpw is ~13.7 GiB; its cache is ~220 KiB/token at fp16). | TESTING 2026-11-10 |

## Open bugs

These are the confirmed open defects, in plan order (details in
[../changes/reviews.md](../changes/reviews.md)):

| ID | Summary | Workaround until fixed |
|---|---|---|
| R-014 | MLA absorb pointer hint may be finite-but-wrong on Triton 3.7.1 (upstream `6b3d0fe8`) | Use the ROCm 10 / Triton 3.8 stack |
| R-007 | CPU MoE stream memops never resolve on ROCm (flag kernels used); not a bug, a performance item | — |
| R-015 | CPU MoE host affinity stays confined after unloading an offload model | **Resolved on native v1.7.2** (verified in M4 on `Qwen4-35B-A3B` `-mcl 24` and `Qwen3.8-Flash-Next` `-mcl 45 -mct 18`: `model.unload()` restores the original 36-LP affinity mask, exits workers cleanly, and leaves zero `/dev/shm` leaks) |

Fixed on 2026-10-21: the allocator failures (R-013), by leaving PyTorch's expandable segments
off on ROCm. That also removes the trigger of R-019 (garbage output from a server left with
almost no free VRAM), and the server now refuses such a start when the segments are opted in. Opting back in (`PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`) brings back both
the `empty_cache()` error and memory that reads back as zeros after an out-of-memory.

Fixed on 2026-10-17 (see [../changes/reviews.md](../changes/reviews.md) "Status"):

- CPU MoE reload hang and `IndexError` (R-001, R-002);
- the DSv4 checkpoint RAM budget (R-004);
- DRY with images, breaker penalties, the unbounded cache and `/health` (R-003, R-009, R-010,
  R-011);
- stale sparse scores with graphs off (R-005, R-018);
- RoPE drift (R-008);
- the JIT on ROCm (R-006);
- silent patch failures (R-012);
- the probe LDS budget (R-017).

Fixed on 2026-10-20:

- one job's sampling failure (filter, sampler, stop-string step) no longer stops the generator for every
  request (R-003 generator side, L-020);
- 11 latent upstream fixes (L-019), among them a GPU hang in the fractional trellis pack/unpack at
  K >= 5.5 (conversion only), the penalty range off by one, and identical Gumbel noise across a batch.

These need an extension built from `develop` at or after the 2026-10-17 merges. The extension
installed earlier keeps the old kernels until it is rebuilt with `rocm_tools/build_rocm10.sh`.

| — | Native SIGSEGV at process exit after a model load | **Not reproduced on ROCm 10** (2026-10-27): twelve normal exits (Qwen3.8-27B with and without MTP and `-cq 4`, Qwen3.8-Flash-Next with `-mcl 41 -mtp`, with and without an explicit unload) all returned 0. Recorded on layer A's gfx1151; the README attributes an exit segfault to ROCm 7.2.x's `libhsa-runtime64` (issue #2). Tools and the server still exit with `os._exit`, which costs nothing. |

## Troubleshooting

### Segfault inside `hipLaunchKernel` on the first kernel, or "Memory access fault"

- **Check VRAM first.** Measured on 2026-10-10: `-asnf` (skip the autosplit measuring forward)
  lets a configuration that does not fit load. It then segfaults on the first new kernel
  (Qwen3.8-Flash-Next with `-vision -cs 153600 -cq 6 -mcl 38 -mtp`). **Do not pass `-asnf`.**
  Without it the loader refuses with "Insufficient VRAM", and `-mcl 40` fits.
- `HIP_ENABLE_DEFERRED_LOADING=0` cannot be used to test this: torch aborts on missing rocprim
  symbols.
- **Memory access fault at address `0x1000` in long sessions:** make sure HIP graphs are off. The
  server logs "HIP graphs off" at startup.
- **Faults within minutes of serving a QSA model:** check that the installed extension includes
  the C++ top-k bound (built from `develop` at or after `a858f1dd`); run
  `rocm_tools/qsa_select_check.py`. The Python safety net (`EXL3_ROCM_QSA_TAIL`) was retired on
  2026-10-20.
- **A fault right after starting a server while the previous one is still exiting** was seen
  once. Wait for the old process to end.

### NaN, `!!!!` loops, or `bincount only supports 1-d non-negative integral inputs`

- `rocm_tools/nan_trace.py` takes the server's `model_init` flags and reports the first module
  with a non-finite output during prefill. It also reports router calls that selected `-1`, and
  the largest outputs of the CPU-offload reconstruct linears.
- An endless `!` loop on an MLA model means NaN logits decoding to token 0. Check the MLA absorb
  patch (C-028, R-014).
- Bisect order for MoE:
  1. `EXL3_RDNA_MOE_TILESIZE_K=16`, then rebuild;
  2. `EXL3_ROCM_MOE_PIPE=0`;
  3. `EXL3_ROCM_MOE_MGEMM_ROUTE=0`;
  4. `EXL3_ROCM_MOE_TORCH=1`.

  For routing, `EXL3_ROCM_ROUTING_TORCH=1`. For any Linear, `EXL3_ROCM_FORCE_TORCH=1`. Then
  `EXL3_ROCM_PATCH=0` to rule out the `rocm_py` patches.
- A quant with 1.5/2.5/3.5 bpw experts under `-mcl` needs `c42ff710` (on `develop`). Check
  `bits_per_weight` in `quantization_config.json`.

### Reasoning stops right after `<think>` or loops (MoE offload)

The quant has half-integer expert rates (see above), or the sampler has an unbounded
`penalty_range` (a client setting; C-009).

### Prefill slower than expected with `-mcl`

The CPU MoE pool should have one worker per physical core. The server does this without `-mct`
(L-011). Pinned workers are faster on this machine (L-010).

### Build problems

- `pip install .` without `--no-build-isolation` fails by design.
- A second AMD GPU (an iGPU) at link time breaks comgr. `setup.py` passes `--offload-arch` (C-002).
- Never build in tmpfs `/tmp` on a machine with little RAM headroom.
- `hipcc_probe.sh` uses a different LDS budget from the build on gfx110x (R-017).

### Profiling

- rocprofv3 needs the normal exit to write its CSV, so tools that call `os._exit` produce none.
- torch's bundled rocprofiler libraries must be moved aside.
- Kineto device capture can wedge machine-wide after a SIGSEGV'd HIP process.

Details in RDNA_NOTES "Profiling on this machine".
