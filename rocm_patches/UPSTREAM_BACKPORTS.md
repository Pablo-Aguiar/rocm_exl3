# Backports from turboderp-org/exllamav3 after v1.5.3

This fork tracks CarouselAether/rocm_exl3, which sits on turboderp's v1.5.3. Turboderp's
`master` has moved on: 131 commits as of `151539c` (2026-10-07), released as v1.5.4 and v1.6.0.
v1.6.0 also brings turboderp's own ROCm backend, which folds in this fork's RDNA work under a
different layout. This file records which of those commits this fork carries and why the rest
were left out. It was triaged on 2026-10-10 against CarouselAether `main` at `5226de5`.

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
- `96838c9` (HIP graphs off by default) is on `fix/rocm-hip-graphs-default`.
- `79d0b81` (prefill split fix, row-tiled KV append) corresponds to CarouselAether `1132e76` (`EXL3_ROCM_PREFILL_SPLITS`, `EXL3_ROCM_KV_UPDATE_ROWS`), which is in `main`.

## Not applied

| reason | upstream commits |
|---|---|
| Upstream's ROCm port: the fork has its own siblings, build and `rocm_py` | `da7983b` `0ca49f2` (except `host_to_device`) `25aa7cb` `f880735` `551356e` `8f39dce` `f1cf869` `926c6f8` `1c9faa2` `44f6474` `233f890` `a8fe598` `d68e8fb` `1c0c0ad` `9c10acc` `1426f1c` `a3e4cac` |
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
