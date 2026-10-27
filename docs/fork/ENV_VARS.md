# Environment variables added or changed by the fork

Upstream variables are documented in [`doc/env_vars.md`](../../doc/env_vars.md), an upstream file
that is not edited here except by verbatim backports. This page lists every variable the fork
**adds**, and every upstream variable whose **default the fork changes**. It was generated from
a grep of `exllamav3_ext/rocm/`, `exllamav3/rocm_py/`, `setup.py`, `rocm_tools/` and `bench/` on
`develop` `9b296a6c`.

When a switch is read:

- C++ switches are read per call, so an in-process A/B works.
- `rocm_py` switches are read at import or load.
- Graph-captured kernels bake their switches in at capture time.

## 1. Kernel and performance switches (C++ and `rocm_py`)

The canonical table, with defaults and effects, is the **Switches** section of
[`RDNA_NOTES.md`](../../exllamav3/exllamav3_ext/rocm/RDNA_NOTES.md). It covers 60+ entries in these
families:

- `EXL3_GEMV*`, `EXL3_MGEMV`
- `EXL3_ROCM_GEMV_TILES`
- `EXL3_ROCM_MOE_*`, `EXL3_ROCM_HALF_*`
- `EXL3_ROCM_ROUTER_*`, `EXL3_ROCM_HC_*`, `EXL3_ROCM_GR_*`
- `EXL3_ROCM_DSA_*`, `EXL3_ROCM_BC_*`
- `EXL3_ROCM_PREFILL_HD*`, `EXL3_ROCM_MLA_LDS_FIT`, `EXL3_ROCM_SMEM_LIMIT`
- `EXL3_ROCM_WMMA_GEMM*`
- `EXL3_RDNA_HGEMM_NARROW_N`, `EXL3_RDNA_SMS_MULT`, `EXL3_RDNA_MOE_TILESIZE_K`
- `EXL3_ROCM_HIP_GRAPHS`
- `EXL3_NGRAM_LOCK_HEADROOM_GB`

The table below lists the switches that are **not** in that table, plus every patch-level
switch. Each patch is described in [PATCHES.md](PATCHES.md).

| Variable | Default | Effect | Kind |
|---|---|---|---|
| `EXL3_ROCM_PATCH` | 1 | `0` skips every `rocm_py` patch | global |
| `EXL3_ROCM_STRICT` | 0 | `1` makes any `rocm_py` patch that fails to apply fatal at import. Correctness patches are always fatal, and the error names the switch that skips each one. | global |
| `EXL3_ROCM_QSA_TAIL` | — | **Retired 2026-10-20** (`17d6d7d4`): the C++ bound covers it (L-008, R-005). The variable is no longer read. | — |
| `EXL3_ROCM_MLA_ABSORB_DIV16` | 1 | 16-byte pointer hint for the MLA absorb kernel on Triton < 3.8 (C-028) | correctness |
| `EXL3_ROCM_PREFILL_SPLITS` | 1 | Prefill kv splits from the real kv length (C-030) | perf |
| `EXL3_ROCM_PREFILL_SPLIT_KV` | 4096 | Kv tokens per split program | perf |
| `EXL3_ROCM_KV_UPDATE_ROWS` | 1 | Row-tiled KV-cache append, bit-identical (C-030) | perf |
| `EXL3_ROCM_MGEMM` | 1 | `0` brings back the legacy MultiLinear and bsz-1 MoE guards | legacy |
| `EXL3_ROCM_MOE_DISABLE` | 0 | `1` disables fused block-sparse MoE | legacy |
| `EXL3_ROCM_MOE_TORCH` | 0 | `1` forces MoE compute to torch | bisect |
| `EXL3_ROCM_ROUTING_TORCH` | 0 | `1` forces torch routing | bisect |
| `EXL3_ROCM_FORCE_TORCH` | 0 | `1` runs every EXL3 Linear through reconstruct + hgemm | bisect |
| `EXL3_ROCM_MOE_MTILE` | 0 | `1` enables upstream's fused-MoE row-tile tiers | legacy |
| `EXL3_ROCM_ROUTER_STD_MR` | — | **Retired** at v1.5.3. RDNA_NOTES still lists it. | retired |

Debug and benchmark variables that are read only by tools: `EXL3_DSA_SWEEP` /
`EXL3_DSA_SWEEP_LIST` (`bench_dsa_decode.py`) and `EXL3_ROCM_GR_DPP` (`gr_mix_bench.py` only;
probably dead).

## 2. Build-time variables

| Variable | Read by | Effect |
|---|---|---|
| `EXL3_BACKEND` | `setup.py` | `rocm` / `cuda`; otherwise inferred from the installed torch |
| `PYTORCH_ROCM_ARCH`, `GPU_ARCHS` | `setup.py` | Target archs (`PYTORCH_ROCM_ARCH` wins) |
| `ROCM_PATH`, `ROCM_HOME` | `setup.py`, `build_rocm10.sh` | SDK root (the pip SDK root on ROCm 10) |
| `MAX_JOBS` | `setup.py` | Parallel hipcc jobs; the default is bounded by RAM (~2.5 GB/job) |
| `EXL3_RDNA_MOE_TILESIZE_K` | `setup.py` | `16` forces the single-K MoE path (first bisect step) |
| `EXL3_SKIP_ROCM_VERSION_CHECK` | `setup.py` | Skips the ROCm ≥ 7.2.4 check (not advised) |
| `EXLLAMA_VERBOSE_BUILD` | `setup.py` | Verbose build output |
| `GPU_ARCH`, `PROBE_JOBS` | `rocm_tools/hipcc_probe.sh` | Probe arch (default from rocminfo) and parallelism (4) |

Compile-time macros (pass with `-D`, not as environment): `EXL3_MOE_PIPE_PROF` (MoE phase timers),
`EXL3_HALF_U_T1` / `EXL3_HALF_U_T2` (half-rate U sweep), `EXL3_RDNA_SMEM_MAX` and
`EXL3_ROCM_CG_ALIAS`.

Names such as `EXL3_GEMV_SPLITK_MAX_TILES` (2048), `EXL3_GEMV_TILES_TMAX`,
`EXL3_RDNA_SHAPE4_N`, `EXL3_RDNA_NORM_LANE0`, `EXL3_RDNA_AUTOTUNE_GRAPH` and
`EXL3_RDNA_GEMV_GRAPH` appear in code comments and docs. They are compile-time constants or names
of guards, **not** environment variables.

## 3. Upstream variables whose default the fork changes

| Variable | Upstream default | This fork | Where |
|---|---|---|---|
| `EXL3_ROCM_HIP_GRAPHS` (fork variable) | — | library: off on every runtime. The server also sets `0` unless set. | `graph_rdna.hip`, `server.py` (L-002) |
| `EXL3_MOE_CPU_PIN` | Linux 0 at v1.6.0 (`63a1957f`); turboderp restored 1 in `b28e19da` | library: 1 (`b28e19da` backported 2026-10-27, L-027). Server: `1` unless set (L-010, kept). | `moe_mul1.cpp`, `server.py` |
| `EXL3_MOE_CPU_THREADS` / `EXL3_MOE_HOST_CORES` | physical cores − 1 | Server without `-mct`: one worker per physical core, host on SMT siblings | `server.py` (L-011) |
| `ROCPROFILER_REGISTER_ENABLED` | unset | `0` unless set (backport `95de0ad0`) | `exllamav3/__init__.py` |

## 4. Server, WebUI and tests

| Variable | Used by | Effect |
|---|---|---|
| `EXL3_TEST_CHROMIUM` | `exl3_webui/tests/browser.mjs` | Browser binary for the Playwright suite |
| `EXL3_API_KEY`, `EXL3_BACKEND_URL`, `EXL3_UI_URL` | `exl3_webui/tests/real-smoke.mjs` | Real-model smoke test targets |
| `EXL3_SERVER_MIN_FREE_VRAM_MB` | `server.py` | VRAM that must stay free after warmup on the GPUs in use (default 256; 0 disables; a whole number, checked before the load). Below it the server warns, or refuses to start with expandable segments on under ROCm (R-019) |
| `EXL3_WEBUI_CALLER_CWD` | `server.py` → WebUI | Internal: resolves `-webui_tools_root` relative to the caller |
| `EXL3_REGRESS_ALLOW_BOOST` | `bench/regress.sh` | Allow runs with CPU boost on (results not comparable) |
| `EXL3_REPO` | `rocm_tools/gap_profile.py` | Repo path. The default points at CarouselAether's machine. |

## 5. Upstream variables worth knowing on ROCm

These come from upstream. They are listed here because ROCm diagnosis uses them:

- `EXL3_EXPANDABLE_SEGMENTS` (default on, **ignored on ROCm** since 2026-10-21): caching-allocator
  expandable segments. On a HIP torch exllamav3 leaves them off (upstream `da7983bc`): stock
  PyTorch on ROCm then fails `torch.cuda.empty_cache()` after `.item()` on a since-freed block,
  and after an out-of-memory hands out memory that reads back as zeros (R-013).
  `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` still opts in, with both failures; it saves
  about 530 MB on Qwen3.8-Flash-Next. Check a new torch with `rocm_tools/expandable_oom_check.py`
  first.
- `EXL3_MOE_CPU_WIDE`: wide CPU MoE GEMV.
- `EXL3_GDN_PROJ_FP32` and `EXL3_GDN_CONV_TOKEN_MAJOR`: GDN prefill numerics, A/B handles kept at
  the v1.5.3 sync.
- `EXL3_MOE_CPU_START_TIMEOUT`: CPU MoE worker start timeout, 60 s.
- `EXL3_MOE_HANDOFF_PROF`, `EXL3_MOE_TILE_N`: upstream variables, documented in `doc/env_vars.md`.
  The ROCm siblings `moe_handoff_rdna.hip` and `exl3_moe_rdna.hip` read them unchanged.
- `EXL3_MOE_POOL_PRIME`: an upstream variable read in `cpu/moe_handoff.cu` and its sibling. It is
  **not** described in `doc/env_vars.md`. Default on; `0` skips `exl3_moe_cpu_pool_prime(threads)`
  before the worker reports ready (`cpu/moe_handoff.cu:277`).
