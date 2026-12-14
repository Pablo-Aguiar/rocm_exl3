# Divergences from upstream

## Current surface: native v1.7.2 (`896a4f12`, 2026-12-14)

Since adopting turboderp's native ROCm backend ([ADR-008](DECISIONS.md)), the fork modifies
**zero upstream C++/HIP/CUDA files** and **9 upstream Python files** under `exllamav3/`:

```sh
git diff --stat 896a4f12 -- exllamav3/exllamav3_ext/          # empty
git diff --stat 896a4f12 -- exllamav3/                        # 9 Python files
```

| File | Purpose | Record |
|---|---|---|
| `exllamav3/generator/draft_confidence.py` | Ignore non-finite draft scores instead of raising | L-004, L-045 |
| `exllamav3/generator/generator.py` | Per-job sampling/filter error isolation, cache slot ownership, constructor validation, `@torch.inference_mode()` on close flush | L-045, L-046, L-048, L-050 |
| `exllamav3/generator/job.py` | Terminal & requeue stop/banned-string enforcement and deferred page publication | L-047, L-049 |
| `exllamav3/generator/async_generator.py` | Guard `cancel()` after `close()` while waking parked consumers | L-050 |
| `exllamav3/cache/cache.py` | Generation-stamped idempotent `release_state()` | L-050 |
| `exllamav3/modules/embedding.py` | Handle empty multimodal `TableEmbedding.decode()` (`U == 0`) | L-051 |
| `exllamav3/modules/row_table.py` | 2D shard validation and `SIGINT`/error-safe staging and gather-handle draining | L-051 |
| `exllamav3/util/memory.py` | `SIGINT`-safe `lock_host_tensors()` rollback | L-051 |
| `exllamav3/util/sigint.py` *(added)* | `defer_sigint()` helper for resource ownership transitions | L-051 |

Exact removal criteria for each file are tracked in
[`rocm_patches/UPSTREAM_PY_CHANGES.md`](../../rocm_patches/UPSTREAM_PY_CHANGES.md). Fork-only
additions live outside `exllamav3/`: `rocm_tools/exl3_server/`, `rocm_tools/exl3_webui/`,
`bench/gate_min.sh`, flat fork tests `tests/test_*.py`, and `docs/`.

---

## Historical inventory: legacy v1.5.3 line (`906a7929`, archived)

This section records the earlier comparison of `develop` (`906a7929`) against two upstreams before
the native v1.7.2 transition:

- the turboderp tag it derives from (**v1.5.3**);
- turboderp's current `master` (**`a3bfbfd0`, v1.6.3**, fetched 2026-10-17).

Commands to reproduce the raw data:

```sh
git diff --stat v1.5.3 develop                       # whole surface
git diff --name-status v1.5.3 develop -- . ':!exllamav3/exllamav3_ext/rocm' \
    ':!exllamav3/rocm_py' ':!rocm_tools' ':!rocm_patches' ':!bench' ':!docs'   # upstream-owned files
git log --format=%b v1.5.3..develop | grep 'cherry picked from'               # backports
```

## 1. Size of the surface

At `906a7929` the diff touches 328 files (+77,688 / −933). Most of it is in fork-owned
directories that do not exist upstream:

| Path | Files | Lines added |
|---|---|---|
| `exllamav3/exllamav3_ext/rocm/` | 132 | +48,250 |
| `rocm_tools/` (incl. server 10 files, WebUI 16 files) | 63 | +14.2k |
| `exllamav3/rocm_py/` | 5 | +2.9k |
| `bench/` | 13 | +2.7k |
| `docs/` (before this consolidation) | 1 | +573 |
| `rocm_patches/` | 2 | +97 |
| `requirements_rocm*.txt` | 2 | +124 |

That leaves **85 upstream-owned paths** that differ from v1.5.3. Their origin is listed in
section 2.

> README "What this fork changes" used to state that seven upstream files differ. That figure
> describes layer A against v1.5.3. Layer B's backports account for most of the 85 paths.

## 2. Upstream-owned files that differ from v1.5.3, by origin

### 2.1 Layer A edits (CarouselAether)

| File | Change | Record |
|---|---|---|
| `setup.py` | ROCm backend, `ROCM_EXCLUDE`, hipcc builder, guards | C-001, C-002 |
| `README.md` | Fork section at the top, upstream README below | — |
| `.gitignore` | `.rocprofv3/`, `bench/results/` | C-034 |
| `exllamav3/__init__.py` | `rocm_py.apply()` hook at the end | C-004 |
| `architecture/dflash.py`, `architecture/dflash_laguna.py`, `modules/arch_specific/dflash.py`, `generator/generator.py` | DFlash draft rows (`draft_rows`, `draft_block_rows`) | C-029 |
| `requirements_rocm.txt`, `requirements_rocm10.txt` (added) | ROCm install stacks | C-002 |

### 2.2 Layer B edits that are not backports

| File | Change | Record |
|---|---|---|
| `exllamav3_ext/reduction.cuh` | Lane-0 block-sum store | L-001 |
| `generator/draft_confidence.py` | Non-finite scores ignored and logged | L-004 |
| `CLAUDE.md` (added) | Contributor and agent guide | L-015 |
| `tests/test_draft_confidence_nonfinite.py` (added) | Test for L-004 | L-004 |
| `generator/generator.py` | Per-job containment of sampling failures (`iterate_gen`) | L-020 |
| `tests/test_sampling_error_class_.py` (added) | Test for L-020 | L-020 |

### 2.3 Verbatim turboderp backports (61 commits and one partial, `da7983bc`'s allocator hunk; full list in `UPSTREAM_BACKPORTS.md`)

Files:

- **Python:**
  - `__init__.py` (`95de0ad0`; the `da7983bc` allocator hunk)
  - `generator/{job,generator,async_generator}.py`
  - `generator/sampler/custom.py`
  - `cache/{cache,dsa,recurrent}.py`
  - `loader/safetensors.py`
  - `model/{config,model,model_ls,moe_cpu_host}.py`, `model/moe_cpu_affinity.py` (added)
  - `model_init.py`
  - `modules/{attn,block_sparse_mlp,block_sparse_mlp_cpu,dsv4,embedding,gated_delta_net,linear,mlp,ple,pos_embedding,short_conv,sliding_attn,moe_batch_recon}.py`
  - `modules/arch_specific/{dflash2,glm4v}.py`
  - `modules/quant/exl3_lib/quantize.py`
  - `architecture/{glm4v,glm4v_moe,muse_glimmer_assistant,olmo3,qwen3_5,qwen4_exp,spark2_5}.py`
  - `conversion/{measure_model,quant_config}.py`
  - `tokenizer/tokenizer.py`
  - `util/{device_copy,memory,rope}.py`
  - `doc/env_vars.md`
- **C++/CUDA compiled as-is on ROCm:**
  - `bindings.cpp`, `stloader.*`, `stloader_cu.cu`, `cuda_host.cpp`, `dsa_topk.cu`
  - `generator/{rep_pen,sampling_basic}.cu`, `quant/{frac,util}.cu` (2026-10-20, L-019)
  - `cache/q_cache_kernels.cuh`
  - `cpu/moe_mul1.{cpp,h}`
  - `libtorch/gated_delta_net.cpp`
  - `moe_unswizzle.*`
  - `quant/quantize_tiles_kernel.cuh`
  - `quant/comp_units/exl3_moe_inst_h*` (9 added; excluded on ROCm), `exl3_moe_instances.cuh`
  - `quant/exl3_moe.cu`, `quant/exl3_moe_kernel.cuh` (excluded on ROCm; the sibling got the fix)
  - `rope.cu` (excluded; the sibling was regenerated)
- **Tests:** `tests/test_{dflash2,job_params,kv_quant,gemv_multirow_tail,moe_cpu_host_affinity_}.py`;
  fork tests carrying upstream cases: `tests/test_{ext_latent_fixes_v163,recurrent_state_allocation,recurrent_checkpoint_budget}_.py` (L-019).

Of these paths, 25 are now **byte-identical** to turboderp `master`, which means no divergence
remains, for example `glm4v.py`, `qwen3_5.py`, `stloader.*`, `q_cache_kernels.cuh` and
`util/device_copy.py`. The other paths differ only because upstream kept changing them.

## 3. Classification by kind

| Kind | Items |
|---|---|
| **Upstream bugs fixed in the fork, before or independently of upstream** | Lane-0 RMSNorm store in `rope` (C-006, latent upstream); block-reduce lane-0 (L-001, = turboderp `96d4db13`); QSA stale scores (L-008, = `03d00429` in C++); prefill split heuristic (C-030, = `79d0b817`); tile shapes that do not divide (C-007); non-finite draft confidence (L-004) |
| **ROCm/HIP-specific bugs fixed locally** | Split-K defects in siblings (C-005); dual HIP runtime `dlopen` (C-003); graph replay corruption and NULL faults (C-009, L-002); `--offload-arch` iGPU stub (C-002); 64 KB LDS (C-002, C-010); pageable non-blocking copies (L-003, = `6b972df1`); MLA absorb miscompile on Triton < 3.8 (C-028); MLA LDS overflow (C-027); triton `hsaco` key (C-004) |
| **Adaptations required by AMD hardware** | Shim and build (C-001, C-002); siblings for every PTX source (C-005, ARCHITECTURE §2); disabled stubs (int8 GEMV, `hgemm_f16acc`, `exl3_moe_coop`, TP); MoE bszN reroute (C-012); RDNA4 per-expert MoE (C-010); declining det-router siblings (C-025) |
| **Numerical precision and integrity** | Split-K NaN (C-005); fp16 overflow in CPU-offload prefill (L-003, = `2b8d462c`); half-integer CPU MoE decoding garbage (L-012, = `c42ff710`); WMMA fp32 accumulation not IEEE-exact, a property of the silicon handled by a golden gate (C-033); **open:** RoPE drift (R-008), MLA absorb hint completeness (R-014) |
| **Performance and memory** | Every C-008…C-024 and C-026 record; CPU MoE pinning and thread count on this machine (L-010, L-011); router int8 tables not built (memory) |
| **Features added or changed** | Server and WebUI (C-031, L-006, L-007, L-009); n-gram table lock (C-023); `-pcs` and warmup; DFlash draft rows (C-029) |
| **Behaviour changes vs upstream** | HIP graphs off on ROCm (L-002; upstream did the same in `96838c94`); server-only defaults `EXL3_MOE_CPU_PIN=1` and one worker per physical core; server sets `EXL3_ROCM_HIP_GRAPHS=0`; `ROCPROFILER_REGISTER_ENABLED=0` (backport); JIT on ROCm to become an error (ADR-006, planned) |
| **Workarounds and limits** | QSA tail patch (to be replaced by C++); `os._exit` at server exit (teardown segfault); `-asnf` must not be used; TP unavailable; RDNA4 compile-only; WMMA GEMM untested on gfx1100 hardware (C-016) |
| **Redundant or likely redundant after upstream updates** | `EXL3_ROCM_PREFILL_SPLITS`/`KV_UPDATE_ROWS` vs `79d0b817`; `93e2f589` vs `96d4db13`; the server's pin override vs `b28e19da`; the server's `image_token_id` fallback (`c080e6e9`), redundant on `develop` since `cc29deed` was applied (2026-10-21) and kept on purpose; the whole of layer A vs turboderp's native ROCm backend (ADR-008, not audited). (`EXL3_ROCM_QSA_TAIL`, superseded by the applied C++ fix, was retired on 2026-10-20.) |

## 4. State against turboderp `master` (v1.6.3)

- **Already carried:** 61 commits, plus the allocator hunk of `da7983bc` (2026-10-21, R-013); see
  `UPSTREAM_BACKPORTS.md` § Applied.
- **Equivalent fixes carried under other shas:** `96d4db13`, `79d0b817`. `96838c94` was listed
  here, but it was equivalent only in its default. It was applied on 2026-10-17 (R-018).
- **Pending, triaged on 2026-10-17:** 114 non-merge commits after `151539c7`. The fixes that apply
  to this fork are listed in `UPSTREAM_BACKPORTS.md` § "After v1.6.0" and scheduled in
  [PLAN.md](PLAN.md) F1/F2.
- **Not applicable by design:**
  - turboderp's own ROCm backend: `da7983bc` (except its allocator hunk), `0ca49f29` and the rest of
    that set;
  - tensor parallelism;
  - CUDA-only paths;
  - Windows.
- **Not audited:** a file-by-file diff of turboderp's `exllamav3_ext/rocm/` against this fork's
  siblings. Only `cc50bbb2` has been identified as a fix to shared RDNA code (L-013). This audit
  is the input to ADR-008.
