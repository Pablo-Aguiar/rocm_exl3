# Change records: CarouselAether ROCm port (layer A)

Source: `git log v1.5.3..main` (CarouselAether `main` = `upstream/main` `5226de53`, 105 commits,
95 non-merge, 2026-08-01 to 2026-10-02), the commit bodies, and
[`RDNA_NOTES.md`](../../exllamav3/exllamav3_ext/rocm/RDNA_NOTES.md). Unless a record says otherwise,
measurements are **Reported** on gfx1151 by the original author and were not re-run on gfx1100.
The original working logs (`RESULTS.md`, `PROFILE.md`, `ENGINEER_QUESTIONS.md`,
`ROCM_PORT_MAP.md`, `bench/results/`) were moved out of the repository in `847eab47` to the
maintainer's private `exlproject/` folder and are not available here (see C-034).

Every record in this file is **active on `develop`** unless its status says otherwise, since
`develop` contains all of `main`.

## Origin and syncs

### C-000 Port lineage and upstream syncs
- **Problem:** ExLlamaV3 builds only for CUDA. An older ROCm fork of exllamav3 v0.0.29 existed and
  patched kernels and five upstream Python modules in place, which made every rebase re-derive
  which edits were ROCm workarounds.
- **Root cause:** inline PTX, CUDA-only libraries and NVIDIA-specific assumptions in the upstream
  extension (see C-001).
- **Impact:** no AMD support upstream until turboderp v1.6.0.
- **Components:** whole tree.
- **Upstream difference:** the port is a separate layer over turboderp tags.
- **Solution:** a new port that keeps upstream sources pristine (C-001, C-004), first written
  against upstream v1.3.0 (per the commit that added `ROCM_PORT_MAP.md`), then rebased onto
  v1.4.1 (`4b36ebcb`, 2026-08-08), merged with v1.4.4 (`c6d632a4`, `0d12c3e3`, 2026-08-26),
  v1.5.0 (`5ef77ec7`, `47032be8`, 2026-09-20), the `rocm-7.14` and `rocm-10` branches
  (`86b50b66`, `cac55f46`…`c77c47d1`, 2026-09-22/23) and v1.5.3 (`1d637b50`, `f40f315a`,
  2026-09-29).
- **Commits:** `4b36ebcb`, `0d12c3e3`, `5ef77ec7`, `86b50b66`, `1d637b50`, `f40f315a`, `24e6b159`.
- **Validation:** per sync, **Reported** gfx1151: v1.4.1 107/107 sources compile, `test_rope` 64
  passed, `test_reconstruct_had` and `test_dsa_kernels` pass, Gemma-4-31B, GLM-4.6V and
  DeepSeek-V4-Flash coherent. v1.4.4 decode flat (20.9 / 8.0 / 15.9 t/s). v1.5.0 shipped
  "not yet compiled or run on RDNA" and was validated in `311ff549` (161/161 pytest). v1.5.3:
  gates 879 passed.
- **Risks / limits:** the v1.5.0 sync carried a 2x MoE decode regression that went unnoticed
  until `88d40eb7` (C-012) because benchmarks were "deliberately not taken" at the sync.
- **Status:** active. The legacy v0.0.29 fork's author and repository are **Unknown** here.

## Build and runtime foundation

### C-001 Compatibility shim and dual-backend build
- **Problem:** the extension must compile for RDNA without editing upstream C++/CUDA.
- **Root cause:** upstream includes CUDA headers, uses CUDA runtime/driver/graph types and
  warp-sync semantics; torch's hipify leaves `cudaKernelNodeParams`, `CUDA_KERNEL_NODE_PARAMS`
  and `CUBLAS_STATUS_LICENSE_ERROR` unmapped and double-substitutes compat macros.
- **Impact:** foundation of the whole port.
- **Components:** `exllamav3_ext/rocm/hip_compat.hip.h` (force-included), `rocm/cuda_shim/`
  (header redirection), `setup.py` (`HIPBuildExtension`, hipcc driven directly).
- **Upstream difference:** none in upstream files; everything lives in `rocm/` and `setup.py`.
- **Solution:** wave32 warp-sync macros, `cuda::atomic_ref` over `__hip_atomic_*`, curand →
  hipRAND, driver API aliases, `__CUDA_ARCH__ = 1` in the device pass so every SM-gated fast path
  stays off, `__nanosleep` → `s_sleep` (not equivalent; spin pacing only), cooperative-launch
  wrappers.
- **Commits:** `eb3ad4fa` (31/50 sources), `9d76ab27` (43/50), `263271aa` (setup.py backend).
- **Validation:** **Reported** gfx1151, compile counts per commit; later `hipcc_probe --all`
  117/117, 123/123, then 134/134 on gfx1151/1100/1101/1200/1201 (`dcc2f053`).
- **Risks / limits:** `__nanosleep` mapping changes backoff timing.
- **Status:** active.

### C-002 setup.py ROCm backend rules
- **Problem:** a ROCm install must never silently produce a CUDA build or an empty package.
- **Solution:** (`263271aa`) ROCm ≥ 7.2.4 enforced before compiling (older ROCm builds but
  computes wrong results because `hip_compat`'s warp-sync overrides assume 7.2 semantics); jobs
  bounded by cores and RAM (~2.5 GB per hipcc under `-fgpu-rdc`); `EXL3_RDNA_MOE_TILESIZE_K=16`
  bisect knob; torch dropped from `install_requires` on ROCm (PyPI torch is CUDA); missing torch is
  a hard error on ROCm; `BACKEND` resolved even with `EXLLAMA_NOCOMPILE`. Later: `-std=c++20` for
  torch ≥ 2.14 (`70b0600c`), `--offload-arch` on the `-fgpu-rdc` device link so an iGPU does not
  embed a metadata-less stub that segfaults comgr (`a47edbe0`, issue #4, diagnosis by choruzo),
  64 KB LDS budget for every RDNA arch (`14cb4922`, issue #1; gfx1201 died at load with the 90 KB
  default), ROCm 10 pinned stack `requirements_rocm10.txt` + `rocm_tools/build_rocm10.sh`
  (`871dce33`).
- **Components:** `setup.py`, `requirements_rocm*.txt`, `rocm_tools/build_rocm10.sh`.
- **Upstream difference:** `setup.py` is upstream-owned and heavily extended (+581/−24 vs v1.5.3).
- **Validation:** **Reported**: cold install into a fresh venv; ROCm 10 editable build through the
  script, `exl3_stack_check` PASS. The exit-time libhsa SIGSEGV (#2) reproduced 5/5 on 7.2.4 and
  0/5 on ROCm 10.
- **Status:** active.

### C-003 Runtime loading of the HIP driver (`cuda_drv_rdna.cpp`)
- **Problem:** Triton attention kernels failed with `hipErrorContextIsDestroyed` (709) or
  "CUDA driver error" on mismatched stacks.
- **Root cause:** a name-first `dlopen` loaded the system `libamdhip64` as a second runtime beside
  torch's bundled one; torch ≥ 2.15 loads its runtime `RTLD_LOCAL`, so `dlopen(nullptr)` misses it.
- **Solution:** `cuda_drv.cpp` excluded; the sibling prefers the already-loaded runtime
  (`dlopen(nullptr)` + symbol probe, then `RTLD_NOLOAD` by soname) before any filesystem search.
- **Commits:** `92f9d941`, `70b0600c`.
- **Validation:** **Reported** gfx1151, DS4 15.6–15.7 t/s coherent.
- **Status:** active. The same "library name only" logic is why the CPU MoE memops still look
  for `libcuda` (R-007).

### C-004 `rocm_py`: Python divergences as import-time monkeypatches
- **Problem:** in-place edits to upstream `.py` files made rebases ambiguous.
- **Solution:** `exllamav3/rocm_py/` patches upstream modules at the end of
  `exllamav3/__init__.py` (cannot move to `ext.py`, which is imported before
  `exllamav3.modules` exists). No-op on CUDA. Each patch has its own `EXL3_ROCM_*` switch and a
  failing patch reports `!! FAILED` in `describe()`. The legacy fork's MultiLinear and fused-MoE
  guards were deliberately not carried: the NaNs attributed to them were the split-K defects of
  C-005.
- **Components:** `exllamav3/rocm_py/__init__.py` (catalogue: [../fork/PATCHES.md](../fork/PATCHES.md)),
  `exllamav3/__init__.py` hook.
- **Commits:** `76d41c55`, later every `rocm_py:` commit.
- **Risks / limits:** `apply()`'s list of `!! FAILED` messages is discarded at import, so a
  library user never sees a failed correctness patch (R-012).
- **Status:** active.

## Kernel siblings and correctness fixes

### C-005 HIP/WMMA siblings for the EXL3 kernels and three split-K defects
- **Problem:** the GEMM, GEMV, MoE, kernel map, reconstruct, quantize and CPU MoE handoff sources
  reach inline PTX through relative includes and cannot be shimmed. Fused MoE produced NaN.
- **Root cause (three defects, all invisible at `TILEBLOCKS_K == 1`, so reachable only from MoE):**
  `__syncwarp` mapped to a bare `wave_barrier()` without LDS ordering; `threadblock_reduce()` read
  a different `sh_c` address than it wrote, past the dynamic LDS block (all-NaN); `sh_b_dq` sized
  `NUM_WARPS` and indexed by a wrapping `warp_id`, so two sub-k warps staged different B fragments
  into one buffer.
- **Impact:** correctness of every MoE model.
- **Components:** `rocm/quant/*_rdna.hip`, `rocm/quant/comp_units_rdna/`, `setup.py` `ROCM_EXCLUDE`.
- **Solution:** hand-written siblings exporting the same symbols; upstream originals excluded.
- **Commits:** `a1773410`.
- **Validation:** **Reported**: fused MoE vs fp32 reference 0.0008–0.0040% mean relative error
  (per-expert path 0.0007–0.0039%), via `rocm_tools/moe_ref32.py` (C-033).
- **Status:** active.

### C-006 RoPE / fused RMSNorm lane-0 store race (latent upstream bug)
- **Problem:** `tests/test_rope.py` 30 failed.
- **Root cause:** after `__shfl_down` the total is in lane 0, but all 32 lanes store it; RDNA
  resolves the race to lane 31, NVIDIA to lane 0.
- **Solution:** `rope.cu` excluded; `rope_rdna.hip` differs by the `half2 x = {}` ambiguity plus a
  lane-0 guard on the fused norm store (`7d21fc88`, `a1773410`). The guard was re-applied at every
  sync (v1.4.1 still had the unguarded store; v1.4.4 removed one of the two sites).
- **Upstream difference:** turboderp later fixed the related block-reduce race
  (`96d4db13`, see L-001) and a divergent `__syncthreads` in RoPE (`c74bb35b`, backported).
- **Validation:** **Reported**: `test_rope` 30 failed → 60 passed, later 64.
- **Status:** active; the sibling still needs e6871da4 (R-008).

### C-007 GEMM tile shapes that do not divide the problem
- **Problem:** a forced 384-wide tile at N = 1024 measured 19% "faster".
- **Root cause:** the inner kernel floors `size_n / TILESIZE_N` with no remainder pass; it computed
  768 of 1024 columns. The earlier "shape-3 finding" was this artifact.
- **Solution:** shape compatibility checked per matrix; forced shapes that do not divide fail
  loudly. `bench_mgemm.py` NaN-fills C and verifies coverage before timing.
- **Commits:** `eb56b7dd`, `0c5b5b21` (retraction), `ae1855d5`.
- **Status:** active. Lesson recorded: benchmark only after a coverage check.

### C-008 Decode GEMV path for m == 1 (plain launch, split-K, barrier-free core, width lists)
- **Problem:** decode was not memory-bound but ran at 20–27% of roofline: ~78% of decode time was
  16-row tile GEMMs for one useful row. `exl3_mgemm` had no GEMV path, a `!graph` guard declined
  GEMV during capture (decode ~100% captured), and the cooperative launch capped occupancy at
  ~12% (20 workgroups = `multiProcessorCount`, which reports WGPs).
- **Solution, in order:** plain-launch multi-matrix GEMV and graph-capturable GEMV with a
  prologue hosting all six patch sites (`ae1855d5`); in-block split-K, 8 warps per N-tile
  (`e639593c`); barrier-free dot-tile core in dq's native fragment layout (`f69507b3`); split-K
  cap 2048 (`5db0ab75`); shape-aware split-K wave count (`b9c8a701`); width-list support for DS4's
  fan sites (`05d8a333`).
- **Commits:** also `bbda1167`, `18b482f0`, `4565ace0`, `9a21f934`, `6f591278` (80 SIMDs, not 160),
  `dd382a7e`, `3585738e`.
- **Validation:** **Reported** gfx1151: Laguna decode 7.6 → 20.8 t/s, Gemma-4-31B 4.7 → 7.9,
  DS4 8.8 → 15.6; `gemv_check` 54 cases, `mgemv_check`, chat coherence user-verified.
- **Risks / limits:** `force_num_sms` was inert in the mgemm path until `ae1855d5`.
- **Status:** active; switches `EXL3_GEMV`, `EXL3_GEMV_GRAPH`, `EXL3_MGEMV`, `EXL3_GEMV_SPLITK*`,
  `EXL3_GEMV_LDS`. Negative results recorded: software-pipelining B loads (`8ecd2f7b`, reverted:
  no gain, −6 to −8% on short-k), VOPD dual issue (`c1fcd054`, compiler already pairs).

### C-009 HIP graphs: disabled, then gated on runtime version
- **Problem:** replaying BC decode graphs across generator jobs corrupted output on ROCm 7.2.4 and
  capture intermittently hung.
- **Root cause:** runtime-level (the patch/replay primitives pass dedicated probes;
  `stream_wedge_check.hip` hangs 7.2.4 with no graphs at all). **Proven** as runtime by the
  probes in `6a12be11`; the exact runtime defect is **Unknown**.
- **Solution:** `graph.cu` excluded; `graph_rdna.hip` runs every BC step eagerly
  (`acd954ca`); later capture on from HIP 7.14 / ROCm 10 (`6879e412`), validated token-identical
  with `chat_probe.py`. The multi-turn coherency collapse that started the investigation was an
  unbounded OAI freq/presence `penalty_range` in the client stack, not ROCm.
- **Commits:** `6a12be11`, `c80b33f1`, `acd954ca`, `70b0600c`, `67d90468`, `bb260729`, `6879e412`,
  `97063b3a`.
- **Validation:** **Reported**: graphs give no decode gain (decode GPU-bound, 2.1 µs median
  inter-kernel gap is command-processor dispatch latency, `gap_profile.py`).
- **Status:** **superseded locally by L-002** (graphs off by default on every runtime after
  faults at ~222k decode tokens on ROCm 10). `setup.py` and `graph_rdna.hip` header comments still
  describe the 7.14 gating (stale; DOC_AUDIT).

### C-010 RDNA4 (gfx12) compile fallback and LDS budget
- **Problem:** gfx1200/1201 have no encoding for the gfx11 WMMA intrinsics (ISel failure in the 20
  fused-MoE comp units).
- **Solution:** `mma_sync` compiles to `__builtin_trap()` on gfx12; `rocm_py` clears
  `fused_mode_buffers` on gfx120x so MoE takes the per-expert path (`EXL3_ROCM_RDNA4_FUSED_MOE=1`
  bypasses). 64 KB LDS for every RDNA arch (`14cb4922`).
- **Commits:** `311ff549`, `14cb4922`.
- **Validation:** compile-only (`hipcc_probe --all` gfx1201). Never run on RDNA4 hardware.
- **Status:** **Experimental**. `upstream/rdna4` `b5151ad0` ("gfx12 mma_sync via the native
  fp32-accumulating WMMA") exists on CarouselAether but is in neither `main` nor `develop`
  (PLAN F8).

## Performance work (all switchable)

### C-011 DSA split kernel retune
- **Problem:** `_dsa_attn_split_kernel` at upstream CUDA tuning hit 256 VGPRs with 2050 spills;
  every layer paid a ~100–500 µs scratch-reconfiguration stall.
- **Solution:** `BLOCK_H=8`, `num_warps=8` (`EXL3_ROCM_DSA_TUNE`), rebound in bc_attn/bc_dsa/bc_mla.
- **Commits:** `bfb665da`, `bfe7867a`.
- **Validation:** **Reported** DS4 decode 15.9 → 17.9 t/s, `test_mla_dsa` clean.
- **Status:** active; partly superseded on DS4 by C-017.

### C-012 Restore the v1.4.4 per-token mgemm MoE decode route
- **Problem:** v1.5.0 sync steered bsz ≤ 8 MoE decode to the fused `exl3_moe` kernel because
  upstream's new `exl3_moe_coop` is PTX and not ported: Laguna 10.4 t/s against 20.8 at v1.4.4.
- **Solution:** `rocm_py` proxy whose `run_bszN` runs gate/up/down through `exl3_mgemm` per token
  (`EXL3_ROCM_MOE_MGEMM_ROUTE`, `EXL3_ROCM_MOE_BSZN`); no upstream edit.
- **Commits:** `88d40eb7`; extended by C-021 (batched route, `moe_decode` op).
- **Validation:** **Reported** 10.4 → 21.1 t/s, route vs fp32 0.02–0.10% relmean.
- **Status:** active.

### C-013 hgemm sibling: narrow-output GEMV
- **Problem:** BC_Attention's headwise gate, a (1 × 3072) @ (3072 × 48) fp16 product, took 15% of
  Laguna decode: rocBLAS answers it with one 128 × 128 tile workgroup.
- **Solution:** `hgemm.cu` excluded; `hgemm_rdna.hip` runs m ≤ 8, N ≤ 256 on split-K GEMV kernels
  (capture-safe). The first ATen-based version (`612cccf0`) was superseded by `15124721`;
  `ROCBLAS_USE_HIPBLASLT=1` was measured and rejected (prefill −13 to −17%).
- **Validation:** **Reported** decode 21.1 → 23.3 t/s, `exl3_stack_check` PASS.
- **Status:** active (`EXL3_RDNA_HGEMM_NARROW_N=0` disables).

### C-014 Launch-count fusion (rotation into dot kernels)
- **Solution:** had_in as dot-kernel prologue, had_out and weighted MoE reduce as epilogue
  (`4cbba968`, `EXL3_GEMV_FUSE_OUT`).
- **Validation:** **Reported** bit-identical (`mgemv_bitwise.py`, `decode_bitwise.py`); Laguna
  1961 → 1152 launches/token, decode +1%. The "host-bound" diagnosis was a Kineto artifact.
- **Status:** active.

### C-015 Multi-row GEMV for m = 2..8 (speculative verify)
- **Problem:** MTP verify steps fell back to the cooperative tile GEMM at 4× the m = 1 cost; MTP
  was a net loss.
- **Solution:** `exl3_gemv_multirow_rdna.hip` (`847a571c`); m == 1 through the same structure
  (`dd7a6700`, `EXL3_GEMV_MR_M1`); `EXL3_GEMV_MAX_M`.
- **Validation:** **Reported**: row r bit-identical to an m == 1 call (`multirow_check.py`, 123
  cases); Qwen3.8 MTP 20 → 32 t/s, DS4 12 → 19.5.
- **Status:** active.

### C-016 Vendored WMMA GEMM backend for hgemm (`rocm_wmma_gemm`, MIT)
- **Problem:** hipBLAS fp32-output GEMM on gfx1151 is a VALU kernel with no matrix cores.
- **Solution:** vendored kernels (Adel Johar, MIT, `ea3aa74`) selected by `gcnArchName` from a
  table (520 shapes measured on gfx1151). **gfx1100/1101 use the library's gfx1100 table, fp32
  only, m ≥ 512, untested on hardware** per the commit; gfx12 falls back to hipBLAS.
- **Commits:** `5386cd0b`. Switches `EXL3_ROCM_WMMA_GEMM*`.
- **Validation:** **Reported** gfx1151 `wmma_gemm_check` 127/127, DS4 pp2048 174 → 216 t/s,
  PPL unchanged. On gfx1100 only compile-verified.
- **Status:** active. License file of the vendored code must be checked before publication (F9).

### C-017 MQA DSA decode split kernel (DeepSeek-V4)
- **Solution:** `rocm_py/dsa_decode_rdna.py`, drop-in Triton kernel (q not held as a resident WMMA
  operand); Q_SPLIT/OUT_LATENT (GLM-5.2) fall back to upstream.
- **Commits:** `3cf11c5a`. Switch `EXL3_ROCM_DSA_DECODE` and tuning knobs.
- **Validation:** **Reported** split+combine 169 → 15.5 µs; DS4 tg128 18.07 → 21.52;
  `test_dsa_kernels` ALL PASS; greedy diverges only at near-ties (`decode_agree.py`).
- **Status:** active.

### C-018 GEMV tiles core
- **Solution:** new dot core (`exl3_gemv_tiles_rdna.hip.h`) with the same lane layout and reduction
  order, cheaper VALU decode (`v_pk_mul_lo_u16`, `v_sad_u8`, SGPR-base loads).
- **Commits:** `f7ac6ec8` (`EXL3_ROCM_GEMV_TILES=0` restores the direct core).
- **Validation:** **Reported** bit-identical (`decode_bitwise`, `mgemv_bitwise`); DS4 tg128
  22.0 → 27.7.
- **Status:** active.

### C-019 Pipelined fused-MoE prefill mainloop
- **Solution:** `exl3_moe_inner_rdna.hip.h` (B register ring, LDS-only fences, 16–64-row tiles);
  `rocm_py` raises the fused-row cap 128 → 512.
- **Commits:** `03d98f9e` (`EXL3_ROCM_MOE_PIPE=0` restores).
- **Validation:** **Reported** DS4 pp512 123 → 282, pp2048 217 → 371; PPL DS4 +0.0086%.
- **Status:** active.

### C-020 MQA DSA prefill kernel
- **Commits:** `c6c19ca9` (`rocm_py/dsa_prefill_rdna.py`, `EXL3_ROCM_DSA_PREFILL`).
- **Validation:** **Reported** DS4 pp2048 368 → 518, PPL +0.025%.
- **Status:** active.

### C-021 Decode leftovers: router sibling, hc_mix sibling, batched MoE decode
- **Solution:** `routing_rdna.hip` (router GEMV, m = 2..8, router + top-k in one launch;
  `/routing.cu` excluded), weighted mgemm on the multi-row path, batched MoE decode route and
  `torch.ops.exl3_rocm.moe_decode` (7 → 4 launches/layer), `hc_mix_rdna.hip` (DPP reductions;
  `/hc_mix.cu` excluded).
- **Commits:** `b22b243a`. Switches `EXL3_ROCM_ROUTER_*`, `EXL3_ROCM_MR_WEIGHTED`,
  `EXL3_ROCM_MOE_BATCH`, `EXL3_ROCM_MOE_FUSED`, `EXL3_ROCM_HC_*`.
- **Validation:** **Reported** bit-identical all-on vs all-off; DS4 tg128 27.5 → 30.1, MTP
  31.4 → 41.7; MTP greedy token-identical to plain greedy.
- **Status:** active.

### C-022 GatedResidual (Qwen3.8) mix kernels
- **Commits:** `d365a4f4` (`EXL3_ROCM_GR_DOTS`, `EXL3_ROCM_GR_PREFILL`).
- **Validation:** **Reported** bit-identical; Qwen tg128 26.64 → 28.11.
- **Status:** active.

### C-023 BC attention buffer-op attributes, multi-row std router, n-gram table lock
- **Problem:** AOT-compiled GQA decode kernels lacked `tt.pointer_range=32` /
  `tt.divisibility=16`, giving 64-bit addressing, 256 VGPRs and scratch.
- **Solution:** `EXL3_ROCM_BC_BUFOPS` (+warps/stages); `ROUTER_STD_MR` (retired at v1.5.3 when
  upstream did the same); `-ngl` n-gram table `mlock` (`rocm_py/ngram_lock.py`) with an
  `RLIMIT_MEMLOCK` preflight.
- **Commits:** `6684d1d2`.
- **Validation:** **Reported** 91.5 → 31.8 µs/call; decode_bitwise PASS.
- **Status:** active (`ROUTER_STD_MR` retired; RDNA_NOTES still lists it — DOC_AUDIT).

### C-024 Paged prefill tiles for head_dim 256 and ≤ 128
- **Solution:** `EXL3_ROCM_PREFILL_HD256` (`7eefda8b`); `EXL3_ROCM_PREFILL_HD128` replaced the
  dropped `triton_paged.py` edit of `7d21fc88` at the v1.5.3 sync (`f40f315a`).
- **Validation:** **Reported** Qwen pp2048 833 → 848, PPL +0.074%.
- **Status:** active.

### C-025 v1.5.3 sibling re-sync, half-integer bitrates, deterministic-router siblings
- **Solution:** half-integer (1.5/2.5/3.5 bpw, mul1) through the RDNA kernel map and new
  comp units; `routing_gemm.cu` and `hc_mix_tiled.cu` excluded with generated declining siblings
  (`rocm_tools/gen_det_siblings.py`) because RDNA reports CC major ≥ 8 and would select empty
  int8-PTX kernels; smem budget from `sharedMemPerBlock`; router int8 tables off; `moe_decode`
  slot bound fix (pre-existing raise at bsz × top_k > 64).
- **Commits:** `f40f315a`, `24e6b159`, `d5daaf86` (decision: follow upstream numerics).
- **Status:** active.

### C-026 Half-integer bitrates on the fast paths
- **Solution:** pseudo width `EXL3_HALF_BITS(K) = 16 + K` on the GEMV tiles core, multi-row,
  mgemm, `moe_decode` (`6775e353`, `EXL3_ROCM_HALF_GEMV`) and the pipelined MoE mainloop
  (`44ecc92d`, `EXL3_ROCM_HALF_MOE_PIPE`).
- **Validation:** **Reported** `isa_diff.py`: 3354 existing device functions ISA-identical;
  `half_gemv_check.py`; MiMo-V2.6-Flash tg 13.2 → 29.9, PPL +0.064%.
- **Status:** active. Related local fix of the CPU MoE side: c42ff71 (L-012).

### C-027 MLA LDS fit (GLM-5.3-Flash)
- **Problem:** `_mla_unfold_kernel` needed 69632 B LDS (> 64 KB); load failed.
- **Commits:** `822fd46e` (`EXL3_ROCM_MLA_LDS_FIT`).
- **Status:** active (correctness/load patch).

### C-028 MLA absorb pointer hint for Triton < 3.8
- **Problem:** Triton 3.7.1 miscompiled the AOT `_mla_absorb_kernel` without `tt.divisibility`:
  q_lat NaN, every MLA model decoded garbage on the 7.2.4 stack.
- **Commits:** `0c98974c` (`EXL3_ROCM_MLA_ABSORB_DIV16`, gated to triton < 3.8).
- **Validation:** **Reported**, found by `test_mla.py::test_mla_nope_decode_matches_prefill`.
- **Upstream difference:** turboderp `6b3d0fe8` (2026-10-13) "BC-MLA: Fix absorb-kernel
  miscompile on gfx1100 (NaN logits, degenerate output)" addresses an absorb miscompile on
  gfx1100; whether it is the same defect and whether the fork's Triton 3.8 stack is affected is
  **Unknown** (UPSTREAM_BACKPORTS, pending triage).
- **Status:** active, inert on Triton ≥ 3.8.

### C-029 DFlash: draft lm_head on consumed rows only
- **Commits:** `3a4502d5` (edits `architecture/dflash.py`, `dflash_laguna.py`,
  `modules/arch_specific/dflash.py`, `generator/generator.py`, logged in
  `rocm_patches/UPSTREAM_PY_CHANGES.md`).
- **Validation:** **Reported** Laguna EXL3 drafter ndt 2: 40.4 t/s vs plain 34.15.
- **Status:** active; four upstream `.py` edits.

### C-030 Prefill kv splits and row-tiled KV append
- **Problem:** a gfx1100 user report of prefill collapsing past 2K on Qwen3-0.6B: the kv-split
  heuristic counted the new chunk twice and picked 4 splits at 4096 tokens (2.3× slower).
- **Solution:** `EXL3_ROCM_PREFILL_SPLITS`, `EXL3_ROCM_KV_UPDATE_ROWS` (`rocm_py/kv_update.py`,
  bit-identical).
- **Commits:** `1132e768`.
- **Upstream difference:** equivalent to turboderp `79d0b817` (UPSTREAM_BACKPORTS, "already in
  this fork").
- **Validation:** **Reported** prefill 4096 +70%, NLL −0.0048%.
- **Status:** active; candidate for retirement once the turboderp version is adopted (DIVERGENCES).

## Server, tooling and process

### C-031 Bundled OpenAI / llama.cpp-native server (`rocm_tools/exl3_server`)
- **Solution:** single-file server (`ace41102`), DRY and XTC sampler steps, active disconnect
  polling moved to a background task (`4a7442ea`: passive detection never fired under uvicorn
  ASGI ≥ 2.4), flags synced (`550dcfed`, `f95e04f9`), complete flag reference (`efecf684`),
  `-pcs` prefill chunk and startup warmup (`67c3bdfd`).
- **Status:** active, greatly extended locally (L-004…L-011). The DRY step has the defects R-003
  and R-009.

### C-032 Verification and measurement tools (`rocm_tools/`)
- **Commits:** `32abf0f9`, `21e5169b`, `bbda1167`, `4565ace0`, `9a21f934`, `6a12be11`,
  `c80b33f1`, `bb260729`, `ad0d245a` (`build_coop_check` links `libc10_hip`, issue #1), and the
  tools added with each perf commit.
- **Status:** active; catalogue in [../fork/TOOLS.md](../fork/TOOLS.md). Many default to gfx1151 or
  CarouselAether paths.

### C-033 Bench harness, gates and regression suite (`bench/`)
- **Solution:** `run_bench.py`, `run_gates.sh` (numeric ladder + pytest on rewritten test copies +
  WMMA golden gate), `run_ppl.sh`, profiling and counter scripts, `regress.sh` with a recorded
  reference.
- **Commits:** `67d25b5a`, `4bf6bc28`, `652c702e`, `256807c5`, `5226de53`.
- **Validation:** **Reported** baseline `97063b3`: 879 passed, 11 skipped.
- **Risks / limits:** every script depends on CarouselAether's `exlproject/` (thermal guard,
  `benv.sh`, `.venv10`, 112 GB systemd scope, gfx1151); not runnable here as-is (PLAN F0, F6).
- **Status:** active, non-portable.

### C-034 Lean repository: working logs moved out
- **Problem / decision:** `RESULTS.md`, `PROFILE.md`, `ENGINEER_QUESTIONS.md`,
  `rocm_tools/ROCM_PORT_MAP.md`, `bench/results/`, `bench/baselines/` moved to the maintainer's
  project folder; RDNA_NOTES condensed 2,863 → 1,133 lines (dated diaries dropped).
- **Commits:** `847eab47` (also earlier `a407bd65` removed `PHASE4.md` and `scrape_rocm_docs.py`).
- **Impact on this documentation:** the full engineering diary of layer A is **not available**;
  the removed files are still reachable in git history before `847eab47`
  (`git show 847eab47^:RESULTS.md`), which this fork treats as the authoritative copy.
- **Status:** historical.

### C-035 Documentation commits of layer A
`8c93762b`, `a407bd65`, `18b482f0`, `0c5b5b21`, `8f6a6206`, `dd382a7e`, `3585738e`, `8ecd2f7b`,
`c1fcd054`, `487feb84`, `47df37d1`, `5ec391ac`, `03e7e4fb`, `24e6b159`, `d5daaf86`, `d97e7986`,
`f8f7adc2`, `dcc2f053`, `642b83cd`, `847eab47`, `41b00feb`, `c0a5b684`, `603eec8a`, `7f53631d`
(untrack `.rocprofv3` dumps). They record retractions that matter: `0c5b5b21` (shape-3),
`1ddbdf29` (exl3_moe decode claim: decode never calls it), `8ecd2f7b` (pipelining negative),
`4565ace0` (fp32-output GEMV is not slower), `67d90468` ("−15% without graphs" stale).
