# `rocm_py` patch catalogue

`exllamav3/rocm_py/__init__.py` (`apply()`, ~1700 lines) patches upstream Python at import on
ROCm. Every patch reports one line in `describe()`; a patch that raises while applying reports
`!! FAILED <name>: <exc>` and the rest still apply. `EXL3_ROCM_PATCH=0` skips all of them.

Kind:

| Code | Meaning |
|---|---|
| **C** | Correctness or load: without it some model fails to load, crashes, or computes garbage on RDNA |
| **P** | Performance: output identical or within the PPL tolerance, switchable for A/B |
| **B** | Bisect handle, off by default |
| **L** | Legacy guard kept for A/B, off by default (the defect it guarded is fixed) |
| **I** | Informational |

Line numbers are for `develop` `906a7929`. Records: [../changes/carouselaether.md](../changes/carouselaether.md)
(C-…) and [../changes/local.md](../changes/local.md) (L-…).

| Line | Patch | Switch (default) | Kind | Record | Notes |
|---|---|---|---|---|---|
| 178 | `arch_list.maybe_set_arch_list_env` → no-op | none (always) | C | C-004 | hipcc takes `PYTORCH_ROCM_ARCH`; affects JIT only |
| 196 | `triton.compile` aliases `asm['hsaco']` → `asm['cubin']` | none (always) | C | C-004 | bc_attn reads the NVIDIA spelling; patched at `triton.compile` because bc_mla imports it directly |
| 235 | attention smem budget from `sharedMemPerBlock` | `EXL3_ROCM_SMEM_LIMIT` (on) | C | C-025 | 64 KB on RDNA |
| 267 | DSA split kernel `BLOCK_H=8`, 8 warps | `EXL3_ROCM_DSA_TUNE` (on) | P | C-011 | spills 2050 → 438 |
| ~~312~~ | QSA stale score tail filled with −inf before eager BC steps | ~~`EXL3_ROCM_QSA_TAIL`~~ | — | L-008 | **Retired 2026-10-20** (`a8c9493c`): the C++ bound (`03d00429` + `96838c94` + `435850ee`) covers it. |
| 380 | DSA decode MQA kernel (`rocm_py/dsa_decode_rdna.py`) | `EXL3_ROCM_DSA_DECODE` (on) + `_DECODE_*` tiling | P | C-017 | Q_SPLIT/OUT_LATENT fall back to upstream |
| 404 | DSA prefill MQA kernel (`rocm_py/dsa_prefill_rdna.py`) | `EXL3_ROCM_DSA_PREFILL` (on) + `_PREFILL_*` | P | C-020 | |
| 425 | MLA LDS fit (unfold `BLOCK_K`, MHA-prefill kv tile / stages) | `EXL3_ROCM_MLA_LDS_FIT` (on) | **C** | C-027 | GLM-5.3-Flash fails to load without it |
| 523 | MLA absorb kernel 16-byte pointer hint on Triton < 3.8 | `EXL3_ROCM_MLA_ABSORB_DIV16` (on) | **C** | C-028 | inert on Triton ≥ 3.8; possibly incomplete (R-014) |
| 560 | MultiLinear fusion disabled | `EXL3_ROCM_MGEMM=0` opts in | L | C-004 | message says "exl3_mgemm unvalidated", stale (DOC_AUDIT) |
| 602 | bsz-1 MoE decode → fused `exl3_moe` | `EXL3_ROCM_MGEMM=0` opts in | L | C-004 | message says "exl3_mgemm NaNs", stale |
| 663 | MoE compute forced to torch | `EXL3_ROCM_MOE_TORCH` (off) | B | C-004 | |
| 695 | routing forced to torch `routing_ds3` | `EXL3_ROCM_ROUTING_TORCH` (off) | B | C-004 | |
| 729 | every EXL3 Linear through reconstruct + hgemm | `EXL3_ROCM_FORCE_TORCH` (off) | B | C-004 | |
| 762 | fused block-sparse MoE disabled | `EXL3_ROCM_MOE_DISABLE` (off) | L | C-004 | harmful (2× slower); "unvalidated" message stale |
| 793 | bsz ≤ MAX_BSZN MoE decode: per-token mgemm route, batched route, `moe_decode` op, half-rate K | `EXL3_ROCM_MOE_BSZN` (0 = patch on), `_MOE_MGEMM_ROUTE`, `_MOE_BATCH`, `_MOE_FUSED`, `_HALF_GEMV` (on) | **C** + P | C-012, C-021, C-026 | without it upstream raises in the `exl3_moe_coop` stub |
| 1080 | mHC apply folded into the next mix; RMSNorm folded into the finalize | `EXL3_ROCM_HC_FUSE`, `EXL3_ROCM_HC_NORM` (on) | P | C-021 | |
| 1248 | RDNA4: fused MoE → per-expert path | `EXL3_ROCM_RDNA4_FUSED_MOE` (0) | **C** | C-010 | gfx12 only |
| 1283 | sliced Q/K/V bundle off | `EXL3_ROCM_QKV_SLICE` (0) | C (risk avoidance) | C-000 | mgemm sliced mode unvalidated on RDNA |
| 1307 | batched expert reconstruct off; MoE row-tile tiers off; fused-row cap 512 | `EXL3_ROCM_BATCH_RECON` (0), `EXL3_ROCM_MOE_MTILE` (0), `EXL3_ROCM_MOE_FUSED_ROWS` (512) | C + P | C-000, C-019 | The row cap applies only while `EXL3_ROCM_MOE_PIPE` is on (also a C++ switch) and upstream's `EXL3_MOE_FUSED_ROWS` is unset |
| 1342 | BC GQA decode buffer-op / alignment attributes | `EXL3_ROCM_BC_BUFOPS` (on), `_BC_ATTN_WARPS` (8), `_BC_ATTN_STAGES` (1) | P | C-023 | |
| 1438 | router int8 tables not built | `EXL3_ROCM_ROUTER_I8` (0) | P (memory) | C-025 | det router GEMM is declined on ROCm |
| 1468 | paged prefill tiles for head_dim 256 and ≤ 128 | `EXL3_ROCM_PREFILL_HD256`, `EXL3_ROCM_PREFILL_HD128` (on) | P | C-024 | |
| 1529 | prefill kv splits from the real kv length | `EXL3_ROCM_PREFILL_SPLITS` (on), `_PREFILL_SPLIT_KV` (4096) | P | C-030 | equivalent upstream: `79d0b817` |
| 1592 | row-tiled KV-cache append (`rocm_py/kv_update.py`) | `EXL3_ROCM_KV_UPDATE_ROWS` (on) | P (bit-identical) | C-030 | |
| 1609 | GatedResidual fused-pair row bound | `EXL3_ROCM_GR_FUSED_R` (32) | P | C-022 | |
| 1642 | GatedResidual prefill gate-mean fused | `EXL3_ROCM_GR_PREFILL` (on) | P | C-022 | |
| 1684 | HIP graphs state reported | `EXL3_ROCM_HIP_GRAPHS` (decision in C++) | I | L-002 | |

Retired: `EXL3_ROCM_ROUTER_STD_MR` (removed at the v1.5.3 sync when upstream did the same;
`rocm_py:1449–1451`).

Other `rocm_py` modules:

- `dsa_decode_rdna.py` and `dsa_prefill_rdna.py`: Triton kernels.
- `kv_update.py`: KV append kernel.
- `ngram_lock.py`: the server's `-ngl` n-gram table lock, a feature (not a patch). Variable
  `EXL3_NGRAM_LOCK_HEADROOM_GB`, default 8.

## Rules for new patches

1. Prefer a patch to editing an upstream `.py` file. If an edit is unavoidable, log it in
   `rocm_patches/UPSTREAM_PY_CHANGES.md` with the reason, the change and how to verify it.
2. Give the patch an `EXL3_ROCM_*` switch, a docstring entry, a row here, and a row in
   [ENV_VARS.md](ENV_VARS.md).
3. Mark its kind, and add a **C** patch's `!! FAILED` label to `_CORRECTNESS_PATCHES` with the
   switch that skips it. Since 2026-10-17 (`99b11a15`):
   - every failure is printed at import;
   - a C failure raises;
   - `EXL3_ROCM_STRICT=1` makes every failure fatal;
   - `rocm_py.status()` returns the state as data, and the server's `GET /props` reports it as
     `rocm_patches` (2026-10-21).
4. Record the measurement or reproducer that justifies it in RDNA_NOTES or a change record.
