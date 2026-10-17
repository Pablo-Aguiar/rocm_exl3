# Known issues, limitations and troubleshooting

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

## Open bugs

These are the confirmed open defects, in plan order (details in
[../changes/reviews.md](../changes/reviews.md)):

| ID | Summary | Workaround until fixed |
|---|---|---|
| R-001/R-002 | Reloading a model with CPU MoE offload can hang (stale sequence state) or raise `IndexError` | Restart the process between loads |
| R-005 | Stale scores in single-job MLA/DSA sparse decode | Avoid shrinking contexts on DSA/MLA-sparse models in one process; graphs do not fully protect it |
| R-004 | DeepSeek-V4 checkpoints exceed the recurrent cache RAM budget by up to ~1/3 | Lower `recurrent_cache_size` |
| R-003 | DRY + images can kill the shared generator (all later requests fail) | Do not combine DRY with images, or restart the server on errors |
| R-010 | `/health` is ok even after the generator died | Check a real request |
| R-008 | RoPE rotation error grows with position (0.0053 at 131K, 0.021 at 524K, 0.068 at 1M) | Long-context numerics are approximate |
| R-009 | Server DRY penalizes newlines and other breakers after repeats | Lower `dry_multiplier`, or use custom breakers |
| R-006 | Missing or ABI-mismatched extension starts a JIT compile that fails | Rebuild with `rocm_tools/build_rocm10.sh` |
| R-012 | A failed `rocm_py` patch is silent | Print `exllamav3.rocm_py.describe()` and look for `!! FAILED` |
| R-013 | `empty_cache()` asserts after long test sequences | Run suites in chunks or fresh processes |
| — | Native SIGSEGV at process exit after a model load | Harmless. Tools and the server exit with `os._exit`. Exit code is not a test signal. |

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
- **Faults within minutes of serving a QSA model:** check that `EXL3_ROCM_QSA_TAIL` is not set to
  `0`.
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
