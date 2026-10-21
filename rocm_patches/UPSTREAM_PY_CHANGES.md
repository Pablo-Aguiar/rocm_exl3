# ROCm edits to upstream Python files

Kernel changes follow the sibling rule: new files go under `exllamav3/exllamav3_ext/rocm/`, and upstream `.cu`/`.cpp` files are never edited. This log covers edits to **upstream-owned Python** under `exllamav3/`, excluding `rocm_py/` and `exllamav3_ext/`. The maintainer allows these edits for ROCm, provided each one is recorded here so it can be re-applied after a rebase:

Layer A (CarouselAether) maintained these edits with a helper script, `exlproject/rocm_py_patches.sh`,
which has `status`, `export` and `apply` modes and writes `rocm_patches/upstream_py.patch`. That script lives in
the original maintainer's private project folder. It is **not** in this repository, and neither is the
exported patch. Plain git gives the same information:

```sh
git diff $(cat rocm_patches/BASE) -- exllamav3 ':!exllamav3/rocm_py' ':!exllamav3/exllamav3_ext'   # status / export
git diff v1.5.3 develop --stat -- exllamav3 ':!exllamav3/rocm_py' ':!exllamav3/exllamav3_ext'     # incl. backports
```

The second command also lists the upstream Python files that turboderp backports changed. Those are not
ROCm edits (see below); `docs/fork/DIVERGENCES.md` classifies every path.

`BASE` is the commit the edits sit on top of: 1d637b5, the merge of upstream v1.5.3 (was 97063b3, rocm-10 at the start of the perf work). At that merge the one pre-existing in-file edit, `exllamav3/modules/attention_fn/triton_paged.py` (an `_is_rocm` narrow-kv prefill tile and a decode-split comment), was dropped in favour of upstream's file verbatim; the tile moved to `rocm_py` (`EXL3_ROCM_PREFILL_HD128`) and the comment to RDNA_NOTES. Besides the entries below, the only upstream-file edit is the `rocm_py` hook at the end of `exllamav3/__init__.py`, which predates this log. It is two statements plus a four-line comment (`76d41c55`). The `ROCPROFILER_REGISTER_ENABLED` default at the top of the same file is a verbatim turboderp backport (`95de0ad0`).

The ROCm guard in `exllamav3/ext.py` (ADR-006) landed on 2026-10-17; see the last row.

Fixes cherry-picked from turboderp's `master` after v1.5.3 are upstream code, not ROCm edits, and are not listed here. `UPSTREAM_BACKPORTS.md` records each one with its sha, plus every upstream commit left out and why.

For each file, record the reason, what changed, and how to verify it.

| File | Change | Why | Verify |
|---|---|---|---|
| `exllamav3/generator/generator.py` (`iterate_draftmodel_dflash_gen`), `exllamav3/architecture/dflash_laguna.py` + `dflash.py` (`sample_from_state`) | Without a draft calibrator, the generator sets `params["draft_rows"] = window + 1`; the two per-row-argmax DFlash drafters crop the state to those rows before the target's lm_head. DFlash2 (selector walk over all rows) and the MTP drafters ignore the key. | The DFlash block is always 16 rows, but only the anchor + ndt rows are consumed: the draft lm_head (Laguna: 100352 x 3072 at 6 bpw) ran at m = 16 for 4 useful rows. Laguna ndt 3: 3.75 -> 1.18 ms per round (opt/dflash-drafter, 2026-09-30). Platform-neutral; a candidate for upstream. | Not bit-identical to the m = 16 head: m = 4 takes the multi-row GEMV instead of the GEMM, and 1 of 104 rounds flipped a near-tie draft token. Output is unaffected, since the target verifies every draft. Re-check: the draft-id comparison in the opt/dflash-drafter census probe, plus DFlash acceptance within noise. |
| `exllamav3/architecture/dflash_laguna.py` (`prepare_inputs`, `_short_block_pays`), `exllamav3/modules/arch_specific/dflash.py` (`DFlashInputLayer.forward`) | A causal Laguna DFlash drafter with EXL3 weights sets `params["draft_block_rows"] = min(draft_rows, block_size)`; the input layer builds that many rows (anchor + masks) instead of `native_draft_len`. fp16 drafters and non-causal DFlash keep the full block. | Causal: row j attends only to rows <= j, so rows past anchor + ndt never change the draft. At m = 16 an EXL3 drafter falls off the m <= 8 GEMV paths onto the GEMM (down_proj 4 bpw: 420 us, ~45 GB/s); at m = 4 it stays on the multi-row GEMV. Laguna-S EXL3 4 bpw drafter, ndt 3: 13.3 -> 3.6 ms per draft step. An fp16 drafter gets slower (11.3 -> 13.7 ms, hipBLAS small-m), hence the gate. | Greedy draft-id comparison, truncated vs full block (opt/dflash-drafter census probe, 256 tokens): fp16 94/94 rounds identical (gate bypassed); EXL3 4 bpw 94/95 (one m = 4 GEMV vs m = 16 GEMM rounding flip). DFlash acceptance within noise. |
| `exllamav3/generator/draft_confidence.py` (`estimate`, `add_label`) | A non-finite confidence score gets an estimate of 0.0, which cuts the draft window there, and its label is dropped. | A drafter that produced NaN logits (seen with the Qwen3.8-Flash-Next MTP head, `-mtp -dds`) gave a NaN score, and `math.floor` raised "cannot convert float NaN to integer" inside `Generator.iterate()`. That is outside the per-job error containment, so `AsyncGenerator.error` latched and every later request failed until restart. The target model verifies every draft token anyway. Platform-neutral; a candidate for upstream, whose `master` (v1.6.1) has the same code. | `tests/test_draft_confidence_nonfinite.py`. |
| `exllamav3/ext.py` (module level) | On ROCm, a missing extension, or one that fails to import, raises `ImportError` naming `rocm_tools/build_rocm10.sh` and `--no-build-isolation`, before the JIT fallback (`torch.utils.cpp_extension.load`) could start. CUDA is unchanged. | The JIT path compiles every `.c`/`.cpp`/`.cu` without `ROCM_EXCLUDE`, the `rocm/` siblings or the `hip_compat` force-include (191 sources, no `.hip`). On ROCm it can only end in a long, failing compile. An extension built against another torch raised a bare `ImportError`. Branch `fix/rocm-import-guards`, `d0398fb8`. | `tests/test_rocm_import_guards_.py`: shadow modules make the extension missing or unloadable in a child process; the old code reaches the JIT. |
