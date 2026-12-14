# ROCm edits to upstream Python files

## Native candidate based on v1.7.2

L-004 and L-045 retain non-finite score handling in `generator/draft_confidence.py`.
The block paths in `generator/generator.py` use the same validity rule for DFly and
DFlash. Drop the delta once the upstream calibrator ignores non-finite labels and its
sequential and block paths pass `tests/test_draft_confidence_nonfinite.py`.

L-046 ports L-020 to `generator/generator.py`. Keep the job-local exception classifier,
the failed row through readback and draft bookkeeping, and the final call to
`reap_failed_job`. On the next engine update, run `tests/test_sampling_error_class_.py`,
`tests/test_sampling_containment_cpu_.py` and `rocm_tools/sampling_containment_check.py`
on a recurrent model before dropping this delta.

L-047 changes `generator/job.py` in the native candidate. Preserve terminal text matching
after UTF-8 repair and before the length or filter flush. Compare the banned-string
checkpoint against `tests/test_terminal_strings.py` when updating the engine.

L-048 extends L-046 in `generator/generator.py`. Before removing the change,
verify filter activation before page allocation, isolation of worker selection
failures, draining of pending work and propagation of fatal errors with
`tests/test_filter_activation.py`.

L-049 extends L-047 in `generator/job.py`. Before removing the change, verify
nonterminal requeue deferral under banned strings, full-hold fallback rewind
without partial-prefix leaks, deferred publication of unchecked pages (including
through `settle_checkpoint` and `stop_token` chaining) and bounded hold reserves
with `tests/test_requeue_strings.py` and `tests/test_terminal_strings.py`.

L-050 hardens `cache/cache.py`, `generator/generator.py` and
`generator/async_generator.py` for cache slot ownership, idle flushes, and early
constructor validation. Before removing the change, verify generation-checked
idempotent `Cache.release_state()`, `_owns_cache()`/`_closed` guards on `cancel`,
`clear_queue`, `enqueue`, `iterate`, `has_idle_work`, `flush_cache_to_disk` and
`close`, `@torch.inference_mode()` on `_flush_to_disk_inner()`, and constructor
validation before ownership takeover with `tests/test_cache_slot_ownership.py`.

L-051 adds `util/sigint.py` and hardens `modules/embedding.py`,
`modules/row_table.py` and `util/memory.py` (L-043 port). Before removing the
change, verify `TableEmbedding` `U == 0` multimodal batches, 2D shard checks,
staging-set / `_decode_pending` / C++ gather-handle ownership under errors and
`SIGINT`, failure-path upload event recording, and `lock_host_tensors` rollback
with `tests/test_qwen4_review_r2_.py` and `tests/test_row_table_and_ngram_dim_.py`.

## Legacy backend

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
| `exllamav3/generator/generator.py` (`iterate_gen`, `_contain_sampling_error`, `_is_job_local_error`) | An ordinary exception raised while one job's filter masks, past IDs or logits are prepared or sampled (single-token and speculative paths) is recorded per job; the job keeps its batch row for the round (`accepted_lengths`, the draft/state index `j`, the MTP/DFlash carry loops skip it) and is reaped through `reap_failed_job` before the completed jobs are released. Device errors (`torch.AcceleratorError`, `HIP error`/`CUDA error` text) and BaseExceptions still escape `iterate()`. | Sampling ran outside `reap_failed_job`, so a failure in one job (R-003's out-of-vocabulary DRY candidate, a grammar filter, a custom sampler) escaped `iterate()`; `AsyncGenerator` latched it and every later request failed until restart, with that round's pages and recurrent slots never returned. PLAN F5, branch `fix/generator-sampling-containment`. Platform-neutral; upstream `master` has the same gap, so a candidate for upstream. | `rocm_tools/sampling_containment_check.py -m <model>` (sampler, background and sync filter, n-gram speculative, async, device-error cases; on the old code 5 of 6 fail, with the error latched and 3 pages and 3 slots leaked), `tests/test_sampling_error_class_.py`. |
| `exllamav3/architecture/dflash_laguna.py` (`prepare_inputs`, `_short_block_pays`), `exllamav3/modules/arch_specific/dflash.py` (`DFlashInputLayer.forward`) | A causal Laguna DFlash drafter with EXL3 weights sets `params["draft_block_rows"] = min(draft_rows, block_size)`; the input layer builds that many rows (anchor + masks) instead of `native_draft_len`. fp16 drafters and non-causal DFlash keep the full block. | Causal: row j attends only to rows <= j, so rows past anchor + ndt never change the draft. At m = 16 an EXL3 drafter falls off the m <= 8 GEMV paths onto the GEMM (down_proj 4 bpw: 420 us, ~45 GB/s); at m = 4 it stays on the multi-row GEMV. Laguna-S EXL3 4 bpw drafter, ndt 3: 13.3 -> 3.6 ms per draft step. An fp16 drafter gets slower (11.3 -> 13.7 ms, hipBLAS small-m), hence the gate. | Greedy draft-id comparison, truncated vs full block (opt/dflash-drafter census probe, 256 tokens): fp16 94/94 rounds identical (gate bypassed); EXL3 4 bpw 94/95 (one m = 4 GEMV vs m = 16 GEMM rounding flip). DFlash acceptance within noise. |
| `exllamav3/generator/draft_confidence.py` (`estimate`, `add_label`) | A non-finite confidence score gets an estimate of 0.0, which cuts the draft window there, and its label is dropped. | A drafter that produced NaN logits (seen with the Qwen3.8-Flash-Next MTP head, `-mtp -dds`) gave a NaN score, and `math.floor` raised "cannot convert float NaN to integer" inside `Generator.iterate()`. That is outside the per-job error containment, so `AsyncGenerator.error` latched and every later request failed until restart. The target model verifies every draft token anyway. Platform-neutral; a candidate for upstream, whose `master` (v1.6.1) has the same code. | `tests/test_draft_confidence_nonfinite.py`. |
| `exllamav3/ext.py` (module level) | On ROCm, a missing extension, or one that fails to import, raises `ImportError` naming `rocm_tools/build_rocm10.sh` and `--no-build-isolation`, before the JIT fallback (`torch.utils.cpp_extension.load`) could start. CUDA is unchanged. | The JIT path compiles every `.c`/`.cpp`/`.cu` without `ROCM_EXCLUDE`, the `rocm/` siblings or the `hip_compat` force-include (191 sources, no `.hip`). On ROCm it can only end in a long, failing compile. An extension built against another torch raised a bare `ImportError`. Branch `fix/rocm-import-guards`, `d0398fb8`. | `tests/test_rocm_import_guards_.py`: shadow modules make the extension missing or unloadable in a child process; the old code reaches the JIT. |
| `exllamav3/modules/ngram_embedding.py`, `row_table.py`, `embedding.py`, `generator/generator.py`, `generator/job.py` | Minimal port of `head_dim` generalization from `3e9ead26` (replacing hardcoded `ROW_DIM = 160` with `self.head_dim <= 256` multiple of 16), plus fork hardening from Codex review `rocm-exl3-qwen4-rev`: skip `sampled is None` in `prefetch_tokens` (L-020 interaction), handle `U == 0` in `TableEmbedding` for mixed multimodal batches, `RowTable` staging rollback and shard validation, `head_vocab_sizes > 0` check, and drop missing `self.pipeline_flush()` from `933d91dd`; review rounds 2–6 (`fix/qwen4-review-r2`): rank-2 shards, staging-set ownership on failure paths (`_make_room`/`_take_pin`), `ngram_lock` exact rollback, `util/sigint.py` `defer_sigint()`; `qwen4_exp_mtp.py` flat RMS from `180bd976` (`fix/qwen4-mtp-flat-norm`). | Supports Qwen4-35B-A3B's 128-D n-gram table and quantized `embed_tokens` without pulling in unrelated HYV4-Flash / DeepSeek-V4.1 / pipelined-prefill series. Branches `feat/row-table-and-ngram-dim` and `fix/turboderp-backports-v170` (L-043). | `tests/test_row_table_and_ngram_dim_.py` (12 cases), `tests/test_job_page_collision_.py` (1 case), `tests/test_qwen4_review_r2_.py` (22 cases), live Qwen4-35B-A3B 256K run on gfx1100. |
