# Release notes: `develop` against CarouselAether `main`

What this fork (layer B) adds on top of CarouselAether's ROCm port (layer A, `main` at
`5226de53`, itself on turboderp v1.5.3). Written from the change records on 2026-10-27, brought up to L-040 on 2026-11-27, to L-042 on 2026-12-01, to L-043 on 2026-12-07 and to L-044 on 2026-12-09; each line
names its record, where the cause, the commits and the evidence are. No release has been
tagged yet; these notes describe `develop`.

Reference machine for every measurement: RX 7900 XT (gfx1100, 20 GB), i9-9980XE, ROCm 10 pip
SDK, torch `2.15.0.dev+rocm10.0`. Other parts are untested unless a record says otherwise.

## Library fixes

- **Block-reduce race** (`reduction.cuh`): Qwen-Next style MoE models drifted into incoherence;
  only lane 0 stores the block sum now. [L-001]
- **HIP graphs off by default**: long serving sessions on ROCm 10 died with memory access faults
  in graph replay. [L-002], [R-018]
- **Host-to-device copies** stage through pinned memory, and CPU-offload prefill writes the down
  projection in fp32, which removed a `torch.bincount` crash on long prompts. [L-003]
- **Draft confidence**: a NaN MTP draft score cuts the draft window and is logged. [L-004]
- **QSA sparse decode**: stale top-k scores past the context caused GPU faults within a minute
  of serving. The local patch was later replaced by turboderp's fix. [L-008], [R-005]
- **Half-integer CPU MoE** (1.5 / 2.5 / 3.5 bpw experts) decoded to garbage. [L-012]
- **Sampling failures are contained per job**: one job's failing filter or sampler no longer
  latches the generator error for every client, and its pages are freed. [L-020], [R-003]
- **Expandable segments off on ROCm**: stock PyTorch fails `empty_cache()` and hands out
  unbacked memory after an out-of-memory with them on. [L-022], [R-013]
- **Import guards**: a missing or broken ROCm extension raises with the build command instead of
  starting a CUDA JIT build; a `rocm_py` patch that fails to apply is reported, and
  `rocm_py.status()` returns the state. [R-006], [R-012]
- **RoPE** angle reduction is accurate to 1M positions. [R-008]
- **Top-P** keeps the token whose probability crosses P, as transformers and llama.cpp do (it was
  dropped). [L-029]
- **CPU MoE host affinity** is given back when the last offload model is unloaded, so a reload with
  another `-mct` is placed for its own worker count. [L-028], [R-015]
- **gpt-oss decoded to garbage**: the ROCm MoE decode route was taken for experts it does not
  support (bias, `swiglu_oai`, padding); it is now limited to the supported quant paths, and
  `rocm_tools/moe_decode_route_check.py` checks a new MoE architecture. [L-035]
- **Long conversations lost their prefix cache**: a prompt past 32k characters with a
  whitespace-only line (an indented blank line in pasted code) tokenized differently from the
  whole text, and the next turn re-prefilled most of it (7955 of 32697 tokens reused on
  Qwen3.8-27B, 32695 after). turboderp's fix, taken from `dev` ahead of a release. [L-039]
- **MGEMM with `-mcs`**: expert-range filtering past 128 slots wrote past two device arrays in
  the ROCm kernel; it is now refused with an error. turboderp's fix, ported to the RDNA sibling. [L-040]

## Performance

Measured on the reference machine with the served configurations (five alternated runs per arm):

- **CPU expert offload** (Qwen3.8-Flash-Next, `-mcl 41`, i9-9980XE AVX512-BW): turboderp's CPU MoE
  kernel series, prefill +29.7%, decode +8.7%, MTP decode +20.3%. Worker pinning is the default. [L-027]
- **GatedDeltaNet** b/a projection in one pass for up to 16 rows (Qwen3.8-27B): decode +3.75%, MTP
  +1.6–3.7%. [L-026]

VRAM, measured on the server with the served flags; speed unchanged:

- The load-time chunk size follows `-pcs`: +874 MiB free on Qwen3.8-27B, +740 MiB on
  Qwen3.8-Flash-Next. [L-033]
- Empty allocator segments are released after warmup: +276 / +346 MiB free. [L-034]

## turboderp backports

turboderp's fixes after v1.5.3 that apply to this tree, picked with `cherry-pick -x` and ported to
the ROCm siblings where the upstream file is replaced. The full list, with every commit that was
not taken and why, is [`rocm_patches/UPSTREAM_BACKPORTS.md`](../../rocm_patches/UPSTREAM_BACKPORTS.md).

- v1.5.4 to v1.6.0: 41 verbatim picks (generator, sampler, cache, loader, CPU MoE) and 4 ported
  to siblings. [L-013], [L-014]
- v1.6.1 to v1.6.3: CPU MoE reload state, DSv4 checkpoint size, QSA/MLA top-k bound, RoPE
  accuracy, and 17 latent fixes (penalty range, Gumbel batch noise, DSA top-k order, fractional
  trellis packing, recurrent state rollback, FP8 source weights, ...). [R-001], [R-002], [R-004],
  [L-019], [L-025]
- v1.6.4 and v1.6.5: cache edge for drafting jobs, tokenizer chunking (#545, #564), routing and
  n-gram table validation (#525, #526), static workspaces never destroyed, `-hq` promotion for
  the QSA indexer and Laguna, sampler past-ids flag (#557), `list_tensors()` prefix. [L-025]
- v1.6.6: split-registry order for `-mcs` with MTP (#573), the new loop detector (primed with the
  prompt; the server's `-lw` turns it on or off), and an early pick from `dev` of the paged
  prefill tile key. [L-030], [L-031], [L-032]
- v1.6.7 and `dev`: long-prompt tokenizer cuts (#599, #601), QSA selection weights released on
  unload; the MGEMM slot bound. Three kernel candidates wait for a model to validate them on.
  [L-039], [L-040]
- Qwen4-35B-A3B set (`a4ef8836`..v1.7.0 + `f7e6a55c`): `RowTable`, trellis+Hadamard quantized
  `embed_tokens`, 128-D n-gram embedding tables (`ngram_lock` updated for `-ngl`), fp32 MoE
  routing (`routing_rdna.hip` + `hgemm` fp32 prefill), Qwen4/Qwen4-MoE/VL architectures, QSA
  non-power-of-two partial RoPE pooling, Qwen4 chat template (#669), FLA Triton 3.8 autotune keys,
  and pending-prefill page collision fix; Qwen4 MTP flat RMS norm from v1.7.1 (`180bd976`), and
  failure-path hardening of `RowTable`, `ngram_lock` (Ctrl+C included) and the routing and n-gram
  native entry points from six Codex review rounds. On Qwen4-35B-A3B at 256K with 21 CPU expert
  layers the fork decodes about 8% faster than official exllamav3 v1.7.0 and leaves about 1.3 GiB
  less VRAM free. [L-043]
- VRAM: recurrent history sized by the draft length actually used (`-ndt`), `GatedResidual`'s fp16 up table
  released after load on ROCm (rebuilt per prefill call from the decode layout), and upstream's opt-in fp16 GDN
  state as `-rs16`. Qwen4-35B-A3B at 256K, `-mcl 21`, MTP: 2452 MiB free instead of 1292 (official v1.7.0: 2608),
  decode unchanged (9% faster than official). [L-044]

## Server and WebUI (`rocm_tools/`)

- **OpenAI-compatible server** (`exl3_server`): chat and completion endpoints, reasoning split,
  incremental tool-call parsing (streamed too), vision, n-gram and MTP drafting, DRY sampling.
  [L-006]
- **Errors reach the client** as an error event or HTTP 500; `/health` reports a dead generator;
  DRY and XTC parameters are validated. [L-009], [R-003], [R-009], [R-010], [R-011]
- **CPU MoE workers** are pinned, one per physical core, by default (measured faster here).
  [L-010], [L-011]
- **VRAM headroom check** after warmup refuses a configuration that leaves the GPU nearly full.
  [L-023], [R-019]
- **`/props`** reports the `rocm_py` patch state. [R-012]
- **OpenAI Harmony (gpt-oss) and Muse-Glimmer**: reasoning, final answer, function tool calls,
  multi-turn history and streaming for both formats (`-chf`), with the injected end of reasoning
  tracked by position, so it is never taken for the model's own. An audit's three defects
  (a held tool call returned after a UTF-8 repair, history that starts with or quotes markup,
  a `["string", "null"]` argument made a number) are fixed. [L-036], [L-037], [L-038]
- **Request checks and usage** (2026-12-01 review): `n` is limited to 1..`-maxn` (default 16),
  `max_tokens` and `max_completion_tokens` below 1 and empty prompts are refused before any job
  starts; usage sums every choice, and `stream_options.include_usage` ends the stream with a
  usage-only chunk (`choices: []`); a failure while building the response cancels the jobs
  already queued. [L-042], [R-021], [R-023], [R-025], [R-026], [R-027]
- **Device errors in prefill** are no longer taken for one request's error: they fail the
  generator, and the server exits with code 3 for a supervisor to restart it (`-kof` keeps it up,
  answering 503). [L-042], [R-020]
- **Harmony history**: system/developer messages sent after the first turn are merged into the
  opening instructions (they used to be dropped by the template); a tool result is matched to its
  call by id, also for a single call. [L-042], [R-022], [R-024]
- **llama.cpp WebUI** front end, built from a pinned llama.cpp revision, started with the server
  (`-no_webui` turns it off), with server tools confined to a root folder. [L-007], [L-018]
- **WebUI hardening** (2026-12-01 review): the MCP CORS proxy refuses browser navigations and
  sandboxes what it returns, so a proxied page cannot run as the UI and reach `/tools`; file
  writes refuse hard-linked files; `grep_search` runs in a worker with a 20 s deadline; a
  truncated shell output is marked in the stream too. [L-041]

## Tooling and process

- Portable minimum gate `bench/gate_min.sh` (tiers 1-4), WMMA golden verified on gfx1100, and a
  no-GPU CI workflow. [L-017], [L-021]
- No personal data or workstation paths in tracked files, checked in CI. [L-024]
- Documentation under [`docs/`](../README.md): layers, decisions, divergences, testing (including
  the GPU-reset risk on a desktop GPU) and the plan.

## Known limitations

- No tensor parallelism on ROCm.
- The native teardown SIGSEGV after a model load recorded on layer A does not reproduce on ROCm 10;
  tools still exit with `os._exit`. (PLAN F8.3)
- Conversion is untested on RDNA.
- CPU MoE stream memops (R-007) were measured and left out: the handoff kernels they would replace
  cost 1.3% of a decode token.
- Only gfx1100 is validated by this fork; layer A's numbers are from gfx1151.
- `exl3_server` is meant for one user: `-maxn` bounds one request, but nothing caps the jobs
  queued across requests.

[L-001]: ../changes/local.md
[L-002]: ../changes/local.md
[L-003]: ../changes/local.md
[L-004]: ../changes/local.md
[L-006]: ../changes/local.md
[L-007]: ../changes/local.md
[L-008]: ../changes/local.md
[L-009]: ../changes/local.md
[L-010]: ../changes/local.md
[L-011]: ../changes/local.md
[L-012]: ../changes/local.md
[L-013]: ../changes/local.md
[L-014]: ../changes/local.md
[L-017]: ../changes/local.md
[L-018]: ../changes/local.md
[L-019]: ../changes/local.md
[L-020]: ../changes/local.md
[L-021]: ../changes/local.md
[L-022]: ../changes/local.md
[L-023]: ../changes/local.md
[L-024]: ../changes/local.md
[L-025]: ../changes/local.md
[L-026]: ../changes/local.md
[L-027]: ../changes/local.md
[L-028]: ../changes/local.md
[L-029]: ../changes/local.md
[L-030]: ../changes/local.md
[L-031]: ../changes/local.md
[L-032]: ../changes/local.md
[L-033]: ../changes/local.md
[L-034]: ../changes/local.md
[L-035]: ../changes/local.md
[L-036]: ../changes/local.md
[L-037]: ../changes/local.md
[L-038]: ../changes/local.md
[L-039]: ../changes/local.md
[L-040]: ../changes/local.md
[L-041]: ../changes/local.md
[L-042]: ../changes/local.md
[L-043]: ../changes/local.md
[L-044]: ../changes/local.md
[R-015]: ../changes/reviews.md
[R-001]: ../changes/reviews.md
[R-002]: ../changes/reviews.md
[R-003]: ../changes/reviews.md
[R-004]: ../changes/reviews.md
[R-005]: ../changes/reviews.md
[R-006]: ../changes/reviews.md
[R-008]: ../changes/reviews.md
[R-009]: ../changes/reviews.md
[R-010]: ../changes/reviews.md
[R-011]: ../changes/reviews.md
[R-012]: ../changes/reviews.md
[R-013]: ../changes/reviews.md
[R-018]: ../changes/reviews.md
[R-019]: ../changes/reviews.md
[R-020]: ../changes/reviews.md
[R-021]: ../changes/reviews.md
[R-022]: ../changes/reviews.md
[R-023]: ../changes/reviews.md
[R-024]: ../changes/reviews.md
[R-025]: ../changes/reviews.md
[R-026]: ../changes/reviews.md
[R-027]: ../changes/reviews.md
