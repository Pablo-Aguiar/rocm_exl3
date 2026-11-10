# Tools: inventory and portability

`rocm_tools/` holds 71 entries and `bench/` holds 13 (2026-11-10). What each verification tool checks is
listed once, in RDNA_NOTES "Verification tools". This page adds the tools missing from that
table, and records what each tool **assumes about the machine**. Layer A wrote them on
CarouselAether's gfx1151 box.

## Missing from the RDNA_NOTES table

| Tool | Purpose |
|---|---|
| `rocm_tools/build_rocm10.sh` | Supported build. Scrubs `/opt/rocm`, runs `rocm-sdk init` if needed, then `pip install --no-build-isolation .`. `-e` gives an editable install. |
| `rocm_tools/cpu_moe_half_check.py` | CPU MoE kernel at K 1.5–4 (native and swizzled) against GPU reconstruct (L-012) |
| `rocm_tools/qsa_select_check.py` | QSA sparse decode bounds (L-008). It is in the table, but it is the only model-level guard for that bug. |
| `rocm_tools/check_exclude_sync.py` | setup.py `ROCM_EXCLUDE` vs `hipcc_probe.sh`'s exclusion regex on every upstream source (L-021); run by CI |
| `rocm_tools/expandable_oom_check.py` | Whether this torch still hands out unbacked memory after an out-of-memory with expandable segments (R-013). Fills the whole GPU; run before opting back in after a torch or ROCm upgrade. `--off` is the control. |
| `rocm_tools/sampling_containment_check.py` | Per-job containment of sampling failures on a real model (L-020): sampler, filters, n-gram speculative, async, device error. `-m <model>`. |
| `rocm_tools/moe_decode_route_check.py` | Every GPU MoE layer's decode (the ROCm mgemm route, or the dense path where it does not apply) against the dense per-expert path at bsz 1-3, on decode inputs recorded from a short greedy generation (L-035). `-m <model>` plus model_init flags (`-mcl`, `-cs`). Run it on any new MoE architecture. |
| `rocm_tools/harmony_live_check.py` | Harmony (L-036) and Muse-Glimmer (L-037) output parsing on a real model: greedy chat responses (answers, tool calls, raw history) fed to `HarmonyParser` as the server feeds it, compared with an oracle that splits the generated token ids at the control ids. `-m <model>` plus model_init flags. Run it after a library or tokenizer change. |
| `rocm_tools/exl3_server/test_{tool_calls,reasoning,messages,errors}.py` | Server unit tests. Plain scripts, not pytest. |
| `rocm_tools/exl3_webui/tests/*.mjs` | Proxy and tools unit tests (`node --test`), Playwright browser suite (mock), real-model smoke test (`real-smoke.mjs`) and real-model browser test (`real-browser.mjs`, L-036) |
| `rocm_tools/exl3_webui/prepare.sh`, `run.sh` | Build and run the WebUI auxiliary |
| `bench/run_bench.py`, `run_ppl.sh`, `run_gates.sh`, `run_counters.sh`, `regress.sh`/`regress.py`/`regress_bitwise.py`, `profile_region.py`, `analyze_trace.py`, `analyze_counters.py` | Bench harness and regression suite (see [`bench/REGRESS.md`](../../bench/REGRESS.md)) |

## Non-portable assumptions

Checked on 2026-10-17. These are facts about the scripts; none of them has been changed yet
(PLAN F0/F6).

| Script | Assumption | Effect here |
|---|---|---|
| `bench/gate_min.sh` | none: repo, Python and arch discovered; models as `-m` | Runs (PLAN F0.4); replaces `run_gates.sh` here for tiers 1–4 |
| `bench/run_gates.sh` | `ROOT=/home/carousel/Desktop/exlproject`; sources `benv.sh`; `thermal_guard.py`; DS4 at `~/models/...`; WMMA gate built with `GPU_ARCH=gfx1151` and `.venv10/.../_rocm_sdk_devel` | Does not run |
| `bench/regress.sh`, `regress.py`, `regress_ref/ref.json` | `exlproject/` paths (~60 in `ref.json`), 112 GB systemd scope, CPU-boost sysfs control, references recorded on gfx1151 | Does not run; references not comparable |
| `bench/run_ppl.sh`, `run_counters.sh` | `exlproject/`, a writable `power_dpm_force_performance_level` | Does not run |
| `bench/run_bench.py`, `rocm_tools/bench_mtp.py`, `dflash_census.py` | `~/models` defaults | Pass paths explicitly |
| `rocm_tools/attn_8k_check.py` | `REPO="/home/carousel/Desktop/exlproject/rocm_exl3"` | Edit or pass a path |
| `rocm_tools/gap_profile.py` | `EXL3_REPO` default `/home/carousel/.../rocm_exl3_714` | Set `EXL3_REPO` |
| `rocm_tools/build_wmma_gate.sh` | default `GPU_ARCH=gfx1151` (`OUT_DIR` defaults to `$TMPDIR/wmma_gate` since L-021) | Set `GPU_ARCH`; `gate_min.sh` does |
| `rocm_tools/build_coop_check.sh`, `build_gemv_tiles_bench.sh` | default `GPU_ARCH=gfx1151`, output to `/tmp` | Set `GPU_ARCH` |
| `rocm_tools/hipcc_probe.sh` | `ROCM_PATH` default `/opt/rocm`; falls back to gfx1151 without rocminfo; **90 KB LDS for gfx110x/gfx120x, while setup.py uses 64 KB** (R-017) | Use a full build as the compile check on gfx1100 |
| `rocm_tools/exl3_webui/prepare.sh` | a llama.cpp checkout holding the pinned revision | Pass it, or set `LLAMA_CPP_DIR` (default `~/llama.cpp`) |

Build outputs: never build in `/tmp`. On this machine `/tmp` is tmpfs, and a parallel wheel build
there triggered systemd-oomd, which killed the desktop session (2026-10-12). Build on disk with
`MAX_JOBS=8`.

## Tools that must not be run casually

- `stream_wedge_check.hip` hangs ROCm 7.2.4.
- PMC collection deadlocks MoE kernels.
- `profile_decode.py` and other profilers need a canary capture and a timeout first.
- Any reproducer of a GPU fault belongs in a subprocess with a timeout.

See TESTING "GPU-hang risk".
