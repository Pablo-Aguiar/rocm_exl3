#!/usr/bin/env bash
# Portable minimum gate (docs/fork/PLAN.md F0.4): TESTING.md tiers 1-4 on one local GPU.
#
#   bench/gate_min.sh [-o logdir] [--tiers 1234] [--browser] [--only-module test_x.py ...]
#                     [-m model_dir ...]
#
#   tier 1  server + WebUI tests (no GPU, no model); --browser adds tests/browser.mjs
#           (Chrome/Chromium from $EXL3_TEST_CHROMIUM, PATH or Playwright's download)
#   tier 2  native v1.7.2 ROCm static/build checks (190 TUs, no rocm_py, 81 architectures,
#           check_private_info.py) + WMMA design-check and bit-exact golden gate (wmma_gate.hip)
#   tier 3  pytest across fork tests/test_*.py and upstream single-GPU subdirs (cache, generator,
#           tokenizer, loader, model_setup, moe_cpu, graph, kernels, modules), ONE MODULE PER
#           PROCESS with a timeout and positive test collection enforcement (AUD-01)
#   tier 4  standalone model-free GPU verification scripts outside pytest (wmma_gemm_check.py)
#   -m      optional: rocm_tools/gen_smoke.py per model (output judged by a human, rc checked)
#
# Nothing is hard-coded to a machine: the repo comes from this script's path, Python from
# $PYTHON / the active venv / <repo>/.venv, the arch from rocminfo, models from -m. Python
# modules come from this repo (prepended to PYTHONPATH) while the compiled extension comes from
# any user-supplied PYTHONPATH (e.g. build/iso-X) or the venv's site-packages; env.txt records
# both paths and the extension SHA-256. Logs (default <repo>/build/gate/<commit>) hold env.txt,
# one log per step and summary.txt; the exit code is 0 only when every failure is a known flake
# that passes alone.
#
# GPU-hang risk (TESTING.md): on a desktop GPU a faulting kernel can reset the GPU and the
# graphical session with it. Close work first; prefer a text console.
set -uo pipefail
shopt -s nullglob

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LOGDIR= BROWSER=0 TIERS=1234 MODELS=() ONLY=()
while (( $# )); do
  case $1 in
    -o) LOGDIR=$2; shift 2 ;;
    -m) MODELS+=("$2"); shift 2 ;;
    --browser) BROWSER=1; shift ;;
    --tiers) TIERS=$2; shift 2 ;;
    --only-module) ONLY+=("$2"); shift 2 ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

PY=${PYTHON:-${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}}
[[ -z $PY && -x $REPO/.venv/bin/python ]] && PY=$REPO/.venv/bin/python
PY=${PY:-python3}
MOD_TIMEOUT=${GATE_MODULE_TIMEOUT:-1800}

COMMIT=$(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet HEAD -- . ':!bench' || echo "-dirty")
LOGDIR=${LOGDIR:-$REPO/build/gate/$COMMIT}
mkdir -p "$LOGDIR"
LOGDIR=$(cd "$LOGDIR" && pwd)   # the tiers cd around
SUMMARY=$LOGDIR/summary.txt
: > "$SUMMARY"
# ROCm SDK of the venv (TheRock wheel), else system /opt/rocm when present
SDK=$(PATH=$(dirname "$PY"):$PATH rocm-sdk path --root 2>/dev/null) || SDK=
ROCM_ENV=()
ROCM_DESC="none"
WMMA_LD_LIB=""
if [[ -n $SDK && -x $SDK/bin/hipcc ]]; then
  ROCM_ENV=(PATH="$SDK/bin:$(dirname "$PY"):$PATH" ROCM_PATH="$SDK" ROCM_HOME="$SDK")
  ROCM_DESC="$SDK (venv)"
  WMMA_LD_LIB="$SDK/lib"
elif [[ -x /opt/rocm/bin/hipcc ]]; then
  ROCM_ENV=(PATH="/opt/rocm/bin:$(dirname "$PY"):$PATH" ROCM_PATH="/opt/rocm" ROCM_HOME="/opt/rocm")
  ROCM_DESC="/opt/rocm (system)"
fi
ARCH=$(env "${ROCM_ENV[@]}" rocminfo 2>/dev/null | awk '/^  Name:.*gfx/{print $2; exit}')

# Upstream base tag audited for native ROCm inputs (matches .github/workflows/fork-checks.yml)
NATIVE_BASE=896a4f1213ce48138cc5837a6417d41cf5d4bf33

# Known flakes: each must also pass when rerun alone in a fresh process to count as a flake.
KNOWN_FLAKES=(
  'tests/modules/mla/test_mla_dsa.py::test_dsa_selection[[]300[]]'
  'tests/modules/mla/test_mla_dsa.py::test_dsa_cached_quant_decode[[]4[]]'
  'tests/modules/mla/test_mla_dsa.py::test_dsa_cached_quant_decode[[]8[]]'
  'tests/modules/mla/test_mla_dsa.py::test_dsa_cached_quant_prefill[[]4[]]'
)

# Upstream test subdirectories run in tier 3 (1 module per process, -m "not model").
# Excluded dirs:
#   tests/e2e, tests/parity         -> model-weight tests (@pytest.mark.model)
#   tests/tp                        -> multi-GPU tensor parallelism (unavailable on 1 ROCm GPU)
#   tests/conversion                -> quantization/conversion is untested on RDNA (KNOWN_ISSUES)
#   tests/mla_query_lifetime_cpu    -> stale upstream stub missing self.sinks on MLAttention._attend
UPSTREAM_DIRS=(
  tests/cache
  tests/generator
  tests/tokenizer
  tests/loader
  tests/model_setup
  tests/moe_cpu
  tests/graph
  tests/kernels
  tests/modules
)

# Known upstream deselections (each empirically diagnosed on native v1.7.2 + RX 7900 XT):
# - test_gated_delta_rule.py history=True 2047/2049: 20 GB VRAM OOM inside assert_close (not kernel)
# - test_dflash2.py::test_topk_cuda_matches_torch: exact fp16 tie at k=16; covered by test_dflash2_topk_ties_.py
# - test_cancel_prefill_checkpoint.py: missing @pytest.mark.model("recurrent") upstream
# - test_disk_cache / test_swap_sweep_inference_mode / test_dflash2 (2 cases): stale upstream test stubs
# - test_prefill_sub_chunk.py::test_mla_dsa_full_shared_and_export_sub_chunk: 1-ulp fp16 rank-64 tie-flip
#   on row 77 (194/195 rows match to 5.5e-4)
DESELECT=(
  'tests/kernels/recurrent/test_gated_delta_rule.py::test_cuda_recurrent_gated_delta_rule_matches_torch[True-1-2047-2-8-128-128-fp32_state]'
  'tests/kernels/recurrent/test_gated_delta_rule.py::test_cuda_recurrent_gated_delta_rule_matches_torch[True-1-2047-2-8-128-128-fp16_state]'
  'tests/kernels/recurrent/test_gated_delta_rule.py::test_cuda_recurrent_gated_delta_rule_matches_torch[True-1-2049-2-8-128-128-fp32_state]'
  'tests/kernels/recurrent/test_gated_delta_rule.py::test_cuda_recurrent_gated_delta_rule_matches_torch[True-1-2049-2-8-128-128-fp16_state]'
  'tests/modules/draft/test_dflash2.py::test_topk_cuda_matches_torch'
  'tests/modules/draft/test_dflash2.py::test_prepare_inputs_sets_anchor_and_uses_dflash_attention_setup'
  'tests/modules/draft/test_dflash2.py::test_tp_target_is_rejected_during_attach'
  'tests/generator/test_cancel_prefill_checkpoint.py::test_retry_resumes_where_a_cancelled_prefill_stopped'
  'tests/cache/test_disk_cache.py::test_unreadable_checkpoint_falls_back_to_a_lower_one'
  'tests/moe_cpu/test_swap_sweep_inference_mode.py::test_queue_drained_hook_enters_inference_mode'
  'tests/modules/attention/test_prefill_sub_chunk.py::test_mla_dsa_full_shared_and_export_sub_chunk'
)

# Explicit upstream rc=5 allowlists (AUD-01: any other module returning rc=5 fails hard).
# 1) Optional dependency skipped at module import (pytest.importorskip("zstandard")):
OPTIONAL_UPSTREAM_SKIP_RC5=(
  'tests/generator/ngram/test_build_sam.py'
  'tests/generator/ngram/test_ngram_corpus.py'
)
# 2) Modules whose every test is marked @pytest.mark.model (or in DESELECT above):
MODEL_ONLY_UPSTREAM_RC5=(
  'tests/generator/test_batch_readback_equivalence.py'
  'tests/generator/test_cache_edge.py'
  'tests/generator/test_cancel_prefill_checkpoint.py'
  'tests/generator/test_job_swap_settings.py'
  'tests/generator/test_max_new_tokens.py'
  'tests/generator/test_streaming_utf8.py'
  'tests/tokenizer/test_decode_specials.py'
  'tests/loader/test_vision_pinned.py'
  'tests/moe_cpu/test_reload.py'
  'tests/graph/test_moe_shared_expert_graph.py'
  'tests/graph/test_recurrent_graph_geometry.py'
  'tests/modules/embedding/test_ngram_prefetch.py'
)

# Standalone model-free GPU scripts outside pytest (tier 4).
# (test_reconstruct_had.py and test_dsa_kernels.py moved into pytest under tests/kernels/ in v1.7.2.)
SCRIPTS=(
  'rocm_tools/wmma_gemm_check.py --quick'
)

fail=0
note() { printf '%s\n' "$*" | tee -a "$SUMMARY"; }
run() {   # name, timeout, command... (run from the current directory)
  local name=$1 t=$2; shift 2
  timeout "$t" "$@" > "$LOGDIR/$name.log" 2>&1
}
is_known() {
  local id=$1 k
  for k in "${KNOWN_FLAKES[@]}"; do [[ $id == $k ]] && return 0; done
  return 1
}
in_list() {
  local needle=$1 item; shift
  for item in "$@"; do [[ $item == "$needle" ]] && return 0; done
  return 1
}
matches_only() {
  local rel=$1 base=${1##*/} stripped=${1#tests/} o
  (( ! ${#ONLY[@]} )) && return 0
  for o in "${ONLY[@]}"; do
    [[ $o == "$rel" || $o == "$stripped" || $o == "$base" ]] && return 0
  done
  return 1
}

# ---------------------------------------------------------------- environment
GATE_PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
{
  echo "date      $(date -Iseconds)"
  echo "commit    $COMMIT ($(git -C "$REPO" rev-parse --abbrev-ref HEAD))"
  echo "python    $PY"
  (cd / && PYTHONPATH="$GATE_PYTHONPATH" "$PY" - <<'EOF' 2>&1
import hashlib, os, sys
print("pyver    ", sys.version.split()[0])
try:
    import torch
    print("torch    ", torch.__version__, "hip", torch.version.hip)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print("gpu      ", p.name, getattr(p, "gcnArchName", "?"), f"{p.total_memory / 2**30:.1f} GiB")
except Exception as e:
    print("torch     import failed:", e)
try:
    import triton; print("triton   ", triton.__version__)
except Exception as e:
    print("triton    import failed:", e)
try:
    import exllamav3_ext, exllamav3
    ext = exllamav3_ext.__file__
    print("package  ", os.path.dirname(exllamav3.__file__))
    print("extension", ext, hashlib.sha256(open(ext, "rb").read()).hexdigest())
except Exception as e:
    print("extension import failed:", e)
EOF
  )
  echo "arch      ${ARCH:-unknown (rocminfo)}"
  echo "rocm sdk  $ROCM_DESC"
  echo "node      $(node --version 2>/dev/null || echo none)"
  echo "PYTHONPATH=$GATE_PYTHONPATH"
  env | grep -E '^(EXL3_|HIP_|PYTORCH_|HSA_)' | sort
} > "$LOGDIR/env.txt"
note " -- gate_min $COMMIT -> $LOGDIR"
sed 's/^/    /' "$LOGDIR/env.txt" | grep -E 'torch|gpu|extension|arch'

# ---------------------------------------------------------------- tier 1
tier() { [[ $TIERS == *$1* ]]; }

cd "$REPO"
if tier 1; then
  note " -- tier 1: server and WebUI"
  srv=(rocm_tools/exl3_server/test_*.py) web=(rocm_tools/exl3_webui/tests/*.test.mjs)
  if (( ! ${#srv[@]} )); then
    note "  server: missing test modules"
    fail=1
  fi
  for t in "${srv[@]}"; do
    n=server_$(basename "$t" .py)
    if [[ $t == */test_review_2026_12_01.py ]]; then
      run "$n" 600 env PYTHONPATH="$GATE_PYTHONPATH" "$PY" -m pytest -q -p no:cacheprovider "$t"; rc=$?
    elif [[ $t == */test_tokenizer_real.py && -z ${EXL3_TEST_MODEL_DIRS:-} ]]; then
      note "  $n: optional real checkpoint tests, SKIPPED (EXL3_TEST_MODEL_DIRS unset)"
      continue
    else
      run "$n" 600 env PYTHONPATH="$GATE_PYTHONPATH" "$PY" "$t"; rc=$?
    fi
    if (( rc == 0 )) && ! grep -Eq '(^| )([1-9][0-9]*)(/[0-9]+| tests)? passed' "$LOGDIR/$n.log"; then
      note "  $n: no passing tests reported"
      rc=1
    fi
    (( rc )) && fail=1
    note "$(printf '  %-34s rc=%-3s %s' "$n" "$rc" "$(grep -iE 'passed|failed|ok|error' "$LOGDIR/$n.log" | tail -1)")"
  done
  if (( ! ${#web[@]} )); then
    note "  webui: no tests in this tree, SKIPPED"
  elif command -v node >/dev/null; then
    run webui_node 600 node --test "${web[@]}"; rc=$?
    (( rc )) && fail=1
    note "$(printf '  %-34s rc=%-3s %s' webui_node "$rc" "$(grep -E '^(#|ℹ) (pass|fail) ' "$LOGDIR/webui_node.log" | tr '\n' ' ')")"
    chrome=${EXL3_TEST_CHROMIUM:-}
    # Brave is not used: it drops the API key the auth step sets (browser.mjs fails there)
    for c in google-chrome-stable chromium chromium-browser \
             $(ls -d "$HOME"/.cache/ms-playwright/chromium-*/chrome-linux64/chrome 2>/dev/null | sort -V | tail -1); do
      [[ -n $chrome ]] && break
      chrome=$(command -v "$c")
    done
    if (( BROWSER )) && [[ -z $chrome ]]; then
      note "  webui_browser: no Chromium-based browser (set EXL3_TEST_CHROMIUM), SKIPPED"
    elif (( BROWSER )); then
      run webui_browser 900 env EXL3_TEST_CHROMIUM="$chrome" node rocm_tools/exl3_webui/tests/browser.mjs; rc=$?
      (( rc )) && fail=1
      if (( rc )); then res=$(grep -m1 -E 'Error|Expected|assert' "$LOGDIR/webui_browser.log")
      else res="$(grep -cE '^    "' "$LOGDIR/webui_browser.log") checks passed ($chrome)"; fi
      note "$(printf '  %-34s rc=%-3s %s' webui_browser "$rc" "$res")"
    fi
  else
    note "  webui: node not found, SKIPPED"
  fi
fi

check_native_inputs() {
  test ! -d exllamav3/rocm_py || { echo "legacy exllamav3/rocm_py directory still present"; return 1; }
  local refdir=""
  if git cat-file -e "${NATIVE_BASE}^{commit}" 2>/dev/null; then
    git diff --exit-code "$NATIVE_BASE" -- setup.py exllamav3/util/cuda_flags.py exllamav3/architecture/architectures.py || return 1
    refdir=$(mktemp -d)
    git archive "$NATIVE_BASE" exllamav3/exllamav3_ext | tar -xC "$refdir" || { rm -rf "$refdir"; return 1; }
  fi
  local rc=0
  # Pure-Python static check (does not import torch/exllamav3 or trigger extension JIT)
  timeout 120 env REFDIR="$refdir" NATIVE_BASE="$NATIVE_BASE" "$PY" - <<'PYEOF' || rc=$?
import ast, os, runpy
from pathlib import Path
flags = runpy.run_path("exllamav3/util/cuda_flags.py")
def selected(tree):
    root = tree / "exllamav3/exllamav3_ext"
    return {Path(u).relative_to(root) for u in flags["extension_sources"](str(root), hip=True)}
actual = selected(Path.cwd())
refdir = os.environ.get("REFDIR", "")
if refdir:
    expected = selected(Path(refdir))
    assert expected and actual == expected, sorted(actual ^ expected)
    tag_note = f"match {os.environ['NATIVE_BASE'][:8]}"
else:
    assert len(actual) == 190, f"expected 190 ROCm TUs, got {len(actual)}"
    tag_note = "no git base (count only)"
tree = ast.parse(Path("exllamav3/architecture/architectures.py").read_text(encoding="utf-8"))
arch_val = next(
    node.value for node in tree.body
    if isinstance(node, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "ARCHITECTURES" for t in node.targets)
)
if isinstance(arch_val, ast.Dict):
    n_arch = len(arch_val.keys)
elif isinstance(arch_val, ast.DictComp) and arch_val.generators and isinstance(arch_val.generators[0].iter, (ast.List, ast.Tuple)):
    n_arch = len(arch_val.generators[0].iter.elts)
else:
    raise AssertionError(f"unexpected ARCHITECTURES AST node: {type(arch_val).__name__}")
assert n_arch == 81, f"expected 81 architectures, got {n_arch}"
print(f"{len(actual)} ROCm TUs ({tag_note}); {n_arch} architectures; no rocm_py")
PYEOF
  [[ -n $refdir ]] && rm -rf "$refdir"
  return $rc
}

# ---------------------------------------------------------------- tier 2
if tier 2; then
  note " -- tier 2: native ROCm static/build checks and WMMA gate (arch ${ARCH:-default})"
  check_native_inputs > "$LOGDIR/native_inputs.log" 2>&1; rc=$?
  (( rc )) && fail=1
  note "$(printf '  %-34s rc=%-3s %s' native_inputs "$rc" "$(tail -1 "$LOGDIR/native_inputs.log")")"

  timeout 120 bash -c 'set -euo pipefail; "$1" rocm_tools/check_private_info.py --self-test; "$1" rocm_tools/check_private_info.py' _ "$PY" > "$LOGDIR/private_info.log" 2>&1; rc=$?
  (( rc )) && fail=1
  note "$(printf '  %-34s rc=%-3s %s' private_info "$rc" "$(tr '\n' '; ' < "$LOGDIR/private_info.log")")"

  run wmma_design 300 env OUT_DIR="$LOGDIR/wmma" rocm_tools/build_wmma_gate.sh --design-check; rc=$?
  (( rc )) && fail=1
  note "$(printf '  %-34s rc=%-3s %s' wmma_design "$rc" "$(tail -1 "$LOGDIR/wmma_design.log")")"

  # WMMA layout and regression gate: bit-exact against rocm_tools/wmma_gate.golden, which lists
  # the archs its bits were verified on (others report ARCH MISMATCH). Standalone hipcc build.
  WARCH=${ARCH:-gfx1100}
  WBIN=$LOGDIR/wmma/wmma_gate; [[ $WARCH == gfx1151 ]] || WBIN=${WBIN}_$WARCH
  run wmma_gate_build 900 env "${ROCM_ENV[@]}" GPU_ARCH="$WARCH" OUT_DIR="$LOGDIR/wmma" rocm_tools/build_wmma_gate.sh; rc=$?
  if (( rc == 0 )); then
    run wmma_gate 300 env ${WMMA_LD_LIB:+LD_LIBRARY_PATH="$WMMA_LD_LIB"} "$WBIN" --golden rocm_tools/wmma_gate.golden; rc=$?
    msg=$(grep -E 'gate cases passed' "$LOGDIR/wmma_gate.log")
  else
    msg="build failed (wmma_gate_build.log)"
  fi
  (( rc )) && fail=1
  note "$(printf '  %-34s rc=%-3s %s' wmma_gate "$rc" "$msg")"
fi

# ---------------------------------------------------------------- tier 3
if tier 3; then
  note " -- tier 3: pytest (flat fork + upstream subdirs), one module per process (timeout ${MOD_TIMEOUT}s)"
  if ! "$PY" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' >/dev/null 2>&1; then
    note "  tier 3: FAIL: no GPU visible (torch.cuda.is_available() is False; refusing silent GPU skip)"
    fail=1
  fi
  mapfile -t FLAT_MODS < <(find tests -maxdepth 1 -name 'test_*.py' | sort)
  UP_MODS=()
  for d in "${UPSTREAM_DIRS[@]}"; do
    [[ -d $d ]] || continue
    mapfile -t sub < <(find "$d" -name 'test_*.py' | sort)
    UP_MODS+=("${sub[@]}")
  done
  if (( ! ${#FLAT_MODS[@]} )); then
    note "  tier 3: no flat tests/test_*.py modules found"
    fail=1
  fi
  ALL_MODS=("${FLAT_MODS[@]}" "${UP_MODS[@]}")
  ran_mods=0
  for f in "${ALL_MODS[@]}"; do
    matches_only "$f" || continue
    ran_mods=$((ran_mods + 1))
    is_flat=0
    [[ $f != tests/*/* ]] && is_flat=1
    n=$(echo "${f#tests/}" | tr '/' '_' | sed 's/\.py$//')
    desel=()
    for d in "${DESELECT[@]}"; do [[ $d == $f::* ]] && desel+=(--deselect "$d"); done
    run "$n" "$MOD_TIMEOUT" env "${ROCM_ENV[@]}" PYTHONPATH="$GATE_PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 \
      "$PY" -m pytest -q -rfE -p no:cacheprovider --rootdir "$REPO" -m "not model" "${desel[@]}" "$f"; rc=$?
    res=$(grep -E '^=*.*( passed| failed| error| skipped| deselected| no tests ran)' "$LOGDIR/$n.log" | tail -1 | tr -d '=')
    verdict=ok
    case $rc in
      0)
        if (( is_flat )); then
          if ! grep -Eq '([1-9][0-9]* passed)' <<<"$res"; then
            verdict="FAIL: no passing tests in mandatory fork module (AUD-01)"; fail=1
          fi
        elif ! grep -Eq '([1-9][0-9]* (passed|skipped))' <<<"$res"; then
          verdict="FAIL: no tests executed (AUD-01)"; fail=1
        fi ;;
      5)
        if (( is_flat )); then
          verdict="FAIL: rc 5 (0 tests collected in mandatory fork module, AUD-01)"; fail=1
        elif in_list "$f" "${OPTIONAL_UPSTREAM_SKIP_RC5[@]}" && grep -Eq '[1-9][0-9]* skipped' <<<"$res"; then
          verdict="ok (allowlisted optional-dep importorskip)"
        elif in_list "$f" "${MODEL_ONLY_UPSTREAM_RC5[@]}" && grep -Eq '[1-9][0-9]* deselected' <<<"$res"; then
          verdict="ok (allowlisted model-only/deselected upstream module)"
        else
          verdict="FAIL: rc 5 (unlisted or 0-item collection, AUD-01)"; fail=1
        fi ;;
      1)
        mapfile -t failed < <(grep -E '^(FAILED|ERROR) ' "$LOGDIR/$n.log" | sed -E 's/^(FAILED|ERROR) //; s/ - .*//')
        for id in "${failed[@]}"; do
          if is_known "$id"; then
            timeout 600 env "${ROCM_ENV[@]}" PYTHONPATH="$GATE_PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 \
              "$PY" -m pytest -q -p no:cacheprovider --rootdir "$REPO" "$id" >> "$LOGDIR/$n.rerun.log" 2>&1 \
              && verdict="$verdict; known flake, passes alone: $id" \
              || { verdict="FAIL (known, fails alone too): $id"; fail=1; }
          else
            verdict="FAIL: $id"; fail=1
          fi
        done
        (( ${#failed[@]} )) || { verdict="FAIL (rc 1, no failure ids)"; fail=1; } ;;
      124) verdict="FAIL: timeout"; fail=1 ;;
      *) verdict="FAIL: rc $rc"; fail=1 ;;
    esac
    (( ${#desel[@]} )) && verdict="$verdict; deselected $(( ${#desel[@]} / 2 )) (DESELECT list)"
    note "$(printf '  rc=%-3s %-54s %s  [%s]' "$rc" "$f" "$res" "$verdict")"
  done
  if (( ! ran_mods )); then
    note "  tier 3: matched 0 modules (check --only-module filter)"
    fail=1
  fi
fi

# ---------------------------------------------------------------- tier 4
if tier 4; then
  note " -- tier 4: standalone scripts"
  for spec in "${SCRIPTS[@]}"; do
    read -r -a parts <<<"$spec"
    script=${parts[0]}
    matches_only "$script" || continue
    n=script_$(basename "$script" .py)
    run "$n" "$MOD_TIMEOUT" env "${ROCM_ENV[@]}" PYTHONPATH="$GATE_PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 \
      "$PY" "${parts[@]}"; rc=$?
    (( rc )) && fail=1
    note "$(printf '  rc=%-3s %-54s %s' "$rc" "$spec" "$(grep -E '=== (PASS|FAIL)|ALL PASS|FAIL' "$LOGDIR/$n.log" | tail -1)")"
  done
fi

# ---------------------------------------------------------------- models
cd "$REPO"
for m in "${MODELS[@]}"; do
  n=smoke_$(basename "$m")
  run "$n" 900 env PYTHONPATH="$GATE_PYTHONPATH" "$PY" rocm_tools/gen_smoke.py -m "$m"; rc=$?
  (( rc )) && fail=1
  note "$(printf '  rc=%-3s %-54s (read the text in %s)' "$rc" "$(basename "$m")" "$n.log")"
done

note " -- gate_min $COMMIT: $( (( fail )) && echo FAIL || echo PASS)"
exit $fail
