#!/usr/bin/env bash
# Portable minimum gate (docs/fork/PLAN.md F0.4): TESTING.md tiers 1-4 on one local GPU.
#
#   bench/gate_min.sh [-o logdir] [--tiers 1234] [--browser] [--only-module test_x.py ...]
#                     [-m model_dir ...]
#
#   tier 1  server + WebUI tests (no GPU, no model); --browser adds tests/browser.mjs
#           (Chrome/Chromium from $EXL3_TEST_CHROMIUM, PATH or Playwright's download)
#   tier 2  hipcc_probe.sh --all for the installed GPU's arch, gen_det_siblings.py --check,
#           the WMMA gate (rocm_tools/wmma_gate.hip) against its golden
#   tier 3  tests/ under pytest, ONE MODULE PER PROCESS with a timeout (a faulting kernel takes
#           one module down, not the run; the Windows-simulation tests get their own process)
#   tier 4  the main() scripts pytest collects nothing from
#   -m      optional: rocm_tools/gen_smoke.py per model (output judged by a human, rc checked)
#
# Nothing is hard-coded to a machine: the repo comes from this script's path, Python from
# $PYTHON / the active venv / <repo>/.venv, the arch from rocminfo, models from -m. The
# extension tested is whatever that Python imports; set PYTHONPATH=<repo>/build/iso-X to gate an
# isolated build. Logs (default <repo>/build/gate/<commit>) hold env.txt, one log per step and
# summary.txt; the exit code is 0 only when every failure is a known flake that passes alone.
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
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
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
ARCH=$(rocminfo 2>/dev/null | awk '/^  Name:.*gfx/{print $2; exit}')

# ROCm SDK of the venv (as build_rocm10.sh does), else the system's
SDK=$(PATH=$(dirname "$PY"):$PATH rocm-sdk path --root 2>/dev/null) || SDK=
ROCM_ENV=()
[[ -n $SDK && -x $SDK/bin/hipcc ]] && ROCM_ENV=(PATH="$SDK/bin:$(dirname "$PY"):$PATH" ROCM_PATH="$SDK" ROCM_HOME="$SDK")

# Known failures: each must also pass when rerun alone in a fresh process to count as a flake.
# (TESTING.md "Known failures and flakes". The R-013 allocator cases left this list when
# expandable segments went off on ROCm, 2026-10-21: they must pass now.)
KNOWN_FLAKES=(
  'test_mla_dsa.py::test_dsa_selection[[]300[]]'
)
# Not runnable on one ROCm GPU: two-GPU test, upstream stub models, the uncommitted DSv4 HF
# reference module, kernels the port rejects by design (RDNA_NOTES "Test status on RDNA").
IGNORE=" test_routing_gemm_det.py test_gr_mix_tiled.py test_hgemm_f16acc.py test_moe_coop.py
 test_device_copy_.py test_qgemm.py test_quant_fn.py test_ngram_prefetch_.py test_dsv4_cached.py
 test_dsv4_state.py "
IGNORE=" $(echo $IGNORE) "   # one line, so " name " matching works
SCRIPTS="test_reconstruct_had.py test_dsa_kernels.py"
# 20 GB cards run out of memory inside torch.testing.assert_close (not in the kernel) on these;
# a 64-position chunked comparison with the same tolerances passes (TESTING.md item 6).
# test_topk_cuda_matches_torch compares index sets, but its fp16 inputs hold an exact tie at the k-th
# score (seed 6, k = 16), which the kernel may resolve either way: it failed about half the time, alone
# too. test_dflash2_topk_ties_.py runs the same cases accepting either side of a tie (TESTING.md).
DESELECT=(
  # state_dtype0/1 = fp32/fp16 recurrent state (b87823e6 parametrized the test)
  'test_gated_delta_rule.py::test_cuda_recurrent_gated_delta_rule_matches_torch[1-2047-2-8-128-128-True-state_dtype0]'
  'test_gated_delta_rule.py::test_cuda_recurrent_gated_delta_rule_matches_torch[1-2047-2-8-128-128-True-state_dtype1]'
  'test_gated_delta_rule.py::test_cuda_recurrent_gated_delta_rule_matches_torch[1-2049-2-8-128-128-True-state_dtype0]'
  'test_gated_delta_rule.py::test_cuda_recurrent_gated_delta_rule_matches_torch[1-2049-2-8-128-128-True-state_dtype1]'
  'test_dflash2.py::test_topk_cuda_matches_torch'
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

# ---------------------------------------------------------------- environment
{
  echo "date      $(date -Iseconds)"
  echo "commit    $COMMIT ($(git -C "$REPO" rev-parse --abbrev-ref HEAD))"
  echo "python    $PY"
  (cd / && "$PY" - <<'EOF' 2>&1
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
  echo "rocm sdk  ${SDK:-none, system ROCm}"
  echo "node      $(node --version 2>/dev/null || echo none)"
  echo "PYTHONPATH=${PYTHONPATH:-}"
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
      run "$n" 600 "$PY" -m pytest -q -p no:cacheprovider "$t"; rc=$?
    elif [[ $t == */test_tokenizer_real.py && -z ${EXL3_TEST_MODEL_DIRS:-} ]]; then
      note "  $n: optional real checkpoint tests, SKIPPED (EXL3_TEST_MODEL_DIRS unset)"
      continue
    else
      run "$n" 600 "$PY" "$t"; rc=$?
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

# ---------------------------------------------------------------- tier 2
if tier 2; then
  note " -- tier 2: build checks (arch ${ARCH:-default})"
  run hipcc_probe 3600 env "${ROCM_ENV[@]}" PYTHON="$PY" GPU_ARCH="${ARCH:-gfx1100}" rocm_tools/hipcc_probe.sh --all; rc=$?
  (( rc )) && fail=1
  note "$(printf '  %-34s rc=%-3s %s' hipcc_probe "$rc" "$(grep -E '^=== .* passed' "$LOGDIR/hipcc_probe.log")")"
  run gen_det_siblings 600 "$PY" rocm_tools/gen_det_siblings.py --check; rc=$?
  (( rc )) && fail=1
  note "$(printf '  %-34s rc=%-3s %s' gen_det_siblings "$rc" "$(tail -1 "$LOGDIR/gen_det_siblings.log")")"
  # WMMA layout and regression gate: bit-exact against rocm_tools/wmma_gate.golden, which lists
  # the archs its bits were verified on (others report ARCH MISMATCH). Standalone hipcc build.
  WARCH=${ARCH:-gfx1100}
  WBIN=$LOGDIR/wmma/wmma_gate; [[ $WARCH == gfx1151 ]] || WBIN=${WBIN}_$WARCH
  run wmma_gate_build 900 env "${ROCM_ENV[@]}" GPU_ARCH="$WARCH" OUT_DIR="$LOGDIR/wmma" rocm_tools/build_wmma_gate.sh; rc=$?
  if (( rc == 0 )); then
    run wmma_gate 300 env ${SDK:+LD_LIBRARY_PATH="$SDK/lib"} "$WBIN" --golden rocm_tools/wmma_gate.golden; rc=$?
    msg=$(grep -E 'gate cases passed' "$LOGDIR/wmma_gate.log")
  else
    msg="build failed (wmma_gate_build.log)"
  fi
  (( rc )) && fail=1
  note "$(printf '  %-34s rc=%-3s %s' wmma_gate "$rc" "$msg")"
fi

# ---------------------------------------------------------------- tiers 3-4
if tier 3 || tier 4; then
# Upstream tests hardcode cuda:1/cuda:2 and are not edited in the repo: run a scratch copy,
# next to symlinks for the tests that read ../exllamav3 or ../util sources.
# Outside the repo, so pytest does not pick up the repo's own config as rootdir.
TT=$(mktemp -d "${TMPDIR:-/tmp}/exl3-gate.XXXX")
trap 'rm -rf "$TT"' EXIT
# A scratch dir inside a git checkout breaks two things: pytest would take that checkout's
# pyproject.toml as rootdir (hence --rootdir below), and the WebUI grep_search test lists files
# with git ls-files --exclude-standard, which skips an ignored temp dir such as build/
git -C "$TT" rev-parse --is-inside-work-tree >/dev/null 2>&1 \
  && note "  warning: TMPDIR puts $TT inside a git checkout; set TMPDIR outside it (tier 1 grep_search fails there)"
T=$TT/tests
mkdir -p "$T"
cp -r "$REPO/tests/." "$T/"
rm -rf "$T/__pycache__"
ln -s "$REPO/exllamav3" "$TT/exllamav3"
ln -s "$REPO/util" "$TT/util"
sed -i -E 's/"cuda:[1-9]"/"cuda:0"/g' "$T"/*.py
# test_mla.py's FakeSTC (also used by test_mla_dsa.py) predates the loader's arena= keyword and
# get_codebook_marker(); give the scratch copy both rather than lose the MLA coverage.
sed -i -E 's/^(\s+fidx = None)\):$/\1, arena = True):/' "$T/test_mla.py"
grep -q 'def get_codebook_marker' "$T/test_mla.py" || sed -i -E \
  '0,/^(\s+)def get_tensor\(/s//\1def get_codebook_marker(self, key, value):\n\1    return self.get_tensor(key, "cpu", optional=True)\n\n&/' \
  "$T/test_mla.py"
"$PY" -c 'import zstandard' 2>/dev/null || IGNORE+=" test_build_sam.py "

cd "$T"
if tier 3; then
  note " -- tier 3: pytest, one module per process (timeout ${MOD_TIMEOUT}s)"
  for f in test_*.py; do
    if (( ${#ONLY[@]} )); then [[ " ${ONLY[*]} " == *" $f "* ]] || continue; fi
    if [[ $IGNORE == *" $f "* ]]; then note "  SKIP(ignored) $f"; continue; fi
    [[ " $SCRIPTS " == *" $f "* ]] && continue
    n=${f%.py}
    desel=()
    for d in "${DESELECT[@]}"; do [[ $d == $f::* ]] && desel+=(--deselect "$d"); done
    run "$n" "$MOD_TIMEOUT" "$PY" -m pytest -q -rfE -p no:cacheprovider --rootdir "$T" "${desel[@]}" "$f"; rc=$?
    res=$(grep -E '^=*.*( passed| failed| error| skipped| no tests ran)' "$LOGDIR/$n.log" | tail -1 | tr -d '=')
    verdict=ok
    case $rc in
      0|5) ;;
      1)
        mapfile -t failed < <(grep -E '^(FAILED|ERROR) ' "$LOGDIR/$n.log" | sed -E 's/^(FAILED|ERROR) //; s/ - .*//')
        for id in "${failed[@]}"; do
          if is_known "$id"; then
            timeout 600 "$PY" -m pytest -q -p no:cacheprovider --rootdir "$T" "$id" >> "$LOGDIR/$n.rerun.log" 2>&1 \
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
    note "$(printf '  rc=%-3s %-40s %s  [%s]' "$rc" "$f" "$res" "$verdict")"
  done
fi

if tier 4; then
  note " -- tier 4: scripts"
  for f in $SCRIPTS; do
    if (( ${#ONLY[@]} )); then [[ " ${ONLY[*]} " == *" $f "* ]] || continue; fi
    n=script_${f%.py}
    run "$n" "$MOD_TIMEOUT" "$PY" "$f"; rc=$?
    (( rc )) && fail=1
    note "$(printf '  rc=%-3s %-40s %s' "$rc" "$f" "$(grep -E 'ALL PASS|FAIL' "$LOGDIR/$n.log" | tail -1)")"
  done
fi

fi

# ---------------------------------------------------------------- models
cd "$REPO"
for m in "${MODELS[@]}"; do
  n=smoke_$(basename "$m")
  run "$n" 900 "$PY" rocm_tools/gen_smoke.py -m "$m"; rc=$?
  (( rc )) && fail=1
  note "$(printf '  rc=%-3s %-40s (read the text in %s)' "$rc" "$(basename "$m")" "$n.log")"
done

note " -- gate_min $COMMIT: $( (( fail )) && echo FAIL || echo PASS)"
exit $fail
