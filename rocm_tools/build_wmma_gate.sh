#!/usr/bin/env bash
# Build rocm_tools/wmma_gate.hip (bit-exact WMMA layout gate for rocm/rdna_wmma.cuh).
#
#   rocm_tools/build_wmma_gate.sh                   # gfx1151 -> $OUT_DIR/wmma_gate
#   GPU_ARCH=gfx1100 rocm_tools/build_wmma_gate.sh  # -> $OUT_DIR/wmma_gate_gfx1100
#   <out>/wmma_gate [--golden PATH]                 # math check + bitwise vs golden
#   <out>/wmma_gate --record                        # (re)write rocm_tools/wmma_gate.golden
#   rocm_tools/build_wmma_gate.sh --design-check    # host-only g++ build + run:
#                                                   # validates the test's exactness
#                                                   # guarantees, touches no GPU
#
# Standalone like wmma_check.hip: compiles against rocm/compat.h and rocm/include
# (no torch, no -fgpu-rdc). hipcc is taken from $ROCM_PATH/bin when ROCM_PATH is set,
# else from PATH or /opt/rocm/bin/hipcc (override with HIPCC=).
# For the pip SDK, scrub the login-shell ROCm first, e.g.:
#
#   env -u ROCM_HOME -u HIP_PATH -u LD_LIBRARY_PATH \
#       PATH=$(echo "$PATH" | tr : '\n' | grep -v /opt/rocm | paste -sd:) \
#       ROCM_PATH=$SDK rocm_tools/build_wmma_gate.sh
#
# The gfx12 targets compile (f32 kernels build the header's __builtin_trap()
# path, the other variants are #if-excluded) but the binary refuses to run on
# a non-gfx11 device and reports FAIL.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=$HERE/wmma_gate.hip
OUT_DIR=${OUT_DIR:-${TMPDIR:-/tmp}/wmma_gate}
mkdir -p "$OUT_DIR"

if [[ "${1:-}" == "--design-check" ]]; then
  CXX=${CXX:-g++}
  "$CXX" -std=c++17 -O1 -Wall -Wextra -x c++ -DWMMA_GATE_DESIGN_CHECK "$SRC" \
         -o "$OUT_DIR/wmma_gate_design"
  exec "$OUT_DIR/wmma_gate_design"
fi

GPU_ARCH=${GPU_ARCH:-gfx1151}
if [[ -z "${HIPCC:-}" ]]; then
  if [[ -n "${ROCM_PATH:-}" ]]; then
    HIPCC=$ROCM_PATH/bin/hipcc
  elif command -v hipcc >/dev/null 2>&1; then
    HIPCC=$(command -v hipcc)
  elif [[ -x /opt/rocm/bin/hipcc ]]; then
    HIPCC=/opt/rocm/bin/hipcc
  else
    HIPCC=hipcc
  fi
fi
EXT_DIR=$(cd "$HERE/../exllamav3/exllamav3_ext" && pwd)
ROCM_DIR=$EXT_DIR/rocm
OUT=$OUT_DIR/wmma_gate
[[ "$GPU_ARCH" == gfx1151 ]] || OUT=${OUT}_$GPU_ARCH

"$HIPCC" --offload-arch="$GPU_ARCH" -std=c++17 -O3 -Wall \
  -Wno-unused-command-line-argument \
  -DUSE_ROCM=1 \
  -include "$ROCM_DIR/compat.h" \
  -I"$ROCM_DIR/include" \
  -I"$EXT_DIR" \
  "$SRC" -o "$OUT"
echo "built $OUT ($GPU_ARCH, $("$HIPCC" --version 2>/dev/null | grep -m1 -i 'clang version' || echo hipcc))"
