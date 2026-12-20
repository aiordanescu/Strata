#!/bin/bash
# Loop4-HC bridge parity (strata-q4-lite): build tools/loop4hc/parity_test.cu with engine/src/q4lite/q4_loop.cu twice - as is
# (must pass) and with -DLOOP4HC_BREAK_FOR_TEST (a deliberately wrong depth attention; must FAIL) - and run both on the cases
# make_parity_case.py wrote.   run_parity.sh CASE_DIR      (ROCM_SDK: a ROCm SDK root, e.g. TheRock's install; ARCH: gfx1151)
set -euo pipefail
CASES=$(cd "$1" && pwd)
cd "$(dirname "$0")/../.."
SDK=${ROCM_SDK:?set ROCM_SDK to the ROCm SDK root}; ARCH=${ARCH:-gfx1151}
BC=$SDK/amdgcn/bitcode; [ -d "$BC" ] || BC=$SDK/lib/llvm/amdgcn/bitcode
CXX=$SDK/lib/llvm/bin/clang++; HC=engine/include/strata/hip_compat
OUT=${OUT:-build-loop4hc-parity}; mkdir -p $OUT
build() {
  local o=$1; shift
  $CXX -x hip --offload-arch=$ARCH --rocm-path=$SDK --rocm-device-lib-path=$BC -isystem $SDK/include -O2 -std=c++17 -w \
    -DSTRATA_USE_HIP=1 -include $HC/cuda_runtime.h -I$HC -Iengine/include -Iengine/src/q4lite "$@" \
    tools/loop4hc/parity_test.cu engine/src/q4lite/q4_loop.cu -L$SDK/lib -Wl,-rpath,$SDK/lib -lamdhip64 -o $o
}
build $OUT/parity_test
build $OUT/parity_test_broken -DLOOP4HC_BREAK_FOR_TEST
export LD_LIBRARY_PATH=$SDK/lib:$SDK/lib/rocm_sysdeps/lib:$SDK/lib/llvm/lib:${LD_LIBRARY_PATH:-}
echo "== the engine's kernels"
set +e; $OUT/parity_test "$CASES"; good=$?
echo "== a deliberately broken depth attention (must fail)"
$OUT/parity_test_broken "$CASES" > $OUT/broken.log 2>&1; bad=$?; set -e
tail -2 $OUT/broken.log
if [ $good -eq 0 ] && [ $bad -eq 1 ]; then echo "PARITY_OK: the kernels match the reference, the broken build is caught"; exit 0; fi
echo "PARITY_FAILED (good rc $good, broken rc $bad)"; exit 1
