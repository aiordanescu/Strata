#!/usr/bin/env bash
# Build strata-q4-lite (the standalone host of the Qwen4-35B-A3B .strata packs) for AMD Strix Halo (Radeon 8060S, gfx1151)
# on Linux, from this tree, against a TheRock ROCm SDK install for gfx1151 (no system ROCm).
#
#   ROCM_SDK=/path/to/therock/install tools/qwen4-titus/build_q4lite_gfx1151.sh [OUT_DIR]     (default build-q4lite-gfx1151)
#
# Pins (what this branch was built and measured with on strix, 2026-12-07):
#   base:  Niko1221/Strata main 209be8e612f987e3f1ccb76f74e2dd16368106eb (v0.2.28 + 65 commits) + this branch
#          (the 2026-12-08 rebase onto 3c18849d16, v0.2.29, has been built for gfx1030 only so far)
#          (2026-12-06: v0.2.27 117c554a8, tag qwen4-titus-loop-pre-rebase)
#   ROCm:  TheRock 7.14.1 for gfx1151 (the SDK root holds include/, lib/, lib/llvm/bin/clang++; the same install the
#          strata-looped / talus-strix images on strix use)
#   host:  Fedora 44 (strix), built in ubuntu:24.04 (build-essential, cmake, ninja) with the SDK mounted read-only
# Env: ROCM_SDK (required), ARCHS (default gfx1151), JOBS (default nproc).  The binary's RUNPATH points at $ROCM_SDK/lib.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-build-q4lite-gfx1151}
ARCHS=${ARCHS:-gfx1151}
SDK=${ROCM_SDK:?set ROCM_SDK to the TheRock SDK root}
JOBS=${JOBS:-$(nproc)}
[ -x "$SDK/lib/llvm/bin/clang++" ] || { echo "no ROCm clang in $SDK/lib/llvm/bin"; exit 1; }
BC=$SDK/amdgcn/bitcode; [ -d "$BC" ] || BC=$SDK/lib/llvm/amdgcn/bitcode
export HIP_PLATFORM=amd HIP_COMPILER=clang HIP_RUNTIME=rocclr ROCM_PATH=$SDK HIP_PATH=$SDK
cmake -G Ninja -S engine/src/q4lite -B "$OUT" -DCMAKE_BUILD_TYPE=Release -DQ4LITE_HIP=ON "-DQ4LITE_HIP_ARCH=$ARCHS" -DQ4LITE_VENDORED_ZSTD=ON \
  -DCMAKE_CXX_FLAGS=-DSTRATA_GGUF_MAIN_DISABLED=1 \
  "-DCMAKE_HIP_COMPILER=$SDK/lib/llvm/bin/clang++" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$SDK" \
  "-DCMAKE_PREFIX_PATH=$SDK;$SDK/lib/rocm_sysdeps;$SDK/lib/llvm" \
  "-DCMAKE_HIP_FLAGS=--rocm-path=$SDK --rocm-device-lib-path=$BC" \
  "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,$SDK/lib:$SDK/lib/rocm_sysdeps/lib -Wl,--enable-new-dtags"
nice -n 10 cmake --build "$OUT" --target strata-q4-lite -j "$JOBS"
LD_LIBRARY_PATH=$SDK/lib:$SDK/lib/rocm_sysdeps/lib:$SDK/lib/llvm/lib "$OUT/strata-q4-lite" --version | head -n 1 || true
echo "built $OUT/strata-q4-lite (TheRock ROCm in $SDK, $ARCHS)"
