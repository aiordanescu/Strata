#!/usr/bin/env bash
# Compile-only NVIDIA check of strata-q4-lite (no GPU needed): the same engine sources as the HIP build, CUDA 12.9, sm_86 + sm_89 + sm_120.
#
#   tools/qwen4-titus/check_q4lite_cuda.sh [OUT_DIR]       (default OUT_DIR: build-q4lite-cuda)
#
# Toolchain: a CUDA toolkit on PATH (nvcc 12.9, host g++ <= 14), or CUDA_ENV=<prefix> of a conda env made with
#   micromamba create -p <prefix> -c conda-forge cuda-nvcc=12.9 cuda-cudart-dev=12.9 cuda-cccl=12.9 libcublas-dev=12.9 cuda-version=12.9 gxx_linux-64=13 cmake ninja
# (what was used on 2026-12-04: a CachyOS box whose system gcc 16 is too new for nvcc 12.9).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-build-q4lite-cuda}
ARCHS=${CUDA_ARCHS:-86;89;120}
if [ -n "${CUDA_ENV:-}" ]; then
  export PATH=$CUDA_ENV/bin:$PATH CUDA_HOME=$CUDA_ENV CUDAToolkit_ROOT=$CUDA_ENV
  HOSTCXX=$(ls "$CUDA_ENV"/bin/x86_64-conda-linux-gnu-g++ 2>/dev/null || command -v g++)
  HOSTCC=$(ls "$CUDA_ENV"/bin/x86_64-conda-linux-gnu-gcc 2>/dev/null || command -v gcc)
  EXTRA=(-DCMAKE_C_COMPILER="$HOSTCC" -DCMAKE_CXX_COMPILER="$HOSTCXX" -DCMAKE_CUDA_HOST_COMPILER="$HOSTCXX"
         "-DCMAKE_CUDA_FLAGS=-I$CUDA_ENV/targets/x86_64-linux/include" "-DCMAKE_LIBRARY_PATH=$CUDA_ENV/lib;$CUDA_ENV/targets/x86_64-linux/lib")
else
  EXTRA=()
fi
nvcc --version | tail -n 2
cmake -G Ninja -S engine/src/q4lite -B "$OUT" -DCMAKE_BUILD_TYPE=Release "-DQ4LITE_CUDA_ARCH=$ARCHS" -DQ4LITE_VENDORED_ZSTD=ON \
  -DCMAKE_CXX_FLAGS=-DSTRATA_GGUF_MAIN_DISABLED=1 "${EXTRA[@]}"
nice -n 10 cmake --build "$OUT" --target strata-q4-lite -j "${JOBS:-$(nproc)}"
echo "CUDA compile OK: $OUT/strata-q4-lite ($(file -b "$OUT/strata-q4-lite" | cut -c1-60))"
