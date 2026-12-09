#!/usr/bin/env bash
# Build strata-q4-lite (the standalone host of the Qwen4-35B-A3B .strata packs) for one RX 6000 card (gfx1030) on Linux,
# from this tree, against AMD's TheRock ROCm wheels -- the same ROCm the official v0.2.27 `rx6000` engine package bundles.
# No sudo, no system ROCm; leaves the official install alone.
#
#   tools/qwen4-titus/build_q4lite_gfx1030.sh [OUT_DIR]          (default OUT_DIR: build-q4lite-gfx1030)
#
# Pins (what this fork's qwen4-titus-loop branch was built and measured with; first 2026-12-04, last 2026-12-08):
#   base:  Niko1221/Strata main 3c18849d16 (v0.2.29 + the Control 0.1.78 Intel merge) + this branch, every engine commit built
#          (2026-12-04: v0.2.27 117c554a849ee34b46be7055de552d32fb1aa2b1)
#   ROCm:  rocm[libraries,devel]==7.13.0a20260515 from https://rocm.nightlies.amd.com/v2/gfx103X-all/
#          (terminal/setup.py ROCM_FAMILY_PINS["gfx103X-all"]; the 7.14 nightlies time out on gfx103x, #1103)
#   host:  CachyOS, kernel 7.3, Python 3.12 venv by uv, cmake 4.5, ninja 1.13, gcc 15
# Env: ROCM_VENV (default ~/.cache/strata-rocm-gfx103x), ARCHS (default gfx1030), JOBS (default nproc).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-build-q4lite-gfx1030}
ARCHS=${ARCHS:-gfx1030}
ROCM_VER=7.13.0a20260515
ROCM_INDEX=https://rocm.nightlies.amd.com/v2/gfx103X-all/
VENV=${ROCM_VENV:-$HOME/.cache/strata-rocm-gfx103x}
JOBS=${JOBS:-$(nproc)}

if [ ! -x "$VENV/bin/rocm-sdk" ]; then
  echo "== installing ROCm $ROCM_VER (TheRock gfx103X-all wheels, ~10 GB) into $VENV"
  if command -v uv >/dev/null; then
    uv venv -p 3.12 "$VENV"
    uv pip install --python "$VENV/bin/python" --index-url "$ROCM_INDEX" "rocm[libraries,devel]==$ROCM_VER"
  else
    python3 -m venv "$VENV"
    "$VENV/bin/python" -m pip install --index-url "$ROCM_INDEX" "rocm[libraries,devel]==$ROCM_VER"
  fi
fi
"$VENV/bin/rocm-sdk" init >/dev/null   # expands the devel wheel (compiler, headers) into _rocm_sdk_devel once
SP=$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
HP=$("$VENV/bin/rocm-sdk" path --root)
CORE=$SP/_rocm_sdk_core
LIBW=$SP/_rocm_sdk_libraries_gfx103X_all
[ -x "$HP/llvm/bin/clang++" ] || { echo "no ROCm clang in $HP"; exit 1; }
export HIP_PLATFORM=amd HIP_COMPILER=clang HIP_RUNTIME=rocclr ROCM_PATH=$HP HIP_PATH=$HP

# the same configure as tools/packaging/build_hip_linux.sh (SHAPE=q4_lite), with the libraries found through RUNPATH
cmake -G Ninja -S engine/src/q4lite -B "$OUT" -DCMAKE_BUILD_TYPE=Release -DQ4LITE_HIP=ON "-DQ4LITE_HIP_ARCH=$ARCHS" -DQ4LITE_VENDORED_ZSTD=ON \
  -DCMAKE_CXX_FLAGS=-DSTRATA_GGUF_MAIN_DISABLED=1 \
  "-DCMAKE_HIP_COMPILER=$HP/llvm/bin/clang++" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$HP" "-DCMAKE_PREFIX_PATH=$HP;$LIBW" \
  "-DCMAKE_HIP_FLAGS=--rocm-path=$HP --rocm-device-lib-path=$HP/lib/llvm/amdgcn/bitcode" \
  "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,$LIBW/lib:$HP/lib:$CORE/lib -Wl,--enable-new-dtags"
nice -n 10 cmake --build "$OUT" --target strata-q4-lite -j "$JOBS"
"$OUT/strata-q4-lite" --version | head -n 1
echo "built $OUT/strata-q4-lite (ROCm $ROCM_VER from $VENV)"
