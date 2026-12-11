#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"
mkdir -p "$BUILD_DIR"

# Auto-resolve NixOS ROCm 7.2.x store paths (excluding .drv files)
find_store_dir() {
    for p in /nix/store/*-$1; do
        if [[ -d "$p" ]]; then
            echo "$p"
            return 0
        fi
    done
    return 1
}

if [[ -n "${ROCM_CLR:-}" && -n "${ROCM_ROCBLAS:-}" && -n "${ROCM_TOOLCHAIN:-}" ]]; then
    CLR="$ROCM_CLR"
    ROCBLAS="$ROCM_ROCBLAS"
    ROCR="${ROCM_ROCR:-}"
    COMGR="${ROCM_COMGR:-}"
    DEVLIBS="${ROCM_DEVLIBS:-}"
    ROCM_TC="$ROCM_TOOLCHAIN"
else
    HIPBLAS="$(find_store_dir 'hipblas-7.2.*')"
    REQ="$(nix-store -q --requisites "$HIPBLAS")"
    CLR="$(printf '%s\n' "$REQ" | grep -E '/nix/store/[^/]+-clr-7\.2\.[0-9]+$' | head -n1)"
    ROCBLAS="$(printf '%s\n' "$REQ" | grep -E '/nix/store/[^/]+-rocblas-7\.2\.[0-9]+$' | head -n1)"
    ROCR="$(printf '%s\n' "$REQ" | grep -E '/nix/store/[^/]+-rocm-runtime-7\.2\.[0-9]+$' | head -n1)"
    COMGR="$(printf '%s\n' "$REQ" | grep -E '/nix/store/[^/]+-rocm-comgr-[0-9]' | head -n1)"
    DEVLIBS="$(printf '%s\n' "$REQ" | grep -E '/nix/store/[^/]+-rocm-device-libs-[0-9]' | head -n1)"
    ROCM_TC="$(find_store_dir 'rocm-toolchain')"
fi

echo "[build] ROCm CLR     : $CLR"
echo "[build] rocBLAS      : $ROCBLAS"
echo "[build] Toolchain    : $ROCM_TC"

HIP_FLAGS=(-x hip -O3 -march=native --offload-arch=gfx1201
           --rocm-path="$CLR" --rocm-device-lib-path="$DEVLIBS/amdgcn/bitcode"
           -I"$CLR/include" -I"$ROCBLAS/include")
CXX_FLAGS=(-O3 -std=c++17 -march=native -Wno-unused-result
           -I"$CLR/include" -I"$ROCBLAS/include" -D__HIP_PLATFORM_AMD__)

echo "[build] Compiling in parallel..."
"$ROCM_TC/bin/clang++" "${HIP_FLAGS[@]}" -c "$SCRIPT_DIR/src/hip_kernels.hip" -o "$BUILD_DIR/hip_kernels.o" &
P1=$!
g++ "${CXX_FLAGS[@]}" -c "$SCRIPT_DIR/src/gguf.cpp"        -o "$BUILD_DIR/gguf.o" &
P2=$!
g++ "${CXX_FLAGS[@]}" -c "$SCRIPT_DIR/src/cpu_kernels.cpp" -o "$BUILD_DIR/cpu_kernels.o" &
P3=$!
g++ "${CXX_FLAGS[@]}" -c "$SCRIPT_DIR/src/tokenizer.cpp"   -o "$BUILD_DIR/tokenizer.o" &
P4=$!
g++ "${CXX_FLAGS[@]}" -c "$SCRIPT_DIR/src/sampler.cpp"     -o "$BUILD_DIR/sampler.o" &
P5=$!
g++ "${CXX_FLAGS[@]}" -c "$SCRIPT_DIR/src/model.cpp"       -o "$BUILD_DIR/model.o" &
P6=$!
g++ "${CXX_FLAGS[@]}" -c "$SCRIPT_DIR/src/generator.cpp"   -o "$BUILD_DIR/generator.o" &
P7=$!
g++ "${CXX_FLAGS[@]}" -c "$SCRIPT_DIR/src/server.cpp"      -o "$BUILD_DIR/server.o" &
P8=$!
g++ "${CXX_FLAGS[@]}" -c "$SCRIPT_DIR/src/main.cpp"        -o "$BUILD_DIR/main.o" &
P9=$!
wait $P1 $P2 $P3 $P4 $P5 $P6 $P7 $P8 $P9

echo "[build] Linking $BUILD_DIR/redqwen..."
"$ROCM_TC/bin/clang++" -O3 --hip-link --offload-arch=gfx1201 --rocm-path="$CLR" \
    "$BUILD_DIR/main.o" \
    "$BUILD_DIR/server.o" \
    "$BUILD_DIR/generator.o" \
    "$BUILD_DIR/model.o" \
    "$BUILD_DIR/hip_kernels.o" \
    "$BUILD_DIR/cpu_kernels.o" \
    "$BUILD_DIR/tokenizer.o" \
    "$BUILD_DIR/sampler.o" \
    "$BUILD_DIR/gguf.o" \
    -L"$CLR/lib" -L"$ROCBLAS/lib" -lamdhip64 -lrocblas -lpthread \
    -Wl,-rpath,"$CLR/lib:$ROCBLAS/lib:$ROCR/lib:$COMGR/lib" \
    -o "$BUILD_DIR/redqwen"

echo "[build] Done -> $BUILD_DIR/redqwen"
