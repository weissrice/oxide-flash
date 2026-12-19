#!/usr/bin/env bash
#
# Clone, patch and build the pinned ik_llama.cpp checkout used by oxide-flash.
#
# Usage:
#   ./scripts/setup-ik-llama.sh
#   IK_LLAMA_ROOT=/path/to/ik_llama.cpp ./scripts/setup-ik-llama.sh
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IK_REPO_URL="https://github.com/ikawrakow/ik_llama.cpp.git"
IK_COMMIT="3fb19c50e710f386fbdb60655015375c509ac39b"
IK_LLAMA_ROOT="${IK_LLAMA_ROOT:-${REPO_ROOT}/third_party/ik_llama.cpp}"
PATCH_FILE="${REPO_ROOT}/patches/ik_llama.patch"
JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

log() {
    printf '[setup-ik-llama] %s\n' "$*"
}

die() {
    printf '[setup-ik-llama] ERROR: %s\n' "$*" >&2
    exit 1
}

command -v git >/dev/null 2>&1 || die "git is required"
command -v cmake >/dev/null 2>&1 || die "cmake is required"
[[ -f "${PATCH_FILE}" ]] || die "patch not found: ${PATCH_FILE}"

# --- Clone / update the pinned checkout -------------------------------------
if [[ ! -d "${IK_LLAMA_ROOT}/.git" ]]; then
    log "Cloning ik_llama.cpp into ${IK_LLAMA_ROOT}"
    mkdir -p "$(dirname "${IK_LLAMA_ROOT}")"
    git clone "${IK_REPO_URL}" "${IK_LLAMA_ROOT}"
else
    log "Using existing checkout at ${IK_LLAMA_ROOT}"
fi

cd "${IK_LLAMA_ROOT}"

log "Checking out pinned commit ${IK_COMMIT}"
if ! git checkout --detach "${IK_COMMIT}" >/dev/null 2>&1; then
    log "Commit not present locally; fetching it"
    git fetch origin "${IK_COMMIT}"
    git checkout --detach "${IK_COMMIT}"
fi

# --- Apply the oxide-flash patch -------------------------------------------
if git apply --reverse --check "${PATCH_FILE}" >/dev/null 2>&1; then
    log "Patch already applied; skipping"
else
    log "Applying ${PATCH_FILE}"
    git apply "${PATCH_FILE}"
fi

# --- Detect CUDA ------------------------------------------------------------
NVCC=""
if [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
    NVCC="${CUDA_HOME}/bin/nvcc"
elif [[ -n "${CUDA_PATH:-}" && -x "${CUDA_PATH}/bin/nvcc" ]]; then
    NVCC="${CUDA_PATH}/bin/nvcc"
elif command -v nvcc >/dev/null 2>&1; then
    NVCC="$(command -v nvcc)"
elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
    NVCC="/usr/local/cuda/bin/nvcc"
elif [[ -x /opt/cuda/bin/nvcc ]]; then
    NVCC="/opt/cuda/bin/nvcc"
fi

CMAKE_ARGS=(
    -B build
    -DBUILD_SHARED_LIBS=ON
    -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_BUILD_EXAMPLES=OFF
    -DCMAKE_BUILD_TYPE=Release
)

if [[ "${OXIDE_PORTABLE:-0}" == "1" && "$(uname -m)" == "x86_64" ]]; then
    log "Portable x86_64 mode: disabling GGML_NATIVE (enabling AVX2+FMA+F16C)"
    CMAKE_ARGS+=(-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON)
fi

if [[ "$(uname -s)" == "Darwin" ]]; then
    log "macOS detected: using Apple Silicon Metal (GGML_METAL=ON, GGML_CUDA=OFF)"
    CMAKE_ARGS+=(-DGGML_METAL=ON -DGGML_CUDA=OFF)
elif [[ -n "${NVCC}" ]]; then
    log "CUDA compiler: ${NVCC}"
    CMAKE_ARGS+=(-DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER="${NVCC}")
    if [[ -n "${CMAKE_CUDA_ARCHITECTURES:-}" ]]; then
        log "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}"
        CMAKE_ARGS+=(-DCMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES}")
    fi
else
    log "WARNING: nvcc not found; building ik_llama.cpp without CUDA (GGML_CUDA=OFF)"
    CMAKE_ARGS+=(-DGGML_CUDA=OFF)
fi

# --- Configure and build ----------------------------------------------------
log "Configuring with cmake"
cmake "${CMAKE_ARGS[@]}"

log "Building (jobs: ${JOBS})"
cmake --build build -j"${JOBS}"

log "Done. ik_llama.cpp is built at ${IK_LLAMA_ROOT}"
log "Next steps:"
log "  cargo build --release"
