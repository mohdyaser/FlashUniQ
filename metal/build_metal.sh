#!/usr/bin/env bash
# Patch a local llama.cpp (or Unsloth llama.cpp) source tree and build the FlashUniQ Metal backend.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA_SRC="${1:-$HOME/.unsloth/llama.cpp}"
WORK_SRC="$REPO_ROOT/llama-src"
BUILD_DIR="$REPO_ROOT/llama-build"
PATCH_FILE="$REPO_ROOT/metal/flashuniq_llama_cpp.patch"

if [ ! -d "$LLAMA_SRC/ggml/src/ggml-metal" ]; then
    echo "Error: llama.cpp source not found at $LLAMA_SRC"
    echo "Usage: $0 [/path/to/llama.cpp]"
    exit 1
fi

echo "==> Copying llama.cpp source to $WORK_SRC (original tree untouched)..."
rm -rf "$WORK_SRC"
mkdir -p "$WORK_SRC"
rsync -a --exclude build --exclude .git "$LLAMA_SRC/" "$WORK_SRC/"

echo "==> Applying FlashUniQ Metal + CPU patch..."
patch -p1 -d "$WORK_SRC" -i "$PATCH_FILE"

echo "==> Building libggml-metal & libggml-base for Apple Silicon..."
cmake -S "$WORK_SRC" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_METAL=ON \
    -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build "$BUILD_DIR" --target ggml-metal ggml-base -j"$(sysctl -n hw.ncpu)"

echo ""
echo "Done! Patched libraries built in: $BUILD_DIR/bin"
echo "Run models with: ./scripts/run_mac.sh /path/to/model_flashuniq.gguf"
