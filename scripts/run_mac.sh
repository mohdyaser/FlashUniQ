#!/usr/bin/env bash
# Launch a FlashUniQ GGUF model on Apple Silicon with llama-server.
# Usage:
#   ./scripts/run_mac.sh model.gguf [extra llama-server flags...]
#   MIPS=1 ./scripts/run_mac.sh model.gguf   # optional experimental 2-stage MIPS LM head (greedy single-stream only)
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <flashuniq_model.gguf> [extra llama-server flags...]"
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA_DIR="${LLAMA_CPP_DIR:-$HOME/.unsloth/llama.cpp}"
SERVER_BIN="${LLAMA_SERVER_BIN:-$LLAMA_DIR/llama-server}"
if [ ! -x "$SERVER_BIN" ] && [ -x "$LLAMA_DIR/build/bin/llama-server" ]; then
    SERVER_BIN="$LLAMA_DIR/build/bin/llama-server"
fi

MODEL_PATH="$1"
shift

export DYLD_LIBRARY_PATH="$REPO_ROOT/llama-build/bin:$LLAMA_DIR/build/bin${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export VQLUT_KERNEL="${VQLUT_KERNEL:-2}"
export MIPS_LM_HEAD="${MIPS:-0}"

exec "$SERVER_BIN" \
    -m "$MODEL_PATH" \
    -ngl 999 \
    -fa on \
    -c "${CTX_SIZE:-8192}" \
    --port "${PORT:-8080}" \
    "$@"
