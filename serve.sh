#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BIN="${OXIDE_BIN:-$SCRIPT_DIR/target/release/oxide-flash}"

# If a local preset wrapper exists and the first argument is not an existing
# file path (for example "qwen4-35b"), delegate to it.
if [[ -f "$SCRIPT_DIR/serve.local.sh" ]]; then
  if [[ $# -eq 0 || ! -f "$1" ]]; then
    exec "$SCRIPT_DIR/serve.local.sh" "$@"
  fi
fi

usage() {
  cat <<'EOF'
Usage:
  ./serve.sh <model.gguf> [--oxf <model.oxf>] [extra oxide-flash serve flags...]

Runs `oxide-flash serve` with portable defaults:
  --vram-cache-mb auto --cache-mb 256 --kv-type q4_0 --port ${OXIDE_PORT:-8080}

Defaults are only added when the corresponding flag is not already present.
Set OXIDE_BIN to override the binary path and OXIDE_PORT to change the default port.

Examples:
  ./serve.sh model.gguf
  ./serve.sh model.gguf --oxf model-all.oxf --n-ctx 32768
  OXIDE_PORT=8081 ./serve.sh model.gguf --oxf model-all.oxf --threads 8
EOF
}

if [[ $# -eq 0 ]]; then
  usage >&2
  exit 1
fi

case "$1" in
  -h|--help)
    usage
    exit 0
    ;;
  -*)
    echo "serve.sh: expected <model.gguf> as the first argument" >&2
    usage >&2
    exit 1
    ;;
esac

has_flag() {
  local flag="$1"
  shift
  local arg
  for arg in "$@"; do
    if [[ "$arg" == "$flag" || "$arg" == "$flag"=* ]]; then
      return 0
    fi
  done
  return 1
}

EXTRA_ARGS=()
if ! has_flag --vram-cache-mb "$@"; then
  EXTRA_ARGS+=(--vram-cache-mb auto)
fi
if ! has_flag --cache-mb "$@"; then
  EXTRA_ARGS+=(--cache-mb 256)
fi
if ! has_flag --kv-type "$@"; then
  EXTRA_ARGS+=(--kv-type q4_0)
fi
if ! has_flag --port "$@"; then
  EXTRA_ARGS+=(--port "${OXIDE_PORT:-8080}")
fi

exec "$BIN" serve "$@" "${EXTRA_ARGS[@]}"
