#!/usr/bin/env bash
set -euo pipefail

BIN="/home/weiss/AI/oxide-flash/target/release/oxide-flash"
PRESET="${1:-qwen4-35b}"
shift || true

HAS_PORT=0
for arg in "$@"; do
  if [[ "$arg" == "--port" || "$arg" == --port=* ]]; then
    HAS_PORT=1
    break
  fi
done
PORT_ARGS=()
if [[ "$HAS_PORT" == "0" ]]; then
  PORT_ARGS=(--port "${OXIDE_PORT:-8080}")
fi

case "$PRESET" in
  qwen4|qwen4-35b|35b)
    echo "Starting oxide-flash preset: qwen4-35b (128K ctx, q4_0 KV, auto VRAM)"
    exec env GGML_CUDA_NO_PINNED=1 \
      systemd-run --user --scope -p MemoryMax=2200M -p MemorySwapMax=0 \
      "$BIN" serve \
      /mnt/data/models/Qwen4-35B-A3B-Uncensored/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf \
      --oxf /mnt/data/models/Qwen4-35B-A3B-Uncensored/qwen4-35b-all.oxf \
      --lora /mnt/data/models/Qwen4-35B-A3B-Uncensored/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
      --prewarm-profile /mnt/data/models/Qwen4-35B-A3B-Uncensored/qwen4-35b.prof \
      --vram-cache-mb auto \
      --cache-mb 256 \
      --beta-rel 0.60 \
      --drop-miss-weight 0.14 \
      --threads 8 \
      --n-ctx 131072 \
      --kv-type q4_0 \
      "${PORT_ARGS[@]}" \
      "$@"
    ;;
  tenet|tenet-16b|16b)
    echo "Starting oxide-flash preset: tenet-16b (256K native ctx, q4_0 KV, auto VRAM)"
    exec systemd-run --user --scope -p MemoryMax=2200M -p MemorySwapMax=0 \
      "$BIN" serve \
      /mnt/data/models/Tenet-Qwen3.6-16B-A3B/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-IQ3_M.gguf \
      --oxf /mnt/data/models/Tenet-Qwen3.6-16B-A3B/tenet-all.oxf \
      --prewarm-profile /home/weiss/AI/oxide-flash/tenet-real.prof \
      --vram-cache-mb auto \
      --cache-mb 256 \
      --beta-rel 0.60 \
      --drop-miss-weight 0.16 \
      --threads 8 \
      --n-ctx 262144 \
      --kv-type q4_0 \
      "${PORT_ARGS[@]}" \
      "$@"
    ;;
  -h|--help|help)
    cat <<'EOF'
Usage: ./serve.sh [preset] [extra oxide-flash serve flags...]

Presets:
  qwen4-35b (default)  Qwen4-35B-A3B-Uncensored @ 128K ctx (131072), q4_0 KV, auto VRAM
  tenet-16b            Tenet-Qwen3.6-16B-A3B    @ 256K native ctx (262144), q4_0 KV, auto VRAM

Examples:
  ./serve.sh qwen4-35b
  ./serve.sh tenet-16b --port 8081
EOF
    ;;
  *)
    echo "Unknown preset: $PRESET (use qwen4-35b or tenet-16b)" >&2
    exit 1
    ;;
esac
