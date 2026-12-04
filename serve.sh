#!/usr/bin/env bash
# Launch both the C++/CUDA engine (`qwengb10`) and Rust OpenAI HTTP front-end (`qwenfront`).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${QWEN_DATA_DIR:-$ROOT/data}"
CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/qwengb10"
CKPT="${QWEN_CKPT:-$DATA_DIR/Qwen4-35B-A3B}"
WEIGHTS="${QWEN_WEIGHTS:-$DATA_DIR/weights/qwen4.q4w}"
PLE="${QWEN_PLE:-$CACHE_DIR/ple_ngram.bin}"
SOCK="${QWEN_SOCKET:-/tmp/qwengb10.sock}"
LISTEN="${QWEN_LISTEN:-0.0.0.0:8000}"
MAX_SEQ="${QWEN_MAX_SEQ:-65536}"
MTP="${QWEN_MTP:-2}"
PLE_CACHE_MB="${QWEN_PLE_CACHE_MB:-512}"

cleanup() {
  trap - EXIT INT TERM
  [[ -n "${FRONT_PID:-}" ]] && kill "$FRONT_PID" 2>/dev/null || true
  [[ -n "${ENG_PID:-}" ]] && kill "$ENG_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

EXTRA_ARGS=()
[[ "${QWEN_NO_CRC:-0}" == "1" ]] && EXTRA_ARGS+=(--no-crc)
[[ "${QWEN_PLE_RAM:-0}" == "1" ]] && EXTRA_ARGS+=(--ple-ram)
[[ -n "${QWEN_MODEL_NAME:-}" ]] && EXTRA_ARGS+=(--model-name "$QWEN_MODEL_NAME")

"$ROOT/engine/build/server/qwengb10" serve \
  --weights "$WEIGHTS" \
  --ple "$PLE" \
  --socket "$SOCK" \
  --max-seq "$MAX_SEQ" \
  --ple-cache-mb "$PLE_CACHE_MB" \
  --mtp "$MTP" \
  "${EXTRA_ARGS[@]}" &
ENG_PID=$!

"$ROOT/frontend/target/release/qwenfront" serve \
  --ckpt "$CKPT" \
  --socket "$SOCK" \
  --listen "$LISTEN" &
FRONT_PID=$!

wait -n "$ENG_PID" "$FRONT_PID"
