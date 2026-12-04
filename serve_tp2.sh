#!/usr/bin/env bash
# Launch Twin-GB10 (TP = 2) Qwen4-35B-A3B / Qwen4-35B-A3B-FP8 over ConnectX-7 RoCE v2:
# - Starts Rank 1 `qwengb10 worker` on $QWEN_PEER_HOST via SSH
# - Starts Rank 0 `qwengb10 serve` + Rust OpenAI HTTP server `qwenfront` locally
#
# All network addresses, RDMA device names, and paths are configured via environment variables.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${QWEN_DATA_DIR:-$ROOT/data}"
CKPT="${QWEN_CKPT:-$DATA_DIR/Qwen4-35B-A3B}"
WEIGHTS_R0="${QWEN_WEIGHTS:-$DATA_DIR/tp2/bf16_r0.q4w}"
PLE_R0="${QWEN_PLE:-$DATA_DIR/tp2/ple_bf16_r0.bin}"

PEER_HOST="${QWEN_PEER_HOST:?Set QWEN_PEER_HOST to Rank 1 SSH host/IP}"
PEER_BIN="${QWEN_PEER_BIN:-~/qwengb10_tp2/bin/qwengb10}"
WEIGHTS_R1="${QWEN_PEER_WEIGHTS:-~/qwengb10_tp2/weights/bf16_r1.q4w}"
PLE_R1="${QWEN_PEER_PLE:-~/qwengb10_tp2/weights/ple_bf16_r1.bin}"

LOCAL_DEV0="${QWEN_TP_DEV0:?Set QWEN_TP_DEV0 (Rank 0 domain-0 RDMA device)}"
LOCAL_DEV1="${QWEN_TP_DEV1:-}"
PEER_DEV0="${QWEN_PEER_DEV0:-$LOCAL_DEV0}"
PEER_DEV1="${QWEN_PEER_DEV1:-$LOCAL_DEV1}"

LOCAL_IP0="${QWEN_TP_LOCAL_IP0:?Set QWEN_TP_LOCAL_IP0}"
LOCAL_IP1="${QWEN_TP_LOCAL_IP1:-}"
PEER_IP0="${QWEN_TP_PEER_IP0:?Set QWEN_TP_PEER_IP0}"
PEER_IP1="${QWEN_TP_PEER_IP1:-}"
GID_INDEX="${QWEN_TP_GID_INDEX:-3}"
TP_PORT="${QWEN_TP_PORT:-18640}"

SOCK="${QWEN_SOCKET:-/tmp/qwengb10.sock}"
LISTEN="${QWEN_LISTEN:-0.0.0.0:8000}"
MAX_SEQ="${QWEN_MAX_SEQ:-65536}"
MTP="${QWEN_MTP:-2}"
PLE_CACHE_MB="${QWEN_PLE_CACHE_MB:-512}"

cleanup() {
  trap - EXIT INT TERM
  [[ -n "${FRONT_PID:-}" ]] && kill "$FRONT_PID" 2>/dev/null || true
  [[ -n "${ENG_PID:-}" ]] && kill "$ENG_PID" 2>/dev/null || true
  [[ -n "${WORKER_SSH_PID:-}" ]] && kill "$WORKER_SSH_PID" 2>/dev/null || true
  ssh -o BatchMode=yes "$PEER_HOST" "pkill -x qwengb10 || true" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

COMMON_FLAGS=(--max-seq "$MAX_SEQ" --ple-cache-mb "$PLE_CACHE_MB" --tp-gid-index "$GID_INDEX" --tp-port "$TP_PORT")
[[ "${QWEN_NO_CRC:-0}" == "1" ]] && COMMON_FLAGS+=(--no-crc)
[[ "${QWEN_PLE_RAM:-1}" == "1" ]] && COMMON_FLAGS+=(--ple-ram)

R0_TP=(--tp-dev0 "$LOCAL_DEV0" --tp-local-ip0 "$LOCAL_IP0" --tp-peer-ip0 "$PEER_IP0")
[[ -n "$LOCAL_DEV1" ]] && R0_TP+=(--tp-dev1 "$LOCAL_DEV1" --tp-local-ip1 "$LOCAL_IP1" --tp-peer-ip1 "$PEER_IP1")

R1_TP="--tp-dev0 $PEER_DEV0 --tp-local-ip0 $PEER_IP0 --tp-peer-ip0 $LOCAL_IP0"
[[ -n "$PEER_DEV1" ]] && R1_TP="$R1_TP --tp-dev1 $PEER_DEV1 --tp-local-ip1 $PEER_IP1 --tp-peer-ip1 $LOCAL_IP1"

ssh -o BatchMode=yes "$PEER_HOST" \
  "LD_LIBRARY_PATH=/usr/local/cuda/targets/sbsa-linux/lib:\${LD_LIBRARY_PATH:-} $PEER_BIN worker --weights $WEIGHTS_R1 --ple $PLE_R1 ${COMMON_FLAGS[*]} $R1_TP" &
WORKER_SSH_PID=$!

EXTRA_R0=()
[[ -n "${QWEN_MODEL_NAME:-}" ]] && EXTRA_R0+=(--model-name "$QWEN_MODEL_NAME")

"$ROOT/engine/build/server/qwengb10" serve \
  --weights "$WEIGHTS_R0" \
  --ple "$PLE_R0" \
  --socket "$SOCK" \
  --mtp "$MTP" \
  "${COMMON_FLAGS[@]}" \
  "${R0_TP[@]}" \
  "${EXTRA_R0[@]}" &
ENG_PID=$!

"$ROOT/frontend/target/release/qwenfront" serve \
  --ckpt "$CKPT" \
  --socket "$SOCK" \
  --listen "$LISTEN" &
FRONT_PID=$!

wait -n "$ENG_PID" "$FRONT_PID" "$WORKER_SSH_PID"
