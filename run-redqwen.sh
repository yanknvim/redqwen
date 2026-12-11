#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$SCRIPT_DIR/build/redqwen"

if [[ ! -x "$BIN" ]]; then
    echo "[run-redqwen] Binary not found, building first..." >&2
    "$SCRIPT_DIR/build.sh"
fi

MODEL="${MODEL:-/home/yank/gguf/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
MTP="${MTP:-auto}"
CTX="${CTX:-131072}"
KV_CACHE="${KV_CACHE:-q8_0}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
SPEC="${SPEC:-mtp}"
THREADS="${THREADS:-8}"
DRAFT_MAX="${DRAFT_MAX:-3}"
SPEC_MIN_P="${SPEC_MIN_P:-0.5}"
ALIAS="${ALIAS:-qwen4-35b-a3b}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
REASONING_BUDGET="${REASONING_BUDGET:-2048}"
REASONING_BUDGET_MESSAGE="${REASONING_BUDGET_MESSAGE:-}"
HOT_EXPERTS="${HOT_EXPERTS:-}"

# Enable hipBLASLt for 4.5x faster FP16 prefill GEMMs (redqwen only invokes rocBLAS for B > 8!)
export ROCBLAS_USE_HIPBLASLT="${ROCBLAS_USE_HIPBLASLT:-1}"

ARGS=(
    --model "$MODEL"
    --ctx "$CTX"
    --kv-cache "$KV_CACHE"
    --threads "$THREADS"
    --host "$HOST"
    --port "$PORT"
    --alias "$ALIAS"
    --reasoning-effort "$REASONING_EFFORT"
    --reasoning-budget "$REASONING_BUDGET"
)

if [[ -n "$REASONING_BUDGET_MESSAGE" ]]; then
    ARGS+=(--reasoning-budget-message "$REASONING_BUDGET_MESSAGE")
fi

if [[ "$SPEC" == "mtp" ]]; then
    if [[ "$MTP" != "auto" && -n "$MTP" ]]; then
        ARGS+=(--mtp "$MTP")
    fi
    ARGS+=(--draft-max "$DRAFT_MAX" --spec-min-p "$SPEC_MIN_P")
else
    ARGS+=(--no-mtp)
fi

if [[ -n "${CPU_SHARE:-}" ]]; then
    ARGS+=(--cpu-share "$CPU_SHARE")
fi

if [[ -n "$HOT_EXPERTS" ]]; then
    ARGS+=(--hot-experts "$HOT_EXPERTS")
fi

exec "$BIN" "${ARGS[@]}" "$@"
