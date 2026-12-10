#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
  echo "Missing .venv. Run ./setup.sh first." >&2
  exit 1
fi

args=(
  --device "${DEVICE:-NPU}"
  --host "${HOST:-127.0.0.1}"
  --port "${PORT:-8765}"
  --idle-unload-sec "${IDLE_UNLOAD_SEC:-300}"
)
if [[ "${PRELOAD:-0}" == "1" ]]; then
  args+=(--preload)
fi

exec .venv/bin/python server.py "${args[@]}"
