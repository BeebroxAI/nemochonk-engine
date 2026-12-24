#!/usr/bin/env bash
set -euo pipefail
PORT="${NEMO_PORT:-8735}"
if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/v1/models"; then
  exit 0
fi
curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" || true
