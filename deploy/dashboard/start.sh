#!/usr/bin/env bash
# Start the service and wait until the model answers.
set -euo pipefail
UNIT=nemochonk-native.service
systemctl --user start "$UNIT"
for _ in $(seq 1 900); do
  if curl -fsS --max-time 2 http://127.0.0.1:8735/v1/models >/dev/null 2>&1; then
    echo "READY: nemochonk-native on :8735"
    exit 0
  fi
  systemctl --user is-active --quiet "$UNIT" || break
  sleep 1
done
echo "NemoChonk native is not ready; last log lines:"
journalctl --user -u "$UNIT" -n 30 --no-pager
exit 1
