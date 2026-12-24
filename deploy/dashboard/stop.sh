#!/usr/bin/env bash
# Cancel the active request, free the GPUs and stop the service.
set -euo pipefail
systemctl --user stop nemochonk-native.service
echo "NemoChonk native offloaded"
