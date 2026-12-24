#!/usr/bin/env python3
"""Run the locked host-native topology probe and validate its JSON output."""

import json
from pathlib import Path
import platform
import subprocess

root = Path(__file__).resolve().parent.parent
subprocess.run(["python3", str(root / "scripts/build_native.py")], check=True, cwd=root)
output = root / "bench/topology.json"
subprocess.run(["flock", "/var/tmp/nemochonk-gpu.lock", str(root / "build/topology"), str(output)], check=True)
result = json.loads(output.read_text())
result["environment"] = {"kernel": platform.release(), "rocm_sdk": "10.1.0"}
output.write_text(json.dumps(result, indent=2) + "\n")
assert len(result["devices"]) == 3
assert len(result["peers"]) == 6
assert len(result["streaming_read"]) == 3
assert len(result["notifications"]) == 6
print(json.dumps({
    "devices": [{"id": device["id"], "gcn": device["gcn"]} for device in result["devices"]],
    "streaming_read": result["streaming_read"],
    "peers": result["peers"],
    "notifications": result["notifications"],
}, indent=2))
