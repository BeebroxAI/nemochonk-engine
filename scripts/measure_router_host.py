#!/usr/bin/env python3
"""Serialize full-model controls for router and host-overhead candidates."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

root = Path(__file__).resolve().parent.parent
out = root / "bench/router-host-baseline"
paths = {
    "baseline": out / "build-async/full_model",
    "router": out / "candidates/router/build/full_model",
    "host": out / "candidates/host/build/full_model",
    "workers": out / "candidates/workers/build/full_model",
}
arms = sys.argv[1:] or ["baseline", "router", "baseline", "router", "host", "host"]
records = []
for index, arm in enumerate(arms):
    log = out / f"control-{index}-{arm}.log"
    env = dict(os.environ, GENERATE="5")
    command = ["flock", "/var/tmp/nemochonk-gpu.lock", str(paths[arm]),
               "full/full.manifest", str(Path.home() / "models/nemochonk-full"),
               "full/blocks.tsv", "64", "1"]
    with log.open("w") as stream:
        subprocess.run(command, cwd=root, env=env, stdout=stream,
                       stderr=subprocess.STDOUT, check=True, timeout=180)
    text = log.read_text()
    rows = [(int(p), int(token), int(next_token), float(ms)) for p, token, next_token, ms in
            re.findall(r"token (\d+) input=(\d+) next=(\d+) elapsed_ms=([0-9.]+)", text)]
    values = [row[3] for row in rows[1:]]
    record = {"arm": arm, "index": index, "log": str(log.relative_to(root)),
              "tokens": [{"position": p, "input": token, "next": nxt, "ms": ms}
                         for p, token, nxt, ms in rows],
              "steady_median_ms": sorted(values)[len(values) // 2],
              "steady_max_ms": max(values), "last_token": rows[-1][2]}
    records.append(record)
    print(json.dumps(record), flush=True)
(out / "controls.json").write_text(json.dumps(records, indent=2) + "\n")
