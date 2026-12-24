#!/usr/bin/env python3
import json
import pathlib
import sys
import numpy as np

expected_path, actual_path, output_path = map(pathlib.Path, sys.argv[1:4])
expected = np.fromfile(expected_path, dtype=np.float32, count=3 * 5632)
actual = np.fromfile(actual_path, dtype=np.float32)
if actual.size != expected.size:
    raise SystemExit(f"size mismatch {actual.size} != {expected.size}")
difference = np.abs(actual - expected)
scaled = difference / (2e-3 + 3e-2 * np.abs(expected))
report = {"pass": bool(np.all(scaled <= 1)), "max_abs": float(difference.max()),
          "rms": float(np.sqrt(np.mean(difference ** 2))), "max_scaled": float(scaled.max())}
output_path.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
raise SystemExit(0 if report["pass"] else 1)
