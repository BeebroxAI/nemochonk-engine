#!/usr/bin/env python3
"""Run and verify the native block in a separate ROCm container."""

import json
import os
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent.parent
models = Path.home() / "models"
routes = json.loads((root / "tests/fixtures/block_routes.json").read_text())
command = [
    "flock", "/var/tmp/nemochonk-gpu.lock", str(root / "build/native_block"),
    str(models / "nemochonk-block/layer5.manifest"), str(models / "nemochonk-block/layer5.safetensors"),
    str(root / "tests/fixtures/block_input.bin"), str(root / "bench/native-output.bin"),
    str(root / "bench/native-result.json"), "3", str(routes["halo_expert"]),
]
print("+", " ".join(command), flush=True)
with (root / "bench/native-run.log").open("w") as log:
    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
compare = [
    str(Path.home() / ".venvs/inkling-halo/bin/python"),
    str(root / "scripts/reference_block.py"), str(models / "nemochonk-block/layer5.safetensors"),
    "--fixtures", str(root / "tests/fixtures"), "--compare", str(root / "bench/native-output.bin"),
    "--output", str(root / "bench/native-compare.json"),
]
print("+", " ".join(compare), flush=True)
compare_environment = dict(os.environ, OPENBLAS_NUM_THREADS="1")
with (root / "bench/native-compare.log").open("w") as log:
    subprocess.run(compare, check=True, stdout=log, stderr=subprocess.STDOUT, env=compare_environment)
print((root / "bench/native-result.json").read_text(), end="")
print((root / "bench/native-compare.json").read_text(), end="")
