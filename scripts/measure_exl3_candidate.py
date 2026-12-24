#!/usr/bin/env python3
"""Build, correctness-test and real-weight A/B the current EXL3 candidate."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("label")
args = parser.parse_args()
if not re.fullmatch(r"[A-Za-z0-9._-]+", args.label):
    raise SystemExit("label must contain only letters, digits, dot, underscore or dash")
root = Path(__file__).resolve().parent.parent
out = root / "bench" / "exl3-opt"
variants = out / "variants"
variants.mkdir(parents=True, exist_ok=True)
source = root / "src" / "exl3.hip"
sha = hashlib.sha256(source.read_bytes()).hexdigest()
shutil.copyfile(source, variants / f"{args.label}-{sha[:12]}.hip")

def run(command, log):
    with log.open("w") as stream:
        subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT, check=True)

run(["python3", "scripts/build_native.py"], out / f"{args.label}-build.log")
run(["flock", "/var/tmp/nemochonk-gpu.lock", "build/exl3_decode_test"], out / f"{args.label}-correctness.log")
raw = out / f"{args.label}-real.jsonl"
run(["flock", "/var/tmp/nemochonk-gpu.lock", "build/exl3_real_ab", "full/full.manifest",
     str(Path.home() / "models/nemochonk-full"), str(raw)], out / f"{args.label}-real.log")
rows = [json.loads(line) for line in raw.read_text().splitlines() if line.strip()]
if len(rows) != 12:
    raise SystemExit(f"expected 12 real-weight rows, got {len(rows)}")
record = {
    "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "candidate": args.label,
    "sha256": sha,
    "correctness_log": f"bench/exl3-opt/{args.label}-correctness.log",
    "raw": f"bench/exl3-opt/{args.label}-real.jsonl",
    "pass": all(row["pass"] for row in rows),
    "results": rows,
}
with (out / "experiments.jsonl").open("a") as stream:
    stream.write(json.dumps(record, separators=(",", ":")) + "\n")
shutil.copyfile(root / "build" / "full_model", out / f"full_model-{args.label}-{sha[:12]}")
for row in rows:
    print(f"{row['name']:22s} base={row['baseline_ms']:.4f} ms candidate={row['candidate_ms']:.4f} ms "
          f"speedup={row['speedup']:.3f}x GB/s={row['candidate_GBps']:.2f} pass={row['pass']}")
if not record["pass"]:
    raise SystemExit("candidate failed output comparison; not eligible for promotion")
