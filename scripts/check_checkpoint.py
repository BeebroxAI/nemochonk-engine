#!/usr/bin/env python3
"""check_checkpoint.py [--fetch] [FOLDER]: compares the model files with scripts/checkpoint.sha256.

FOLDER is NEMO_MODEL_DIR or ~/models/nemochonk-full by default. --fetch first downloads missing files,
176 GB for all of them.
"""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

SUMS = Path(__file__).with_name("checkpoint.sha256")
HUB = "https://huggingface.co"
# Our copy of Mia-AiLab's 3.0-bit quantization, whose own page no longer opens.
MODEL = "BeebroxAI/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw/resolve/4aee332615d99c2a1d2f7ff393616cdee89bbfee"
# The drafter's experts in the format the engine runs.
HEAD = "jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold/resolve/a7e493922a446aff79e747df55be4edbe2600685"


def fetch(folder, name):
    source = HEAD if name == "head-mtp.safetensors" else MODEL
    part = folder / (name + ".part")
    subprocess.run(["curl", "-fL", "--retry", "5", "--retry-all-errors", "--continue-at", "-",
                    "--output", str(part), f"{HUB}/{source}/{name}"], check=True)
    part.rename(folder / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("folder", type=Path, nargs="?",
                        default=Path(os.environ.get("NEMO_MODEL_DIR", str(Path.home() / "models/nemochonk-full"))))
    args = parser.parse_args()
    failed = 0
    for line in SUMS.read_text().splitlines():
        expected, name = line.split()
        path = args.folder / name
        if args.fetch and not path.exists():
            args.folder.mkdir(parents=True, exist_ok=True)
            fetch(args.folder, name)
        if not path.exists():
            result = "missing; --fetch downloads it"
        else:
            with open(path, "rb") as file:
                result = "ok" if hashlib.file_digest(file, "sha256").hexdigest() == expected else "DIFFERENT"
        failed += result != "ok"
        print(f"{name}: {result}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
