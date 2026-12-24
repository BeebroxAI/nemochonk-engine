#!/usr/bin/env python3
"""Build only the EXL3 correctness and interleaved A/B harnesses."""
import os
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent.parent
(root / "build").mkdir(exist_ok=True)
arch = os.environ.get("EXL3_ARCH", "gfx1151")
hipcc = os.environ.get("HIPCC", "hipcc")
common = [hipcc, "-O2", "-std=c++20", "-ffp-contract=off", "-fno-fast-math",
          "-D__HIP_PLATFORM_AMD__", f"--offload-arch={arch}", "-I" + str(root / "src")]
for output, sources in [
    ("exl3_decode_test", ["tests/exl3_decode_test.cpp", "src/exl3.hip"]),
    ("exl3_ab_bench", ["tests/exl3_ab_bench.cpp", "src/exl3.hip", "tests/exl3_baseline.hip"]),
]:
    command = common + [str(root / source) for source in sources] + ["-o", str(root / "build" / output)]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=root)
