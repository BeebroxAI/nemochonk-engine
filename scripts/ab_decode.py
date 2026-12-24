#!/usr/bin/env python3
"""Time decode and prefill on the held-out chat prompts for several builds or placements.

Each --run is NAME=BINARY,MANIFEST. Put the control before and after every candidate.
"""
import argparse
import hashlib
import json
import pathlib
import statistics
import types

from tokenizers import Tokenizer

from quality_gate import CKPT, ROOT, chat_ids, interactive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--generate", type=int, default=48)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(CKPT / "tokenizer.json"))
    prompts = json.loads((ROOT / "scripts/route_prompts.json").read_text())["heldout"]
    requests = [(chat_ids(tokenizer, text), args.generate) for text in prompts]
    max_seq = max(len(ids) for ids, _ in requests) + args.generate + 8
    report = []
    for run in args.run:
        name, paths = run.split("=", 1)
        binary, manifest = map(pathlib.Path, paths.split(","))
        generated, times = interactive(types.SimpleNamespace(binary=binary, manifest=manifest, max_seq=max_seq),
                                       [([1, 2599], 4)] + requests)
        generated, times = generated[1:], times[1:]  # The first request only warms the kernels up.
        gaps = sorted(1000 * (b - a) for stamps in times for a, b in zip(stamps[1:], stamps[2:]))
        prefill = [1000 * (stamps[1] - stamps[0]) / len(ids) for stamps, (ids, _) in zip(times, requests)]
        row = {"name": name, "binary": str(binary), "manifest": str(manifest),
               "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (binary, manifest)},
               # With drafting, tokens arrive in bursts: compare the mean.
               "decode_samples": len(gaps), "decode_mean_ms": statistics.mean(gaps), "decode_median_ms": statistics.median(gaps),
               "decode_p95_ms": gaps[int(0.95 * len(gaps))], "decode_max_ms": gaps[-1],
               "decode_per_prompt_ms": [1000 * (s[-1] - s[1]) / (len(s) - 2) for s in times],
               # [monotonic seconds at the end, ms] of every gap above 100 ms, to match against system logs.
               "stalls": [[b, 1000 * (b - a)] for s in times for a, b in zip(s[1:], s[2:]) if b - a > 0.1],
               "prefill_ms_per_token": statistics.median(prefill), "tokens": generated}
        first = report[0]["tokens"] if report else generated
        row["prompts_matching_first_run"] = sum(a == b for a, b in zip(first, generated))
        report.append(row)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k not in ("tokens", "sha256")}), flush=True)


if __name__ == "__main__":
    main()
