#!/usr/bin/env python3
import argparse
import json
import os
import pathlib
import re
import subprocess
import time
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
CKPT = pathlib.Path.home() / "models/nemochonk-full"
WORK = ROOT / "full"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--generate", type=int, default=4)
    parser.add_argument("--max-seq", type=int, default=64)
    args = parser.parse_args()
    expected = [CKPT / f"model-{i:05d}-of-00036.safetensors" for i in range(1, 37)]
    missing = [str(path) for path in expected if not path.exists()]
    if missing:
        raise SystemExit(f"checkpoint incomplete: {len(missing)} shards missing; first={missing[0]}")
    WORK.mkdir(exist_ok=True)
    if not (WORK / "full.manifest").exists():  # Keep an installed placement.
        subprocess.run(["python3", str(ROOT / "scripts/build_full_manifest.py"), str(CKPT),
                        "--output", str(WORK / "full.manifest"), "--placement", str(WORK / "placement.json")], check=True)
    tokenizer = Tokenizer.from_file(str(CKPT / "tokenizer.json"))
    tokens = [1] + tokenizer.encode(args.prompt, add_special_tokens=False).ids
    if len(tokens) + args.generate > args.max_seq:
        raise SystemExit("prompt + generation exceeds --max-seq")
    env = dict(os.environ, GENERATE=str(args.generate))
    command = ["flock", "/var/tmp/nemochonk-gpu.lock", str(ROOT / "build/full_model"),
               str(WORK / "full.manifest"), str(CKPT), str(WORK / "blocks.tsv"), str(args.max_seq),
               *map(str, tokens)]
    started = time.monotonic()
    with (WORK / "decode.log").open("w") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        lines = []
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            lines.append(line)
        result = process.wait()
    if result:
        raise SystemExit(result)
    elapsed = time.monotonic() - started
    generated = []
    token_times = []
    pattern = re.compile(r"token (\d+) input=\d+ next=(\d+) elapsed_ms=([0-9.]+)")
    for line in lines:
        match = pattern.search(line)
        if match and int(match.group(1)) >= len(tokens) - 1:
            generated.append(int(match.group(2)))
            if int(match.group(1)) >= len(tokens):  # The first token's time belongs to the prompt.
                token_times.append(float(match.group(3)))
    # The mean: with drafting, two tokens can arrive from one step.
    mean_ms = sum(token_times) / len(token_times) if token_times else None
    report = {"prompt": args.prompt, "prompt_tokens": tokens, "generated_tokens": generated,
              "text": tokenizer.decode(generated, skip_special_tokens=False), "elapsed_s": elapsed,
              "generated_count": len(generated), "blocks": 52, "token_times_ms": token_times,
              "decode_mean_ms": mean_ms, "decode_tok_s": 1000 / mean_ms if mean_ms else None}
    (WORK / "decode.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
