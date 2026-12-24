#!/usr/bin/env python3
import argparse, json, os, pathlib, subprocess, time

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
CKPT = pathlib.Path.home() / "models/nemochonk-full"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", default=str(ROOT / "build/full_model"))
    p.add_argument("--manifest", default=str(ROOT / "full/full.manifest"))
    p.add_argument("--max-seq", type=int, default=512)
    p.add_argument("--text", type=pathlib.Path, default=ROOT / "IMPROVEMENT_PLAN.md",
                   help="prompt text; repeated tokens would route alike and look too fast")
    p.add_argument("--lengths", default="1,2,4,8,16,32")
    p.add_argument("--decode", type=int, default=0)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    lengths = [int(x) for x in args.lengths.split(",") if x]
    tokenizer = Tokenizer.from_file(str(CKPT / "tokenizer.json"))
    text = [1] + tokenizer.encode(args.text.read_text(), add_special_tokens=False).ids
    if max(lengths) > min(len(text), args.max_seq):
        raise SystemExit(f"--lengths exceeds the text ({len(text)} tokens) or --max-seq")
    cmd = ["flock", "/var/tmp/nemochonk-gpu.lock", args.binary,
           args.manifest, str(CKPT), str(ROOT / "full/blocks.tsv"), str(args.max_seq), "--interactive"]
    env = dict(os.environ, NEMO_MAX_SEQ=str(args.max_seq))
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    lines = []
    def read_until(marker):
        started = time.monotonic()
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("native process exited: " + "".join(lines[-20:]))
            lines.append(line)
            if marker in line:
                return time.monotonic() - started, line.strip()
    try:
        load_s, ready = read_until("READY")
        rows = []
        for n in lengths:
            ids = text[:n]
            started = time.monotonic()
            proc.stdin.write("GENERATE 0 " + " ".join(map(str, ids)) + "\n")
            proc.stdin.flush()
            _, done = read_until("DONE")
            elapsed = time.monotonic() - started
            rows.append({"kind": "prefill", "tokens": n, "seconds": elapsed,
                         "ms_per_token": elapsed * 1000 / n, "done": done})
            print(json.dumps(rows[-1]), flush=True)
        for i in range(args.decode):
            started = time.monotonic()
            proc.stdin.write("GENERATE 4 1\n")
            proc.stdin.flush()
            _, done = read_until("DONE")
            rows.append({"kind": "decode", "seconds": time.monotonic() - started, "done": done})
            print(json.dumps(rows[-1]), flush=True)
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=30)
        result = {"binary": args.binary, "load_seconds": load_s, "rows": rows,
                  "log": "".join(lines[-100:])}
        pathlib.Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

if __name__ == "__main__":
    main()
