#!/usr/bin/env python3
"""Item 2 quality gate: prompt sensitivity, known continuations and oracle logits.

Runs one resident engine process for the text checks, then one process per
logit case. Exit status is non-zero when any check fails.
"""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import time

import numpy as np
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
CKPT = pathlib.Path.home() / "models/nemochonk-full"
VOCAB = 262144

# Greedy continuation must match the pattern. Facts, not style.
FACTS = [
    ("The capital of France is", "Paris"),
    ("The chemical symbol for gold is", "Au"),
    ("def add(a, b):\n    return a +", r"^\s*b\b"),
    ("Monday, Tuesday, Wednesday,", "Thursday"),
]


CITIES = ["Lyon", "Porto", "Gdansk", "Bergen", "Trieste", "Malmo", "Seville", "Tartu", "Ghent", "Izmir", "Cork"]
GOODS = ["copper wire", "olive oil", "ball bearings", "printer paper", "ceramic tiles", "wool blankets", "seed potatoes"]


def recall_prompt(tokenizer, minimum):
    """Records to look up from a context longer than the DSA selection limit."""
    lines, answers, record = [], {}, 0
    while len(tokenizer.encode("\n".join(lines), add_special_tokens=False).ids) < minimum:
        record += 1
        answers[record] = 100 + (record * 7919) % 900
        lines.append(f"Record {record}: the warehouse in {CITIES[record * 5 % 11]} holds {answers[record]} crates of "
                     f"{GOODS[record * 3 % 7]}.")
    wanted = (3, record // 2, record - 4)
    text = ("\n".join(lines) + f"\n\nQuestion: how many crates are listed in records {wanted[0]}, {wanted[1]} and "
            f"{wanted[2]}?\nAnswer: Record {wanted[0]} holds")
    return text, [str(answers[r]) for r in wanted]


def chat_ids(tokenizer, text):
    text = f'[MODEL_SETTINGS]{{"reasoning_effort": "high"}}[/MODEL_SETTINGS][INST]{text}[/INST]'
    return [1] + tokenizer.encode(text, add_special_tokens=False).ids


def engine_command(args, *rest):
    return ["flock", "/var/tmp/nemochonk-gpu.lock", str(args.binary), str(args.manifest), str(CKPT),
            str(ROOT / "full/blocks.tsv"), str(args.max_seq), *map(str, rest)]


def interactive(args, requests):
    """Run requests in one engine process; return their tokens and [sent, first token, ...] times."""
    process = subprocess.Popen(engine_command(args, "--interactive"), stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True, env=dict(os.environ, NEMO_MAX_SEQ=str(args.max_seq)))
    for line in process.stdout:
        if line.strip() == "READY":
            break
    else:
        raise SystemExit(f"engine exited before READY: {process.wait()}")
    results, times = [], []
    for ids, count in requests:
        stamps = [time.monotonic()]
        process.stdin.write(f"GENERATE {count} {' '.join(map(str, ids))}\n")
        process.stdin.flush()
        tokens = []
        for line in process.stdout:
            if line.startswith("TOKEN "):
                stamps.append(time.monotonic())
                tokens.append(int(line.split()[1]))
            elif line.startswith("DONE"):
                break
            elif line.startswith("ERROR"):
                raise SystemExit(line.strip())
        else:
            raise SystemExit(f"engine died: {process.wait()}")
        results.append(tokens)
        times.append(stamps)
    process.stdin.write("QUIT\n")
    process.stdin.flush()
    process.wait()
    return results, times


def logits(args, ids, path):
    path.unlink(missing_ok=True)
    subprocess.run(engine_command(args, *ids), check=True, stdout=subprocess.DEVNULL,
                   env=dict(os.environ, LOGITS_OUT=str(path)))
    return np.fromfile(path, dtype=np.float32).reshape(len(ids), VOCAB)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=pathlib.Path, default=ROOT / "build/full_model")
    parser.add_argument("--manifest", type=pathlib.Path, default=ROOT / "full/full.manifest")
    parser.add_argument("--max-seq", type=int, default=128)
    parser.add_argument("--generate", type=int, default=12)
    parser.add_argument("--oracle", type=pathlib.Path, help="json from reference_full.py; its .f32 logits sit beside it")
    parser.add_argument("--max-logit-error", type=float, default=0.5)
    parser.add_argument("--recall-tokens", type=int, default=0,
                        help="only run the chat prompt and a record lookup over at least this many context tokens")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(CKPT / "tokenizer.json"))
    failures = []
    report = {"binary": str(args.binary), "manifest": str(args.manifest), "facts": []}

    if args.recall_tokens:
        text, answers = recall_prompt(tokenizer, args.recall_tokens)
        requests = [(chat_ids(tokenizer, "What is 17 times 6? Reply with the number."), 160),
                    ([1] + tokenizer.encode(text, add_special_tokens=False).ids, 48)]
        args.max_seq = max(len(ids) + n for ids, n in requests) + 8
        chat, recall = (tokenizer.decode(tokens, skip_special_tokens=False) for tokens in interactive(args, requests)[0])
        found = [answer in recall for answer in answers]
        report = {"binary": str(args.binary), "chat": chat, "chat_ok": "102" in chat,
                  "recall_context_tokens": len(requests[1][0]), "recall_question": text[-140:],
                  "recall": recall, "recall_expected": answers, "recall_found": found}
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return not (report["chat_ok"] and all(found))

    prompts = [[1] + tokenizer.encode(text, add_special_tokens=False).ids for text, _ in FACTS]
    outputs, _ = interactive(args, [(ids, args.generate) for ids in prompts])
    for (text, answer), ids, tokens in zip(FACTS, prompts, outputs):
        continuation = tokenizer.decode(tokens, skip_special_tokens=False)
        ok = re.search(answer, continuation) is not None
        report["facts"].append({"prompt": text, "prompt_tokens": ids, "tokens": tokens,
                                "continuation": continuation, "ok": ok})
        if not ok:
            failures.append(f"{text!r}: no match for {answer!r} in {continuation!r}")

    scratch = args.output.with_suffix(".engine.f32")
    first, second = (logits(args, ids, scratch)[1] for ids in ([1, 2599], [1, 1468]))
    difference = float(np.abs(first - second).max())
    report["prompt_sensitivity_max_abs"] = difference
    if difference == 0:
        failures.append("logits do not depend on the second token")

    if args.oracle:
        sequence = json.loads(args.oracle.read_text())["input_tokens"]
        expected = np.fromfile(args.oracle.with_suffix(".f32"), dtype=np.float32).reshape(len(sequence), VOCAB)
        actual = logits(args, sequence, scratch)
        errors = np.abs(actual - expected).max(axis=1)
        report["oracle"] = [{"position": i, "input": token, "engine": int(actual[i].argmax()),
                             "oracle": int(expected[i].argmax()), "max_abs_error": float(errors[i]),
                             "oracle_margin": float(np.diff(np.partition(expected[i], -2)[-2:])[0])}
                            for i, token in enumerate(sequence)]
        for row in report["oracle"]:
            if row["max_abs_error"] > args.max_logit_error:
                failures.append(f"position {row['position']}: logit error {row['max_abs_error']:.3f}")
            # A token flip is only a rounding tie when the oracle margin is inside the measured error.
            if row["engine"] != row["oracle"] and row["oracle_margin"] > 2 * row["max_abs_error"]:
                failures.append(f"position {row['position']}: token {row['engine']} != {row['oracle']}")
    scratch.unlink(missing_ok=True)
    report["failures"] = failures
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
