#!/usr/bin/env python3
"""Log expert routing on real prompts and their answers, one file per group of prompts."""
import argparse
import itertools
import json
import os
import pathlib

from tokenizers import Tokenizer

from quality_gate import CKPT, ROOT, chat_ids, interactive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=pathlib.Path, default=ROOT / "build/full_model")
    parser.add_argument("--manifest", type=pathlib.Path, default=ROOT / "full/full.manifest")
    parser.add_argument("--prompts", type=pathlib.Path, default=ROOT / "scripts/route_prompts.json",
                        help="JSON object: group name -> list of prompts")
    parser.add_argument("--generate", type=int, default=96)
    parser.add_argument("--output", type=pathlib.Path, required=True, help="directory for GROUP.routes and tokens.json")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(CKPT / "tokenizer.json"))
    prompts = json.loads(args.prompts.read_text())
    requests = [(group, chat_ids(tokenizer, text)) for group, texts in prompts.items() for text in texts]
    args.max_seq = max(len(ids) for _, ids in requests) + args.generate + 8
    args.output.mkdir(parents=True, exist_ok=True)
    raw = args.output / "all.routes"
    os.environ["ROUTES_OUT"] = str(raw)
    generated, _ = interactive(args, [(ids, args.generate) for _, ids in requests])

    with raw.open() as source:
        lines = source.readlines()
    layers = len({line.split(maxsplit=1)[0] for line in lines})
    # The first generated token comes from the last prompt token's run.
    ran = [len(ids) + len(tokens) - 1 for (_, ids), tokens in zip(requests, generated)]
    if len(lines) != layers * sum(ran):
        raise SystemExit(f"{len(lines)} route lines for {sum(ran)} tokens and {layers} layers")
    rest = iter(lines)
    # The prompt and answer lengths say which tokens ran in batches and which one by one.
    lengths = {group: [] for group in prompts}
    for (group, ids), tokens in zip(requests, ran):
        with (args.output / f"{group}.routes").open("w" if not lengths[group] else "a") as output:
            output.writelines(itertools.islice(rest, layers * tokens))
        lengths[group].append([len(ids), tokens - len(ids)])
    raw.unlink()
    (args.output / "tokens.json").write_text(json.dumps(lengths) + "\n")
    print(json.dumps({"moe_layers": layers, "tokens": {group: sum(map(sum, rows)) for group, rows in lengths.items()}}))


if __name__ == "__main__":
    main()
