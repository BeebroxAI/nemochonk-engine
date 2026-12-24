#!/usr/bin/env python3
"""Fetch one complete Mistral Large 5 layer into a standalone safetensors file."""

import argparse
import json
import os
from pathlib import Path
import struct
import urllib.request

REPO = "BeebroxAI/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw"
BASE = f"https://huggingface.co/{REPO}/resolve/main/"


def fetch(url, start=None, end=None):
    headers = {"User-Agent": "nemochonk-engine/0.1"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    request = urllib.request.Request(url, headers=headers)
    response = urllib.request.urlopen(request, timeout=120)
    if start is not None and response.status != 206:
        response.close()
        raise RuntimeError(f"range request was not honored: {response.status} {url}")
    return response


def download_json(url):
    with fetch(url) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("layer", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=Path)
    args = parser.parse_args()
    index_path = args.index or args.output.parent / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
    else:
        index = download_json(BASE + "model.safetensors.index.json")
        index_path.write_text(json.dumps(index))
    prefix = f"layers.{args.layer}."
    selected = {name: shard for name, shard in index["weight_map"].items() if name.startswith(prefix)}
    if not selected:
        raise SystemExit(f"no tensors for {prefix}")
    shards = set(selected.values())
    if len(shards) != 1:
        raise SystemExit(f"layer spans shards; selective run packing is required: {sorted(shards)}")
    shard = shards.pop()
    with fetch(BASE + shard, 0, 7) as response:
        header_size = struct.unpack("<Q", response.read())[0]
    with fetch(BASE + shard, 8, 7 + header_size) as response:
        source_header = json.load(response)
    entries = []
    for name in selected:
        value = source_header[name]
        start, end = value["data_offsets"]
        entries.append({"name": name, "dtype": value["dtype"], "shape": value["shape"], "start": start, "end": end})
    entries.sort(key=lambda item: item["start"])
    runs = []
    for item in entries:
        if runs and item["start"] == runs[-1]["end"]:
            runs[-1]["items"].append(item)
            runs[-1]["end"] = item["end"]
        else:
            runs.append({"start": item["start"], "end": item["end"], "items": [item]})
    header = {}
    output_offset = 0
    for run in runs:
        for item in run["items"]:
            size = item["end"] - item["start"]
            header[item["name"]] = {
                "dtype": item["dtype"],
                "shape": item["shape"],
                "data_offsets": [output_offset, output_offset + size],
            }
            output_offset += size
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * ((-len(encoded)) % 8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".part")
    data_base = 8 + header_size
    try:
        with temporary.open("wb") as output:
            output.write(struct.pack("<Q", len(encoded)))
            output.write(encoded)
            for number, run in enumerate(runs, 1):
                start, end = data_base + run["start"], data_base + run["end"] - 1
                print(f"run {number}/{len(runs)} bytes {start}-{end}", flush=True)
                with fetch(BASE + shard, start, end) as response:
                    while True:
                        chunk = response.read(16 << 20)
                        if not chunk:
                            break
                        output.write(chunk)
        if temporary.stat().st_size != 8 + len(encoded) + output_offset:
            raise RuntimeError("short output")
        os.replace(temporary, args.output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    manifest = {
        "source": REPO,
        "source_shard": shard,
        "layer": args.layer,
        "file": args.output.name,
        "tensors": len(header),
        "data_bytes": output_offset,
        "runs": len(runs),
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
