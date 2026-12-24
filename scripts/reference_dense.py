#!/usr/bin/env python3
import argparse
import json
import pathlib
import sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from reference_block import H, Weights, bf16


def activation(x):
    return bf16(np.maximum(bf16(16 * np.tanh(x / 16)), 0) ** 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shard")
    parser.add_argument("--fixtures", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--compare", type=pathlib.Path)
    parser.add_argument("--layer", default="1")
    args = parser.parse_args()
    args.fixtures.mkdir(parents=True, exist_ok=True)
    input_path = args.fixtures / "dense-input.bin"
    if not args.compare:
        rng = np.random.default_rng(713)
        x = bf16(rng.normal(0, 0.5, H).astype(np.float32))
        x.tofile(input_path)
        weights = Weights(args.shard)
        prefix = f"layers.{args.layer}.ffn.ffn."
        hidden = weights.linear(prefix + "w1", x)
        result = weights.linear(prefix + "w2", activation(hidden))
        result.astype(np.float32).tofile(args.output)
        print("dense FFN oracle complete")
        return
    rng = np.random.default_rng(713)
    x = bf16(rng.normal(0, 0.5, H).astype(np.float32))
    weights = Weights(args.shard)
    prefix = f"layers.{args.layer}.ffn.ffn."
    expected = weights.linear(prefix + "w2", activation(weights.linear(prefix + "w1", x)))
    actual = np.fromfile(args.compare, dtype=np.float32)
    difference = np.abs(actual - expected)
    scaled = difference / (2e-3 + 3e-2 * np.abs(expected))
    report = {"pass": bool(np.all(scaled <= 1)), "max_abs": float(difference.max()),
              "rms": float(np.sqrt(np.mean(difference ** 2))), "max_scaled": float(scaled.max())}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    raise SystemExit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
