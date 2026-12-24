#!/usr/bin/env python3
"""Independent six-token FP8 sparse-MQA + lightning-indexer oracle."""
import argparse
import json
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from reference_block import H, Weights, bf16

Q = 8192
KV = 256
INDEX_Q = 1024
TOKENS = 6
TOPK = 2048


def wide_read(streams, logits):
    mixed = np.zeros(H, dtype=np.float32)
    for index in range(3):
        factor = bf16(1.0 / (1.0 + np.exp(-logits[index])))
        mixed += factor * streams[index]
    return bf16(mixed)


def rms_norm(x, weight):
    return bf16(x * np.float32(1 / np.sqrt(float(np.mean(x * x)) + 1e-5)) * weight)


def layer_norm(x, weight, bias):
    mean = np.float32(np.mean(x, dtype=np.float64))
    centered = x - mean
    variance = np.float32(np.mean(centered.astype(np.float64) ** 2))
    return bf16(centered * np.float32(1 / np.sqrt(variance + 1e-6)) * weight + bias)


def upward_scale(x):
    amax = max(float(np.max(np.abs(x))), 1e-10)
    return np.float32(2.0 ** np.ceil(np.log2(amax / 448.0)))


def fp8_quantize(x):
    scales = np.array([upward_scale(x[i:i + 128]) for i in range(0, len(x), 128)], dtype=np.float32)
    dequantized = np.empty_like(x)
    for group, scale in enumerate(scales):
        dequantized[group * 128:(group + 1) * 128] = fp8(x[group * 128:(group + 1) * 128] / scale) * scale
    return dequantized, scales


def fp8(x):
    x = np.asarray(x, dtype=np.float32)
    out = np.zeros_like(x)
    for i, value in enumerate(x):
        if value == 0:
            continue
        sign = -1.0 if value < 0 else 1.0
        a = abs(float(value))
        exponent = np.floor(np.log2(a))
        step = 0.001953125 if exponent < -6 else 2.0 ** (exponent - 3)
        out[i] = sign * min(np.rint(a / step) * step, 448.0)
    return out


def bf16_matvec(weight, x):
    return bf16(np.sum(weight.astype(np.float64) * x.astype(np.float64), axis=1).astype(np.float32))


def oracle(path, input_path):
    weights = Weights(path)
    p = "layers.5."
    read_logit = weights.tensor(p + "attention_connection.reader.read_logit")
    norm = weights.tensor(p + "attention_norm.weight")
    qkv = lambda x: np.concatenate((weights.linear(p + "attention.wq", x),
                                    weights.linear(p + "attention.wk", x),
                                    weights.linear(p + "attention.wv", x)))
    wo = lambda x: weights.linear(p + "attention.wo", x)
    iq = lambda x: weights.linear(p + "attention.indexer.wq_b", x)
    wk = weights.tensor(p + "attention.indexer.wk.weight")
    weights_projection = weights.tensor(p + "attention.indexer.weights_proj.weight")
    qnw = weights.tensor(p + "attention.indexer.q_input_norm.weight")
    qnb = weights.tensor(p + "attention.indexer.q_input_norm.bias")
    knw = weights.tensor(p + "attention.indexer.k_norm.weight")
    knb = weights.tensor(p + "attention.indexer.k_norm.bias")
    streams = np.fromfile(input_path, dtype=np.float32).reshape(TOKENS, 3, H)
    keys, values, index_keys = [], [], []
    records = []
    for token in range(TOKENS):
        shortcut = wide_read(streams[token], read_logit)
        normed = rms_norm(shortcut, norm)
        projected = qkv(normed)
        query, key, value = projected[:Q], projected[Q:Q + KV], projected[Q + KV:]
        key_deq, key_scales = fp8_quantize(key)
        value_deq, value_scales = fp8_quantize(value)
        keys.append((key_deq, key_scales))
        values.append((value_deq, value_scales))
        q_norm = layer_norm(normed, qnw, qnb)
        index_query = iq(q_norm).reshape(8, 128)
        key_weights = np.concatenate((bf16_matvec(wk, normed), bf16_matvec(weights_projection, normed)))
        index_key = layer_norm(key_weights[:128], knw, knb)
        index_deq, index_scale = fp8_quantize(index_key)
        index_keys.append((index_deq, index_scale[0]))
        scores = []
        for previous in range(token + 1):
            head_scores = []
            for head in range(8):
                q_deq, q_scale = fp8_quantize(index_query[head])
                dot = np.sum((q_deq / q_scale[0]).astype(np.float64) *
                             (index_keys[previous][0] / index_keys[previous][1]).astype(np.float64))
                head_scores.append(max(dot, 0.0) * q_scale[0] * index_keys[previous][1] * key_weights[128 + head])
            scores.append(np.float32(sum(head_scores) * 0.03125))
        order = sorted(range(token + 1), key=lambda i: -scores[i])
        order += [-1] * (TOPK - len(order))
        attention = np.empty((32, 256), dtype=np.float32)
        for head in range(32):
            logits = []
            for previous in range(token + 1):
                dot = np.sum(query[head * 256:(head + 1) * 256].astype(np.float64) * keys[previous][0].astype(np.float64))
                logits.append(dot / 16.0)
            maximum = max(logits)
            probabilities = np.exp(np.array(logits, dtype=np.float64) - maximum)
            probabilities /= probabilities.sum()
            combined = sum(probabilities[i] * values[i][0] for i in range(token + 1))
            attention[head] = bf16(combined.astype(np.float32))
        mixer = wo(attention.reshape(-1))
        records.append((projected, np.array(order, dtype=np.int32), attention.reshape(-1), mixer,
                        np.array(scores, dtype=np.float32)))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("layer")
    parser.add_argument("--fixtures", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--compare", type=pathlib.Path)
    args = parser.parse_args()
    args.fixtures.mkdir(parents=True, exist_ok=True)
    token = np.arange(TOKENS, dtype=np.float32)[:, None, None]
    stream = np.arange(3, dtype=np.float32)[None, :, None]
    i = np.arange(H, dtype=np.float32)[None, None, :]
    inputs = np.sin(0.013 * (i + 1) * (stream + 1) + token * 0.17) * (0.3 + 0.1 * stream)
    inputs = bf16(inputs.astype(np.float32))
    input_path = args.fixtures / "dsa-input.bin"
    inputs.tofile(input_path)
    records = oracle(args.layer, input_path)
    if args.compare:
        data = args.compare.read_bytes()
        cursor = 0
        max_scaled = 0.0
        report = {"pass": True, "tokens": []}
        for index, expected in enumerate(records):
            sizes = (Q + KV + KV) * 4 + TOPK * 4 + Q * 4 + H * 4 + (index + 1) * 4
            chunk = data[cursor:cursor + sizes]
            cursor += sizes
            qkv = np.frombuffer(chunk[:8704 * 4], dtype=np.float32)
            start = 8704 * 4
            selected = np.frombuffer(chunk[start:start + TOPK * 4], dtype=np.int32)
            start += TOPK * 4
            attention = np.frombuffer(chunk[start:start + Q * 4], dtype=np.float32)
            start += Q * 4
            mixer = np.frombuffer(chunk[start:start + H * 4], dtype=np.float32)
            start += H * 4
            scores = np.frombuffer(chunk[start:], dtype=np.float32)
            exact_topk = np.array_equal(selected[:index + 1], expected[1][:index + 1])
            row = {"token": index, "topk_exact": bool(exact_topk)}
            for name, actual, reference in (("qkv", qkv, expected[0]), ("attention", attention, expected[2]),
                                             ("mixer", mixer, expected[3]), ("index_scores", scores, expected[4])):
                difference = np.abs(actual - reference)
                tolerance = 2e-3 + 3e-2 * np.abs(reference)
                scaled = float(np.max(difference / tolerance))
                row[name] = {"max_abs": float(np.max(difference)), "max_scaled": scaled}
                max_scaled = max(max_scaled, scaled)
            row["pass"] = bool(exact_topk and max(row[key]["max_scaled"] for key in ("qkv", "attention", "mixer", "index_scores")) <= 1)
            report["tokens"].append(row)
            report["pass"] &= row["pass"]
        report["pass"] = bool(report["pass"] and cursor == len(data))
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
        raise SystemExit(0 if report["pass"] else 1)
    with args.output.open("wb") as output:
        for projected, selected, attention, mixer, scores in records:
            for array in (projected, selected, attention, mixer, scores):
                output.write(np.ascontiguousarray(array).tobytes())
    print(f"general DSA oracle complete tokens={TOKENS}")


if __name__ == "__main__":
    main()
