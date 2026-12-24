#!/usr/bin/env python3
"""Independent NumPy oracle for one real NemoChonk position-zero decode block."""

import argparse
import functools
import json
import math
import mmap
from pathlib import Path
import struct

import numpy as np

H = 5632
LATENT = 1536
STREAMS = 3
LAYER = 5
EPS = 1e-5


def bf16(x):
    a = np.asarray(x, dtype=np.float32)
    bits = a.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    return (rounded << 16).view(np.float32)


def f16_scalar(bits):
    return np.asarray(bits, dtype=np.uint16).view(np.float16).item()


def hadamard(x):
    y = np.array(x, dtype=np.float32, copy=True)
    original_shape = y.shape
    y = y.reshape(-1, 128)
    width = 1
    while width < 128:
        y = y.reshape(y.shape[0], -1, 2, width)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        width *= 2
        y = y.reshape(y.shape[0], -1)
    return y.reshape(original_shape)


@functools.lru_cache(maxsize=8)
def tile_format(k2):
    p = np.arange(256, dtype=np.int32)
    lane, j = p // 8, p % 8
    rows = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1)
    cols = lane // 4 + 8 * (j >> 2)
    if k2 & 1:
        ends = ((p + 1) * k2 - ((p + 1) & 1)) // 2
    else:
        ends = (p + 1) * (k2 // 2)
    starts = (ends - 16 + 128 * k2) % (128 * k2)
    offsets = starts & 31
    hi = starts >> 5
    lo = np.where(offsets != 0, (hi + 1) % (4 * k2), hi)
    return rows, cols, offsets.astype(np.uint32), hi, lo


@functools.lru_cache(maxsize=1)
def codebook():
    state = np.arange(65536, dtype=np.uint32)
    hashed = state * np.uint32(0x83DCD12D)
    byte_sum = (
        (hashed & 255)
        + ((hashed >> 8) & 255)
        + ((hashed >> 16) & 255)
        + ((hashed >> 24) & 255)
    )
    half_bits = (0x6400 + byte_sum).astype(np.uint16)
    values = half_bits.view(np.float16).astype(np.float64)
    # Double precision holds the exact half product/sum; one final cast is the fused half rounding.
    result = values * float(f16_scalar(0x1EEE)) + float(f16_scalar(0xC931))
    return result.astype(np.float16)


class Weights:
    def __init__(self, path):
        self.file = open(path, "rb", buffering=0)
        self.mm = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        self.header_size = struct.unpack("<Q", self.mm[:8])[0]
        self.header = json.loads(self.mm[8:8 + self.header_size])
        self.data_start = 8 + self.header_size

    def tensor(self, name):
        item = self.header[name]
        dtype = {"F16": np.float16, "BF16": np.uint16, "F32": np.float32,
                 "I16": np.int16, "I32": np.int32, "U8": np.uint8}[item["dtype"]]
        start, end = item["data_offsets"]
        array = np.frombuffer(self.mm, dtype=dtype, count=(end - start) // np.dtype(dtype).itemsize,
                              offset=self.data_start + start)
        array = array.reshape(item["shape"])
        if item["dtype"] == "BF16":
            return (array.astype(np.uint32) << 16).view(np.float32)
        return array

    def exl3(self, prefix, x):
        suh = self.tensor(prefix + ".suh").astype(np.float32)
        svh = self.tensor(prefix + ".svh").astype(np.float32)
        trellis = self.tensor(prefix + ".trellis")
        k, n = suh.size, svh.size
        assert x.shape == (k,) and k % 128 == 0 and n % 128 == 0
        kt, nt = k // 16, n // 16
        words = trellis.view(np.uint32).reshape(kt, nt, -1)
        k2 = words.shape[-1] // 4
        rows, cols, offsets, hi, lo = tile_format(k2)
        rotated = hadamard((x * suh).reshape(-1, 128)) * (1.0 / math.sqrt(128.0))
        rotated = rotated.reshape(kt, 16)
        result = np.zeros((nt, 16), dtype=np.float32)
        book = codebook()
        chunk_size = 32
        for first in range(0, kt, chunk_size):
            last = min(first + chunk_size, kt)
            tile_words = words[first:last]
            wh = tile_words[:, :, hi]
            wl = tile_words[:, :, lo]
            safe_shift = np.where(offsets == 0, 0, 32 - offsets).astype(np.uint32)
            combined = np.where(offsets == 0, wh, (wh << offsets) | (wl >> safe_shift))
            states = ((combined >> 16) & 0xFFFF).astype(np.uint16)
            decoded = book[states]
            tiles = np.empty((last - first, nt, 16, 16), dtype=np.float16)
            for p in range(256):
                tiles[:, :, rows[p], cols[p]] = decoded[:, :, p]
            result += np.einsum("knrc,kr->nc", tiles, rotated[first:last], optimize=False)
        output = hadamard(result.reshape(-1, 128)) * (1.0 / math.sqrt(128.0))
        return (output.reshape(n) * svh).astype(np.float32)

    def linear(self, prefix, x):
        return bf16(self.exl3(prefix, x))

    def dense_f16(self, name, x):
        weight = self.tensor(name).astype(np.float32)
        return weight @ x


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def read_norm(streams, weights, connection, norm):
    logits = weights.tensor(f"layers.{LAYER}.{connection}.read_logit")
    mixed = np.zeros(H, dtype=np.float32)
    for stream in range(STREAMS):
        factor = bf16(sigmoid(logits[stream]))
        mixed += factor * streams[stream]
    x = bf16(mixed)
    weight = weights.tensor(f"layers.{LAYER}.{norm}.weight")
    normed = x * (1.0 / math.sqrt(float(np.mean(x * x)) + EPS)) * weight
    return bf16(normed)


def write_residual(streams, update, weights, connection):
    prefix = f"layers.{LAYER}.{connection}.writer"
    write_logits = weights.tensor(prefix + ".write_logit")
    retention_logits = weights.tensor(prefix + ".discount.retention_logit")
    result = np.empty_like(streams)
    for stream in range(STREAMS):
        write = 2.0 * sigmoid(write_logits[stream])
        retention = 1.0 - 0.1 * sigmoid(-retention_logits[stream])
        result[stream] = bf16(update * write + streams[stream] * retention)
    return result


def fp8_round(x):
    x = np.asarray(x, dtype=np.float32)
    sign = np.sign(x)
    absolute = np.abs(x)
    result = np.zeros_like(absolute)
    nonzero = absolute != 0
    exponent = np.floor(np.log2(np.maximum(absolute, 1e-30)))
    steps = np.where(exponent < -6, 2.0 ** -9, np.exp2(exponent - 3))
    result[nonzero] = np.rint(absolute[nonzero] / steps[nonzero]) * steps[nonzero]
    return sign * np.minimum(result, 448.0)


def fp8_kv(x):
    groups = x.reshape(2, 128)
    amax = np.max(np.abs(groups), axis=1)
    scale = np.exp2(np.ceil(np.log2(np.maximum(amax, 1e-30) / 448.0)))
    scale[amax == 0] = 0.0
    quantized = np.zeros_like(groups)
    for group in range(2):
        if scale[group] != 0:
            quantized[group] = fp8_round(np.clip(groups[group] / scale[group], -448, 448))
    return bf16((quantized * scale[:, None]).reshape(256))


def clamped_relu2(x):
    clamped = 16.0 * np.tanh(x.astype(np.float32) / 16.0)
    return bf16(np.maximum(bf16(clamped), 0.0) ** 2)


def run(weights, streams):
    result = {}
    result["mixer_norm"] = read_norm(streams, weights, "attention_connection.reader", "attention_norm")
    shortcut = read_norm(streams, weights, "shortcut_moe_reader", "shortcut_moe_pre_norm")
    result["shortcut"] = shortcut
    base = f"layers.{LAYER}.attention"
    q = weights.linear(base + ".wq", result["mixer_norm"])
    k = weights.linear(base + ".wk", result["mixer_norm"])
    v = weights.linear(base + ".wv", result["mixer_norm"])
    result["q"], result["k"], result["v_fp8"] = q, k, fp8_kv(v)
    # Position zero attends only to itself; DSA selection and scores therefore reduce to one.
    attention = np.tile(result["v_fp8"], 32)
    attention_update = weights.linear(base + ".wo", attention)
    streams = write_residual(streams, attention_update, weights, "attention_connection")
    ffn_norm = read_norm(streams, weights, "ffn_connection.reader", "ffn_norm")
    result["ffn_norm"] = ffn_norm

    logits = weights.dense_f16(f"layers.{LAYER}.gate.weight", shortcut)
    biases = weights.tensor(f"layers.{LAYER}.router_biases")
    keys = logits + biases
    ids = np.argsort(-keys, kind="stable")[:10].astype(np.int32)
    scores = sigmoid(logits)
    route_weights = scores[ids]
    route_weights = route_weights / np.sum(route_weights) * 3.16
    latent = weights.linear(f"layers.{LAYER}.routed_expert_down_proj", shortcut)
    partials = np.zeros((3, LATENT), dtype=np.float32)
    halo_expert = int(ids[0])
    owners = []
    for expert, weight in zip(ids, route_weights):
        owner = 2 if expert == halo_expert else int(expert & 1)
        owners.append(owner)
        prefix = f"layers.{LAYER}.experts.{expert}"
        hidden = weights.linear(prefix + ".w1", latent)
        activated = clamped_relu2(hidden)
        output = weights.linear(prefix + ".w2", activated)
        partials[owner] += weight * output
    routed_latent = bf16(np.sum(partials, axis=0))
    result["routed_latent"] = routed_latent
    norm_weight = weights.tensor(f"layers.{LAYER}.routed_expert_norm.weight")
    routed_norm = bf16(routed_latent * (1.0 / math.sqrt(float(np.mean(routed_latent ** 2)) + EPS)) * norm_weight)
    routed = weights.linear(f"layers.{LAYER}.routed_expert_up_proj", routed_norm)
    shared_hidden = weights.linear(f"layers.{LAYER}.shared_experts.w1", ffn_norm)
    shared = weights.linear(f"layers.{LAYER}.shared_experts.w2", clamped_relu2(shared_hidden))
    result["shared"], result["routed"] = shared, routed
    update = bf16(shared + routed)
    result["streams"] = write_residual(streams, update, weights, "ffn_connection")
    result["route_ids"] = ids
    result["route_weights"] = route_weights.astype(np.float32)
    result["owners"] = np.asarray(owners, dtype=np.int32)
    return result


OUTPUT_TENSORS = [("streams", STREAMS * H), ("mixer_norm", H), ("shortcut", H),
                  ("q", 8192), ("k", 256), ("v_fp8", 256), ("ffn_norm", H),
                  ("routed_latent", LATENT), ("shared", H), ("routed", H)]


def write_binary(directory, name, arrays):
    with open(directory / name, "wb") as output:
        for key, _ in OUTPUT_TENSORS:
            output.write(np.ascontiguousarray(arrays[key], dtype=np.float32).tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.fixtures.mkdir(parents=True, exist_ok=True)
    input_path = args.fixtures / "block_input.bin"
    weights = Weights(args.weights)
    if input_path.exists():
        streams = np.fromfile(input_path, dtype=np.float32).reshape(STREAMS, H)
    else:
        rng = np.random.default_rng(0)
        streams = bf16(rng.standard_normal((STREAMS, H), dtype=np.float32) * 0.5)
        streams.tofile(input_path)
        print("selected fixed seed 0; its highest-ranked expert routes to Halo", flush=True)
    reference_path = args.fixtures / "block_expected.bin"
    if reference_path.exists() and args.compare:
        expected = np.fromfile(reference_path, dtype=np.float32)
        actual = np.fromfile(args.compare, dtype=np.float32)
        if expected.shape != actual.shape:
            raise SystemExit(f"shape mismatch: {expected.shape} vs {actual.shape}")
        difference = np.abs(expected - actual)
        scale = np.maximum(np.abs(expected), 1e-6)
        report = {"pass": bool(np.all(difference <= 2e-3 + 3e-2 * scale)),
                  "max_abs": float(np.max(difference)), "rms": float(np.sqrt(np.mean(difference ** 2))),
                  "max_scaled": float(np.max(difference / (2e-3 + 3e-2 * scale)))}
        report["tensors"] = {}
        offset = 0
        for name, count in OUTPUT_TENSORS:
            local_difference = difference[offset:offset + count]
            local_scale = scale[offset:offset + count]
            report["tensors"][name] = {
                "max_abs": float(np.max(local_difference)),
                "rms": float(np.sqrt(np.mean(local_difference ** 2))),
                "max_scaled": float(np.max(local_difference / (2e-3 + 3e-2 * local_scale))),
            }
            offset += count
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
        raise SystemExit(0 if report["pass"] else 1)
    expected = run(weights, streams)
    if expected["owners"].tolist().count(2) != 1:
        raise SystemExit("test input must route exactly one expert through Halo")
    write_binary(args.fixtures, "block_expected.bin", expected)
    metadata = {key: expected[key].tolist() for key in ("route_ids", "route_weights", "owners")}
    metadata["halo_expert"] = int(expected["route_ids"][0])
    (args.fixtures / "block_routes.json").write_text(json.dumps(metadata, indent=2) + "\n")
    report = {"reference_written": True, "route_ids": expected["route_ids"].tolist(),
              "owners": expected["owners"].tolist(), "halo_expert": metadata["halo_expert"],
              "output_tensors": 10}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
