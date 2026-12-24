#!/usr/bin/env python3
"""Independent direct-form GDP recurrence + dense block oracle for real layer 0/1."""
import argparse
import json
import pathlib
import sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from reference_block import H, Weights, bf16
from reference_dense import activation
from reference_dsa import rms_norm, wide_read

HEADS, HOUSE, KD, VD = 40, 3, 128, 64


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def dense(weights, name, x):
    weight = weights.tensor(name).astype(np.float32)
    return bf16(np.sum(weight.astype(np.float64) * x.astype(np.float64), axis=1).astype(np.float32))


def conv_step(x, weight, states):
    output = np.empty_like(x)
    for channel in range(len(x)):
        history = states[channel]
        window = [*history, x[channel]]
        value = np.sum(np.asarray(window, dtype=np.float64) * weight[channel].astype(np.float64))
        output[channel] = bf16(value * sigmoid(value))
        states[channel] = [history[1], history[2], x[channel]]
    return output


def l2(x):
    return x.astype(np.float32) / np.sqrt(np.sum(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + 1e-6)


def write(streams, update, weights, prefix):
    writes = weights.tensor(prefix + ".writer.write_logit")
    retention = weights.tensor(prefix + ".writer.discount.retention_logit")
    result = np.empty_like(streams)
    for stream in range(3):
        result[stream] = bf16(update * (2 * sigmoid(writes[stream])) +
                              streams[stream] * (1 - 0.1 * sigmoid(-retention[stream])))
    return result


def run(weights, inputs):
    a = "layers.0."
    f = "layers.1."
    q_conv = np.zeros((5120, 3), dtype=np.float32).tolist()
    k_conv = np.zeros((15360, 3), dtype=np.float32).tolist()
    v_conv = np.zeros((7680, 3), dtype=np.float32).tolist()
    recurrent = np.zeros((HEADS, VD, KD), dtype=np.float32)
    read = weights.tensor(a + "attention_connection.reader.read_logit")
    norm = weights.tensor(a + "attention_norm.weight")
    f_read = weights.tensor(f + "ffn_connection.reader.read_logit")
    f_norm = weights.tensor(f + "ffn_norm.weight")
    qw = weights.tensor(a + "attention.q_conv1d.weight")
    kw = weights.tensor(a + "attention.k_conv1d.weight")
    vw = weights.tensor(a + "attention.v_conv1d.weight")
    alog = weights.tensor(a + "attention.decay.A_log")
    dt = weights.tensor(a + "attention.decay.dt_bias")
    onorm = weights.tensor(a + "attention.o_norm.weight").reshape(HEADS, VD)
    records = []
    for streams in inputs:
        shortcut = wide_read(streams, read)
        normed = rms_norm(shortcut, norm)
        q = weights.linear(a + "attention.wq", normed)
        k = weights.linear(a + "attention.wk", normed)
        v = weights.linear(a + "attention.wv", normed)
        decay = dense(weights, a + "attention.w_decay.weight", normed)
        beta = dense(weights, a + "attention.w_beta.weight", normed)
        gate = weights.linear(a + "attention.wo_gate", normed).reshape(HEADS, VD)
        q = conv_step(q, qw, q_conv).reshape(HEADS, KD)
        k = conv_step(k, kw, k_conv).reshape(HEADS, HOUSE, KD)
        v = conv_step(v, vw, v_conv).reshape(HEADS, HOUSE, VD)
        q = l2(q) * np.float32(KD ** -0.5)
        k = l2(k)
        x = decay + dt
        softplus = np.where(x <= 20, np.log1p(np.exp(x)), x)
        log_decay = np.maximum(-np.exp(alog) * softplus, -20).astype(np.float32)
        beta = sigmoid(beta.reshape(HEADS, HOUSE)).astype(np.float32)
        core = np.empty((HEADS, VD), dtype=np.float32)
        for head in range(HEADS):
            state = recurrent[head] * np.exp(log_decay[head])
            for update in range(HOUSE):
                prediction = state @ k[head, update]
                state += beta[head, update] * np.outer(v[head, update] - prediction, k[head, update])
            recurrent[head] = state
            core[head] = state @ q[head]
        gated = core * (gate * sigmoid(gate))
        gated = bf16(gated * (1.0 / np.sqrt(np.mean(gated.astype(np.float64) ** 2, axis=1) + 1e-5))[:, None] * onorm)
        mixer = weights.linear(a + "attention.wo", gated.reshape(-1))
        streams = write(streams, mixer, weights, a + "attention_connection")
        attention_streams = streams.copy()
        ffn_input = rms_norm(wide_read(streams, f_read), f_norm)
        hidden = weights.linear(f + "ffn.ffn.w1", ffn_input)
        update = weights.linear(f + "ffn.ffn.w2", activation(hidden))
        streams = write(streams, update, weights, f + "ffn_connection")
        records.append((streams, core, gated, mixer, update, attention_streams))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shard")
    parser.add_argument("--fixtures", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--compare", type=pathlib.Path)
    parser.add_argument("--tokens", type=int, default=3)
    parser.add_argument("--stage", choices=("final", "attention"), default="final")
    args = parser.parse_args()
    inputs = np.fromfile(args.fixtures / "dsa-input.bin", dtype=np.float32).reshape(-1, 3, H)[:args.tokens]
    weights = Weights(args.shard)
    records = run(weights, inputs)
    if not args.compare:
        with args.output.open("wb") as output:
            for streams, core, gated, mixer, _, _ in records:
                for array in (streams, core, gated, mixer):
                    output.write(np.ascontiguousarray(array, dtype=np.float32).tobytes())
        print(f"GDP block oracle complete tokens={args.tokens}")
        return
    actual = np.fromfile(args.compare, dtype=np.float32)
    names = ("streams", "core", "gated", "mixer")
    expected_parts = tuple(part.reshape(-1) for part in records[-1][:4])
    if args.stage == "attention" and actual.size == 3 * H:
        expected = records[-1][5].reshape(-1)
        difference = np.abs(actual - expected)
        scaled = difference / (2e-3 + 3e-2 * np.abs(expected))
        report = {"pass": bool(np.all(scaled <= 1)), "attention_stream_max_abs": float(difference.max()),
                  "attention_stream_rms": float(np.sqrt(np.mean(difference ** 2))), "max_scaled": float(scaled.max())}
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
        raise SystemExit(0 if report["pass"] else 1)
    if actual.size == H:
        expected = records[-1][4]
        difference = np.abs(actual - expected)
        scaled = difference / (2e-3 + 3e-2 * np.abs(expected))
        report = {"pass": bool(np.all(scaled <= 1)), "dense_max_abs": float(difference.max()),
                  "dense_rms": float(np.sqrt(np.mean(difference ** 2))), "max_scaled": float(scaled.max())}
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
        raise SystemExit(0 if report["pass"] else 1)
    if actual.size == sum(part.size for part in expected_parts):
        actual_parts = []
        cursor = 0
        for part in expected_parts:
            actual_parts.append(actual[cursor:cursor + part.size])
            cursor += part.size
    elif actual.size == expected_parts[0].size:
        expected_parts, names = expected_parts[:1], names[:1]
        actual_parts = [actual]
    else:
        raise SystemExit(f"unexpected GDP comparison size {actual.size}")
    report = {"pass": True, "tokens": args.tokens, "tensors": {}}
    for name, actual_part, expected in zip(names, actual_parts, expected_parts):
        difference = np.abs(actual_part - expected)
        scaled = difference / (2e-3 + 3e-2 * np.abs(expected))
        report["tensors"][name] = {"max_abs": float(difference.max()),
                                   "rms": float(np.sqrt(np.mean(difference ** 2))),
                                   "max_scaled": float(scaled.max())}
        report["pass"] &= bool(np.all(scaled <= 1))
    report["max_abs"] = max(item["max_abs"] for item in report["tensors"].values())
    report["max_scaled"] = max(item["max_scaled"] for item in report["tensors"].values())
    report["pass"] = bool(report["pass"])
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    raise SystemExit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
