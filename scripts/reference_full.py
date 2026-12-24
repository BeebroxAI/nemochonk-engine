#!/usr/bin/env python3
"""Independent full 52-block, position-zero oracle using the original checkpoint shards."""
import argparse
import json
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from reference_block import H, Weights, bf16, fp8_kv, clamped_relu2
from reference_dsa import wide_read, rms_norm, layer_norm, fp8_quantize, bf16_matvec
from reference_gdp_block import conv_step, l2, write, sigmoid, HEADS, HOUSE, KD, VD


class FullWeights:
    def __init__(self, root):
        self.root = pathlib.Path(root)
        index = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self.locations = index
        self.shards = {}

    def tensor(self, name):
        shard = self.locations[name]
        if shard not in self.shards:
            self.shards[shard] = Weights(self.root / shard)
        return self.shards[shard].tensor(name)

    def linear(self, prefix, x):
        # Reuse the independently tested EXL3 decoder on the selected shard.
        shard = self.locations[prefix + ".suh"]
        if shard not in self.shards:
            self.shards[shard] = Weights(self.root / shard)
        return self.shards[shard].linear(prefix, x)


def dense(weights, name, x):
    weight = weights.tensor(name).astype(np.float32)
    return bf16(np.sum(weight.astype(np.float64) * x.astype(np.float64), axis=1).astype(np.float32))


def gdp(weights, a, streams, state):
    shortcut = wide_read(streams, weights.tensor(a + "attention_connection.reader.read_logit"))
    normed = rms_norm(shortcut, weights.tensor(a + "attention_norm.weight"))
    q = weights.linear(a + "attention.wq", normed)
    k = weights.linear(a + "attention.wk", normed)
    v = weights.linear(a + "attention.wv", normed)
    decay = dense(weights, a + "attention.w_decay.weight", normed)
    beta = dense(weights, a + "attention.w_beta.weight", normed)
    gate = weights.linear(a + "attention.wo_gate", normed).reshape(HEADS, VD)
    q = conv_step(q, weights.tensor(a + "attention.q_conv1d.weight"), state["q_conv"])
    k = conv_step(k, weights.tensor(a + "attention.k_conv1d.weight"), state["k_conv"])
    v = conv_step(v, weights.tensor(a + "attention.v_conv1d.weight"), state["v_conv"])
    q = l2(q.reshape(HEADS, KD)) * np.float32(KD ** -0.5)
    k = l2(k.reshape(HEADS, HOUSE, KD))
    v = v.reshape(HEADS, HOUSE, VD)
    alog = weights.tensor(a + "attention.decay.A_log")
    dt = weights.tensor(a + "attention.decay.dt_bias")
    x = decay + dt
    softplus = np.where(x <= 20, np.log1p(np.exp(x)), x)
    log_decay = np.maximum(-np.exp(alog) * softplus, -20).astype(np.float32)
    beta = sigmoid(beta.reshape(HEADS, HOUSE)).astype(np.float32)
    core = np.empty((HEADS, VD), dtype=np.float32)
    for head in range(HEADS):
        recurrent = state["recurrent"][head] * np.exp(log_decay[head])
        for update in range(HOUSE):
            prediction = recurrent @ k[head, update]
            recurrent += beta[head, update] * np.outer(v[head, update] - prediction, k[head, update])
        state["recurrent"][head] = recurrent
        core[head] = recurrent @ q[head]
    onorm = weights.tensor(a + "attention.o_norm.weight").reshape(HEADS, VD)
    gated = core * (gate * sigmoid(gate))
    gated = bf16(gated * (1.0 / np.sqrt(np.mean(gated.astype(np.float64) ** 2, axis=1) + 1e-5))[:, None] * onorm)
    return weights.linear(a + "attention.wo", gated.reshape(-1))


def dsa(weights, a, streams, state):
    shortcut = wide_read(streams, weights.tensor(a + "attention_connection.reader.read_logit"))
    normed = rms_norm(shortcut, weights.tensor(a + "attention_norm.weight"))
    query = weights.linear(a + "attention.wq", normed)
    key = weights.linear(a + "attention.wk", normed)
    value = weights.linear(a + "attention.wv", normed)
    key_deq, key_scales = fp8_quantize(key)
    value_deq, value_scales = fp8_quantize(value)
    state["keys"].append(key_deq)
    state["values"].append(value_deq)
    position = len(state["keys"]) - 1
    q_norm = layer_norm(normed, weights.tensor(a + "attention.indexer.q_input_norm.weight"),
                        weights.tensor(a + "attention.indexer.q_input_norm.bias"))
    index_query = weights.linear(a + "attention.indexer.wq_b", q_norm).reshape(8, 128)
    key_weights = np.concatenate((bf16_matvec(weights.tensor(a + "attention.indexer.wk.weight"), normed),
                                  bf16_matvec(weights.tensor(a + "attention.indexer.weights_proj.weight"), normed)))
    index_key = layer_norm(key_weights[:128], weights.tensor(a + "attention.indexer.k_norm.weight"),
                           weights.tensor(a + "attention.indexer.k_norm.bias"))
    index_deq, index_scale = fp8_quantize(index_key)
    state["index_keys"].append((index_deq, index_scale[0]))
    if position == 0:
        return weights.linear(a + "attention.wo", np.tile(value_deq, 32))
    scores = []
    for previous in range(position + 1):
        head_scores = []
        for head in range(8):
            q_deq, q_scale = fp8_quantize(index_query[head])
            dot = np.sum((q_deq / q_scale[0]).astype(np.float64) *
                         (state["index_keys"][previous][0] / state["index_keys"][previous][1]).astype(np.float64))
            head_scores.append(max(dot, 0.0) * q_scale[0] * state["index_keys"][previous][1] * key_weights[128 + head])
        scores.append(np.float32(sum(head_scores) * 0.03125))
    selected = sorted(range(position + 1), key=lambda i: -scores[i])[:2048]
    attention = np.empty((32, 256), dtype=np.float32)
    for head in range(32):
        logits = [np.sum(query[head * 256:(head + 1) * 256].astype(np.float64) *
                         state["keys"][previous].astype(np.float64)) / 16.0 for previous in selected]
        maximum = max(logits)
        probabilities = np.exp(np.array(logits, dtype=np.float64) - maximum)
        probabilities /= probabilities.sum()
        attention[head] = bf16(sum(probabilities[i] * state["values"][previous]
                                   for i, previous in enumerate(selected)).astype(np.float32))
    return weights.linear(a + "attention.wo", attention.reshape(-1))


def moe(weights, f, streams, ffn_input):
    shortcut = wide_read(streams, weights.tensor(f + "shortcut_moe_reader.read_logit"))
    shortcut = rms_norm(shortcut, weights.tensor(f + "shortcut_moe_pre_norm.weight"))
    logits = dense(weights, f + "gate.weight", shortcut)
    biases = weights.tensor(f + "router_biases")
    keys = logits + biases
    ids = np.argsort(-keys, kind="stable")[:10]
    scores = sigmoid(logits)
    route_weights = scores[ids]
    route_weights = route_weights / route_weights.sum() * 3.16
    latent = weights.linear(f + "routed_expert_down_proj", shortcut)
    routed_latent = np.zeros(1536, dtype=np.float32)
    for expert, route_weight in zip(ids, route_weights):
        prefix = f + f"experts.{expert}."
        hidden = weights.linear(prefix + "w1", latent)
        output = weights.linear(prefix + "w2", clamped_relu2(hidden))
        routed_latent += route_weight * output
    routed_latent = bf16(routed_latent)
    routed = weights.linear(f + "routed_expert_up_proj",
                            rms_norm(routed_latent, weights.tensor(f + "routed_expert_norm.weight")))
    hidden = weights.linear(f + "shared_experts.w1", ffn_input)
    shared = weights.linear(f + "shared_experts.w2", clamped_relu2(hidden))
    return bf16(shared + routed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=pathlib.Path)
    parser.add_argument("blocks", type=pathlib.Path)
    parser.add_argument("--token", type=int, default=1)
    parser.add_argument("--sequence", help="comma-separated token ids; overrides --token")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--logits", type=pathlib.Path, help="write float32 logits for every position")
    args = parser.parse_args()
    weights = FullWeights(args.checkpoint)
    sequence = [int(x) for x in args.sequence.split(",")] if args.sequence else [args.token]
    blocks = []
    for line in args.blocks.read_text().splitlines():
        block, attention, ffn, mixer, ffn_type, indexer = line.split("\t")
        blocks.append((int(attention), int(ffn), mixer, ffn_type))
    states = []
    for _, _, mixer, _ in blocks:
        states.append({"q_conv": np.zeros((5120, 3), dtype=np.float32).tolist(),
                       "k_conv": np.zeros((15360, 3), dtype=np.float32).tolist(),
                       "v_conv": np.zeros((7680, 3), dtype=np.float32).tolist(),
                       "recurrent": np.zeros((HEADS, VD, KD), dtype=np.float32)} if mixer == "gdp"
                      else {"keys": [], "values": [], "index_keys": []})
    for position, input_token in enumerate(sequence):
        print(f"oracle position {position} token {input_token}", flush=True)
        streams = np.tile(weights.tensor("tok_embeddings.weight")[input_token].astype(np.float32), (3, 1))
        for index, (attention, ffn, mixer, ffn_type) in enumerate(blocks):
            a = f"layers.{attention}."
            block_input = streams.copy()
            update = gdp(weights, a, streams, states[index]) if mixer == "gdp" else dsa(weights, a, streams, states[index])
            streams = write(streams, update, weights, a + "attention_connection")
            if ffn_type == "none":
                continue
            f = a if ffn_type == "moe" else f"layers.{ffn}."
            ffn_input = rms_norm(wide_read(streams, weights.tensor(f + "ffn_connection.reader.read_logit")),
                                 weights.tensor(f + "ffn_norm.weight"))
            if ffn_type == "moe":
                update = moe(weights, f, block_input, ffn_input)
            else:
                hidden = weights.linear(f + "ffn.ffn.w1", ffn_input)
                update = weights.linear(f + "ffn.ffn.w2", clamped_relu2(hidden))
            streams = write(streams, update, weights, f + "ffn_connection")
            print(f"oracle block {index + 1}/52", flush=True)
        if args.logits or position + 1 == len(sequence):
            head_input = rms_norm(wide_read(streams, weights.tensor("wide_residual_readout.read_logit")),
                                  weights.tensor("norm.weight"))
            logits = weights.linear("output", head_input)
            if args.logits:
                with args.logits.open("wb" if position == 0 else "ab") as file:
                    np.asarray(logits, dtype=np.float32).tofile(file)
    token = int(np.argmax(logits))
    top_two = np.argpartition(logits, -2)[-2:]
    top_two = top_two[np.argsort(logits[top_two])[::-1]]
    report = {"input_tokens": sequence, "next_token": token, "blocks": len(blocks),
              "top_logit": float(logits[token]),
              "top_two": [{"token": int(t), "logit": float(logits[t])} for t in top_two],
              "top_margin": float(logits[top_two[0]] - logits[top_two[1]])}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
