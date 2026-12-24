#!/usr/bin/env python3
"""Refit the expert placement to how the tokens of one call share experts.

Starts from the placement.json of build_full_manifest.py and swaps experts between
devices, so the memory use stays the same. The cost of a call is the slowest device
of each MoE layer. Routes come from capture_routes.py, prompts and answers apart,
because prompts run in large calls and answers in calls of two tokens.
"""
import argparse
import json
import pathlib

import numpy as np

EXPERTS = 512
PROMPT_CALL, ANSWER_CALL = 32, 2
# us per expert and token on each device when 1, 2, 4 or 8 tokens share the expert, from traces.
# Answers: only 1 is measured, the rest is scaled like the prompts.
PROMPT_US = [(48.1, 33.5, 28.0, 28.7), (17.3, 9.7, 6.2, 4.5), (37.5, 19.9, 13.8, 15.8)]
ANSWER_US = [tuple(28.3 * x for x in (1, .7, .58, .6)), tuple(21.6 * x for x in (1, .56, .36, .26)),
             tuple(44.7 * x for x in (1, .53, .37, .42))]
# us per MoE block that device 0 is busy with the trunk while the experts run; an estimate from the traces.
PROMPT_TRUNK_US, ANSWER_TRUNK_US = 1500.0, 200.0


class Part:
    """Calls of one kind: cost in us by [device, call, expert] for each layer."""
    def __init__(self, routes, calls, us, trunk):
        self.tokens = sum(end - start for start, end in calls)
        self.trunk = trunk
        curves = [np.interp(np.arange(9), [0, 1, 2, 4, 8], [0, a, 2 * b, 4 * c, 8 * d]) for a, b, c, d in us]
        self.cost = {}
        for layer, experts in routes.items():
            shared = np.stack([np.bincount(experts[start:end].ravel(), minlength=EXPERTS) for start, end in calls])
            self.cost[layer] = np.stack([shared // 8 * c[8] + c[shared % 8] for c in curves]).astype(np.float32)

    def loads(self, layer, own):
        """[device, call] us"""
        return np.stack([self.cost[layer][d][:, own == d].sum(1) + (self.trunk if d == 0 else 0) for d in range(3)])


def read_parts(directory, group):
    """Prompt calls and answer calls of one group of a capture_routes.py directory."""
    rows = np.fromstring((directory / f"{group}.routes").read_text(), dtype=np.int32, sep=" ").reshape(-1, 11)
    routes = {int(layer): rows[rows[:, 0] == layer][:, 1:] for layer in np.unique(rows[:, 0])}
    prompts, answers, at = [], [], 0
    for prompt, answer in json.loads((directory / "tokens.json").read_text())[group]:
        for calls, tokens, size in ((prompts, prompt, PROMPT_CALL), (answers, answer, ANSWER_CALL)):
            calls += [(i, min(i + size, at + tokens)) for i in range(at, at + tokens, size)]
            at += tokens
    return (Part(routes, prompts, PROMPT_US, PROMPT_TRUNK_US), Part(routes, answers, ANSWER_US, ANSWER_TRUNK_US))


def layer_cost(parts, layer, own):
    return sum(weight * part.loads(layer, own).max(0).sum() for weight, part in parts)


def move_costs(parts, layer, own, src, dst):
    """Cost change of moving each expert of src to dst; inf for experts that are not on src."""
    out = np.zeros(EXPERTS)
    for weight, part in parts:
        cost, loads = part.cost[layer], part.loads(layer, own)
        moved = np.maximum(loads[src][:, None] - cost[src], loads[dst][:, None] + cost[dst])
        out += weight * (np.maximum(moved, loads[3 - src - dst][:, None]).sum(0) - loads.max(0).sum())
    out[own != src] = np.inf
    return out


def refit(parts, owners):
    owners = {layer: own.copy() for layer, own in owners.items()}
    pairs = [(a, b) for a in range(3) for b in range(3) if a != b]
    moves = {}

    def update(layer):
        for pair in pairs:
            moves[pair, layer] = move_costs(parts, layer, owners[layer], *pair)

    def cheapest(pair):
        return sorted(((moves[pair, l][e], l, e) for l in owners for e in np.argsort(moves[pair, l])[:4]), key=lambda x: x[0])

    for layer in owners:
        update(layer)
    settled = set()  # (device pair, layer) without a useful swap inside the layer
    changed = True
    while changed:
        changed = False
        for a, b in ((2, 1), (2, 0), (0, 1)):
            # One expert from a to b, another one in a different layer from b to a.
            used, back = set(), cheapest((b, a))
            for gain, layer, expert in cheapest((a, b)):
                if gain >= 0 or layer in used:
                    continue
                for loss, other, returned in back:
                    if other in used or other == layer:
                        continue
                    if gain + loss < -1e-6:
                        owners[layer][expert], owners[other][returned] = b, a
                        used |= {layer, other}
                    break
            for layer in used:
                update(layer)
            settled = {(pair, layer) for pair, layer in settled if layer not in used}
            changed |= bool(used)
            # Both experts in the same layer.
            for layer, own in owners.items():
                if ((a, b), layer) in settled:
                    continue
                best, best_cost = None, layer_cost(parts, layer, own) - 1e-6
                for x in np.argsort(moves[(a, b), layer])[:6]:
                    for y in np.argsort(moves[(b, a), layer])[:6]:
                        if own[x] != a or own[y] != b:
                            continue
                        trial = own.copy()
                        trial[x], trial[y] = b, a
                        cost = layer_cost(parts, layer, trial)
                        if cost < best_cost:
                            best, best_cost = trial, cost
                if best is None:
                    settled.add(((a, b), layer))
                else:
                    owners[layer] = best
                    settled = {(pair, l) for pair, l in settled if l != layer}
                    update(layer)
                    changed = True
    return owners


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=pathlib.Path, required=True, help="placement.json to start from")
    parser.add_argument("--chat", type=pathlib.Path, required=True, help="routes of route_prompts.json")
    parser.add_argument("--documents", type=pathlib.Path, required=True, help="routes of long documents")
    parser.add_argument("--weights", type=float, nargs=3, default=[0.5, 0.5, 1.0],
                        help="weight of a token of a chat answer, of a document answer and of a document prompt")
    parser.add_argument("--output", type=pathlib.Path, required=True, help="JSON for build_full_manifest.py --owners")
    args = parser.parse_args()
    start = json.loads(args.start.read_text())["expert_owners"]
    start = {int(layer): np.array(own) for layer, own in start.items()}
    (_, chat), (prompts, answers) = read_parts(args.chat, "fit"), read_parts(args.documents, "fit")
    owners = refit([(w / part.tokens, part) for w, part in zip(args.weights, (chat, answers, prompts))], start)
    args.output.write_text(json.dumps({"expert_owners": {str(l): own.tolist() for l, own in owners.items()}}) + "\n")

    (_, chat), (prompts, answers) = read_parts(args.chat, "heldout"), read_parts(args.documents, "heldout")
    for name, own in (("start", start), ("refit", owners)):
        ms = {kind: round(float(sum(layer_cost([(1 / part.tokens, part)], l, own[l]) for l in own)) / 1000, 3)
              for kind, part in (("chat_answer", chat), ("document_answer", answers), ("document_prompt", prompts))}
        print(json.dumps({"placement": name, "heldout_moe_ms_per_token": ms}))


if __name__ == "__main__":
    main()
