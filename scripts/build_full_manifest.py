#!/usr/bin/env python3
"""Build a shard-aware tensor manifest and capacity-constrained whole-expert plan."""
import argparse
import collections
import json
import pathlib
import re
import struct

EXPERT = re.compile(r"layers\.(\d+)\.experts\.(\d+)\.")
# The routed path around the experts, which runs on --router-device.
ROUTER = re.compile(r"layers\.\d+\.(gate\.weight|router_biases|routed_expert_(norm|down_proj|up_proj)\..*)$")


# The drafter's experts, most used first; counted on the fit prompts of route_prompts.json.
DRAFT_EXPERTS = pathlib.Path(__file__).with_name("draft_experts.json")
DRAFT_EXPERT = re.compile(r"mtp_layers\.0\.experts\.(\d+)\.")
# Holds these experts as EXL3 with 2 and 1.5 bits; the checkpoint has them only as MXFP4.
DRAFT_SHARD = "head-mtp.safetensors"


def is_wanted(name, shard, draft_experts):
    """Everything but the drafter, plus the part of the drafter that the engine loads with these experts."""
    match = DRAFT_EXPERT.match(name)
    if match or shard == DRAFT_SHARD:
        return bool(match) and shard == DRAFT_SHARD and int(match.group(1)) in draft_experts
    return not name.startswith("mtp_") or bool(draft_experts) and ".attention.indexer." not in name


def read_routes(path):
    """ROUTES_OUT log -> {layer: [tuple of routed experts per token]}."""
    routes = collections.defaultdict(list)
    with path.open() as source:
        for line in source:
            layer, *experts = map(int, line.split())
            routes[layer].append(tuple(experts))
    return routes


def balanced_owners(sizes, routes, room, expert_ms, trunk_ms):
    """Minimise the slowest device per MoE layer; the three devices run in parallel.

    Start with every expert on device 2, then move the most frequently routed
    ones to an R9700 while that lowers the layer's slowest device. Device 0 also
    runs the mixer at the same time, so it starts each layer trunk_ms behind.
    Whatever device 2 cannot hold is moved off coldest first.
    """
    layers = sorted({layer for layer, _ in sizes})
    counts = {layer: collections.Counter(e for token in routes.get(layer, []) for e in token) for layer in layers}
    ranked = []
    for layer in layers:
        experts = sorted((expert for l, expert in sizes if l == layer), key=lambda e: (-counts[layer][e], e))
        tokens = len(routes.get(layer, []))
        for rank, expert in enumerate(experts):
            # One pseudo-token of uniform routing keeps unseen experts above zero.
            share = (counts[layer][expert] + 10 / len(experts)) / (tokens + 1)
            ranked.append((-share, rank, layer, expert))
    ranked.sort()
    load = {layer: [trunk_ms, 0.0, 10 * expert_ms[2]] for layer in layers}
    room = dict(room)
    owners = {key: 2 for key in sizes}
    room[2] -= sum(sizes.values())

    def move(layer, expert, share, device):
        size = sizes[(layer, expert)]
        owners[(layer, expert)] = device
        room[device] -= size
        room[2] += size
        load[layer][device] += share * expert_ms[device]
        load[layer][2] -= share * expert_ms[2]

    for share, _, layer, expert in ranked:
        after = {d: load[layer][d] - share * expert_ms[d] for d in (0, 1) if room[d] >= sizes[(layer, expert)]}
        if after:
            device = min(after, key=after.get)
            if after[device] < load[layer][2]:
                move(layer, expert, -share, device)
    for share, _, layer, expert in reversed(ranked):
        if room[2] >= 0:
            break
        if owners[(layer, expert)] == 2:
            fits = [d for d in (0, 1) if room[d] >= sizes[(layer, expert)]]
            if fits:
                move(layer, expert, -share, min(fits, key=lambda d: load[layer][d]))
    if room[2] < 0:
        raise SystemExit(f"no capacity: device 2 is over budget by {-room[2]} bytes")
    return owners


def predicted_ms(owners, routes, expert_ms, trunk_ms):
    """Mean per-token sum over MoE layers of the slowest device, and experts run per device."""
    total, ran = 0.0, [0, 0, 0]
    tokens = max((len(samples) for samples in routes.values()), default=0)
    for layer, samples in routes.items():
        for experts in samples:
            split = [0, 0, 0]
            for expert in experts:
                split[owners[(layer, expert)]] += 1
            ran = [a + b for a, b in zip(ran, split)]
            total += max(n * ms + (trunk_ms if d == 0 else 0) for d, (n, ms) in enumerate(zip(split, expert_ms)))
    return {"moe_ms_per_token": total / tokens, "experts_per_token": [n / tokens for n in ran]} if tokens else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--placement", type=pathlib.Path, required=True)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--routes", type=pathlib.Path, help="ROUTES_OUT log; enables the balanced placement")
    parser.add_argument("--owners", type=pathlib.Path,
                        help="take expert_owners from this JSON, e.g. of fit_placement.py or an earlier placement.json")
    parser.add_argument("--evaluate-routes", type=pathlib.Path, help="held-out ROUTES_OUT log to score the placement on")
    parser.add_argument("--expert-ms", type=float, nargs=3, default=[0.225, 0.214, 0.226],
                        help="measured time per expert on each device")
    parser.add_argument("--trunk-ms", type=float, default=0.0,
                        help="device 0 mixer time that overlaps the experts of one MoE block")
    parser.add_argument("--halo-weight", type=float, default=1.0,
                        help="fit as if device 2 were this many times slower; scoring keeps --expert-ms")
    parser.add_argument("--card-gib", type=float, default=30.5, help="memory budget for the weights on each R9700")
    parser.add_argument("--halo-gib", type=float, default=98.0, help="device 2 memory budget; this is host RAM")
    parser.add_argument("--router-device", type=int, choices=(0, 1), default=0,
                        help="device that runs gate, top 10, down, expert sum and up of every MoE block")
    parser.add_argument("--draft-experts", type=int, default=0,
                        help="include the drafter with this many of its 512 experts (at least 10), on device 0")
    parser.add_argument("--split-output", action="store_true",
                        help="cut the output matrix by columns, one half on device 0 and one on device 1")
    args = parser.parse_args()
    if args.owners and args.routes:
        parser.error("--owners and --routes exclude each other")
    if args.draft_experts and not 10 <= args.draft_experts <= 512:
        parser.error("--draft-experts must be 0 or 10 to 512")
    draft_experts = set(json.loads(DRAFT_EXPERTS.read_text())[:args.draft_experts])
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text()) \
        if (args.checkpoint / "model.safetensors.index.json").exists() else None
    expected = [shard for name, shard in index["weight_map"].items() if is_wanted(name, shard, draft_experts)] if index else []
    records = []
    shards = sorted(args.checkpoint.glob("model-*.safetensors"))
    if draft_experts:
        shards.append(args.checkpoint / DRAFT_SHARD)
    for shard in shards:
        with shard.open("rb") as source:
            header_bytes = struct.unpack("<Q", source.read(8))[0]
            header = json.loads(source.read(header_bytes))
        for name, item in header.items():
            if name == "__metadata__" or not is_wanted(name, shard.name, draft_experts) or item["dtype"] == "I32":
                continue
            start, end = item["data_offsets"]
            records.append((name, shard.name, 8 + header_bytes + start, end - start,
                            item["dtype"], "x".join(map(str, item["shape"]))))
    if not args.partial:
        present = [record[1] for record in records if record[1] != DRAFT_SHARD]
        missing = set(expected) - set(present)
        if missing:
            raise SystemExit(f"missing {len(missing)} shards: {sorted(missing)[:4]}")
        if index and len(present) != len(expected):
            print("warning: manifest count differs after dtype/MTP filtering")
    records.sort()
    non_expert = sum(record[3] for record in records if not EXPERT.match(record[0]))
    router = sum(record[3] for record in records if ROUTER.match(record[0]))
    budgets = {device: int(gib * 2**30) for device, gib in enumerate((args.card_gib, args.card_gib, args.halo_gib))}
    used = {0: non_expert - router, 1: 0, 2: 0}
    used[args.router_device] += router
    if args.split_output:
        for name, _, _, size, _, _ in records:
            if name in ("output.trellis", "output.svh"):
                used[0] -= size // 2
                used[1] += size // 2
            elif name == "output.suh":  # both need it
                used[1] += size
    owners = {}
    expert_sizes = collections.defaultdict(int)
    for name, _, _, size, _, _ in records:
        match = EXPERT.match(name)
        if match:
            expert_sizes[(int(match.group(1)), int(match.group(2)))] += size
    if args.owners:
        given = json.loads(args.owners.read_text())["expert_owners"]
        owners = {(layer, expert): given[str(layer)][expert] for layer, expert in expert_sizes}
        for key, device in owners.items():
            used[device] += expert_sizes[key]
        over = {device: used[device] - budgets[device] for device in budgets if used[device] > budgets[device]}
        if over:
            raise SystemExit(f"over budget, bytes by device: {over}")
    elif args.routes:
        room = {device: budgets[device] - used[device] for device in budgets}
        fit_ms = [*args.expert_ms[:2], args.expert_ms[2] * args.halo_weight]
        owners = balanced_owners(expert_sizes, read_routes(args.routes), room, fit_ms, args.trunk_ms)
        for key, device in owners.items():
            used[device] += expert_sizes[key]
    else:
        for (layer, expert), size in sorted(expert_sizes.items()):
            for device in (1, 0, 2):
                if used[device] + size <= budgets[device]:
                    owners[(layer, expert)] = device
                    used[device] += size
                    break
            else:
                raise SystemExit(f"no capacity for layer {layer} expert {expert} ({size} bytes)")
    if args.evaluate_routes:
        print(json.dumps({"predicted": predicted_ms(owners, read_routes(args.evaluate_routes),
                                                    args.expert_ms, args.trunk_ms)}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as output:
        for name, shard, offset, size, dtype, shape in records:
            match = EXPERT.match(name)
            device = owners[(int(match.group(1)), int(match.group(2)))] if match else args.router_device if ROUTER.match(name) else 0
            if args.split_output and name.startswith("output."):
                device = "0,1"
            output.write(f"{name}\t{shard}\t{offset}\t{size}\t{dtype}\t{shape}\t{device}\n")
    plan = {"format": "nemochonk-engine-full-v1", "non_expert_bytes": non_expert,
            "expert_bytes": sum(expert_sizes.values()), "budgets": budgets, "used": used,
            "expert_owners": {str(layer): [owners[(layer, expert)] for expert in range(512)]
                              for layer in sorted({layer for layer, _ in owners})}}
    args.placement.write_text(json.dumps(plan, indent=2) + "\n")
    config = json.loads((args.checkpoint / "config.json").read_text())
    blocks = []
    for sublayer, symbol in enumerate(config["hybrid_layer_pattern"]):
        if symbol in "M*":
            blocks.append({"block": len(blocks), "attention_layer": sublayer, "ffn_layer": -1,
                           "mixer": "gdp" if symbol == "M" else "dsa", "ffn": "none",
                           "indexer": symbol == "*" and config["dsa_sharing"][sublayer] == "full"})
        else:
            blocks[-1]["ffn_layer"] = sublayer
            blocks[-1]["ffn"] = "dense" if symbol == "-" else "moe"
    with (args.output.parent / "blocks.tsv").open("w") as output:
        for block in blocks:
            row = dict(block)
            row["indexer"] = int(row["indexer"])
            output.write("{block}\t{attention_layer}\t{ffn_layer}\t{mixer}\t{ffn}\t{indexer}\n".format(**row))
    print(json.dumps({"tensors": len(records), "used_gib": {d: used[d] / 2**30 for d in used},
                      "expert_bytes": sum(expert_sizes.values()), "records": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
