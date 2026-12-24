#!/usr/bin/env python3
"""Summarize the post-load token interval from rocprofv3 CSV traces."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def ns(value):
    return int(value)


def ms(value):
    return value / 1e6


def merge_duration(events):
    intervals = sorted((ns(e["Start_Timestamp"]), ns(e["End_Timestamp"])) for e in events)
    if not intervals:
        return 0
    total = 0
    start, end = intervals[0]
    for next_start, next_end in intervals[1:]:
        if next_start > end:
            total += end - start
            start, end = next_start, next_end
        else:
            end = max(end, next_end)
    return total + end - start


def main():
    root = Path(sys.argv[1])
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "profile-summary.json"
    kernels = read_csv(next(root.glob("*_kernel_trace.csv")))
    embedding = next(e for e in kernels if e["Kernel_Name"].startswith("model::embedding"))
    argmax = next(e for e in kernels if e["Kernel_Name"].startswith("model::argmax"))
    start = ns(embedding["Start_Timestamp"])
    end = ns(argmax["End_Timestamp"])
    kernels = [e for e in kernels if ns(e["Start_Timestamp"]) >= start]
    wall_ns = end - start
    by_name = defaultdict(list)
    by_agent = defaultdict(list)
    tiled_by_agent = defaultdict(list)
    for event in kernels:
        name = event["Kernel_Name"]
        agent = event["Agent_Id"]
        by_name[name].append(event)
        by_agent[agent].append(event)
        if "tiled_dot" in name:
            tiled_by_agent[agent].append(event)
    kernel_summary = {}
    for name, events in sorted(by_name.items(), key=lambda item: -merge_duration(item[1])):
        durations = [ns(e["End_Timestamp"]) - ns(e["Start_Timestamp"]) for e in events]
        kernel_summary[name] = {
            "calls": len(events), "summed_ms": ms(sum(durations)),
            "mean_us": sum(durations) / len(durations) / 1000,
            "max_ms": ms(max(durations)),
        }
    agents = {}
    for agent, events in sorted(by_agent.items()):
        tiled = tiled_by_agent[agent]
        agents[agent] = {
            "union_kernel_ms": ms(merge_duration(events)),
            "union_of_wall_pct": 100 * merge_duration(events) / wall_ns,
            "tiled_calls": len(tiled),
            "tiled_summed_ms": ms(sum(ns(e["End_Timestamp"]) - ns(e["Start_Timestamp"]) for e in tiled)),
        }
    hip_path = next(root.glob("*_hip_api_trace.csv"), None) or next(root.glob("*_regions_trace.csv"))
    hip = [e for e in read_csv(hip_path) if start <= ns(e["Start_Timestamp"]) <= end]
    api_by_name = defaultdict(list)
    for event in hip:
        api_by_name[event["Function"]].append(event)
    api = {}
    for name, events in sorted(api_by_name.items(), key=lambda item: -merge_duration(item[1])):
        durations = [ns(e["End_Timestamp"]) - ns(e["Start_Timestamp"]) for e in events]
        api[name] = {"calls": len(events), "summed_ms": ms(sum(durations)), "mean_us": sum(durations) / len(durations) / 1000}
    copies = [e for e in read_csv(next(root.glob("*_memory_copy_trace.csv"))) if start <= ns(e["Start_Timestamp"]) <= end]
    copy_groups = defaultdict(list)
    for event in copies:
        copy_groups[(event["Direction"], event["Destination_Agent_Id"])].append(event)
    copy_summary = {}
    for (direction, agent), events in sorted(copy_groups.items()):
        copy_summary[f"{direction}->{agent}"] = {
            "calls": len(events),
            "summed_ms": ms(sum(ns(e["End_Timestamp"]) - ns(e["Start_Timestamp"]) for e in events)),
        }
    tiled = sorted(tiled_by_agent["Agent 1"], key=lambda e: ns(e["End_Timestamp"]))
    head = tiled[-1]
    result = {
        "token_wall_ms": ms(wall_ns),
        "post_load_kernel_summary": kernel_summary,
        "per_device": agents,
        "post_load_hip_api": api,
        "post_load_copies": copy_summary,
        "output_head_tiled_ms": ms(ns(head["End_Timestamp"]) - ns(head["Start_Timestamp"])),
        "notes": [
            "Weight loading is excluded from model::embedding through model::argmax.",
            "Summed kernel time can exceed wall time across devices/streams; union_kernel_ms merges overlapping intervals.",
            "Union occupancy is not memory-bandwidth saturation; use the real-weight EXL3 benchmark for achieved GB/s.",
        ],
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
