# NemoChonk engine: improvement plan

Written 2026-12-21 from a review of source and logs. Nothing was run on the GPUs for this review.

- Complements `PLAN.md` (project status and measured results); does not replace it.
- `src/full_model.hip` line numbers refer to the 2026-12-21 23:40 version. The file is under active development.
- `[INFERENCE]` marks conclusions not confirmed by a measurement or upstream source.
- "Done when" criteria are proposals.

## Summary

**Fix item 1 before any more speed work.** The engine ignores every input token after the first, so its output does not depend on the prompt.

Order of work:

| Phase | Items | Purpose |
|---|---|---|
| A. Correctness | 1, 2 | Make output meaningful and results traceable |
| B. Foundation | 4 | Fixed execution plan; makes 3 and 7 easier |
| C. Speed | 3, 6, 5, 7, 8 | Measure each one separately |
| D. Product | 9, 10 | Usable chat server, then speculative decoding |

## Current architecture

The live runtime is HIP/C++. `scripts/build_native.py` compiles only `.hip` and `.cpp` sources.

Model: NemoChonk-Flash-422B-A24B, EXL3 3.0 bpw. 52 blocks: 40 GDP and 12 DSA mixers, 36 MoE and 4 dense FFNs. Each MoE block selects 10 of 512 experts.

```mermaid
flowchart LR
  API[native_server.py] -->|stdin/stdout text| T[R9700-0: trunk, router, KV, head]
  T -->|ids and weights via host| W[3 std::async workers]
  W --> E0[R9700-0 experts]
  W --> E1[R9700-1 experts]
  W --> E2[Halo experts]
  E0 --> S[Sum on R9700-0]
  E1 --> S
  E2 --> S
  S --> T
```

| Device | Weights used (GiB) | Budget (GiB) | Busy share of token |
|---|---:|---:|---:|
| R9700-0 | 30.5 | 30.5 | 42% |
| R9700-1 | 30.5 | 30.5 | 8.5% |
| Halo | 93.15 | 98 | 22.9% |

Busy shares come from the v5 profile, before the async and router work.

### Performance baseline

| Metric | Value |
|---|---:|
| Original decode | 698 ms/token |
| Decode after `v5_window` | 201 ms/token |
| Decode after async workspaces | about 172 ms/token |
| Decode after router and host-transfer work | about 160 ms/token (6.2 tok/s) |
| Bandwidth floor, current placement | 15.988 ms/token (62.55 tok/s) |
| Prefill | about 160 ms/token |
| 256-token prompt | 41.6 s |

These speeds were measured with the item 1 bug present. Measure again after the fix.

## Phase A: correctness

### 1. Embed every input token

**Problem.** `src/full_model.hip:113` calls `embedding` only at position 0. Later positions start from the previous token's final residual streams.

**Evidence.** The same baseline kernels gave identical output for two different inputs:

| Input | Next token at positions 1-5 |
|---|---|
| "The capital of France is" | 2142, 1081, 1044, 1050, 1050 |
| BOS, then its own output | 2142, 1081, 1044, 1050, 1050 |

Sources: `full/decode-baseline.log`, `bench/exl3-opt/baseline-full-generate.log`.

The oracle has the same condition (`scripts/reference_full.py:169`), so its exact match cannot detect this.

**Change.**
- Confirm the semantics against the upstream model code. It is not in the checkpoint directory.
- Likely fix: at every position, write the token's embedding to stream 0 and zero the other two `[INFERENCE]`. The `embedding` kernel already does this.
- Fix the engine and the oracle together.
- Regenerate expected tokens; the existing ones were produced with the bug.

**Done when.** `[1, 2599]` and `[1, 1468]` give different logits, and the engine matches the corrected oracle on multi-token sequences.

### 2. Add a quality gate and commit the repo

**Problem.**
- No test checks that the prompt affects the output.
- The server uses `[INST]` (`scripts/native_server.py:49`), but the checkpoint has no chat template, so the format is a guess.
- The repo has no commits, and four `src/full_model.prefill-*.hip` copies exist. Results cannot be tied to a revision.

**Change.**
- Add a prompt-sensitivity test and a comparison against a reference not derived from this code.
- Confirm the chat format from an upstream source.
- Commit the repo. Remove the variant copies once the active prefill work no longer needs them.
- Record the commit in every benchmark result.

**Done when.** The gate fails on the current code, passes after item 1, and runs before every kernel or executor change is kept.

## Phase B: foundation

### 4. Build the execution plan once at load

**Problem.**
- Each token repeats string-built tensor names, map lookups and `getenv` calls, and starts 108 `std::async` tasks.
- Data race: workers read the R9700-0 buffer map (`src/full_model.hip:280`) while the main thread can insert into it, without a lock.
- The EXL3 workspace is `thread_local` (`src/exl3.hip:151`), but the workers are short-lived, so it is reallocated for every MoE block. An earlier version failed with `EXL3 partial allocation` (`bench/prefill/online.log`).

**Change.**
- Resolve tensor pointers, shapes and state indices at load.
- Allocate all buffers before the first token.
- Give each stream one fixed EXL3 workspace.

A persistent worker pool alone was already tested and gave no speedup (159.8 against about 160 ms). Do not repeat it as a separate optimization.

**Done when.** The token path makes no device allocations or name lookups, and output is unchanged.

## Phase C: speed

### 3. Batch the prefill

**Problem.** Prefill runs one token at a time and is linear from 32 to 256 tokens.

**Change.** Process many prompt tokens per pass through EXL3, DSA and GDP, and group expert work across tokens. Each weight is then decoded once per batch. GDP is recurrent, so its state update must stay in order.

**Why.** Probably the largest user-visible gain `[INFERENCE]`.

**Done when.** Batched and token-by-token prefill agree on final state and next-token logits within the existing tolerance, including across batch boundaries and past 2,048 positions.

### 6. Rewrite the EXL3 kernel for expert shapes

**Problem.**

| Projection (GB/s) | R9700-0 | R9700-1 | Halo |
|---|---:|---:|---:|
| Expert w1 | 47 | 50 | 40 |
| Expert w2 | 30 | 31 | 34 |
| Streaming peak | 632 | 635 | 237 |

The vocabulary head reaches 188 GB/s. `tiled_dot` creates one workgroup per 16 output columns (`src/exl3.hip:174`), only 96 for w2, and each walks all input tiles in series.

**Change.**
- Split the input dimension across workgroups, then reduce.
- Tune R9700 and Halo separately.

**Done when.** Expert w1 and w2 improve in the real-weight A/B on each GPU, and full-model decode improves too.

### 5. Spread each layer's experts across the GPUs

**Problem.** Placement fills devices in layer order. Only layers 21 and 33 are split, so usually all 10 selected experts run on one GPU while the others wait. About 65% of experts (12,062 of 18,432) are on Halo.

**Change.**
- Collect routing statistics on varied prompts, after item 1.
- Put frequently used experts on the R9700s.
- Balance each layer using measured per-device expert time, not weight size alone.

**Done when.** Per-block expert time falls on prompts not used to collect the statistics.

### 7. Fuse kernels and batch the selected experts

**Problem.** The v5 profile shows 6,428 kernel launches per token costing 45.3 ms of API time, 1,290 stream syncs and 1,205 `cast_bf16` calls. Each projection runs `rotate`, `tiled_dot`, `finish` and `cast_bf16` separately.

**Change.** Fuse the small stages, and run all selected experts on a device in one dispatch.

**Done when.** Launch count and API time drop in a new profile, and decode improves.

### 8. Keep routing and attention selection on the GPU

**Problem.**
- Router: each MoE block syncs and reads ids back to the host (`src/full_model.hip:323`).
- DSA indexer: scores go to the host, are fully sorted (`:363`) and are uploaded again.
- Sparse attention (`:372`) walks rows in series: 2.0 ms at 2,048 rows, about 24 ms/token over 12 blocks.

**Change.**
- Select experts and launch their work without a host round trip where possible.
- Up to 2,048 positions, all are selected anyway: skip scoring and sorting, but still cache `index_k`.
- Above 2,048, do the top-k selection on the GPU.
- Parallelize sparse attention across rows.

**Done when.** Results agree below, at and above 2,048 positions, and long-context decode improves.

## Phase D: product

### 9. Make the server usable for chat

**Problem.**
- Every request resets and reprocesses the whole prompt.
- Generation continues after a client disconnects, holding the single request lock.
- Sampling parameters are silently ignored, and `max_tokens` is capped at 512 (`scripts/native_server.py:182`).
- The engine protocol is plain text over stdin/stdout.
- Every streamed token decodes the full output again.

**Change.**
- Snapshot state for prefix reuse: about 70 MB for GDP plus 7.9 KB per token for DSA (calculated from allocation sizes).
- Cancel generation on disconnect.
- Implement sampling, or reject unsupported parameters.
- Use structured messages that carry errors and cancellation.
- Decode streamed text incrementally.

**Done when.** A second chat turn processes only new tokens and matches a full reprocess, and a disconnect frees the engine promptly.

### 10. Use R9700-1 for trunk work, then add MTP

**Problem.** R9700-1 is busy 8.5% of the token while R9700-0 runs the whole trunk.

**Change.**
- Move the head or some trunk blocks to R9700-1, trading places with experts because both cards are full.
- Coordinate this with the new placement from item 5.
- Then try the model's depth-3 MTP for speculative decoding.

**Constraint.** MTP needs 6.07 GiB and Halo has about 4.85 GiB left in its budget, so space must be freed first. Draft acceptance means nothing until item 1 is fixed.

**Done when.** The split trunk beats the single-GPU trunk, and MTP raises tok/s with output identical to greedy decoding.

## Open risk: peer transfers

The current source moves expert data with `hipMemcpyPeerAsync` (`src/full_model.hip:284` and `:442`). `PLAN.md` records direct cross-device notification working in only one of six directions. The review found no result for this change. It needs its own correctness run and A/B before it becomes the baseline.

## Rules for each change

1. Change one thing at a time and A/B it against the current baseline.
2. Pass the item 2 quality gate before looking at speed.
3. Report the median and the outliers; decode has shown occasional 344-402 ms tokens.
4. Record the commit, build flags, placement file and raw log.
5. Revert changes that do not improve full-model results, and keep the record.
