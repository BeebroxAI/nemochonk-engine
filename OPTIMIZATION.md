# NemoChonk native engine: performance record

Decode went from 698 ms to 17.1 ms per token (mean). Prefill of 8,192 tokens went from 6.9–7.3 ms per token in calls of 32 to 0.84 ms in overlapping calls of 1,024, which the service uses.
Times are medians unless marked as means, on the full model, with the control run before and after each candidate, one GPU job at a time.
Raw results are not in git. `bench/launches/`, `bench/long/`, `bench/p1p2/` and `bench/p3/` to `bench/p45/` are in this folder on bosgame2, all other `bench/` folders named here are in `~/Projects/nemochonk-engine-balance/bench/`.

## Decode

| Change | Before, ms/token | After, ms/token | Record |
|---|---:|---:|---|
| First native engine | — | 698.0 | `full/decode-baseline.json` |
| Experts of each layer spread over the GPUs by measured use (`capped-halo2`) | 168.2 | 120.6 | `bench/placement/` |
| EXL3 kernel with the tile reduction split over all threads | 117.9 | 40.4 | `bench/split/` |
| Kernel fusions and row-wise DSA work | 40.4 | 38.5 | `bench/fuse/`, `bench/rows/` |
| Activation inside the expert kernel, then one batched launch for the selected experts | 38.6 | 35.0–35.1 | `bench/batch/` |
| Trunk fusions | 35.1 | 34.2–34.3 | `bench/trunk/` |
| Routing passed between GPUs through pinned host memory and GPU events | 34.6 | 30.7 | `bench/events/` |
| Router moved to R9700-1, experts placed again (`r1-lesshalo`) | 30.7 | 28.1 | `bench/router/` |
| Drafting with the model's MTP layer, one token ahead, 256 of its 512 experts (means) | 28.5 | 22.4 | `bench/mtp/` |
| GDP state kept in registers for the whole call, one thread per state row (means) | 22.3–22.4 | 20.5 | `bench/p1p2/` |
| Experts prepared while the router still computes their input, at 1,048,576 positions (means) | 20.76–20.90 | 20.32–20.37 | `bench/p31/` |
| EXL3 weights decoded in packed pairs (means, 69 answers) | 20.21–20.28 | 20.01–20.03 | `bench/p37/` |
| Router inputs read first, next token picked in 64 groups, products of one input launched together (means, 69 answers) | 19.98–20.01 | 19.11 | `bench/p40/` |
| Faster kernels for the router's gate and its choice of experts (means, 69 answers) | 19.03–19.09 | 18.65 | `bench/p41/` |
| Output matrix split over both R9700s (means, 69 answers) | 18.62–18.68 | 17.63 | `bench/p42/` |
| Strix Halo's expert queue woken shortly before its experts are known (means, 69 answers) | 17.58–17.66 | 17.08–17.10 | `bench/p44/` |

The step from 698 to 168 ms predates these records and is not broken down here.

- The host still waits once per MoE block, for the routes. It needs them to pick the experts to launch.
- Direct peer copies are not used: they report success but copy zeros in most directions between these GPUs.
- Expert outputs are summed in route order, so the output does not depend on the placement.

Calls per output token, counted over 65 tokens with a shim around the HIP library (`bench/launches/`). The first engine here is commit `5dc5a3d`.
The shim adds a little time, so take speeds from the table above.

| Per output token | Commit `5dc5a3d` | Now, no drafting | Now, drafting |
|---|---:|---:|---:|
| Kernel launches | 6,432 | 2,581 | 1,415 |
| ms inside `hipLaunchKernel`, all threads | 11.2 | 3.5 | 1.9 |
| `hipMalloc` | 1,440 | 0 | 0 |
| `hipMemcpyAsync` | 445 | 1 | 1.55 |
| `hipStreamSynchronize` | 157 | 1 | 1.52 |
| `hipEventSynchronize` | 0 | 36 | 18.6 |

### Drafting

The MTP layer guesses the token after next, and the model processes both tokens in one step. A guess counts only if the model
then picks that very token, so the output is the same with and without drafting, also when sampling. About 1.7 tokens come out of each step.

- The drafter runs on R9700-0. Experts missing from the manifest are never routed to; that lowers the hit rate a little, not the correctness.
- The drafter's experts are EXL3 with 2 bits (first projection) and 1.5 bits (second), 4.63 instead of 11.16 MiB each. They come from `head-mtp.safetensors` of `jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold`, which `scripts/check_checkpoint.py --fetch` downloads. The installed manifest loads 256 of 512.
- `scripts/draft_experts.json` orders them by use. `--draft-experts` of `scripts/build_full_manifest.py` sets how many are loaded; 256 instead of 512 free another 1,184 MiB on R9700-0.
- A manifest without the drafter turns drafting off, as do `DRAFT=0` and `PREFILL_BATCH=1`.
- Binary and manifest belong together: a manifest from before the EXL3 drafter experts does not work for drafting with this build.
- With drafting an answer takes 21.0 ms per token, without it 26.7 (means over six kinds of prompt at temperature 0 and 1, `bench/draft-value/`). A step takes 35.0 ms with a draft and 26.7 without. At temperature 0 the model takes 83% of the drafts when it copies text, 63 to 66% in prose and code.
- Accepted tokens arrive together with the one before. Compare mean times, not medians.
- The build with drafting and the 3-token expert kernel together decodes at 22.3 to 22.4 ms per token (`bench/final/`), and at 20.5 ms with the GDP state change (`bench/p1p2/`).
- Single gaps of 100 to 420 ms show up in most runs with drafting. The cause is not known.

## Prefill

`PREFILL_BATCH` sets the most tokens per call (1–1,024, default 1,024), `PREFILL_LANES` how many calls overlap (default 2).
A call never crosses position 2,048, where DSA starts to select.

Calls of fewer than 8 tokens run the same kernels as a single token and give the same bits. Longer calls use matrix instructions, which add in
another order, so their last bits differ. Only the index scores of DSA use the matrix kernel at every call size. Lanes do not change the bits (2,116 rows of logits, six runs with two lanes against one lane, `bench/p17/long-bits.log`).

Between P10 and P17 overlapping calls could choose wrong experts: `route_top10_fast` works in one wave but was launched with two, and the second
could clear the list of chosen experts late. In a checksum test 17 of 20 prompts of 2,100 tokens were wrong; with one wave 0 of 200 were.
A single run can pass by chance, so repeat any check of overlapping calls.

Up to P17 the index caches of DSA were scaled by the largest of the first 32 values instead of all 128, so larger values were cut off. This affects
contexts over 2,048 tokens. `cache_index_k` and `cache_index_q` work in one wave and must be launched with 32 threads. With the fix, rows up to
position 2,048 keep their bits. Later text is predicted about equally well (loss -0.0009 over 12,285 positions, standard error at least 0.0007) and
speed is the same (`bench/p18/`).

8,192 tokens of technical text, each row on top of the one before:

| Change | Tokens per call, lanes | Context size | Seconds | Tokens/s | Record |
|---|---|---:|---:|---:|---|
| Before, as the service ran it | 32, 1 | 8,704 | 56.2–59.7 | 137–146 | `bench/p3/base-32*` |
| Before, larger calls | 64, 1 | 8,704 | 51.6–51.8 | 158–159 | `bench/p3/` |
| Matrix instructions for EXL3 and dense products | 64, 1 | 8,704 | 37.9 | 216 | `bench/p3/` |
| Matrix instructions for DSA scores and attention | 64, 1 | 8,704 | 31.8 | 258 | `bench/p6/` |
| Longer calls | 512, 1 | 8,704 | 17.0 | 482 | `bench/p8/` |
| BF16 between the GPUs, overlapping calls | 512, 2 | 8,704 | 10.0 | 820 | `bench/p10/` |
| Longer calls | 1,024, 2 | 8,704 | 8.70 | 941 | `bench/p11/` |
| The same at the context size of the service, `relieved` placement | 1,024, 2 | 32,768 | 8.72 | 940 | `bench/p12/` |
| GDP state kernel: token values in shared memory, prefetch; expert choice launched with one wave | 1,024, 2 | 32,768 | 8.05–8.12 | 1,009–1,018 | `bench/p17/` |

At 1,048,576 positions, each request started at the same temperature of Strix Halo, mean of the requests after the first:

| Change | Seconds | Tokens/s | Record |
|---|---:|---:|---|
| Before | 8.01–8.15 | 1,005–1,023 | `bench/cool/` |
| Block inputs that the trunk reads again stay in the memory of R9700-0 | 7.81 | 1,049 | `bench/cool/` |
| Expert outputs collected in the memory of R9700-1 before they are summed | 7.28–7.41 | 1,106–1,125 | `bench/cool/`, `bench/p30/` |
| GDP state update of calls of 64 tokens or more in two stages | 7.11–7.20 | 1,138–1,152 | `bench/p30/` |
| EXL3 weights decoded in packed pairs | 6.93–6.98 | 1,174–1,182 | `bench/p37/` |
| Products of one input launched together | 6.91–6.92 | 1,184–1,186 | `bench/p40/` |

The build of `bench/p44/` takes 6.94–6.95 s, against 7.13–7.15 s for the build before it in the same run. That build took 6.93–6.94 s on the day before,
so compare only within a run. Why it was slower this time is not known.

The two-stage update rounds differently, so prompts no longer give the bits of the old build. Over 18,429 positions the text is predicted equally well
(loss +0.00003, standard error 0.0005). Through the service, 8,192 tokens take 7.06–7.13 s after a minute of rest. Under prompts without a pause Strix Halo's
power drops after about 30 s: the first three take 7.19–7.49 s, the next two 8.47 and 8.60 s (`bench/p40/live-cool.json`).
The installed build of `bench/p45/` behaves the same: 7.18 s after a minute of rest, then 7.45, 7.25, 8.05, 8.12 and 8.45 s without a pause.

Two chats of 523,288 tokens each, read together, give their first tokens after 1,253 and 1,261 s. At least 102 MiB stayed free on R9700-0 and 137 MiB
on R9700-1 (`bench/p31/final/`).

A third lane gives nothing at 1,024 tokens (8.68 s) and takes 88 MiB more on R9700-0. A request can only be cancelled between calls.

Against the reference logits (28 positions, `bench/p11/reference.jsonl`), calls of 512 and 1,024 are no worse than the old build:

| | Old build, 32 | New build, 512 and 1,024 |
|---|---:|---:|
| Largest error | 3.70 | 3.02 |
| Mean KL divergence | 0.0092 | 0.0052 |
| Same first choice | 25 of 28 | 25 of 28 |

### EXL3 experts in the drafter

Six prompts at temperature 0 and 1 (`bench/p23/accept.json`) and the chat speed test (`bench/p23/ab.json`). The two values of the old build are the
control runs before and after:

| | Old format, 256 experts | EXL3, 256 experts | EXL3, 512 experts |
|---|---:|---:|---:|
| Accepted drafts | 67.3%, 67.3% | 67.5% | 71.4% |
| Mean ms per token, acceptance test | 21.42, 21.46 | 21.52 | 20.99 |
| Mean ms per token, chat speed test | 20.17, 20.31 | 20.29 | 20.09 |
| R9700-0 memory used, MiB | 29,381 | 27,709 | 28,893 |

The model itself keeps its bits (2,064 rows of logits), and the text at temperature 0 is the same in all runs.

### Long contexts

DSA chooses 2,048 positions per token. Above 32,768 positions (`TOPK_ALONE`) the choice is now split into tiles over the whole GPU, with the same
result as a full sort. The index scores before it use the matrix kernel in every call. Microseconds per call for one token, R9700-0
(choice: `bench/p20/topk_test.log`; scores: a single run of the kernel test at these sizes, its log was not kept):

| Positions | Choice, before | Choice, in tiles | Scores, before | Scores, matrix kernel |
|---:|---:|---:|---:|---:|
| 131,072 | 541 | 179 | 1,400 | 17 |
| 524,288 | 2,044 | 153 | 5,408 | 105 |
| 1,048,576 | 3,898 | 172 | 10,604 | 239 |

The tiles change no bits (40,016 rows of logits, `bench/p20/p19-bits-40000.log`). The matrix kernel changes the last bits of the scores, but not one of
18,432 rows of logits (`bench/p20/likelihood.log`).

Mean ms per generated token behind a long prompt, without drafting (`bench/p20/long-decode.json`; two values are the control runs before and after):

| Prompt tokens | Before | In tiles | And matrix scores |
|---:|---:|---:|---:|
| 2,500 | 29.93, 30.01 | 30.01 | 29.73 |
| 8,000 | 31.41, 31.51 | 31.53 | 30.64 |
| 30,000 | 34.83, 34.90 | 34.96 | 31.68 |
| 40,000 | 36.61, 36.74 | 37.14 | 32.53 |

Chat speed (20.09, 20.12, 20.13 ms) and the time for 8,192 tokens (7.99–8.10 s) did not change.

The token table (2,816 MiB) is in locked ordinary RAM instead of on R9700-0. The CPU copies the rows that a call needs. At a context of 49,152
R9700-0 uses 29,519 instead of 32,336 MiB. No bit of 8,208 rows of logits changed (`bench/p21/bits-8192.log`). An 8,192-token prompt takes 7.99 and
8.11 s, against 8.08 s twice before.

The drafter keeps only its last 32,768 positions, so its cache no longer grows with the context. Text and numbers of drafted and accepted tokens
are the same up to prompts of 40,000 tokens (`bench/p21/draft.json`). With both changes an 8,192-token prompt takes 8.10 s twice, and chat 20.15 ms
per token against 20.11 and 20.13 ms in the control runs.

### 1,048,576 positions and two chats

The service holds 1,048,576 positions, all caches on R9700-0. Two chats share them. While both write their answers, they share every call of the model.
Otherwise they take turns: a prompt gives up its turn after the calls already begun. Each chat has its own recurrent state, snapshots and drafter cache. One chat alone can use all positions.
Room comes from 3,360 MiB of rarely used experts that leave R9700-0 (placement `m1m-256`) and from 256 instead of 512 drafter experts. One run each (`bench/long/m1m/`):

| | 32,768 positions, before and after | 1,048,576 positions |
|---|---:|---:|
| 8,192 tokens, seconds | 8.11, 8.14 | 8.19 |
| Chat, mean ms per token | 19.92, 19.94 | 20.59 |
| Free on R9700-0, MiB | — | 151 |

- A prompt of 1,048,400 tokens takes 1,585 s, with 35 ms per token behind it.
- A 7,221-token prompt gives its first text after 11.9 s beside a running chat, 8.1 s alone.

Two answers at a time, in turns and in shared calls (`bench/p34/two_speed.json`):

| | In turns | Shared calls |
|---|---:|---:|
| Two chats together, tokens/s | 48.0 | 58.8 |
| One chat alone, tokens/s | 46.7 | 46.5 |

The text is the same in all 9 comparisons, and 3,016 rows of logits keep their bits.
With the decode changes up to `bench/p44/` it is 71.1 tokens/s together and 55.1 alone, against 69.8 and 53.8 in the same run without the last one. Text and logits stay the same.

Behind two prompts of 523,288 tokens one chat alone takes 35.4 and 36.0 ms per token, both together 59.6 and 60.3 ms each (`bench/p34/final/`).
8,192-token prompts take 7.06 to 7.10 s, against 7.07 to 7.08 s before the change. At least 166 MiB stayed free on R9700-0 and 137 MiB on R9700-1.

Three codes hidden in a text and asked for in a fixed order, 40 answers at temperature 1 (`bench/long/state/`):

| Prompt tokens | 8,192 to 131,072 | 262,144 | 523,500 |
|---|---:|---:|---:|
| All right | 40 | 36 | 7 |

No engine error was found behind this. At 523,500 tokens every block was calculated again on the CPU in seven windows of 257 tokens, from the engine's own state and inputs.
Blocks, recurrent state and stored keys and values are as close to that reference as at 32,000 tokens, no stored row changed later, and the reference also prefers a wrong
first token (`bench/long/windows/`). The reference uses the same weights and the same reading of the formulas, so it cannot show an error in those.

### Earlier batch sizes

The old kernels gave the same bits at every size. With them:

| Batch | 32 tokens | 128 | 512 | 2,048 | 4,096 |
|---:|---:|---:|---:|---:|---:|
| 1 | 33.3 | 32.8 | 33.0 | 34.2 | 35.8 |
| 8 | 11.8 | 11.8 | 11.9 | 12.1 | 12.2 |
| 16 | 10.2 | 9.9 | 10.0 | 10.5 | 10.2 |
| 32 | 8.8 | 8.8 | 8.7 | 8.7 | 8.8 |
| 64 | 8.7 | 7.8 | 8.0 | 7.8 | 7.9 |

Milliseconds per token by prompt length, from `bench/prefill/lengths-*.json`.

- Part of the gain is that tokens share experts: 360 distinct experts per token at batch 1, 110 at 32, 80 at 64.

The table predates the router move, the EXL3 chunk for 3 vectors and the GDP state change below. That chunk cuts a 3-token step from 53.6 to 45.3 ms
and batch 32 by about 2%, with the same bits; steps of 5 tokens did not change (`bench/three/`).

With prefix reuse (`reuse=1`, on by default in the server) only the new tokens of a conversation are processed.
A repeated 315-token prompt gives its first token after 0.045 s instead of 2.65 s (`bench/server/session.json`).

### GDP state

The state kernel read and wrote its whole state for every token. It now holds one row per thread in registers and fuses each
update with the next dot product. The order of the arithmetic is the same, and so are the bits (`tests/gdp_ab.hip`, and the logits of 28 and 616 tokens).

| Prompt tokens | Batch 32, before | Batch 32, after | Batch 64, before | Batch 64, after |
|---:|---:|---:|---:|---:|
| 512 | 8.4 | 7.4 | 7.6 | 6.7 |
| 2,048 | 8.5 | 7.5 | 7.7 | 6.7 |
| 4,096 | 8.6 | 7.5 | 7.8–7.9 | 6.8 |

Milliseconds per token, from `bench/p1p2/p1-prefill-*.json`.

On the R9700s the kernel now also prepares the values of each token in shared memory and prefetches the inputs of later tokens, again with the same bits.
A call of 1,024 tokens went from 6.97 to 4.37 ms (`tests/gdp_ab.hip`, `bench/p17/gdp-ab.log`). `s_prefetch_data` counts in units of 128 bytes on gfx1201;
a length that reaches past the end of the buffer crashes the GPU.

## Placement

The two R9700s are equally fast. Strix Halo is slower and its memory is host RAM, so it gets the least used experts.

Experts per token, counted on held-out routes. `mtp256` is the previous placement, `even` the current one:

| Device | Document prompts, `mtp256` | Document prompts, `even` | Chat answers, `mtp256` | Chat answers, `even` | GiB used / limit |
|---|---:|---:|---:|---:|---:|
| R9700-0, also runs the trunk and the drafter | 49.6 | 32.3 | 42.9 | 39.8 | 30.49 / 30.5 |
| R9700-1, also runs the router | 129.8 | 178.7 | 201.6 | 178.8 | 30.50 / 30.5 |
| Strix Halo | 180.6 | 148.9 | 115.5 | 141.4 | 96.43 / 96.6 |

`mtp256` was fitted on chats only. `even` is refitted on prompts and answers of chats and documents, and counts that tokens of one call share experts.
It moves 4,770 of 18,432 experts. Logits have the same bits, both gates pass. ms per token with the GDP state change, control before and after (`bench/p1p2/p2-*`):

| | `mtp256` | `even` | `mtp256` again |
|---|---:|---:|---:|
| Decode, mean | 20.64 | 20.51 | 20.57 |
| Technical text, 2,048 tokens | 7.46 | 7.25 | 7.48 |
| Held-out documents, 4,096 tokens | 6.81 | 6.45 | 6.83 |
| Chat prompts of 26 to 37 tokens, median | 6.15 | 6.91 | 6.11 |

- Documents are read about 5% faster. Short chat prompts take about 0.02 s longer each. Decode does not change noticeably.
- Held-out documents at 2,048 tokens are not settled: `even` took 8.10, 9.16 and 6.47 ms per token, `mtp256` 7.98, 6.83, 6.82 and 6.85. The slow runs (2 of 3 against 1 of 4) lost 2.4 to 5.5 s for an unknown reason. Too few runs to say whether `even` makes this more likely.
- The manifest decides which GPU runs the router: the one that holds `gate.weight`.

`relieved` came next: `even` with the 64 least used experts (506 MiB, 0.034% of recorded uses) moved from R9700-0 to R9700-1.
With `even`, calls of 1,024 leave only 10 MiB free on R9700-0 at a context of 32,768 and take 9.38 s for 8,192 tokens; `relieved` leaves 428 MiB.
The table and these figures are from before the EXL3 drafter experts.

Then came `m1m-256`: `relieved` with another 425 rarely used experts moved off R9700-0, 37 to R9700-1 and 388 to Strix Halo.
About 1% of the recorded expert uses move to Strix Halo.

The installed placement is `m1m-256` with the output matrix cut by columns, one half on each R9700 (`--split-output`, device `0,1` in the manifest).
In exchange 67 rarely used experts moved from R9700-1 to R9700-0. On held-out recordings they add 1.67% (chat) and 1.38% (prompts) to the expert work there.
Prompts of 8,192 tokens take as long as before: 6.93–6.94 s against 6.90–6.92 s. Programs from before `bench/p42/` cannot use this manifest.

`scripts/fit_placement.py` refits a placement from routes of `scripts/capture_routes.py`; `scripts/build_full_manifest.py --owners` turns it into a manifest.
Its result differs from the installed `even` in 4 experts, because the installed one comes from a run that was stopped earlier.

## Tried and not adopted

- EXL3 kernel built with another compiler: the HIP kernel stays, it was faster overall (`bench/other-compiler/`).
- `halo1` placement: 122.5 ms against 120.6 ms for `capped-halo2`.
- GDP state update in blocks of tokens: correct, but slower than the kernel above (`bench/p9/`).
- PCIe copies on their own stream: 9.53 s against 8.72 s for 8,192 tokens, cause unknown (`bench/p13/`).
- Expert groups built by counting instead of sorting: no gain (`bench/p15/`).
- Swapping often used experts of Strix Halo for less used ones of the R9700s: 8.64 s for half of them, 9.00 s for all. Both changed output bits. That was measured with the wrong expert choice above, so the half swap needs another test.
- 128 instead of 256 experts for the drafter: 23.2 ms against 22.4 ms.
- Trunk products of a GDP block split over both R9700s (kernels only, not in the engine): 1 token 212 → 145 µs, 2 tokens 222 → 154 µs, but 4 tokens 307 → 371 µs and 1,024 tokens 7,288 → 9,039 µs. It could help chat only (`bench/split/` in this folder, not the older one named above).
- CPU polling for the expert routes instead of waiting for the event: chat 20.05 and 19.91 ms against 20.21 and 20.08 ms, within the spread, for a busy core (`bench/p24/`).
- Product lists read by Strix Halo straight from shared host memory instead of from a copy: 8,192 tokens in 17.7 s against 7.1 s, chat 20.90 and 21.30 ms against 20.32 and 20.37 ms (`bench/p31/`).
- Expert inputs copied into the memory of the second R9700 instead of read over PCIe: 8,192 tokens in 7.05 s with and without it, bits equal (`bench/p33/`, with the patch).
- A placement refitted from `m1m-256`: calculated only, at best 0.15 ms per chat token, with 8% more expert time in prompts.
- 512 drafter experts at 1,048,576 positions: 8.29 s against 8.19 s for 8,192 tokens, chat equal within 0.6%.
- `chat` placement, fitted like `even` but on chats: no better than `even` in decode mean or prefill.

## One process instead of two

The server used to start the engine as a second program and talk to it through pipes. Now it loads the same engine as a library and runs it on a thread.
Through HTTP, six fixed chats with 1,048,576 positions, in the order two, one, one, two (`bench/p45/`):

| | Two processes | One process |
|---|---:|---:|
| Loading the model, s | 80.8, 79.0 | 81.0, 79.8 |
| One chat, ms per token (mean) | 17.52, 17.62 | 17.58, 17.57 |
| Prompt of 7,221 tokens, s | 6.96, 8.01 | 6.98, 6.98 |
| Two chats together, tokens/s | 72.9, 71.6 | 72.7, 72.7 |

The speed is the same, and so are all texts. Why one of the prompts took 8.01 s is not known. These chats are not the 69 answers used elsewhere, so compare only within the table.

## Not tried in the engine yet

Trunk products (`matrix_dot`) in tiles of 4x2 instead of the present layout, same bits. Only the kernel was measured, on R9700-0 (`bench/p44/r9700.log`):

| Shape | Now, ms | 4x2 tiles, ms | Change |
|---|---:|---:|---:|
| 5632x5120 | 0.248 | 0.195 | -21.4% |
| 5632x7680 | 0.350 | 0.290 | -17.1% |
| 5632x15360 | 0.703 | 0.587 | -16.5% |
| 8192x5632 | 0.394 | 0.305 | -22.6% |
| 22528x5632 | 1.048 | 0.857 | -18.3% |

## Rules for each change

1. Change one thing at a time.
2. Compare logits by bits with the previous build (28 tokens, and 2,100 for changes to long calls). A change that alters bits has to pass the oracle on its own.
3. Pass both gates of `scripts/quality_gate.py`: `--oracle` and `--recall-tokens 2300`.
4. Only then measure with `scripts/ab_decode.py --generate 128`, control before and after. Look at the stalls it lists before comparing means.
5. Revert what does not improve the full model, and keep the record.

Every run on the GPUs holds `flock /var/tmp/nemochonk-gpu.lock`. Two models at once do not fit and have already caused a reboot.

## Reproduce

```bash
python3 scripts/build_native.py full_model
python3 scripts/ab_decode.py --generate 128 --run old=OLD_BINARY,MANIFEST --run new=NEW_BINARY,MANIFEST --run old2=OLD_BINARY,MANIFEST --output ab.json
python3 scripts/measure_prefill.py --binary BINARY --manifest MANIFEST --lengths 128,512,2048 --max-seq 4608 --output prefill.json
# Placement
python3 scripts/capture_routes.py --output routes/chat
python3 scripts/capture_routes.py --prompts DOCUMENTS.json --output routes/documents
python3 scripts/fit_placement.py --start full/placement.json --chat routes/chat --documents routes/documents --output owners.json
python3 scripts/build_full_manifest.py CHECKPOINT --router-device 1 --card-gib 31.3 --halo-gib 108 --draft-experts 256 --split-output --owners owners.json --output new/full.manifest --placement new/placement.json
```

`DOCUMENTS.json` has two lists of prompts, `fit` and `heldout`. Ours had 26 and 12: excerpts of Wikipedia articles, source code and documentation, each after a question.
They are other people's texts, so the file is not in this repository.
