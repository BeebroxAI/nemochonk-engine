# Experiment ledger

## 2026-12-21: bring-up constraints

- Halogen remains resident. Do not stop it or allocate large unified-memory buffers.
- Host toolchain is unchanged. Builds use a separate container from the existing Halogen image.
- Real layer-5 weights: 4,151 tensors and 4,378,296,910 data bytes, selectively fetched from checkpoint shard 1.
- All 512 experts are split across the R9700 pair; the highest-ranked expert selected by native routing is duplicated on Halo to exercise the third device.

## Completed host work

- Independent NumPy oracle: PASS; native route [16, 93, 172, 148, 454, 67, 113, 44, 428, 304], expert 16 on Halo.
- Numerical primitive tests: Hadamard, wrapped windows, FP8 edges and codebook PASS.
- gfx1201 + gfx1151 builds: EXL3 test, native block and topology executables PASS.
- Host-local ROCm 10.1.0 SDK copied from the existing image; no host compiler or server installation changed.

## Device results after authorized KFD-recovery reboot

- Streaming read: R9700-0 632.368 GB/s, R9700-1 635.396 GB/s, Halo 236.752 GB/s.
- All six peer-access directions enable. Peer copies are slow: 16 MiB at approximately 5.8–7.1 GB/s; 6 KiB copies cost 7.8–24.6 us depending on direction.
- Direct system-flag notification passed only R9700-1 -> R9700-0 (94.825 us); the other five bounded checks failed. Host-staged transport is therefore the validated baseline.
- EXL3 256x256 R9700 test: PASS, max absolute error 4.05312e-06.
- Three-device position-zero block: PASS on all ten output tensors. Overall max absolute error 0.0009765625, RMS 6.3432e-06, max scaled error 0.1609 against the 0.002 + 3% tolerance.
- Native routes are [16, 93, 172, 148, 454, 67, 113, 44, 428, 304]; expert 16 executes on Halo.
- Three milestone steps: 17.286, 11.198 and 12.374 ms; median 12.374 ms for one block. This is not a full-model token/s number.

## General sequence and full block results

- Six-token indexed DSA: exact top-k at every position; bit-exact attention output; corrected indexer epsilon 1e-6 and top-k capacity 2048.
- Real dense FFN (22,528-wide): PASS, max scaled error 0.2290.
- Three-token GDP+dense block: recurrent core max scaled error 0.00033, gated output 0.00371, mixer 0.00735; final streams max scaled error 0.0649. Attention-stage streams are bit-exact.
- Full shard-aware DSA+MoE block: PASS, max scaled error 0.1972.
- Mixer-only GDP control path executes successfully.
- Actual checkpoint has 92 sublayers, 52 blocks, 40 GDP and 12 DSA mixers, 36 MoE and 4 dense FFNs. MoE tensors are fused under the mixer prefix; dense FFNs use their own sublayer prefix.
- Full executor, placement compiler, per-device slabs, tokenizer runner and independent multi-token 52-block oracle are implemented.

## Full 52-block decode results

- Final resident plan: R9700-0 30.4978 GiB, R9700-1 30.4976 GiB, Halo 93.1531 GiB; all 112,774 selected base-model tensors load successfully.
- Independent full-model oracle: BOS 1 -> 1468; two-token sequence [1, 2599] -> 2142. Native output matches both exactly.
- Native four-token generated sample: 698.876, 697.091, 697.965 and 695.071 ms/token; median 697.965 ms = 1.4327 tok/s. Checkpoint load excluded. Sample text was `2,,2`; wider output-quality evaluation is not claimed.
- Profiled BOS token: 700.635 ms total and 666.196 ms inside blocks. MoE blocks account for 542.695 ms; GDP blocks 471.186 ms; DSA blocks 195.010 ms (categories overlap by design). Final readout/head and inter-block work account for approximately 34.439 ms.
- Correctness-first EXL3 performs hipMalloc/free and a stream synchronize per projection. MoE expert work is the dominant optimization target; host-staged latent transport and output-head time follow. Full results are in `full/decode-baseline.json`, `full/oracle.json`, `full/oracle-two-token.json` and `full/profile.log`.

## EXL3 tiled_dot optimization result

- DS41 workers evaluated shuffle, column-thread, two/four-way K blocking, decode-window hoisting and warp-column designs on gfx1151. Every candidate has raw A/B evidence and a keep/revert record under `bench/exl3-opt/ds41-*`.
- Kept `v5_window`, source SHA-256 `6f223f1069cf37c4d940c6b8e28b06367c8d872dfd6b64a6af48e4d98aaf8c14`: register accumulation, one final 16-lane shuffle reduction, two K accumulators and hoisted decode windows.
- Real-weight bosgame2 A/B passes all 12 shapes and beats the original by 3.62–5.97×. Vocabulary head: 31.2050 -> 5.8987 ms (5.29×).
- Stable native block: 12.374 -> 3.405 ms (3.63×). Matched full-model generated-token median: 697.747 -> 201.017 ms, 1.433 -> 4.974 tok/s (3.47×).
- Native block passes at max scaled error 0.027072. Two checked full-model divergences pass the FP32 near-tie rule with margins 0.3125 and 0.8125. Broader generation quality remains unresolved.
- Full evidence: `bench/exl3-opt/RESULT.md`, `experiments.jsonl`, real-weight JSONL logs and `bench/rocprof-v5-idle/token-profile.json`.

## Next stage

1. Replace per-projection allocation/synchronization with reusable workspaces and asynchronous decode queueing.
2. Parallelize router top-10; it still costs 15.043 ms in the post-change profile.
3. Persist expert workers and reduce host-staged latent transfer/event overhead.
4. Add broader sequence-level quality comparisons and adaptive MTP after the native baseline is optimized.
