# NemoChonk native engine

Runs NemoChonk Flash 422B A24B (EXL3, 3.0 bits per weight) on two Radeon AI PRO R9700 and the GPU of a Ryzen AI MAX+ 395 (Strix Halo), with an
OpenAI-compatible API and 1,048,576 positions of context. The kernels are written in HIP for exactly these GPUs (`gfx1201` and `gfx1151`).

![NemoChonk Flash 422B on two R9700 and Strix Halo: R9700-0 holds trunk, caches and drafter, R9700-1 the router, Strix Halo 12,874 of the 18,432 experts](https://github.com/BeebroxAI/nemochonk-engine/raw/master/assets/nemochonk-422b-recipe.webp)

**The 3.0-bit quantization this engine runs was made by [Mia's AI Lab](https://huggingface.co/Mia-AiLab).** Thank you! [Credits](#credits) lists everyone whose work it builds on.

The engine and the API run in one process: Python answers HTTP and calls the engine in `libnemochonk.so`, which holds the model on all three GPUs.

It was built and measured on one machine. [CONFIGURATION.md](CONFIGURATION.md) describes that machine: drivers, firmware, power, PCIe and USB4.
The placement of the experts fills all three GPUs almost completely, so it does not fit other GPUs or less memory.

## Run the release

The archive is on [GitHub](https://github.com/BeebroxAI/nemochonk-engine/releases/tag/p45) and on [Hugging Face](https://huggingface.co/BeebroxAI/nemochonk-engine/tree/main/release).

Needs:

- the GPUs above: two R9700 with 32 GB each, and Strix Halo with 128 GB of RAM of which the GPU may use 108 GiB (`ttm.pages_limit`, see [CONFIGURATION.md](CONFIGURATION.md#kernel-options))
- the R9700s as HIP devices 0 and 1, Strix Halo as device 2
- Linux x86-64 with the `amdgpu` kernel driver, glibc 2.38 or newer and libstdc++ of GCC 13.2 or newer
- read and write access to `/dev/kfd` and `/dev/dri/renderD*`
- an unlimited `ulimit -l`: 2.8 GB of the model stay locked in RAM
- the model files, 164 GiB

ROCm and Python are in the archive and need no installation.

```bash
sha256sum -c nemochonk-engine-*.tar.zst.sha256
tar --zstd -xf nemochonk-engine-*-linux-x86_64.tar.zst
cd nemochonk-engine-*-linux-x86_64
sha256sum -c --quiet SHA256SUMS
export NEMO_MODEL_DIR=~/models/nemochonk-full
python/bin/python3.12 -I scripts/check_checkpoint.py --fetch
./nemochonk --host 127.0.0.1 --port 8735
```

`/health` reports `"model_loaded": true` when the model is ready.

```bash
curl http://127.0.0.1:8735/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "nemochonk-native", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 200}'
```

SIGTERM or Ctrl+C cancels the running requests, frees the GPUs and ends the process.

| Setting | Default | Meaning |
|---|---|---|
| `--host` | `0.0.0.0` | address to listen on. There is no login, so use `127.0.0.1` outside a trusted network |
| `--port` | `8731` | port |
| `NEMO_MODEL_DIR` | `~/models/nemochonk-full` | folder of the model files |
| `NEMO_MAX_SEQ` | `1048576` | positions that the two chats share |

Only one program may use the GPUs at a time. The engine holds `/var/tmp/nemochonk-gpu.lock`; a second one waits for it.

### Model files

The model needs 39 files, all from Hugging Face. `scripts/checkpoint.sha256` lists their hashes and `scripts/check_checkpoint.py` compares them.

| Files | Source |
|---|---|
| 36 base shards, `model-mtp.safetensors`, `tokenizer.json` | [BeebroxAI/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw](https://huggingface.co/BeebroxAI/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw), our copy of the quantization by [Mia-AiLab](https://huggingface.co/Mia-AiLab) |
| `head-mtp.safetensors` | [jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold](https://huggingface.co/jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold) |

`scripts/check_checkpoint.py --fetch` downloads all missing files, 176 GB in total.
The 3.0-bit quantization was made by Mia's AI Lab. Their page for it no longer opened on 24 December 2026, so we uploaded our copy, unchanged.
Other 3.0-bit versions, such as [raulwesche/NemoChonk-Flash-422B-A24B-EXL3-3.0bpw](https://huggingface.co/raulwesche/NemoChonk-Flash-422B-A24B-EXL3-3.0bpw), are split differently and do not work with this manifest.

The base model is [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) by Mistral AI, under the
[Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/main/LICENSE.md). The EXL3 format is from [ExLlamaV3](https://github.com/turboderp-org/exllamav3) by turboderp.
No model files are part of this repository or its releases.

## API

`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/status`, `/health`, `/slots` and `/metrics`.

- Two requests run at a time, more wait. Text only.
- `reasoning_effort` is `none`, `low`, `high` (default) or `max`. Reasoning comes back as `reasoning_content`, tool calls as `tool_calls`.
- Decoding is greedy unless `temperature` is above 0. `top_p`, `min_p` and `seed` work; unsupported parameters such as `stop` return status 400.
- A follow-up request reuses the tokens it shares with earlier ones.
- Without `max_tokens`, an answer ends after 32,768 tokens.
- Beyond about 260,000 tokens the model starts to mix up facts.

[deploy/dashboard/README.md](https://github.com/BeebroxAI/nemochonk-engine/blob/master/deploy/dashboard/README.md) has the details.

## Speed

Measured on the machine in [CONFIGURATION.md](CONFIGURATION.md) at 1,048,576 positions with drafting on:

| | |
|---|---:|
| Loading the model | 80 s |
| One chat, mean of 69 answers | 17.1 ms per token |
| One chat, tokens per second | 55 |
| Two chats together, tokens per second | 71 |
| Prompt of 8,192 tokens, after a minute of rest | 7.0 to 7.2 s |
| Prompt of 8,192 tokens, after several others without a pause | 8.0 to 8.5 s |
| Prompt of 1,048,400 tokens (older build) | 1,585 s, then 35 ms per token |

[OPTIMIZATION.md](https://github.com/BeebroxAI/nemochonk-engine/blob/master/OPTIMIZATION.md) records how each figure was measured, what made the engine faster and what did not.

![Measured results: 55.1 tokens per second with one chat, 71.1 with two, 8,192 prompt tokens in 7.0 to 7.2 s, HumanEval 163 of 164, recall by context length](https://github.com/BeebroxAI/nemochonk-engine/raw/master/assets/nemochonk-422b-results.webp)

## HumanEval

163 of 164 tasks passed (99.4%) in one run on 24 December 2026 with build P42: first sample per task, no retries.

- HumanEvalSweep from `ciru-ai/benchmarks` at `3968572`, preset `mistral-5-flash`: temperature 1.0, `min_p` 0.005, `reasoning_effort` `low`, at most 8,192 output tokens
- 56,105 output tokens in 937.8 s, thinking included, two requests at a time
- HumanEval/145 failed: the model was still reasoning at the token limit and gave no answer

[results/humaneval-p42.json](https://github.com/BeebroxAI/nemochonk-engine/blob/master/results/humaneval-p42.json) has every request, answer and verdict.
The run was not repeated on P45, which gave the same logits and answers as P42 in the comparison of both builds.

## Example: a pagoda from one prompt

The model wrote and tested this three.js scene in a coding agent, on build P42: 76 turns, 79 tool calls, 101,275 output tokens, 51 minutes.
The result is one HTML file of 1,184 lines, [examples/pagoda.html](https://github.com/BeebroxAI/nemochonk-engine/blob/master/examples/pagoda.html); it loads three.js from the internet. The picture shows its unedited first frame with lettering and logos on top.

![The pagoda scene "Last Light": a white four-tier pagoda in front of the moon, with cherry trees, a red gate and a bridge over a pond](https://github.com/BeebroxAI/nemochonk-engine/raw/master/assets/nemochonk-422b-pagoda.webp)

## Build

The build uses its own ROCm SDK in `toolchain/`, which is not in git: TheRock commit `b324869fb3116353ac7eec5e6926aa3d452ac987` (ROCm 10.1.0, HIP 7.16.26385,
clang 24.0.0git `d6f6cb69`) in `toolchain/rocm-python/`, and the Fedora libstdc++ 16 and glibc in `toolchain/sysroot/`.

```bash
python3 scripts/build_native.py libnemochonk.so full_model
python3 scripts/package_runtime.py VERSION PYTHON_FOLDER SITE_PACKAGES OUTPUT_FOLDER
```

`full_model` is the same engine as a program of its own, for tests and measurements. `scripts/quality_gate.py` checks it against reference logits and a recall test.

## Credits

- [Mia's AI Lab](https://huggingface.co/Mia-AiLab) ([@MiaAI_lab](https://x.com/MiaAI_lab)): the 3.0-bit EXL3 quantization, the 36 base shards and the MTP block that this engine runs
- [turboderp](https://github.com/turboderp-org/exllamav3): the EXL3 format and ExLlamaV3
- [jayleaton](https://huggingface.co/jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold): the drafter head
- [mrfakename](https://huggingface.co/mrfakename/NemoChonk-Flash-422B-A24B-Preview-HF): the chat template
- [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview): the base model

## Licence

The engine is under the [Apache License 2.0](LICENSE). [NOTICE](NOTICE) lists the parts that are not: the chat template, which is under Mistral's licence, and the HumanEval tasks.
The release also contains Python, ROCm and other libraries; their licences and sources are in `licenses/` of the archive (`deploy/licenses/` here).
