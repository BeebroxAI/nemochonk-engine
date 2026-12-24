# NemoChonk native dashboard service

The resident OpenAI-compatible endpoint is `/v1` on port 8735 of bosgame2, with model ID `nemochonk-native`.
The checkpoint remains loaded between requests. Two requests run at a time; more wait. Two answers share each step of the model, a prompt and an answer take turns.

- Prompts use the chat template of [mrfakename's conversion of the model](https://huggingface.co/mrfakename/NemoChonk-Flash-422B-A24B-Preview-HF) (`scripts/chat_template.jinja`). `reasoning_effort` is `none`, `low`, `high` (default) or `max`; reasoning is returned as `reasoning_content`, tool calls as `tool_calls`.
- `chat_template_kwargs` accepts `enable_thinking`, `thinking` (true or false) and `thinking_mode` (`enabled` or `disabled`). Turning thinking off equals `reasoning_effort: "none"`.
- Decoding is greedy unless `temperature` is above 0; `top_p`, `min_p` and `seed` are supported. Unsupported parameters, such as `stop` or `frequency_penalty`, return status 400.
- A follow-up request reuses the state of the tokens it shares with earlier ones; `usage.prompt_tokens_details.cached_tokens` tells how many. This needs the assistant message sent back unchanged, including `reasoning_content`. `"cache_prompt": false` turns it off.
- The context has 1,048,576 tokens for prompt plus output (`NEMO_MAX_SEQ`). One chat can use all of it, two chats about 512k each. A chat that needs more than its half waits until the other one is idle.
- Without `max_tokens`, a request generates at most 32,768 tokens.
- Beyond about 260,000 tokens the model starts to mix up facts.
- `min_tokens` keeps generation going past an end-of-sequence token until that many tokens exist, and `ignore_eos` until `max_tokens`. The end-of-sequence token is still generated, so text after it may start a new turn; use these for speed tests only.
- Closing the connection cancels the request.
- `/metrics` has Prometheus counters under the names llama.cpp and Halogen use: tokens, times, queue, context use, cached and drafted tokens. Prompt counters change when a request ends.

## BeebroxAIDash

Open `/host/bosgame2` in the dashboard and use the deployment **NemoChonk Native · Bosgame2**.
**Load** starts the service and waits for readiness. **Offload** waits for the active request, then frees the GPUs.
Use **Showcase → bosgame2 → 8735** for browser generation. The dashboard requires at least 64 output tokens.

The deployment is the entry `bosgame2-nemochonk` in `server/llmlaunch/slots.js` of the dashboard. It controls the
systemd user service `nemochonk-native.service`, which is not started at boot. Install or update it on bosgame2 with:

```bash
cp ~/Projects/nemochonk-engine/deploy/dashboard/nemochonk-native.service ~/.config/systemd/user/
systemctl --user daemon-reload
```

The scripts control the same service; its log is in the journal:

```bash
~/Projects/nemochonk-engine/deploy/dashboard/start.sh
~/Projects/nemochonk-engine/deploy/dashboard/stop.sh
~/Projects/nemochonk-engine/scripts/test_native_server.py
journalctl --user -u nemochonk-native -f
```

## OMP

The user-level `models.yml` provider is `nemochonk-native`; select:

```text
nemochonk-native/nemochonk-native
```

A lightweight command-line test that avoids sending the coding agent's full context:

```bash
omp --model nemochonk-native/nemochonk-native \
  --system-prompt 'You are a concise test assistant.' \
  --no-tools --no-skills --no-rules --no-context-files --no-session \
  -p --max-time=600 'Reply with exactly: NEMOCHONK_OK'
```

The native path is text-only.
