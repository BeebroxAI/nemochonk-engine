#!/usr/bin/env python3
"""Live acceptance checks for the resident OpenAI-compatible server."""
import json
import os
import time
import urllib.error
import urllib.request

BASE = f"http://127.0.0.1:{os.environ.get('NEMO_PORT', '8735')}"


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as response:
        if response.headers.get_content_type() == "text/event-stream":
            chunks = []
            for raw in response:
                line = raw.decode().strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    chunks.append(json.loads(line[6:]))
            return chunks, time.monotonic() - started
        return json.load(response), time.monotonic() - started


def chat(text, tokens=3, stream=False):
    return request("/v1/chat/completions", {
        "model": "nemochonk-native", "messages": [{"role": "user", "content": text}],
        "max_tokens": tokens, "stream": stream,
    })


def main():
    models, _ = request("/v1/models")
    assert models["data"][0]["id"] == "nemochonk-native"
    assert models["data"][0]["max_model_len"] == 1048576
    first, first_s = chat("The capital of France is")
    assert first["usage"]["completion_tokens"] == 3
    assert first["created"] > 1_700_000_000
    assert first["choices"][0]["finish_reason"] in ("length", "stop")
    repeat, repeat_s = chat("The capital of France is")
    assert repeat["choices"][0]["message"] == first["choices"][0]["message"], "state leaked between identical requests"
    stream, stream_s = chat("Name one color.", tokens=3, stream=True)
    deltas = [chunk for chunk in stream if chunk.get("choices")]
    assert deltas and deltas[-1]["usage"]["completion_tokens"] == 3
    try:
        chat("bad request", tokens=0)
        raise AssertionError("max_tokens=0 was accepted")
    except urllib.error.HTTPError as error:
        assert error.code == 400
    report = {
        "model": models["data"][0],
        "first": first, "first_seconds": first_s,
        "repeat_seconds": repeat_s, "repeat_deterministic": True,
        "stream_events": len(stream), "stream_seconds": stream_s,
        "invalid_max_tokens_status": 400,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
