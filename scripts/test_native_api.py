#!/usr/bin/env python3
import json, os, time, urllib.error, urllib.request

BASE = os.environ.get("NEMO_URL", "http://127.0.0.1:8735")

def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as response:
        return response.status, response.read()

def completion(content):
    body = {"model": "nemochonk-native", "messages": [{"role": "user", "content": content}], "max_tokens": 4}
    started = time.monotonic()
    status, raw = request("/v1/chat/completions", body)
    result = json.loads(raw)
    assert status == 200 and result["usage"]["completion_tokens"] == 4
    assert result["usage"]["prompt_tokens"] > 0 and result["created"] > 1_000_000_000
    return result, time.monotonic() - started

def main():
    status, raw = request("/v1/models")
    models = json.loads(raw)
    assert status == 200 and models["data"][0]["id"] == "nemochonk-native"
    first, first_s = completion("Return exactly: NATIVE_OK")
    second, second_s = completion("Return exactly: NATIVE_OK")
    a = first["choices"][0]["message"]
    b = second["choices"][0]["message"]
    assert a == b
    body = {"model": "nemochonk-native", "messages": [{"role": "user", "content": "Stream test"}], "max_tokens": 4, "stream": True}
    _, raw = request("/v1/chat/completions", body)
    text = raw.decode()
    assert "data: [DONE]" in text and '"usage"' in text and '"completion_tokens": 4' in text
    try:
        request("/v1/chat/completions", {"model": "nemochonk-native", "messages": [{"role": "user", "content": "bad"}], "max_tokens": 0})
        raise AssertionError("invalid max_tokens accepted")
    except urllib.error.HTTPError as error:
        assert error.code == 400
    report = {"pass": True, "model": models["data"][0]["id"], "deterministic": True,
              "message": a, "first_seconds": first_s, "second_seconds": second_s,
              "streaming_usage": True, "invalid_max_tokens_status": 400,
              "scope": "transport only; not a text-quality gate"}
    print(json.dumps(report))

if __name__ == "__main__":
    main()
