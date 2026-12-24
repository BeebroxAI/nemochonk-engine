#!/usr/bin/env python3
"""Resident OpenAI-compatible adapter for the native three-GPU NemoChonk engine."""
import argparse
import ctypes
import fcntl
import itertools
import json
import os
from pathlib import Path
import queue
import secrets
import select
import signal
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("NEMO_MODEL_DIR", str(Path.home() / "models/nemochonk-full")))
MODEL_ID = "nemochonk-native"
GPU_LOCK = "/var/tmp/nemochonk-gpu.lock"  # held by every program that uses the GPUs
MAX_SEQ = int(os.environ.get("NEMO_MAX_SEQ", "1048576"))  # positions the chats share; one alone may use all
SESSIONS = 2                                             # requests the engine works on at a time
DEFAULT_OUTPUT = 32768                                   # tokens without max_tokens; the engine sets room aside for them
POLL_SECONDS = 0.25  # how often a waiting request checks whether its client is still there

BOS, TOOL_CALLS, ARGS, THINK, THINK_END = 1, 9, 32, 34, 35

# Parameters without effect on the generated tokens.
IGNORED = {"user", "metadata", "store", "service_tier", "stream_options", "prompt_cache_key", "safety_identifier"}
# Parameters the engine does not implement, with the values that ask for nothing.
NEUTRAL = {
    "n": (1,), "best_of": (1,), "stop": ([], ""), "echo": (False,), "suffix": ("",),
    "logprobs": (False,), "top_logprobs": (0,), "logit_bias": ({},),
    "presence_penalty": (0,), "frequency_penalty": (0,), "repetition_penalty": (1,), "top_k": (0, -1),
    "response_format": ({"type": "text"},), "parallel_tool_calls": (True,),
}
COMMON = {"model", "stream", "max_tokens", "min_tokens", "ignore_eos", "temperature", "top_p", "min_p", "seed", "cache_prompt"}
CHAT = COMMON | {"messages", "max_completion_tokens", "reasoning_effort", "chat_template_kwargs", "tools", "tool_choice"}
TEXT = COMMON | {"prompt"}


def log(message):
    # Not print: Python aborts at exit if a daemon thread holds the lock of the stdout buffer.
    os.write(1, f"{message}\n".encode(errors="replace"))


def load_template():
    # The settings transformers uses for chat templates.
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    return environment.from_string((ROOT / "scripts/chat_template.jinja").read_text())


def number(body, name, default, low, high):
    value = body.get(name)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}")
    return value


def reasoning_effort(body):
    """The effort for the template; "none" if reasoning_effort or chat_template_kwargs turn thinking off."""
    effort = body.get("reasoning_effort") or None
    if effort not in (None, "none", "low", "high", "max"):
        raise ValueError("reasoning_effort must be none, low, high or max")
    flags = body.get("chat_template_kwargs") or {}
    if not isinstance(flags, dict):
        raise ValueError("chat_template_kwargs must be an object")
    wanted = set() if effort is None else {effort != "none"}
    for name, value in flags.items():
        if name in ("enable_thinking", "thinking") and isinstance(value, bool):
            wanted.add(value)
        elif name == "thinking_mode" and value in ("enabled", "disabled"):
            wanted.add(value == "enabled")
        else:
            raise ValueError(f"unsupported parameter or value: chat_template_kwargs.{name}")
    if len(wanted) > 1:
        raise ValueError("the request turns thinking both on and off")
    return "none" if wanted == {False} else effort or "high"


def content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
            isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str) for part in content):
        return "".join(part["text"] for part in content)
    raise ValueError("message content must be text")


def template_tool_call(call):
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("name"), str) \
            or not isinstance(function.get("arguments"), (str, dict)):
        raise ValueError("a tool call needs a function with name and arguments")
    return {"function": {"name": function["name"], "arguments": function["arguments"]}}


def template_messages(messages):
    """Check the messages; join all system messages, of which the template would only use the last."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    system, turns = [], []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("invalid message")
        role = message.get("role")
        if role in ("system", "developer"):
            system.append(content_text(message.get("content")))
        elif role in ("user", "tool"):
            turns.append({"role": role, "content": content_text(message.get("content"))})
        elif role == "assistant":
            turn = {"role": role, "content": content_text(message.get("content") or "")}
            reasoning = message.get("reasoning_content")
            if reasoning is not None:
                turn["reasoning_content"] = content_text(reasoning)
            if message.get("tool_calls"):
                if not isinstance(message["tool_calls"], list):
                    raise ValueError("tool_calls must be a list")
                turn["tool_calls"] = [template_tool_call(call) for call in message["tool_calls"]]
            turns.append(turn)
        else:
            raise ValueError(f"unsupported role: {role}")
    return ([{"role": "system", "content": "\n\n".join(system)}] if system else []) + turns


class Request:
    """A checked request body as prompt tokens and engine options."""

    def __init__(self, body, chat, tokenizer, template):
        if not isinstance(body, dict):
            raise ValueError("the request body must be a JSON object")
        for name, value in body.items():
            if value is None or name in (CHAT if chat else TEXT) or name in IGNORED:
                continue
            if value not in NEUTRAL.get(name, ()):
                raise ValueError(f"unsupported parameter or value: {name}")
        if body.get("model", MODEL_ID) != MODEL_ID:
            raise ValueError(f"unknown model: {body['model']}")
        self.chat = chat
        self.stream = bool(body.get("stream"))
        self.ids = self.chat_ids(body, tokenizer, template) if chat else self.text_ids(body, tokenizer)

        room = MAX_SEQ - len(self.ids)
        if room < 1:
            raise ValueError(f"the prompt has {len(self.ids)} tokens; the limit is {MAX_SEQ} including the output")
        limits = [body[name] for name in ("max_completion_tokens", "max_tokens") if body.get(name) is not None]
        self.max_tokens = limits[0] if limits else min(room, DEFAULT_OUTPUT)
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if self.max_tokens > room:
            raise ValueError(f"prompt ({len(self.ids)} tokens) plus max_tokens ({self.max_tokens}) "
                             f"exceeds the {MAX_SEQ}-token serving limit")

        min_tokens, ignore_eos = body.get("min_tokens") or 0, body.get("ignore_eos") or False
        if type(min_tokens) is not int or not 0 <= min_tokens <= self.max_tokens:
            raise ValueError("min_tokens must be an integer from 0 to max_tokens")
        if not isinstance(ignore_eos, bool):
            raise ValueError("ignore_eos must be true or false")
        if ignore_eos:
            min_tokens = self.max_tokens

        self.options = "" if body.get("cache_prompt") is False else "reuse=1 "
        if min_tokens:
            self.options += f"min_tokens={min_tokens} "
        temperature = number(body, "temperature", 0, 0, 2)
        top_p, min_p = number(body, "top_p", 1, 0, 1), number(body, "min_p", 0, 0, 1)
        seed = body.get("seed")
        if seed is None:
            seed = secrets.randbits(64)
        elif type(seed) is not int:
            raise ValueError("seed must be an integer")
        if temperature > 0:
            self.options += f"temperature={temperature} top_p={top_p} min_p={min_p} seed={seed % 2**64} "

    @staticmethod
    def chat_ids(body, tokenizer, template):
        effort = reasoning_effort(body)
        tools = body.get("tools") or []
        if not isinstance(tools, list) or not all(
                isinstance(tool, dict) and isinstance(tool.get("function"), dict) for tool in tools):
            raise ValueError("tools must be a list of functions")
        choice = body.get("tool_choice") or "auto"
        if choice not in ("auto", "none"):
            raise ValueError("tool_choice must be auto or none")
        prompt = template.render(messages=template_messages(body.get("messages")), reasoning_effort=effort,
                                 tools=tools if choice == "auto" else [], bos_token="<s>", eos_token="</s>")
        if effort == "none":
            prompt += "[THINK][/THINK]"  # the setting alone does not keep the model from reasoning
        return tokenizer.encode(prompt, add_special_tokens=False).ids

    @staticmethod
    def text_ids(body, tokenizer):
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        return ids if ids[:1] == [BOS] else [BOS] + ids


class Output:
    """Turns tokens into OpenAI message deltas and collects the whole message."""

    def __init__(self, tokenizer, chat):
        self.tokenizer, self.chat = tokenizer, chat
        self.message = {"role": "assistant", "content": ""}
        self.name = ""
        self.begin("content")

    def begin(self, section):
        self.section = section
        self.decoder = DecodeStream(skip_special_tokens=True)

    def push(self, token):
        """The change this token makes to the message; empty while a character is incomplete."""
        if self.chat:
            if token == THINK and self.section == "content":
                self.message.setdefault("reasoning_content", "")
                self.begin("reasoning_content")
                return {}
            if token == THINK_END and self.section == "reasoning_content":
                self.begin("content")
                return {}
            if token == TOOL_CALLS:
                self.name = ""
                self.begin("name")
                return {}
            if token == ARGS and self.section == "name":
                self.begin("arguments")
                calls = self.message.setdefault("tool_calls", [])
                calls.append({"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                              "function": {"name": self.name.strip(), "arguments": ""}})
                return {"tool_calls": [{"index": len(calls) - 1, **calls[-1]}]}
        text = self.decoder.step(self.tokenizer, token)
        if not text:
            return {}
        if self.section == "name":
            self.name += text
            return {}
        if self.section == "arguments":
            calls = self.message["tool_calls"]
            calls[-1]["function"]["arguments"] += text
            return {"tool_calls": [{"index": len(calls) - 1, "function": {"arguments": text}}]}
        self.message[self.section] += text
        return {self.section: text}


class NativeEngine:
    """The engine, on a thread of this process. It handles SESSIONS requests at a time, in turns.

    It reads request lines from one pipe and writes reply lines to another."""

    def __init__(self, library, *arguments):
        self.library = library
        self.arguments = arguments
        self.commands_end, commands = os.pipe()
        self.commands = open(commands, "w", buffering=1)
        self.slots = threading.Semaphore(SESSIONS)  # one held by each request the engine is working on
        self.waiting = set()          # requests waiting for a slot
        self.lock = threading.Lock()  # for writing to the engine and for everything below
        self.ids = itertools.count(1)
        self.replies = {}             # queue of each request by id; None in it when the engine has exited
        # For /metrics.
        self.totals = dict.fromkeys(("requests", "prompt_tokens", "prompt_seconds", "cached_tokens",
                                     "output_tokens", "output_seconds", "drafted", "accepted"), 0)
        self.output_until = 0.0       # until when output_seconds is counted; requests share that time
        self.positions = 0            # tokens in the engine's KV cache
        self.ready = threading.Event()
        self.stopping = threading.Event()
        self.failed = None
        self.ended = threading.Event()

    def run(self):
        try:
            self.failed = self.serve()
        except OSError as error:
            self.failed = str(error)
        with self.lock:
            for lines in self.replies.values():
                lines.put(None)
        log(self.failed)
        self.ended.set()

    def serve(self):
        """Run the engine until it ends; return how it ended."""
        gpus = open(GPU_LOCK, "a")
        while True:
            try:
                fcntl.flock(gpus, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if self.stopping.wait(POLL_SECONDS):
                    return "stopped while another program used the GPUs"
        self.gpus = gpus  # locked until this process ends, which frees the GPU memory
        start = ctypes.CDLL(str(self.library)).nemochonk_serve
        start.argtypes = [ctypes.c_char_p] * 3 + [ctypes.c_int] * 3
        replies, replies_end = os.pipe()
        *paths, max_seq = self.arguments
        code = []
        # ctypes lets the other threads run during the call. The engine closes its two pipe ends.
        thread = threading.Thread(target=lambda: code.append(start(
            *(os.fsencode(path) for path in paths), max_seq, self.commands_end, replies_end)), name="engine", daemon=True)
        thread.start()
        with open(replies) as lines:
            for line in lines:
                line = line.strip()
                if line == "READY":
                    self.ready.set()
                    log(f"model ready: {MODEL_ID}")
                else:
                    line, _, name = line.rpartition(" id=")
                    with self.lock:
                        self.replies[int(name)].put(line)
        thread.join()
        return f"native engine ended with code {code[0]}"

    def unavailable(self):
        """Why no request can run, or None."""
        if self.failed or self.stopping.is_set():
            return self.failed or "server is stopping"
        return None if self.ready.is_set() else "model is still loading"

    def send(self, line):
        try:
            with self.lock:
                self.commands.write(line + "\n")
        except OSError as error:
            raise RuntimeError(f"native engine does not accept requests: {error}") from error

    def generate(self, request, disconnected, on_token):
        """Call on_token for each token; return why generation ended and the token counts and times.

        If the client disconnects or on_token raises, the engine is told to stop
        and is free again before the exception leaves this function."""
        def check():
            if self.unavailable():
                raise RuntimeError(self.unavailable())
            if disconnected():
                raise ConnectionAbortedError("client disconnected")

        count, prompt_seconds, output_seconds = 0, 0.0, 0.0

        def finish(line):
            _, _, reason, *fields = line.split()
            numbers = {name: int(value) for name, value in (field.split("=") for field in fields)}
            cached = numbers["reused"]
            with self.lock:
                self.positions = numbers["cached"]
                self.totals["requests"] += 1
                if count:  # otherwise cancelled within the prompt, with an unknown part of it processed
                    self.totals["prompt_tokens"] += len(request.ids) - cached
                    self.totals["prompt_seconds"] += prompt_seconds
                    self.totals["cached_tokens"] += cached
                    self.totals["drafted"] += numbers["drafted"]
                    self.totals["accepted"] += numbers["accepted"]
            return reason, {"cache_n": cached, "prompt_n": len(request.ids) - cached, "prompt_ms": prompt_seconds * 1000,
                            "predicted_n": count, "predicted_ms": output_seconds * 1000}

        check()
        self.waiting.add(request)
        try:
            while not self.slots.acquire(timeout=POLL_SECONDS):
                check()
        finally:
            self.waiting.discard(request)
        name, lines = next(self.ids), queue.Queue()
        try:
            check()
            with self.lock:
                self.replies[name] = lines
            last = time.monotonic()
            self.send(f"GENERATE {request.max_tokens - 1} id={name} {request.options}{' '.join(map(str, request.ids))}")
            running = True
            try:
                while True:
                    try:
                        line = lines.get(timeout=POLL_SECONDS)
                    except queue.Empty:
                        check()
                        continue
                    if line is None or not line.startswith("TOKEN "):
                        running = False
                        if line is None or line.startswith("ERROR "):
                            raise RuntimeError(line or self.failed)
                        return finish(line)
                    now = time.monotonic()
                    with self.lock:
                        if count:
                            output_seconds += now - last
                            self.totals["output_seconds"] += max(0.0, now - max(last, self.output_until))
                            self.output_until = max(self.output_until, now)
                        else:
                            prompt_seconds = now - last
                        self.totals["output_tokens"] += 1
                    last = now
                    count += 1
                    on_token(int(line.split()[1]))
                    check()
            finally:
                if running:
                    self.send(f"CANCEL {name}")
                    while (line := lines.get()) is not None and line.startswith("TOKEN "):
                        pass
                    if line is not None and line.startswith("DONE "):
                        finish(line)
        finally:
            with self.lock:
                self.replies.pop(name, None)
            self.slots.release()

    def metrics(self):
        """Prometheus text with the names llama.cpp and Halogen use, which BeebroxAIDash reads."""
        totals = self.totals.copy()

        def rate(kind):
            seconds = totals[f"{kind}_seconds"]
            return totals[f"{kind}_tokens"] / seconds if seconds else 0

        values = (
            ("llamacpp:prompt_tokens_total", "counter", "Prompt tokens processed, without cached ones", totals["prompt_tokens"]),
            ("llamacpp:prompt_seconds_total", "counter", "Prompt processing time", totals["prompt_seconds"]),
            ("llamacpp:tokens_predicted_total", "counter", "Generated tokens", totals["output_tokens"]),
            ("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", totals["output_seconds"]),
            ("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt tokens per second", rate("prompt")),
            ("llamacpp:predicted_tokens_seconds", "gauge", "Average generated tokens per second", rate("output")),
            ("llamacpp:requests_processing", "gauge", "Requests being processed", len(self.replies)),
            ("llamacpp:requests_deferred", "gauge", "Requests waiting", len(self.waiting)),
            ("llamacpp:kv_cache_tokens", "gauge", "Tokens in the KV cache", self.positions),
            ("llamacpp:kv_cache_usage_ratio", "gauge", "Used part of the KV cache", self.positions / MAX_SEQ),
            ("halogen:requests_total", "counter", "Finished and cancelled requests", totals["requests"]),
            ("halogen:prompt_tokens_cached_total", "counter", "Prompt tokens reused from the cache", totals["cached_tokens"]),
            ("halogen:draft_tokens_total", "counter", "Drafted tokens", totals["drafted"]),
            ("halogen:draft_tokens_accepted_total", "counter", "Accepted draft tokens", totals["accepted"]),
        )
        return "".join(f"# HELP {name} {text}\n# TYPE {name} {kind}\n{name} {value}\n" for name, kind, text, value in values)

    def close(self):
        """Cancel the active requests and end the engine."""
        self.stopping.set()
        for _ in range(SESSIONS):
            self.slots.acquire()
        if not self.ended.is_set():
            try:
                self.send("QUIT")
            except RuntimeError as error:
                log(error)
            self.ended.wait()


class Handler(BaseHTTPRequestHandler):
    server_version = "NemoChonkNative/2.0"
    timeout = 60  # a client that stops reading must not hold the engine

    def log_message(self, fmt, *args):
        log(f"{self.client_address[0]} {fmt % args}")

    def respond(self, text, content_type, status=200):
        data = text.encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def json_response(self, value, status=200):
        self.respond(json.dumps(value), "application/json", status)

    def error(self, message, status=400, kind="invalid_request_error"):
        self.json_response({"error": {"message": message, "type": kind}}, status)

    def event(self, value):
        data = value if isinstance(value, str) else json.dumps(value)
        self.wfile.write(f"data: {data}\n\n".encode())
        self.wfile.flush()

    def disconnected(self):
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return bool(readable) and not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def do_GET(self):
        engine = self.server.engine
        problem = engine.unavailable()
        if self.path == "/health":
            self.json_response({
                "status": "ok" if not problem else ("error" if engine.failed else "loading"),
                "model_loaded": not problem, "error": engine.failed,
                "model": MODEL_ID, "context": MAX_SEQ, "metrics": "/metrics",
                "endpoints": ["/v1/chat/completions", "/v1/completions", "/v1/models"],
            })
            return
        if self.path not in ("/v1/models", "/v1/status", "/slots", "/metrics"):
            self.error("not found", 404)
            return
        if problem:
            self.error(problem, 503, "service_unavailable")
            return
        if self.path == "/metrics":
            self.respond(engine.metrics(), "text/plain; version=0.0.4")
            return
        if self.path == "/slots":
            self.json_response([{"id": 0, "n_ctx": MAX_SEQ}])
            return
        model = {
            "id": MODEL_ID, "object": "model", "type": "model", "display_name": "NemoChonk Native",
            "created": int(self.server.started), "owned_by": "nemochonk-engine",
            "max_model_len": MAX_SEQ, "context_length": MAX_SEQ, "meta": {"n_ctx": MAX_SEQ},
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
        }
        if self.path == "/v1/models":
            self.json_response({"object": "list", "data": [model], "has_more": False, "first_id": MODEL_ID, "last_id": MODEL_ID})
        else:
            self.json_response({"status": "ok", "models": [{**model, "kind": "text", "input": ["text"]}]})

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            self.error("not found", 404)
            return
        try:
            problem = self.server.engine.unavailable()
            if problem:
                self.error(problem, 503, "service_unavailable")
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                request = Request(body, self.path == "/v1/chat/completions", self.server.tokenizer, self.server.template)
            except ValueError as error:
                self.error(str(error))
                return
            self.complete(request)
        except (ConnectionError, TimeoutError) as error:
            log(f"{self.client_address[0]} request dropped: {error}")

    def complete(self, request):
        started, created = time.monotonic(), int(time.time())
        prefix, kind = ("chatcmpl", "chat.completion") if request.chat else ("cmpl", "text_completion")
        head = {"id": f"{prefix}-{uuid.uuid4().hex}", "object": kind, "created": created, "model": MODEL_ID}
        chunk_head = {**head, "object": "chat.completion.chunk"} if request.chat else head
        output = Output(self.server.tokenizer, request.chat)
        count = 0

        def chunk(delta, finish_reason=None):
            part = {"delta": delta} if request.chat else {"text": delta.get("content", "")}
            return {**chunk_head, "choices": [{"index": 0, **part, "finish_reason": finish_reason}]}

        def on_token(token):
            nonlocal count
            count += 1
            delta = output.push(token)
            if request.stream and delta:
                self.event(chunk(delta))

        log(f"generation start: client={self.client_address[0]} prompt_tokens={len(request.ids)} "
            f"max_tokens={request.max_tokens} stream={request.stream}")
        reason = "failed"
        try:
            if request.stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                if request.chat:
                    self.event(chunk({"role": "assistant"}))
            reason, timings = self.server.engine.generate(request, self.disconnected, on_token)
        except (ConnectionError, TimeoutError):
            reason = "disconnected"
            raise
        except RuntimeError as error:
            if request.stream:
                self.event({"error": {"message": str(error), "type": "service_unavailable"}})
            else:
                self.error(str(error), 503, "service_unavailable")
            return
        finally:
            elapsed = time.monotonic() - started
            log(f"generation end: reason={reason} elapsed_seconds={elapsed:.3f} completion_tokens={count}")

        message = output.message
        if message.get("tool_calls"):
            message["content"] = message["content"] or None
            if reason == "stop":
                reason = "tool_calls"
        usage = {"prompt_tokens": len(request.ids), "completion_tokens": count, "total_tokens": len(request.ids) + count,
                 "prompt_tokens_details": {"cached_tokens": timings["cache_n"]}}
        if request.stream:
            self.event({**chunk({}, reason), "usage": usage, "timings": timings})
            self.event("[DONE]")
            return
        part = {"message": message} if request.chat else {"text": message["content"]}
        self.json_response({
            **head, "choices": [{"index": 0, **part, "finish_reason": reason}], "usage": usage,
            "timings": timings,
        })


def make_server(address, engine):
    server = ThreadingHTTPServer(address, Handler)
    server.daemon_threads = True
    server.engine = engine
    server.tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    server.template = load_template()
    server.started = time.time()
    return server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8731)
    args = parser.parse_args()
    engine = NativeEngine(ROOT / "build/libnemochonk.so", ROOT / "full/full.manifest", MODEL_DIR, ROOT / "full/blocks.tsv", MAX_SEQ)
    server = make_server((args.host, args.port), engine)

    def run():
        engine.run()
        server.shutdown()  # without the engine there is nothing to serve

    threading.Thread(target=run, name="native-engine", daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    log(f"listening on {args.host}:{args.port}; loading {MODEL_ID}")
    try:
        server.serve_forever()
        failed = engine.failed  # set only if the engine exited on its own
    finally:
        server.server_close()
        engine.close()
        log("native server stopped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
