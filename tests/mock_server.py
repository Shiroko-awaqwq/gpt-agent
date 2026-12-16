"""A scripted, in-process mock of the OpenAI-compatible chat completions endpoint.

Each queued Reply is consumed by one POST /v1/chat/completions request.
A plain completion dict is auto-adapted: returned as JSON for non-streaming
requests and converted to SSE chunks for streaming requests.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional


def sse_event(obj: Any) -> str:
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


def sse_done() -> str:
    return "data: [DONE]\n\n"


def completion_to_events(completion: dict[str, Any], *, split: int = 8) -> list[str]:
    """Convert a full completion JSON into SSE event strings."""
    events: list[str] = []
    choices = completion.get("choices") or []
    usage = completion.get("usage")
    completion_id = completion.get("id", "chatcmpl-mock")
    model = completion.get("model", "mock-model")
    base = {"id": completion_id, "object": "chat.completion.chunk", "model": model}
    if not choices:
        if usage is not None:
            events.append(sse_event({**base, "choices": [], "usage": usage}))
        events.append(sse_done())
        return events
    choice = choices[0]
    message = choice.get("message") or {}
    finish = choice.get("finish_reason", "stop")
    content = message.get("content")
    if isinstance(content, str) and content:
        for offset in range(0, len(content), split):
            piece = content[offset : offset + split]
            events.append(
                sse_event({**base, "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
            )
    for index, call in enumerate(message.get("tool_calls") or []):
        function = call.get("function") or {}
        events.append(
            sse_event(
                {
                    **base,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": index,
                                        "id": call.get("id"),
                                        "type": "function",
                                        "function": {"name": function.get("name"), "arguments": ""},
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                }
            )
        )
        arguments = function.get("arguments") or ""
        if arguments:
            middle = max(1, len(arguments) // 2)
            for piece in (arguments[:middle], arguments[middle:]):
                if piece:
                    events.append(
                        sse_event(
                            {
                                **base,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [
                                                {"index": index, "function": {"arguments": piece}}
                                            ]
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                    )
    events.append(sse_event({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}))
    if usage is not None:
        events.append(sse_event({**base, "choices": [], "usage": usage}))
    events.append(sse_done())
    return events


@dataclass
class Reply:
    status: int = 200
    completion: Optional[dict[str, Any]] = None
    json_body: Any = None
    sse_text: Optional[str] = None
    raw_body: Optional[bytes] = None
    headers: dict[str, str] = field(default_factory=dict)

    @classmethod
    def completion_reply(cls, completion: dict[str, Any], status: int = 200) -> "Reply":
        return cls(status=status, completion=completion)

    @classmethod
    def json(cls, status: int, body: Any, headers: Optional[dict[str, str]] = None) -> "Reply":
        return cls(status=status, json_body=body, headers=dict(headers or {}))

    @classmethod
    def sse(cls, events: Any) -> "Reply":
        if isinstance(events, str):
            text = events
        else:
            text = "".join(item if isinstance(item, str) else sse_event(item) for item in events)
        return cls(sse_text=text)

    @classmethod
    def raw(cls, status: int, data: bytes, headers: Optional[dict[str, str]] = None) -> "Reply":
        return cls(status=status, raw_body=data, headers=dict(headers or {}))


class MockServer:
    def __init__(self) -> None:
        self.replies: list[Reply] = []
        self.requests: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def script(self, *replies: Any) -> "MockServer":
        for reply in replies:
            self.push(reply)
        return self

    def push(self, reply: Any) -> None:
        entry = reply if isinstance(reply, Reply) else Reply.completion_reply(reply)
        with self.lock:
            self.replies.append(entry)

    def start(self) -> "MockServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        try:
            self._httpd.shutdown()
        finally:
            self._httpd.server_close()
            self._thread.join(timeout=5)

    def __enter__(self) -> "MockServer":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ------------------------------------------------------------------ handler
    def _make_handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002 - silence test server
                pass

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw.decode("utf-8")) if raw else None
                except ValueError:
                    body = None
                record = {
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                }
                with outer.lock:
                    outer.requests.append(record)
                    if outer.replies:
                        reply = outer.replies.pop(0)
                    else:
                        reply = Reply.json(
                            500, {"error": {"message": "mock server: no scripted reply left"}}
                        )
                try:
                    self._send(reply, body or {})
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

            def _send(self, reply: Reply, request_body: dict[str, Any]) -> None:
                stream = bool(request_body.get("stream")) if isinstance(request_body, dict) else False
                if reply.completion is not None:
                    if stream:
                        payload = "".join(completion_to_events(reply.completion)).encode("utf-8")
                        content_type = "text/event-stream"
                    else:
                        payload = json.dumps(reply.completion, ensure_ascii=False).encode("utf-8")
                        content_type = "application/json"
                elif reply.sse_text is not None:
                    payload = reply.sse_text.encode("utf-8")
                    content_type = "text/event-stream"
                elif reply.raw_body is not None:
                    payload = reply.raw_body
                    content_type = reply.headers.get("Content-Type", "application/octet-stream")
                else:
                    payload = json.dumps(reply.json_body, ensure_ascii=False).encode("utf-8")
                    content_type = "application/json"
                self.send_response(reply.status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                for key, value in reply.headers.items():
                    if key.lower() != "content-type":
                        self.send_header(key, value)
                self.end_headers()
                self.wfile.write(payload)
                try:
                    self.wfile.flush()
                except OSError:
                    pass

        return Handler


# ------------------------------------------------------------------ data builders
def text_completion(
    content: str,
    *,
    finish_reason: str = "stop",
    usage: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    completion: dict[str, Any] = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "mock-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        completion["usage"] = usage
    return completion


def tool_completion(
    calls: Any,
    *,
    content: Optional[str] = None,
    finish_reason: str = "tool_calls",
    usage: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """calls: list of (id, name, arguments) tuples or dicts with name/arguments."""
    tool_calls = []
    for index, call in enumerate(calls):
        if isinstance(call, dict):
            call_id = call.get("id", f"call_{index + 1}")
            name = call["name"]
            arguments = call.get("arguments", "{}")
        else:
            call_id, name, arguments = call
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        tool_calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )
    completion: dict[str, Any] = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "mock-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content, "tool_calls": tool_calls},
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        completion["usage"] = usage
    return completion
