"""HTTP client for the ModelFlare OpenAI-compatible chat completions endpoint.

Uses only the Python standard library. Adds: bounded retries with Retry-After,
cross-origin redirect blocking (so the Authorization header never leaves the
configured origin), streaming SSE accumulation, and explicit error typing.
"""

from __future__ import annotations

import http.client
import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Optional

from .models import APIError, AssistantTurn, ProtocolError, RequestTimeout
from .protocol import StreamAccumulator, iter_sse_data, parse_completion

USER_AGENT = "gpt-agent/0.1"
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse redirects that change scheme/host/port, so Authorization stays put."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        old = urllib.parse.urlsplit(req.full_url)
        new = urllib.parse.urlsplit(newurl)
        if (old.scheme.lower(), old.netloc.lower()) != (new.scheme.lower(), new.netloc.lower()):
            raise APIError(
                f"refusing to follow redirect to a different origin: {newurl}",
                code="redirect_blocked",
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _read_error_body(exc: urllib.error.HTTPError, limit: int = 2000) -> str:
    try:
        raw = exc.read(limit + 1)
    except Exception:
        raw = b""
    finally:
        try:
            exc.close()
        except Exception:
            pass
    text = raw[:limit].decode("utf-8", "replace").strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            message = data["error"].get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()
    except ValueError:
        pass
    return text or "(empty body)"


def _retry_delay(headers: Optional[Any], base_delay: float, attempt: int) -> float:
    if headers is not None:
        retry_after = headers.get("Retry-After")
        if retry_after:
            try:
                value = float(retry_after)
                if value >= 0:
                    return min(value, 30.0)
            except ValueError:
                pass
    return min(base_delay * (2 ** attempt), 30.0)


class OpenAIClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        request_timeout: float = 600.0,
        max_retries: int = 2,
        retry_delay: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
        max_response_bytes: int = 32 * 1024 * 1024,
        max_stream_bytes: int = 64 * 1024 * 1024,
        max_event_bytes: int = 8 * 1024 * 1024,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.url = self.base_url + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.request_timeout = float(request_timeout)
        self.max_retries = max(0, int(max_retries))
        self.retry_delay = float(retry_delay)
        self.sleep = sleep
        self.max_response_bytes = int(max_response_bytes)
        self.max_stream_bytes = int(max_stream_bytes)
        self.max_event_bytes = int(max_event_bytes)
        self._opener = urllib.request.build_opener(_SafeRedirectHandler())

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
        stream: bool,
        reasoning_effort: Optional[str],
        max_completion_tokens: int,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": bool(stream),
            "max_completion_tokens": int(max_completion_tokens),
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    def _headers(self, stream: bool) -> dict[str, str]:
        accept = "text/event-stream, application/json" if stream else "application/json"
        return {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
            "Accept": accept,
            "User-Agent": USER_AGENT,
        }

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        *,
        stream: bool = True,
        reasoning_effort: Optional[str] = None,
        max_completion_tokens: int = 16000,
        on_text_delta: Optional[Callable[[str], None]] = None,
    ) -> AssistantTurn:
        payload = self._build_payload(messages, tools, stream, reasoning_effort, max_completion_tokens)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        attempt = 0
        resp = None
        while True:
            request = urllib.request.Request(
                self.url, data=body, headers=self._headers(stream), method="POST"
            )
            try:
                resp = self._opener.open(request, timeout=self.request_timeout)
                break
            except urllib.error.HTTPError as exc:
                detail = _read_error_body(exc)
                if exc.code in RETRYABLE_STATUS and attempt < self.max_retries:
                    delay = _retry_delay(exc.headers, self.retry_delay, attempt)
                    attempt += 1
                    self.sleep(delay)
                    continue
                code = "auth_error" if exc.code in (401, 403) else "http_error"
                raise APIError(f"HTTP {exc.code} from {self.url}: {detail}", code=code) from None
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                    raise RequestTimeout(
                        f"request timed out after {self.request_timeout:g}s"
                    ) from None
                if attempt < self.max_retries:
                    delay = min(self.retry_delay * (2 ** attempt), 30.0)
                    attempt += 1
                    self.sleep(delay)
                    continue
                raise APIError(f"connection failed to {self.url}: {exc.reason}") from None
            except (TimeoutError, socket.timeout):
                raise RequestTimeout(
                    f"request timed out after {self.request_timeout:g}s"
                ) from None

        try:
            with resp:
                if stream:
                    return self._read_stream(resp, on_text_delta)
                raw = resp.read(self.max_response_bytes + 1)
                if len(raw) > self.max_response_bytes:
                    raise APIError(
                        f"response exceeds {self.max_response_bytes} bytes",
                        code="response_too_large",
                    )
        except ProtocolError:
            raise
        except APIError:
            raise
        except (TimeoutError, socket.timeout):
            raise RequestTimeout(
                f"request timed out while reading after {self.request_timeout:g}s"
            ) from None
        except (OSError, http.client.HTTPException) as exc:
            raise APIError(f"connection lost while reading response: {exc}") from None

        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ProtocolError(f"response was not valid JSON: {exc}") from None
        return parse_completion(data)

    def _read_stream(
        self,
        resp: Any,
        on_text_delta: Optional[Callable[[str], None]],
    ) -> AssistantTurn:
        accumulator = StreamAccumulator()
        saw_done = False
        total_bytes = 0
        try:
            for data in iter_sse_data(resp, max_event_bytes=self.max_event_bytes):
                total_bytes += len(data) + 8
                if total_bytes > self.max_stream_bytes:
                    raise ProtocolError(f"SSE stream exceeds {self.max_stream_bytes} bytes")
                if data == "[DONE]":
                    saw_done = True
                    break
                try:
                    payload = json.loads(data)
                except ValueError:
                    snippet = data[:200].replace("\n", "\\n")
                    raise ProtocolError(f"SSE event is not valid JSON: {snippet!r}") from None
                for piece in accumulator.feed(payload):
                    if on_text_delta is not None:
                        on_text_delta(piece)
        except (ProtocolError, APIError):
            raise
        except (TimeoutError, socket.timeout):
            raise RequestTimeout(
                f"request timed out while streaming after {self.request_timeout:g}s"
            ) from None
        except (OSError, http.client.HTTPException) as exc:
            raise APIError(f"stream interrupted: {exc}") from None

        turn = accumulator.finalize()
        if not saw_done:
            turn.warnings.append("stream ended without a [DONE] marker")
        return turn
