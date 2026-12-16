"""SSE parsing, streaming accumulation and chat-completion message handling.

Speaks the OpenAI Chat Completions protocol: streamed ``delta.content``,
``finish_reason``, and an optional trailing ``usage`` chunk with an empty
``choices`` list. Tool calls are intentionally not part of this build.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Iterator, Optional

from .models import APIError, AssistantTurn, ProtocolError


def iter_sse_data(
    byte_lines: Iterable[bytes], *, max_event_bytes: Optional[int] = None
) -> Iterator[str]:
    """Yield the data payload of each SSE event from a stream of raw byte lines.

    Supports CRLF line endings, comments/heartbeats (``:``), multi-line ``data:``
    fields, empty events, and a final event without a trailing blank line.
    ``max_event_bytes`` bounds the size of a single event.
    """

    data_lines: list[str] = []
    event_size = 0
    for raw in byte_lines:
        try:
            line = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtocolError(f"invalid UTF-8 in SSE stream: {exc}") from exc
        line = line.rstrip("\r\n")
        if line == "":
            if data_lines:
                yield "\n".join(data_lines)
                data_lines.clear()
            event_size = 0
            continue
        if line.startswith(":"):
            continue
        field, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        if field == "data":
            event_size += len(value) + 1
            if max_event_bytes is not None and event_size > max_event_bytes:
                raise ProtocolError(f"SSE event exceeds {max_event_bytes} bytes")
            data_lines.append(value)
        # Other SSE fields (event, id, retry, ...) carry no chat payload.
    if data_lines:
        yield "\n".join(data_lines)


class StreamAccumulator:
    """Reassemble a streamed chat completion (choice 0)."""

    def __init__(self) -> None:
        self.content_parts: dict[int, list[str]] = {}
        self.finish_reasons: dict[int, str] = {}
        self.usage: Optional[dict[str, Any]] = None
        self.warnings: list[str] = []

    def feed(self, payload: dict[str, Any]) -> list[str]:
        """Consume one parsed SSE JSON payload; return text deltas for choice 0."""
        if not isinstance(payload, dict):
            raise ProtocolError("SSE payload is not a JSON object")
        error = payload.get("error")
        if error:
            message = error.get("message") if isinstance(error, dict) else str(error)
            raise APIError(f"upstream error in stream: {message}")
        if isinstance(payload.get("usage"), dict):
            self.usage = payload["usage"]
        if "choices" not in payload or payload["choices"] is None:
            if payload.get("usage") is not None:
                return []
            raise ProtocolError("SSE chunk has neither choices nor usage")
        choices = payload["choices"]
        if not isinstance(choices, list):
            raise ProtocolError("SSE chunk choices is not a list")

        deltas: list[str] = []
        for choice in choices:
            if not isinstance(choice, dict):
                raise ProtocolError("SSE choice is not an object")
            choice_index = choice.get("index", 0)
            if isinstance(choice_index, bool) or not isinstance(choice_index, int):
                choice_index = 0
            if choice_index != 0:
                self.warnings.append(f"ignoring non-zero choice index {choice_index}")

            delta = choice.get("delta")
            if delta is None:
                delta = {}
            if not isinstance(delta, dict):
                raise ProtocolError("choice.delta is not an object")

            content = delta.get("content")
            text: Optional[str] = None
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                parts: list[str] = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        piece = part.get("text")
                        if isinstance(piece, str):
                            parts.append(piece)
                text = "".join(parts)
            if text:
                self.content_parts.setdefault(choice_index, []).append(text)
                if choice_index == 0:
                    deltas.append(text)

            if delta.get("tool_calls"):
                raise ProtocolError("tool calls are not supported in this build")

            finish_reason = choice.get("finish_reason")
            if finish_reason is not None:
                if not isinstance(finish_reason, str):
                    raise ProtocolError("finish_reason is not a string")
                self.finish_reasons[choice_index] = finish_reason
        return deltas

    def finalize(self) -> AssistantTurn:
        if 0 not in self.finish_reasons:
            raise ProtocolError("stream ended without a finish_reason")

        content = "".join(self.content_parts.get(0, []))
        return AssistantTurn(
            content=content if content else None,
            finish_reason=self.finish_reasons[0],
            usage=self.usage,
            warnings=list(self.warnings),
        )


def parse_completion(data: dict[str, Any]) -> AssistantTurn:
    """Parse a non-streaming chat completion response into an AssistantTurn."""
    if not isinstance(data, dict):
        raise ProtocolError("completion response is not a JSON object")
    error = data.get("error")
    if error not in (None, {}):
        message = error.get("message") if isinstance(error, dict) else str(error)
        raise APIError(f"upstream error: {message}")

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProtocolError("completion response has no choices")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ProtocolError("completion choice is not an object")
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ProtocolError("completion choice has no message object")

    if message.get("tool_calls"):
        raise ProtocolError("tool calls are not supported in this build")

    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    if content is not None and not isinstance(content, str):
        raise ProtocolError("assistant content is not a string")

    finish_reason = choice.get("finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise ProtocolError("finish_reason is not a string")
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
    warnings = []
    if len(choices) > 1:
        warnings.append("response returned multiple choices; using choice 0")

    return AssistantTurn(
        content=content,
        finish_reason=finish_reason,
        usage=usage,
        warnings=warnings,
    )


def turn_to_message(turn: AssistantTurn) -> dict[str, Any]:
    """Build the assistant message that is echoed back in the history."""
    return {"role": "assistant", "content": turn.content}
