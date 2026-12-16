"""SSE parsing, streaming accumulation and chat-completion message handling.

Everything here speaks the OpenAI Chat Completions protocol as verified against
ModelFlare's endpoint: ``tools`` / ``tool_calls``, streamed ``delta.tool_calls``
fragments keyed by (choice index, tool index), ``finish_reason``, and an optional
trailing ``usage`` chunk with an empty ``choices`` list.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Iterator, Optional

from .models import APIError, AssistantTurn, ProtocolError, ToolCall


def strict_json_loads(text: str) -> Any:
    """json.loads that rejects NaN/Infinity and duplicate object keys."""

    def _reject_constant(name: str) -> Any:
        raise ValueError(f"invalid JSON constant {name!r}")

    def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    return json.loads(
        text,
        parse_constant=_reject_constant,
        object_pairs_hook=_no_duplicate_keys,
    )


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


class _ToolBuffer:
    __slots__ = ("index", "id_parts", "type_parts", "name_parts", "argument_parts")

    def __init__(self, index: int) -> None:
        self.index = index
        self.id_parts: list[str] = []
        self.type_parts: list[str] = []
        self.name_parts: list[str] = []
        self.argument_parts: list[str] = []


class StreamAccumulator:
    """Reassemble a streamed chat completion, including fragmented tool calls."""

    def __init__(self) -> None:
        self.content_parts: dict[int, list[str]] = {}
        self.tool_buffers: dict[tuple[int, int], _ToolBuffer] = {}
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

            fragments = delta.get("tool_calls")
            if fragments is not None:
                if not isinstance(fragments, list):
                    raise ProtocolError("delta.tool_calls is not a list")
                for fragment in fragments:
                    if not isinstance(fragment, dict):
                        raise ProtocolError("tool call fragment is not an object")
                    tool_index = fragment.get("index")
                    if isinstance(tool_index, bool) or not isinstance(tool_index, int):
                        raise ProtocolError("tool call fragment has no integer index")
                    key = (choice_index, tool_index)
                    buf = self.tool_buffers.get(key)
                    if buf is None:
                        buf = _ToolBuffer(tool_index)
                        self.tool_buffers[key] = buf
                    frag_id = fragment.get("id")
                    if frag_id is not None:
                        if not isinstance(frag_id, str):
                            raise ProtocolError("tool call fragment id is not a string")
                        buf.id_parts.append(frag_id)
                    frag_type = fragment.get("type")
                    if frag_type is not None:
                        if isinstance(frag_type, str):
                            buf.type_parts.append(frag_type)
                    function = fragment.get("function")
                    if function is not None:
                        if not isinstance(function, dict):
                            raise ProtocolError("tool call fragment function is not an object")
                        frag_name = function.get("name")
                        if isinstance(frag_name, str):
                            buf.name_parts.append(frag_name)
                        frag_args = function.get("arguments")
                        if isinstance(frag_args, str):
                            buf.argument_parts.append(frag_args)
                        elif frag_args is not None:
                            raise ProtocolError("tool call argument fragment is not a string")

            finish_reason = choice.get("finish_reason")
            if finish_reason is not None:
                if not isinstance(finish_reason, str):
                    raise ProtocolError("finish_reason is not a string")
                self.finish_reasons[choice_index] = finish_reason
        return deltas

    def finalize(self) -> AssistantTurn:
        if 0 not in self.finish_reasons:
            raise ProtocolError("stream ended without a finish_reason")
        if any(choice_index != 0 for (choice_index, _tool_index) in self.tool_buffers):
            raise ProtocolError("tool calls were returned on a non-zero choice index")

        content = "".join(self.content_parts.get(0, []))
        calls: list[ToolCall] = []
        seen_ids: set[str] = set()
        for (_choice_index, tool_index), buf in sorted(self.tool_buffers.items()):
            call_id = "".join(buf.id_parts)
            call_type = "".join(buf.type_parts) or "function"
            name = "".join(buf.name_parts)
            arguments = "".join(buf.argument_parts)
            if not call_id:
                raise ProtocolError(f"streamed tool call index {tool_index} has no id")
            if call_type != "function":
                raise ProtocolError(f"unsupported tool call type {call_type!r}")
            if not name:
                raise ProtocolError(f"streamed tool call {call_id!r} has no function name")
            if call_id in seen_ids:
                raise ProtocolError(f"duplicate tool call id {call_id!r}")
            seen_ids.add(call_id)
            if arguments == "":
                arguments = "{}"
            calls.append(ToolCall(id=call_id, name=name, arguments=arguments, index=tool_index))

        return AssistantTurn(
            content=content if content else None,
            tool_calls=calls,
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

    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    if content is not None and not isinstance(content, str):
        raise ProtocolError("assistant content is not a string")

    raw_calls = message.get("tool_calls")
    if raw_calls is None:
        raw_calls = []
    if not isinstance(raw_calls, list):
        raise ProtocolError("assistant tool_calls is not a list")

    calls: list[ToolCall] = []
    seen_ids: set[str] = set()
    for index, raw_call in enumerate(raw_calls):
        if not isinstance(raw_call, dict):
            raise ProtocolError("tool call is not an object")
        call_id = raw_call.get("id")
        call_type = raw_call.get("type", "function")
        function = raw_call.get("function")
        if not isinstance(call_id, str) or not call_id:
            raise ProtocolError("tool call is missing an id")
        if call_type != "function":
            raise ProtocolError(f"unsupported tool call type {call_type!r}")
        if not isinstance(function, dict):
            raise ProtocolError(f"tool call {call_id!r} is missing its function object")
        name = function.get("name")
        arguments = function.get("arguments")
        if not isinstance(name, str) or not name:
            raise ProtocolError(f"tool call {call_id!r} is missing a function name")
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
        if arguments is None:
            arguments = "{}"
        if not isinstance(arguments, str):
            raise ProtocolError(f"tool call {call_id!r} arguments is not a string")
        if call_id in seen_ids:
            raise ProtocolError(f"duplicate tool call id {call_id!r}")
        seen_ids.add(call_id)
        calls.append(ToolCall(id=call_id, name=name, arguments=arguments, index=index))

    finish_reason = choice.get("finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise ProtocolError("finish_reason is not a string")
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
    warnings = []
    if len(choices) > 1:
        warnings.append("response returned multiple choices; using choice 0")

    return AssistantTurn(
        content=content,
        tool_calls=calls,
        finish_reason=finish_reason,
        usage=usage,
        warnings=warnings,
    )


def turn_to_message(turn: AssistantTurn) -> dict[str, Any]:
    """Build the assistant message that must be echoed back in the history."""
    message: dict[str, Any] = {"role": "assistant", "content": turn.content}
    if turn.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in turn.tool_calls
        ]
    return message
