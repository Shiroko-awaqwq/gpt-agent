"""The agent loop: a single model request plus conversation history."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from .client import OpenAIClient
from .models import (
    AgentError,
    EXIT_INCOMPLETE,
    EXIT_OK,
    ProtocolError,
    RunResult,
)
from .protocol import turn_to_message


@dataclass
class AgentOptions:
    max_context_chars: int = 800_000
    stream: bool = True
    reasoning_effort: Optional[str] = "medium"
    max_completion_tokens: int = 16000


def estimate_message_chars(message: dict[str, Any]) -> int:
    size = 30
    content = message.get("content")
    if isinstance(content, str):
        size += len(content)
    return size


def build_request_messages(
    system_prompt: str, history: list[dict[str, Any]], max_chars: int
) -> tuple[list[dict[str, Any]], int]:
    """Return (messages to send, number of dropped history messages).

    Trimming drops the oldest whole user turns only, so a legacy tool_calls
    message is never separated from its tool results. The stored history is not
    modified; this only affects the copy sent to the model.
    """
    system_message = {"role": "system", "content": system_prompt}
    messages = [system_message] + list(history)
    total = sum(estimate_message_chars(m) for m in messages)
    if total <= max_chars or len(history) <= 1:
        return messages, 0

    groups: list[list[dict[str, Any]]] = []
    for message in history:
        if message.get("role") == "user" or not groups:
            groups.append([message])
        else:
            groups[-1].append(message)

    dropped = 0
    while len(groups) > 1 and total > max_chars:
        group = groups.pop(0)
        dropped += len(group)
        total -= sum(estimate_message_chars(m) for m in group)
    if dropped:
        messages = [system_message] + [m for group in groups for m in group]
    return messages, dropped


def _add_usage(total: dict[str, int], usage: Any) -> None:
    if not isinstance(usage, dict):
        return
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            total[key] = total.get(key, 0) + value


class Agent:
    def __init__(
        self,
        client: OpenAIClient,
        *,
        system_prompt: str,
        options: Optional[AgentOptions] = None,
        history: Optional[list[dict[str, Any]]] = None,
        emit: Optional[Callable[[dict[str, Any]], None]] = None,
        save_callback: Optional[Callable[[list[dict[str, Any]]], None]] = None,
    ) -> None:
        self.client = client
        self.system_prompt = system_prompt
        self.options = options or AgentOptions()
        self.messages: list[dict[str, Any]] = list(history or [])
        self.emit = emit or (lambda event: None)
        self.save_callback = save_callback

    # ------------------------------------------------------------------ helpers
    def _append(self, message: dict[str, Any]) -> None:
        self.messages.append(message)

    def _save(self) -> None:
        if self.save_callback is not None:
            self.save_callback(self.messages)

    # ---------------------------------------------------------------------- run
    def run(self, user_text: str) -> RunResult:
        usage_total: dict[str, int] = {}
        steps = 1

        def make_result(status: str, reason: str, answer: Optional[str], exit_code: int) -> RunResult:
            return RunResult(
                status=status,
                reason=reason,
                answer=answer,
                steps=steps,
                usage=usage_total or None,
                exit_code=exit_code,
            )

        self._append({"role": "user", "content": user_text})
        self._save()
        try:
            request_messages, dropped = build_request_messages(
                self.system_prompt, self.messages, self.options.max_context_chars
            )
            if dropped:
                self.emit(
                    {
                        "type": "context.trimmed",
                        "dropped_messages": dropped,
                        "remaining_messages": len(request_messages) - 1,
                    }
                )
            self.emit(
                {
                    "type": "model.request",
                    "step": steps,
                    "message_count": len(request_messages),
                }
            )
            turn = self.client.chat(
                request_messages,
                stream=self.options.stream,
                reasoning_effort=self.options.reasoning_effort,
                max_completion_tokens=self.options.max_completion_tokens,
                on_text_delta=lambda piece: self.emit({"type": "model.delta", "text": piece}),
            )
            _add_usage(usage_total, turn.usage)
            self.emit(
                {
                    "type": "model.turn",
                    "step": steps,
                    "finish_reason": turn.finish_reason,
                    "content": turn.content,
                    "usage": turn.usage,
                    "warnings": turn.warnings or None,
                }
            )
            self._append(turn_to_message(turn))
            self._save()

            if turn.finish_reason in ("length", "content_filter"):
                return make_result("incomplete", turn.finish_reason, turn.content, EXIT_INCOMPLETE)
            if turn.finish_reason == "stop":
                if turn.content is not None and turn.content.strip():
                    return make_result("completed", "stop", turn.content, EXIT_OK)
                return make_result("incomplete", "empty_final_response", turn.content, EXIT_INCOMPLETE)
            raise ProtocolError(f"unsupported finish_reason {turn.finish_reason!r}")
        except AgentError as exc:
            result_obj = make_result("error", exc.code, None, exc.exit_code)
            result_obj.error = {"code": exc.code, "message": exc.message}
            return result_obj
