"""The agent loop: model requests, tool execution, context trimming, loop guard."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .approval import ApprovalPolicy
from .client import OpenAIClient
from .models import (
    AgentError,
    EXIT_INCOMPLETE,
    EXIT_OK,
    ProtocolError,
    RunResult,
    ToolCall,
    ToolResult,
    UserQuit,
)
from .protocol import strict_json_loads, turn_to_message
from .tools import ToolRegistry


@dataclass
class AgentOptions:
    max_steps: int = 20
    max_tool_calls: int = 100
    max_context_chars: int = 800_000
    stream: bool = True
    reasoning_effort: Optional[str] = "medium"
    max_completion_tokens: int = 16000
    repeated_call_limit: int = 3


def estimate_message_chars(message: dict[str, Any]) -> int:
    size = 30
    content = message.get("content")
    if isinstance(content, str):
        size += len(content)
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        for call in tool_calls:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict):
                size += len(str(function.get("name") or "")) + len(str(function.get("arguments") or "")) + 30
    return size


def build_request_messages(
    system_prompt: str, history: list[dict[str, Any]], max_chars: int
) -> tuple[list[dict[str, Any]], int]:
    """Return (messages to send, number of dropped history messages).

    Trimming drops the oldest whole user turns only, so an assistant tool_calls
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


def canonical_arguments(raw: str) -> str:
    try:
        return json.dumps(
            strict_json_loads(raw), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    except Exception:
        return (raw or "").strip()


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
        registry: ToolRegistry,
        approval: ApprovalPolicy,
        *,
        system_prompt: str,
        options: Optional[AgentOptions] = None,
        history: Optional[list[dict[str, Any]]] = None,
        emit: Optional[Callable[[dict[str, Any]], None]] = None,
        save_callback: Optional[Callable[[list[dict[str, Any]]], None]] = None,
    ) -> None:
        self.client = client
        self.registry = registry
        self.approval = approval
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

    def _synthetic_result(self, call: ToolCall, code: str, message: str) -> ToolResult:
        content = json.dumps(
            {"ok": False, "error": {"code": code, "message": message}},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        self.emit(
            {
                "type": "tool.call",
                "id": call.id,
                "name": call.name,
                "arguments": call.arguments[:4000] if isinstance(call.arguments, str) else "",
                "arguments_truncated": isinstance(call.arguments, str) and len(call.arguments) > 4000,
                "preview": None,
                "target": "",
            }
        )
        self.emit(
            {
                "type": "tool.result",
                "id": call.id,
                "name": call.name,
                "ok": False,
                "error_code": code,
                "error_message": message,
                "summary": "",
                "duration_ms": 0,
                "target": "",
            }
        )
        return ToolResult(
            call_id=call.id,
            name=call.name,
            ok=False,
            content=content,
            duration_ms=0,
            error_code=code,
            error_message=message,
        )

    @staticmethod
    def _record_outcome(
        result: ToolResult,
        tool_errors: list[dict[str, Any]],
        tool_denials: list[dict[str, Any]],
    ) -> None:
        if not result.ok:
            entry = {
                "call_id": result.call_id,
                "name": result.name,
                "code": result.error_code,
                "message": result.error_message,
            }
            tool_errors.append(entry)
            if result.error_code == "approval_denied":
                tool_denials.append(entry)

    # ---------------------------------------------------------------------- run
    def run(self, user_text: str) -> RunResult:
        total_tool_calls = 0
        steps = 0
        sig_counts: dict[tuple[str, str], int] = {}
        usage_total: dict[str, int] = {}
        tool_errors: list[dict[str, Any]] = []
        tool_denials: list[dict[str, Any]] = []

        def make_result(status: str, reason: str, answer: Optional[str], exit_code: int) -> RunResult:
            return RunResult(
                status=status,
                reason=reason,
                answer=answer,
                steps=steps,
                tool_calls=total_tool_calls,
                usage=usage_total or None,
                tool_errors=tool_errors,
                tool_denials=tool_denials,
                exit_code=exit_code,
            )

        self._append({"role": "user", "content": user_text})
        self._save()
        try:
            for step in range(1, self.options.max_steps + 1):
                steps = step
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
                        "step": step,
                        "message_count": len(request_messages),
                    }
                )
                turn = self.client.chat(
                    request_messages,
                    self.registry.schemas(),
                    stream=self.options.stream,
                    reasoning_effort=self.options.reasoning_effort,
                    max_completion_tokens=self.options.max_completion_tokens,
                    on_text_delta=lambda piece: self.emit({"type": "model.delta", "text": piece}),
                )
                _add_usage(usage_total, turn.usage)
                self.emit(
                    {
                        "type": "model.turn",
                        "step": step,
                        "finish_reason": turn.finish_reason,
                        "content": turn.content,
                        "tool_calls": [{"id": c.id, "name": c.name} for c in turn.tool_calls],
                        "usage": turn.usage,
                        "warnings": turn.warnings or None,
                    }
                )
                self._append(turn_to_message(turn))
                self._save()

                if turn.finish_reason in ("length", "content_filter"):
                    # Never execute calls from a truncated/filtered response, but still
                    # record a result for each one so the history stays protocol-valid.
                    for call in turn.tool_calls:
                        result = self._synthetic_result(
                            call,
                            "incomplete_response",
                            f"finish_reason={turn.finish_reason}; the tool call was not executed "
                            "because the model response was cut off",
                        )
                        self._record_outcome(result, tool_errors, tool_denials)
                        self._append(
                            {"role": "tool", "tool_call_id": call.id, "content": result.content}
                        )
                    if turn.tool_calls:
                        self._save()
                    return make_result("incomplete", turn.finish_reason, turn.content, EXIT_INCOMPLETE)

                if turn.tool_calls:
                    if turn.finish_reason not in ("tool_calls", "stop"):
                        raise ProtocolError(
                            f"unexpected finish_reason {turn.finish_reason!r} with tool calls"
                        )
                    for position, call in enumerate(turn.tool_calls):
                        if total_tool_calls >= self.options.max_tool_calls:
                            for rest in turn.tool_calls[position:]:
                                result = self._synthetic_result(
                                    rest,
                                    "max_tool_calls",
                                    f"tool call limit ({self.options.max_tool_calls}) reached for this run",
                                )
                                self._record_outcome(result, tool_errors, tool_denials)
                                self._append(
                                    {"role": "tool", "tool_call_id": rest.id, "content": result.content}
                                )
                            self._save()
                            return make_result("incomplete", "max_tool_calls", None, EXIT_INCOMPLETE)
                        total_tool_calls += 1
                        signature = (call.name, canonical_arguments(call.arguments))
                        sig_counts[signature] = sig_counts.get(signature, 0) + 1
                        if sig_counts[signature] > self.options.repeated_call_limit:
                            result = self._synthetic_result(
                                call,
                                "loop_detected",
                                f"identical tool call {call.name!r} repeated more than "
                                f"{self.options.repeated_call_limit} times in this run; it was not "
                                "executed. Change approach or explain why it must be repeated.",
                            )
                            self._record_outcome(result, tool_errors, tool_denials)
                            self._append(
                                {"role": "tool", "tool_call_id": call.id, "content": result.content}
                            )
                            self._save()
                            continue
                        try:
                            result = self.registry.execute(call, self.approval, self.emit)
                        except UserQuit as exc:
                            aborted = self._synthetic_result(call, "user_quit", exc.message)
                            self._record_outcome(aborted, tool_errors, tool_denials)
                            self._append(
                                {"role": "tool", "tool_call_id": call.id, "content": aborted.content}
                            )
                            for rest in turn.tool_calls[position + 1 :]:
                                rest_result = self._synthetic_result(
                                    rest, "user_quit", "the run was aborted by the user"
                                )
                                self._append(
                                    {"role": "tool", "tool_call_id": rest.id, "content": rest_result.content}
                                )
                            self._save()
                            result_obj = make_result("error", exc.code, None, exc.exit_code)
                            result_obj.error = {"code": exc.code, "message": exc.message}
                            return result_obj
                        self._record_outcome(result, tool_errors, tool_denials)
                        self._append(
                            {"role": "tool", "tool_call_id": call.id, "content": result.content}
                        )
                        self._save()
                    continue

                if turn.finish_reason == "tool_calls":
                    raise ProtocolError(
                        "finish_reason is 'tool_calls' but the response contained no tool calls"
                    )
                if turn.finish_reason == "stop":
                    if turn.content is not None and turn.content.strip():
                        return make_result("completed", "stop", turn.content, EXIT_OK)
                    return make_result("incomplete", "empty_final_response", turn.content, EXIT_INCOMPLETE)
                raise ProtocolError(f"unsupported finish_reason {turn.finish_reason!r}")
        except AgentError as exc:
            result_obj = make_result("error", exc.code, None, exc.exit_code)
            result_obj.error = {"code": exc.code, "message": exc.message}
            return result_obj

        return make_result("incomplete", "max_steps", None, EXIT_INCOMPLETE)
