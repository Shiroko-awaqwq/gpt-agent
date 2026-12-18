"""The agent loop: model requests, tool routing (local/deny/delegate), context trimming."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .approval import ApprovalPolicy
from .client import OpenAIClient
from .models import (
    AgentError,
    EXIT_DELEGATED,
    EXIT_INCOMPLETE,
    EXIT_OK,
    ProtocolError,
    RunResult,
    ToolCall,
    ToolResult,
    UserQuit,
)
from .protocol import strict_json_loads, turn_to_message
from .session import STATE_UNKNOWN_CONTENT
from .tools import ToolRegistry

# A delegate handler receives the pending calls of a suspended turn and returns
# a mapping call_id -> result (a string, or a JSON-able object). It may block
# while the main agent executes the calls.
DelegateHandler = Callable[[list[dict[str, Any]]], dict[str, Any]]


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


def delegated_content(raw: Any) -> str:
    """Normalize a delegate result into the tool message content string."""
    if isinstance(raw, str):
        return raw
    if raw is None:
        return json.dumps(
            {"ok": False, "error": {"code": "delegate_no_result", "message": "the main agent returned no result"}},
            ensure_ascii=False,
            separators=(",", ":"),
        )
    return json.dumps(raw, ensure_ascii=False, separators=(",", ":"))


def parse_delegated_error(content: str) -> tuple[bool, Optional[str], Optional[str]]:
    """Return (ok, error_code, error_message) for a delegated result string."""
    try:
        payload = json.loads(content)
    except ValueError:
        return True, None, None
    if isinstance(payload, dict) and payload.get("ok") is False:
        err = payload.get("error")
        if isinstance(err, dict):
            return False, str(err.get("code") or "delegated_error"), str(err.get("message") or "")
        return False, "delegated_error", ""
    return True, None, None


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
        delegate_handler: Optional[DelegateHandler] = None,
    ) -> None:
        self.client = client
        self.registry = registry
        self.approval = approval
        self.system_prompt = system_prompt
        self.default_system_prompt = system_prompt
        self.options = options or AgentOptions()
        self.messages: list[dict[str, Any]] = list(history or [])
        self.emit = emit or (lambda event: None)
        self.save_callback = save_callback
        self.delegate_handler = delegate_handler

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
                "delegated": False,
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

    def _missing_tool_call_ids(self) -> list[str]:
        """IDs of the trailing assistant tool_calls that have no tool result yet."""
        missing: list[str] = []
        index = len(self.messages) - 1
        while index >= 0 and self.messages[index].get("role") == "tool":
            index -= 1
        if index < 0:
            return missing
        message = self.messages[index]
        calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not isinstance(calls, list) or not calls:
            return missing
        recorded = {m.get("tool_call_id") for m in self.messages[index + 1:] if m.get("role") == "tool"}
        for call in calls:
            if isinstance(call, dict) and isinstance(call.get("id"), str) and call["id"] not in recorded:
                missing.append(call["id"])
        return missing

    def _pending_payloads(self) -> list[dict[str, Any]]:
        """Reconstruct delegate payloads for trailing unanswered tool calls."""
        missing = self._missing_tool_call_ids()
        if not missing:
            return []
        index = len(self.messages) - 1
        while index >= 0 and self.messages[index].get("role") == "tool":
            index -= 1
        calls = self.messages[index].get("tool_calls") or []
        out = []
        for call in calls:
            if not isinstance(call, dict):
                continue
            call_id = call.get("id")
            if call_id not in missing:
                continue
            function = call.get("function") if isinstance(call.get("function"), dict) else {}
            out.append(
                {
                    "id": call_id,
                    "name": str(function.get("name") or ""),
                    "arguments": str(function.get("arguments") or "{}"),
                    "owner": "delegate",
                }
            )
        return out

    # ---------------------------------------------------------------------- run
    def run(
        self,
        user_text: Optional[str] = None,
        delegate_results: Optional[dict[str, Any]] = None,
    ) -> RunResult:
        """Run until the model stops, delegates, or a limit is hit.

        Three ways to use it:
        - ``run("text")``: start a turn.
        - ``run()`` / ``run(None)``: continue the existing history (session resume).
        - ``run(delegate_results={...})``: feed results for unanswered delegated
          calls back in, then let the model continue.
        """
        total_tool_calls = 0
        steps = 0
        sig_counts: dict[tuple[str, str], int] = {}
        usage_total: dict[str, int] = {}
        tool_errors: list[dict[str, Any]] = []
        tool_denials: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []

        def make_result(status: str, reason: str, answer: Optional[str], exit_code: int) -> RunResult:
            result = RunResult(
                status=status,
                reason=reason,
                answer=answer,
                steps=steps,
                tool_calls=total_tool_calls,
                usage=usage_total or None,
                tool_errors=tool_errors,
                tool_denials=tool_denials,
                pending_tool_calls=list(pending),
                exit_code=exit_code,
            )
            pending.clear()
            return result

        if user_text is not None:
            # A previous turn may have ended with delegated calls that never got
            # results. Keep the transcript protocol-valid before a new user turn.
            if delegate_results is None and self._missing_tool_call_ids():
                for call_id in self._missing_tool_call_ids():
                    self._append(
                        {"role": "tool", "tool_call_id": call_id, "content": STATE_UNKNOWN_CONTENT}
                    )
            self._append({"role": "user", "content": user_text})
            self._save()
        if delegate_results is not None:
            missing = self._missing_tool_call_ids()
            for call_id in missing:
                content = delegated_content(delegate_results.get(call_id))
                ok, error_code, error_message = parse_delegated_error(content)
                result = ToolResult(
                    call_id=call_id,
                    name="",
                    ok=ok,
                    content=content,
                    error_code=error_code,
                    error_message=error_message,
                    delegated=True,
                )
                self._record_outcome(result, tool_errors, tool_denials)
                self._append({"role": "tool", "tool_call_id": call_id, "content": content})
            if missing:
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
                    outcome = self._process_tool_calls(
                        turn.tool_calls,
                        total_tool_calls=total_tool_calls,
                        sig_counts=sig_counts,
                        tool_errors=tool_errors,
                        tool_denials=tool_denials,
                    )
                    total_tool_calls = outcome["total_tool_calls"]
                    if outcome.get("aborted") is not None:
                        err: UserQuit = outcome["aborted"]
                        result_obj = make_result("error", err.code, None, err.exit_code)
                        result_obj.error = {"code": err.code, "message": err.message}
                        return result_obj
                    if outcome.get("overflow_synthetic"):
                        for call, code, message in outcome["overflow_synthetic"]:
                            result = self._synthetic_result(call, code, message)
                            self._record_outcome(result, tool_errors, tool_denials)
                            self._append(
                                {"role": "tool", "tool_call_id": call.id, "content": result.content}
                            )
                        self._save()
                    if outcome.get("overflow_incomplete"):
                        return make_result("incomplete", "max_tool_calls", None, EXIT_INCOMPLETE)
                    batch = outcome.get("delegated")
                    if batch:
                        if self.delegate_handler is None:
                            pending = [info["payload"] for info in batch]
                            return make_result("delegated", "tool_delegation", None, EXIT_DELEGATED)
                        supplied = self.delegate_handler([info["payload"] for info in batch]) or {}
                        self._finish_delegated(batch, supplied, tool_errors, tool_denials)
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

    # ----------------------------------------------------------- tool processing
    def _finish_delegated(
        self,
        batch: list[dict[str, Any]],
        supplied: dict[str, Any],
        tool_errors: list[dict[str, Any]],
        tool_denials: list[dict[str, Any]],
    ) -> None:
        for info in batch:
            call: ToolCall = info["call"]
            content = delegated_content(supplied.get(call.id))
            ok, error_code, error_message = parse_delegated_error(content)
            result = ToolResult(
                call_id=call.id,
                name=call.name,
                ok=ok,
                content=content,
                duration_ms=0,
                error_code=error_code,
                error_message=error_message,
                preview=info.get("preview"),
                delegated=True,
            )
            self._record_outcome(result, tool_errors, tool_denials)
            self._append({"role": "tool", "tool_call_id": call.id, "content": content})
            self.emit(
                {
                    "type": "tool.result",
                    "id": call.id,
                    "name": call.name,
                    "ok": ok,
                    "error_code": error_code,
                    "error_message": error_message,
                    "summary": "",
                    "duration_ms": 0,
                    "target": info.get("target", ""),
                    "delegated": True,
                }
            )

    def _process_tool_calls(
        self,
        calls: list[ToolCall],
        *,
        total_tool_calls: int,
        sig_counts: dict[tuple[str, str], int],
        tool_errors: list[dict[str, Any]],
        tool_denials: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Execute local calls in order; on the first delegated call suspend the rest."""
        outcome: dict[str, Any] = {"total_tool_calls": total_tool_calls}
        for position, call in enumerate(calls):
            if total_tool_calls >= self.options.max_tool_calls:
                outcome["overflow_synthetic"] = [
                    (rest, "max_tool_calls", f"tool call limit ({self.options.max_tool_calls}) reached for this run")
                    for rest in calls[position:]
                ]
                outcome["overflow_incomplete"] = True
                return outcome
            total_tool_calls += 1
            route = self.registry.route(call)
            signature = (call.name, canonical_arguments(call.arguments))
            sig_counts[signature] = sig_counts.get(signature, 0) + 1
            if sig_counts[signature] > self.options.repeated_call_limit and not route.delegate:
                result = self._synthetic_result(
                    call,
                    "loop_detected",
                    f"identical tool call {call.name!r} repeated more than "
                    f"{self.options.repeated_call_limit} times in this run; it was not "
                    "executed. Change approach or explain why it must be repeated.",
                )
                self._record_outcome(result, tool_errors, tool_denials)
                self._append({"role": "tool", "tool_call_id": call.id, "content": result.content})
                self._save()
                continue

            if route.delegate:
                remaining = calls[position:]
                allowed = self.options.max_tool_calls - (total_tool_calls - 1)
                batch_infos = []
                for idx, item in enumerate(remaining):
                    if idx >= allowed:
                        break
                    self._prepare_delegate(item, batch_infos)
                extra_overflow = remaining[len(batch_infos):]
                if extra_overflow:
                    outcome["overflow_synthetic"] = [
                        (rest, "max_tool_calls", f"tool call limit ({self.options.max_tool_calls}) reached for this run")
                        for rest in extra_overflow
                    ]
                    outcome["overflow_incomplete"] = True
                total_tool_calls += max(0, len(batch_infos) - 1)
                self.emit(
                    {
                        "type": "tool.delegate",
                        "calls": [info["payload"] for info in batch_infos],
                        "count": len(batch_infos),
                    }
                )
                outcome["delegated"] = batch_infos
                outcome["total_tool_calls"] = total_tool_calls
                return outcome

            spec, args_obj, preview, error, target, started, _event = self.registry.validate_and_preview(
                call, self.emit, announce=True
            )
            if route.deny:
                if spec is None or error[0]:
                    code = error[0] if error[0] else "tool_not_allowed"
                    message = error[1] if error[0] else f"tool {call.name!r} is denied ({route.reason})"
                else:
                    code = "tool_not_allowed"
                    message = f"tool {call.name!r} is denied ({route.reason})"
                result = self.registry._finish(
                    call, started, target, preview, self.emit, False,
                    error_code=code, error_message=message,
                )
                self._record_outcome(result, tool_errors, tool_denials)
                self._append({"role": "tool", "tool_call_id": call.id, "content": result.content})
                self._save()
                continue
            if spec is None or error[0]:
                code = error[0] if error[0] else "unknown_tool"
                message = error[1] if error[0] else "unknown tool"
                result = self.registry._finish(
                    call, started, target, preview, self.emit, False,
                    error_code=code, error_message=message,
                )
                self._record_outcome(result, tool_errors, tool_denials)
                self._append({"role": "tool", "tool_call_id": call.id, "content": result.content})
                self._save()
                continue
            if spec.handler is None:
                result = self.registry._finish(
                    call, started, target, preview, self.emit, False,
                    error_code="no_local_executor",
                    error_message=f"tool {call.name!r} has no local executor",
                )
                self._record_outcome(result, tool_errors, tool_denials)
                self._append({"role": "tool", "tool_call_id": call.id, "content": result.content})
                self._save()
                continue
            try:
                result = self.registry.execute_validated(
                    call, spec, args_obj or {}, preview, target, started, self.approval, self.emit
                )
            except UserQuit as exc:
                aborted = self._synthetic_result(call, "user_quit", exc.message)
                self._record_outcome(aborted, tool_errors, tool_denials)
                self._append({"role": "tool", "tool_call_id": call.id, "content": aborted.content})
                for rest in calls[position + 1:]:
                    rest_result = self._synthetic_result(rest, "user_quit", "the run was aborted by the user")
                    self._append({"role": "tool", "tool_call_id": rest.id, "content": rest_result.content})
                self._save()
                outcome["aborted"] = exc
                outcome["total_tool_calls"] = total_tool_calls
                return outcome
            self._record_outcome(result, tool_errors, tool_denials)
            self._append({"role": "tool", "tool_call_id": call.id, "content": result.content})
            self._save()
        outcome["total_tool_calls"] = total_tool_calls
        return outcome

    def _prepare_delegate(self, item: ToolCall, batch_infos: list[dict[str, Any]]) -> None:
        spec, args_obj, preview, error, target, started, _event = self.registry.validate_and_preview(
            item, self.emit, announce=True
        )
        arguments_json: Any = None
        try:
            arguments_json = strict_json_loads(item.arguments)
        except Exception:
            arguments_json = None
        payload: dict[str, Any] = {
            "id": item.id,
            "name": item.name,
            "arguments": item.arguments,
            "arguments_json": arguments_json,
            "target": target,
            "preview": preview,
            "owner": "delegate",
            "reason": self.registry.route(item).reason,
        }
        if spec is not None:
            payload["read_only"] = spec.read_only
            payload["schema"] = spec.parameters
        if error[0]:
            payload["validation_error"] = {"code": error[0], "message": error[1]}
        batch_infos.append(
            {
                "call": item,
                "payload": payload,
                "preview": preview,
                "started": started,
                "target": target,
                "error": error,
            }
        )
