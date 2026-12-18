"""Machine-facing context editing for a session transcript.

An agent that drives gpt-agent (or inspects a saved session) can inspect and
modify the message list without going through a human UI: list, show, insert,
replace, set_content, delete, clear and system prompt override. Every mutation
is validated against the chat-completions shape before it is accepted:

- assistant ``tool_calls`` must be followed immediately by matching ``tool``
  messages, except for call ids recorded as pending (delegated, awaiting the
  main agent);
- tool messages must belong to the preceding assistant tool call block;
- user/tool/system content must be a string; assistant content is a string or
  null.

Errors are ``ContextError`` with a stable ``code`` and a message; callers turn
them into JSON instead of prose.
"""

from __future__ import annotations

import copy
from typing import Any, Iterable, Optional

ALLOWED_ROLES = ("system", "user", "assistant", "tool")
INSERT_ROLES = ("user", "assistant")
PREVIEW_CHARS = 120
READ_ONLY_OPS = frozenset({"list", "show"})


class ContextError(Exception):
    """A context operation was rejected; ``code`` is stable, ``message`` is data."""

    def __init__(self, code: str, message: str, *, index: Optional[int] = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.index = index

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.index is not None:
            data["index"] = self.index
        return data


# --------------------------------------------------------------------- helpers
def _messages(state: dict[str, Any]) -> list[dict[str, Any]]:
    messages = state.get("messages")
    if not isinstance(messages, list):
        raise ContextError("invalid_state", "state has no messages list")
    return messages


def _pending(state: dict[str, Any]) -> list[str]:
    raw = state.get("pending_tool_calls")
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, str)]


def _call_ids(message: Any) -> list[str]:
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return []
    calls = message.get("tool_calls")
    if not isinstance(calls, list):
        return []
    out: list[str] = []
    for call in calls:
        if isinstance(call, dict) and isinstance(call.get("id"), str) and call["id"]:
            out.append(call["id"])
    return out


def outstanding_call_ids(messages: Iterable[dict[str, Any]]) -> list[str]:
    """Tool call ids that have no matching tool result yet, in message order."""
    items = list(messages)
    missing: list[str] = []
    index = 0
    while index < len(items):
        call_ids = _call_ids(items[index])
        if call_ids:
            recorded: set[str] = set()
            cursor = index + 1
            while (
                cursor < len(items)
                and isinstance(items[cursor], dict)
                and items[cursor].get("role") == "tool"
            ):
                call_id = items[cursor].get("tool_call_id")
                if isinstance(call_id, str):
                    recorded.add(call_id)
                cursor += 1
            for call_id in call_ids:
                if call_id not in recorded and call_id not in missing:
                    missing.append(call_id)
            index = cursor
        else:
            index += 1
    return missing


def prune_pending(messages: list[dict[str, Any]], pending: list[str]) -> list[str]:
    """Keep only pending ids that still refer to unanswered calls in messages."""
    outstanding = set(outstanding_call_ids(messages))
    return [call_id for call_id in pending if call_id in outstanding]


# ------------------------------------------------------------------ validation
def validate_transcript(
    messages: list[dict[str, Any]], pending_ids: Optional[set[str]] = None
) -> list[dict[str, Any]]:
    """Return structural issues; an empty list means the transcript is valid."""
    pending = set(pending_ids or ())
    issues: list[dict[str, Any]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if not isinstance(message, dict):
            issues.append({"code": "invalid_message", "index": index, "message": "message is not an object"})
            index += 1
            continue
        role = message.get("role")
        if role not in ALLOWED_ROLES:
            issues.append(
                {
                    "code": "invalid_role",
                    "index": index,
                    "message": f"unknown role {role!r} (allowed: {', '.join(ALLOWED_ROLES)})",
                }
            )
            index += 1
            continue
        content = message.get("content")
        if role == "assistant":
            calls = message.get("tool_calls")
            if calls:
                if not isinstance(calls, list):
                    issues.append(
                        {"code": "invalid_tool_calls", "index": index, "message": "tool_calls must be a list"}
                    )
                    index += 1
                    continue
                call_ids: list[str] = []
                seen_calls: set[str] = set()
                for position, call in enumerate(calls):
                    where = f"tool_calls[{position}]"
                    if not isinstance(call, dict):
                        issues.append(
                            {"code": "invalid_tool_calls", "index": index, "message": f"{where} is not an object"}
                        )
                        continue
                    call_id = call.get("id")
                    if not isinstance(call_id, str) or not call_id:
                        issues.append(
                            {"code": "invalid_tool_calls", "index": index, "message": f"{where} has no id"}
                        )
                        continue
                    if call_id in seen_calls:
                        issues.append(
                            {
                                "code": "invalid_tool_calls",
                                "index": index,
                                "message": f"duplicate tool call id {call_id!r}",
                            }
                        )
                    seen_calls.add(call_id)
                    call_ids.append(call_id)
                    function = call.get("function")
                    if not isinstance(function, dict):
                        issues.append(
                            {
                                "code": "invalid_tool_calls",
                                "index": index,
                                "message": f"{where} has no function object",
                            }
                        )
                        continue
                    if not isinstance(function.get("name"), str) or not function.get("name"):
                        issues.append(
                            {
                                "code": "invalid_tool_calls",
                                "index": index,
                                "message": f"{where} has no function name",
                            }
                        )
                    if not isinstance(function.get("arguments"), str):
                        issues.append(
                            {
                                "code": "invalid_tool_calls",
                                "index": index,
                                "message": f"{where} arguments must be a JSON string",
                            }
                        )
                if content is not None and not isinstance(content, str):
                    issues.append(
                        {"code": "invalid_content", "index": index, "message": "assistant content must be a string or null"}
                    )
                recorded: set[str] = set()
                cursor = index + 1
                while (
                    cursor < len(messages)
                    and isinstance(messages[cursor], dict)
                    and messages[cursor].get("role") == "tool"
                ):
                    tool_message = messages[cursor]
                    tool_id = tool_message.get("tool_call_id")
                    if not isinstance(tool_id, str) or not tool_id:
                        issues.append(
                            {"code": "invalid_tool_message", "index": cursor, "message": "tool message has no tool_call_id"}
                        )
                    elif tool_id not in call_ids:
                        issues.append(
                            {
                                "code": "orphan_tool_message",
                                "index": cursor,
                                "message": f"tool_call_id {tool_id!r} does not belong to the preceding tool call block",
                            }
                        )
                    elif tool_id in recorded:
                        issues.append(
                            {
                                "code": "duplicate_tool_result",
                                "index": cursor,
                                "message": f"duplicate tool result for {tool_id!r}",
                            }
                        )
                    else:
                        recorded.add(tool_id)
                    if not isinstance(tool_message.get("content"), str):
                        issues.append(
                            {"code": "invalid_content", "index": cursor, "message": "tool content must be a string"}
                        )
                    cursor += 1
                pending_call_ids = [cid for cid in call_ids if cid in pending]
                for call_id in call_ids:
                    if call_id not in recorded and call_id not in pending_call_ids:
                        issues.append(
                            {
                                "code": "missing_tool_result",
                                "index": index,
                                "message": f"tool call {call_id!r} has no result and is not pending",
                            }
                        )
                index = cursor
                continue
            if not isinstance(content, str):
                issues.append(
                    {"code": "invalid_content", "index": index, "message": "assistant content must be a string"}
                )
        elif role == "tool":
            issues.append(
                {
                    "code": "orphan_tool_message",
                    "index": index,
                    "message": "tool message is not preceded by an assistant tool_calls message",
                }
            )
        else:
            if not isinstance(content, str):
                issues.append(
                    {"code": "invalid_content", "index": index, "message": f"{role} content must be a string"}
                )
        index += 1
    return issues


def _commit(state: dict[str, Any], messages: list[dict[str, Any]]) -> None:
    kept_pending = prune_pending(messages, _pending(state))
    issues = validate_transcript(messages, set(kept_pending))
    if issues:
        first = issues[0]
        raise ContextError(first["code"], first["message"], index=first.get("index"))
    state["messages"] = messages
    state["pending_tool_calls"] = kept_pending


# ------------------------------------------------------------------- arguments
def _check_args(op: str, args: dict[str, Any], allowed: set[str]) -> None:
    if not isinstance(args, dict):
        raise ContextError("invalid_argument", f"{op}: arguments must be an object")
    unknown = sorted(k for k in args if k not in allowed)
    if unknown:
        raise ContextError(
            "invalid_argument",
            f"{op}: unknown argument(s): {', '.join(unknown)} (allowed: {', '.join(sorted(allowed))})",
        )


def _index_arg(op: str, args: dict[str, Any], name: str, *, required: bool = True) -> Optional[int]:
    value = args.get(name)
    if value is None:
        if required:
            raise ContextError("invalid_argument", f"{op}: missing required {name!r}")
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContextError("invalid_argument", f"{op}: {name!r} must be an integer")
    return value


def _str_arg(op: str, args: dict[str, Any], name: str, *, required: bool = True) -> Optional[str]:
    value = args.get(name)
    if value is None:
        if required:
            raise ContextError("invalid_argument", f"{op}: missing required {name!r}")
        return None
    if not isinstance(value, str):
        raise ContextError("invalid_argument", f"{op}: {name!r} must be a string")
    return value


def _range(messages: list[dict[str, Any]], index: int, op: str) -> int:
    if index < 0 or index >= len(messages):
        raise ContextError(
            "invalid_index",
            f"{op}: message index {index} out of range (0..{len(messages) - 1})",
            index=index,
        )
    return index


def _insert_index(messages: list[dict[str, Any]], index: int, op: str) -> int:
    if index < 0 or index > len(messages):
        raise ContextError(
            "invalid_index",
            f"{op}: insert index {index} out of range (0..{len(messages)})",
            index=index,
        )
    return index


def normalize_message(raw: Any) -> dict[str, Any]:
    """Validate a message supplied by a caller and return a shallow copy."""
    if not isinstance(raw, dict):
        raise ContextError("invalid_message", "message must be an object")
    message = copy.deepcopy(raw)
    role = message.get("role")
    if role not in ALLOWED_ROLES:
        raise ContextError(
            "invalid_role",
            f"role must be one of {', '.join(ALLOWED_ROLES)}, got {role!r}",
        )
    if role in INSERT_ROLES or role == "system":
        if not isinstance(message.get("content"), str):
            raise ContextError("invalid_content", f"{role} message content must be a string")
    if role == "assistant":
        if message.get("content") is None:
            pass
        elif not isinstance(message.get("content"), str):
            raise ContextError("invalid_content", "assistant content must be a string or null")
        if "tool_calls" in message and not isinstance(message.get("tool_calls"), list):
            raise ContextError("invalid_tool_calls", "tool_calls must be a list")
    if role == "tool":
        if not isinstance(message.get("content"), str):
            raise ContextError("invalid_content", "tool message content must be a string")
        if not isinstance(message.get("tool_call_id"), str) or not message.get("tool_call_id"):
            raise ContextError("invalid_tool_message", "tool message requires a string tool_call_id")
    return message


def message_digest(index: int, message: dict[str, Any], *, full: bool = False) -> dict[str, Any]:
    role = message.get("role")
    content = message.get("content")
    text = content if isinstance(content, str) else ""
    digest: dict[str, Any] = {
        "index": index,
        "role": role,
        "content_chars": len(text),
        "preview": text[:PREVIEW_CHARS],
    }
    if full:
        digest["message"] = message
    calls = message.get("tool_calls")
    if isinstance(calls, list) and calls:
        names: list[dict[str, str]] = []
        for call in calls:
            if not isinstance(call, dict):
                continue
            function = call.get("function") if isinstance(call.get("function"), dict) else {}
            names.append(
                {
                    "id": str(call.get("id") or ""),
                    "name": str(function.get("name") or ""),
                }
            )
        digest["tool_calls"] = names
    if role == "tool":
        digest["tool_call_id"] = str(message.get("tool_call_id") or "")
    return digest


# ------------------------------------------------------------------- operations
def op_list(state: dict[str, Any], args: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    args = dict(args or {})
    _check_args("list", args, {"full", "start", "end"})
    full = args.get("full", False)
    if not isinstance(full, bool):
        raise ContextError("invalid_argument", "list: 'full' must be true or false")
    messages = _messages(state)
    start = _index_arg("list", args, "start", required=False)
    end = _index_arg("list", args, "end", required=False)
    start = 0 if start is None else start
    end = len(messages) if end is None else end
    if start < 0 or end > len(messages) or start > end:
        raise ContextError(
            "invalid_range", f"list: range {start}:{end} out of range (0..{len(messages)})"
        )
    items = [
        message_digest(index, messages[index], full=full)
        for index in range(start, end)
    ]
    return {
        "session": state.get("session_id"),
        "revision": state.get("revision", 0),
        "count": len(messages),
        "pending_tool_calls": _pending(state),
        "system_prompt": state.get("system_prompt"),
        "messages": items,
    }


def op_show(state: dict[str, Any], args: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    args = dict(args or {})
    _check_args("show", args, {"index"})
    index = _index_arg("show", args, "index")
    messages = _messages(state)
    _range(messages, index, "show")
    return {
        "session": state.get("session_id"),
        "revision": state.get("revision", 0),
        "index": index,
        "message": copy.deepcopy(messages[index]),
    }


def _message_arg(op: str, args: dict[str, Any]) -> dict[str, Any]:
    if "message" in args:
        return normalize_message(args["message"])
    role = _str_arg(op, args, "role")
    content = _str_arg(op, args, "content")
    if role not in INSERT_ROLES:
        raise ContextError(
            "invalid_role", f"{op}: role must be one of {', '.join(INSERT_ROLES)} (use message for tool messages)"
        )
    return {"role": role, "content": content}


def op_insert(state: dict[str, Any], args: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    args = dict(args or {})
    _check_args("insert", args, {"index", "message", "role", "content"})
    index = _index_arg("insert", args, "index")
    message = _message_arg("insert", args)
    messages = list(_messages(state))
    _insert_index(messages, index, "insert")
    messages.insert(index, message)
    _commit(state, messages)
    return {
        "index": index,
        "count": len(messages),
        "message": message_digest(index, message),
    }


def op_replace(state: dict[str, Any], args: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    args = dict(args or {})
    _check_args("replace", args, {"index", "message", "role", "content"})
    index = _index_arg("replace", args, "index")
    message = _message_arg("replace", args)
    messages = list(_messages(state))
    _range(messages, index, "replace")
    messages[index] = message
    _commit(state, messages)
    return {"index": index, "message": message_digest(index, message)}


def op_set_content(state: dict[str, Any], args: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    args = dict(args or {})
    _check_args("set_content", args, {"index", "content"})
    index = _index_arg("set_content", args, "index")
    content = _str_arg("set_content", args, "content")
    messages = list(_messages(state))
    _range(messages, index, "set_content")
    message = dict(messages[index])
    message["content"] = content
    messages[index] = message
    _commit(state, messages)
    return {"index": index, "message": message_digest(index, message)}


def op_delete(state: dict[str, Any], args: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    args = dict(args or {})
    _check_args("delete", args, {"index", "start", "end"})
    index = _index_arg("delete", args, "index", required=False)
    start = _index_arg("delete", args, "start", required=False)
    end = _index_arg("delete", args, "end", required=False)
    messages = list(_messages(state))
    if index is not None and (start is not None or end is not None):
        raise ContextError("invalid_argument", "delete: use either index or start/end, not both")
    if index is None and start is None and end is None:
        raise ContextError("invalid_argument", "delete: index or start/end is required")
    if index is not None:
        _range(messages, index, "delete")
        deleted = [index]
    else:
        start = 0 if start is None else start
        end = len(messages) if end is None else end
        if start < 0 or end > len(messages) or start >= end:
            raise ContextError(
                "invalid_range",
                f"delete: range {start}:{end} is invalid (0..{len(messages)}, start < end)",
            )
        deleted = list(range(start, end))
    remaining = [message for position, message in enumerate(messages) if position not in set(deleted)]
    _commit(state, remaining)
    return {"deleted": deleted, "count": len(remaining)}


def op_clear(state: dict[str, Any], args: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    args = dict(args or {})
    _check_args("clear", args, set())
    count = len(_messages(state))
    _commit(state, [])
    return {"deleted": count, "count": 0}


def op_system(state: dict[str, Any], args: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    args = dict(args or {})
    _check_args("system", args, {"content", "clear"})
    clear = args.get("clear", False)
    if not isinstance(clear, bool):
        raise ContextError("invalid_argument", "system: 'clear' must be true or false")
    content = args.get("content")
    if content is not None and not isinstance(content, str):
        raise ContextError("invalid_argument", "system: 'content' must be a string")
    if clear and content is not None:
        raise ContextError("invalid_argument", "system: use either content or clear, not both")
    if clear:
        state.pop("system_prompt", None)
        return {"session": state.get("session_id"), "revision": state.get("revision", 0), "system_prompt": None}
    if content is None:
        return {"session": state.get("session_id"), "revision": state.get("revision", 0), "system_prompt": state.get("system_prompt")}
    state["system_prompt"] = content
    return {"session": state.get("session_id"), "revision": state.get("revision", 0), "system_prompt": content}


_OPS = {
    "list": op_list,
    "show": op_show,
    "insert": op_insert,
    "replace": op_replace,
    "set_content": op_set_content,
    "delete": op_delete,
    "clear": op_clear,
    "system": op_system,
}


def apply_op(state: dict[str, Any], op: str, args: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    handler = _OPS.get(op)
    if handler is None:
        raise ContextError(
            "unknown_op",
            f"unknown context op {op!r} (allowed: {', '.join(sorted(_OPS))})",
        )
    return handler(state, args or {})


def apply_ops(state: dict[str, Any], ops: Any) -> list[dict[str, Any]]:
    """Apply a batch atomically: any failure leaves ``state`` untouched."""
    if not isinstance(ops, list):
        raise ContextError("invalid_argument", "ops must be a list of operation objects")
    working = copy.deepcopy(state)
    results: list[dict[str, Any]] = []
    for position, item in enumerate(ops):
        if not isinstance(item, dict):
            raise ContextError("invalid_argument", f"operation #{position} must be an object")
        op = item.get("op")
        if not isinstance(op, str) or not op:
            raise ContextError("invalid_argument", f"operation #{position} is missing a string 'op'")
        args = {key: value for key, value in item.items() if key != "op"}
        try:
            results.append(apply_op(working, op, args))
        except ContextError as exc:
            raise ContextError(exc.code, f"operation #{position} ({op}): {exc.message}", index=exc.index) from None
    state.clear()
    state.update(working)
    return results
