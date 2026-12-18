"""Delegated-tool session support: pending calls, resume, stdio driver protocol.

The main agent drives gpt-agent as a subprocess. Each line of stdout is one JSON
event (same shape as ``--jsonl``). Event types of interest to the driver:

- ``run.delegated``  : the turn stopped because tool calls were handed back.
  Carries ``pending_tool_calls`` (id, name, arguments, arguments_json, target,
  preview, owner, reason, optional validation_error).
- ``run.completed`` / ``run.failed`` / ``run.incomplete`` : turn finished.

The driver replies on stdin with one JSON object per line:

- ``{"type": "tool_results", "run": <run_id>, "results": {"<call_id>": <content>}}``
  where content is a string or any JSON value. Missing ids are recorded as
  ``delegate_no_result``.
- ``{"type": "prompt", "text": "..."}`` : next user message (REPL-style).
- ``{"type": "cancel"}`` : abort the current input phase.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Optional, TextIO

from .session import STATE_UNKNOWN_CONTENT

PROTOCOL_VERSION = 1


class DriverError(Exception):
    """Malformed or unusable driver input; reported back rather than crashing."""


def parse_driver_line(line: str) -> dict[str, Any]:
    try:
        data = json.loads(line)
    except ValueError as exc:
        raise DriverError(f"driver message is not valid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise DriverError("driver message must be a JSON object")
    msg_type = data.get("type")
    if msg_type == "tool_results":
        if not isinstance(data.get("results"), dict):
            raise DriverError("tool_results requires a 'results' object keyed by call id")
        for key in data["results"]:
            if not isinstance(key, str) or not key:
                raise DriverError("tool_results keys must be non-empty call ids")
        return data
    if msg_type == "prompt":
        if not isinstance(data.get("text"), str):
            raise DriverError("prompt requires a 'text' string")
        return data
    if msg_type == "context":
        op = data.get("op")
        ops = data.get("ops")
        if op is None and ops is None:
            raise DriverError("context requires 'op' (with optional 'args') or 'ops'")
        if op is not None and not isinstance(op, str):
            raise DriverError("context 'op' must be a string")
        if ops is not None and not isinstance(ops, list):
            raise DriverError("context 'ops' must be a list")
        if op is not None and ops is not None:
            raise DriverError("context takes either 'op' or 'ops', not both")
        if "args" in data and data["args"] is not None and not isinstance(data["args"], dict):
            raise DriverError("context 'args' must be an object")
        req = data.get("req")
        if req is not None and not (isinstance(req, str) or isinstance(req, int)):
            raise DriverError("context 'req' must be a string or integer")
        return data
    if msg_type == "cancel":
        return data
    raise DriverError(f"unknown driver message type {msg_type!r}")


def read_driver_message(stdin: TextIO) -> Optional[dict[str, Any]]:
    """Read one JSON line from stdin, or None on EOF. Blank lines are skipped."""
    while True:
        line = stdin.readline()
        if line == "":
            return None
        text = line.strip()
        if not text:
            continue
        msg = parse_driver_line(text)
        if msg.get("run") is not None and not isinstance(msg["run"], str):
            raise DriverError("'run' must be a string run id")
        return msg


def write_event(out: TextIO, event: dict[str, Any]) -> None:
    out.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
    out.flush()


def pending_calls_to_list(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "id": c.get("id"),
            "name": c.get("name"),
            "arguments": c.get("arguments"),
            "arguments_json": c.get("arguments_json"),
            "target": c.get("target", ""),
            "preview": c.get("preview"),
            "owner": "delegate",
            "reason": c.get("reason", ""),
        }
        for c in calls
    ]


def resolve_pending_results(
    pending_ids: list[str],
    results: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Fill in missing delegated results with an in-band delegate_no_result."""
    out: dict[str, Any] = {}
    supplied = results or {}
    for call_id in pending_ids:
        if call_id in supplied:
            out[call_id] = supplied[call_id]
        else:
            out[call_id] = {
                "ok": False,
                "error": {
                    "code": "delegate_no_result",
                    "message": "the main agent did not return a result for this call",
                },
            }
    return out


def unknown_results_after_eof(pending_ids: list[str]) -> dict[str, Any]:
    """When the driver goes away with calls pending, record state_unknown."""
    return {call_id: STATE_UNKNOWN_CONTENT for call_id in pending_ids}


def summarize_delegation(pending: list[dict[str, Any]]) -> str:
    names = ", ".join(str(p.get("name", "?")) for p in pending)
    return f"{len(pending)} delegated call(s): {names}"
