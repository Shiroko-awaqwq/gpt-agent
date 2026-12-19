"""``gpt-agent serve``: a JSON-lines task server for other agents.

Protocol (one JSON object per line, stdout carries protocol messages only;
progress events are wrapped in ``{"type":"event","task":<id>,"event":{...}}``):

- on start:       ``{"type":"ready","protocol":1,"tools":[...],"collaborators":[...]}``
- request:        ``{"type":"task","id":"<id>","task":"...","session"?: "name"}``
- progress:       ``{"type":"event","task":"<id>","event":{...}}`` (model deltas,
                   tool calls, tool results ...)
- suspension:     ``{"type":"delegated","id":"<id>","protocol":1,
                     "pending_tool_calls":[...]}`` when a delegated tool call must be
                   executed by the caller; the caller answers with
                   ``{"type":"tool_results","id":"<id>","results":{...}}``
- final:          ``{"type":"result","id":"<id>","ok":true|false,"status":...,
                     "answer":..., "error"?: {...}, "steps":..., "usage":...}``
- control:        ``{"type":"shutdown"}`` -> ``{"type":"bye"}`` then exit 0
- introspection:  ``{"type":"list"}`` -> ``{"type":"info", ...}``

The server processes one task at a time: a task runs to completion or to a
delegated suspension before the next stdin message is read.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from dataclasses import replace
from typing import Any, Optional, TextIO

from .config import Config, resolve_config
from .delegation import (
    PROTOCOL_VERSION,
    pending_calls_to_list,
    resolve_pending_results,
    unknown_results_after_eof,
)
from .models import AgentError, EXIT_USAGE, RunResult, UsageError


class _Writer:
    def __init__(self, out: TextIO) -> None:
        self.out = out

    def send(self, payload: dict[str, Any]) -> None:
        self.out.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.out.flush()


def _read_message(stdin: TextIO) -> Optional[dict[str, Any]]:
    """Read one JSON line; None on EOF. Invalid JSON returns an error marker."""
    while True:
        line = stdin.readline()
        if line == "":
            return None
        text = line.strip()
        if not text:
            continue
        try:
            data = json.loads(text)
        except ValueError as exc:
            return {"type": "__bad__", "message": f"message is not valid JSON: {exc}"}
        if not isinstance(data, dict):
            return {"type": "__bad__", "message": "message must be a JSON object"}
        return data


def _result_message(task_id: Any, result: RunResult) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": "result",
        "id": task_id,
        "ok": result.status == "completed",
        "status": result.status,
        "reason": result.reason,
        "steps": result.steps,
        "tool_calls": result.tool_calls,
        "usage": result.usage,
        "exit_code": result.exit_code,
    }
    if result.answer is not None:
        payload["answer"] = result.answer
    if result.error is not None:
        payload["error"] = result.error
    if result.tool_errors:
        payload["tool_errors"] = result.tool_errors
    return payload


def _create_runtime(cfg: Config) -> dict[str, Any]:
    from .cli import _load_custom_tools
    from .collab import CollaboratorRunner
    from .client import OpenAIClient
    from .process import resolve_shell
    from .toolpolicy import ToolPolicy
    from .tools import ToolContext, ToolRegistry, load_tool_specs
    from .workspace import Workspace

    ws = Workspace(cfg.cwd, allow_outside=cfg.allow_outside)
    shell_spec = resolve_shell(cfg.shell)
    client = OpenAIClient(cfg.base_url, cfg.api_key, cfg.model, request_timeout=cfg.request_timeout)
    runner = CollaboratorRunner(
        cfg.collaborators, depth=cfg.delegation_depth, max_depth=cfg.max_delegation_depth
    )
    context = ToolContext(
        workspace=ws,
        shell=shell_spec,
        max_output=cfg.max_tool_output,
        shell_timeout=cfg.shell_timeout,
        collaborators=runner,
    )
    policy = ToolPolicy(cfg.tools, overrides=cfg.tool_owners)
    custom_specs = None
    if cfg.custom_tools_file:
        raw = _load_custom_tools(cfg.custom_tools_file)
        custom_specs = load_tool_specs(raw, cfg.custom_tools_file)
    registry = ToolRegistry(context, tools_mode=cfg.tools, policy=policy, extra_specs=custom_specs)
    return {
        "ws": ws,
        "shell_spec": shell_spec,
        "client": client,
        "runner": runner,
        "registry": registry,
        "policy": policy,
    }


def _parse_serve_args(argv: list[str]) -> Any:
    from .cli import _build_parser

    parser = _build_parser()
    ns = parser.parse_args(argv)
    ns.prompt = []
    ns.drive = False
    ns.print_mode = False
    ns.json_mode = False
    ns.jsonl_mode = False
    ns.tool_results = None
    ns.continue_session = False
    return ns


def _run_server(cfg: Config, stdin: TextIO, stdout: TextIO) -> int:
    from .cli import _build_agent

    writer = _Writer(stdout)
    runtime = _create_runtime(cfg)
    registry = runtime["registry"]
    ws = runtime["ws"]
    shell_spec = runtime["shell_spec"]
    client = runtime["client"]
    runner = runtime["runner"]

    writer.send(
        {
            "type": "ready",
            "protocol": PROTOCOL_VERSION,
            "pid": os.getpid(),
            "workspace": str(ws.root),
            "tools": sorted(registry.specs),
            "collaborators": runner.names(),
            "delegation_depth": runner.depth,
            "max_delegation_depth": runner.max_depth,
        }
    )

    def handle_task(msg: dict[str, Any]) -> None:
        task_id = msg.get("id")
        if not isinstance(task_id, str) or not task_id:
            task_id = "task-" + uuid.uuid4().hex[:12]
        text = msg.get("task")
        if not isinstance(text, str) or not text.strip():
            writer.send(
                {
                    "type": "result",
                    "id": task_id,
                    "ok": False,
                    "status": "error",
                    "error": {"code": "invalid_task", "message": "task must be a non-empty string"},
                }
            )
            return
        session = msg.get("session")
        if session is not None:
            if not isinstance(session, str):
                writer.send(
                    {
                        "type": "result",
                        "id": task_id,
                        "ok": False,
                        "status": "error",
                        "error": {"code": "invalid_task", "message": "session must be a string"},
                    }
                )
                return
            try:
                from .session import SessionStore

                session = SessionStore.validate_name(session)
            except UsageError as exc:
                writer.send(
                    {
                        "type": "result",
                        "id": task_id,
                        "ok": False,
                        "status": "error",
                        "error": {"code": "usage_error", "message": exc.message},
                    }
                )
                return
        cfg2 = replace(cfg, session=session, continue_session=False)
        try:
            agent, _renderer, store, state, session_name = _build_agent(
                cfg2, ws, shell_spec, registry, client
            )
        except AgentError as exc:
            writer.send(
                {
                    "type": "result",
                    "id": task_id,
                    "ok": False,
                    "status": "error",
                    "error": {"code": exc.code, "message": exc.message},
                }
            )
            return
        agent.emit = lambda event: writer.send({"type": "event", "task": task_id, "event": event})
        try:
            result = agent.run(text)
            while result.status == "delegated":
                writer.send(
                    {
                        "type": "delegated",
                        "id": task_id,
                        "protocol": PROTOCOL_VERSION,
                        "pending_tool_calls": pending_calls_to_list(result.pending_tool_calls),
                        "steps": result.steps,
                        "tool_calls": result.tool_calls,
                        "exit_code": result.exit_code,
                    }
                )
                pending_ids = [
                    c.get("id") for c in result.pending_tool_calls if isinstance(c.get("id"), str)
                ]
                msg2 = _read_message(stdin)
                if msg2 is None:
                    # Caller went away: record state_unknown and stop.
                    unknown = unknown_results_after_eof(pending_ids)
                    agent.run(None, delegate_results=unknown)
                    return
                if msg2.get("type") == "__bad__":
                    writer.send(
                        {
                            "type": "error",
                            "id": task_id,
                            "error": {"code": "bad_message", "message": msg2.get("message")},
                        }
                    )
                    continue
                if msg2.get("type") == "cancel":
                    writer.send(
                        {
                            "type": "result",
                            "id": task_id,
                            "ok": False,
                            "status": "cancelled",
                            "error": {"code": "cancelled", "message": "task cancelled by caller"},
                        }
                    )
                    return
                if msg2.get("type") != "tool_results":
                    writer.send(
                        {
                            "type": "error",
                            "id": task_id,
                            "error": {
                                "code": "tool_results_expected",
                                "message": "delegated calls are pending; send tool_results or cancel",
                            },
                        }
                    )
                    continue
                if msg2.get("id") not in (None, task_id):
                    writer.send(
                        {
                            "type": "error",
                            "id": task_id,
                            "error": {
                                "code": "id_mismatch",
                                "message": f"tool_results for {msg2.get('id')!r}, current task is {task_id!r}",
                            },
                        }
                    )
                    continue
                supplied = msg2.get("results")
                if not isinstance(supplied, dict):
                    writer.send(
                        {
                            "type": "error",
                            "id": task_id,
                            "error": {"code": "invalid_results", "message": "results must be an object"},
                        }
                    )
                    continue
                resolved = resolve_pending_results(pending_ids, supplied)
                result = agent.run(None, delegate_results=resolved)
        except AgentError as exc:
            writer.send(
                {
                    "type": "result",
                    "id": task_id,
                    "ok": False,
                    "status": "error",
                    "error": {"code": exc.code, "message": exc.message},
                }
            )
            return
        except Exception as exc:  # pragma: no cover - defensive
            writer.send(
                {
                    "type": "result",
                    "id": task_id,
                    "ok": False,
                    "status": "error",
                    "error": {"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"},
                }
            )
            return
        writer.send(_result_message(task_id, result))

    while True:
        msg = _read_message(stdin)
        if msg is None:
            return 0
        mtype = msg.get("type")
        if mtype == "__bad__":
            writer.send(
                {"type": "error", "error": {"code": "bad_message", "message": msg.get("message")}}
            )
            continue
        if mtype == "shutdown":
            writer.send({"type": "bye"})
            return 0
        if mtype == "list":
            writer.send(
                {
                    "type": "info",
                    "protocol": PROTOCOL_VERSION,
                    "workspace": str(ws.root),
                    "tools": sorted(registry.specs),
                    "collaborators": [
                        {
                            "name": name,
                            "description": spec.description,
                            "timeout": spec.timeout,
                        }
                        for name, spec in sorted(runner.specs.items())
                    ],
                    "delegation_depth": runner.depth,
                    "max_delegation_depth": runner.max_depth,
                }
            )
            continue
        if mtype == "task":
            handle_task(msg)
            continue
        if mtype == "cancel":
            # No task is running between messages; nothing to cancel.
            writer.send({"type": "cancelled", "id": msg.get("id")})
            continue
        writer.send(
            {
                "type": "error",
                "error": {
                    "code": "unknown_message_type",
                    "message": f"unknown message type {mtype!r}",
                },
            }
        )


def main(argv: Optional[list[str]] = None) -> int:
    from .cli import _configure_stdio

    _configure_stdio()
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        ns = _parse_serve_args(args)
        cfg = resolve_config(ns)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        return EXIT_USAGE
    except AgentError as exc:
        sys.stderr.write(f"gpt-agent serve: {exc.code}: {exc.message}\n")
        sys.stderr.flush()
        return exc.exit_code
    try:
        return _run_server(cfg, sys.stdin, sys.stdout)
    except KeyboardInterrupt:
        return 130
