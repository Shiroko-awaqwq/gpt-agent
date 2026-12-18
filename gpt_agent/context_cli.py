"""``gpt-agent context``: machine-oriented session context operations.

This entry point is written for an AI agent, not for a human terminal: every
result -- success or failure -- is a single JSON object on stdout, there is no
colour, no prompt and no prose output. Exit codes follow the normal CLI table:
0 success, 2 invalid request, 5 session/filesystem error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

from .context_edit import ContextError, apply_op, apply_ops, op_list
from .config import home_dir
from .models import SessionError, UsageError
from .session import SessionStore, new_state

CONTEXT_COMMANDS = ("list", "show", "insert", "replace", "set-content", "delete", "clear", "system", "apply")
MUTATING = ("insert", "replace", "set-content", "delete", "clear", "apply")
_OP_BY_COMMAND = {
    "list": "list",
    "show": "show",
    "insert": "insert",
    "replace": "replace",
    "set-content": "set_content",
    "delete": "delete",
    "clear": "clear",
    "system": "system",
}


def _fail(code: str, message: str, *, exit_code: int, extra: Optional[dict[str, Any]] = None) -> int:
    payload: dict[str, Any] = {"ok": False, "error": {"code": code, "message": message}}
    if extra:
        payload.update(extra)
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()
    return exit_code


def _fail_dict(error: dict[str, Any], *, exit_code: int) -> int:
    payload = {"ok": False, "error": error}
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()
    return exit_code


def _succeed(payload: dict[str, Any]) -> int:
    out: dict[str, Any] = {"ok": True}
    out.update(payload)
    sys.stdout.write(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpt-agent context",
        description=(
            "Inspect or edit a session's context (messages / pending calls / system prompt). "
            "Always prints one JSON object."
        ),
        epilog=(
            "examples:\n"
            "  gpt-agent context list --session work\n"
            "  gpt-agent context show --session work --index 2\n"
            "  gpt-agent context set-content --session work --index 2 --content 'new text'\n"
            "  gpt-agent context insert --session work --index 0 --role user --content 'hi'\n"
            "  gpt-agent context delete --session work --start 3 --end 5\n"
            "  gpt-agent context system --session work --content 'you are terse'\n"
            "  gpt-agent context apply --session work --ops-file ops.json\n"
        ),
    )
    parser.add_argument("command", choices=CONTEXT_COMMANDS, help="operation to run")
    parser.add_argument("--session", metavar="NAME", required=True, help="session name")
    parser.add_argument("--cwd", metavar="PATH", default=None, help="optional workspace binding check")
    parser.add_argument("--index", type=int, default=None, help="message index (0-based)")
    parser.add_argument("--start", type=int, default=None, help="first index for list/delete ranges")
    parser.add_argument("--end", type=int, default=None, help="exclusive end index for list/delete ranges")
    parser.add_argument("--role", choices=["user", "assistant"], default=None, help="role for insert/replace")
    parser.add_argument("--content", default=None, help="text content (also used by system)")
    parser.add_argument("--content-file", metavar="PATH", default=None, help="read content from a UTF-8 file")
    parser.add_argument("--content-stdin", action="store_true", default=False, help="read content from stdin")
    parser.add_argument("--message-file", metavar="PATH", default=None, help="JSON message object for insert/replace")
    parser.add_argument("--full", action="store_true", default=False, help="list: include full messages")
    parser.add_argument("--clear", action="store_true", default=False, help="system: remove the system prompt override")
    parser.add_argument("--ops-file", metavar="PATH", default=None, help="apply: JSON array of {op, ...} objects")
    parser.add_argument("--expect-revision", type=int, default=None, help="reject the mutation unless revision matches")
    parser.add_argument("--create", action="store_true", default=False,
                        help="create the session file if it does not exist (mutating commands only)")
    return parser


def _read_path(path_str: str, what: str) -> str:
    path = Path(path_str).expanduser()
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ContextError("invalid_argument", f"cannot read {what} {path_str!r}: {exc}") from None


def _content_arg(ns: Any, *, required: bool) -> Optional[str]:
    sources = [name for name, present in (
        ("--content", ns.content is not None),
        ("--content-file", ns.content_file is not None),
        ("--content-stdin", bool(ns.content_stdin)),
    ) if present]
    if len(sources) > 1:
        raise ContextError("invalid_argument", f"use only one content source, got {', '.join(sources)}")
    if ns.content is not None:
        return ns.content
    if ns.content_file is not None:
        return _read_path(ns.content_file, "--content-file")
    if ns.content_stdin:
        return sys.stdin.read()
    if required:
        raise ContextError("invalid_argument", "a content source is required (--content, --content-file or --content-stdin)")
    return None


def _args_for(ns: Any) -> dict[str, Any]:
    args: dict[str, Any] = {}
    if ns.index is not None:
        args["index"] = ns.index
    if ns.start is not None:
        args["start"] = ns.start
    if ns.end is not None:
        args["end"] = ns.end
    if ns.message_file is not None:
        try:
            args["message"] = json.loads(_read_path(ns.message_file, "--message-file"))
        except ValueError as exc:
            raise ContextError("invalid_argument", f"--message-file is not valid JSON: {exc}") from None
        return args
    command = ns.command
    if command in ("insert", "replace"):
        if ns.role is None:
            raise ContextError("invalid_argument", f"{command}: --role is required")
        args["role"] = ns.role
        args["content"] = _content_arg(ns, required=True)
    elif command == "set-content":
        args["content"] = _content_arg(ns, required=True)
    elif command == "system":
        if ns.clear:
            args["clear"] = True
        elif ns.content is not None or ns.content_file is not None or ns.content_stdin:
            args["content"] = _content_arg(ns, required=False)
        # system with no arguments is a read of the current override
    elif command == "list":
        if ns.full:
            args["full"] = True
    return args


def _resolve_cwd(cwd: Optional[str]) -> Optional[Path]:
    if cwd is None:
        return None
    try:
        expected = Path(cwd).expanduser().resolve()
    except OSError as exc:
        raise UsageError(f"cannot resolve --cwd {cwd!r}: {exc}") from None
    if not expected.is_dir():
        raise UsageError(f"workspace directory does not exist: {expected}")
    return expected


def _load_state(
    store: SessionStore, name: str, cwd: Optional[str], *, create: bool = False
) -> dict[str, Any]:
    """Load a stored session without repairing it; verify workspace if asked."""
    expected = _resolve_cwd(cwd)
    if not store.exists(name):
        if not create:
            raise SessionError(f"session {name!r} does not exist")
        root = expected or Path(os.getcwd()).resolve()
        return new_state(name, root, "")
    state, _notes = store.load(name, expected, repair=False)
    return state


def _run_context(argv: list[str]) -> int:
    parser = _build_parser()
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        # argparse already wrote usage to stderr; mirror a JSON error on stdout.
        code = exc.code if isinstance(exc.code, int) else 2
        if code != 0:
            return _fail("usage_error", "invalid context command line (see stderr for argparse usage)", exit_code=2)
        return 0

    store = SessionStore(home_dir() / "sessions")
    try:
        name = SessionStore.validate_name(ns.session)
    except UsageError as exc:
        return _fail("usage_error", exc.message, exit_code=2)

    command = ns.command
    system_writes = (
        command == "system"
        and (ns.content is not None or ns.content_file is not None or ns.content_stdin or ns.clear)
    )
    if ns.create and command not in MUTATING and not system_writes:
        return _fail("invalid_argument", f"--create is only valid for mutating commands, not {command!r}", exit_code=2)
    try:
        state = _load_state(store, name, ns.cwd, create=ns.create)
    except SessionError as exc:
        return _fail("session_error", exc.message, exit_code=5)
    except UsageError as exc:
        return _fail("usage_error", exc.message, exit_code=2)

    # Read-only invocations never write the file; record the starting revision so
    # mutations can report the saved revision and reads report the current one.
    original_revision = state.get("revision", 0)
    if not isinstance(original_revision, int) or isinstance(original_revision, bool):
        original_revision = 0
    state.setdefault("revision", original_revision)
    try:
        if command == "apply":
            if ns.ops_file is None:
                raise ContextError("invalid_argument", "apply: --ops-file is required")
            try:
                ops = json.loads(_read_path(ns.ops_file, "--ops-file"))
            except ValueError as exc:
                raise ContextError("invalid_argument", f"--ops-file is not valid JSON: {exc}") from None
        else:
            args = _args_for(ns)
    except ContextError as exc:
        return _fail(exc.code, exc.message, exit_code=2)

    is_mutation = command in MUTATING or (
        command == "system"
        and (ns.content is not None or ns.content_file is not None or ns.content_stdin or ns.clear)
    )
    if ns.expect_revision is not None:
        current = state.get("revision", 0)
        if not isinstance(current, int) or isinstance(current, bool):
            current = 0
        if current != ns.expect_revision:
            return _fail(
                "revision_conflict",
                f"session revision is {current}, expected {ns.expect_revision}",
                exit_code=2,
                extra={"revision": current},
            )

    try:
        if command == "apply":
            results = apply_ops(state, ops)
            store.save(state)
            return _succeed(
                {
                    "op": "apply",
                    "session": name,
                    "revision": state.get("revision", 0),
                    "results": results,
                    "count": len(state.get("messages", [])),
                    "pending_tool_calls": state.get("pending_tool_calls", []),
                }
            )
        result = apply_op(state, _OP_BY_COMMAND[command], args)
    except ContextError as exc:
        err: dict[str, Any] = {"code": exc.code, "message": exc.message}
        if exc.index is not None:
            err["index"] = exc.index
        return _fail_dict(err, exit_code=2)

    if is_mutation:
        try:
            store.save(state)
        except SessionError as exc:
            return _fail("session_error", exc.message, exit_code=5)

    payload: dict[str, Any] = {"session": name, "op": _OP_BY_COMMAND[command]}
    payload.update(result)
    payload["revision"] = state.get("revision", 0)
    return _succeed(payload)


def main(argv: Optional[list[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        return _run_context(args)
    except ContextError as exc:
        return _fail(exc.code, exc.message, exit_code=2)
    except (SessionError, UsageError) as exc:
        return _fail(exc.code, exc.message, exit_code=5 if isinstance(exc, SessionError) else 2)
