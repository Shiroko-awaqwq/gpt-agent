"""``gpt-agent sessions``: machine-oriented listing of saved sessions.

Output is a single JSON object (no colour, no prose) so an agent can discover
session names, revisions and pending delegated calls before using
``gpt-agent context`` or ``--continue``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

from .config import home_dir
from .session import SESSION_SCHEMA_VERSION, SessionStore


def _fail(code: str, message: str, *, exit_code: int) -> int:
    payload = {"ok": False, "error": {"code": code, "message": message}}
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()
    return exit_code


def _summary(store: SessionStore, path: Path) -> Optional[dict[str, Any]]:
    if path.is_symlink():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("schema_version") != SESSION_SCHEMA_VERSION:
        return None
    name = data.get("session_id") or path.stem
    messages = data.get("messages")
    pending = data.get("pending_tool_calls")
    revision = data.get("revision", 0)
    if isinstance(revision, bool) or not isinstance(revision, int):
        revision = 0
    return {
        "session": name,
        "workspace": data.get("workspace"),
        "model": data.get("model"),
        "revision": revision,
        "messages": len(messages) if isinstance(messages, list) else 0,
        "pending_tool_calls": [c for c in pending if isinstance(c, str)] if isinstance(pending, list) else [],
        "system_prompt": isinstance(data.get("system_prompt"), str),
        "created_at": data.get("created_at"),
        "updated_at": data.get("updated_at"),
    }


def _run_sessions(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="gpt-agent sessions",
        description="List saved gpt-agent sessions as JSON.",
    )
    parser.add_argument("--workspace", metavar="PATH", default=None, help="only sessions bound to this workspace")
    parser.add_argument("--session", metavar="NAME", default=None, help="show only this session")
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        if code != 0:
            return _fail("usage_error", "invalid sessions command line (see stderr for argparse usage)", exit_code=2)
        return 0

    store = SessionStore(home_dir() / "sessions")
    if ns.session is not None:
        try:
            name = SessionStore.validate_name(ns.session)
        except Exception as exc:  # UsageError
            return _fail("usage_error", getattr(exc, "message", str(exc)), exit_code=2)
        if not store.exists(name):
            return _fail("session_error", f"session {name!r} does not exist", exit_code=5)
        summary = _summary(store, store.path(name))
        if summary is None:
            return _fail("session_error", f"session {name!r} is unreadable", exit_code=5)
        payload = {"ok": True, "session": summary}
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        sys.stdout.flush()
        return 0

    target: Optional[str] = None
    if ns.workspace:
        try:
            target = str(Path(ns.workspace).expanduser().resolve())
        except OSError as exc:
            return _fail("usage_error", f"cannot resolve --workspace: {exc}", exit_code=2)
        target = os.path.normcase(target)

    sessions: list[dict[str, Any]] = []
    if store.dir.is_dir() and not store.dir.is_symlink():
        for path in sorted(store.dir.glob("*.json")):
            summary = _summary(store, path)
            if summary is None:
                continue
            if target is not None and (
                not isinstance(summary["workspace"], str)
                or os.path.normcase(summary["workspace"]) != target
            ):
                continue
            sessions.append(summary)
    sessions.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
    payload = {"ok": True, "count": len(sessions), "sessions": sessions}
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        return _run_sessions(args)
    except Exception as exc:  # pragma: no cover - defensive
        return _fail("internal_error", f"{type(exc).__name__}: {exc}", exit_code=1)
