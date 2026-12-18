"""Persistent sessions: atomic JSON saves, workspace binding, crash recovery."""

from __future__ import annotations

import json
import os
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .models import SessionError, UsageError

SESSION_SCHEMA_VERSION = 1
SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
MAX_SESSION_BYTES = 64 * 1024 * 1024

STATE_UNKNOWN_CONTENT = json.dumps(
    {
        "ok": False,
        "error": {
            "code": "state_unknown",
            "message": (
                "The session was interrupted before this tool call's result was recorded. "
                "The tool may or may not have run, or the call was handed to the main agent "
                "and its result was never recorded; verify the current state before trying again."
            ),
        },
    },
    ensure_ascii=False,
    separators=(",", ":"),
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def new_state(session_id: str, workspace_root: Path | str, model: str) -> dict[str, Any]:
    now = now_iso()
    return {
        "schema_version": SESSION_SCHEMA_VERSION,
        "session_id": session_id,
        "workspace": str(workspace_root),
        "created_at": now,
        "updated_at": now,
        "model": model,
        "messages": [],
        "pending_tool_calls": [],
        "revision": 0,
    }


def repair_incomplete(
    messages: list[dict[str, Any]], pending_ids: Optional[set[str]] = None
) -> tuple[list[dict[str, Any]], list[str]]:
    """Make an interrupted transcript protocol-valid without re-running anything.

    Any assistant tool call that lacks a recorded ``tool`` result gets a synthetic
    result with code ``state_unknown`` so the model knows it must check reality
    instead of assuming the call succeeded, failed, or ran twice.

    ``pending_ids`` are calls that were deliberately handed to the main agent
    and are still waiting for a result; they are left unanswered so the caller
    can supply the result on resume.
    """
    pending = set(pending_ids or ())
    out: list[dict[str, Any]] = []
    notes: list[str] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if not isinstance(message, dict):
            raise SessionError(f"session message #{index} is not an object")
        tool_calls = message.get("tool_calls")
        if message.get("role") == "assistant" and isinstance(tool_calls, list) and tool_calls:
            out.append(message)
            call_ids: list[str] = []
            for call in tool_calls:
                if isinstance(call, dict) and isinstance(call.get("id"), str):
                    call_ids.append(call["id"])
            recorded: set[str] = set()
            cursor = index + 1
            while cursor < len(messages) and isinstance(messages[cursor], dict) and messages[cursor].get("role") == "tool":
                tool_message = messages[cursor]
                out.append(tool_message)
                call_id = tool_message.get("tool_call_id")
                if isinstance(call_id, str):
                    recorded.add(call_id)
                cursor += 1
            for call_id in call_ids:
                if call_id not in recorded and call_id not in pending:
                    out.append({"role": "tool", "tool_call_id": call_id, "content": STATE_UNKNOWN_CONTENT})
                    notes.append(call_id)
            index = cursor
        else:
            out.append(message)
            index += 1
    return out, notes


class SessionStore:
    def __init__(self, sessions_dir: Path | str) -> None:
        self.dir = Path(sessions_dir)

    @staticmethod
    def validate_name(name: str) -> str:
        if not isinstance(name, str) or not SESSION_NAME_RE.match(name):
            raise UsageError(
                "session name must be 1-64 characters of letters, digits, '.', '_' or '-', "
                "starting with a letter or digit"
            )
        return name

    def path(self, name: str) -> Path:
        self.validate_name(name)
        return self.dir / f"{name}.json"

    def exists(self, name: str) -> bool:
        path = self.path(name)
        return path.is_file() and not path.is_symlink()

    def _ensure_dir(self) -> None:
        if self.dir.exists():
            if self.dir.is_symlink():
                raise SessionError("session directory must not be a symlink")
            if not self.dir.is_dir():
                raise SessionError(f"session path is not a directory: {self.dir}")
            return
        try:
            self.dir.mkdir(parents=True, mode=0o700)
        except OSError as exc:
            raise SessionError(f"cannot create session directory {self.dir}: {exc}") from None

    def load(
        self,
        name: str,
        expected_workspace: Optional[Path | str],
        *,
        repair: bool = True,
    ) -> tuple[dict[str, Any], list[str]]:
        """Load a session.

        ``expected_workspace=None`` skips the workspace binding check (used by
        context tools that edit a session from anywhere). ``repair=False``
        returns the transcript exactly as stored, so a context edit never
        injects synthetic state_unknown results behind the caller's back.
        """
        path = self.path(name)
        if self.dir.is_symlink():
            raise SessionError("session directory must not be a symlink")
        if path.is_symlink():
            raise SessionError(f"refusing to read symlinked session file {name!r}")
        try:
            if path.stat().st_size > MAX_SESSION_BYTES:
                raise SessionError(
                    f"session {name!r} is larger than {MAX_SESSION_BYTES} bytes; refusing to load"
                )
        except OSError as exc:
            raise SessionError(f"cannot read session {name!r}: {exc}") from None
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise SessionError(f"cannot read session {name!r}: {exc}") from None
        try:
            state = json.loads(raw)
        except ValueError as exc:
            raise SessionError(f"session {name!r} is not valid JSON: {exc}") from None
        if not isinstance(state, dict):
            raise SessionError(f"session {name!r} is not a JSON object")
        if state.get("schema_version") != SESSION_SCHEMA_VERSION:
            raise SessionError(
                f"session {name!r} has unsupported schema_version {state.get('schema_version')!r}"
            )
        messages = state.get("messages")
        if not isinstance(messages, list):
            raise SessionError(f"session {name!r} has no messages list")
        workspace = state.get("workspace")
        if expected_workspace is not None:
            if not isinstance(workspace, str) or os.path.normcase(workspace) != os.path.normcase(str(expected_workspace)):
                raise SessionError(
                    f"session {name!r} belongs to workspace {workspace!r}, not {str(expected_workspace)!r}; "
                    "refusing to mix workspaces"
                )
        state["session_id"] = name
        pending_raw = state.get("pending_tool_calls")
        pending_ids = {c for c in pending_raw if isinstance(c, str)} if isinstance(pending_raw, list) else set()
        if not repair:
            return state, []
        repaired, notes = repair_incomplete(messages, pending_ids)
        state["messages"] = repaired
        if notes or pending_ids:
            # Persist the repair so the recovered transcript is stable across reloads.
            self.save(state)
        return state, notes

    def save(self, state: dict[str, Any]) -> None:
        session_id = state.get("session_id")
        if not isinstance(session_id, str):
            raise SessionError("session state has no session_id")
        path = self.path(session_id)
        self._ensure_dir()
        if path.is_symlink():
            raise SessionError(f"refusing to write symlinked session file {session_id!r}")
        revision = state.get("revision", 0)
        revision = (revision if isinstance(revision, int) and not isinstance(revision, bool) else 0) + 1
        state["revision"] = revision
        cleaned = {k: v for k, v in state.items() if not str(k).startswith("_")}
        cleaned["schema_version"] = SESSION_SCHEMA_VERSION
        cleaned["revision"] = revision
        cleaned["updated_at"] = now_iso()
        payload = json.dumps(cleaned, ensure_ascii=False, indent=2)
        tmp_path = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            if os.name != "nt":
                try:
                    os.chmod(tmp_path, 0o600)
                except OSError:
                    pass
            os.replace(tmp_path, path)
        except OSError as exc:
            raise SessionError(f"cannot save session {session_id!r}: {exc}") from None
        finally:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass

    def latest_for_workspace(self, workspace_root: Path | str) -> Optional[str]:
        if not self.dir.is_dir() or self.dir.is_symlink():
            return None
        target = os.path.normcase(str(workspace_root))
        best_name: Optional[str] = None
        best_updated = ""
        try:
            candidates = list(self.dir.glob("*.json"))
        except OSError:
            return None
        for candidate in candidates:
            if candidate.is_symlink():
                continue
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            if data.get("schema_version") != SESSION_SCHEMA_VERSION:
                continue
            ws = data.get("workspace")
            if not isinstance(ws, str) or os.path.normcase(ws) != target:
                continue
            updated = data.get("updated_at")
            if not isinstance(updated, str):
                updated = ""
            name = data.get("session_id") or candidate.stem
            if isinstance(name, str) and updated >= best_updated:
                if updated > best_updated or best_name is None:
                    best_name = name
                    best_updated = updated
        return best_name
