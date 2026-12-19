"""Agent-to-agent collaboration: delegate a task to another configured agent.

A *collaborator* is an external command that speaks the ``gpt-agent serve``
protocol (JSON lines on stdin/stdout). ``CollaboratorRunner`` spawns it, sends
one task, collects events until a final ``result``, and returns a structured
dict that fits the tool-result convention (``{"ok": ...}``).

Safety: every nested call increments ``GPT_AGENT_DELEGATION_DEPTH``; the runner
refuses to start a new collaborator once ``depth >= max_depth``.
"""

from __future__ import annotations

import itertools
import json
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .models import UsageError

DEPTH_ENV = "GPT_AGENT_DELEGATION_DEPTH"
PROTOCOL_VERSION = 1
MAX_DELEGATION_DEPTH_LIMIT = 10


class CollabError(Exception):
    """A delegation failure with a stable ``code`` (used as tool-result error code)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def to_result(self) -> dict[str, Any]:
        return {"ok": False, "error": {"code": self.code, "message": self.message}}


@dataclass
class CollaboratorSpec:
    name: str
    argv: list[str]
    description: str = ""
    timeout: float = 120.0
    cwd: Optional[str] = None

    def describe(self) -> str:
        text = " ".join(self.argv) if self.argv else ""
        return f"{self.name}: {text}" + (f" — {self.description}" if self.description else "")


_NAME_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")


def parse_collaborators(raw: Any, where: str) -> dict[str, CollaboratorSpec]:
    """Validate a ``[collaborators.NAME]`` table (or JSON object) into specs."""
    if not isinstance(raw, dict):
        raise UsageError(f"collaborators in {where} must be a table keyed by name")
    out: dict[str, CollaboratorSpec] = {}
    for name, table in raw.items():
        if not isinstance(name, str) or not name or len(name) > 64 or any(c not in _NAME_CHARS for c in name):
            raise UsageError(
                f"collaborator name {name!r} in {where} must be 1-64 chars of letters, digits, '.', '_' or '-'"
            )
        if not isinstance(table, dict):
            raise UsageError(f"collaborators.{name} in {where} must be a table")
        allowed = {"argv", "description", "timeout", "cwd"}
        unknown = sorted(k for k in table if k not in allowed)
        if unknown:
            raise UsageError(
                f"unknown key(s) in collaborators.{name} ({where}): {', '.join(unknown)} "
                f"(allowed: {', '.join(sorted(allowed))})"
            )
        argv = table.get("argv")
        if (
            not isinstance(argv, list)
            or not argv
            or not all(isinstance(part, str) and part for part in argv)
        ):
            raise UsageError(
                f"collaborators.{name}.argv in {where} must be a non-empty list of non-empty strings"
            )
        description = table.get("description", "")
        if not isinstance(description, str):
            raise UsageError(f"collaborators.{name}.description in {where} must be a string")
        timeout = table.get("timeout", 120.0)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not (0 < float(timeout) <= 3600):
            raise UsageError(f"collaborators.{name}.timeout in {where} must be a number in (0, 3600]")
        cwd = table.get("cwd")
        if cwd is not None and not isinstance(cwd, str):
            raise UsageError(f"collaborators.{name}.cwd in {where} must be a string")
        out[name] = CollaboratorSpec(
            name=name, argv=list(argv), description=description, timeout=float(timeout), cwd=cwd
        )
    return out


def current_depth(env: Optional[dict[str, str]] = None) -> int:
    raw = (env if env is not None else os.environ).get(DEPTH_ENV, "")
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return 0
    return max(0, value)


class _LineReader:
    """Read lines from a stream on a daemon thread so waits can take a timeout."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            for line in self._stream:
                self._queue.put(line)
        except (OSError, ValueError):
            pass
        finally:
            self._queue.put(None)

    def get(self, timeout: float) -> Optional[str]:
        """Return the next line, None on EOF; raises TimeoutError after ``timeout``."""
        try:
            line = self._queue.get(timeout=max(0.0, timeout))
        except queue.Empty:
            raise TimeoutError() from None
        if line is None:
            return None
        return line.rstrip("\r\n")

    def close(self) -> None:
        try:
            self._stream.close()
        except Exception:
            pass


class _StderrDrain:
    """Drain a child's stderr so it can never block on a full pipe."""

    def __init__(self, stream: Any, limit: int = 200) -> None:
        self._stream = stream
        self._lines: list[str] = []
        self._limit = limit
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            for line in self._stream:
                with self._lock:
                    self._lines.append(line.rstrip("\r\n"))
                    if len(self._lines) > self._limit:
                        del self._lines[: len(self._lines) - self._limit]
        except (OSError, ValueError):
            pass
        finally:
            try:
                self._stream.close()
            except Exception:
                pass

    def tail(self, count: int = 10) -> str:
        with self._lock:
            return "\n".join(self._lines[-count:])


class CollaboratorRunner:
    """Run a task on a configured collaborator agent via its ``serve`` protocol."""

    def __init__(
        self,
        specs: dict[str, CollaboratorSpec],
        *,
        depth: int = 0,
        max_depth: int = 2,
        base_env: Optional[dict[str, str]] = None,
    ) -> None:
        self.specs = dict(specs)
        self.depth = int(depth)
        self.max_depth = int(max_depth)
        self._base_env = base_env

    # ------------------------------------------------------------------ queries
    def names(self) -> list[str]:
        return sorted(self.specs)

    def __bool__(self) -> bool:
        return bool(self.specs)

    def describe(self) -> str:
        if not self.specs:
            return "(none configured)"
        return "; ".join(self.specs[name].describe() for name in sorted(self.specs))

    def can_delegate(self) -> bool:
        return self.depth < self.max_depth

    # --------------------------------------------------------------------- run
    def run(
        self,
        task: str,
        *,
        collaborator: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        """Delegate ``task`` and return a tool-result-shaped dict.

        Errors are returned as ``{"ok": False, "error": {...}}`` rather than
        raised so the calling model sees them and can adapt.
        """
        if not isinstance(task, str) or not task.strip():
            return CollabError("invalid_task", "task must be a non-empty string").to_result()
        if not self.specs:
            return CollabError("no_collaborators", "no collaborator agents are configured").to_result()
        if self.depth >= self.max_depth:
            return CollabError(
                "delegation_depth_exceeded",
                f"delegation depth {self.depth} has reached the limit {self.max_depth}",
            ).to_result()
        name = collaborator or self.specs and sorted(self.specs)[0]
        if not isinstance(name, str) or name not in self.specs:
            known = ", ".join(sorted(self.specs))
            return CollabError(
                "unknown_collaborator", f"unknown collaborator {name!r}; configured: {known}"
            ).to_result()
        spec = self.specs[name]
        wait = float(timeout) if timeout is not None else spec.timeout
        if wait <= 0 or wait > 3600:
            return CollabError("invalid_timeout", "timeout must be between 0 and 3600 seconds").to_result()

        env = dict(self._base_env if self._base_env is not None else os.environ)
        env[DEPTH_ENV] = str(self.depth + 1)
        try:
            proc = subprocess.Popen(
                spec.argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                cwd=spec.cwd,
            )
        except OSError as exc:
            return CollabError(
                "collaborator_start_failed", f"cannot start collaborator {name!r}: {exc}"
            ).to_result()

        assert proc.stdout is not None and proc.stdin is not None and proc.stderr is not None
        stdout = _LineReader(proc.stdout)
        stderr = _StderrDrain(proc.stderr)
        request_id = f"deleg-{next(_ids)}"
        deadline = time.monotonic() + wait

        def remaining() -> float:
            return deadline - time.monotonic()

        def send(obj: dict[str, Any]) -> None:
            proc.stdin.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
            proc.stdin.flush()

        try:
            # Handshake: the server announces itself with {"type":"ready"}.
            while True:
                if remaining() <= 0:
                    raise TimeoutError()
                try:
                    line = stdout.get(remaining())
                except TimeoutError:
                    return CollabError(
                        "delegation_timeout",
                        f"collaborator {name!r} did not become ready within {wait:g}s",
                    ).to_result()
                if line is None:
                    return CollabError(
                        "collaborator_failed",
                        f"collaborator {name!r} exited before becoming ready: {stderr.tail()}",
                    ).to_result()
                try:
                    msg = json.loads(line)
                except ValueError:
                    # Skip non-protocol noise on stdout and keep waiting.
                    continue
                if isinstance(msg, dict) and msg.get("type") == "ready":
                    break
                if isinstance(msg, dict) and msg.get("type") == "error":
                    err = msg.get("error")
                    return CollabError(
                        "collaborator_failed",
                        f"collaborator {name!r} failed to start: {err}",
                    ).to_result()

            send({"type": "task", "id": request_id, "task": task})
            while True:
                if remaining() <= 0:
                    raise TimeoutError()
                try:
                    line = stdout.get(remaining())
                except TimeoutError:
                    return CollabError(
                        "delegation_timeout",
                        f"collaborator {name!r} did not finish within {wait:g}s",
                    ).to_result()
                if line is None:
                    return CollabError(
                        "collaborator_failed",
                        f"collaborator {name!r} exited without a result: {stderr.tail()}",
                    ).to_result()
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                mtype = msg.get("type")
                if mtype == "result":
                    if msg.get("id") not in (None, request_id):
                        continue
                    return _result_from_message(msg, name)
                if mtype == "delegated":
                    # The nested agent asked *its* caller to execute tools. We do
                    # not execute them here; answer with an in-band error so the
                    # nested agent can continue or fail cleanly.
                    pending = msg.get("pending_tool_calls") or []
                    results = {}
                    for call in pending:
                        if isinstance(call, dict) and isinstance(call.get("id"), str):
                            results[call["id"]] = {
                                "ok": False,
                                "error": {
                                    "code": "nested_delegation_unsupported",
                                    "message": (
                                        "the calling agent cannot execute delegated tool calls "
                                        "for a nested collaborator"
                                    ),
                                },
                            }
                    send({"type": "tool_results", "id": request_id, "results": results})
                    continue
                if mtype == "error":
                    return CollabError(
                        "collaborator_failed", f"collaborator {name!r} error: {msg.get('error')}"
                    ).to_result()
                # "event" or anything else: ignore.
        except TimeoutError:
            return CollabError(
                "delegation_timeout", f"collaborator {name!r} did not respond within {wait:g}s"
            ).to_result()
        except (BrokenPipeError, OSError) as exc:
            return CollabError(
                "collaborator_failed", f"lost connection to collaborator {name!r}: {exc}"
            ).to_result()
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=2)
            except Exception:
                proc.kill()
                try:
                    proc.wait(timeout=2)
                except Exception:
                    pass
            stdout.close()

    def close(self) -> None:
        """Nothing persistent to close; kept for symmetry with other runners."""


_ids = itertools.count(1)


def _result_from_message(msg: dict[str, Any], collaborator: str) -> dict[str, Any]:
    status = msg.get("status")
    if msg.get("ok") is False or status in ("error", "failed"):
        error = msg.get("error")
        if not isinstance(error, dict):
            error = {"code": "collaborator_failed", "message": str(error or "collaborator reported failure")}
        return {
            "ok": False,
            "collaborator": collaborator,
            "status": status or "error",
            "error": error,
        }
    payload: dict[str, Any] = {
        "ok": True,
        "collaborator": collaborator,
        "status": status or "completed",
    }
    for key in ("answer", "steps", "usage", "session", "tool_calls"):
        if key in msg and msg[key] is not None:
            payload[key] = msg[key]
    return payload
