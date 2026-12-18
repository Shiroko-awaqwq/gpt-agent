"""Parent-side driver for gpt-agent --drive.

A main agent that wants gpt-agent to hand tool calls back runs it as a
subprocess and speaks the JSON-line protocol:

    driver.start()
    turn = driver.turn("do something")          # blocks until final or delegated
    while turn.type == "run.delegated":
        results = {call["id"]: my_result_for(call) for call in turn.calls}
        turn = driver.results(results)
    print(turn.event["answer"])

Deadlock guards built in here:
- stderr is drained on a background thread (gpt-agent writes progress there;
  an unread pipe would fill and block the child forever).
- reads are line based and only happen while the child is expected to speak;
  after ``run.delegated`` the driver writes before reading again.
- every wait has a timeout; on timeout the child is killed and the driver
  raises.
"""

from __future__ import annotations

import itertools
import json
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, TextIO

EVENT_TIMEOUT = 300.0
FINAL_EVENTS = ("run.completed", "run.failed", "run.incomplete", "run.cancelled")


class DriverClosed(Exception):
    """The child exited or was closed while the driver was waiting."""


@dataclass
class Turn:
    """Outcome of one wait: a delegated batch or a final event."""

    kind: str  # delegated | completed | failed | incomplete | cancelled | error
    event: dict[str, Any]
    calls: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)


class AgentDriver:
    def __init__(
        self,
        argv: Optional[list[str]] = None,
        *,
        env: Optional[dict[str, str]] = None,
        cwd: Optional[str] = None,
        on_event: Optional[Any] = None,
        timeout: float = EVENT_TIMEOUT,
    ) -> None:
        self.argv = argv if argv is not None else [sys.executable, "-m", "gpt_agent", "--drive"]
        self.env = env
        self.cwd = cwd
        self.on_event = on_event
        self.timeout = timeout
        self.proc: Optional[subprocess.Popen[str]] = None
        self._stderr_lines: list[str] = []
        self._stderr_thread: Optional[threading.Thread] = None
        self._events: "queue.Queue[Optional[dict[str, Any]]]" = queue.Queue()
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        self._reader: Optional[threading.Thread] = None
        self._request_ids = itertools.count(1)

    # ------------------------------------------------------------ process life
    def start(self) -> "AgentDriver":
        self.proc = subprocess.Popen(
            self.argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=self.env,
            cwd=self.cwd,
        )
        self._stderr_thread = threading.Thread(target=self._pump_stderr, daemon=True)
        self._stderr_thread.start()
        self._reader = threading.Thread(target=self._pump_stdout, daemon=True)
        self._reader.start()
        return self

    def _pump_stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        try:
            for line in self.proc.stderr:
                self._stderr_lines.append(line.rstrip("\n"))
        except (OSError, ValueError):
            pass

    def _pump_stdout(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self._lines.put(line)
        except (OSError, ValueError):
            pass
        finally:
            self._lines.put(None)

    def close(self) -> int:
        if self.proc is None:
            return 0
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            code = self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            code = self.proc.wait(timeout=5)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=2)
        return code

    def kill(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()

    @property
    def stderr(self) -> str:
        return "\n".join(self._stderr_lines)

    # -------------------------------------------------------------- send/recv
    def send(self, message: dict[str, Any]) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise DriverClosed("driver is not started")
        if self.proc.poll() is not None:
            raise DriverClosed(f"gpt-agent exited with {self.proc.returncode}")
        try:
            self.proc.stdin.write(json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise DriverClosed(f"cannot write to gpt-agent: {exc}") from None

    def prompt(self, text: str) -> None:
        self.send({"type": "prompt", "text": text})

    def results(self, results: dict[str, Any]) -> None:
        self.send({"type": "tool_results", "results": results})

    def cancel(self) -> None:
        self.send({"type": "cancel"})

    def context(self, op: str, args: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Run one context operation in the live process and return its result.

        The child answers with a ``context.result`` event; this call blocks
        until it arrives (or raises TimeoutError / DriverClosed).
        """
        request_id = next(self._request_ids)
        self.send({"type": "context", "req": request_id, "op": op, "args": args or {}})
        return self._wait_for_result(request_id)

    def context_ops(self, ops: list[dict[str, Any]]) -> dict[str, Any]:
        """Run an atomic batch of context operations and return its result."""
        request_id = next(self._request_ids)
        self.send({"type": "context", "req": request_id, "ops": ops})
        return self._wait_for_result(request_id)

    def context_list(self, *, full: bool = False, start: Optional[int] = None, end: Optional[int] = None) -> dict[str, Any]:
        args: dict[str, Any] = {"full": full}
        if start is not None:
            args["start"] = start
        if end is not None:
            args["end"] = end
        return self.context("list", args)

    def context_show(self, index: int) -> dict[str, Any]:
        return self.context("show", {"index": index})

    def context_set_content(self, index: int, content: str) -> dict[str, Any]:
        return self.context("set_content", {"index": index, "content": content})

    def context_insert(self, index: int, *, role: str = "user", content: str) -> dict[str, Any]:
        return self.context("insert", {"index": index, "role": role, "content": content})

    def context_delete(self, *, index: Optional[int] = None, start: Optional[int] = None, end: Optional[int] = None) -> dict[str, Any]:
        args: dict[str, Any] = {}
        if index is not None:
            args["index"] = index
        if start is not None:
            args["start"] = start
        if end is not None:
            args["end"] = end
        return self.context("delete", args)

    def context_clear(self) -> dict[str, Any]:
        return self.context("clear", {})

    def _wait_for_result(self, request_id: int) -> dict[str, Any]:
        while True:
            event = self.read_event()
            if event is None:
                raise DriverClosed("gpt-agent closed before answering the context request")
            if event.get("type") == "context.result" and event.get("req") == request_id:
                return event

    def read_event(self) -> Optional[dict[str, Any]]:
        """Read one event, or None on EOF. Waits at most ``timeout`` seconds."""
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.kill()
                if self.proc is not None:
                    try:
                        self.proc.wait(timeout=5)
                    except Exception:
                        pass
                raise TimeoutError(f"no event from gpt-agent within {self.timeout:g}s")
            try:
                line = self._lines.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                if self.proc is not None and self.proc.poll() is not None:
                    try:
                        line = self._lines.get_nowait()
                    except queue.Empty:
                        return None
                else:
                    continue
            if line is None:
                return None
            text = line.strip()
            if not text:
                continue
            try:
                event = json.loads(text)
            except ValueError:
                # stdout is supposed to be JSON only; surface it as an error event.
                event = {"type": "driver.error", "error": {"code": "non_json_stdout", "message": text[:500]}}
            if self.on_event is not None:
                self.on_event(event)
            return event

    def _wait_for_outcome(self, events: list[dict[str, Any]]) -> Turn:
        while True:
            event = self.read_event()
            if event is None:
                code = self.proc.poll() if self.proc is not None else None
                return Turn("error", {"type": "driver.closed", "exit_code": code, "stderr": self.stderr}, events=events)
            events.append(event)
            kind = event.get("type")
            if kind == "run.delegated":
                return Turn("delegated", event, list(event.get("pending_tool_calls") or []), events)
            if kind == "run.completed":
                return Turn("completed", event, events=events)
            if kind == "run.failed":
                return Turn("failed", event, events=events)
            if kind == "run.incomplete":
                return Turn("incomplete", event, events=events)
            if kind == "run.cancelled":
                return Turn("cancelled", event, events=events)

    def turn(self, text: str) -> Turn:
        """Send a prompt and block until the child delegates or finishes."""
        self.prompt(text)
        return self._wait_for_outcome([])

    def resume(self, results: dict[str, Any]) -> Turn:
        """Answer delegated calls and block until the child delegates or finishes."""
        self.results(results)
        return self._wait_for_outcome([])

    def run_to_completion(self, text: str, resolver: Any, *, max_delegations: int = 20) -> Turn:
        """Convenience: keep answering delegated batches with ``resolver(call)``."""
        turn = self.turn(text)
        rounds = 0
        while turn.kind == "delegated":
            rounds += 1
            if rounds > max_delegations:
                raise RuntimeError(f"delegation loop exceeded {max_delegations} rounds")
            results = {}
            for call in turn.calls:
                results[call["id"]] = resolver(call)
            turn = self.resume(results)
        return turn

    def __enter__(self) -> "AgentDriver":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
