"""Interactive approval policy for side-effecting tools (write_file, edit_file, run_shell)."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any, Optional, TextIO

from .models import UsageError
from .render import Palette, color_enabled, format_preview, stream_is_tty


@dataclass
class ApprovalRequest:
    name: str
    target: str
    preview: dict[str, Any]


class ApprovalPolicy:
    """Decides whether a gated tool call may run.

    Modes: ``ask`` (prompt on the controlling terminal; deny when none exists),
    ``deny`` (refuse all gated calls), ``allow`` (auto-approve; ``--yes``).
    ``a=always`` at the prompt allows that tool for the rest of this process only.
    """

    def __init__(
        self,
        mode: str,
        *,
        input_stream: Optional[TextIO] = None,
        err_stream: Optional[TextIO] = None,
        color: str = "auto",
    ) -> None:
        if mode not in ("ask", "deny", "allow"):
            raise UsageError(f"unknown approval mode: {mode!r}")
        self.mode = mode
        self._input_stream = input_stream
        self._err_stream = err_stream
        self.color = color
        self._always: set[str] = set()
        self._always_commands: set[str] = set()

    def _err(self) -> TextIO:
        return self._err_stream if self._err_stream is not None else sys.stderr

    def _write(self, text: str) -> None:
        stream = self._err()
        stream.write(text)
        stream.flush()

    def _palette(self) -> Palette:
        return Palette(color_enabled(self._err(), self.color))

    def _open_reader(self) -> tuple[Optional[TextIO], bool]:
        if self._input_stream is not None:
            return self._input_stream, False
        if stream_is_tty(sys.stdin):
            return sys.stdin, False
        candidates = [r"\\.\CONIN$", "CONIN$"] if os.name == "nt" else ["/dev/tty"]
        for path in candidates:
            try:
                return open(path, "r", encoding="utf-8", errors="replace"), True
            except OSError:
                continue
        return None, False

    def authorize(self, request: ApprovalRequest) -> str:
        """Return one of: ``allow``, ``deny``, ``always``, ``quit``."""
        if self.mode == "allow":
            return "allow"
        if self.mode == "deny":
            return "deny"
        command: Optional[str] = None
        if request.name == "run_shell" and request.preview.get("kind") == "shell":
            command = str(request.preview.get("command", ""))
        if request.name in self._always:
            return "allow"
        if command is not None and command in self._always_commands:
            return "allow"
        reader, close = self._open_reader()
        if reader is None:
            self._write(
                f"gpt-agent: no interactive terminal available to approve {request.name}; "
                "denied (use --yes or --approval allow to auto-approve)\n"
            )
            return "deny"
        pal = self._palette()
        if command is not None:
            prompt = "Allow? [y]es / [N]o / [a]lways this exact command (this run) / [q]uit: "
        else:
            prompt = "Allow? [y]es / [N]o / [a]lways (this tool, this run) / [q]uit: "
        try:
            self._write("\n" + pal.bold(f"Approval required: {request.name}") + "\n")
            self._write(format_preview(request.preview, request.target, pal))
            while True:
                self._write(prompt)
                try:
                    line = reader.readline()
                except KeyboardInterrupt:
                    self._write("\n")
                    return "deny"
                if line == "":
                    return "deny"
                answer = line.strip().lower()
                if answer in ("", "n", "no"):
                    return "deny"
                if answer in ("y", "yes"):
                    return "allow"
                if answer in ("a", "always"):
                    if command is not None:
                        # Shell approval is scoped to this exact command only.
                        self._always_commands.add(command)
                    else:
                        self._always.add(request.name)
                    return "always"
                if answer in ("q", "quit"):
                    return "quit"
                self._write("Please answer y, n, a or q.\n")
        finally:
            if close:
                try:
                    reader.close()
                except Exception:
                    pass
