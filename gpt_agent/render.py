"""Terminal and machine renderers for agent events.

Output contract:
- ``text``  : assistant text streams to stdout; notices go to stderr.
- ``print`` : only the final answer is written to stdout; notices go to stderr.
- ``json``  : one JSON object on stdout at the end; nothing else on stdout.
- ``jsonl`` : every agent event as one JSON line on stdout.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Optional, TextIO


class Palette:
    def __init__(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def _wrap(self, text: str, code: str) -> str:
        if not self.enabled or not text:
            return text
        return f"\x1b[{code}m{text}\x1b[0m"

    def bold(self, text: str) -> str:
        return self._wrap(text, "1")

    def dim(self, text: str) -> str:
        return self._wrap(text, "2")


def stream_is_tty(stream: Any) -> bool:
    """True only for a real interactive terminal.

    On Windows, Python's ``isatty()`` returns True for the NUL device (so
    ``stdin=subprocess.DEVNULL`` or ``< NUL`` would look like a terminal).
    Inspect the handle type to tell a console from NUL while still trusting
    pty-emulating terminals (e.g. mintty) whose handles are pipes.
    """
    try:
        if stream is None or not stream.isatty():
            return False
    except (OSError, ValueError, AttributeError):
        return False
    if os.name == "nt":
        try:
            import ctypes
            import msvcrt

            handle = msvcrt.get_osfhandle(stream.fileno())
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            file_type_char = 2
            if kernel32.GetFileType(handle) == file_type_char:
                mode = ctypes.c_uint32()
                if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                    return False  # character device that is not a console (NUL)
        except Exception:
            return True
    return True


def color_enabled(stream: Any, setting: str) -> bool:
    if setting == "always":
        return True
    if setting == "never":
        return False
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    return stream_is_tty(stream)


class Renderer:
    def __init__(
        self,
        mode: str,
        *,
        out: Optional[TextIO] = None,
        err: Optional[TextIO] = None,
        color: str = "auto",
    ) -> None:
        if mode not in ("text", "print", "json", "jsonl"):
            raise ValueError(f"unknown render mode {mode!r}")
        self.mode = mode
        self.out = out if out is not None else sys.stdout
        self.err = err if err is not None else sys.stderr
        self.color = color
        self._err_pal = Palette(color_enabled(self.err, color))
        self._mid_line = False
        self._printed_any = False
        self._turn_streamed = False

    def palette_for(self, stream: TextIO) -> Palette:
        return Palette(color_enabled(stream, self.color))

    # ------------------------------------------------------------------ events
    def emit(self, event: dict[str, Any]) -> None:
        event_type = event.get("type")
        if self.mode == "jsonl":
            self.out.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
            self.out.flush()
            return
        if self.mode in ("text", "print"):
            self._render_human(event_type, event)
        # json mode stays silent until finish()

    def _newline_if_mid(self) -> None:
        if self._mid_line:
            self.out.write("\n")
            self.out.flush()
            self._mid_line = False

    def _render_human(self, event_type: Any, event: dict[str, Any]) -> None:
        if event_type == "model.request":
            self._turn_streamed = False
        elif event_type == "model.delta":
            if self.mode == "text":
                text = event.get("text") or ""
                if text:
                    self.out.write(text)
                    self.out.flush()
                    self._mid_line = not text.endswith("\n")
                    self._printed_any = True
                    self._turn_streamed = True
        elif event_type == "model.turn":
            if self.mode == "text" and not self._turn_streamed:
                content = event.get("content")
                if isinstance(content, str) and content:
                    self.out.write(content)
                    self.out.flush()
                    self._mid_line = not content.endswith("\n")
                    self._printed_any = True
            self._turn_streamed = False
        elif event_type == "context.trimmed":
            dropped = event.get("dropped_messages", 0)
            self.err.write(self._err_pal.dim(f"(context trimmed: dropped {dropped} earlier message(s))") + "\n")
            self.err.flush()

    # ------------------------------------------------------------------ finish
    def finish(self, payload: dict[str, Any]) -> None:
        if self.mode == "jsonl":
            return
        if self.mode == "json":
            self.out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            self.out.flush()
            return
        if self.mode == "print":
            answer = payload.get("answer")
            if isinstance(answer, str) and answer != "":
                self.out.write(answer)
                if not answer.endswith("\n"):
                    self.out.write("\n")
                self.out.flush()
            return
        # text
        self._newline_if_mid()
        if not self._printed_any:
            answer = payload.get("answer")
            if isinstance(answer, str) and answer:
                self.out.write(answer)
                if not answer.endswith("\n"):
                    self.out.write("\n")
                self.out.flush()
        self._printed_any = False
        self._mid_line = False
        self._turn_streamed = False
