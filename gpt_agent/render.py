"""Terminal and machine renderers for agent events.

Output contract:
- ``text``  : assistant text streams to stdout; tool activity goes to stderr.
- ``print`` : only the final answer is written to stdout; tool activity to stderr.
- ``json``  : one JSON object on stdout at the end; nothing else on stdout.
- ``jsonl`` : every agent event as one JSON line on stdout (approval prompts on stderr).
"""

from __future__ import annotations

import json
import os
import sys
import unicodedata
from typing import Any, Optional, TextIO


def sanitize_terminal(text: str) -> str:
    """Escape control characters so untrusted text cannot spoof the terminal.

    Model-generated commands, diffs, paths and error messages are shown in the
    approval prompt and tool log; raw ESC/CR/C1/bidi characters there could
    rewrite the screen or disguise what is being approved. Newlines and tabs
    are kept; everything else control-like is rendered visibly.
    """
    out: list[str] = []
    for ch in text:
        if ch == "\n" or ch == "\t":
            out.append(ch)
            continue
        code = ord(ch)
        if code < 32 or code == 127 or 0x80 <= code <= 0x9F:
            out.append(f"\\x{code:02x}")
        elif unicodedata.category(ch) == "Cf":
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    return "".join(out)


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

    def red(self, text: str) -> str:
        return self._wrap(text, "31")

    def green(self, text: str) -> str:
        return self._wrap(text, "32")

    def yellow(self, text: str) -> str:
        return self._wrap(text, "33")

    def cyan(self, text: str) -> str:
        return self._wrap(text, "36")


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


def format_preview(preview: Optional[dict[str, Any]], target: str, pal: Palette) -> str:
    """Human-readable block shown before an approval prompt (ends with newline)."""
    preview = preview or {}
    kind = preview.get("kind")
    lines: list[str] = []
    if kind == "file_change":
        action = "create" if preview.get("new_file") else "modify"
        stats = f"+{preview.get('added', 0)} -{preview.get('removed', 0)}"
        extra = ""
        if "replacements" in preview:
            extra = f", {preview.get('replacements')} replacement(s)"
        lines.append(
            f"File: {sanitize_terminal(str(preview.get('path', target)))} "
            f"({action}{extra}, {stats}, {preview.get('bytes', 0)} bytes)"
        )
        for line in str(preview.get("diff") or "").split("\n"):
            line = sanitize_terminal(line)
            if line.startswith("+++") or line.startswith("---") or line.startswith("@@"):
                lines.append(pal.cyan(line))
            elif line.startswith("+"):
                lines.append(pal.green(line))
            elif line.startswith("-"):
                lines.append(pal.red(line))
            else:
                lines.append(line)
    elif kind == "shell":
        lines.append(f"Shell: {sanitize_terminal(str(preview.get('shell', '?')))}")
        lines.append(f"CWD: {sanitize_terminal(str(preview.get('cwd', '?')))}")
        lines.append("Command:")
        for line in sanitize_terminal(str(preview.get("command", ""))).split("\n"):
            lines.append("  " + line)
        lines.append(f"Timeout: {preview.get('timeout', '?')}s")
    else:
        lines.append(f"Tool: {sanitize_terminal(target or '?')}")
    return "\n".join(lines) + "\n"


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
        pal = self._err_pal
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
        elif event_type == "tool.call":
            if self.mode == "text":
                self._newline_if_mid()
            name = sanitize_terminal(str(event.get("name") or ""))
            target = sanitize_terminal(str(event.get("target") or ""))
            preview = event.get("preview") or {}
            suffix = ""
            if preview.get("kind") == "file_change":
                suffix = pal.dim(f" (+{preview.get('added', 0)} -{preview.get('removed', 0)})")
            line = f"{pal.cyan('→')} {pal.bold(name)}"
            if target:
                line += f" {target}"
            self.err.write(line + suffix + "\n")
            self.err.flush()
        elif event_type == "tool.approval":
            decision = event.get("decision")
            if decision in ("deny", "quit"):
                self.err.write(pal.red("  denied") + "\n")
            elif decision == "always":
                if event.get("scope") == "command":
                    note = "  allowed for this exact command in this run"
                else:
                    note = f"  allowed for every {event.get('name')} call in this run"
                self.err.write(pal.dim(note) + "\n")
            self.err.flush()
        elif event_type == "tool.result":
            if event.get("ok"):
                summary = sanitize_terminal(str(event.get("summary") or ""))
                duration = event.get("duration_ms", 0)
                extra = f" — {summary}" if summary else ""
                self.err.write(f"  {pal.green('✓')} {pal.dim(f'{duration} ms')}{extra}\n")
            else:
                code = sanitize_terminal(str(event.get("error_code") or "error"))
                message_lines = sanitize_terminal(str(event.get("error_message") or "")).splitlines()
                hint = f": {message_lines[0][:200]}" if message_lines and message_lines[0] else ""
                self.err.write(f"  {pal.red('✗')} {pal.red(code)}{pal.dim(hint)}\n")
            self.err.flush()
        elif event_type == "context.trimmed":
            dropped = event.get("dropped_messages", 0)
            self.err.write(pal.dim(f"(context trimmed: dropped {dropped} earlier message(s))") + "\n")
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
