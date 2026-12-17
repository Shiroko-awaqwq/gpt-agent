"""Shell resolution and bounded, timeout-safe subprocess execution."""

from __future__ import annotations

import locale
import os
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .models import UsageError, WorkspaceError


@dataclass
class ShellSpec:
    kind: str  # cmd | powershell | bash | sh
    executable: str

    def argv(self, command: str) -> list[str]:
        if self.kind == "cmd":
            return [self.executable, "/d", "/s", "/c", command]
        if self.kind == "powershell":
            # PowerShell turns a native command's non-zero exit code into 1 for the
            # host process; forward $LASTEXITCODE explicitly so run_shell reports the
            # real exit code. On its own line so a trailing "# comment" cannot eat it.
            return [
                self.executable,
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                command + "\nexit $LASTEXITCODE",
            ]
        if self.kind == "bash":
            return [self.executable, "-lc", command]
        return [self.executable, "-c", command]

    def describe(self) -> str:
        return f"{self.kind} ({self.executable})"


def _find_bash() -> Optional[str]:
    if os.name == "nt":
        candidates = [
            shutil.which("bash"),
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
        ]
        for candidate in candidates:
            if candidate and Path(candidate).is_file():
                return candidate
        return None
    found = shutil.which("bash")
    if found:
        return found
    return "/bin/bash" if Path("/bin/bash").exists() else None


def resolve_shell(requested: str = "auto") -> ShellSpec:
    """Resolve --shell into a concrete interpreter (raises UsageError if unavailable)."""
    if requested == "auto":
        if os.name == "nt":
            shell_env = os.environ.get("SHELL", "")
            if os.environ.get("MSYSTEM") or "bash" in Path(shell_env).name.lower():
                bash = _find_bash()
                if bash:
                    return ShellSpec("bash", bash)
            for name in ("pwsh", "powershell"):
                exe = shutil.which(name)
                if exe:
                    return ShellSpec("powershell", exe)
            comspec = os.environ.get("COMSPEC") or shutil.which("cmd") or "cmd.exe"
            return ShellSpec("cmd", comspec)
        bash = _find_bash()
        if bash:
            return ShellSpec("bash", bash)
        return ShellSpec("sh", shutil.which("sh") or "/bin/sh")

    if requested == "bash":
        bash = _find_bash()
        if not bash:
            raise UsageError("--shell bash requested but no bash executable was found")
        return ShellSpec("bash", bash)
    if requested == "powershell":
        exe = shutil.which("pwsh") or shutil.which("powershell")
        if not exe:
            raise UsageError("--shell powershell requested but no PowerShell executable was found")
        return ShellSpec("powershell", exe)
    if requested == "cmd":
        if os.name != "nt":
            raise UsageError("--shell cmd is only available on Windows")
        comspec = os.environ.get("COMSPEC") or shutil.which("cmd") or "cmd.exe"
        return ShellSpec("cmd", comspec)
    raise UsageError(f"unknown shell: {requested!r}")


class BoundedCapture:
    """Keep the first half and the last half of a stream, bounded by limit bytes."""

    def __init__(self, limit: int) -> None:
        self.limit = max(64, int(limit))
        self.head_limit = self.limit // 2
        self.tail_limit = self.limit - self.head_limit
        self.head = bytearray()
        self.tail = bytearray()
        self.total = 0
        self._lock = threading.Lock()

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        with self._lock:
            self.total += len(chunk)
            if len(self.head) < self.head_limit:
                take = min(self.head_limit - len(self.head), len(chunk))
                self.head.extend(chunk[:take])
                chunk = chunk[take:]
            if chunk:
                self.tail.extend(chunk)
                if len(self.tail) > self.tail_limit:
                    del self.tail[: len(self.tail) - self.tail_limit]

    def result(self) -> tuple[bytes, bool, int]:
        with self._lock:
            total = self.total
            if total <= self.limit:
                return bytes(self.head + self.tail), False, total
            omitted = total - len(self.head) - len(self.tail)
            marker = f"\n... [{omitted} bytes omitted] ...\n".encode("ascii")
            return bytes(self.head) + marker + bytes(self.tail), True, total


def _drain(stream, capture: BoundedCapture) -> None:
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            capture.feed(chunk)
    except (OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except Exception:
            pass


def decode_output(data: bytes) -> str:
    if not data:
        return ""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    if os.name == "nt":
        for encoding in (locale.getpreferredencoding(False), "gb18030"):
            if not encoding or encoding.lower().replace("-", "") == "utf8":
                continue
            try:
                return data.decode(encoding)
            except (UnicodeDecodeError, LookupError):
                pass
    return data.decode("utf-8", "replace")


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        taskkill = shutil.which("taskkill") or os.path.join(
            os.environ.get("SystemRoot", r"C:\Windows"), "System32", "taskkill.exe"
        )
        try:
            subprocess.run(
                [taskkill, "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            if proc.poll() is None:
                proc.kill()
        except OSError:
            pass
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (OSError, ProcessLookupError):
                try:
                    proc.kill()
                except OSError:
                    pass
        except Exception:
            pass


def run_shell(
    command: str,
    *,
    workspace_root: Path,
    shell: ShellSpec,
    timeout: float,
    max_output: int,
) -> dict:
    """Run one shell command in the workspace with bounded output and a hard timeout."""
    env = dict(os.environ)
    env.pop("MODELFLARE_API_KEY", None)
    argv = shell.argv(command)

    creationflags = 0
    start_new_session = False
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
            subprocess, "CREATE_NO_WINDOW", 0
        )
    else:
        start_new_session = True

    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(workspace_root),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            creationflags=creationflags,
            start_new_session=start_new_session,
        )
    except OSError as exc:
        raise WorkspaceError(f"cannot start shell {shell.executable!r}: {exc}") from None

    budget = max(256, int(max_output) - 1024)
    out_capture = BoundedCapture(budget // 2)
    err_capture = BoundedCapture(budget - budget // 2)
    reader_out = threading.Thread(target=_drain, args=(proc.stdout, out_capture), daemon=True)
    reader_err = threading.Thread(target=_drain, args=(proc.stderr, err_capture), daemon=True)
    reader_out.start()
    reader_err.start()

    started = time.monotonic()
    timed_out = False
    try:
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(proc)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
    except KeyboardInterrupt:
        _kill_tree(proc)
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        raise
    finally:
        reader_out.join(timeout=5)
        reader_err.join(timeout=5)
        for stream in (proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    duration_ms = int((time.monotonic() - started) * 1000)
    out_bytes, out_truncated, out_total = out_capture.result()
    err_bytes, err_truncated, err_total = err_capture.result()
    exit_code = proc.returncode if proc.returncode is not None else -1
    return {
        "exit_code": exit_code,
        "timed_out": timed_out,
        "duration_ms": duration_ms,
        "stdout": decode_output(out_bytes),
        "stderr": decode_output(err_bytes),
        "truncated": bool(out_truncated or err_truncated),
        "original_bytes": {"stdout": out_total, "stderr": err_total},
    }
