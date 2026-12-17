"""Workspace-contained file operations and text helpers.

Every path coming from the model is resolved and checked against the workspace
root (symlinks and junctions included via ``Path.resolve``). File reads and
writes preserve the original encoding (UTF-8, UTF-8 with BOM, UTF-16 with BOM,
GB18030) and newline style (LF/CRLF) so ``edit_file`` does not rewrite files
gratuitously on Windows.
"""

from __future__ import annotations

import difflib
import fnmatch
import os
import re
import secrets
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .models import WorkspaceError

LIST_DIR_MAX = 1000
READ_HARD_LIMIT = 8 * 1024 * 1024
MAX_WRITE_BYTES = 4 * 1024 * 1024
SEARCH_MAX_FILE_BYTES = 1_000_000
SEARCH_MAX_FILES = 5000
SEARCH_SKIP_DIRS = frozenset(
    {".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache"}
)
_WIN_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def trim_utf8(text: str, max_bytes: int) -> str:
    """Truncate text to at most max_bytes of UTF-8 without splitting a character."""
    if max_bytes <= 0:
        return ""
    data = text.encode("utf-8")
    if len(data) <= max_bytes:
        return text
    return data[:max_bytes].decode("utf-8", "ignore")


def _to_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def normalize_newlines(text: str, newline: str) -> str:
    return _to_lf(text).replace("\n", newline)


def detect_newline(text: str) -> str:
    crlf = text.count("\r\n")
    lf_only = text.count("\n") - crlf
    return "\r\n" if crlf > lf_only else "\n"


def decode_text_bytes(raw: bytes, label: str = "file") -> tuple[str, str]:
    """Decode text bytes, detecting BOMs; falls back from UTF-8 to GB18030."""
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            return raw.decode("utf-8-sig"), "utf-8-sig"
        except UnicodeDecodeError as exc:
            raise WorkspaceError(f"{label}: invalid UTF-8 text: {exc}") from None
    if raw.startswith(b"\xff\xfe"):
        try:
            return raw[2:].decode("utf-16-le"), "utf-16-le-bom"
        except UnicodeDecodeError as exc:
            raise WorkspaceError(f"{label}: invalid UTF-16LE text: {exc}") from None
    if raw.startswith(b"\xfe\xff"):
        try:
            return raw[2:].decode("utf-16-be"), "utf-16-be-bom"
        except UnicodeDecodeError as exc:
            raise WorkspaceError(f"{label}: invalid UTF-16BE text: {exc}") from None
    if b"\x00" in raw[:8192]:
        raise WorkspaceError(f"{label}: file looks binary (contains NUL bytes)")
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    try:
        return raw.decode("gb18030"), "gb18030"
    except UnicodeDecodeError:
        raise WorkspaceError(f"{label}: file is not valid UTF-8 (or GB18030) text") from None


def encode_text(text: str, encoding: str, label: str = "file") -> bytes:
    try:
        if encoding == "utf-8-sig":
            return b"\xef\xbb\xbf" + text.encode("utf-8")
        if encoding == "utf-16-le-bom":
            return b"\xff\xfe" + text.encode("utf-16-le")
        if encoding == "utf-16-be-bom":
            return b"\xfe\xff" + text.encode("utf-16-be")
        return text.encode(encoding)
    except (UnicodeEncodeError, LookupError) as exc:
        raise WorkspaceError(
            f"{label}: cannot encode text as {encoding} (the file's original encoding): {exc}"
        ) from None


def make_diff(
    old_text: str,
    new_text: str,
    rel_path: str,
    *,
    new_file: bool = False,
    max_lines: int = 160,
    max_chars: int = 12000,
) -> dict[str, Any]:
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    fromfile = "/dev/null" if new_file else f"a/{rel_path}"
    tofile = f"b/{rel_path}"
    diff_lines = list(
        difflib.unified_diff(old_lines, new_lines, fromfile=fromfile, tofile=tofile, lineterm="")
    )
    added = sum(1 for line in diff_lines if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in diff_lines if line.startswith("-") and not line.startswith("---"))
    truncated = False
    shown: list[str] = []
    chars = 0
    for line in diff_lines:
        if len(shown) >= max_lines or chars + len(line) + 1 > max_chars:
            truncated = True
            break
        shown.append(line)
        chars += len(line) + 1
    if truncated:
        shown.append(f"... (diff truncated; showing {len(shown)} of {len(diff_lines)} lines)")
    return {"diff": "\n".join(shown), "added": added, "removed": removed, "truncated": truncated}


def atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write via a same-directory temp file and os.replace (atomic on POSIX and NTFS)."""
    parent = target.parent
    existing_mode: Optional[int] = None
    try:
        if target.exists():
            existing_mode = stat.S_IMODE(target.stat().st_mode)
    except OSError:
        existing_mode = None
    tmp_path = parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        with open(tmp_path, "xb") as fh:
            fh.write(data)
            try:
                fh.flush()
                os.fsync(fh.fileno())
            except OSError:
                pass
        if existing_mode is not None:
            try:
                os.chmod(tmp_path, existing_mode)
            except OSError:
                pass
        os.replace(tmp_path, target)
    except OSError as exc:
        raise WorkspaceError(f"cannot write {target.name}: {exc}") from None
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


@dataclass
class _Doc:
    raw: bytes
    text: str
    encoding: str
    newline: str


class Workspace:
    def __init__(self, root: Path | str, *, allow_outside: bool = False) -> None:
        raw_root = Path(root).expanduser()
        try:
            resolved = raw_root.resolve(strict=True)
        except OSError:
            raise WorkspaceError(f"workspace does not exist: {raw_root}") from None
        if not resolved.is_dir():
            raise WorkspaceError(f"workspace is not a directory: {resolved}")
        self.root = resolved
        self.allow_outside = allow_outside

    # ------------------------------------------------------------------ paths
    def relative(self, path: Path) -> str:
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return str(path)

    def _is_within(self, path: Path) -> bool:
        root = os.path.normcase(str(self.root))
        target = os.path.normcase(str(path))
        try:
            return os.path.commonpath([root, target]) == root
        except ValueError:
            return False

    @staticmethod
    def _check_windows_path(raw: str) -> None:
        s = raw.replace("/", "\\")
        if s.startswith("\\\\.\\") or s.startswith("\\\\?\\"):
            raise WorkspaceError("device paths are not allowed")
        body = s
        if len(body) >= 2 and body[1] == ":" and body[0].isalpha():
            body = body[2:]
        if ":" in body:
            raise WorkspaceError("NTFS alternate data streams are not allowed in paths")
        for component in [c for c in body.split("\\") if c]:
            stem = component.split(".", 1)[0].strip().upper()
            if stem in _WIN_RESERVED_NAMES:
                raise WorkspaceError(f"reserved Windows device name in path: {component!r}")

    def resolve(self, raw: str, *, must_exist: bool = False) -> Path:
        if not isinstance(raw, str):
            raise WorkspaceError("path must be a string")
        if not raw.strip():
            raise WorkspaceError("path must be a non-empty string")
        if "\x00" in raw:
            raise WorkspaceError("path contains a NUL byte")
        if os.name == "nt":
            self._check_windows_path(raw)
        candidate = Path(raw)
        if raw.startswith("~"):
            candidate = candidate.expanduser()
        if not candidate.is_absolute():
            candidate = self.root / candidate
        try:
            resolved = candidate.resolve(strict=False)
        except OSError as exc:
            raise WorkspaceError(f"cannot resolve path {raw!r}: {exc}") from None
        if not self.allow_outside and not self._is_within(resolved):
            raise WorkspaceError(f"path is outside the workspace: {raw!r} (workspace: {self.root})")
        if must_exist and not resolved.exists():
            raise WorkspaceError(f"path does not exist: {raw!r}")
        return resolved

    # ------------------------------------------------------------- list / read
    def list_dir(self, path: str = ".", *, max_entries: int = LIST_DIR_MAX) -> dict[str, Any]:
        target = self.resolve(path, must_exist=True)
        if not target.is_dir():
            raise WorkspaceError(f"not a directory: {path!r}")
        entries: list[dict[str, Any]] = []
        try:
            with os.scandir(target) as iterator:
                for entry in iterator:
                    try:
                        if entry.is_dir():
                            entries.append({"name": entry.name + "/", "type": "dir"})
                        elif entry.is_file():
                            entries.append(
                                {"name": entry.name, "type": "file", "size": entry.stat().st_size}
                            )
                        else:
                            entries.append({"name": entry.name, "type": "other"})
                    except OSError:
                        entries.append({"name": entry.name, "type": "other"})
        except PermissionError:
            raise WorkspaceError(f"permission denied listing {path!r}") from None
        except OSError as exc:
            raise WorkspaceError(f"cannot list {path!r}: {exc}") from None
        entries.sort(key=lambda e: (0 if e["type"] == "dir" else 1, str(e["name"]).lower()))
        total = len(entries)
        return {
            "path": self.relative(target),
            "entries": entries[:max_entries],
            "total": total,
            "truncated": total > max_entries,
        }

    def read_file(
        self,
        path: str,
        *,
        start_line: int = 1,
        max_lines: Optional[int] = None,
        max_bytes: int = 200_000,
    ) -> dict[str, Any]:
        target = self.resolve(path, must_exist=True)
        if target.is_dir():
            raise WorkspaceError(f"is a directory: {path!r}")
        raw = self._read_bytes(target, path, hard_limit=READ_HARD_LIMIT)
        partial_file = False
        try:
            partial_file = target.stat().st_size > len(raw)
        except OSError:
            pass
        try:
            text, encoding = decode_text_bytes(raw, path)
        except WorkspaceError:
            if not partial_file:
                raise
            text = raw.decode("utf-8", "replace")
            encoding = "utf-8"
        if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1:
            raise WorkspaceError("start_line must be an integer >= 1")
        if max_lines is not None and (
            isinstance(max_lines, bool) or not isinstance(max_lines, int) or max_lines < 1
        ):
            raise WorkspaceError("max_lines must be an integer >= 1")

        lines = text.splitlines()
        total_lines = len(lines)
        begin = start_line - 1
        if begin >= total_lines:
            selected: list[str] = []
        else:
            end = total_lines if max_lines is None else min(total_lines, begin + max_lines)
            selected = lines[begin:end]

        budget = max(256, int(max_bytes))
        out_lines: list[str] = []
        used = 0
        truncated = partial_file
        end_line = start_line - 1
        for offset, line in enumerate(selected):
            lineno = start_line + offset
            rendered = f"{lineno}\t{line}"
            need = len(rendered.encode("utf-8")) + 1
            if used + need > budget:
                remaining = budget - used - 1
                if remaining > 16:
                    out_lines.append(trim_utf8(rendered, remaining))
                    end_line = lineno
                truncated = True
                break
            out_lines.append(rendered)
            used += need
            end_line = lineno
        if not truncated and selected:
            end_line = start_line + len(selected) - 1
        return {
            "path": self.relative(target),
            "content": "\n".join(out_lines),
            "start_line": start_line,
            "end_line": end_line,
            "total_lines": total_lines,
            "truncated": truncated,
            "more_lines": end_line < total_lines,
            "encoding": encoding,
        }

    # ------------------------------------------------------------ write / edit
    def _read_bytes(self, target: Path, label: str, *, hard_limit: Optional[int] = None) -> bytes:
        try:
            with open(target, "rb") as fh:
                return fh.read() if hard_limit is None else fh.read(hard_limit)
        except FileNotFoundError:
            raise WorkspaceError(f"{label}: file not found") from None
        except IsADirectoryError:
            raise WorkspaceError(f"{label}: is a directory") from None
        except PermissionError:
            raise WorkspaceError(f"{label}: permission denied") from None
        except OSError as exc:
            raise WorkspaceError(f"{label}: cannot read: {exc}") from None

    def _read_doc(self, target: Path, label: str) -> _Doc:
        raw = self._read_bytes(target, label)
        text, encoding = decode_text_bytes(raw, label)
        return _Doc(raw=raw, text=text, encoding=encoding, newline=detect_newline(text))

    def _prepare_write(self, path: str, content: str) -> tuple[Path, bytes, bool, dict[str, Any]]:
        if not isinstance(content, str):
            raise WorkspaceError("content must be a string")
        encoded_size = len(content.encode("utf-8"))
        if encoded_size > MAX_WRITE_BYTES:
            raise WorkspaceError(
                f"content is too large ({encoded_size} bytes); limit is {MAX_WRITE_BYTES} bytes"
            )
        target = self.resolve(path)
        if target.exists() and target.is_dir():
            raise WorkspaceError(f"is a directory: {path!r}")
        existed = target.exists()
        old_text = ""
        encoding = "utf-8"
        if existed:
            doc = self._read_doc(target, path)
            old_text = doc.text
            encoding = doc.encoding
            content_to_write = normalize_newlines(content, doc.newline)
        else:
            content_to_write = content
        new_bytes = encode_text(content_to_write, encoding, path)
        rel = self.relative(target)
        diff = make_diff(old_text, content_to_write, rel, new_file=not existed)
        preview = {
            "kind": "file_change",
            "tool": "write_file",
            "path": rel,
            "new_file": not existed,
            "added": diff["added"],
            "removed": diff["removed"],
            "diff": diff["diff"],
            "diff_truncated": diff["truncated"],
            "bytes": len(new_bytes),
        }
        return target, new_bytes, existed, preview

    def write_file_preview(self, path: str, content: str) -> dict[str, Any]:
        return self._prepare_write(path, content)[3]

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        target, new_bytes, existed, preview = self._prepare_write(path, content)
        changed = True
        if existed:
            try:
                changed = target.read_bytes() != new_bytes
            except OSError:
                changed = True
        if changed:
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise WorkspaceError(f"cannot create directory for {path!r}: {exc}") from None
            atomic_write_bytes(target, new_bytes)
        return {
            "path": preview["path"],
            "bytes": len(new_bytes),
            "created": not existed,
            "changed": changed,
            "added": preview["added"],
            "removed": preview["removed"],
        }

    def _prepare_edit(
        self,
        path: str,
        old_text: str,
        new_text: str,
        expected_replacements: int = 1,
    ) -> tuple[Path, bytes, int, dict[str, Any]]:
        if not isinstance(old_text, str) or old_text == "":
            raise WorkspaceError("old_text must be a non-empty string")
        if not isinstance(new_text, str):
            raise WorkspaceError("new_text must be a string")
        if (
            isinstance(expected_replacements, bool)
            or not isinstance(expected_replacements, int)
            or expected_replacements < 1
        ):
            raise WorkspaceError("expected_replacements must be a positive integer")
        target = self.resolve(path, must_exist=True)
        if target.is_dir():
            raise WorkspaceError(f"is a directory: {path!r}")
        doc = self._read_doc(target, path)
        old_norm = normalize_newlines(old_text, doc.newline)
        new_norm = normalize_newlines(new_text, doc.newline)
        count = doc.text.count(old_norm)
        if count != expected_replacements:
            if count == 0:
                hint = (
                    "old_text was not found; read the file again and copy the exact text "
                    "(check whitespace and newlines)"
                )
            elif count > expected_replacements:
                hint = (
                    f"old_text matched {count} times; include more surrounding text to make it "
                    f"unique, or set expected_replacements={count}"
                )
            else:
                hint = (
                    f"old_text matched only {count} time(s) but "
                    f"expected_replacements={expected_replacements}"
                )
            raise WorkspaceError(
                f"edit_file: matched {count} time(s), expected {expected_replacements}; {hint}"
            )
        new_full = doc.text.replace(old_norm, new_norm)
        new_bytes = encode_text(new_full, doc.encoding, path)
        rel = self.relative(target)
        diff = make_diff(doc.text, new_full, rel, new_file=False)
        preview = {
            "kind": "file_change",
            "tool": "edit_file",
            "path": rel,
            "new_file": False,
            "replacements": count,
            "added": diff["added"],
            "removed": diff["removed"],
            "diff": diff["diff"],
            "diff_truncated": diff["truncated"],
            "bytes": len(new_bytes),
        }
        return target, new_bytes, count, preview

    def edit_file_preview(
        self, path: str, old_text: str, new_text: str, expected_replacements: int = 1
    ) -> dict[str, Any]:
        return self._prepare_edit(path, old_text, new_text, expected_replacements)[3]

    def edit_file(
        self, path: str, old_text: str, new_text: str, expected_replacements: int = 1
    ) -> dict[str, Any]:
        target, new_bytes, count, preview = self._prepare_edit(
            path, old_text, new_text, expected_replacements
        )
        atomic_write_bytes(target, new_bytes)
        return {
            "path": preview["path"],
            "replacements": count,
            "bytes": len(new_bytes),
            "added": preview["added"],
            "removed": preview["removed"],
        }

    # ------------------------------------------------------------------ search
    @staticmethod
    def _glob_match(fp: Path, rel: str, pattern: str) -> bool:
        if "/" in pattern or "\\" in pattern:
            return fnmatch.fnmatch(rel, pattern.replace("\\", "/"))
        return fnmatch.fnmatch(fp.name, pattern)

    def search_text(
        self,
        pattern: str,
        *,
        path: str = ".",
        glob: Optional[str] = None,
        ignore_case: bool = False,
        max_results: int = 100,
    ) -> dict[str, Any]:
        if not isinstance(pattern, str) or pattern == "":
            raise WorkspaceError("pattern must be a non-empty string")
        try:
            regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        except re.error as exc:
            raise WorkspaceError(f"invalid regular expression: {exc}") from None
        if isinstance(max_results, bool) or not isinstance(max_results, int) or max_results < 1:
            raise WorkspaceError("max_results must be a positive integer")
        max_results = min(max_results, 500)
        target = self.resolve(path, must_exist=True)

        matches: list[dict[str, Any]] = []
        state = {"truncated": False, "files_scanned": 0}

        def scan_file(fp: Path, rel_display: str) -> bool:
            """Returns True when scanning should stop."""
            if len(matches) >= max_results:
                state["truncated"] = True
                return True
            try:
                resolved_fp = fp.resolve(strict=False)
            except OSError:
                return False
            if not self._is_within(resolved_fp):
                return False  # symlink pointing outside the workspace
            state["files_scanned"] += 1
            try:
                if fp.stat().st_size > SEARCH_MAX_FILE_BYTES:
                    return False
                raw = fp.read_bytes()
            except OSError:
                return False
            if b"\x00" in raw[:8192]:
                return False
            try:
                text, _encoding = decode_text_bytes(raw, rel_display)
            except WorkspaceError:
                return False
            for lineno, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    snippet = line.strip()
                    if len(snippet) > 400:
                        snippet = snippet[:400] + "..."
                    matches.append({"path": rel_display, "line": lineno, "text": snippet})
                    if len(matches) >= max_results:
                        state["truncated"] = True
                        return True
            return False

        if target.is_file():
            scan_file(target, self.relative(target))
        else:
            stop = False
            for dirpath, dirnames, filenames in os.walk(target, topdown=True, followlinks=False):
                kept_dirs = []
                for name in sorted(dirnames):
                    if name.lower() in SEARCH_SKIP_DIRS:
                        continue
                    try:
                        if not self._is_within((Path(dirpath) / name).resolve(strict=False)):
                            continue  # symlink/junction leading outside the workspace
                    except OSError:
                        continue
                    kept_dirs.append(name)
                dirnames[:] = kept_dirs
                for name in sorted(filenames):
                    fp = Path(dirpath) / name
                    rel_display = self.relative(fp)
                    if glob and not self._glob_match(fp, rel_display, glob):
                        continue
                    if state["files_scanned"] >= SEARCH_MAX_FILES:
                        state["truncated"] = True
                        stop = True
                        break
                    if scan_file(fp, rel_display):
                        stop = True
                        break
                if stop:
                    break

        return {
            "pattern": pattern,
            "path": self.relative(target),
            "matches": matches,
            "match_count": len(matches),
            "files_scanned": state["files_scanned"],
            "truncated": state["truncated"],
        }
