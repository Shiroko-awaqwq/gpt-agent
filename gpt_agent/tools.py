"""Tool schemas, argument validation, approval gating and execution."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from . import process
from .approval import ApprovalPolicy, ApprovalRequest
from .collab import CollaboratorRunner
from .models import AgentError, ToolCall, ToolResult, UsageError, UserQuit
from .protocol import strict_json_loads
from .toolpolicy import ToolPolicy, ToolRouting
from .workspace import Workspace, trim_utf8

MAX_ARGUMENT_BYTES = 64 * 1024
ALL_TOOL_NAMES = ("list_dir", "read_file", "write_file", "edit_file", "search_text", "run_shell")


@dataclass
class ToolContext:
    workspace: Workspace
    shell: process.ShellSpec
    max_output: int
    shell_timeout: float
    collaborators: Optional["CollaboratorRunner"] = None


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    read_only: bool
    handler: Optional[Callable[[dict[str, Any], ToolContext, bool], dict[str, Any]]]


# --------------------------------------------------------------------- validation
def validate_value(schema: dict[str, Any], value: Any, where: str = "arguments") -> list[str]:
    """Validate against the tiny JSON-schema subset used by the tool definitions."""
    errors: list[str] = []
    expected = schema.get("type", "object")
    if expected == "object":
        if not isinstance(value, dict):
            return [f"{where}: must be an object"]
        props = schema.get("properties") or {}
        for key in schema.get("required") or []:
            if key not in value:
                errors.append(f"{key}: required field is missing")
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    allowed = ", ".join(sorted(props))
                    errors.append(f"{key}: unknown field (allowed: {allowed})")
        for key, item in value.items():
            if key in props:
                errors.extend(validate_value(props[key], item, key))
    elif expected == "string":
        if not isinstance(value, str):
            errors.append(f"{where}: must be a string")
        else:
            if "minLength" in schema and len(value) < schema["minLength"]:
                errors.append(f"{where}: must be at least {schema['minLength']} character(s)")
            if "maxLength" in schema and len(value) > schema["maxLength"]:
                errors.append(f"{where}: must be at most {schema['maxLength']} character(s)")
            if "enum" in schema and value not in schema["enum"]:
                errors.append(f"{where}: must be one of {', '.join(map(str, schema['enum']))}")
    elif expected == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            errors.append(f"{where}: must be an integer")
        else:
            if "minimum" in schema and value < schema["minimum"]:
                errors.append(f"{where}: must be >= {schema['minimum']}")
            if "maximum" in schema and value > schema["maximum"]:
                errors.append(f"{where}: must be <= {schema['maximum']}")
    elif expected == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{where}: must be a number")
        else:
            if "minimum" in schema and value < schema["minimum"]:
                errors.append(f"{where}: must be >= {schema['minimum']}")
            if "maximum" in schema and value > schema["maximum"]:
                errors.append(f"{where}: must be <= {schema['maximum']}")
    elif expected == "boolean":
        if not isinstance(value, bool):
            errors.append(f"{where}: must be true or false")
    else:
        errors.append(f"{where}: unsupported schema type {expected!r}")
    return errors


def apply_defaults(schema: dict[str, Any], value: Any) -> Any:
    if not isinstance(value, dict) or schema.get("type") != "object":
        return value
    props = schema.get("properties") or {}
    out = dict(value)
    for key, prop in props.items():
        if key not in out and "default" in prop:
            default = prop["default"]
            if isinstance(default, (list, dict)):
                default = json.loads(json.dumps(default))
            out[key] = default
    return out


# ----------------------------------------------------------------------- handlers
def _h_list_dir(args: dict[str, Any], ctx: ToolContext, dry_run: bool) -> dict[str, Any]:
    max_entries = max(10, min(1000, ctx.max_output // 128))
    return ctx.workspace.list_dir(args.get("path", "."), max_entries=max_entries)


def _h_read_file(args: dict[str, Any], ctx: ToolContext, dry_run: bool) -> dict[str, Any]:
    return ctx.workspace.read_file(
        args["path"],
        start_line=args.get("start_line", 1),
        max_lines=args.get("max_lines"),
        max_bytes=max(256, ctx.max_output - 1024),
    )


def _h_write_file(args: dict[str, Any], ctx: ToolContext, dry_run: bool) -> dict[str, Any]:
    if dry_run:
        return ctx.workspace.write_file_preview(args["path"], args["content"])
    return ctx.workspace.write_file(args["path"], args["content"])


def _h_edit_file(args: dict[str, Any], ctx: ToolContext, dry_run: bool) -> dict[str, Any]:
    if dry_run:
        return ctx.workspace.edit_file_preview(
            args["path"], args["old_text"], args["new_text"], args.get("expected_replacements", 1)
        )
    return ctx.workspace.edit_file(
        args["path"], args["old_text"], args["new_text"], args.get("expected_replacements", 1)
    )


def _h_search_text(args: dict[str, Any], ctx: ToolContext, dry_run: bool) -> dict[str, Any]:
    return ctx.workspace.search_text(
        args["pattern"],
        path=args.get("path", "."),
        glob=args.get("glob"),
        ignore_case=args.get("ignore_case", False),
        max_results=args.get("max_results", 100),
    )


def _h_run_shell(args: dict[str, Any], ctx: ToolContext, dry_run: bool) -> dict[str, Any]:
    command = args["command"]
    timeout = args.get("timeout", ctx.shell_timeout)
    if dry_run:
        return {
            "kind": "shell",
            "command": command,
            "shell": ctx.shell.describe(),
            "cwd": str(ctx.workspace.root),
            "timeout": timeout,
        }
    return process.run_shell(
        command,
        workspace_root=ctx.workspace.root,
        shell=ctx.shell,
        timeout=float(timeout),
        max_output=ctx.max_output,
    )


def _h_delegate_task(args: dict[str, Any], ctx: ToolContext, dry_run: bool) -> dict[str, Any]:
    runner = ctx.collaborators
    if runner is None or not runner.specs:
        raise AgentError("no_collaborators", code="no_collaborators")
    if dry_run:
        return {
            "kind": "delegated_task",
            "collaborator": args.get("collaborator") or sorted(runner.specs)[0],
            "task": str(args.get("task", ""))[:200],
            "depth": runner.depth,
            "max_depth": runner.max_depth,
        }
    result = runner.run(
        args["task"],
        collaborator=args.get("collaborator"),
        timeout=args.get("timeout"),
    )
    if not result.get("ok"):
        err = result.get("error") if isinstance(result.get("error"), dict) else {}
        raise AgentError(
            str(err.get("message") or "delegation failed"),
            code=str(err.get("code") or "delegation_failed"),
        )
    return result


# ------------------------------------------------------------------------- specs
def _build_specs(ctx: ToolContext) -> dict[str, ToolSpec]:
    specs = [
        ToolSpec(
            name="list_dir",
            description=(
                "List files and directories in a workspace directory (non-recursive). "
                "Directory names end with '/'; file entries include their size in bytes."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory relative to the workspace root. Defaults to '.'.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
            read_only=True,
            handler=_h_list_dir,
        ),
        ToolSpec(
            name="read_file",
            description=(
                "Read a text file from the workspace. Returns lines prefixed with their 1-based "
                "line number and tab. Supports start_line/max_lines for large files. Binary "
                "files are rejected. Output is bounded; use ranges for very large files."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to the workspace root."},
                    "start_line": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 1,
                        "description": "First line to return (1-based).",
                    },
                    "max_lines": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Maximum number of lines to return.",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            read_only=True,
            handler=_h_read_file,
        ),
        ToolSpec(
            name="write_file",
            description=(
                "Create or overwrite a text file in the workspace with the given full content. "
                "Shows a diff for approval when the file already exists. Preserves the existing "
                "file's encoding and newline style. Prefer edit_file for small changes."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to the workspace root."},
                    "content": {"type": "string", "description": "Full new text content of the file."},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            read_only=False,
            handler=_h_write_file,
        ),
        ToolSpec(
            name="edit_file",
            description=(
                "Replace an exact substring in a text file. old_text must match the file exactly "
                "(newlines are normalized to the file's style) and must occur exactly "
                "expected_replacements times (default 1); otherwise the edit is refused and the "
                "file is untouched. Preserves encoding, BOM and newline style."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to the workspace root."},
                    "old_text": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            "Exact existing text to replace. Include enough surrounding context "
                            "so it matches the intended location."
                        ),
                    },
                    "new_text": {
                        "type": "string",
                        "description": "Replacement text (may be empty to delete).",
                    },
                    "expected_replacements": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 1,
                        "description": "Exact number of occurrences old_text must match.",
                    },
                },
                "required": ["path", "old_text", "new_text"],
                "additionalProperties": False,
            },
            read_only=False,
            handler=_h_edit_file,
        ),
        ToolSpec(
            name="search_text",
            description=(
                "Search text files under a workspace path using a Python regular expression. "
                "Skips binary files, files over 1 MB, and common vendor/cache directories "
                "(.git, node_modules, __pycache__, .venv, ...). Returns path, line number and "
                "matching line text."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Python regular expression (case-sensitive unless ignore_case).",
                    },
                    "path": {
                        "type": "string",
                        "default": ".",
                        "description": "File or directory to search, relative to the workspace root.",
                    },
                    "glob": {
                        "type": "string",
                        "description": "Only search files matching this glob (e.g. '*.py'); may include '/' for relative paths.",
                    },
                    "ignore_case": {"type": "boolean", "default": False},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 500, "default": 100},
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
            read_only=True,
            handler=_h_search_text,
        ),
        ToolSpec(
            name="run_shell",
            description=(
                f"Run a shell command in the workspace through {ctx.shell.describe()}. "
                "Runs with the current user's full permissions (NOT sandboxed). Non-interactive: "
                "stdin is closed. Returns exit_code, stdout, stderr and truncation flags. "
                f"Default timeout: {ctx.shell_timeout:g}s; on timeout the process tree is killed."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 32768,
                        "description": "Shell command to run. Keep it non-interactive.",
                    },
                    "timeout": {
                        "type": "number",
                        "minimum": 0.5,
                        "maximum": 3600,
                        "description": f"Timeout in seconds (default {ctx.shell_timeout:g}).",
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
            read_only=False,
            handler=_h_run_shell,
        ),
    ]
    if ctx.collaborators is not None and ctx.collaborators.specs:
        names = ", ".join(ctx.collaborators.names())
        specs.append(
            ToolSpec(
                name="delegate_task",
                description=(
                    "Delegate a self-contained subtask to another configured AI agent and get its "
                    "answer back. Use it when the task benefits from a separate agent/session or a "
                    f"specialized collaborator. Configured collaborators: {names}. "
                    f"Delegation depth {ctx.collaborators.depth}/{ctx.collaborators.max_depth}."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "task": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 16000,
                            "description": "Complete, self-contained task description for the other agent.",
                        },
                        "collaborator": {
                            "type": "string",
                            "description": f"Collaborator name; one of: {names}. Card default: the first.",
                        },
                        "timeout": {
                            "type": "number",
                            "minimum": 1,
                            "maximum": 3600,
                            "description": "Timeout in seconds; defaults to the collaborator's configured timeout.",
                        },
                    },
                    "required": ["task"],
                    "additionalProperties": False,
                },
                read_only=True,
                handler=_h_delegate_task,
            )
        )
    return {spec.name: spec for spec in specs}


# -------------------------------------------------------------------- registry
def _describe_target(name: str, args: dict[str, Any]) -> str:
    if name == "list_dir":
        return str(args.get("path", "."))
    if name in ("read_file", "write_file", "edit_file"):
        return str(args.get("path", ""))
    if name == "search_text":
        return f"{args.get('pattern', '')!r} in {args.get('path', '.')}"
    if name == "run_shell":
        return str(args.get("command", ""))[:200].replace("\n", " ")
    return ""


def _summarize(name: str, payload: dict[str, Any]) -> str:
    if name == "list_dir":
        total = payload.get("total", 0)
        shown = len(payload.get("entries") or [])
        text = f"{shown} of {total} entries"
        if payload.get("truncated"):
            text += " (truncated)"
        return text
    if name == "read_file":
        total = payload.get("total_lines")
        if not total:
            return "empty file"
        text = f"lines {payload.get('start_line')}-{payload.get('end_line')} of {total}"
        if payload.get("truncated"):
            text += " (truncated)"
        if payload.get("more_lines"):
            text += " (more lines available)"
        return text
    if name == "write_file":
        text = f"{payload.get('bytes', 0)} bytes"
        if payload.get("created"):
            text += " created"
        elif not payload.get("changed", True):
            text += " (unchanged)"
        else:
            text += f" (+{payload.get('added', 0)} -{payload.get('removed', 0)})"
        return text
    if name == "edit_file":
        return (
            f"{payload.get('replacements', 0)} replacement(s) "
            f"(+{payload.get('added', 0)} -{payload.get('removed', 0)})"
        )
    if name == "search_text":
        text = f"{payload.get('match_count', 0)} match(es), {payload.get('files_scanned', 0)} files scanned"
        if payload.get("truncated"):
            text += " (truncated)"
        return text
    if name == "run_shell":
        if payload.get("timed_out"):
            return f"timed out after {payload.get('duration_ms', 0)} ms"
        text = f"exit {payload.get('exit_code')}, {payload.get('duration_ms', 0)} ms"
        if payload.get("truncated"):
            text += " (output truncated)"
        return text
    return ""



# ------------------------------------------------------------ custom tool specs
def load_tool_specs(raw: Any, source: str) -> dict[str, ToolSpec]:
    """Load custom (delegated-only) tool definitions from a list of dicts."""
    if not isinstance(raw, list):
        raise UsageError(f"{source} must be a list of tool definitions")
    out: dict[str, ToolSpec] = {}
    for index, item in enumerate(raw):
        where = f"{source}[{index}]"
        if not isinstance(item, dict):
            raise UsageError(f"{where} must be an object")
        allowed = {"name", "description", "parameters", "read_only"}
        unknown = sorted(k for k in item if k not in allowed)
        if unknown:
            raise UsageError(
                f"unknown key(s) in {where}: {', '.join(unknown)} "
                f"(allowed: {', '.join(sorted(allowed))})"
            )
        name = item.get("name")
        if not isinstance(name, str) or not name or len(name) > 64:
            raise UsageError(f"{where}.name must be a 1-64 character string")
        if name in ALL_TOOL_NAMES:
            raise UsageError(f"{where}.name {name!r} collides with a built-in tool")
        description = item.get("description")
        if not isinstance(description, str) or not description.strip():
            raise UsageError(f"{where}.description must be a non-empty string")
        parameters = item.get("parameters")
        if parameters is None:
            parameters = {"type": "object", "properties": {}, "additionalProperties": False}
        if not isinstance(parameters, dict) or parameters.get("type") != "object":
            raise UsageError(f"{where}.parameters must be a JSON schema object with type=object")
        read_only = item.get("read_only", False)
        if not isinstance(read_only, bool):
            raise UsageError(f"{where}.read_only must be true or false")
        if name in out:
            raise UsageError(f"duplicate custom tool {name!r} in {source}")
        out[name] = ToolSpec(
            name=name,
            description=description,
            parameters=parameters,
            read_only=read_only,
            handler=None,
        )
    return out

class ToolRegistry:
    def __init__(
        self,
        context: ToolContext,
        *,
        tools_mode: str = "all",
        policy: Optional["ToolPolicy"] = None,
        extra_specs: Optional[dict[str, ToolSpec]] = None,
    ) -> None:
        self.context = context
        self.tools_mode = tools_mode
        full = _build_specs(context)
        custom = dict(extra_specs or {})
        for name in custom:
            if name in full:
                raise ValueError(f"custom tool {name!r} collides with a built-in tool")
        full.update(custom)
        self.all_specs: dict[str, ToolSpec] = full
        if policy is None:
            policy = ToolPolicy(
                tools_mode,
                read_only_resolver={n: spec.read_only for n, spec in full.items()},
            )
        else:
            merged = {n: spec.read_only for n, spec in full.items()}
            merged.update(policy.read_only)
            policy.read_only = merged
        # A custom spec with handler=None has no local executor: it can only be
        # delegated (or denied), never run here.
        delegate_only = {name for name, spec in custom.items() if spec.handler is None}
        if delegate_only:
            policy.merge_delegate_only(delegate_only)
        self.policy = policy
        # Tools whose routed owner is "deny" are not advertised to the model at
        # all; delegated and local tools are both advertised normally.
        allowed: dict[str, ToolSpec] = {}
        for name, spec in full.items():
            route = policy.route(name)
            if route.owner == "deny":
                continue
            allowed[name] = spec
        self.specs = allowed

    def schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self.specs.values()
        ]

    def route(self, call: ToolCall) -> ToolRouting:
        return self.policy.route(call.name)

    def _finish(
        self,
        call: ToolCall,
        started: float,
        target: str,
        preview: Optional[dict[str, Any]],
        emit: Callable[[dict[str, Any]], None],
        ok: bool,
        payload: Optional[dict[str, Any]] = None,
        *,
        error_code: Optional[str] = None,
        error_message: Optional[str] = None,
        summary: str = "",
        delegated: bool = False,
    ) -> ToolResult:
        if ok:
            content_obj: dict[str, Any] = {"ok": True}
            if payload:
                content_obj.update(payload)
        else:
            content_obj = {"ok": False, "error": {"code": error_code, "message": error_message}}
        content = json.dumps(content_obj, ensure_ascii=False, separators=(",", ":"))
        if len(content.encode("utf-8")) > self.context.max_output:
            # JSON escaping can expand characters up to 6x (\u00XX), so size the
            # preview conservatively to keep the whole wrapper under max_output.
            keep = max(0, (self.context.max_output - 96) // 6)
            content = json.dumps(
                {"ok": ok, "truncated": True, "preview": trim_utf8(content, keep)},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        duration_ms = int((time.monotonic() - started) * 1000)
        result = ToolResult(
            call_id=call.id,
            name=call.name,
            ok=ok,
            content=content,
            duration_ms=duration_ms,
            error_code=error_code,
            error_message=error_message,
            summary=summary,
            preview=preview,
            delegated=delegated,
        )
        emit(
            {
                "type": "tool.result",
                "id": call.id,
                "name": call.name,
                "ok": ok,
                "error_code": error_code,
                "error_message": error_message,
                "summary": summary,
                "duration_ms": duration_ms,
                "target": target,
                "delegated": delegated,
            }
        )
        return result

    def validate_and_preview(
        self,
        call: ToolCall,
        emit: Callable[[dict[str, Any]], None],
        *,
        announce: bool = True,
    ) -> tuple[Optional[ToolSpec], Optional[dict[str, Any]], Optional[dict[str, Any]], tuple[str, str], str, float, Optional[dict[str, Any]]]:
        """Validate arguments and build the preview.

        Returns (spec, args, preview, error, target, started, call_event).
        ``error`` is ("", "") when valid.
        """
        started = time.monotonic()
        preview: Optional[dict[str, Any]] = None
        target = ""
        raw_arguments = call.arguments if isinstance(call.arguments, str) else ""
        args_preview = (
            raw_arguments if len(raw_arguments) <= 4000 else raw_arguments[:4000] + "...[truncated]"
        )
        spec = self.specs.get(call.name)
        args_obj: Optional[dict[str, Any]] = None
        arg_error: Optional[tuple[str, str]] = None

        if spec is None:
            if call.name in ALL_TOOL_NAMES:
                route = self.policy.route(call.name)
                if route.owner == "deny":
                    arg_error = ("tool_not_allowed", f"tool {call.name!r} is denied ({route.reason})")
                else:
                    arg_error = (
                        "tool_not_allowed",
                        f"tool {call.name!r} is not available in this configuration",
                    )
            else:
                available = ", ".join(sorted(self.specs)) or "(none)"
                arg_error = (
                    "unknown_tool",
                    f"unknown tool {call.name!r}; available tools: {available}",
                )
        elif len(raw_arguments.encode("utf-8", "replace")) > MAX_ARGUMENT_BYTES:
            arg_error = ("invalid_arguments", f"tool arguments exceed {MAX_ARGUMENT_BYTES} bytes")
        else:
            try:
                parsed = strict_json_loads(raw_arguments)
            except ValueError as exc:
                arg_error = ("invalid_json", f"tool arguments are not valid JSON: {exc}")
            else:
                if not isinstance(parsed, dict):
                    arg_error = ("invalid_arguments", "tool arguments must be a JSON object")
                else:
                    errors = validate_value(spec.parameters, parsed)
                    if errors:
                        arg_error = ("invalid_arguments", "; ".join(errors[:8]))
                    else:
                        args_obj = apply_defaults(spec.parameters, parsed)

        if args_obj is not None and spec is not None:
            target = _describe_target(call.name, args_obj)
            if not spec.read_only:
                try:
                    preview = spec.handler(args_obj, self.context, True)
                    if call.name == "run_shell" and isinstance(preview, dict):
                        target = str(preview.get("command", ""))[:200]
                except AgentError as exc:
                    arg_error = (exc.code, exc.message)
                except Exception as exc:  # pragma: no cover - defensive
                    arg_error = ("tool_error", f"{type(exc).__name__}: {exc}")

        call_event = {
            "type": "tool.call",
            "id": call.id,
            "name": call.name,
            "arguments": args_preview,
            "arguments_truncated": len(raw_arguments) > 4000,
            "preview": preview,
            "target": target,
        }
        if emit is not None and announce:
            emit(call_event)
        error = arg_error if arg_error is not None else ("", "")
        return spec, args_obj, preview, error, target, started, call_event

    def execute_validated(
        self,
        call: ToolCall,
        spec: ToolSpec,
        args_obj: dict[str, Any],
        preview: Optional[dict[str, Any]],
        target: str,
        started: float,
        approval: ApprovalPolicy,
        emit: Callable[[dict[str, Any]], None],
    ) -> ToolResult:
        """Run an already validated local tool through the approval gate."""
        if not spec.read_only:
            decision = approval.authorize(
                ApprovalRequest(name=call.name, target=target, preview=preview or {})
            )
            scope = "command" if (call.name == "run_shell" and decision == "always") else "tool"
            emit(
                {
                    "type": "tool.approval",
                    "id": call.id,
                    "name": call.name,
                    "decision": decision,
                    "scope": scope,
                }
            )
            if decision == "quit":
                raise UserQuit("user quit at the approval prompt")
            if decision == "deny":
                return self._finish(
                    call, started, target, preview, emit, False,
                    error_code="approval_denied",
                    error_message=f"the user denied this {call.name} call",
                )

        try:
            payload = spec.handler(args_obj, self.context, False)
        except AgentError as exc:
            return self._finish(call, started, target, preview, emit, False, error_code=exc.code, error_message=exc.message)
        except Exception as exc:  # pragma: no cover - defensive
            return self._finish(
                call, started, target, preview, emit, False,
                error_code="tool_error", error_message=f"{type(exc).__name__}: {exc}",
            )
        return self._finish(call, started, target, preview, emit, True, payload, summary=_summarize(call.name, payload))

    def execute(
        self,
        call: ToolCall,
        approval: ApprovalPolicy,
        emit: Callable[[dict[str, Any]], None],
    ) -> ToolResult:
        """Validate and locally execute a tool call (legacy entry point).

        Delegation is handled by the Agent loop, which inspects ``route()``
        first; this method is the local-only path kept for callers that know
        the call is local.
        """
        spec, args_obj, preview, error, target, started, _event = self.validate_and_preview(
            call, emit, announce=True
        )
        if spec is None or error[0]:
            code, message = error if error[0] else ("unknown_tool", "unknown tool")
            return self._finish(call, started, target, preview, emit, False, error_code=code, error_message=message)
        if spec.handler is None:
            return self._finish(
                call, started, target, preview, emit, False,
                error_code="no_local_executor",
                error_message=f"tool {call.name!r} has no local executor",
            )
        return self.execute_validated(call, spec, args_obj or {}, preview, target, started, approval, emit)
