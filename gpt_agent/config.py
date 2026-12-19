"""Configuration resolution: defaults, TOML config file + profiles, env vars, CLI flags.

Precedence (highest first): CLI flags > environment variables > config file
(including the optional ``[profiles.NAME]`` overlay) > built-in defaults.

The API key has no built-in default: set ``MODELFLARE_API_KEY`` or put
``api_key`` in the config file.
"""

from __future__ import annotations

import math
import os
import sys
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .collab import CollaboratorSpec, current_depth, parse_collaborators
from .models import UsageError

DEFAULT_BASE_URL = "https://origin.modelflare.dev/v1"
DEFAULT_MODEL = "gpt-5.6-sol"
DEFAULT_EFFORT = "medium"
DEFAULT_MAX_TOKENS = 16000
DEFAULT_REQUEST_TIMEOUT = 600.0
DEFAULT_SHELL_TIMEOUT = 120.0
DEFAULT_MAX_STEPS = 20
DEFAULT_MAX_TOOL_CALLS = 100
DEFAULT_MAX_TOOL_OUTPUT = 65536
DEFAULT_MAX_CONTEXT_CHARS = 800_000
DEFAULT_MAX_DELEGATION_DEPTH = 2

VALID_EFFORTS = ("low", "medium", "high", "none")
VALID_APPROVAL = ("ask", "deny", "allow")
VALID_SHELL = ("auto", "cmd", "powershell", "bash")
VALID_TOOLS = ("all", "readonly", "none", "delegated", "delegate")
VALID_TOOL_OWNERS = ("local", "delegate", "deny")
VALID_COLOR = ("auto", "always", "never")

# Keys accepted in config.toml (top level and inside [profiles.NAME]).
CONFIG_KEYS = frozenset(
    {
        "api_key",
        "base_url",
        "model",
        "reasoning_effort",
        "max_tokens",
        "request_timeout",
        "shell_timeout",
        "max_steps",
        "max_tool_calls",
        "max_tool_output",
        "max_context_chars",
        "approval",
        "shell",
        "tools",
        "tool_owners",
        "custom_tools",
        "collaborators",
        "max_delegation_depth",
        "color",
        "stream",
    }
)


def home_dir() -> Path:
    """Per-user data directory (sessions live in ``<home>/sessions``)."""
    override = os.environ.get("GPT_AGENT_HOME")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "gpt-agent"
        return Path.home() / "AppData" / "Local" / "gpt-agent"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "gpt-agent"
    state = os.environ.get("XDG_STATE_HOME")
    if state:
        return Path(state) / "gpt-agent"
    return Path.home() / ".local" / "state" / "gpt-agent"


@dataclass
class Config:
    cwd: Path
    home: Path
    model: str
    base_url: str
    api_key: str
    reasoning_effort: Optional[str]
    max_tokens: int
    request_timeout: float
    shell_timeout: float
    max_steps: int
    max_tool_calls: int
    max_tool_output: int
    max_context_chars: int
    approval: str
    shell: str
    tools: str
    tool_owners: dict[str, str]
    custom_tools_file: Optional[str]
    collaborators: dict[str, CollaboratorSpec]
    max_delegation_depth: int
    delegation_depth: int
    drive: bool
    tool_results: Optional[str]
    color: str
    stream: bool
    print_mode: bool
    json_mode: bool
    jsonl_mode: bool
    allow_outside: bool
    allow_insecure_http: bool
    session: Optional[str]
    continue_session: bool
    files: list[str]
    system_file: Optional[str]
    append_system_file: Optional[str]
    profile: Optional[str]


def _load_toml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    if path.is_dir():
        raise UsageError(f"config path is a directory: {path}")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise UsageError(f"cannot read config file {path}: {exc}") from None
    import tomllib

    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise UsageError(f"invalid TOML in config file {path}: {exc}") from None
    if not isinstance(data, dict):
        raise UsageError(f"config file {path} is not a TOML table")
    return data


def _check_unknown_keys(table: dict[str, Any], where: str, allowed: frozenset[str]) -> None:
    unknown = sorted(k for k in table if k not in allowed)
    if unknown:
        raise UsageError(
            f"unknown key(s) in {where}: {', '.join(unknown)} "
            f"(allowed: {', '.join(sorted(allowed))})"
        )


def _as_int(name: str, value: Any, minimum: int = 1, maximum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise UsageError(f"{name} must be an integer, got {value!r}")
    if value < minimum or (maximum is not None and value > maximum):
        bound = f">= {minimum}" if maximum is None else f"between {minimum} and {maximum}"
        raise UsageError(f"{name} must be {bound}, got {value!r}")
    return value


def _as_float(name: str, value: Any, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UsageError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < minimum or number > maximum:
        raise UsageError(f"{name} must be between {minimum:g} and {maximum:g}, got {value!r}")
    return number


def _as_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise UsageError(f"{name} must be true or false, got {value!r}")
    return value


def _as_choice(name: str, value: Any, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise UsageError(f"{name} must be one of {', '.join(choices)}, got {value!r}")
    return value


def _validate_tool_owners(raw: Any, where: str) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise UsageError(f"tool_owners in {where} must be a table")
    out: dict[str, str] = {}
    for name, owner in raw.items():
        if not isinstance(name, str) or not name:
            raise UsageError(f"tool_owners keys in {where} must be tool names")
        if owner not in VALID_TOOL_OWNERS:
            raise UsageError(
                f"tool_owners.{name} in {where} must be one of "
                f"{', '.join(VALID_TOOL_OWNERS)}, got {owner!r}"
            )
        out[name] = owner
    return out


def _load_collaborators_file(path_str: Any) -> dict[str, CollaboratorSpec]:
    import json

    if not isinstance(path_str, str) or not path_str:
        raise UsageError("--collaborators expects a JSON file path")
    path = Path(path_str).expanduser()
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise UsageError(f"cannot read --collaborators {path_str!r}: {exc}") from None
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise UsageError(f"--collaborators {path_str!r} is not valid JSON: {exc}") from None
    return parse_collaborators(data, f"--collaborators {path_str!r}")


def validate_base_url(url: Any, allow_insecure_http: bool) -> str:
    if not isinstance(url, str) or not url.strip():
        raise UsageError("base_url must be a non-empty string")
    url = url.strip()
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise UsageError(f"invalid base URL: {url!r} (expected https://host/...)")
    if parsed.scheme == "http" and not allow_insecure_http:
        host = (parsed.hostname or "").lower()
        if host not in ("localhost", "127.0.0.1", "::1"):
            raise UsageError(
                "plain HTTP is only allowed for localhost; use https or pass --allow-insecure-http"
            )
    return url.rstrip("/")


def resolve_config(ns: Any, *, require_api_key: bool = True) -> Config:
    """Turn an argparse Namespace (defaults must be None) into a validated Config.

    ``require_api_key=False`` lets machine-only operations (context editing,
    capability listing) build a Config without a model credential.
    """
    home = home_dir()
    config_path = Path(ns.config).expanduser() if getattr(ns, "config", None) else home / "config.toml"
    table = _load_toml(config_path)
    _check_unknown_keys(
        {k: v for k, v in table.items() if k != "profiles"}, str(config_path), CONFIG_KEYS
    )
    profiles = table.get("profiles")
    if profiles is not None and not isinstance(profiles, dict):
        raise UsageError(f"[profiles] in {config_path} must be a table")

    settings: dict[str, Any] = {k: table[k] for k in CONFIG_KEYS if k in table}
    owners: dict[str, str] = {}
    custom_file = table.get("custom_tools")
    collaborators: dict[str, CollaboratorSpec] = {}
    raw_collab = table.get("collaborators")
    if raw_collab is not None:
        collaborators.update(parse_collaborators(raw_collab, str(config_path)))
    raw_owners = table.get("tool_owners")
    if raw_owners is not None:
        owners.update(_validate_tool_owners(raw_owners, str(config_path)))
    profile_name = getattr(ns, "profile", None)
    if profile_name:
        if not isinstance(profiles, dict) or profile_name not in profiles:
            known = ", ".join(sorted(profiles)) if isinstance(profiles, dict) and profiles else "(none)"
            raise UsageError(f"unknown profile {profile_name!r} (available: {known})")
        profile_table = profiles[profile_name]
        if not isinstance(profile_table, dict):
            raise UsageError(f"profile {profile_name!r} must be a table")
        _check_unknown_keys(profile_table, f"profile {profile_name!r}", CONFIG_KEYS)
        settings.update(profile_table)
        profile_owners = profile_table.get("tool_owners")
        if profile_owners is not None:
            owners.update(_validate_tool_owners(profile_owners, f"profile {profile_name!r}"))
        if "custom_tools" in profile_table:
            custom_file = profile_table["custom_tools"]
        profile_collab = profile_table.get("collaborators")
        if profile_collab is not None:
            collaborators.update(parse_collaborators(profile_collab, f"profile {profile_name!r}"))

    env = os.environ
    if env.get("MODELFLARE_API_KEY"):
        settings["api_key"] = env["MODELFLARE_API_KEY"]
    if env.get("MODELFLARE_BASE_URL"):
        settings["base_url"] = env["MODELFLARE_BASE_URL"]
    if env.get("MODELFLARE_MODEL"):
        settings["model"] = env["MODELFLARE_MODEL"]

    cli_map = {
        "model": "model",
        "base_url": "base_url",
        "max_tokens": "max_tokens",
        "request_timeout": "request_timeout",
        "shell_timeout": "shell_timeout",
        "max_steps": "max_steps",
        "max_tool_calls": "max_tool_calls",
        "max_tool_output": "max_tool_output",
        "max_context_chars": "max_context_chars",
        "approval": "approval",
        "shell": "shell",
        "tools": "tools",
        "max_delegation_depth": "max_delegation_depth",
        "color": "color",
    }
    for attr, key in cli_map.items():
        value = getattr(ns, attr, None)
        if value is not None:
            settings[key] = value
    if getattr(ns, "effort", None) is not None:
        settings["reasoning_effort"] = ns.effort
    if getattr(ns, "stream", None) is not None:
        settings["stream"] = ns.stream
    if getattr(ns, "custom_tools", None) is not None:
        custom_file = ns.custom_tools
    if getattr(ns, "collaborators", None) is not None:
        collaborators.update(_load_collaborators_file(ns.collaborators))
    if custom_file is not None and not isinstance(custom_file, str):
        raise UsageError("custom_tools must be a path string")
    if getattr(ns, "yes", None):
        if getattr(ns, "approval", None) not in (None, "allow"):
            raise UsageError("--yes conflicts with --approval " + str(ns.approval))
        settings["approval"] = "allow"
    for spec in getattr(ns, "tool_owner", None) or []:
        name, sep, owner = spec.partition("=")
        if not sep or not name or not owner:
            raise UsageError(f"--tool-owner expects NAME=OWNER, got {spec!r}")
        if owner not in VALID_TOOL_OWNERS:
            raise UsageError(
                f"--tool-owner owner must be one of {', '.join(VALID_TOOL_OWNERS)}, got {owner!r}"
            )
        owners[name] = owner

    allow_insecure_http = bool(getattr(ns, "allow_insecure_http", None))
    base_url = validate_base_url(settings.get("base_url", DEFAULT_BASE_URL), allow_insecure_http)
    api_key = settings.get("api_key", "")
    if require_api_key and (not isinstance(api_key, str) or not api_key.strip()):
        raise UsageError("no API key: set MODELFLARE_API_KEY or put api_key in the config file")
    model = settings.get("model", DEFAULT_MODEL)
    if not isinstance(model, str) or not model.strip():
        raise UsageError("model must be a non-empty string")

    effort_raw = settings.get("reasoning_effort", DEFAULT_EFFORT)
    if effort_raw is None:
        reasoning_effort: Optional[str] = None
    else:
        effort_value = _as_choice("reasoning_effort", effort_raw, VALID_EFFORTS)
        reasoning_effort = None if effort_value == "none" else effort_value

    cwd_raw = getattr(ns, "cwd", None) or os.getcwd()
    cwd = Path(cwd_raw).expanduser()
    try:
        cwd = cwd.resolve()
    except OSError as exc:
        raise UsageError(f"cannot resolve --cwd {cwd_raw!r}: {exc}") from None
    if not cwd.is_dir():
        raise UsageError(f"workspace directory does not exist: {cwd}")

    return Config(
        cwd=cwd,
        home=home,
        model=model,
        base_url=base_url,
        api_key=api_key,
        reasoning_effort=reasoning_effort,
        max_tokens=_as_int("max_tokens", settings.get("max_tokens", DEFAULT_MAX_TOKENS), 1, 1_000_000),
        request_timeout=_as_float(
            "request_timeout", settings.get("request_timeout", DEFAULT_REQUEST_TIMEOUT), 0.001, 86400
        ),
        shell_timeout=_as_float(
            "shell_timeout", settings.get("shell_timeout", DEFAULT_SHELL_TIMEOUT), 0.1, 3600
        ),
        max_steps=_as_int("max_steps", settings.get("max_steps", DEFAULT_MAX_STEPS), 1, 500),
        max_tool_calls=_as_int(
            "max_tool_calls", settings.get("max_tool_calls", DEFAULT_MAX_TOOL_CALLS), 1, 10000
        ),
        max_tool_output=_as_int(
            "max_tool_output", settings.get("max_tool_output", DEFAULT_MAX_TOOL_OUTPUT), 64, 64_000_000
        ),
        max_context_chars=_as_int(
            "max_context_chars", settings.get("max_context_chars", DEFAULT_MAX_CONTEXT_CHARS), 100, 100_000_000
        ),
        approval=_as_choice("approval", settings.get("approval", "ask"), VALID_APPROVAL),
        shell=_as_choice("shell", settings.get("shell", "auto"), VALID_SHELL),
        tools=_as_choice("tools", settings.get("tools", "all"), VALID_TOOLS),
        tool_owners=owners,
        custom_tools_file=custom_file,
        collaborators=collaborators,
        max_delegation_depth=_as_int(
            "max_delegation_depth",
            settings.get("max_delegation_depth", DEFAULT_MAX_DELEGATION_DEPTH),
            0,
            10,
        ),
        delegation_depth=current_depth(env),
        drive=bool(getattr(ns, "drive", None)),
        tool_results=getattr(ns, "tool_results", None),
        color=_as_choice("color", settings.get("color", "auto"), VALID_COLOR),
        stream=_as_bool("stream", settings.get("stream", True)),
        print_mode=bool(getattr(ns, "print_mode", None)),
        json_mode=bool(getattr(ns, "json_mode", None)),
        jsonl_mode=bool(getattr(ns, "jsonl_mode", None)),
        allow_outside=bool(getattr(ns, "allow_outside", None)),
        allow_insecure_http=allow_insecure_http,
        session=getattr(ns, "session", None),
        continue_session=bool(getattr(ns, "continue_session", None)),
        files=list(getattr(ns, "files", None) or []),
        system_file=getattr(ns, "system_file", None),
        append_system_file=getattr(ns, "append_system_file", None),
        profile=profile_name,
    )
