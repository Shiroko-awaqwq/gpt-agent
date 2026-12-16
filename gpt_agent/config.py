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

from .models import UsageError

DEFAULT_BASE_URL = "https://origin.modelflare.dev/v1"
DEFAULT_MODEL = "gpt-5.6-sol"
DEFAULT_EFFORT = "medium"
DEFAULT_MAX_TOKENS = 16000
DEFAULT_REQUEST_TIMEOUT = 600.0
DEFAULT_MAX_CONTEXT_CHARS = 800_000

VALID_EFFORTS = ("low", "medium", "high", "none")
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
        "max_context_chars",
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
    max_context_chars: int
    color: str
    stream: bool
    print_mode: bool
    json_mode: bool
    jsonl_mode: bool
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


def resolve_config(ns: Any) -> Config:
    """Turn an argparse Namespace (defaults must be None) into a validated Config."""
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
        "max_context_chars": "max_context_chars",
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

    allow_insecure_http = bool(getattr(ns, "allow_insecure_http", None))
    base_url = validate_base_url(settings.get("base_url", DEFAULT_BASE_URL), allow_insecure_http)
    api_key = settings.get("api_key", "")
    if not isinstance(api_key, str) or not api_key.strip():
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
        max_context_chars=_as_int(
            "max_context_chars", settings.get("max_context_chars", DEFAULT_MAX_CONTEXT_CHARS), 100, 100_000_000
        ),
        color=_as_choice("color", settings.get("color", "auto"), VALID_COLOR),
        stream=_as_bool("stream", settings.get("stream", True)),
        print_mode=bool(getattr(ns, "print_mode", None)),
        json_mode=bool(getattr(ns, "json_mode", None)),
        jsonl_mode=bool(getattr(ns, "jsonl_mode", None)),
        allow_insecure_http=allow_insecure_http,
        session=getattr(ns, "session", None),
        continue_session=bool(getattr(ns, "continue_session", None)),
        files=list(getattr(ns, "files", None) or []),
        system_file=getattr(ns, "system_file", None),
        append_system_file=getattr(ns, "append_system_file", None),
        profile=profile_name,
    )
