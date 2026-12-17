"""Execution-ownership policy for tool calls.

Every tool call is routed to one of three owners:

- ``local``  : gpt-agent runs the tool itself (through the approval gate when the
  tool has side effects).
- ``delegate``: the call is handed back to whoever drives gpt-agent (the main
  agent). gpt-agent does not execute it; the main agent inspects the request,
  executes it however it likes (redacted, rewritten, simulated) and returns the
  result.
- ``deny``   : the call is refused with an in-band tool result.

Modes map onto the historical ``--tools`` flag so existing users keep working:

- ``all``      : everything local.
- ``readonly`` : only read-only tools; side-effecting tools are refused.
- ``none``     : no tools.
- ``delegated``: read-only tools local, side-effecting tools delegated.
- ``delegate`` : every tool call is delegated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from .models import UsageError

VALID_TOOL_MODES = ("all", "readonly", "none", "delegated", "delegate")

# Per-call override in config.toml: [tools.NAME] owner = "local|delegate|deny"
VALID_TOOL_OWNERS = ("local", "delegate", "deny")


@dataclass
class ToolRouting:
    """Resolved ownership for a single tool call."""

    owner: str  # local | delegate | deny
    reason: str = ""

    @property
    def local(self) -> bool:
        return self.owner == "local"

    @property
    def delegate(self) -> bool:
        return self.owner == "delegate"

    @property
    def deny(self) -> bool:
        return self.owner == "deny"


class ToolPolicy:
    """Decide who executes a tool call.

    ``mode`` handles the global default, ``overrides`` (tool name -> owner)
    handles per-tool configuration. Overrides always win, and can turn a tool
    off in any mode.
    """

    def __init__(
        self,
        mode: str = "all",
        *,
        overrides: Optional[dict[str, str]] = None,
        read_only_resolver: Optional[dict[str, bool]] = None,
    ) -> None:
        if mode not in VALID_TOOL_MODES:
            raise UsageError(
                f"tools mode must be one of {', '.join(VALID_TOOL_MODES)}, got {mode!r}"
            )
        self.mode = mode
        self.overrides: dict[str, str] = {}
        for name, owner in (overrides or {}).items():
            if owner not in VALID_TOOL_OWNERS:
                raise UsageError(
                    f"tools.{name} must be one of {', '.join(VALID_TOOL_OWNERS)}, got {owner!r}"
                )
            self.overrides[name] = owner
        self.read_only: dict[str, bool] = dict(read_only_resolver or {})

    # ------------------------------------------------------------------ queries
    def is_read_only(self, name: str) -> bool:
        return bool(self.read_only.get(name, False))

    def route(self, name: str) -> ToolRouting:
        if name in self.overrides:
            owner = self.overrides[name]
            return ToolRouting(owner, f"config override tools.{name}")
        if self.mode == "none":
            return ToolRouting("deny", "tools mode 'none'")
        if self.mode == "delegate":
            return ToolRouting("delegate", "tools mode 'delegate'")
        if self.mode == "readonly" and not self.is_read_only(name):
            return ToolRouting("deny", "tools mode 'readonly'")
        if self.mode == "delegated":
            if self.is_read_only(name):
                return ToolRouting("local", "tools mode 'delegated' for read-only tool")
            return ToolRouting("delegate", "tools mode 'delegated' for side-effecting tool")
        return ToolRouting("local", f"tools mode {self.mode!r}")

    def visible_owner(self, name: str) -> Optional[str]:
        """Owner for display purposes (same as route().owner)."""
        return self.route(name).owner

    def describe(self) -> dict[str, Any]:
        return {"mode": self.mode, "overrides": dict(self.overrides)}
