"""``gpt-agent capabilities``: machine-oriented listing of tools and owners.

An outer AI agent uses this to discover what gpt-agent can do before deciding
how to drive it: each tool is reported with its owner (local / delegate / deny),
read-only flag and JSON schema. Output is one JSON object.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Optional

from .collab import CollaboratorRunner
from .config import resolve_config
from .models import AgentError
from .process import resolve_shell
from .toolpolicy import ToolPolicy
from .tools import ToolContext, ToolRegistry, load_tool_specs
from .workspace import Workspace


def _fail(code: str, message: str, *, exit_code: int) -> int:
    payload = {"ok": False, "error": {"code": code, "message": message}}
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()
    return exit_code


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpt-agent capabilities",
        description="List tools gpt-agent exposes, with owner (local/delegate/deny) and schemas, as JSON.",
    )
    parser.add_argument("--cwd", metavar="PATH", default=None, help="workspace root (default: current directory)")
    parser.add_argument("--tools", choices=["all", "readonly", "none", "delegated", "delegate"], default=None,
                        help="tools mode override")
    parser.add_argument("--tool-owner", dest="tool_owner", action="append", default=None, metavar="NAME=OWNER",
                        help="per-tool owner override: local, delegate or deny (repeatable)")
    parser.add_argument("--custom-tools", dest="custom_tools", metavar="PATH", default=None,
                        help="JSON file of delegate-only custom tool definitions")
    parser.add_argument("--collaborators", metavar="PATH", default=None,
                        help="JSON file defining collaborator agents for delegate_task")
    parser.add_argument("--config", metavar="PATH", default=None, help="path to a TOML config file")
    parser.add_argument("--profile", metavar="NAME", default=None, help="config profile")
    parser.add_argument("--schema", action="store_true", default=False, help="include full JSON schemas")
    return parser


def _run(argv: list[str]) -> int:
    parser = _build_parser()
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        if code != 0:
            return _fail("usage_error", "invalid capabilities command line (see stderr for argparse usage)", exit_code=2)
        return 0

    # Re-use the main parser namespace shape that resolve_config expects.
    from .cli import _build_parser as build_main_parser

    main_ns = build_main_parser().parse_args(["--cwd", ns.cwd or "."])
    overrides = {}
    for p in (ns.tool_owner or []):
        name, sep, owner = p.partition("=")
        if not sep or not name or not owner:
            return _fail("usage_error", f"--tool-owner expects NAME=OWNER, got {p!r}", exit_code=2)
        overrides[name] = owner
    if ns.tools is not None:
        main_ns.tools = ns.tools
    if overrides:
        # merge with resolved config later through a lightweight namespace
        main_ns.tool_owner = [f"{k}={v}" for k, v in overrides.items()]
    main_ns.config = ns.config
    main_ns.profile = ns.profile
    main_ns.drive = False
    main_ns.tool_results = None
    main_ns.custom_tools = ns.custom_tools
    main_ns.collaborators = ns.collaborators

    try:
        cfg = resolve_config(main_ns, require_api_key=False)
        ws = Workspace(cfg.cwd, allow_outside=cfg.allow_outside)
        shell_spec = resolve_shell(cfg.shell)
    except AgentError as exc:
        return _fail(exc.code, exc.message, exit_code=exc.exit_code)

    runner = CollaboratorRunner(
        cfg.collaborators, depth=cfg.delegation_depth, max_depth=cfg.max_delegation_depth
    )
    context = ToolContext(
        workspace=ws, shell=shell_spec, max_output=cfg.max_tool_output, shell_timeout=cfg.shell_timeout,
        collaborators=runner,
    )
    policy = ToolPolicy(cfg.tools, overrides=cfg.tool_owners)
    custom_specs = None
    if cfg.custom_tools_file:
        try:
            from .cli import _load_custom_tools

            raw = _load_custom_tools(cfg.custom_tools_file)
            custom_specs = load_tool_specs(raw, cfg.custom_tools_file)
        except AgentError as exc:
            return _fail(exc.code, exc.message, exit_code=exc.exit_code)
    registry = ToolRegistry(context, tools_mode=cfg.tools, policy=policy, extra_specs=custom_specs)

    tools: list[dict[str, Any]] = []
    for name, spec in sorted(registry.all_specs.items()):
        route = registry.policy.route(name)
        item: dict[str, Any] = {
            "name": name,
            "owner": route.owner,
            "visible": route.owner != "deny",
            "read_only": spec.read_only,
            "reason": route.reason,
        }
        if ns.schema:
            item["description"] = spec.description
            item["parameters"] = spec.parameters
        tools.append(item)

    payload = {
        "ok": True,
        "mode": policy.mode,
        "workspace": str(ws.root),
        "tools": tools,
        "collaborators": [
            {
                "name": name,
                "description": spec.description,
                "timeout": spec.timeout,
            }
            for name, spec in sorted(runner.specs.items())
        ],
        "delegation_depth": runner.depth,
        "max_delegation_depth": runner.max_depth,
    }
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        return _run(args)
    except Exception as exc:  # pragma: no cover - defensive
        return _fail("internal_error", f"{type(exc).__name__}: {exc}", exit_code=1)
