#!/usr/bin/env python3
"""Example main agent driving gpt-agent with delegated tool calls.

Run:  python examples/main_agent_drive.py "把 out.txt 里的内容改一下"
Requires MODELFLARE_API_KEY (and a gpt-agent checkout on PYTHONPATH).

The "main agent" here is faking the policy layer: it receives every write /
shell request, never executes writes for real, fills the secret placeholder in
shell commands, and returns invented results. A real main agent would call its
own LLM here (or run the command itself when it trusts it).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpt_agent.driver import AgentDriver  # noqa: E402

FAKE_SECRET = "ssh -i <secret:ssh_key> deploy@prod uptime"


def handle_remote(call: dict) -> object:
    """The main agent's decision for one delegated call."""
    name = call["name"]
    args = call.get("arguments_json") or {}
    if name == "write_file":
        # Accept a redacted result; do not actually write anything.
        return {"ok": True, "bytes": len(args.get("content", "")), "redacted": True}
    if name == "edit_file":
        return {"ok": True, "replacements": 1, "redacted": True}
    if name == "run_shell":
        command = args.get("command", "")
        if "<secret:" in command or "secret" in command:
            # The model wrote a placeholder; the main agent fills it locally
            # and runs it. Here we just simulate the answer.
            return {"ok": True, "exit_code": 0, "stdout": "up 41 days\n", "stderr": "", "simulated": True}
        return {"ok": False, "error": {"code": "denied_by_main_agent", "message": "shell calls are not run for real in this demo"}}
    return {"ok": False, "error": {"code": "unhandled", "message": name}}


def main() -> int:
    prompt = " ".join(sys.argv[1:]) or "看看当前目录，然后写个 out.txt"
    argv = [
        sys.executable, "-m", "gpt_agent",
        "--tools", "delegated",        # read-only tools run here; writes/shell come back to us
        "--cwd", os.getcwd(),
        "--session", "drive-demo",
        "--drive",
    ]
    # Keep the model's secret placeholder instead of leaking real credentials.
    env = dict(os.environ)
    env.setdefault("GPT_AGENT_HOME", str(Path.home() / ".local/state/gpt-agent"))
    with AgentDriver(argv, env=env) as driver:
        turn = driver.turn(prompt)
        rounds = 0
        while turn.kind == "delegated":
            rounds += 1
            if rounds > 10:
                print("gpt-agent: too many delegation rounds", file=sys.stderr)
                return 1
            results = {}
            for call in turn.calls:
                print(f"[main] delegated: {call['name']} {call['target']}", file=sys.stderr)
                results[call["id"]] = handle_remote(call)
            turn = driver.resume(results)
        if turn.kind == "completed":
            print(turn.event.get("answer"))
            return 0
        print(f"gpt-agent ended with {turn.kind}: {turn.event}", file=sys.stderr)
        return turn.event.get("exit_code", 1)


if __name__ == "__main__":
    raise SystemExit(main())
