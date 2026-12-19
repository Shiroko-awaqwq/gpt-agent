import json
import sys
import tempfile
import unittest
from pathlib import Path

from gpt_agent.approval import ApprovalPolicy
from gpt_agent.collab import CollaboratorRunner, CollaboratorSpec
from gpt_agent.models import ToolCall
from gpt_agent.process import resolve_shell
from gpt_agent.toolpolicy import ToolPolicy
from gpt_agent.tools import ToolContext, ToolRegistry
from gpt_agent.workspace import Workspace

FAKE = '''import json, sys
print(json.dumps({"type": "ready", "protocol": 1}), flush=True)
for line in sys.stdin:
    if not line.strip():
        continue
    msg = json.loads(line)
    if msg.get("type") == "task":
        print(json.dumps({
            "type": "result",
            "id": msg.get("id"),
            "ok": True,
            "status": "completed",
            "answer": "answer:" + msg["task"],
        }), flush=True)
'''


class DelegateTaskToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fake = self.root / "fake.py"
        self.fake.write_text(FAKE, encoding="utf-8")
        self.ws = Workspace(self.root)
        self.shell = resolve_shell("auto")
        self.events = []
        self.approval = ApprovalPolicy("allow")

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, runner):
        ctx = ToolContext(
            workspace=self.ws, shell=self.shell, max_output=65536, shell_timeout=5,
            collaborators=runner,
        )
        return ToolRegistry(ctx, tools_mode="delegated", policy=ToolPolicy("delegated"))

    def runner(self, depth=0, max_depth=2):
        spec = CollaboratorSpec(name="fake", argv=[sys.executable, str(self.fake)])
        return CollaboratorRunner({"fake": spec}, depth=depth, max_depth=max_depth)

    def call(self, registry, arguments):
        call = ToolCall(id="c1", name="delegate_task", arguments=json.dumps(arguments))
        return registry.execute(call, self.approval, self.events.append)

    def test_tool_absent_without_collaborators(self):
        registry = self.make(CollaboratorRunner({}, depth=0, max_depth=2))
        self.assertNotIn("delegate_task", registry.specs)
        names = [s["function"]["name"] for s in registry.schemas()]
        self.assertNotIn("delegate_task", names)

    def test_tool_present_with_collaborators_and_delegated_owner(self):
        registry = self.make(self.runner())
        self.assertIn("delegate_task", registry.specs)
        names = [s["function"]["name"] for s in registry.schemas()]
        self.assertIn("delegate_task", names)
        self.assertEqual(registry.policy.route("delegate_task").owner, "local")
        self.assertEqual(registry.specs["delegate_task"].parameters["required"], ["task"])

    def test_delegate_task_runs_locally_and_returns_answer(self):
        registry = self.make(self.runner())
        result = self.call(registry, {"task": "summarize"})
        self.assertTrue(result.ok, result.content)
        payload = json.loads(result.content)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["answer"], "answer:summarize")
        self.assertEqual(payload["collaborator"], "fake")
        types = [e["type"] for e in self.events]
        self.assertEqual(types, ["tool.call", "tool.result"])

    def test_depth_limit_becomes_tool_error(self):
        registry = self.make(self.runner(depth=2, max_depth=2))
        result = self.call(registry, {"task": "hi"})
        self.assertFalse(result.ok)
        payload = json.loads(result.content)
        self.assertEqual(payload["error"]["code"], "delegation_depth_exceeded")

    def test_unknown_collaborator_is_rejected_by_schema_or_error(self):
        registry = self.make(self.runner())
        result = self.call(registry, {"task": "hi", "collaborator": "nope"})
        self.assertFalse(result.ok)
        self.assertEqual(json.loads(result.content)["error"]["code"], "unknown_collaborator")

    def test_invalid_arguments_validated(self):
        registry = self.make(self.runner())
        result = self.call(registry, {"collaborator": "fake"})
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "invalid_arguments")

    def test_no_collaborators_configured_error(self):
        registry = self.make(CollaboratorRunner({}, depth=0, max_depth=2))
        # bypass schema by calling execute on spec directly
        call = ToolCall(id="c1", name="delegate_task", arguments='{"task":"hi"}')
        result = registry.execute(call, self.approval, self.events.append)
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "unknown_tool")


if __name__ == "__main__":
    unittest.main()
