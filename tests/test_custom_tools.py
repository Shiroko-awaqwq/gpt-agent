import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from gpt_agent.agent import Agent, AgentOptions
from gpt_agent.approval import ApprovalPolicy
from gpt_agent.client import OpenAIClient
from gpt_agent.models import UsageError
from gpt_agent.process import resolve_shell
from gpt_agent.toolpolicy import ToolPolicy
from gpt_agent.tools import ToolContext, ToolRegistry, load_tool_specs
from gpt_agent.workspace import Workspace
from tests.mock_server import MockServer, text_completion, tool_completion

SPEC_LIST = [
    {
        "name": "ask_oracle",
        "description": "Ask the main agent's oracle something.",
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string", "minLength": 1}},
            "required": ["question"],
            "additionalProperties": False,
        },
    }
]


class LoaderTests(unittest.TestCase):
    def test_loads_spec_with_delegate_only_handler(self):
        specs = load_tool_specs(SPEC_LIST, "file.json")
        self.assertEqual(list(specs), ["ask_oracle"])
        spec = specs["ask_oracle"]
        self.assertIsNone(spec.handler)
        self.assertFalse(spec.read_only)
        self.assertEqual(spec.parameters["required"], ["question"])

    def test_rejects_bad_definitions(self):
        cases = [
            "not a list",
            [{"description": "no name"}],
            [{"name": "read_file", "description": "collides"}],
            [{"name": "x", "description": ""}],
            [{"name": "x", "description": "d", "extra": 1}],
            [{"name": "x", "description": "d", "parameters": {"type": "string"}}],
            [{"name": "x", "description": "d", "read_only": "yes"}],
            SPEC_LIST + SPEC_LIST,
        ]
        for bad in cases:
            with self.assertRaises(UsageError, msg=str(bad)[:60]):
                load_tool_specs(bad, "file.json")


class CustomToolAgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ctx = ToolContext(
            workspace=Workspace(self.root), shell=resolve_shell("auto"),
            max_output=65536, shell_timeout=5,
        )
        self.server = MockServer().start()
        self.client = OpenAIClient(
            self.server.url, "k", "mock-model", request_timeout=10, max_retries=0,
            sleep=lambda _s: None,
        )
        self.events: list[dict[str, Any]] = []

    def tearDown(self):
        self.server.stop()
        self.tmp.cleanup()

    def make(self, mode="delegated", overrides=None):
        policy = ToolPolicy(mode, overrides=overrides)
        specs = load_tool_specs(SPEC_LIST, "test")
        registry = ToolRegistry(self.ctx, tools_mode=mode, policy=policy, extra_specs=specs)
        agent = Agent(
            self.client, registry, ApprovalPolicy("allow"), system_prompt="SYS",
            options=AgentOptions(stream=False), emit=self.events.append,
        )
        return agent, registry

    def test_custom_tool_is_advertised_and_delegated(self):
        self.server.script(
            tool_completion([("c1", "ask_oracle", '{"question":"why?"}')]),
            text_completion("the oracle said so"),
        )
        agent, registry = self.make()
        self.assertIn("ask_oracle", registry.specs)
        names = [s["function"]["name"] for s in registry.schemas()]
        self.assertIn("ask_oracle", names)
        result = agent.run("ask")
        self.assertEqual(result.status, "delegated")
        payload = result.pending_tool_calls[0]
        self.assertEqual(payload["name"], "ask_oracle")
        self.assertEqual(payload["owner"], "delegate")
        self.assertEqual(payload["arguments_json"], {"question": "why?"})
        self.assertIn("without local executor", payload["reason"])
        second = agent.run(delegate_results={"c1": {"ok": True, "answer": "42"}})
        self.assertEqual(second.status, "completed")

    def test_custom_tool_can_be_denied_but_not_local(self):
        agent, registry = self.make(overrides={"ask_oracle": "deny"})
        self.assertNotIn("ask_oracle", registry.specs)
        with self.assertRaises(UsageError):
            self.make(overrides={"ask_oracle": "local"})

    def test_custom_tool_in_readonly_mode_is_still_delegated(self):
        agent, registry = self.make(mode="readonly")
        self.assertIn("ask_oracle", registry.specs)
        self.assertEqual(registry.policy.route("ask_oracle").owner, "delegate")
        self.assertEqual(registry.policy.route("write_file").owner, "deny")

    def test_custom_tool_validation_error_is_reported(self):
        self.server.script(
            tool_completion([("c1", "ask_oracle", '{"question":""}')]),
        )
        agent, _ = self.make()
        result = agent.run("ask")
        payload = result.pending_tool_calls[0]
        self.assertEqual(payload["validation_error"]["code"], "invalid_arguments")
        self.assertIn("question", payload["validation_error"]["message"])


if __name__ == "__main__":
    unittest.main()
