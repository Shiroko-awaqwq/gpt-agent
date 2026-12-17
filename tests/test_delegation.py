import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from gpt_agent.agent import Agent, AgentOptions
from gpt_agent.approval import ApprovalPolicy
from gpt_agent.client import OpenAIClient
from gpt_agent.delegation import (
    DriverError,
    parse_driver_line,
    resolve_pending_results,
    unknown_results_after_eof,
)
from gpt_agent.models import EXIT_DELEGATED, EXIT_INCOMPLETE, EXIT_OK
from gpt_agent.process import resolve_shell
from gpt_agent.toolpolicy import ToolPolicy
from gpt_agent.tools import ToolContext, ToolRegistry
from gpt_agent.workspace import Workspace
from tests.mock_server import MockServer, text_completion, tool_completion


class DelegateAgentTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ws = Workspace(self.root)
        self.shell = resolve_shell("auto")
        self.ctx = ToolContext(workspace=self.ws, shell=self.shell, max_output=65536, shell_timeout=10)
        self.server = MockServer().start()
        self.client = OpenAIClient(
            self.server.url, "k", "mock-model", request_timeout=10, max_retries=0,
            sleep=lambda _s: None,
        )
        self.events: list[dict[str, Any]] = []

    def tearDown(self):
        self.server.stop()
        self.tmp.cleanup()

    def make(self, *, mode="delegated", overrides=None, delegate_handler=None, save_callback=None):
        policy = ToolPolicy(mode, overrides=overrides)
        registry = ToolRegistry(self.ctx, tools_mode=mode, policy=policy)
        agent = Agent(
            self.client,
            registry,
            ApprovalPolicy("allow"),
            system_prompt="SYS",
            options=AgentOptions(stream=False),
            emit=self.events.append,
            save_callback=save_callback,
            delegate_handler=delegate_handler,
        )
        return agent


class DelegationBasicTests(DelegateAgentTestBase):
    def test_delegated_mode_runs_readonly_locally_and_suspends_writes(self):
        (self.root / "a.txt").write_text("alpha", encoding="utf-8")
        self.server.script(
            tool_completion(
                [
                    ("c1", "read_file", '{"path":"a.txt"}'),
                    ("c2", "write_file", '{"path":"b.txt","content":"x"}'),
                ]
            ),
        )
        agent = self.make()
        result = agent.run("read and write")
        self.assertEqual(result.status, "delegated")
        self.assertEqual(result.exit_code, EXIT_DELEGATED)
        self.assertEqual(len(result.pending_tool_calls), 1)
        pending = result.pending_tool_calls[0]
        self.assertEqual(pending["id"], "c2")
        self.assertEqual(pending["name"], "write_file")
        self.assertEqual(pending["owner"], "delegate")
        self.assertEqual(pending["arguments_json"], {"path": "b.txt", "content": "x"})
        self.assertFalse((self.root / "b.txt").exists())  # not executed locally
        # local read_file result is recorded before suspension
        tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["c1"])

    def test_delegated_turn_resumes_with_results(self):
        (self.root / "a.txt").write_text("alpha", encoding="utf-8")
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"b.txt","content":"x"}')]),
            text_completion("done after delegate"),
        )
        agent = self.make()
        result = agent.run("write")
        self.assertEqual(result.status, "delegated")
        second = agent.run(delegate_results={"c1": {"ok": True, "bytes": 1}})
        self.assertEqual(second.status, "completed")
        self.assertEqual(second.answer, "done after delegate")
        tool_msg = next(m for m in agent.messages if m.get("role") == "tool")
        self.assertEqual(tool_msg["tool_call_id"], "c1")
        self.assertEqual(json.loads(tool_msg["content"]), {"ok": True, "bytes": 1})
        # the model sees the result in the next request
        sent = self.server.requests[1]["body"]["messages"]
        self.assertEqual(sent[-1]["role"], "tool")
        self.assertEqual(sent[-1]["tool_call_id"], "c1")

    def test_delegate_handler_is_called_in_process(self):
        calls = []

        def handler(pending):
            calls.append(pending)
            return {p["id"]: {"ok": True, "handled": True} for p in pending}

        self.server.script(
            tool_completion([("c1", "run_shell", '{"command":"echo hi"}')]),
            text_completion("finished"),
        )
        agent = self.make(delegate_handler=handler)
        result = agent.run("run shell")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.answer, "finished")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0]["id"], "c1")
        self.assertEqual(calls[0][0]["arguments_json"], {"command": "echo hi"})
        self.assertEqual(calls[0][0]["preview"]["kind"], "shell")

    def test_delegate_handler_result_string_is_verbatim(self):
        def handler(pending):
            return {pending[0]["id"]: '{"ok":true,"redacted":"<secret>"}'}

        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"s.txt","content":"pw"}')]),
            text_completion("ok"),
        )
        agent = self.make(delegate_handler=handler)
        result = agent.run("write secret")
        self.assertEqual(result.status, "completed")
        tool_msg = next(m for m in agent.messages if m.get("role") == "tool")
        self.assertEqual(tool_msg["content"], '{"ok":true,"redacted":"<secret>"}')

    def test_missing_delegate_result_becomes_in_band_error(self):
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"x.txt","content":"1"}')]),
            text_completion("retry with new plan"),
        )
        agent = self.make()
        agent.run("write")
        second = agent.run(delegate_results={})
        self.assertEqual(second.status, "completed")
        tool_msg = next(m for m in agent.messages if m.get("role") == "tool")
        payload = json.loads(tool_msg["content"])
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"]["code"], "delegate_no_result")
        self.assertEqual(second.tool_errors[-1]["code"], "delegate_no_result")

    def test_delegate_error_result_recorded_as_tool_error(self):
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"x.txt","content":"1"}')]),
            text_completion("handled"),
        )
        agent = self.make()
        agent.run("write")
        second = agent.run(
            delegate_results={"c1": {"ok": False, "error": {"code": "denied", "message": "no"}}}
        )
        self.assertEqual(second.status, "completed")
        self.assertEqual(second.tool_errors[-1]["code"], "denied")

    def test_delegate_override_for_a_readonly_tool(self):
        (self.root / "a.txt").write_text("alpha", encoding="utf-8")
        self.server.script(tool_completion([("c1", "read_file", '{"path":"a.txt"}')]))
        agent = self.make(mode="delegated", overrides={"read_file": "delegate"})
        result = agent.run("read")
        self.assertEqual(result.status, "delegated")
        self.assertEqual(result.pending_tool_calls[0]["name"], "read_file")
        self.assertEqual([m for m in agent.messages if m.get("role") == "tool"], [])

    def test_delegated_sibling_calls_are_batched_and_ordered(self):
        self.server.script(
            tool_completion(
                [
                    ("c1", "write_file", '{"path":"a.txt","content":"1"}'),
                    ("c2", "run_shell", '{"command":"echo hi"}'),
                ]
            ),
            text_completion("both done"),
        )
        agent = self.make()
        result = agent.run("do both")
        self.assertEqual([p["id"] for p in result.pending_tool_calls], ["c1", "c2"])
        second = agent.run(
            delegate_results={
                "c1": {"ok": True},
                "c2": {"ok": True, "stdout": "hi\n"},
            }
        )
        self.assertEqual(second.status, "completed")
        tools = [m for m in agent.messages if m.get("role") == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tools], ["c1", "c2"])

    def test_new_user_turn_marks_stale_pending_as_state_unknown(self):
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"a.txt","content":"1"}')]),
            text_completion("fresh answer"),
        )
        agent = self.make()
        agent.run("write")
        second = agent.run("never mind, tell me a joke")
        self.assertEqual(second.status, "completed")
        tools = [m for m in agent.messages if m.get("role") == "tool"]
        self.assertEqual(len(tools), 1)
        self.assertEqual(json.loads(tools[0]["content"])["error"]["code"], "state_unknown")

    def test_validation_error_before_delegation_is_reported_to_main_agent(self):
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"a.txt"}')]),  # missing content
            text_completion("fixed"),
        )
        agent = self.make()
        result = agent.run("write")
        payload = result.pending_tool_calls[0]
        self.assertEqual(payload["validation_error"]["code"], "invalid_arguments")
        agent.run(delegate_results={"c1": {"ok": False, "error": {"code": "invalid_arguments", "message": "content"}}})
        self.assertEqual(agent.messages[-1]["role"], "assistant")

    def test_delegated_calls_count_against_max_tool_calls(self):
        self.server.script(
            tool_completion(
                [
                    ("c1", "write_file", '{"path":"a.txt","content":"1"}'),
                    ("c2", "write_file", '{"path":"b.txt","content":"2"}'),
                ]
            )
        )
        policy = ToolPolicy("delegated")
        registry = ToolRegistry(self.ctx, tools_mode="delegated", policy=policy)
        agent = Agent(
            self.client, registry, ApprovalPolicy("allow"), system_prompt="SYS",
            options=AgentOptions(stream=False, max_tool_calls=1),
            emit=self.events.append,
        )
        result = agent.run("write")
        self.assertEqual(result.exit_code, EXIT_INCOMPLETE)
        self.assertEqual(result.reason, "max_tool_calls")
        self.assertEqual(len(result.pending_tool_calls), 0)


class DriverMessageTests(unittest.TestCase):
    def test_parse_tool_results(self):
        msg = parse_driver_line('{"type":"tool_results","results":{"c1":"x"}}')
        self.assertEqual(msg["results"], {"c1": "x"})

    def test_parse_rejects_bad_input(self):
        for line in ("not json", "[]", '{"type":"tool_results"}', '{"type":"tool_results","results":[]}',
                     '{"type":"prompt"}', '{"type":"weird"}'):
            with self.assertRaises(DriverError, msg=line):
                parse_driver_line(line)

    def test_resolve_pending_fills_missing(self):
        out = resolve_pending_results(["c1", "c2"], {"c1": "ok"})
        self.assertEqual(out["c1"], "ok")
        self.assertEqual(out["c2"]["error"]["code"], "delegate_no_result")

    def test_eof_results_are_state_unknown(self):
        out = unknown_results_after_eof(["c1"])
        self.assertEqual(json.loads(out["c1"])["error"]["code"], "state_unknown")


if __name__ == "__main__":
    unittest.main()
