import io
import json
import tempfile
import unittest
from pathlib import Path

from gpt_agent.agent import Agent, AgentOptions
from gpt_agent.approval import ApprovalPolicy
from gpt_agent.client import OpenAIClient
from gpt_agent.process import resolve_shell
from gpt_agent.tools import ToolContext, ToolRegistry
from gpt_agent.workspace import Workspace
from tests.mock_server import MockServer, Reply, text_completion, tool_completion


class AgentTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ws = Workspace(self.root)
        self.shell = resolve_shell("auto")
        self.ctx = ToolContext(
            workspace=self.ws, shell=self.shell, max_output=65536, shell_timeout=10
        )
        self.registry = ToolRegistry(self.ctx)
        self.server = MockServer().start()
        self.client = OpenAIClient(
            self.server.url,
            "test-key",
            "mock-model",
            request_timeout=10,
            max_retries=0,
            sleep=lambda _seconds: None,
        )
        self.events = []
        self.approval = ApprovalPolicy("allow")

    def tearDown(self):
        self.server.stop()
        self.tmp.cleanup()

    def make_agent(self, *, options=None, approval=None, history=None, registry=None, save_callback=None):
        opts = options if options is not None else AgentOptions(stream=False)
        return Agent(
            self.client,
            registry or self.registry,
            approval or self.approval,
            system_prompt="SYS",
            options=opts,
            history=history,
            emit=self.events.append,
            save_callback=save_callback,
        )

    def tool_messages(self, agent):
        return [m for m in agent.messages if m.get("role") == "tool"]


class BasicLoopTests(AgentTestBase):
    def test_plain_text_answer(self):
        self.server.script(text_completion("done"))
        agent = self.make_agent()
        result = agent.run("do it")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.reason, "stop")
        self.assertEqual(result.answer, "done")
        self.assertEqual(result.steps, 1)
        self.assertEqual(result.exit_code, 0)
        body = self.server.requests[0]["body"]
        self.assertEqual(body["messages"][0], {"role": "system", "content": "SYS"})
        self.assertEqual(body["messages"][-1], {"role": "user", "content": "do it"})
        self.assertNotIn("stream_options", body)  # non-streaming request

    def test_streaming_answer_emits_deltas(self):
        self.server.script(text_completion("streamed answer here"))
        agent = self.make_agent(options=AgentOptions(stream=True))
        result = agent.run("go")
        self.assertEqual(result.answer, "streamed answer here")
        deltas = [e["text"] for e in self.events if e["type"] == "model.delta"]
        self.assertEqual("".join(deltas), "streamed answer here")
        self.assertGreater(len(deltas), 1)
        body = self.server.requests[0]["body"]
        self.assertTrue(body["stream"])
        self.assertEqual(body["stream_options"], {"include_usage": True})

    def test_tool_roundtrip_and_message_shapes(self):
        (self.root / "a.txt").write_text("hello", encoding="utf-8")
        self.server.script(
            tool_completion([("c1", "list_dir", '{"path":"."}')], content="Let me look"),
            text_completion("All done"),
        )
        agent = self.make_agent(options=AgentOptions(stream=True))
        result = agent.run("inspect")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.answer, "All done")
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.tool_calls, 1)

        second = self.server.requests[1]["body"]["messages"]
        self.assertEqual(len(second), 4)
        self.assertEqual(second[2]["role"], "assistant")
        self.assertEqual(second[2]["content"], "Let me look")
        self.assertEqual(second[2]["tool_calls"][0]["id"], "c1")
        self.assertEqual(second[2]["tool_calls"][0]["function"]["name"], "list_dir")
        self.assertEqual(second[3]["role"], "tool")
        self.assertEqual(second[3]["tool_call_id"], "c1")
        payload = json.loads(second[3]["content"])
        self.assertTrue(payload["ok"])
        self.assertIn("a.txt", [e["name"] for e in payload["entries"]])

        event_types = [e["type"] for e in self.events]
        self.assertIn("model.request", event_types)
        self.assertIn("model.turn", event_types)
        self.assertIn("tool.call", event_types)
        self.assertIn("tool.result", event_types)

    def test_two_tool_calls_execute_in_order(self):
        (self.root / "a.txt").write_text("alpha", encoding="utf-8")
        self.server.script(
            tool_completion(
                [
                    ("c1", "list_dir", '{"path":"."}'),
                    ("c2", "read_file", '{"path":"a.txt"}'),
                ]
            ),
            text_completion("done"),
        )
        agent = self.make_agent()
        result = agent.run("inspect")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.tool_calls, 2)
        tools = self.tool_messages(agent)
        self.assertEqual([m["tool_call_id"] for m in tools], ["c1", "c2"])
        self.assertTrue(json.loads(tools[0]["content"])["ok"])
        self.assertEqual(json.loads(tools[1]["content"])["content"], "1\talpha")
        second = self.server.requests[1]["body"]["messages"]
        self.assertEqual([m["role"] for m in second[-3:]], ["assistant", "tool", "tool"])
        self.assertEqual([m["id"] if "id" in m else m.get("tool_call_id") for m in second[-2:]], ["c1", "c2"])

    def test_null_content_preserved_in_assistant_message(self):
        self.server.script(
            tool_completion([("c1", "list_dir", "{}")], content=None),
            text_completion("done"),
        )
        agent = self.make_agent()
        result = agent.run("go")
        self.assertEqual(result.status, "completed")
        assistant = agent.messages[1]
        self.assertEqual(assistant["role"], "assistant")
        self.assertIn("content", assistant)
        self.assertIsNone(assistant["content"])
        self.assertNotEqual(assistant["content"], "null")

    def test_options_are_sent(self):
        self.server.script(text_completion("ok"))
        options = AgentOptions(stream=False, reasoning_effort="high", max_completion_tokens=777)
        self.make_agent(options=options).run("hi")
        body = self.server.requests[0]["body"]
        self.assertEqual(body["reasoning_effort"], "high")
        self.assertEqual(body["max_completion_tokens"], 777)


class ToolErrorTests(AgentTestBase):
    def test_invalid_json_arguments_reported_to_model(self):
        self.server.script(
            tool_completion([("c1", "read_file", "{bad")]),
            text_completion("fixed"),
        )
        agent = self.make_agent()
        result = agent.run("read")
        self.assertEqual(result.status, "completed")
        tool_msg = self.tool_messages(agent)[0]
        payload = json.loads(tool_msg["content"])
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"]["code"], "invalid_json")
        self.assertEqual(result.tool_errors[0]["code"], "invalid_json")

    def test_schema_invalid_arguments_reported_to_model(self):
        self.server.script(
            tool_completion([("c1", "read_file", '{"start_line": 1}')]),
            text_completion("fixed"),
        )
        agent = self.make_agent()
        result = agent.run("read")
        self.assertEqual(result.status, "completed")
        payload = json.loads(self.tool_messages(agent)[0]["content"])
        self.assertEqual(payload["error"]["code"], "invalid_arguments")
        self.assertIn("path", payload["error"]["message"])

    def test_unknown_tool_reported_and_loop_continues(self):
        self.server.script(
            tool_completion([("c1", "no_such_tool", "{}")]),
            text_completion("recovered"),
        )
        agent = self.make_agent()
        result = agent.run("go")
        self.assertEqual(result.status, "completed")
        payload = json.loads(self.tool_messages(agent)[0]["content"])
        self.assertEqual(payload["error"]["code"], "unknown_tool")

    def test_tool_handler_exception_becomes_tool_error_result(self):
        def boom(args, ctx, dry_run):
            raise RuntimeError("handler exploded")

        self.registry.specs["list_dir"].handler = boom
        self.server.script(
            tool_completion([("c1", "list_dir", "{}")]),
            text_completion("recovered"),
        )
        agent = self.make_agent()
        result = agent.run("go")
        self.assertEqual(result.status, "completed")
        payload = json.loads(self.tool_messages(agent)[0]["content"])
        self.assertEqual(payload["error"]["code"], "tool_error")
        self.assertIn("handler exploded", payload["error"]["message"])

    def test_approval_denied_is_in_band(self):
        approval = ApprovalPolicy("deny")
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"x.txt","content":"hi"}')]),
            text_completion("skipped it"),
        )
        agent = self.make_agent(approval=approval)
        result = agent.run("write")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.answer, "skipped it")
        self.assertFalse((self.root / "x.txt").exists())
        self.assertEqual(len(result.tool_denials), 1)
        self.assertEqual(result.tool_denials[0]["code"], "approval_denied")
        payload = json.loads(self.tool_messages(agent)[0]["content"])
        self.assertEqual(payload["error"]["code"], "approval_denied")

    def test_user_quit_keeps_history_protocol_valid(self):
        approval = ApprovalPolicy("ask", input_stream=io.StringIO("q\n"), err_stream=io.StringIO())
        self.server.script(
            tool_completion(
                [
                    ("c1", "write_file", '{"path":"x.txt","content":"1"}'),
                    ("c2", "write_file", '{"path":"y.txt","content":"2"}'),
                ]
            ),
        )
        agent = self.make_agent(approval=approval)
        result = agent.run("write two files")
        self.assertEqual(result.status, "error")
        self.assertEqual(result.reason, "user_quit")
        self.assertEqual(result.exit_code, 130)
        self.assertFalse((self.root / "x.txt").exists())
        self.assertFalse((self.root / "y.txt").exists())
        call_ids = [tc["id"] for m in agent.messages if m.get("tool_calls") for tc in m["tool_calls"]]
        tool_ids = [m["tool_call_id"] for m in self.tool_messages(agent)]
        self.assertEqual(sorted(call_ids), sorted(tool_ids))
        self.assertEqual(tool_ids, ["c1", "c2"])


class ProtocolEdgeTests(AgentTestBase):
    def test_finish_reason_tool_calls_without_calls_is_protocol_error(self):
        self.server.script(text_completion("", finish_reason="tool_calls"))
        result = self.make_agent().run("go")
        self.assertEqual(result.status, "error")
        self.assertEqual(result.exit_code, 4)
        self.assertEqual(result.error["code"], "protocol_error")

    def test_length_with_tool_calls_never_executes(self):
        self.server.script(
            tool_completion(
                [("c1", "write_file", '{"path":"a.txt","content":"x"}')],
                finish_reason="length",
            )
        )
        agent = self.make_agent()
        result = agent.run("write")
        self.assertEqual(result.status, "incomplete")
        self.assertEqual(result.reason, "length")
        self.assertEqual(result.exit_code, 6)
        self.assertFalse((self.root / "a.txt").exists())
        payload = json.loads(self.tool_messages(agent)[0]["content"])
        self.assertEqual(payload["error"]["code"], "incomplete_response")
        self.assertIn("not executed", payload["error"]["message"])

    def test_content_filter_with_tool_calls_never_executes(self):
        self.server.script(
            tool_completion(
                [("c1", "write_file", '{"path":"a.txt","content":"x"}')],
                finish_reason="content_filter",
            )
        )
        agent = self.make_agent()
        result = agent.run("write")
        self.assertEqual(result.status, "incomplete")
        self.assertEqual(result.reason, "content_filter")
        self.assertEqual(result.exit_code, 6)
        self.assertFalse((self.root / "a.txt").exists())

    def test_stop_with_tool_calls_is_executed_for_compatibility(self):
        self.server.script(
            tool_completion(
                [("c1", "write_file", '{"path":"ok.txt","content":"hi"}')],
                finish_reason="stop",
            ),
            text_completion("done"),
        )
        result = self.make_agent().run("write")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.tool_calls, 1)
        self.assertTrue((self.root / "ok.txt").exists())

    def test_empty_final_response_is_incomplete(self):
        self.server.script(text_completion("   "))
        result = self.make_agent().run("go")
        self.assertEqual(result.status, "incomplete")
        self.assertEqual(result.reason, "empty_final_response")
        self.assertEqual(result.exit_code, 6)

    def test_unknown_finish_reason_is_protocol_error(self):
        self.server.script(text_completion("x", finish_reason="weird"))
        result = self.make_agent().run("go")
        self.assertEqual(result.status, "error")
        self.assertEqual(result.exit_code, 4)

    def test_max_steps(self):
        self.server.script(
            tool_completion([("c1", "list_dir", "{}")]),
            tool_completion([("c2", "list_dir", "{}")]),
        )
        options = AgentOptions(stream=False, max_steps=2)
        agent = self.make_agent(options=options)
        result = agent.run("loop")
        self.assertEqual(result.status, "incomplete")
        self.assertEqual(result.reason, "max_steps")
        self.assertEqual(result.exit_code, 6)
        self.assertEqual(len(self.server.requests), 2)
        self.assertEqual(result.tool_calls, 2)
        self.assertEqual(len(self.tool_messages(agent)), 2)

    def test_max_tool_calls_refuses_remaining_batch_but_records_results(self):
        self.server.script(
            tool_completion(
                [
                    ("c1", "list_dir", "{}"),
                    ("c2", "list_dir", '{"path":"."}'),
                ]
            )
        )
        options = AgentOptions(stream=False, max_tool_calls=1)
        agent = self.make_agent(options=options)
        result = agent.run("two calls")
        self.assertEqual(result.status, "incomplete")
        self.assertEqual(result.reason, "max_tool_calls")
        self.assertEqual(result.exit_code, 6)
        self.assertEqual(len(self.server.requests), 1)
        tools = self.tool_messages(agent)
        self.assertEqual([m["tool_call_id"] for m in tools], ["c1", "c2"])
        self.assertTrue(json.loads(tools[0]["content"])["ok"])
        self.assertEqual(json.loads(tools[1]["content"])["error"]["code"], "max_tool_calls")

    def test_loop_detection_blocks_fourth_identical_call(self):
        self.server.script(
            tool_completion([("c1", "list_dir", "{}")]),
            tool_completion([("c2", "list_dir", "{}")]),
            tool_completion([("c3", "list_dir", "{}")]),
            tool_completion([("c4", "list_dir", "{}")]),
            text_completion("stopped"),
        )
        agent = self.make_agent()
        result = agent.run("repeat")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.answer, "stopped")
        self.assertEqual(result.tool_calls, 4)
        tools = self.tool_messages(agent)
        self.assertEqual(len(tools), 4)
        for message in tools[:3]:
            self.assertTrue(json.loads(message["content"])["ok"])
        self.assertEqual(json.loads(tools[3]["content"])["error"]["code"], "loop_detected")
        self.assertEqual([e["code"] for e in result.tool_errors], ["loop_detected"])
        self.assertEqual(len(self.server.requests), 5)

    def test_api_error_becomes_error_result(self):
        self.server.script(Reply.json(401, {"error": {"message": "bad key"}}))
        agent = self.make_agent()
        result = agent.run("go")
        self.assertEqual(result.status, "error")
        self.assertEqual(result.exit_code, 3)
        self.assertEqual(result.error["code"], "auth_error")
        self.assertIn("bad key", result.error["message"])
        self.assertEqual([m["role"] for m in agent.messages], ["user"])

    def test_protocol_error_from_malformed_stream(self):
        self.server.script(Reply.sse("data: {broken json\n\ndata: [DONE]\n\n"))
        agent = self.make_agent(options=AgentOptions(stream=True))
        result = agent.run("go")
        self.assertEqual(result.status, "error")
        self.assertEqual(result.exit_code, 4)
        self.assertEqual(result.error["code"], "protocol_error")


class ContextAndPersistenceTests(AgentTestBase):
    def test_context_trimming_drops_oldest_complete_user_turn(self):
        history = [
            {"role": "user", "content": "old task"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "old1",
                        "type": "function",
                        "function": {"name": "list_dir", "arguments": json.dumps({"path": "x" * 300})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "old1", "content": "y" * 500},
            {"role": "assistant", "content": "old answer"},
        ]
        self.server.script(text_completion("new answer"))
        options = AgentOptions(stream=False, max_context_chars=300)
        agent = self.make_agent(options=options, history=history)
        result = agent.run("new task")
        self.assertEqual(result.status, "completed")
        sent = self.server.requests[0]["body"]["messages"]
        self.assertEqual(
            sent,
            [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "new task"},
            ],
        )
        trimmed = [e for e in self.events if e["type"] == "context.trimmed"]
        self.assertEqual(len(trimmed), 1)
        self.assertEqual(trimmed[0]["dropped_messages"], 4)
        # The stored history keeps the old turn; trimming only affects the request copy.
        self.assertEqual(len(agent.messages), 6)
        self.assertEqual(agent.messages[0]["content"], "old task")
        self.assertEqual(agent.messages[-1]["content"], "new answer")

    def test_trimming_keeps_recent_whole_turns_and_never_splits_tool_groups(self):
        history = [
            {"role": "user", "content": "turn one " + "a" * 200},
            {"role": "assistant", "content": "reply one " + "b" * 200},
            {"role": "user", "content": "turn two"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "t1", "content": "z" * 200},
            {"role": "assistant", "content": "reply two"},
        ]
        self.server.script(text_completion("ok"))
        options = AgentOptions(stream=False, max_context_chars=500)
        agent = self.make_agent(options=options, history=history)
        agent.run("turn three")
        sent = self.server.requests[0]["body"]["messages"]
        self.assertEqual(sent[0]["role"], "system")
        self.assertEqual(sent[1]["content"], "turn two")
        # Every tool_call id in the trimmed request has its tool result right after.
        roles = [m["role"] for m in sent]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant", "user"])
        self.assertEqual(sent[2]["tool_calls"][0]["id"], "t1")
        self.assertEqual(sent[3]["tool_call_id"], "t1")

    def test_save_callback_snapshots_after_each_step(self):
        snapshots = []

        def save(messages):
            snapshots.append([m["role"] for m in messages])

        self.server.script(
            tool_completion([("c1", "list_dir", "{}")]),
            text_completion("done"),
        )
        agent = self.make_agent(save_callback=save)
        agent.run("go")
        self.assertEqual(
            snapshots,
            [
                ["user"],
                ["user", "assistant"],
                ["user", "assistant", "tool"],
                ["user", "assistant", "tool", "assistant"],
            ],
        )


if __name__ == "__main__":
    unittest.main()
