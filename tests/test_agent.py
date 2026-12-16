import json
import tempfile
import unittest
from pathlib import Path

from gpt_agent.agent import Agent, AgentOptions
from gpt_agent.client import OpenAIClient
from gpt_agent.models import ProtocolError
from tests.mock_server import MockServer, Reply, text_completion


class AgentTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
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

    def tearDown(self):
        self.server.stop()
        self.tmp.cleanup()

    def make_agent(self, *, options=None, history=None, save_callback=None):
        opts = options if options is not None else AgentOptions(stream=False)
        return Agent(
            self.client,
            system_prompt="SYS",
            options=opts,
            history=history,
            emit=self.events.append,
            save_callback=save_callback,
        )


class BasicPromptTests(AgentTestBase):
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
        self.assertNotIn("stream_options", body)
        self.assertNotIn("tools", body)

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

    def test_options_are_sent(self):
        self.server.script(text_completion("ok"))
        options = AgentOptions(stream=False, reasoning_effort="high", max_completion_tokens=777)
        self.make_agent(options=options).run("hi")
        body = self.server.requests[0]["body"]
        self.assertEqual(body["reasoning_effort"], "high")
        self.assertEqual(body["max_completion_tokens"], 777)

    def test_history_is_kept_across_turns(self):
        self.server.script(text_completion("one"), text_completion("two"))
        agent = self.make_agent()
        agent.run("first")
        agent.run("second")
        sent = self.server.requests[1]["body"]["messages"]
        self.assertEqual(
            [(m["role"], m.get("content")) for m in sent],
            [("system", "SYS"), ("user", "first"), ("assistant", "one"), ("user", "second")],
        )
        self.assertEqual(
            [(m["role"], m["content"]) for m in agent.messages],
            [("user", "first"), ("assistant", "one"), ("user", "second"), ("assistant", "two")],
        )

    def test_history_sends_tool_messages_verbatim(self):
        history = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": '{"ok":true}'},
            {"role": "assistant", "content": "done"},
        ]
        self.server.script(text_completion("again"))
        agent = self.make_agent(history=history)
        result = agent.run("next")
        self.assertEqual(result.status, "completed")
        sent = self.server.requests[0]["body"]["messages"]
        self.assertEqual(sent[1:5], history)


class ProtocolEdgeTests(AgentTestBase):
    def test_length_is_incomplete(self):
        self.server.script(text_completion("partial answer", finish_reason="length"))
        result = self.make_agent().run("write long")
        self.assertEqual(result.status, "incomplete")
        self.assertEqual(result.reason, "length")
        self.assertEqual(result.exit_code, 6)

    def test_content_filter_is_incomplete(self):
        self.server.script(text_completion("filtered", finish_reason="content_filter"))
        result = self.make_agent().run("go")
        self.assertEqual(result.status, "incomplete")
        self.assertEqual(result.reason, "content_filter")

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
        self.assertEqual(result.error["code"], "protocol_error")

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
            {"role": "user", "content": "old message"},
            {"role": "assistant", "content": "old answer " + "y" * 400},
            {"role": "user", "content": "older message"},
            {"role": "assistant", "content": "older answer"},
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
                {"role": "user", "content": "older message"},
                {"role": "assistant", "content": "older answer"},
                {"role": "user", "content": "new task"},
            ],
        )
        trimmed = [e for e in self.events if e["type"] == "context.trimmed"]
        self.assertEqual(len(trimmed), 1)
        self.assertEqual(trimmed[0]["dropped_messages"], 2)
        # The stored history keeps the old turn; trimming only affects the request copy.
        self.assertEqual(len(agent.messages), 6)
        self.assertEqual(agent.messages[0]["content"], "old message")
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
        roles = [m["role"] for m in sent]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant", "user"])
        self.assertEqual(sent[2]["tool_calls"][0]["id"], "t1")
        self.assertEqual(sent[3]["tool_call_id"], "t1")

    def test_save_callback_snapshots_after_each_step(self):
        snapshots = []

        def save(messages):
            snapshots.append([m["role"] for m in messages])

        self.server.script(text_completion("done"))
        agent = self.make_agent(save_callback=save)
        agent.run("go")
        self.assertEqual(snapshots, [["user"], ["user", "assistant"]])


if __name__ == "__main__":
    unittest.main()
