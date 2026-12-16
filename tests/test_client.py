import json
import unittest

from gpt_agent.client import OpenAIClient
from gpt_agent.models import APIError, ProtocolError
from tests.mock_server import MockServer, Reply, text_completion, tool_completion

MESSAGES = [{"role": "user", "content": "hi"}]
TOOLS = [
    {
        "type": "function",
        "function": {"name": "list_dir", "description": "list", "parameters": {"type": "object", "properties": {}}},
    }
]


class ClientTestBase(unittest.TestCase):
    def setUp(self):
        self.server = MockServer().start()
        self.sleeps = []
        self.client = OpenAIClient(
            self.server.url,
            "test-key",
            "mock-model",
            request_timeout=10,
            max_retries=2,
            retry_delay=0.01,
            sleep=self.sleeps.append,
        )

    def tearDown(self):
        self.server.stop()


class NonStreamTests(ClientTestBase):
    def test_request_shape_and_text_response(self):
        self.server.script(text_completion("hello there", usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}))
        turn = self.client.chat(
            MESSAGES,
            TOOLS,
            stream=False,
            reasoning_effort="medium",
            max_completion_tokens=1234,
        )
        self.assertEqual(turn.content, "hello there")
        self.assertEqual(turn.finish_reason, "stop")
        self.assertEqual(turn.usage["total_tokens"], 5)
        request = self.server.requests[0]
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertEqual(request["headers"]["authorization"], "Bearer test-key")
        self.assertIn("application/json", request["headers"]["content-type"])
        body = request["body"]
        self.assertEqual(body["model"], "mock-model")
        self.assertEqual(body["messages"], MESSAGES)
        self.assertEqual(body["tools"], TOOLS)
        self.assertEqual(body["tool_choice"], "auto")
        self.assertEqual(body["reasoning_effort"], "medium")
        self.assertEqual(body["max_completion_tokens"], 1234)
        self.assertFalse(body["stream"])
        self.assertNotIn("stream_options", body)

    def test_optional_parameters_are_omitted(self):
        self.server.script(text_completion("ok"))
        self.client.chat(MESSAGES, None, stream=False, reasoning_effort=None, max_completion_tokens=10)
        body = self.server.requests[0]["body"]
        self.assertNotIn("tools", body)
        self.assertNotIn("tool_choice", body)
        self.assertNotIn("reasoning_effort", body)

    def test_tool_calls_non_stream(self):
        self.server.script(tool_completion([("call_1", "list_dir", '{"path":"."}')]))
        turn = self.client.chat(MESSAGES, TOOLS, stream=False)
        self.assertIsNone(turn.content)
        self.assertEqual(turn.finish_reason, "tool_calls")
        self.assertEqual(turn.tool_calls[0].id, "call_1")
        self.assertEqual(turn.tool_calls[0].arguments, '{"path":"."}')

    def test_invalid_json_response_is_protocol_error(self):
        self.server.script(Reply.raw(200, b"not json at all", headers={"Content-Type": "application/json"}))
        with self.assertRaises(ProtocolError):
            self.client.chat(MESSAGES, TOOLS, stream=False)


class StreamTests(ClientTestBase):
    def test_stream_text_and_request_parameters(self):
        completion = text_completion("Hello streaming world")
        self.server.script(completion)
        pieces = []
        turn = self.client.chat(
            MESSAGES, TOOLS, stream=True, reasoning_effort="low", max_completion_tokens=99,
            on_text_delta=pieces.append,
        )
        self.assertEqual(turn.content, "Hello streaming world")
        self.assertEqual("".join(pieces), "Hello streaming world")
        self.assertGreater(len(pieces), 1)
        body = self.server.requests[0]["body"]
        self.assertTrue(body["stream"])
        self.assertEqual(body["stream_options"], {"include_usage": True})
        self.assertEqual(self.server.requests[0]["headers"]["accept"], "text/event-stream, application/json")

    def test_fragmented_tool_call_and_usage_after_finish(self):
        events = [
            {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"content": "Checking."}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": ""}}]}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"path":'}}]}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"x.py"}'}}]}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}},
        ]
        self.server.script(Reply.sse(events))
        pieces = []
        turn = self.client.chat(MESSAGES, TOOLS, stream=True, on_text_delta=pieces.append)
        self.assertEqual(pieces, ["Checking."])
        self.assertEqual(turn.content, "Checking.")
        self.assertEqual(turn.finish_reason, "tool_calls")
        self.assertEqual(turn.tool_calls[0].id, "call_a")
        self.assertEqual(turn.tool_calls[0].name, "read_file")
        self.assertEqual(turn.tool_calls[0].arguments, '{"path":"x.py"}')
        self.assertEqual(turn.usage["total_tokens"], 14)

    def test_interleaved_tool_calls(self):
        events = [
            {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c0", "type": "function", "function": {"name": "list_dir", "arguments": '{"pa'}}]}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 1, "id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"pa'}}]}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 1, "function": {"arguments": 'th":"b"}'}}, {"index": 0, "function": {"arguments": 'th":"."}'}}]}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        ]
        self.server.script(Reply.sse(events + ["data: [DONE]\n\n"]))
        turn = self.client.chat(MESSAGES, TOOLS, stream=True)
        self.assertEqual([c.id for c in turn.tool_calls], ["c0", "c1"])
        self.assertEqual(turn.tool_calls[0].arguments, '{"path":"."}')
        self.assertEqual(turn.tool_calls[1].arguments, '{"path":"b"}')

    def test_no_usage_is_fine(self):
        self.server.script(Reply.sse([
            {"choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            "data: [DONE]\n\n",
        ]))
        turn = self.client.chat(MESSAGES, TOOLS, stream=True)
        self.assertIsNone(turn.usage)
        self.assertEqual(turn.content, "x")

    def test_missing_done_marker_warns_but_succeeds(self):
        self.server.script(Reply.sse([
            {"choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}]},
        ]))
        turn = self.client.chat(MESSAGES, TOOLS, stream=True)
        self.assertEqual(turn.content, "x")
        self.assertTrue(any("DONE" in w for w in turn.warnings))

    def test_stream_without_finish_reason_is_protocol_error(self):
        self.server.script(Reply.sse([
            {"choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": None}]},
            "data: [DONE]\n\n",
        ]))
        with self.assertRaises(ProtocolError):
            self.client.chat(MESSAGES, TOOLS, stream=True)

    def test_malformed_sse_json_is_protocol_error(self):
        self.server.script(Reply.sse("data: {broken json\n\ndata: [DONE]\n\n"))
        with self.assertRaises(ProtocolError):
            self.client.chat(MESSAGES, TOOLS, stream=True)

    def test_invalid_utf8_in_stream_is_protocol_error(self):
        self.server.script(Reply.raw(200, b"data: \xff\xfe\n\n", headers={"Content-Type": "text/event-stream"}))
        with self.assertRaises(ProtocolError):
            self.client.chat(MESSAGES, TOOLS, stream=True)

    def test_crlf_heartbeat_and_multiline_data(self):
        # The split is between JSON tokens: SSE joins multi-line data with "\n",
        # which is valid JSON whitespace but not valid inside a string literal.
        part1 = '{"choices":[{"index":0,'
        part2 = '"delta":{"content":"hi"},"finish_reason":"stop"}]}'
        raw = (
            ": keep-alive\r\n"
            "\r\n"
            "data: " + part1 + "\r\n"
            "data: " + part2 + "\r\n"
            "\r\n"
            "data: [DONE]\r\n"
            "\r\n"
        ).encode("utf-8")
        self.server.script(Reply.raw(200, raw, headers={"Content-Type": "text/event-stream"}))
        turn = self.client.chat(MESSAGES, TOOLS, stream=True)
        self.assertEqual(turn.content, "hi")
        self.assertEqual(turn.finish_reason, "stop")


class ErrorAndRetryTests(ClientTestBase):
    def test_401_is_auth_error_and_not_retried(self):
        self.server.script(Reply.json(401, {"error": {"message": "bad key"}}))
        with self.assertRaises(APIError) as ctx:
            self.client.chat(MESSAGES, TOOLS, stream=False)
        self.assertEqual(ctx.exception.code, "auth_error")
        self.assertIn("bad key", ctx.exception.message)
        self.assertEqual(len(self.server.requests), 1)
        self.assertEqual(self.sleeps, [])

    def test_403_is_auth_error_and_not_retried(self):
        self.server.script(Reply.json(403, {"error": {"message": "insufficient_user_quota"}}))
        with self.assertRaises(APIError) as ctx:
            self.client.chat(MESSAGES, TOOLS, stream=False)
        self.assertEqual(ctx.exception.code, "auth_error")
        self.assertIn("insufficient_user_quota", ctx.exception.message)
        self.assertEqual(len(self.server.requests), 1)

    def test_429_retry_after_then_success(self):
        self.server.script(
            Reply.json(429, {"error": {"message": "slow down"}}, headers={"Retry-After": "0"}),
            text_completion("recovered"),
        )
        turn = self.client.chat(MESSAGES, TOOLS, stream=False)
        self.assertEqual(turn.content, "recovered")
        self.assertEqual(len(self.server.requests), 2)
        self.assertEqual(self.sleeps, [0.0])

    def test_500_retries_exhausted(self):
        self.server.script(
            Reply.json(500, {"error": {"message": "boom"}}),
            Reply.json(502, {"error": {"message": "bad gateway"}}),
            Reply.json(503, {"error": {"message": "unavailable"}}),
        )
        with self.assertRaises(APIError) as ctx:
            self.client.chat(MESSAGES, TOOLS, stream=False)
        self.assertEqual(ctx.exception.code, "http_error")
        self.assertEqual(len(self.server.requests), 3)
        self.assertEqual(len(self.sleeps), 2)

    def test_400_is_not_retried(self):
        self.server.script(Reply.json(400, {"error": {"message": "bad request"}}))
        with self.assertRaises(APIError):
            self.client.chat(MESSAGES, TOOLS, stream=False)
        self.assertEqual(len(self.server.requests), 1)

    def test_cross_origin_redirect_is_blocked(self):
        other = MockServer().start()
        try:
            self.server.script(
                Reply.raw(302, b"", headers={"Location": other.url + "/chat/completions"})
            )
            with self.assertRaises(APIError) as ctx:
                self.client.chat(MESSAGES, TOOLS, stream=False)
            self.assertEqual(ctx.exception.code, "redirect_blocked")
            self.assertEqual(other.requests, [])
            self.assertNotIn("Authorization", other.requests[0]["headers"] if other.requests else {})
        finally:
            other.stop()


class LimitTests(ClientTestBase):
    def test_oversized_non_stream_response_rejected(self):
        self.client.max_response_bytes = 100
        self.server.script(text_completion("ok"))
        with self.assertRaises(APIError) as ctx:
            self.client.chat(MESSAGES, TOOLS, stream=False)
        self.assertEqual(ctx.exception.code, "response_too_large")

    def test_oversized_stream_rejected(self):
        self.client.max_stream_bytes = 200
        self.server.script(text_completion("abcdefghij" * 20))
        with self.assertRaises(ProtocolError):
            self.client.chat(MESSAGES, TOOLS, stream=True)

    def test_oversized_sse_event_rejected(self):
        self.client.max_event_bytes = 60
        self.server.script(
            Reply.sse(
                [
                    {"choices": [{"index": 0, "delta": {"content": "x" * 100}, "finish_reason": "stop"}]},
                    "data: [DONE]\n\n",
                ]
            )
        )
        with self.assertRaises(ProtocolError):
            self.client.chat(MESSAGES, TOOLS, stream=True)


if __name__ == "__main__":
    unittest.main()
