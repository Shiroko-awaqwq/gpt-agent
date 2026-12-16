import unittest

from gpt_agent.models import APIError, ProtocolError
from gpt_agent.protocol import (
    StreamAccumulator,
    iter_sse_data,
    parse_completion,
    turn_to_message,
)


def chunk(delta=None, finish=None, index=0, **extra):
    choice = {"index": index, "delta": delta or {}, "finish_reason": finish}
    payload = {"object": "chat.completion.chunk", "choices": [choice]}
    payload.update(extra)
    return payload


class SseParserTests(unittest.TestCase):
    def test_basic_events_and_done(self):
        lines = [b"data: {\"a\":1}\n", b"\n", b"data: [DONE]\n", b"\n"]
        self.assertEqual(list(iter_sse_data(lines)), ['{"a":1}', "[DONE]"])

    def test_crlf_and_comments(self):
        lines = [b": heartbeat\r\n", b"data: one\r\n", b"\r\n", b"data: two\r\n\r\n"]
        self.assertEqual(list(iter_sse_data(lines)), ["one", "two"])

    def test_multiline_data_is_joined_with_newline(self):
        lines = [b"data: {\"x\":\n", b"data: 1}\n", b"\n"]
        self.assertEqual(list(iter_sse_data(lines)), ['{"x":\n1}'])

    def test_event_without_trailing_blank_line(self):
        lines = [b"data: tail"]
        self.assertEqual(list(iter_sse_data(lines)), ["tail"])

    def test_invalid_utf8_raises_protocol_error(self):
        with self.assertRaises(ProtocolError):
            list(iter_sse_data([b"data: \xff\xfe\n", b"\n"]))

    def test_max_event_bytes_enforced(self):
        lines = [b"data: " + b"x" * 100 + b"\n", b"\n"]
        with self.assertRaises(ProtocolError):
            list(iter_sse_data(lines, max_event_bytes=50))
        # Under the cap the same event passes.
        self.assertEqual(list(iter_sse_data(lines, max_event_bytes=500)), ["x" * 100])


class StreamAccumulatorTests(unittest.TestCase):
    def test_text_chunks(self):
        acc = StreamAccumulator()
        self.assertEqual(acc.feed(chunk({"content": "Hel"})), ["Hel"])
        self.assertEqual(acc.feed(chunk({"content": "lo"})), ["lo"])
        acc.feed(chunk({}, finish="stop"))
        turn = acc.finalize()
        self.assertEqual(turn.content, "Hello")
        self.assertEqual(turn.finish_reason, "stop")

    def test_usage_chunk_after_finish(self):
        acc = StreamAccumulator()
        acc.feed(chunk({"content": "hi"}))
        acc.feed(chunk({}, finish="stop"))
        acc.feed({"object": "chat.completion.chunk", "choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}})
        turn = acc.finalize()
        self.assertEqual(turn.usage["total_tokens"], 7)

    def test_missing_finish_reason_is_protocol_error(self):
        acc = StreamAccumulator()
        acc.feed(chunk({"content": "partial"}))
        with self.assertRaises(ProtocolError):
            acc.finalize()

    def test_nonzero_choice_is_ignored_with_warning(self):
        acc = StreamAccumulator()
        acc.feed(chunk({"content": "other"}, index=1))
        acc.feed(chunk({"content": "main"}))
        acc.feed(chunk({}, finish="stop"))
        turn = acc.finalize()
        self.assertEqual(turn.content, "main")
        self.assertTrue(any("non-zero choice" in w for w in turn.warnings))

    def test_tool_calls_in_stream_are_protocol_error(self):
        acc = StreamAccumulator()
        with self.assertRaises(ProtocolError):
            acc.feed(chunk({"tool_calls": [{"index": 0, "id": "c", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}]}))

    def test_content_list_parts_are_extracted(self):
        acc = StreamAccumulator()
        acc.feed(chunk({"content": [{"type": "text", "text": "a"}, {"type": "image"}, {"type": "text", "text": "b"}]}))
        acc.feed(chunk({}, finish="stop"))
        self.assertEqual(acc.finalize().content, "ab")

    def test_error_payload_raises_api_error(self):
        acc = StreamAccumulator()
        with self.assertRaises(APIError):
            acc.feed({"error": {"message": "boom"}})


class ParseCompletionTests(unittest.TestCase):
    def test_text(self):
        turn = parse_completion(
            {
                "choices": [{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
                "usage": {"total_tokens": 3},
            }
        )
        self.assertEqual(turn.content, "hello")
        self.assertEqual(turn.finish_reason, "stop")
        self.assertEqual(turn.usage["total_tokens"], 3)

    def test_empty_content(self):
        turn = parse_completion(
            {"choices": [{"message": {"role": "assistant", "content": None}, "finish_reason": "stop"}]}
        )
        self.assertIsNone(turn.content)
        message = turn_to_message(turn)
        self.assertEqual(message, {"role": "assistant", "content": None})

    def test_tool_calls_are_protocol_error(self):
        with self.assertRaises(ProtocolError):
            parse_completion(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            )

    def test_missing_choices_is_protocol_error(self):
        with self.assertRaises(ProtocolError):
            parse_completion({"choices": []})

    def test_error_object_raises_api_error(self):
        with self.assertRaises(APIError):
            parse_completion({"error": {"message": "quota exhausted"}})


if __name__ == "__main__":
    unittest.main()
