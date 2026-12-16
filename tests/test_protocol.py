import unittest

from gpt_agent.models import APIError, ProtocolError
from gpt_agent.protocol import (
    StreamAccumulator,
    iter_sse_data,
    parse_completion,
    strict_json_loads,
    turn_to_message,
)


def chunk(delta=None, finish=None, index=0, **extra):
    choice = {"index": index, "delta": delta or {}, "finish_reason": finish}
    payload = {"object": "chat.completion.chunk", "choices": [choice]}
    payload.update(extra)
    return payload


class StrictJsonTests(unittest.TestCase):
    def test_accepts_normal_json(self):
        self.assertEqual(strict_json_loads('{"a": [1, 2], "b": "x"}'), {"a": [1, 2], "b": "x"})

    def test_rejects_nan_and_infinity(self):
        for text in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
            with self.assertRaises(ValueError):
                strict_json_loads(text)

    def test_rejects_duplicate_keys(self):
        with self.assertRaises(ValueError):
            strict_json_loads('{"a": 1, "a": 2}')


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
        self.assertEqual(turn.tool_calls, [])

    def test_fragmented_tool_call_with_empty_first_argument(self):
        acc = StreamAccumulator()
        acc.feed(
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": ""},
                        }
                    ]
                }
            )
        )
        acc.feed(chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"pa'}}]}))
        acc.feed(chunk({"tool_calls": [{"index": 0, "function": {"arguments": 'th":"a.py"}'}}]}))
        acc.feed(chunk({}, finish="tool_calls"))
        turn = acc.finalize()
        self.assertIsNone(turn.content)
        self.assertEqual(turn.finish_reason, "tool_calls")
        self.assertEqual(len(turn.tool_calls), 1)
        call = turn.tool_calls[0]
        self.assertEqual((call.id, call.name, call.arguments), ("call_1", "read_file", '{"path":"a.py"}'))

    def test_multiple_tool_calls_interleaved(self):
        acc = StreamAccumulator()
        acc.feed(
            chunk(
                {
                    "tool_calls": [
                        {"index": 0, "id": "c0", "type": "function", "function": {"name": "list_dir", "arguments": '{"pa'}},
                        {"index": 1, "id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"pa'}},
                    ]
                }
            )
        )
        acc.feed(
            chunk(
                {
                    "tool_calls": [
                        {"index": 1, "function": {"arguments": 'th":"b"}'}},
                        {"index": 0, "function": {"arguments": 'th":"."}'}},
                    ]
                }
            )
        )
        acc.feed(chunk({}, finish="tool_calls"))
        turn = acc.finalize()
        self.assertEqual([c.id for c in turn.tool_calls], ["c0", "c1"])
        self.assertEqual(turn.tool_calls[0].arguments, '{"path":"."}')
        self.assertEqual(turn.tool_calls[1].arguments, '{"path":"b"}')

    def test_content_and_tool_calls_together(self):
        acc = StreamAccumulator()
        acc.feed(chunk({"content": "Let me look."}))
        acc.feed(
            chunk(
                {
                    "tool_calls": [
                        {"index": 0, "id": "c0", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}
                    ]
                }
            )
        )
        acc.feed(chunk({}, finish="tool_calls"))
        turn = acc.finalize()
        self.assertEqual(turn.content, "Let me look.")
        self.assertEqual(len(turn.tool_calls), 1)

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

    def test_tool_fragment_without_index_is_protocol_error(self):
        acc = StreamAccumulator()
        with self.assertRaises(ProtocolError):
            acc.feed(chunk({"tool_calls": [{"id": "x", "function": {"name": "y"}}]}))

    def test_tool_call_missing_id_is_protocol_error(self):
        acc = StreamAccumulator()
        acc.feed(chunk({"tool_calls": [{"index": 0, "type": "function", "function": {"name": "x", "arguments": "{}"}}]}))
        acc.feed(chunk({}, finish="tool_calls"))
        with self.assertRaises(ProtocolError):
            acc.finalize()

    def test_duplicate_tool_call_ids_rejected(self):
        acc = StreamAccumulator()
        acc.feed(
            chunk(
                {
                    "tool_calls": [
                        {"index": 0, "id": "dup", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                        {"index": 1, "id": "dup", "type": "function", "function": {"name": "b", "arguments": "{}"}},
                    ]
                }
            )
        )
        acc.feed(chunk({}, finish="tool_calls"))
        with self.assertRaises(ProtocolError):
            acc.finalize()

    def test_tool_call_on_nonzero_choice_is_protocol_error(self):
        acc = StreamAccumulator()
        acc.feed(chunk({"tool_calls": [{"index": 0, "id": "c", "type": "function", "function": {"name": "a", "arguments": "{}"}}]}, index=1))
        acc.feed(chunk({}, finish="tool_calls"))
        with self.assertRaises(ProtocolError):
            acc.finalize()

    def test_content_list_parts_are_extracted(self):
        acc = StreamAccumulator()
        acc.feed(chunk({"content": [{"type": "text", "text": "a"}, {"type": "image"}, {"type": "text", "text": "b"}]}))
        acc.feed(chunk({}, finish="stop"))
        self.assertEqual(acc.finalize().content, "ab")

    def test_error_payload_raises_api_error(self):
        acc = StreamAccumulator()
        with self.assertRaises(APIError):
            acc.feed({"error": {"message": "boom"}})

    def test_empty_arguments_normalized_to_empty_object(self):
        acc = StreamAccumulator()
        acc.feed(chunk({"tool_calls": [{"index": 0, "id": "c", "type": "function", "function": {"name": "list_dir", "arguments": ""}}]}))
        acc.feed(chunk({}, finish="tool_calls"))
        self.assertEqual(acc.finalize().tool_calls[0].arguments, "{}")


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

    def test_null_content_preserved_with_tool_calls(self):
        turn = parse_completion(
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
        self.assertIsNone(turn.content)
        message = turn_to_message(turn)
        self.assertIsNone(message["content"])
        self.assertEqual(message["tool_calls"][0]["id"], "c1")

    def test_dict_arguments_are_serialized(self):
        turn = parse_completion(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "list_dir", "arguments": {"path": "."}}}],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        )
        self.assertEqual(turn.tool_calls[0].arguments, '{"path":"."}')

    def test_missing_choices_is_protocol_error(self):
        with self.assertRaises(ProtocolError):
            parse_completion({"choices": []})

    def test_error_object_raises_api_error(self):
        with self.assertRaises(APIError):
            parse_completion({"error": {"message": "quota exhausted"}})

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ProtocolError):
            parse_completion(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {"id": "x", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                                    {"id": "x", "type": "function", "function": {"name": "b", "arguments": "{}"}},
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            )


if __name__ == "__main__":
    unittest.main()
