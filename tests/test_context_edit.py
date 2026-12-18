import copy
import unittest

from gpt_agent.context_edit import (
    ContextError,
    apply_op,
    apply_ops,
    outstanding_call_ids,
    prune_pending,
    validate_transcript,
)
from gpt_agent.session import new_state


def sample_state():
    state = new_state("s", "/ws", "m")
    state["messages"] = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    return state


def tool_state():
    state = new_state("s", "/ws", "m")
    state["messages"] = [
        {"role": "user", "content": "read a.txt"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '{"ok":true}'},
        {"role": "assistant", "content": "done"},
    ]
    return state


class ListShowTests(unittest.TestCase):
    def test_list_digest_and_full(self):
        state = sample_state()
        result = apply_op(state, "list", {})
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["revision"], 0)
        self.assertEqual(result["messages"][0]["preview"], "hello")
        self.assertNotIn("message", result["messages"][0])
        full = apply_op(state, "list", {"full": True})
        self.assertEqual(full["messages"][0]["message"], {"role": "user", "content": "hello"})

    def test_list_range(self):
        state = sample_state()
        result = apply_op(state, "list", {"start": 1, "end": 2})
        self.assertEqual([m["index"] for m in result["messages"]], [1])
        with self.assertRaises(ContextError) as ctx:
            apply_op(state, "list", {"start": 3})
        self.assertEqual(ctx.exception.code, "invalid_range")
        with self.assertRaises(ContextError):
            apply_op(state, "list", {"end": 5})

    def test_digest_tool_calls_and_tool_message(self):
        state = tool_state()
        result = apply_op(state, "list", {})
        assistant = result["messages"][1]
        self.assertEqual(assistant["tool_calls"], [{"id": "c1", "name": "read_file"}])
        tool = result["messages"][2]
        self.assertEqual(tool["tool_call_id"], "c1")

    def test_show_full_message_and_errors(self):
        state = sample_state()
        result = apply_op(state, "show", {"index": 1})
        self.assertEqual(result["message"], {"role": "assistant", "content": "hi"})
        with self.assertRaises(ContextError) as ctx:
            apply_op(state, "show", {"index": 2})
        self.assertEqual(ctx.exception.code, "invalid_index")
        with self.assertRaises(ContextError):
            apply_op(state, "show", {})
        with self.assertRaises(ContextError):
            apply_op(state, "show", {"index": "0"})


class MutationTests(unittest.TestCase):
    def test_insert_user_and_assistant(self):
        state = sample_state()
        apply_op(state, "insert", {"index": 1, "role": "user", "content": "mid"})
        self.assertEqual([m["content"] for m in state["messages"]], ["hello", "mid", "hi"])
        apply_op(state, "insert", {"index": 3, "message": {"role": "assistant", "content": "end"}})
        self.assertEqual(state["messages"][-1]["content"], "end")
        self.assertEqual(len(state["messages"]), 4)

    def test_insert_rejects_bad_role_and_bounds(self):
        state = sample_state()
        with self.assertRaises(ContextError) as ctx:
            apply_op(state, "insert", {"index": 0, "role": "tool", "content": "x"})
        self.assertEqual(ctx.exception.code, "invalid_role")
        with self.assertRaises(ContextError):
            apply_op(state, "insert", {"index": 9, "role": "user", "content": "x"})
        self.assertEqual(len(state["messages"]), 2)

    def test_replace_and_set_content(self):
        state = sample_state()
        apply_op(state, "set_content", {"index": 0, "content": "edited"})
        self.assertEqual(state["messages"][0]["content"], "edited")
        apply_op(state, "replace", {"index": 1, "role": "assistant", "content": "new"})
        self.assertEqual(state["messages"][1], {"role": "assistant", "content": "new"})

    def test_delete_range_and_orphan_tool_rejected(self):
        state = tool_state()
        with self.assertRaises(ContextError) as ctx:
            apply_op(state, "delete", {"index": 2})
        self.assertEqual(ctx.exception.code, "missing_tool_result")
        self.assertEqual(len(state["messages"]), 4)
        apply_op(state, "delete", {"start": 1, "end": 3})
        self.assertEqual([m["role"] for m in state["messages"]], ["user", "assistant"])

    def test_delete_pending_call_drops_pending(self):
        state = tool_state()
        state["pending_tool_calls"] = ["c1"]
        state["messages"].pop(2)
        self.assertEqual(validate_transcript(state["messages"], {"c1"}), [])
        apply_op(state, "delete", {"index": 1})
        self.assertEqual(state["pending_tool_calls"], [])
        self.assertEqual([m["role"] for m in state["messages"]], ["user", "assistant"])

    def test_clear_keeps_system_prompt(self):
        state = sample_state()
        apply_op(state, "system", {"content": "SYS"})
        result = apply_op(state, "clear", {})
        self.assertEqual(result["count"], 0)
        self.assertEqual(state["messages"], [])
        self.assertEqual(state["system_prompt"], "SYS")
        self.assertEqual(state["pending_tool_calls"], [])

    def test_clear_with_pending_drops_pending(self):
        state = tool_state()
        state["pending_tool_calls"] = ["c1"]
        state["messages"].pop(2)
        apply_op(state, "clear", {})
        self.assertEqual(state["pending_tool_calls"], [])

    def test_system_get_set_clear(self):
        state = sample_state()
        self.assertIsNone(apply_op(state, "system", {})["system_prompt"])
        apply_op(state, "system", {"content": "be terse"})
        self.assertEqual(state["system_prompt"], "be terse")
        apply_op(state, "system", {"clear": True})
        self.assertNotIn("system_prompt", state)
        with self.assertRaises(ContextError):
            apply_op(state, "system", {"content": "x", "clear": True})

    def test_unknown_arguments_rejected(self):
        state = sample_state()
        with self.assertRaises(ContextError) as ctx:
            apply_op(state, "delete", {"index": 0, "bogus": 1})
        self.assertEqual(ctx.exception.code, "invalid_argument")
        with self.assertRaises(ContextError):
            apply_op(state, "nope", {})

    def test_batch_is_atomic(self):
        state = sample_state()
        before = copy.deepcopy(state)
        ops = [
            {"op": "set_content", "index": 0, "content": "changed"},
            {"op": "delete", "index": 99},
        ]
        with self.assertRaises(ContextError) as ctx:
            apply_ops(state, ops)
        self.assertIn("operation #1", ctx.exception.message)
        self.assertEqual(state, before)

    def test_batch_success(self):
        state = sample_state()
        results = apply_ops(
            state,
            [
                {"op": "insert", "index": 2, "role": "user", "content": "q"},
                {"op": "set_content", "index": 0, "content": "H"},
                {"op": "list"},
            ],
        )
        self.assertEqual(len(results), 3)
        self.assertEqual(results[-1]["count"], 3)
        self.assertEqual(state["messages"][0]["content"], "H")


class ValidationTests(unittest.TestCase):
    def test_valid_transcript(self):
        self.assertEqual(validate_transcript(tool_state()["messages"]), [])

    def test_missing_tool_result_and_orphan(self):
        messages = [
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]},
        ]
        issues = validate_transcript(messages)
        self.assertEqual([i["code"] for i in issues], ["missing_tool_result"])
        self.assertEqual(validate_transcript(messages, {"c1"}), [])

        orphan = [{"role": "tool", "tool_call_id": "c1", "content": "x"}]
        self.assertEqual([i["code"] for i in validate_transcript(orphan)], ["orphan_tool_message"])

    def test_wrong_tool_call_block(self):
        messages = [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]},
            {"role": "assistant", "content": "interrupt"},
            {"role": "tool", "tool_call_id": "c1", "content": "x"},
        ]
        codes = [issue["code"] for issue in validate_transcript(messages)]
        self.assertIn("orphan_tool_message", codes)
        self.assertIn("missing_tool_result", codes)

    def test_duplicate_tool_result(self):
        messages = tool_state()["messages"]
        messages.insert(3, {"role": "tool", "tool_call_id": "c1", "content": "again"})
        codes = [issue["code"] for issue in validate_transcript(messages)]
        self.assertEqual(codes, ["duplicate_tool_result"])

    def test_invalid_content_and_role(self):
        self.assertEqual(
            [i["code"] for i in validate_transcript([{"role": "user", "content": 5}])],
            ["invalid_content"],
        )
        self.assertEqual(
            [i["code"] for i in validate_transcript([{"role": "bogus", "content": "x"}])],
            ["invalid_role"],
        )

    def test_outstanding_and_prune(self):
        state = tool_state()
        self.assertEqual(outstanding_call_ids(state["messages"]), [])
        messages = state["messages"][:2]
        self.assertEqual(outstanding_call_ids(messages), ["c1"])
        self.assertEqual(prune_pending(messages, ["c1", "gone"]), ["c1"])


if __name__ == "__main__":
    unittest.main()
