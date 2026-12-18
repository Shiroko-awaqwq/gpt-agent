import json
import os
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path

from gpt_agent.driver import AgentDriver, DriverClosed, Turn
from tests.mock_server import MockServer, text_completion, tool_completion

REPO_ROOT = Path(__file__).resolve().parent.parent


class DriverHarness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ws = self.root / "ws"
        self.ws.mkdir()
        self.home = self.root / "home"
        self.home.mkdir()
        self.server = MockServer().start()
        self.proc: AgentDriver | None = None

    def tearDown(self):
        if self.proc is not None:
            self.proc.close()
        self.server.stop()
        self.tmp.cleanup()

    def make(self, args=None, timeout=30.0, on_event=None):
        env = dict(os.environ)
        for key in ("MODELFLARE_API_KEY", "MODELFLARE_BASE_URL", "MODELFLARE_MODEL"):
            env.pop(key, None)
        env.update({
            "GPT_AGENT_HOME": str(self.home),
            "MODELFLARE_BASE_URL": self.server.url,
            "MODELFLARE_API_KEY": "test-key",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONPATH": str(REPO_ROOT),
        })
        argv = [sys.executable, "-m", "gpt_agent", "--cwd", str(self.ws), "--color", "never",
                "--tools", "delegated", "--session", "d", "--drive", *(args or [])]
        self.proc = AgentDriver(argv, env=env, timeout=timeout, on_event=on_event)
        return self.proc.start()


class DriverTests(DriverHarness):
    def test_delegated_turn_round_trip(self):
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"out.txt","content":"secret"}')]),
            text_completion("all done"),
        )
        driver = self.make()
        turn = driver.turn("write out.txt")
        self.assertEqual(turn.kind, "delegated")
        self.assertEqual(len(turn.calls), 1)
        call = turn.calls[0]
        self.assertEqual(call["id"], "c1")
        self.assertEqual(call["name"], "write_file")
        self.assertEqual(call["arguments_json"], {"path": "out.txt", "content": "secret"})
        self.assertEqual(call["preview"]["kind"], "file_change")
        # The child did not execute the write itself.
        self.assertFalse((self.ws / "out.txt").exists())
        # Main agent decides to redact and answer with a fake result.
        final = driver.resume({"c1": {"ok": True, "redacted": True}})
        self.assertEqual(final.kind, "completed")
        self.assertEqual(final.event["answer"], "all done")
        sent = self.server.requests[1]["body"]["messages"]
        tool_msg = next(m for m in sent if m.get("role") == "tool")
        self.assertEqual(tool_msg["tool_call_id"], "c1")
        self.assertEqual(json.loads(tool_msg["content"]), {"ok": True, "redacted": True})
        self.assertEqual(driver.close(), 0)

    def test_multiple_turns_in_one_process(self):
        self.server.script(text_completion("first"), text_completion("second"))
        driver = self.make()
        first = driver.turn("one")
        self.assertEqual(first.kind, "completed")
        self.assertEqual(first.event["answer"], "first")
        second = driver.turn("two")
        self.assertEqual(second.kind, "completed")
        self.assertEqual(second.event["answer"], "second")
        # The second request carries the whole history.
        sent = self.server.requests[1]["body"]["messages"]
        self.assertEqual([m["role"] for m in sent], ["system", "user", "assistant", "user"])

    def test_run_to_completion_answers_batches(self):
        self.server.script(
            tool_completion(
                [
                    ("c1", "write_file", '{"path":"a","content":"1"}'),
                    ("c2", "run_shell", '{"command":"echo hi"}'),
                ]
            ),
            text_completion("final"),
        )
        driver = self.make()
        resolved = []
        turn = driver.run_to_completion(
            "do both", lambda call: (resolved.append(call["id"]) or {"ok": True})
        )
        self.assertEqual(turn.kind, "completed")
        self.assertEqual(resolved, ["c1", "c2"])
        self.assertEqual(turn.event["answer"], "final")

    def test_local_tool_runs_without_delegation(self):
        (self.ws / "a.txt").write_text("alpha\n", encoding="utf-8")
        self.server.script(
            tool_completion([("c1", "read_file", '{"path":"a.txt"}')]),
            text_completion("read it"),
        )
        driver = self.make()
        turn = driver.turn("read a.txt")
        self.assertEqual(turn.kind, "completed")
        self.assertTrue(any(e["type"] == "tool.result" for e in turn.events))
        self.assertFalse(any(e["type"] == "run.delegated" for e in turn.events))

    def test_child_events_are_observed(self):
        seen = []
        self.server.script(text_completion("ok"))
        driver = self.make(on_event=seen.append)
        driver.turn("hi")
        types = [e["type"] for e in seen]
        self.assertIn("model.request", types)
        self.assertIn("run.completed", types)

    def test_stderr_never_blocks_and_is_kept(self):
        # gpt-agent prints a delegation notice on stderr; the driver drains it
        # on a thread so a full pipe can never deadlock the child.
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"a","content":"1"}')]),
            text_completion("closed out"),
        )
        driver = self.make()
        turn = driver.turn("write")
        self.assertEqual(turn.kind, "delegated")
        self.assertEqual(driver.close(), 0)
        self.assertIn("delegated", driver.stderr)

    def test_event_timeout_kills_child(self):
        # A child that never speaks: read_event must time out and kill it.
        driver = AgentDriver(
            [sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.2
        )
        self.proc = driver.start()
        driver.prompt("hi")
        with self.assertRaises(TimeoutError):
            driver.read_event()
        self.assertIsNotNone(driver.proc.poll())

    def test_send_after_close_raises(self):
        self.server.script(text_completion("ok"))
        driver = self.make()
        driver.turn("hi")
        driver.close()
        with self.assertRaises(DriverClosed):
            driver.prompt("again")

    def test_driver_error_events_bad_message(self):
        self.server.script(text_completion("ok"))
        driver = self.make()
        driver.turn("hi")
        driver.send({"type": "nonsense"})
        event = driver.read_event()
        self.assertEqual(event["type"], "driver.error")
        # child stays alive
        self.server.script(text_completion("still here"))
        turn = driver.turn("again")
        self.assertEqual(turn.kind, "completed")
        self.assertEqual(turn.event["answer"], "still here")


class DriverContextTests(DriverHarness):
    def test_context_list_show_and_edit_live(self):
        self.server.script(text_completion("first answer"), text_completion("second answer"))
        driver = self.make()
        turn = driver.turn("hello")
        self.assertEqual(turn.kind, "completed")
        listed = driver.context("list")
        self.assertEqual(listed["op"], "list")
        self.assertEqual(listed["count"], 2)
        self.assertEqual(listed["messages"][0]["preview"], "hello")
        shown = driver.context("show", {"index": 0})
        self.assertEqual(shown["message"]["content"], "hello")

        edited = driver.context("set_content", {"index": 0, "content": "edited hello"})
        self.assertTrue(edited["ok"])
        self.assertGreaterEqual(edited["revision"], 1)

        # the next model request sees the edited context
        turn2 = driver.turn("second")
        self.assertEqual(turn2.kind, "completed")
        sent = self.server.requests[1]["body"]["messages"]
        self.assertEqual(sent[1]["content"], "edited hello")

    def test_context_insert_and_delete(self):
        self.server.script(text_completion("one"), text_completion("two"))
        driver = self.make()
        driver.turn("hi")
        inserted = driver.context("insert", {"index": 1, "role": "user", "content": "injected"})
        self.assertTrue(inserted["ok"])
        self.assertEqual(inserted["count"], 3)
        deleted = driver.context("delete", {"index": 1})
        self.assertEqual(deleted["count"], 2)
        after = driver.context("list")
        self.assertEqual(after["count"], 2)

    def test_context_validation_error_is_returned_not_raised(self):
        self.server.script(text_completion("ok"), text_completion("still alive"))
        driver = self.make()
        driver.turn("hi")
        bad = driver.context("show", {"index": 99})
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error"]["code"], "invalid_index")
        self.assertEqual(bad["req"], 1)  # first context request in this process
        turn = driver.turn("still alive")
        self.assertEqual(turn.kind, "completed")

    def test_context_ops_batch_is_atomic(self):
        self.server.script(text_completion("hello world"))
        driver = self.make()
        driver.turn("hi")
        before = driver.context("list", {"full": True})
        result = driver.context_ops([
            {"op": "set_content", "index": 0, "content": "changed"},
            {"op": "delete", "index": 99},
        ])
        self.assertFalse(result["ok"])
        after = driver.context("list", {"full": True})
        self.assertEqual(before["messages"][0]["message"]["content"], after["messages"][0]["message"]["content"])

    def test_context_batch_success(self):
        self.server.script(text_completion("a"))
        driver = self.make()
        driver.turn("hi")
        result = driver.context_ops([
            {"op": "set_content", "index": 1, "content": "B"},
            {"op": "list"},
        ])
        self.assertTrue(result["ok"])
        self.assertEqual(result["results"][-1]["messages"][1]["preview"], "B")

    def test_context_system_prompt_updates_live_and_saved(self):
        self.server.script(text_completion("a"), text_completion("b"))
        driver = self.make()
        driver.turn("hi")
        result = driver.context("system", {"content": "CUSTOM"})
        self.assertEqual(result["system_prompt"], "CUSTOM")
        turn = driver.turn("again")
        self.assertEqual(turn.kind, "completed")
        sent = self.server.requests[1]["body"]["messages"]
        self.assertEqual(sent[0], {"role": "system", "content": "CUSTOM"})

    def test_context_helper_methods(self):
        self.server.script(text_completion("ok"))
        driver = self.make()
        driver.turn("hi")
        listed = driver.context_list()
        self.assertEqual(listed["count"], 2)
        shown = driver.context_show(0)
        self.assertEqual(shown["message"]["content"], "hi")
        changed = driver.context_set_content(0, "changed")
        self.assertTrue(changed["ok"])
        inserted = driver.context_insert(2, role="user", content="next")
        self.assertEqual(inserted["count"], 3)
        deleted = driver.context_delete(index=2)
        self.assertEqual(deleted["count"], 2)
        cleared = driver.context_clear()
        self.assertEqual(cleared["count"], 0)

    def test_context_edit_can_resolve_pending_delegation(self):
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"x","content":"y"}')]),
            text_completion("after edit"),
        )
        driver = self.make()
        turn = driver.turn("write")
        self.assertEqual(turn.kind, "delegated")
        # main agent decides to drop the pending call by editing the context
        listed = driver.context("list")
        self.assertEqual(listed["pending_tool_calls"], ["c1"])
        # delete the assistant tool_calls message (index 1): pending drops too
        deleted = driver.context("delete", {"index": 1})
        self.assertTrue(deleted["ok"])
        listed = driver.context("list")
        self.assertEqual(listed["pending_tool_calls"], [])
        # now a prompt is accepted again
        turn2 = driver.turn("continue without it")
        self.assertEqual(turn2.kind, "completed")
        self.assertEqual(turn2.event["answer"], "after edit")


if __name__ == "__main__":
    unittest.main()
