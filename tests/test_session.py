import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from gpt_agent.models import SessionError, UsageError
from gpt_agent.session import (
    SESSION_SCHEMA_VERSION,
    STATE_UNKNOWN_CONTENT,
    SessionStore,
    new_state,
    repair_incomplete,
)


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.workspace = self.root / "project"
        self.workspace.mkdir()
        self.store = SessionStore(self.root / "sessions")

    def tearDown(self):
        self.tmp.cleanup()

    def test_name_validation(self):
        for good in ("demo", "a.b-c_d", "S1", "x" * 64):
            self.assertEqual(SessionStore.validate_name(good), good)
        for bad in ("", "../evil", "a/b", "a\\b", "-lead", ".hidden", "x" * 65, "a b"):
            with self.assertRaises(UsageError, msg=bad):
                SessionStore.validate_name(bad)

    def test_save_load_roundtrip(self):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": '{"ok":true}'},
            {"role": "assistant", "content": "done"},
        ]
        state = new_state("demo", self.workspace, "mock-model")
        state["messages"] = messages
        self.store.save(state)
        path = self.store.path("demo")
        self.assertTrue(path.is_file())
        self.assertTrue(self.store.exists("demo"))
        leftovers = [p.name for p in path.parent.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])
        loaded, notes = self.store.load("demo", self.workspace)
        self.assertEqual(notes, [])
        self.assertEqual(loaded["messages"], messages)
        self.assertEqual(loaded["schema_version"], SESSION_SCHEMA_VERSION)
        self.assertEqual(loaded["workspace"], str(self.workspace))
        self.assertEqual(loaded["model"], "mock-model")
        self.assertNotIn("api_key", json.dumps(loaded).lower())

    def test_workspace_mismatch_is_refused(self):
        state = new_state("demo", self.workspace, "m")
        self.store.save(state)
        other = self.root / "other"
        other.mkdir()
        with self.assertRaises(SessionError):
            self.store.load("demo", other)

    def test_corrupt_and_wrong_schema_rejected(self):
        self.store.dir.mkdir(parents=True, exist_ok=True)
        (self.store.dir / "bad.json").write_text("{not json", encoding="utf-8")
        with self.assertRaises(SessionError):
            self.store.load("bad", self.workspace)
        state = new_state("old", self.workspace, "m")
        state["schema_version"] = 999
        (self.store.dir / "old.json").write_text(json.dumps(state), encoding="utf-8")
        with self.assertRaises(SessionError):
            self.store.load("old", self.workspace)

    def test_crash_recovery_inserts_state_unknown(self):
        messages = [
            {"role": "user", "content": "do it"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}},
                    {"id": "c2", "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": '{"ok":true}'},
        ]
        state = new_state("crash", self.workspace, "m")
        state["messages"] = messages
        self.store.save(state)
        loaded, notes = self.store.load("crash", self.workspace)
        self.assertEqual(notes, ["c2"])
        repaired = loaded["messages"]
        self.assertEqual(len(repaired), 4)
        self.assertEqual(repaired[2]["tool_call_id"], "c1")
        self.assertEqual(repaired[3]["role"], "tool")
        self.assertEqual(repaired[3]["tool_call_id"], "c2")
        self.assertEqual(repaired[3]["content"], STATE_UNKNOWN_CONTENT)
        payload = json.loads(repaired[3]["content"])
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"]["code"], "state_unknown")
        # Re-loading the repaired transcript is stable (nothing left to repair).
        second, notes2 = self.store.load("crash", self.workspace)
        self.assertEqual(notes2, [])
        self.assertEqual(second["messages"], repaired)

    def test_repair_all_missing_results_in_order(self):
        messages = [
            {"role": "user", "content": "x"},
            {
                "role": "assistant",
                "content": "checking",
                "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}},
                    {"id": "b", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}},
                ],
            },
        ]
        repaired, notes = repair_incomplete(messages)
        self.assertEqual(notes, ["a", "b"])
        self.assertEqual([m.get("tool_call_id") for m in repaired[2:]], ["a", "b"])
        self.assertEqual(repaired[1]["content"], "checking")

    def test_latest_for_workspace(self):
        self.assertIsNone(self.store.latest_for_workspace(self.workspace))
        state_a = new_state("first", self.workspace, "m")
        self.store.save(state_a)
        time.sleep(0.01)
        state_b = new_state("second", self.workspace, "m")
        self.store.save(state_b)
        self.assertEqual(self.store.latest_for_workspace(self.workspace), "second")
        other = self.root / "other"
        other.mkdir()
        state_other = new_state("other", other, "m")
        self.store.save(state_other)
        self.assertEqual(self.store.latest_for_workspace(self.workspace), "second")
        self.assertEqual(self.store.latest_for_workspace(other), "other")

    def test_symlinked_session_file_is_refused(self):
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(outside, ignore_errors=True))
        target = outside / "secret.json"
        target.write_text(json.dumps(new_state("demo", self.workspace, "m")), encoding="utf-8")
        self.store.dir.mkdir(parents=True, exist_ok=True)
        try:
            os.symlink(target, self.store.path("demo"))
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation not permitted here")
        self.assertFalse(self.store.exists("demo"))
        self.assertIsNone(self.store.latest_for_workspace(self.workspace))
        with self.assertRaises(SessionError):
            self.store.load("demo", self.workspace)
        with self.assertRaises(SessionError):
            self.store.save(new_state("demo", self.workspace, "m"))

    def test_oversized_session_refused(self):
        self.store.save(new_state("big", self.workspace, "m"))
        with mock.patch("gpt_agent.session.MAX_SESSION_BYTES", 10):
            with self.assertRaises(SessionError):
                self.store.load("big", self.workspace)


if __name__ == "__main__":
    unittest.main()
