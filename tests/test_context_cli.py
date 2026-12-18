import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.mock_server import MockServer, text_completion

REPO_ROOT = Path(__file__).resolve().parent.parent


class ContextCliBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.sessions_dir = self.home / "sessions"
        self.sessions_dir.mkdir()
        self.workspace = self.root / "ws"
        self.workspace.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def env(self, extra=None):
        env = dict(os.environ)
        for key in ("MODELFLARE_API_KEY", "MODELFLARE_BASE_URL", "MODELFLARE_MODEL"):
            env.pop(key, None)
        env.update({
            "GPT_AGENT_HOME": str(self.home),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONPATH": str(REPO_ROOT),
        })
        if extra:
            env.update(extra)
        return env

    def write_session(self, name, messages, *, pending=None, revision=0, system_prompt=None):
        state = {
            "schema_version": 1,
            "session_id": name,
            "workspace": str(self.workspace.resolve()),
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "model": "mock-model",
            "messages": messages,
            "pending_tool_calls": pending or [],
            "revision": revision,
        }
        if system_prompt is not None:
            state["system_prompt"] = system_prompt
        path = self.sessions_dir / f"{name}.json"
        path.write_text(json.dumps(state), encoding="utf-8")
        return path

    def read_session(self, name):
        return json.loads((self.sessions_dir / f"{name}.json").read_text(encoding="utf-8"))

    def ctx(self, *args, input_text=None):
        kwargs = {"input": input_text} if input_text is not None else {"stdin": subprocess.DEVNULL}
        proc = subprocess.run(
            [sys.executable, "-m", "gpt_agent", "context", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            env=self.env(),
            **kwargs,
        )
        payload = json.loads(proc.stdout) if proc.stdout.strip() else None
        return proc, payload


SIMPLE = [
    {"role": "user", "content": "hello"},
    {"role": "assistant", "content": "hi"},
]
TOOL = [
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


class ContextCliTests(ContextCliBase):
    def test_list_show_and_full(self):
        self.write_session("s", SIMPLE)
        proc, payload = self.ctx("list", "--session", "s")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["count"], 2)
        self.assertEqual(payload["revision"], 0)
        self.assertEqual(payload["messages"][0]["preview"], "hello")
        proc, payload = self.ctx("show", "--session", "s", "--index", "1")
        self.assertEqual(payload["message"], {"role": "assistant", "content": "hi"})
        proc, payload = self.ctx("list", "--session", "s", "--full")
        self.assertEqual(payload["messages"][0]["message"]["content"], "hello")

    def test_mutations_and_revision(self):
        self.write_session("s", SIMPLE)
        proc, payload = self.ctx(
            "set-content", "--session", "s", "--index", "1", "--content", "changed"
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(payload["revision"], 1)
        state = self.read_session("s")
        self.assertEqual(state["messages"][1]["content"], "changed")
        self.assertEqual(state["revision"], 1)
        proc, payload = self.ctx(
            "set-content", "--session", "s", "--index", "1", "--content", "again",
            "--expect-revision", "0",
        )
        self.assertEqual(proc.returncode, 2)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"]["code"], "revision_conflict")
        self.assertEqual(payload["revision"], 1)
        self.assertEqual(self.read_session("s")["messages"][1]["content"], "changed")

    def test_content_sources(self):
        self.write_session("s", SIMPLE)
        content_file = self.root / "c.txt"
        content_file.write_text("from file", encoding="utf-8")
        proc, payload = self.ctx(
            "set-content", "--session", "s", "--index", "0", "--content-file", str(content_file)
        )
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(self.read_session("s")["messages"][0]["content"], "from file")
        proc, payload = self.ctx(
            "set-content", "--session", "s", "--index", "0", "--content-stdin",
            input_text="from stdin",
        )
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(self.read_session("s")["messages"][0]["content"], "from stdin")
        proc, payload = self.ctx(
            "set-content", "--session", "s", "--index", "0", "--content", "x",
            "--content-file", str(content_file),
        )
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(payload["error"]["code"], "invalid_argument")

    def test_insert_delete_clear(self):
        self.write_session("s", SIMPLE)
        proc, payload = self.ctx(
            "insert", "--session", "s", "--index", "2", "--role", "user", "--content", "q"
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(
            [m["role"] for m in self.read_session("s")["messages"]],
            ["user", "assistant", "user"],
        )
        proc, payload = self.ctx("delete", "--session", "s", "--start", "1", "--end", "3")
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(len(self.read_session("s")["messages"]), 1)
        proc, payload = self.ctx("delete", "--session", "s", "--index", "0")
        self.assertEqual(self.read_session("s")["messages"], [])
        proc, payload = self.ctx("clear", "--session", "s")
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(payload["count"], 0)

    def test_tool_message_insert_with_message_file(self):
        self.write_session("s", TOOL[:2], pending=["c1"])
        msg = self.root / "m.json"
        msg.write_text(json.dumps({"role": "tool", "tool_call_id": "c1", "content": "result"}), encoding="utf-8")
        proc, payload = self.ctx("insert", "--session", "s", "--index", "2", "--message-file", str(msg))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        state = self.read_session("s")
        self.assertEqual(state["messages"][2]["tool_call_id"], "c1")
        self.assertEqual(state["pending_tool_calls"], [])

    def test_invalid_transcript_edit_is_rejected_atomically(self):
        self.write_session("s", TOOL)
        before = self.read_session("s")
        proc, payload = self.ctx("delete", "--session", "s", "--index", "2")
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(payload["error"]["code"], "missing_tool_result")
        self.assertEqual(self.read_session("s"), before)

    def test_deleting_pending_call_clears_pending(self):
        self.write_session("s", TOOL[:2], pending=["c1"])
        proc, payload = self.ctx("delete", "--session", "s", "--index", "1")
        self.assertEqual(proc.returncode, 0)
        state = self.read_session("s")
        self.assertEqual(state["pending_tool_calls"], [])
        self.assertEqual([m["role"] for m in state["messages"]], ["user"])

    def test_system_get_set_clear(self):
        self.write_session("s", SIMPLE)
        proc, payload = self.ctx("system", "--session", "s")
        self.assertIsNone(payload["system_prompt"])
        proc, payload = self.ctx("system", "--session", "s", "--content", "be terse")
        self.assertEqual(payload["system_prompt"], "be terse")
        self.assertEqual(payload["revision"], 1)
        self.assertEqual(self.read_session("s")["system_prompt"], "be terse")
        self.assertEqual(self.read_session("s")["revision"], 1)
        proc, payload = self.ctx("system", "--session", "s", "--clear")
        self.assertIsNone(payload["system_prompt"])
        self.assertNotIn("system_prompt", self.read_session("s"))

    def test_apply_batch_file(self):
        self.write_session("s", SIMPLE)
        ops = self.root / "ops.json"
        ops.write_text(json.dumps([
            {"op": "insert", "index": 2, "role": "user", "content": "q"},
            {"op": "set_content", "index": 0, "content": "H"},
            {"op": "delete", "index": 2},
        ]), encoding="utf-8")
        proc, payload = self.ctx("apply", "--session", "s", "--ops-file", str(ops))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(payload["op"], "apply")
        self.assertEqual(len(payload["results"]), 3)
        self.assertEqual(self.read_session("s")["messages"][0]["content"], "H")

    def test_apply_batch_atomic_on_failure(self):
        self.write_session("s", SIMPLE)
        before = self.read_session("s")
        ops = self.root / "ops.json"
        ops.write_text(json.dumps([
            {"op": "set_content", "index": 0, "content": "H"},
            {"op": "delete", "index": 99},
        ]), encoding="utf-8")
        proc, payload = self.ctx("apply", "--session", "s", "--ops-file", str(ops))
        self.assertEqual(proc.returncode, 2)
        self.assertIn("operation #1", payload["error"]["message"])
        self.assertEqual(self.read_session("s"), before)

    def test_errors_are_json_with_exit_codes(self):
        proc, payload = self.ctx("list", "--session", "missing")
        self.assertEqual(proc.returncode, 5)
        self.assertEqual(payload["error"]["code"], "session_error")
        self.write_session("s", SIMPLE)
        proc, payload = self.ctx("show", "--session", "s", "--index", "99")
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(payload["error"]["code"], "invalid_index")
        self.assertEqual(payload["error"]["index"], 99)
        proc, payload = self.ctx("list", "--session", "../evil")
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(payload["error"]["code"], "usage_error")

    def test_create_session_then_edit(self):
        proc, payload = self.ctx(
            "insert", "--session", "new", "--create", "--index", "0",
            "--role", "user", "--content", "hi", "--cwd", str(self.workspace),
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(payload["count"], 1)
        state = self.read_session("new")
        self.assertEqual(state["workspace"], str(self.workspace.resolve()))
        self.assertEqual(state["messages"][0]["content"], "hi")

    def test_create_rejected_for_read_only_commands(self):
        proc, payload = self.ctx("list", "--session", "new", "--create")
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(payload["error"]["code"], "invalid_argument")

    def test_workspace_binding_check(self):
        self.write_session("s", SIMPLE)
        other = self.root / "other"
        other.mkdir()
        proc, payload = self.ctx("list", "--session", "s", "--cwd", str(other))
        self.assertEqual(proc.returncode, 5)
        self.assertIn("belongs to workspace", payload["error"]["message"])
        proc, payload = self.ctx("list", "--session", "s", "--cwd", str(self.workspace))
        self.assertEqual(proc.returncode, 0)


    def test_edited_context_is_used_by_next_run(self):
        server = MockServer().start()
        try:
            server.script(text_completion("answer"))
            self.write_session("s", SIMPLE)
            env = self.env({
                "MODELFLARE_BASE_URL": server.url,
                "MODELFLARE_API_KEY": "test-key",
            })
            edit = subprocess.run(
                [sys.executable, "-m", "gpt_agent", "context", "set-content",
                 "--session", "s", "--index", "0", "--content", "edited hello"],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, env=env,
            )
            self.assertEqual(edit.returncode, 0, edit.stderr)
            proc = subprocess.run(
                [sys.executable, "-m", "gpt_agent", "--cwd", str(self.workspace),
                 "--color", "never", "--session", "s", "--continue", "--print", "next"],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            sent = server.requests[0]["body"]["messages"]
            self.assertEqual(
                [(m["role"], m["content"]) for m in sent if m["role"] != "system"],
                [("user", "edited hello"), ("assistant", "hi"), ("user", "next")],
            )
        finally:
            server.stop()


class ContextSystemPromptRunTests(ContextCliBase):
    def test_session_system_prompt_override_used_by_run(self):
        server = MockServer().start()
        try:
            server.script(text_completion("answer"))
            self.write_session("s", SIMPLE, system_prompt="CUSTOM SYSTEM")
            env = self.env({
                "MODELFLARE_BASE_URL": server.url,
                "MODELFLARE_API_KEY": "test-key",
            })
            proc = subprocess.run(
                [sys.executable, "-m", "gpt_agent", "--cwd", str(self.workspace),
                 "--color", "never", "--session", "s", "--continue", "--print", "next"],
                stdin=subprocess.DEVNULL, capture_output=True, text=True,
                timeout=30, env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            sent = server.requests[0]["body"]["messages"]
            self.assertEqual(sent[0], {"role": "system", "content": "CUSTOM SYSTEM"})
            users = [m.get("content") for m in sent if m["role"] == "user"]
            self.assertEqual(users, ["hello", "next"])
        finally:
            server.stop()


class SessionsCliTests(ContextCliBase):
    def sessions_list(self, *args):
        proc = subprocess.run(
            [sys.executable, "-m", "gpt_agent", "sessions", *args],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            encoding="utf-8", timeout=30, env=self.env(),
        )
        payload = json.loads(proc.stdout) if proc.stdout.strip() else None
        return proc, payload

    def test_lists_sessions_newest_first(self):
        self.write_session("old", SIMPLE)
        self.write_session("new", SIMPLE)
        # bump updated_at on "new"
        path = self.sessions_dir / "new.json"
        state = json.loads(path.read_text())
        state["updated_at"] = "2026-02-02T00:00:00Z"
        path.write_text(json.dumps(state))
        proc, payload = self.sessions_list()
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(payload["count"], 2)
        self.assertEqual(payload["sessions"][0]["session"], "new")
        self.assertEqual(payload["sessions"][0]["messages"], 2)

    def test_single_session_and_errors(self):
        self.write_session("s", SIMPLE)
        proc, payload = self.sessions_list("--session", "s")
        self.assertEqual(payload["session"]["revision"], 0)
        proc, payload = self.sessions_list("--session", "missing")
        self.assertEqual(proc.returncode, 5)
        self.assertEqual(payload["error"]["code"], "session_error")

    def test_workspace_filter(self):
        self.write_session("s", SIMPLE)
        other = self.root / "other"
        other.mkdir()
        proc, payload = self.sessions_list("--workspace", str(other))
        self.assertEqual(payload["count"], 0)
        proc, payload = self.sessions_list("--workspace", str(self.workspace))
        self.assertEqual(payload["count"], 1)


if __name__ == "__main__":
    unittest.main()
