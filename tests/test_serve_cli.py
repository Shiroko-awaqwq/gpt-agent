import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.mock_server import MockServer, text_completion, tool_completion

REPO_ROOT = Path(__file__).resolve().parent.parent


class ServeCliBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ws = self.root / "ws"
        self.ws.mkdir()
        self.home = self.root / "home"
        self.home.mkdir()
        self.server = MockServer().start()
        self.proc = None

    def tearDown(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                pass
        self.server.stop()
        self.tmp.cleanup()

    def env(self):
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
        return env

    def start(self, *extra):
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "gpt_agent", "serve", "--cwd", str(self.ws),
             "--color", "never", *extra],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", env=self.env(),
        )
        ready = self.read()
        self.assertEqual(ready["type"], "ready")
        return ready

    def read(self):
        assert self.proc is not None and self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            raise AssertionError(f"serve closed unexpectedly; stderr={self.stderr()}")
        return json.loads(line)

    def send(self, payload):
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

    def stderr(self):
        return self.proc.stderr.read() if self.proc is not None and self.proc.stderr is not None else ""

    def wait_result(self):
        events = []
        while True:
            msg = self.read()
            if msg["type"] == "result":
                return msg, events
            if msg["type"] == "event":
                events.append(msg["event"])


class ServeProtocolTests(ServeCliBase):
    def test_ready_task_and_shutdown(self):
        ready = self.start()
        self.assertEqual(ready["protocol"], 1)
        self.assertIn("read_file", ready["tools"])
        self.assertEqual(ready["collaborators"], [])
        self.server.script(text_completion("hello"))
        self.send({"type": "task", "id": "t1", "task": "say hi"})
        result, events = self.wait_result()
        self.assertEqual(result["id"], "t1")
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["answer"], "hello")
        self.assertEqual(result["steps"], 1)
        self.assertTrue(any(e.get("type") == "model.turn" for e in events))
        self.send({"type": "shutdown"})
        self.assertEqual(self.read()["type"], "bye")
        self.assertEqual(self.proc.wait(timeout=10), 0)

    def test_invalid_task_returns_error_result(self):
        self.start()
        self.send({"type": "task", "id": "t1", "task": "   "})
        result = self.read()
        self.assertEqual(result["type"], "result")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "invalid_task")

    def test_unknown_message_type_and_bad_json_keep_server_alive(self):
        self.start()
        self.send({"type": "nonsense"})
        err = self.read()
        self.assertEqual(err["type"], "error")
        self.assertEqual(err["error"]["code"], "unknown_message_type")
        self.proc.stdin.write("not json\n")
        self.proc.stdin.flush()
        err = self.read()
        self.assertEqual(err["type"], "error")
        self.assertEqual(err["error"]["code"], "bad_message")
        self.server.script(text_completion("still here"))
        self.send({"type": "task", "id": "t2", "task": "hi"})
        result, _events = self.wait_result()
        self.assertTrue(result["ok"])
        self.assertEqual(result["answer"], "still here")

    def test_list_reports_tools_and_depth(self):
        self.start("--tools", "delegated")
        self.send({"type": "list"})
        info = self.read()
        self.assertEqual(info["type"], "info")
        self.assertEqual(info["protocol"], 1)
        self.assertIn("write_file", info["tools"])
        self.assertEqual(info["delegation_depth"], 0)
        self.assertEqual(info["max_delegation_depth"], 2)

    def test_delegated_tool_call_round_trip(self):
        self.start("--tools", "delegated")
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"out.txt","content":"data"}')]),
            text_completion("done after result"),
        )
        self.send({"type": "task", "id": "t1", "task": "write out.txt"})
        # drain until delegated
        while True:
            msg = self.read()
            if msg["type"] == "delegated":
                break
            self.assertEqual(msg["type"], "event")
        self.assertEqual(msg["id"], "t1")
        pending = msg["pending_tool_calls"]
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["id"], "c1")
        self.assertFalse((self.ws / "out.txt").exists())
        self.send({"type": "tool_results", "id": "t1", "results": {"c1": {"ok": True}}})
        result, _events = self.wait_result()
        self.assertTrue(result["ok"])
        self.assertEqual(result["answer"], "done after result")
        sent = self.server.requests[1]["body"]["messages"]
        tool_msg = next(m for m in sent if m.get("role") == "tool")
        self.assertEqual(tool_msg["tool_call_id"], "c1")
        self.assertEqual(json.loads(tool_msg["content"]), {"ok": True})

    def test_cancel_during_delegation(self):
        self.start("--tools", "delegated")
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"out.txt","content":"data"}')])
        )
        self.send({"type": "task", "id": "t1", "task": "write"})
        while True:
            msg = self.read()
            if msg["type"] == "delegated":
                break
        self.send({"type": "cancel", "id": "t1"})
        result, _ = self.wait_result()
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(result["error"]["code"], "cancelled")

    def test_session_persists_across_tasks(self):
        self.start()
        self.server.script(text_completion("first"), text_completion("second"))
        self.send({"type": "task", "id": "t1", "task": "one", "session": "s"})
        first, _ = self.wait_result()
        self.assertTrue(first["ok"])
        self.send({"type": "task", "id": "t2", "task": "two", "session": "s"})
        second, _ = self.wait_result()
        self.assertTrue(second["ok"])
        sent = self.server.requests[1]["body"]["messages"]
        self.assertEqual(
            [(m["role"], m.get("content")) for m in sent if m["role"] != "system"],
            [("user", "one"), ("assistant", "first"), ("user", "two")],
        )
        self.assertTrue((self.home / "sessions" / "s.json").is_file())

    def test_invalid_session_name(self):
        self.start()
        self.send({"type": "task", "id": "t1", "task": "hi", "session": "../evil"})
        result = self.read()
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "usage_error")

    def test_eof_with_pending_marks_state_unknown(self):
        self.start("--tools", "delegated")
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"out.txt","content":"data"}')]),
            text_completion("after eof"),
        )
        self.send({"type": "task", "id": "t1", "task": "write", "session": "s"})
        while True:
            msg = self.read()
            if msg["type"] == "delegated":
                break
        self.proc.stdin.close()
        self.proc.wait(timeout=10)
        state = json.loads((self.home / "sessions" / "s.json").read_text(encoding="utf-8"))
        tool_msgs = [m for m in state["messages"] if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(json.loads(tool_msgs[0]["content"])["error"]["code"], "state_unknown")


class DelegateTaskEndToEndTests(ServeCliBase):
    def write_collaborator(self):
        script = self.root / "collab.py"
        script.write_text(
            'import json, sys\n'
            'print(json.dumps({"type": "ready", "protocol": 1}), flush=True)\n'
            'for line in sys.stdin:\n'
            '    if not line.strip():\n'
            '        continue\n'
            '    msg = json.loads(line)\n'
            '    if msg.get("type") == "task":\n'
            '        print(json.dumps({"type": "result", "id": msg.get("id"), "ok": True,\n'
            '                          "status": "completed",\n'
            '                          "answer": "sub:" + msg["task"]}), flush=True)\n',
            encoding="utf-8",
        )
        spec = self.root / "collabs.json"
        spec.write_text(
            json.dumps({"helper": {"argv": [sys.executable, str(script)], "timeout": 20}}),
            encoding="utf-8",
        )
        return spec

    def test_cli_loads_collaborators_and_exposes_delegate_task(self):
        spec = self.write_collaborator()
        self.server.script(
            tool_completion([("c1", "delegate_task", '{"task":"sub work","collaborator":"helper"}')]),
            text_completion("parent says done"),
        )
        proc = subprocess.run(
            [sys.executable, "-m", "gpt_agent", "--cwd", str(self.ws), "--color", "never",
             "--collaborators", str(spec), "--jsonl", "delegate please"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", timeout=60, env=self.env(),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        final = events[-1]
        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["answer"], "parent says done")
        # tool schemas offered to the model include delegate_task
        names = [t["function"]["name"] for t in self.server.requests[0]["body"]["tools"]]
        self.assertIn("delegate_task", names)
        # the delegate_task result fed back to the model carries the collaborator answer
        sent = self.server.requests[1]["body"]["messages"]
        tool_msg = next(m for m in sent if m.get("role") == "tool")
        payload = json.loads(tool_msg["content"])
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["answer"], "sub:sub work")

    def test_bad_collaborators_file_is_usage_error(self):
        bad = self.root / "bad.json"
        bad.write_text("{}", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "gpt_agent", "serve", "--cwd", str(self.ws),
             "--collaborators", str(bad)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", timeout=30, env=self.env(),
        )
        # empty table is valid: a serve process with zero collaborators starts and waits
        self.assertEqual(proc.returncode, 0, proc.stderr)
        bad.write_text("{not json", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "gpt_agent", "serve", "--cwd", str(self.ws),
             "--collaborators", str(bad)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", timeout=30, env=self.env(),
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("not valid JSON", proc.stderr)

    def test_serve_ready_lists_collaborators(self):
        spec = self.write_collaborator()
        ready = self.start("--collaborators", str(spec))
        self.assertEqual(ready["collaborators"], ["helper"])
        self.assertIn("delegate_task", ready["tools"])


if __name__ == "__main__":
    unittest.main()
