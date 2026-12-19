import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from gpt_agent.collab import (
    DEPTH_ENV,
    CollaboratorRunner,
    CollaboratorSpec,
    current_depth,
    parse_collaborators,
)
from gpt_agent.models import UsageError

FAKE = '''import json, os, sys
print(json.dumps({"type": "ready", "protocol": 1}), flush=True)
for line in sys.stdin:
    if not line.strip():
        continue
    msg = json.loads(line)
    if msg.get("type") == "task":
        print(json.dumps({
            "type": "result",
            "id": msg.get("id"),
            "ok": True,
            "status": "completed",
            "answer": "echo:" + msg["task"],
            "steps": 1,
            "depth": os.environ.get("GPT_AGENT_DELEGATION_DEPTH"),
        }), flush=True)
    elif msg.get("type") == "shutdown":
        break
'''


class CollabTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fake = self.root / "fake_collab.py"
        self.fake.write_text(FAKE, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def spec(self, name="fake", **kwargs):
        return CollaboratorSpec(name=name, argv=[sys.executable, str(self.fake)], **kwargs)

    def script(self, name, text):
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return CollaboratorSpec(name=name, argv=[sys.executable, str(path)])


class ParseCollaboratorsTests(unittest.TestCase):
    def test_valid_table(self):
        specs = parse_collaborators(
            {"coder": {"argv": ["python", "-m", "gpt_agent", "serve"], "description": "d", "timeout": 30}},
            "test",
        )
        self.assertEqual(specs["coder"].argv, ["python", "-m", "gpt_agent", "serve"])
        self.assertEqual(specs["coder"].timeout, 30.0)
        self.assertEqual(specs["coder"].description, "d")

    def test_invalid_tables(self):
        bad_inputs = [
            "not a dict",
            {"": {"argv": ["x"]}},
            {"bad name": {"argv": ["x"]}},
            {"x": {"argv": []}},
            {"x": {"argv": "not a list"}},
            {"x": {"argv": [1]}},
            {"x": {"description": "no argv"}},
            {"x": {"argv": ["a"], "timeout": 0}},
            {"x": {"argv": ["a"], "timeout": "soon"}},
            {"x": {"argv": ["a"], "unknown": 1}},
            {"x": {"argv": ["a"], "cwd": 5}},
        ]
        for bad in bad_inputs:
            with self.assertRaises(UsageError, msg=str(bad)[:60]):
                parse_collaborators(bad, "test")


class DepthTests(unittest.TestCase):
    def test_current_depth(self):
        self.assertEqual(current_depth({}), 0)
        self.assertEqual(current_depth({DEPTH_ENV: "2"}), 2)
        self.assertEqual(current_depth({DEPTH_ENV: "oops"}), 0)
        self.assertEqual(current_depth({DEPTH_ENV: "-3"}), 0)


class RunnerTests(CollabTestBase):
    def test_delegates_and_returns_answer(self):
        runner = CollaboratorRunner({"fake": self.spec()}, depth=0, max_depth=2)
        result = runner.run("hello")
        self.assertTrue(result["ok"])
        self.assertEqual(result["answer"], "echo:hello")
        self.assertEqual(result["collaborator"], "fake")

    def test_depth_env_is_incremented_for_child(self):
        script = self.script(
            "depth.py",
            'import json, os, sys\nprint(json.dumps({"type":"ready"}), flush=True)\n'
            'for line in sys.stdin:\n    msg = json.loads(line)\n    if msg.get("type") == "task":\n'
            '        print(json.dumps({"type":"result","id":msg.get("id"),"ok":True,"status":"completed","answer":os.environ.get("GPT_AGENT_DELEGATION_DEPTH","")}), flush=True)\n',
        )
        result = CollaboratorRunner({"d": script}, depth=1, max_depth=5).run("hi")
        self.assertEqual(result["answer"], "2")

    def test_depth_increments_and_is_enforced(self):
        runner = CollaboratorRunner({"fake": self.spec()}, depth=2, max_depth=2)
        result = runner.run("hello")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "delegation_depth_exceeded")

    def test_unknown_and_invalid_arguments(self):
        runner = CollaboratorRunner({"fake": self.spec()}, depth=0, max_depth=2)
        self.assertEqual(runner.run("hi", collaborator="nope")["error"]["code"], "unknown_collaborator")
        self.assertEqual(runner.run("")["error"]["code"], "invalid_task")
        self.assertEqual(runner.run("hi", timeout=0)["error"]["code"], "invalid_timeout")

    def test_no_collaborators(self):
        runner = CollaboratorRunner({}, depth=0, max_depth=2)
        self.assertEqual(runner.run("hi")["error"]["code"], "no_collaborators")

    def test_start_failure(self):
        runner = CollaboratorRunner(
            {"bad": CollaboratorSpec(name="bad", argv=[str(self.root / "missing-binary")])},
            depth=0, max_depth=2,
        )
        result = runner.run("hi")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "collaborator_start_failed")

    def test_timeout(self):
        slow = self.script(
            "slow.py",
            'import time, sys\nprint("{\\"type\\":\\"ready\\"}", flush=True)\ntime.sleep(30)\n',
        )
        runner = CollaboratorRunner({"slow": slow}, depth=0, max_depth=2)
        result = runner.run("hi", timeout=0.3)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "delegation_timeout")

    def test_exit_before_result(self):
        crash = self.script(
            "crash.py",
            'import json, sys\nprint(json.dumps({"type":"ready"}), flush=True)\nprint("boom", file=sys.stderr, flush=True)\nsys.exit(3)\n',
        )
        runner = CollaboratorRunner({"crash": crash}, depth=0, max_depth=2)
        result = runner.run("hi")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "collaborator_failed")
        self.assertIn("boom", result["error"]["message"])

    def test_error_result_from_collaborator(self):
        failing = self.script(
            "fail.py",
            'import json, sys\nprint(json.dumps({"type":"ready"}), flush=True)\n'
            'for line in sys.stdin:\n    msg = json.loads(line)\n    if msg.get("type") == "task":\n'
            '        print(json.dumps({"type":"result","id":msg.get("id"),"ok":False,"status":"error","error":{"code":"nope","message":"failed"}}), flush=True)\n',
        )
        runner = CollaboratorRunner({"fail": failing}, depth=0, max_depth=2)
        result = runner.run("hi")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "nope")

    def test_noise_on_stdout_is_ignored(self):
        noisy = self.script(
            "noisy.py",
            'import json, sys\nprint("starting up...", flush=True)\nprint(json.dumps({"type":"ready"}), flush=True)\n'
            'for line in sys.stdin:\n    msg = json.loads(line)\n    if msg.get("type") == "task":\n'
            '        print("thinking...")\n'
            '        print(json.dumps({"type":"result","id":msg.get("id"),"ok":True,"status":"completed","answer":"ok"}), flush=True)\n',
        )
        runner = CollaboratorRunner({"noisy": noisy}, depth=0, max_depth=2)
        self.assertEqual(runner.run("hi")["answer"], "ok")

    def test_nested_delegation_is_answered_with_error(self):
        nested = self.script(
            "nested.py",
            'import json, sys\nprint(json.dumps({"type":"ready"}), flush=True)\n'
            'for line in sys.stdin:\n    msg = json.loads(line)\n    if msg.get("type") == "task":\n'
            '        print(json.dumps({"type":"delegated","id":msg.get("id"),"pending_tool_calls":[{"id":"c1"}]}), flush=True)\n'
            '    elif msg.get("type") == "tool_results":\n'
            '        res = msg["results"]["c1"]\n'
            '        print(json.dumps({"type":"result","id":msg.get("id"),"ok":True,"status":"completed","answer":res["error"]["code"]}), flush=True)\n',
        )
        runner = CollaboratorRunner({"nested": nested}, depth=0, max_depth=2)
        result = runner.run("hi")
        self.assertTrue(result["ok"])
        self.assertEqual(result["answer"], "nested_delegation_unsupported")


if __name__ == "__main__":
    unittest.main()
