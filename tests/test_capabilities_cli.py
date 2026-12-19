import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class CapabilitiesCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.ws = self.root / "ws"
        self.ws.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def caps(self, *args):
        env = dict(os.environ)
        for key in ("MODELFLARE_API_KEY", "MODELFLARE_BASE_URL", "MODELFLARE_MODEL"):
            env.pop(key, None)
        env.update({
            "GPT_AGENT_HOME": str(self.home),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONPATH": str(REPO_ROOT),
        })
        proc = subprocess.run(
            [sys.executable, "-m", "gpt_agent", "capabilities", "--cwd", str(self.ws), *args],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            encoding="utf-8", timeout=30, env=env,
        )
        payload = json.loads(proc.stdout) if proc.stdout.strip() else None
        return proc, payload

    def test_works_without_api_key_and_reports_owners(self):
        proc, payload = self.caps("--tools", "delegated")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["mode"], "delegated")
        by_name = {t["name"]: t for t in payload["tools"]}
        self.assertEqual(by_name["read_file"]["owner"], "local")
        self.assertEqual(by_name["write_file"]["owner"], "delegate")
        self.assertEqual(by_name["run_shell"]["owner"], "delegate")
        self.assertTrue(by_name["read_file"]["read_only"])

    def test_denied_tool_is_hidden_in_readonly_mode(self):
        proc, payload = self.caps("--tools", "readonly")
        by_name = {t["name"]: t for t in payload["tools"]}
        self.assertEqual(by_name["write_file"]["owner"], "deny")
        self.assertFalse(by_name["write_file"]["visible"])
        self.assertTrue(by_name["read_file"]["visible"])

    def test_tool_owner_override_and_schema_flag(self):
        proc, payload = self.caps(
            "--tools", "delegated", "--tool-owner", "read_file=delegate", "--schema"
        )
        by_name = {t["name"]: t for t in payload["tools"]}
        self.assertEqual(by_name["read_file"]["owner"], "delegate")
        self.assertIn("parameters", by_name["read_file"])
        self.assertIn("properties", by_name["read_file"]["parameters"])
        self.assertIn("description", by_name["read_file"])

    def test_custom_tools_are_delegate_only(self):
        spec = self.root / "tools.json"
        spec.write_text(json.dumps([
            {"name": "ask_oracle", "description": "ask", "parameters": {"type": "object", "properties": {}}}
        ]), encoding="utf-8")
        proc, payload = self.caps("--custom-tools", str(spec))
        by_name = {t["name"]: t for t in payload["tools"]}
        self.assertEqual(by_name["ask_oracle"]["owner"], "delegate")
        self.assertTrue(by_name["ask_oracle"]["visible"])
        self.assertIn("without local executor", by_name["ask_oracle"]["reason"])

    def test_collaborators_add_delegate_task(self):
        spec = self.root / "collabs.json"
        spec.write_text(json.dumps({
            "helper": {"argv": ["python", "fake.py"], "description": "helper agent"}
        }), encoding="utf-8")
        proc, payload = self.caps("--collaborators", str(spec))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        by_name = {t["name"]: t for t in payload["tools"]}
        self.assertIn("delegate_task", by_name)
        self.assertEqual(by_name["delegate_task"]["owner"], "local")
        self.assertEqual(payload["collaborators"][0]["name"], "helper")
        self.assertEqual(payload["max_delegation_depth"], 2)

    def test_bad_owner_is_usage_error(self):
        proc, payload = self.caps("--tool-owner", "write_file=lol")
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(payload["error"]["code"], "usage_error")


if __name__ == "__main__":
    unittest.main()
