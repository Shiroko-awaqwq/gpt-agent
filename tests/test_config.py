import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gpt_agent.cli import _build_parser
from gpt_agent.config import DEFAULT_BASE_URL, DEFAULT_MODEL, resolve_config
from gpt_agent.models import UsageError


class ConfigTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.home = base / "home"
        self.home.mkdir()
        self.workspace = base / "ws"
        self.workspace.mkdir()
        patcher = mock.patch.dict(os.environ, {"GPT_AGENT_HOME": str(self.home)})
        patcher.start()
        self.addCleanup(patcher.stop)
        for key in ("MODELFLARE_API_KEY", "MODELFLARE_BASE_URL", "MODELFLARE_MODEL"):
            os.environ.pop(key, None)

    def tearDown(self):
        self.tmp.cleanup()

    def resolve(self, *argv):
        parser = _build_parser()
        ns = parser.parse_args(["--cwd", str(self.workspace), *argv])
        if "MODELFLARE_API_KEY" not in os.environ:
            with mock.patch.dict(os.environ, {"MODELFLARE_API_KEY": "test-key"}):
                return resolve_config(ns)
        return resolve_config(ns)

    def write_config(self, text: str) -> Path:
        path = self.home / "config.toml"
        path.write_text(text, encoding="utf-8")
        return path


class DefaultsAndCliTests(ConfigTestBase):
    def test_defaults(self):
        with mock.patch.dict(os.environ, {"MODELFLARE_API_KEY": "env-key"}):
            cfg = self.resolve()
        self.assertEqual(cfg.model, DEFAULT_MODEL)
        self.assertEqual(cfg.base_url, DEFAULT_BASE_URL)
        self.assertEqual(cfg.api_key, "env-key")
        self.assertEqual(cfg.reasoning_effort, "medium")
        self.assertEqual(cfg.max_tokens, 16000)
        self.assertEqual(cfg.approval, "ask")
        self.assertEqual(cfg.shell, "auto")
        self.assertEqual(cfg.tools, "all")
        self.assertEqual(cfg.color, "auto")
        self.assertTrue(cfg.stream)
        self.assertFalse(cfg.print_mode)
        self.assertFalse(cfg.json_mode)
        self.assertFalse(cfg.jsonl_mode)
        self.assertEqual(cfg.cwd, self.workspace.resolve())

    def test_missing_api_key_is_usage_error(self):
        with mock.patch.dict(os.environ, {"MODELFLARE_API_KEY": ""}):
            with self.assertRaises(UsageError) as ctx:
                self.resolve()
        self.assertIn("MODELFLARE_API_KEY", ctx.exception.message)

    def test_cli_overrides(self):
        cfg = self.resolve(
            "--model", "m2", "--base-url", "https://example.test/v1",
            "--effort", "low", "--max-tokens", "500", "--request-timeout", "30",
            "--shell-timeout", "15", "--max-steps", "5", "--max-tool-calls", "7",
            "--max-tool-output", "2048", "--max-context-chars", "1000",
            "--approval", "deny", "--shell", "bash", "--tools", "readonly",
            "--color", "never", "--no-stream", "--session", "s1", "--file", "a.txt",
            "--allow-outside-workspace", "--allow-insecure-http",
        )
        self.assertEqual(cfg.model, "m2")
        self.assertEqual(cfg.base_url, "https://example.test/v1")
        self.assertEqual(cfg.reasoning_effort, "low")
        self.assertEqual(cfg.max_tokens, 500)
        self.assertEqual(cfg.request_timeout, 30.0)
        self.assertEqual(cfg.shell_timeout, 15.0)
        self.assertEqual(cfg.max_steps, 5)
        self.assertEqual(cfg.max_tool_calls, 7)
        self.assertEqual(cfg.max_tool_output, 2048)
        self.assertEqual(cfg.max_context_chars, 1000)
        self.assertEqual(cfg.approval, "deny")
        self.assertEqual(cfg.shell, "bash")
        self.assertEqual(cfg.tools, "readonly")
        self.assertEqual(cfg.color, "never")
        self.assertFalse(cfg.stream)
        self.assertEqual(cfg.session, "s1")
        self.assertEqual(cfg.files, ["a.txt"])
        self.assertTrue(cfg.allow_outside)
        self.assertTrue(cfg.allow_insecure_http)

    def test_effort_none_omits_parameter(self):
        cfg = self.resolve("--effort", "none")
        self.assertIsNone(cfg.reasoning_effort)

    def test_yes_is_approval_allow_and_conflicts_with_deny(self):
        self.assertEqual(self.resolve("--yes").approval, "allow")
        with self.assertRaises(UsageError):
            self.resolve("--yes", "--approval", "deny")

    def test_base_url_validation(self):
        self.assertEqual(self.resolve("--base-url", "http://127.0.0.1:8080/v1").base_url, "http://127.0.0.1:8080/v1")
        self.assertEqual(self.resolve("--base-url", "http://localhost:8080/v1/").base_url, "http://localhost:8080/v1")
        with self.assertRaises(UsageError):
            self.resolve("--base-url", "http://example.com/v1")
        self.assertEqual(
            self.resolve("--base-url", "http://example.com/v1", "--allow-insecure-http").base_url,
            "http://example.com/v1",
        )
        with self.assertRaises(UsageError):
            self.resolve("--base-url", "ftp://example.com/v1")

    def test_missing_cwd_is_usage_error(self):
        parser = _build_parser()
        ns = parser.parse_args(["--cwd", str(self.workspace / "missing")])
        with mock.patch.dict(os.environ, {"MODELFLARE_API_KEY": "test-key"}):
            with self.assertRaises(UsageError) as ctx:
                resolve_config(ns)
        self.assertIn("workspace directory does not exist", ctx.exception.message)


class ConfigFileTests(ConfigTestBase):
    def test_config_file_values_and_precedence(self):
        self.write_config(
            'model = "from-config"\n'
            'reasoning_effort = "high"\n'
            'max_tokens = 2222\n'
            'approval = "deny"\n'
            'api_key = "config-key"\n'
        )
        # An empty env value counts as unset, so the config-file key is used.
        with mock.patch.dict(os.environ, {"MODELFLARE_API_KEY": ""}):
            cfg = self.resolve()
        self.assertEqual(cfg.model, "from-config")
        self.assertEqual(cfg.reasoning_effort, "high")
        self.assertEqual(cfg.max_tokens, 2222)
        self.assertEqual(cfg.approval, "deny")
        self.assertEqual(cfg.api_key, "config-key")

        with mock.patch.dict(os.environ, {"MODELFLARE_MODEL": "from-env", "MODELFLARE_API_KEY": "env-key"}):
            cfg = self.resolve("--model", "from-cli")
        self.assertEqual(cfg.model, "from-cli")
        self.assertEqual(cfg.api_key, "env-key")

        with mock.patch.dict(os.environ, {"MODELFLARE_MODEL": "from-env"}):
            cfg = self.resolve()
        self.assertEqual(cfg.model, "from-env")

    def test_profiles(self):
        self.write_config(
            'model = "base-model"\n'
            "[profiles.fast]\n"
            'model = "fast-model"\n'
            'reasoning_effort = "low"\n'
        )
        cfg = self.resolve("--profile", "fast")
        self.assertEqual(cfg.model, "fast-model")
        self.assertEqual(cfg.reasoning_effort, "low")
        self.assertEqual(cfg.profile, "fast")
        with self.assertRaises(UsageError):
            self.resolve("--profile", "missing")

    def test_unknown_keys_and_bad_types(self):
        self.write_config('modle = "typo"\n')
        with self.assertRaises(UsageError) as ctx:
            self.resolve()
        self.assertIn("unknown key", ctx.exception.message)

        self.write_config('max_steps = "lots"\n')
        with self.assertRaises(UsageError):
            self.resolve()

        self.write_config('base_url = "http://insecure.example.com/v1"\n')
        with self.assertRaises(UsageError):
            self.resolve()

        self.write_config("not = [valid toml\n")
        with self.assertRaises(UsageError):
            self.resolve()

    def test_explicit_config_path(self):
        other = self.tmp.name + "/other.toml"
        Path(other).write_text('model = "explicit-model"\n', encoding="utf-8")
        cfg = self.resolve("--config", other)
        self.assertEqual(cfg.model, "explicit-model")

    def test_delegated_mode_and_tool_owners(self):
        self.write_config(
            'tools = "delegated"\n'
            "[tool_owners]\n"
            'read_file = "delegate"\n'
            'run_shell = "delegate"\n'
            "[profiles.locked]\n"
            'tools = "none"\n'
            "[profiles.locked.tool_owners]\n"
            'list_dir = "local"\n'
        )
        cfg = self.resolve()
        self.assertEqual(cfg.tools, "delegated")
        self.assertEqual(cfg.tool_owners, {"read_file": "delegate", "run_shell": "delegate"})
        # profile overlays both tools and owners
        cfg = self.resolve("--profile", "locked")
        self.assertEqual(cfg.tools, "none")
        self.assertEqual(cfg.tool_owners["list_dir"], "local")

        cfg = self.resolve("--tool-owner", "write_file=delegate", "--tools", "all")
        self.assertEqual(cfg.tools, "all")
        self.assertEqual(cfg.tool_owners["write_file"], "delegate")

        with self.assertRaises(UsageError) as ctx:
            self.resolve("--tool-owner", "write_file=lol")
        self.assertIn("owner", ctx.exception.message)
        with self.assertRaises(UsageError):
            self.resolve("--tool-owner", "write_file")

        self.write_config('[tool_owners]\nwrite_file = "lol"\n')
        with self.assertRaises(UsageError):
            self.resolve()

    def test_collaborators_from_config_and_file(self):
        self.write_config(
            '[collaborators.fake]\n'
            'argv = ["python", "fake.py"]\n'
            'description = "fake agent"\n'
            'timeout = 30\n'
        )
        cfg = self.resolve()
        self.assertEqual(list(cfg.collaborators), ["fake"])
        self.assertEqual(cfg.collaborators["fake"].argv, ["python", "fake.py"])
        self.assertEqual(cfg.collaborators["fake"].timeout, 30.0)
        self.assertEqual(cfg.collaborators["fake"].description, "fake agent")
        self.assertEqual(cfg.max_delegation_depth, 2)
        self.assertEqual(cfg.delegation_depth, 0)

        other = Path(self.tmp.name) / "collabs.json"
        other.parent.mkdir(parents=True, exist_ok=True)
        other.write_text('{"second": {"argv": ["python", "other.py"]}}', encoding="utf-8")
        cfg = self.resolve("--collaborators", str(other), "--max-delegation-depth", "5")
        self.assertEqual(sorted(cfg.collaborators), ["fake", "second"])
        self.assertEqual(cfg.max_delegation_depth, 5)

        cfg = self.resolve("--max-delegation-depth", "0")
        self.assertEqual(cfg.max_delegation_depth, 0)

    def test_collaborators_in_profile_and_bad_shapes(self):
        self.write_config(
            '[profiles.p]\n'
            '[profiles.p.collaborators.slow]\n'
            'argv = ["python", "slow.py"]\n'
            'timeout = 10\n'
        )
        cfg = self.resolve("--profile", "p")
        self.assertIn("slow", cfg.collaborators)

        self.write_config('[collaborators.bad]\nargv = []\n')
        with self.assertRaises(UsageError):
            self.resolve()

        self.write_config('[collaborators.bad]\n')
        with self.assertRaises(UsageError):
            self.resolve()

    def test_delegation_depth_env(self):
        from gpt_agent.collab import DEPTH_ENV

        with mock.patch.dict(os.environ, {DEPTH_ENV: "2"}):
            cfg = self.resolve()
        self.assertEqual(cfg.delegation_depth, 2)

    def test_drive_flag(self):
        cfg = self.resolve("--drive")
        self.assertTrue(cfg.drive)
        self.assertFalse(self.resolve().drive)


if __name__ == "__main__":
    unittest.main()
