import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from gpt_agent.agent import Agent, AgentOptions
from gpt_agent.approval import ApprovalPolicy
from gpt_agent.cli import _repl_loop
from gpt_agent.client import OpenAIClient
from gpt_agent.process import resolve_shell
from gpt_agent.render import Renderer
from gpt_agent.tools import ToolContext, ToolRegistry
from gpt_agent.workspace import Workspace
from tests.mock_server import MockServer, Reply, text_completion, tool_completion

REPO_ROOT = Path(__file__).resolve().parent.parent


class CliTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.workspace = self.root / "ws"
        self.workspace.mkdir()
        self.home = self.root / "home"
        self.home.mkdir()
        self.server = MockServer().start()

    def tearDown(self):
        self.server.stop()
        self.tmp.cleanup()

    def run_cli(self, args, *, input_text=None, cwd=None, env_extra=None, timeout=60):
        env = dict(os.environ)
        for key in ("MODELFLARE_API_KEY", "MODELFLARE_BASE_URL", "MODELFLARE_MODEL"):
            env.pop(key, None)
        env.update(
            {
                "GPT_AGENT_HOME": str(self.home),
                "MODELFLARE_BASE_URL": self.server.url,
                "MODELFLARE_API_KEY": "test-key",
                "PYTHONIOENCODING": "utf-8",
                "PYTHONPATH": str(REPO_ROOT),
            }
        )
        if env_extra:
            env.update(env_extra)
        command = [
            sys.executable,
            "-m",
            "gpt_agent",
            "--cwd",
            str(cwd or self.workspace),
            "--color",
            "never",
            *args,
        ]
        kwargs = {"input": input_text} if input_text is not None else {"stdin": subprocess.DEVNULL}
        return subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
            cwd=str(self.root),
            **kwargs,
        )

    def write_file(self, name: str, content: str) -> Path:
        path = self.workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def sessions_dir(self) -> Path:
        return self.home / "sessions"


class OutputModeTests(CliTestBase):
    def test_print_mode_runs_tools_and_prints_only_final_answer(self):
        self.write_file("note.txt", "hello file\n")
        self.server.script(
            tool_completion([("c1", "read_file", '{"path":"note.txt"}')], content="Let me read it."),
            text_completion("The file says hello."),
        )
        proc = self.run_cli(["--print", "--yes", "read note.txt and summarize"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "The file says hello.\n")
        self.assertIn("read_file", proc.stderr)
        self.assertIn("→", proc.stderr)
        self.assertIn("✓", proc.stderr)
        self.assertNotIn("Let me read it.", proc.stdout)

    def test_default_text_mode_streams_and_logs_tools(self):
        self.server.script(
            tool_completion([("c1", "list_dir", "{}")], content="Thinking..."),
            text_completion("Final answer."),
        )
        proc = self.run_cli(["--yes", "list files"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Thinking...", proc.stdout)
        self.assertIn("Final answer.", proc.stdout)
        self.assertIn("list_dir", proc.stderr)

    def test_no_stream_text_mode_still_prints_answer(self):
        self.server.script(text_completion("plain answer"))
        proc = self.run_cli(["--no-stream", "--print", "say hi"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "plain answer\n")
        self.assertFalse(self.server.requests[0]["body"]["stream"])

    def test_json_mode_outputs_single_json_object(self):
        self.server.script(
            text_completion("json answer", usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3})
        )
        proc = self.run_cli(["--json", "--model", "mock-model", "say hi"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["answer"], "json answer")
        self.assertEqual(payload["steps"], 1)
        self.assertEqual(payload["tool_calls"], 0)
        self.assertEqual(payload["usage"]["total_tokens"], 3)
        self.assertEqual(payload["model"], "mock-model")
        self.assertEqual(payload["workspace"], str(self.workspace.resolve()))
        self.assertIsNone(payload["session"])
        self.assertEqual(payload["exit_code"], 0)

    def test_jsonl_mode_emits_event_stream(self):
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"j.txt","content":"x"}')]),
            text_completion("done"),
        )
        proc = self.run_cli(["--jsonl", "--yes", "write j.txt"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        types = [e["type"] for e in events]
        self.assertEqual(types[0], "run.started")
        self.assertEqual(types[-1], "run.completed")
        for required in ("model.request", "model.turn", "tool.call", "tool.approval", "tool.result"):
            self.assertIn(required, types)
        final = events[-1]
        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["answer"], "done")
        self.assertEqual(final["steps"], 2)
        self.assertEqual(final["tool_calls"], 1)
        tool_call = next(e for e in events if e["type"] == "tool.call")
        self.assertEqual(tool_call["name"], "write_file")
        self.assertEqual(tool_call["preview"]["kind"], "file_change")
        self.assertTrue((self.workspace / "j.txt").exists())


class InputTests(CliTestBase):
    def test_stdin_becomes_prompt(self):
        self.server.script(text_completion("got it"))
        proc = self.run_cli(["--print"], input_text="explain this please\n")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.server.requests[0]["body"]["messages"][-1]["content"], "explain this please")

    def test_positional_prompt_and_stdin_are_combined(self):
        self.server.script(text_completion("ok"))
        proc = self.run_cli(["--print", "prefix question"], input_text="piped detail\n")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        content = self.server.requests[0]["body"]["messages"][-1]["content"]
        self.assertIn("prefix question", content)
        self.assertIn("--- stdin ---", content)
        self.assertIn("piped detail", content)

    def test_file_attachment(self):
        path = self.write_file("data.txt", "attachment content\n")
        self.server.script(text_completion("ok"))
        proc = self.run_cli(["--print", "--file", str(path), "read the attachment"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        content = self.server.requests[0]["body"]["messages"][-1]["content"]
        self.assertIn("--- begin file:", content)
        self.assertIn("attachment content", content)

    def test_large_attachment_is_truncated(self):
        path = self.write_file("big.txt", "x" * 300_000)
        self.server.script(text_completion("ok"))
        proc = self.run_cli(["--print", "--file", str(path), "summarize"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        content = self.server.requests[0]["body"]["messages"][-1]["content"]
        self.assertIn("truncated to 262144 bytes", content)
        self.assertLess(len(content), 300_000)

    def test_oversized_system_file_is_usage_error(self):
        big = self.root / "bigsys.txt"
        big.write_bytes(b"x" * (1024 * 1024 + 1))
        proc = self.run_cli(["--print", "--system-file", str(big), "hi"])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("exceeds", proc.stderr)

    def test_system_file_replaces_and_append_system_file_adds(self):
        custom = self.root / "custom.txt"
        custom.write_text("ONLY THIS", encoding="utf-8")
        extra = self.root / "extra.txt"
        extra.write_text("EXTRA RULE", encoding="utf-8")

        self.server.script(text_completion("a"), text_completion("b"))
        self.run_cli(["--print", "--system-file", str(custom), "hi"])
        self.assertEqual(self.server.requests[0]["body"]["messages"][0]["content"], "ONLY THIS")

        self.run_cli(["--print", "--append-system-file", str(extra), "hi"])
        system = self.server.requests[1]["body"]["messages"][0]["content"]
        self.assertIn("gpt-agent", system)
        self.assertIn("EXTRA RULE", system)


class ApprovalAndToolsModeTests(CliTestBase):
    def test_readonly_mode_blocks_write_tool(self):
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"x.txt","content":"x"}')]),
            text_completion("ok"),
        )
        proc = self.run_cli(["--tools", "readonly", "--yes", "--json", "write"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse((self.workspace / "x.txt").exists())
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["tool_errors"][0]["code"], "tool_not_allowed")
        second = self.server.requests[1]["body"]["messages"][-1]
        self.assertEqual(second["role"], "tool")
        self.assertEqual(json.loads(second["content"])["error"]["code"], "tool_not_allowed")

    def test_approval_deny_blocks_file_write(self):
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"denied.txt","content":"x"}')]),
            text_completion("denied, giving up"),
        )
        proc = self.run_cli(["--approval", "deny", "--json", "write a file"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse((self.workspace / "denied.txt").exists())
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["tool_denials"][0]["code"], "approval_denied")

    def test_yes_allows_shell_and_edit(self):
        self.write_file("a.txt", "hello world\n")
        self.server.script(
            tool_completion([("c1", "edit_file", '{"path":"a.txt","old_text":"world","new_text":"agent"}')]),
            tool_completion([("c2", "run_shell", '{"command":"echo shell-ran"}')]),
            text_completion("both done"),
        )
        proc = self.run_cli(["--yes", "--print", "edit and run"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual((self.workspace / "a.txt").read_text(encoding="utf-8"), "hello agent\n")
        tools = [m for m in self.server.requests[2]["body"]["messages"] if m["role"] == "tool"]
        shell_payload = json.loads(tools[1]["content"])
        self.assertIn("shell-ran", shell_payload["stdout"])


class ExitCodeTests(CliTestBase):
    def test_usage_errors_exit_2(self):
        proc = self.run_cli(["--json", "--jsonl", "hi"])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("mutually exclusive", proc.stderr)

        proc = self.run_cli(["--print", "--json", "hi"])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--print cannot be combined", proc.stderr)

        proc = self.run_cli(["--print"])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("no prompt given", proc.stderr)

        proc = self.run_cli(["--max-steps", "0", "hi"])
        self.assertEqual(proc.returncode, 2)

        proc = self.run_cli(["--print", "hi"], env_extra={"MODELFLARE_BASE_URL": "http://example.com/v1"})
        self.assertEqual(proc.returncode, 2)
        self.assertIn("plain HTTP", proc.stderr)

    def test_auth_error_exit_3(self):
        self.server.script(Reply.json(401, {"error": {"message": "bad key"}}))
        proc = self.run_cli(["--print", "hi"])
        self.assertEqual(proc.returncode, 3)
        self.assertIn("auth_error", proc.stderr)
        self.assertIn("bad key", proc.stderr)
        self.assertEqual(proc.stdout, "")

    def test_protocol_error_exit_4(self):
        self.server.script(Reply.json(200, {"choices": []}))
        proc = self.run_cli(["--print", "hi"])
        self.assertEqual(proc.returncode, 4)
        self.assertIn("protocol_error", proc.stderr)

    def test_incomplete_length_exit_6(self):
        self.server.script(text_completion("partial answer", finish_reason="length"))
        proc = self.run_cli(["--print", "write something long"])
        self.assertEqual(proc.returncode, 6)
        self.assertEqual(proc.stdout, "partial answer\n")
        self.assertIn("incomplete (length)", proc.stderr)

    def test_max_steps_exit_6(self):
        self.server.script(tool_completion([("c1", "list_dir", "{}")]))
        proc = self.run_cli(["--print", "--max-steps", "1", "loop"])
        self.assertEqual(proc.returncode, 6)
        self.assertIn("incomplete (max_steps)", proc.stderr)

    def test_json_mode_reports_error_object(self):
        self.server.script(Reply.json(401, {"error": {"message": "bad key"}}))
        proc = self.run_cli(["--json", "hi"])
        self.assertEqual(proc.returncode, 3)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["status"], "error")
        self.assertEqual(payload["error"]["code"], "auth_error")
        self.assertEqual(payload["exit_code"], 3)


class SessionCliTests(CliTestBase):
    def test_session_save_and_continue(self):
        self.server.script(text_completion("first answer"), text_completion("second answer"))
        proc = self.run_cli(["--session", "demo", "--print", "first task"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "first answer\n")
        session_path = self.sessions_dir() / "demo.json"
        self.assertTrue(session_path.is_file())
        state = json.loads(session_path.read_text(encoding="utf-8"))
        self.assertEqual(state["session_id"], "demo")
        self.assertEqual(state["workspace"], str(self.workspace.resolve()))
        self.assertEqual([m["role"] for m in state["messages"]], ["user", "assistant"])
        self.assertEqual(state["messages"][0]["content"], "first task")
        self.assertNotIn("test-key", session_path.read_text(encoding="utf-8"))

        proc = self.run_cli(["--continue", "--print", "second task"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "second answer\n")
        second_request = self.server.requests[1]["body"]["messages"]
        self.assertEqual(
            [(m["role"], m.get("content")) for m in second_request],
            [
                ("system", second_request[0]["content"]),
                ("user", "first task"),
                ("assistant", "first answer"),
                ("user", "second task"),
            ],
        )
        state = json.loads(session_path.read_text(encoding="utf-8"))
        self.assertEqual([m["role"] for m in state["messages"]], ["user", "assistant", "user", "assistant"])

    def test_continue_without_session_is_usage_error(self):
        proc = self.run_cli(["--continue", "--print", "hi"])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("no previous session", proc.stderr)

    def test_session_workspace_mismatch_is_refused(self):
        self.server.script(text_completion("first answer"))
        self.run_cli(["--session", "demo", "--print", "first task"])
        other = self.root / "ws2"
        other.mkdir()
        proc = self.run_cli(["--session", "demo", "--print", "hi"], cwd=other)
        self.assertEqual(proc.returncode, 5)
        self.assertIn("belongs to workspace", proc.stderr)
        self.assertEqual(len(self.server.requests), 1)

    def test_invalid_session_name_is_usage_error(self):
        proc = self.run_cli(["--session", "../evil", "--print", "hi"])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("session name", proc.stderr)

    def test_crash_recovery_via_cli(self):
        sessions = self.sessions_dir()
        sessions.mkdir(parents=True, exist_ok=True)
        crash_state = {
            "schema_version": 1,
            "session_id": "crash",
            "workspace": str(self.workspace.resolve()),
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "model": "gpt-5.6-sol",
            "messages": [
                {"role": "user", "content": "write out.txt"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "write_file", "arguments": '{"path":"out.txt","content":"x"}'},
                        }
                    ],
                },
            ],
        }
        (sessions / "crash.json").write_text(json.dumps(crash_state), encoding="utf-8")
        self.server.script(text_completion("recovered"))
        proc = self.run_cli(["--continue", "--print", "--yes", "continue"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("recovered interrupted session", proc.stderr)
        sent = self.server.requests[0]["body"]["messages"]
        tool_messages = [m for m in sent if m["role"] == "tool"]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0]["tool_call_id"], "c1")
        payload = json.loads(tool_messages[0]["content"])
        self.assertEqual(payload["error"]["code"], "state_unknown")
        # The interrupted write_file was NOT re-executed.
        self.assertFalse((self.workspace / "out.txt").exists())
        repaired = json.loads((sessions / "crash.json").read_text(encoding="utf-8"))
        self.assertTrue(any("state_unknown" in str(m.get("content")) for m in repaired["messages"]))
        # Reloading is stable: no repeat recovery notice.
        self.server.script(text_completion("ok"))
        proc2 = self.run_cli(["--continue", "--print", "again"])
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        self.assertNotIn("recovered interrupted session", proc2.stderr)

    def test_session_persists_tool_exchange_and_resume_is_valid(self):
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"out.txt","content":"data"}')]),
            text_completion("wrote it"),
            text_completion("done again"),
        )
        proc = self.run_cli(["--session", "s", "--print", "--yes", "write out.txt"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual((self.workspace / "out.txt").read_text(encoding="utf-8"), "data")

        proc2 = self.run_cli(["--continue", "--print", "read it back"])
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        sent = self.server.requests[2]["body"]["messages"]
        self.assertEqual(
            [m["role"] for m in sent],
            ["system", "user", "assistant", "tool", "assistant", "user"],
        )
        self.assertEqual(sent[2]["tool_calls"][0]["id"], "c1")
        self.assertEqual(sent[3]["tool_call_id"], "c1")
        state = json.loads((self.sessions_dir() / "s.json").read_text(encoding="utf-8"))
        self.assertEqual(len(state["messages"]), 6)


class ReplTests(CliTestBase):
    def test_repl_loop_handles_commands_and_tasks(self):
        self.server.script(text_completion("repl answer"))
        ws = Workspace(self.workspace)
        shell = resolve_shell("auto")
        ctx = ToolContext(workspace=ws, shell=shell, max_output=65536, shell_timeout=5)
        registry = ToolRegistry(ctx)
        client = OpenAIClient(self.server.url, "k", "mock-model", request_timeout=10, max_retries=0)
        out = io.StringIO()
        err = io.StringIO()
        renderer = Renderer("text", out=out, err=err, color="never")
        agent = Agent(
            client,
            registry,
            ApprovalPolicy("allow"),
            system_prompt="SYS",
            options=AgentOptions(stream=False),
            emit=renderer.emit,
        )
        cfg = SimpleNamespace(color="never", approval="allow", tools="all", stream=False, model="mock-model")
        stdin = io.StringIO("/help\n/model other-model\n/effort low\nhello there\n/clear\n/exit\n")
        code = _repl_loop(agent, renderer, cfg, ws, None, stdin=stdin, err=err)
        self.assertEqual(code, 0)
        self.assertIn("repl answer", out.getvalue())
        err_text = err.getvalue()
        self.assertIn("Commands:", err_text)
        self.assertIn("model set to other-model", err_text)
        self.assertIn("effort set to low", err_text)
        self.assertIn("History cleared.", err_text)
        self.assertIn("gpt-agent>", err_text)
        self.assertEqual(agent.messages, [])
        self.assertEqual(len(self.server.requests), 1)
        body = self.server.requests[0]["body"]
        self.assertEqual(body["model"], "other-model")
        self.assertEqual(body["reasoning_effort"], "low")


class TtyDetectionTests(unittest.TestCase):
    def test_devnull_is_not_treated_as_tty(self):
        code = "import sys; from gpt_agent.render import stream_is_tty; print(stream_is_tty(sys.stdin))"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            timeout=30,
            env=env,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "False")


class LauncherTests(unittest.TestCase):
    def test_bash_launcher(self):
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        proc = subprocess.run(
            [bash, str(REPO_ROOT / "gpt-agent"), "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            timeout=30,
            cwd=str(REPO_ROOT),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("gpt-agent 0.1.0", proc.stdout)

    def test_bash_launcher_runs_full_task_against_mock(self):
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        with tempfile.TemporaryDirectory() as tmp, MockServer() as server:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            home = root / "home"
            home.mkdir()
            server.script(text_completion("launcher ok"))
            env = dict(os.environ)
            env.update(
                {
                    "GPT_AGENT_HOME": str(home),
                    "MODELFLARE_BASE_URL": server.url,
                    "MODELFLARE_API_KEY": "test-key",
                    "PYTHONIOENCODING": "utf-8",
                }
            )
            proc = subprocess.run(
                [bash, str(REPO_ROOT / "gpt-agent"), "--cwd", str(ws), "--color", "never", "--print", "hi"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                timeout=60,
                cwd=str(root),
                env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout, "launcher ok\n")
            self.assertEqual(server.requests[0]["body"]["messages"][-1]["content"], "hi")

    @unittest.skipUnless(os.name == "nt", "Windows launcher")
    def test_cmd_launcher(self):
        proc = subprocess.run(
            ["cmd", "/c", str(REPO_ROOT / "gpt-agent.cmd"), "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            cwd=str(REPO_ROOT),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("gpt-agent 0.1.0", proc.stdout)

    @unittest.skipUnless(os.name == "nt", "Windows launcher")
    def test_cmd_launcher_runs_full_task_against_mock(self):
        with tempfile.TemporaryDirectory() as tmp, MockServer() as server:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            home = root / "home"
            home.mkdir()
            server.script(text_completion("cmd launcher ok"))
            env = dict(os.environ)
            env.update(
                {
                    "GPT_AGENT_HOME": str(home),
                    "MODELFLARE_BASE_URL": server.url,
                    "MODELFLARE_API_KEY": "test-key",
                    "PYTHONIOENCODING": "utf-8",
                }
            )
            proc = subprocess.run(
                ["cmd", "/c", str(REPO_ROOT / "gpt-agent.cmd"), "--cwd", str(ws), "--color", "never", "--print", "hi"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                cwd=str(root),
                env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), "cmd launcher ok")
            self.assertEqual(len(server.requests), 1)

    def test_python_module_version(self):
        proc = subprocess.run(
            [sys.executable, "-m", "gpt_agent", "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            timeout=30,
            cwd=str(REPO_ROOT),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("gpt-agent 0.1.0", proc.stdout)


class DelegatedCliTests(CliTestBase):
    def _env(self):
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

    def test_delegated_mode_emits_run_delegated_and_exits_7(self):
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"out.txt","content":"data"}')])
        )
        proc = self.run_cli(["--tools", "delegated", "--jsonl", "--session", "s", "write out.txt"])
        self.assertEqual(proc.returncode, 7, proc.stderr)
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        delegated = next(e for e in events if e["type"] == "run.delegated")
        self.assertEqual(delegated["protocol"], 1)
        pending = delegated["pending_tool_calls"]
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["id"], "c1")
        self.assertEqual(pending[0]["owner"], "delegate")
        self.assertEqual(pending[0]["preview"]["kind"], "file_change")
        self.assertFalse((self.workspace / "out.txt").exists())
        state = json.loads((self.sessions_dir() / "s.json").read_text(encoding="utf-8"))
        self.assertEqual(state["pending_tool_calls"], ["c1"])
        self.assertEqual([m["role"] for m in state["messages"]], ["user", "assistant"])

    def test_drive_mode_round_trip(self):
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"out.txt","content":"data"}')]),
            text_completion("script done"),
        )
        proc = subprocess.Popen(
            [sys.executable, "-m", "gpt_agent", "--cwd", str(self.workspace), "--color", "never",
             "--tools", "delegated", "--session", "d", "--drive", "write out.txt"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", env=self._env(),
        )
        seen = []
        final = None
        while True:
            line = proc.stdout.readline()
            if not line:
                self.fail(f"unexpected EOF; stderr={proc.stderr.read()}")
            event = json.loads(line)
            seen.append(event["type"])
            if event["type"] == "run.delegated":
                proc.stdin.write(json.dumps({"type": "tool_results", "results": {"c1": {"ok": True}}}) + "\n")
                proc.stdin.flush()
            if event["type"] == "run.completed":
                final = event
                break
        proc.stdin.close()
        rc = proc.wait(timeout=10)
        self.assertEqual(rc, 0, proc.stderr.read())
        self.assertEqual(final["answer"], "script done")
        self.assertIn("tool.delegate", seen)
        self.assertIn("run.delegated", seen)
        self.assertFalse((self.workspace / "out.txt").exists())
        sent = self.server.requests[1]["body"]["messages"]
        self.assertEqual(sent[-1]["role"], "tool")
        self.assertEqual(json.loads(sent[-1]["content"]), {"ok": True})

    def test_drive_eof_with_pending_records_state_unknown(self):
        sessions = self.sessions_dir()
        sessions.mkdir(parents=True, exist_ok=True)
        state = {
            "schema_version": 1, "session_id": "crash", "workspace": str(self.workspace.resolve()),
            "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z",
            "model": "m", "pending_tool_calls": ["c1"],
            "messages": [
                {"role": "user", "content": "write"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c1", "type": "function",
                     "function": {"name": "write_file", "arguments": '{"path":"x","content":"y"}'}}
                ]},
            ],
        }
        (sessions / "crash.json").write_text(json.dumps(state), encoding="utf-8")
        self.server.script(text_completion("recovered"))
        proc = subprocess.run(
            [sys.executable, "-m", "gpt_agent", "--cwd", str(self.workspace), "--color", "never",
             "--tools", "delegated", "--session", "crash", "--continue", "--drive"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", timeout=30, env=self._env(),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual(events[0]["type"], "run.delegated")
        self.assertEqual(events[0]["pending_tool_calls"][0]["id"], "c1")
        self.assertFalse((self.workspace / "x").exists())
        sent = self.server.requests[0]["body"]["messages"]
        tool_msg = next(m for m in sent if m.get("role") == "tool")
        self.assertEqual(tool_msg["tool_call_id"], "c1")
        self.assertEqual(json.loads(tool_msg["content"])["error"]["code"], "state_unknown")
        repaired = json.loads((sessions / "crash.json").read_text(encoding="utf-8"))
        self.assertEqual(repaired["pending_tool_calls"], [])

    def test_tool_results_file_resumes_in_new_process(self):
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"out.txt","content":"data"}')])
        )
        proc = self.run_cli(["--tools", "delegated", "--jsonl", "--session", "s", "write out.txt"])
        self.assertEqual(proc.returncode, 7, proc.stderr)

        self.server.script(text_completion("all good after result"))
        results_path = self.root / "results.json"
        results_path.write_text(json.dumps({"c1": {"ok": True}}), encoding="utf-8")
        proc2 = self.run_cli(
            ["--tools", "delegated", "--jsonl", "--session", "s", "--continue",
             "--drive", "--tool-results", str(results_path)],
            input_text="",
        )
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        events = [json.loads(line) for line in proc2.stdout.splitlines() if line.strip()]
        self.assertEqual(events[-1]["type"], "run.completed")
        self.assertEqual(events[-1]["answer"], "all good after result")
        state = json.loads((self.sessions_dir() / "s.json").read_text(encoding="utf-8"))
        self.assertEqual(state["pending_tool_calls"], [])
        self.assertEqual([m["role"] for m in state["messages"]], ["user", "assistant", "tool", "assistant"])

    def test_tool_owner_override(self):
        self.server.script(
            tool_completion([("c1", "read_file", '{"path":"a.txt"}')]),
        )
        self.write_file("a.txt", "hello\n")
        proc = self.run_cli(
            ["--tools", "delegated", "--tool-owner", "read_file=delegate", "--jsonl", "read"]
        )
        self.assertEqual(proc.returncode, 7, proc.stderr)
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        delegated = next(e for e in events if e["type"] == "run.delegated")
        self.assertEqual(delegated["pending_tool_calls"][0]["name"], "read_file")
        self.assertIn("config override", delegated["pending_tool_calls"][0]["reason"])

    def test_drive_conflicts_with_print(self):
        proc = self.run_cli(["--drive", "--print", "hi"])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("jsonl event protocol", proc.stderr)

    def test_tool_results_requires_drive(self):
        path = self.root / "r.json"
        path.write_text("{}", encoding="utf-8")
        proc = self.run_cli(["--tool-results", str(path), "hi"])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--tool-results requires --drive", proc.stderr)


class ReplDelegationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.ws_root = root / "ws"
        self.ws_root.mkdir()
        self.server = MockServer().start()

    def tearDown(self):
        self.server.stop()
        self.tmp.cleanup()

    def test_repl_suspends_and_accepts_delegate_results(self):
        from gpt_agent.process import resolve_shell
        from gpt_agent.toolpolicy import ToolPolicy
        from gpt_agent.tools import ToolContext, ToolRegistry
        from gpt_agent.workspace import Workspace
        self.server.script(
            tool_completion([("c1", "write_file", '{"path":"out.txt","content":"x"}')]),
            text_completion("handled in repl"),
        )
        ws = Workspace(self.ws_root)
        ctx = ToolContext(workspace=ws, shell=resolve_shell("auto"), max_output=65536, shell_timeout=5)
        registry = ToolRegistry(ctx, tools_mode="delegated", policy=ToolPolicy("delegated"))
        client = OpenAIClient(self.server.url, "k", "mock-model", request_timeout=10, max_retries=0)
        out, err = io.StringIO(), io.StringIO()
        renderer = Renderer("text", out=out, err=err, color="never")
        agent = Agent(
            client, registry, ApprovalPolicy("allow"),
            system_prompt="SYS",
            options=AgentOptions(stream=False),
            emit=renderer.emit,
        )
        cfg = SimpleNamespace(color="never", approval="allow", tools="delegated", stream=False, model="mock-model")
        stdin = io.StringIO('write out.txt\nnot json\n{"c1": {"ok": true}}\n/exit\n')
        code = _repl_loop(agent, renderer, cfg, ws, None, stdin=stdin, err=err)
        self.assertEqual(code, 0)
        err_text = err.getvalue()
        self.assertIn("delegated write_file", err_text)
        self.assertIn("expected a JSON object", err_text)
        self.assertIn("handled in repl", out.getvalue())
        self.assertFalse((self.ws_root / "out.txt").exists())
        tool_msg = next(m for m in agent.messages if m.get("role") == "tool")
        self.assertEqual(json.loads(tool_msg["content"]), {"ok": True})



class CustomToolsCliTests(CliTestBase):
    def test_custom_tools_file_delegates_unknown_tool(self):
        spec = [
            {
                "name": "ask_oracle",
                "description": "Ask the oracle.",
                "parameters": {
                    "type": "object",
                    "properties": {"question": {"type": "string"}},
                    "required": ["question"],
                },
            }
        ]
        path = self.root / "tools.json"
        path.write_text(json.dumps(spec), encoding="utf-8")
        self.server.script(tool_completion([("c1", "ask_oracle", '{"question":"hi"}')]))
        proc = self.run_cli(
            ["--tools", "delegated", "--custom-tools", str(path), "--jsonl", "ask"]
        )
        self.assertEqual(proc.returncode, 7, proc.stderr)
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        delegated = next(e for e in events if e["type"] == "run.delegated")
        self.assertEqual(delegated["pending_tool_calls"][0]["name"], "ask_oracle")
        schemas = self.server.requests[0]["body"]["tools"]
        self.assertIn("ask_oracle", [s["function"]["name"] for s in schemas])

    def test_bad_custom_tools_file_is_usage_error(self):
        path = self.root / "bad.json"
        path.write_text("{}", encoding="utf-8")
        proc = self.run_cli(["--custom-tools", str(path), "hi"])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("list of tool definitions", proc.stderr)


if __name__ == "__main__":
    unittest.main()
