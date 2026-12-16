import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

from gpt_agent.approval import ApprovalPolicy
from gpt_agent.models import ToolCall
from gpt_agent.process import resolve_shell
from gpt_agent.tools import ToolContext, ToolRegistry
from gpt_agent.workspace import Workspace


def py_cmd(shell_kind: str, code: str) -> str:
    exe = sys.executable.replace("\\", "/")
    prefix = "& " if shell_kind == "powershell" else ""
    return f'{prefix}"{exe}" -c "{code}"'


class ToolTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ws = Workspace(self.root)
        self.shell = resolve_shell("auto")
        self.ctx = ToolContext(workspace=self.ws, shell=self.shell, max_output=65536, shell_timeout=20)
        self.registry = ToolRegistry(self.ctx, tools_mode="all")
        self.events = []
        self.approval = ApprovalPolicy("allow")

    def tearDown(self):
        self.tmp.cleanup()

    def call(self, name, arguments="{}", *, call_id="c1", registry=None, approval=None):
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        call = ToolCall(id=call_id, name=name, arguments=arguments)
        return (registry or self.registry).execute(call, approval or self.approval, self.events.append)

    @staticmethod
    def payload(result):
        return json.loads(result.content)


class RegistrySchemaTests(ToolTestBase):
    def test_all_tools_have_schemas(self):
        schemas = self.registry.schemas()
        names = [s["function"]["name"] for s in schemas]
        self.assertEqual(names, ["list_dir", "read_file", "write_file", "edit_file", "search_text", "run_shell"])
        for schema in schemas:
            self.assertEqual(schema["type"], "function")
            self.assertEqual(schema["function"]["parameters"]["type"], "object")
            self.assertIn("description", schema["function"])

    def test_readonly_and_none_modes(self):
        readonly = ToolRegistry(self.ctx, tools_mode="readonly")
        self.assertEqual(sorted(readonly.specs), ["list_dir", "read_file", "search_text"])
        none = ToolRegistry(self.ctx, tools_mode="none")
        self.assertEqual(none.schemas(), [])

    def test_disabled_tool_is_rejected(self):
        readonly = ToolRegistry(self.ctx, tools_mode="readonly")
        result = self.call("write_file", {"path": "x.txt", "content": "x"}, registry=readonly)
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "tool_not_allowed")


class ArgumentValidationTests(ToolTestBase):
    def test_unknown_tool(self):
        result = self.call("delete_everything")
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "unknown_tool")
        self.assertIn("unknown tool", result.error_message)
        self.assertEqual([e["type"] for e in self.events], ["tool.call", "tool.result"])
        self.assertFalse(self.events[-1]["ok"])

    def test_invalid_json(self):
        result = self.call("read_file", "{not json")
        self.assertEqual(result.error_code, "invalid_json")
        self.assertIn("not valid JSON", result.error_message)

    def test_non_object_arguments(self):
        result = self.call("read_file", "[1, 2]")
        self.assertEqual(result.error_code, "invalid_arguments")

    def test_missing_required_field(self):
        result = self.call("read_file", {})
        self.assertEqual(result.error_code, "invalid_arguments")
        self.assertIn("path", result.error_message)
        self.assertIn("required", result.error_message)

    def test_wrong_type_and_bool_as_int(self):
        result = self.call("read_file", {"path": 123})
        self.assertEqual(result.error_code, "invalid_arguments")
        self.assertIn("path: must be a string", result.error_message)
        result = self.call("read_file", {"path": "a.txt", "start_line": True})
        self.assertEqual(result.error_code, "invalid_arguments")
        self.assertIn("start_line: must be an integer", result.error_message)

    def test_bounds_and_unknown_field(self):
        result = self.call("search_text", {"pattern": "x", "max_results": 0})
        self.assertIn("max_results: must be >= 1", result.error_message)
        result = self.call("search_text", {"pattern": "x", "max_results": 501})
        self.assertIn("max_results: must be <= 500", result.error_message)
        result = self.call("read_file", {"path": "a.txt", "bogus": 1})
        self.assertIn("bogus: unknown field", result.error_message)
        result = self.call("edit_file", {"path": "a.txt", "old_text": "", "new_text": "x"})
        self.assertIn("at least 1", result.error_message)

    def test_oversized_arguments_rejected(self):
        result = self.call("write_file", '{"path":"a.txt","content":"' + "x" * 70000 + '"}')
        self.assertEqual(result.error_code, "invalid_arguments")
        self.assertIn("exceed", result.error_message)


class ReadToolTests(ToolTestBase):
    def test_list_dir(self):
        (self.root / "sub").mkdir()
        (self.root / "a.txt").write_text("hello", encoding="utf-8")
        result = self.call("list_dir", {})
        self.assertTrue(result.ok)
        data = self.payload(result)
        self.assertEqual([e["name"] for e in data["entries"]], ["sub/", "a.txt"])
        self.assertIn("2 of 2 entries", result.summary)
        self.assertEqual(self.events[0]["type"], "tool.call")
        self.assertEqual(self.events[0]["target"], ".")

    def test_read_file(self):
        (self.root / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
        result = self.call("read_file", {"path": "a.txt"})
        self.assertTrue(result.ok)
        data = self.payload(result)
        self.assertEqual(data["content"], "1\tone\n2\ttwo")
        self.assertIn("lines 1-2 of 2", result.summary)

    def test_search_text(self):
        (self.root / "a.py").write_text("def needle():\n    pass\n", encoding="utf-8")
        result = self.call("search_text", {"pattern": "needle"})
        self.assertTrue(result.ok)
        data = self.payload(result)
        self.assertEqual(data["match_count"], 1)
        self.assertEqual(data["matches"][0]["path"], "a.py")
        self.assertIn("1 match(es)", result.summary)


class WriteApprovalTests(ToolTestBase):
    def test_write_denied_by_policy(self):
        policy = ApprovalPolicy("deny")
        result = self.call("write_file", {"path": "new.txt", "content": "hello\n"}, approval=policy)
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "approval_denied")
        self.assertFalse((self.root / "new.txt").exists())
        types = [e["type"] for e in self.events]
        self.assertEqual(types, ["tool.call", "tool.approval", "tool.result"])
        self.assertEqual(self.events[1]["decision"], "deny")

    def test_ask_prompt_shows_diff_and_accepts(self):
        err = io.StringIO()
        policy = ApprovalPolicy("ask", input_stream=io.StringIO("y\n"), err_stream=err)
        result = self.call("write_file", {"path": "sub/new.txt", "content": "hello\nworld\n"}, approval=policy)
        self.assertTrue(result.ok)
        self.assertTrue((self.root / "sub/new.txt").exists())
        prompt = err.getvalue()
        self.assertIn("Approval required: write_file", prompt)
        self.assertIn("+++ b/sub/new.txt", prompt)
        self.assertIn("+hello", prompt)
        self.assertIn("Allow?", prompt)
        self.assertEqual(self.events[1]["decision"], "allow")
        call_event = self.events[0]
        self.assertEqual(call_event["preview"]["kind"], "file_change")
        self.assertTrue(call_event["preview"]["new_file"])

    def test_ask_prompt_declines_on_empty_answer(self):
        err = io.StringIO()
        policy = ApprovalPolicy("ask", input_stream=io.StringIO("\n"), err_stream=err)
        result = self.call("write_file", {"path": "no.txt", "content": "x"}, approval=policy)
        self.assertEqual(result.error_code, "approval_denied")
        self.assertFalse((self.root / "no.txt").exists())

    def test_ask_reprompts_on_invalid_answer(self):
        err = io.StringIO()
        policy = ApprovalPolicy("ask", input_stream=io.StringIO("what?\ny\n"), err_stream=err)
        result = self.call("write_file", {"path": "ok.txt", "content": "x"}, approval=policy)
        self.assertTrue(result.ok)
        self.assertIn("Please answer y, n, a or q.", err.getvalue())

    def test_always_allows_later_calls_of_same_tool(self):
        err = io.StringIO()
        policy = ApprovalPolicy("ask", input_stream=io.StringIO("a\n"), err_stream=err)
        first = self.call("write_file", {"path": "one.txt", "content": "1"}, approval=policy)
        second = self.call("write_file", {"path": "two.txt", "content": "2"}, call_id="c2", approval=policy)
        self.assertTrue(first.ok and second.ok)
        decisions = [e["decision"] for e in self.events if e["type"] == "tool.approval"]
        self.assertEqual(decisions, ["always", "allow"])
        self.assertEqual(err.getvalue().count("Approval required"), 1)

    def test_ask_without_terminal_denies(self):
        err = io.StringIO()
        policy = ApprovalPolicy("ask", err_stream=err)
        policy._open_reader = lambda: (None, False)
        result = self.call("write_file", {"path": "x.txt", "content": "x"}, approval=policy)
        self.assertEqual(result.error_code, "approval_denied")
        self.assertIn("no interactive terminal", err.getvalue())

    def test_quit_at_prompt_aborts(self):
        from gpt_agent.models import UserQuit

        policy = ApprovalPolicy("ask", input_stream=io.StringIO("q\n"), err_stream=io.StringIO())
        with self.assertRaises(UserQuit):
            self.call("write_file", {"path": "x.txt", "content": "x"}, approval=policy)
        self.assertFalse((self.root / "x.txt").exists())

    def test_prompt_escapes_control_characters_in_preview(self):
        err = io.StringIO()
        policy = ApprovalPolicy("ask", input_stream=io.StringIO("n\n"), err_stream=err, color="never")
        command = "echo \x1b[31mSPOOF\x1b[0m\rhidden"
        result = self.call("run_shell", {"command": command}, approval=policy)
        self.assertEqual(result.error_code, "approval_denied")
        prompt = err.getvalue()
        self.assertNotIn("\x1b", prompt)
        self.assertNotIn("\r", prompt)
        self.assertIn("\\x1b[31m", prompt)
        self.assertIn("\\x0d", prompt)


class EditToolTests(ToolTestBase):
    def test_edit_preview_failure_skips_approval(self):
        (self.root / "a.txt").write_text("hello world\n", encoding="utf-8")
        result = self.call("edit_file", {"path": "a.txt", "old_text": "missing", "new_text": "x"})
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "workspace_error")
        self.assertIn("matched 0", result.error_message)
        self.assertNotIn("tool.approval", [e["type"] for e in self.events])
        self.assertEqual((self.root / "a.txt").read_text(encoding="utf-8"), "hello world\n")

    def test_edit_success_emits_preview_and_rewrites(self):
        (self.root / "a.txt").write_text("hello world\n", encoding="utf-8")
        result = self.call("edit_file", {"path": "a.txt", "old_text": "world", "new_text": "there"})
        self.assertTrue(result.ok)
        self.assertEqual(self.payload(result)["replacements"], 1)
        self.assertEqual((self.root / "a.txt").read_text(encoding="utf-8"), "hello there\n")
        preview = self.events[0]["preview"]
        self.assertEqual(preview["tool"], "edit_file")
        self.assertIn("-hello world", preview["diff"])
        self.assertIn("+hello there", preview["diff"])

    def test_write_overwrite_preview_contains_removed_lines(self):
        (self.root / "a.txt").write_text("old1\nold2\n", encoding="utf-8")
        result = self.call("write_file", {"path": "a.txt", "content": "new1\n"})
        self.assertTrue(result.ok)
        preview = self.events[0]["preview"]
        self.assertFalse(preview["new_file"])
        self.assertEqual(preview["removed"], 2)
        self.assertEqual(preview["added"], 1)


class ShellToolTests(ToolTestBase):
    def test_shell_preview_and_execution(self):
        result = self.call("run_shell", {"command": "echo hello-tools"})
        self.assertTrue(result.ok)
        data = self.payload(result)
        self.assertEqual(data["exit_code"], 0)
        self.assertIn("hello-tools", data["stdout"])
        call_event = self.events[0]
        self.assertEqual(call_event["preview"]["kind"], "shell")
        self.assertEqual(call_event["preview"]["command"], "echo hello-tools")
        self.assertEqual(call_event["preview"]["cwd"], str(self.ws.root))
        self.assertEqual(call_event["target"], "echo hello-tools")
        self.assertIn("exit 0", result.summary)

    def test_shell_denied_does_not_execute(self):
        marker = self.root / "marker.txt"
        command = py_cmd(self.shell.kind, "open('marker.txt','w').write('x')")
        policy = ApprovalPolicy("deny")
        result = self.call("run_shell", {"command": command}, approval=policy)
        self.assertEqual(result.error_code, "approval_denied")
        self.assertFalse(marker.exists())

    def test_shell_timeout_parameter(self):
        command = py_cmd(self.shell.kind, "import time; time.sleep(5)")
        result = self.call("run_shell", {"command": command, "timeout": 0.8})
        self.assertTrue(result.ok)
        data = self.payload(result)
        self.assertTrue(data["timed_out"])
        self.assertIn("timed out", result.summary)

    def test_shell_always_is_scoped_to_exact_command(self):
        err = io.StringIO()
        policy = ApprovalPolicy("ask", input_stream=io.StringIO("a\ny\n"), err_stream=err)
        first = self.call("run_shell", {"command": "echo one"}, approval=policy)
        second = self.call("run_shell", {"command": "echo two"}, call_id="c2", approval=policy)
        third = self.call("run_shell", {"command": "echo one"}, call_id="c3", approval=policy)
        self.assertTrue(first.ok and second.ok and third.ok)
        decisions = [e["decision"] for e in self.events if e["type"] == "tool.approval"]
        self.assertEqual(decisions, ["always", "allow", "allow"])
        scopes = [e["scope"] for e in self.events if e["type"] == "tool.approval"]
        self.assertEqual(scopes, ["command", "tool", "tool"])
        self.assertEqual(err.getvalue().count("Approval required"), 2)
        self.assertIn("this exact command", err.getvalue())

    def test_shell_invalid_timeout_rejected(self):
        result = self.call("run_shell", {"command": "echo hi", "timeout": 0.1})
        self.assertEqual(result.error_code, "invalid_arguments")
        self.assertIn("timeout: must be >= 0.5", result.error_message)


class OutputCapTests(ToolTestBase):
    def test_tool_output_is_capped_to_max_output(self):
        (self.root / "big.txt").write_text("line of text\n" * 200, encoding="utf-8")
        small_ctx = ToolContext(workspace=self.ws, shell=self.shell, max_output=200, shell_timeout=5)
        registry = ToolRegistry(small_ctx)
        result = self.call("read_file", {"path": "big.txt"}, registry=registry)
        self.assertLessEqual(len(result.content.encode("utf-8")), 200)
        data = self.payload(result)
        self.assertTrue(data["truncated"])
        self.assertIn("preview", data)

    def test_minimum_output_cap_still_yields_valid_json(self):
        (self.root / "big.txt").write_text(("汉字\t" * 50) + "\n", encoding="utf-8")
        tiny_ctx = ToolContext(workspace=self.ws, shell=self.shell, max_output=64, shell_timeout=5)
        registry = ToolRegistry(tiny_ctx)
        result = self.call("read_file", {"path": "big.txt"}, registry=registry)
        self.assertLessEqual(len(result.content.encode("utf-8")), 64)
        data = self.payload(result)
        self.assertTrue(data["truncated"])


if __name__ == "__main__":
    unittest.main()
