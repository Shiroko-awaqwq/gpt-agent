import unittest

from gpt_agent.models import UsageError
from gpt_agent.toolpolicy import ToolPolicy


READ_DIR = {"list_dir": True, "read_file": True, "search_text": True}
ALL = {"list_dir": True, "read_file": True, "search_text": True,
       "write_file": False, "edit_file": False, "run_shell": False}


class ToolPolicyTests(unittest.TestCase):
    def test_modes(self):
        p = ToolPolicy("all", read_only_resolver=ALL)
        self.assertEqual(p.route("write_file").owner, "local")
        self.assertEqual(p.route("list_dir").owner, "local")

        p = ToolPolicy("readonly", read_only_resolver=ALL)
        self.assertEqual(p.route("write_file").owner, "deny")
        self.assertEqual(p.route("run_shell").owner, "deny")
        self.assertEqual(p.route("list_dir").owner, "local")

        p = ToolPolicy("none", read_only_resolver=ALL)
        for name in ALL:
            self.assertEqual(p.route(name).owner, "deny")

    def test_delegated_mode(self):
        p = ToolPolicy("delegated", read_only_resolver=ALL)
        self.assertEqual(p.route("list_dir").owner, "local")
        self.assertEqual(p.route("write_file").owner, "delegate")
        self.assertEqual(p.route("run_shell").owner, "delegate")
        self.assertIn("delegated", p.route("write_file").reason)

    def test_delegate_mode(self):
        p = ToolPolicy("delegate", read_only_resolver=ALL)
        for name in ALL:
            self.assertEqual(p.route(name).owner, "delegate")

    def test_overrides_win(self):
        p = ToolPolicy("all", overrides={"run_shell": "delegate", "write_file": "deny"}, read_only_resolver=ALL)
        self.assertEqual(p.route("run_shell").owner, "delegate")
        self.assertEqual(p.route("write_file").owner, "deny")
        self.assertEqual(p.route("list_dir").owner, "local")
        self.assertIn("config override", p.route("run_shell").reason)

    def test_override_can_force_local_in_delegate_mode(self):
        p = ToolPolicy("delegate", overrides={"read_file": "local"}, read_only_resolver=ALL)
        self.assertEqual(p.route("read_file").owner, "local")
        self.assertEqual(p.route("list_dir").owner, "delegate")

    def test_invalid_mode_and_owner(self):
        with self.assertRaises(UsageError):
            ToolPolicy("nope", read_only_resolver=ALL)
        with self.assertRaises(UsageError):
            ToolPolicy("all", overrides={"run_shell": "lol"}, read_only_resolver=ALL)

    def test_registry_schemas_follow_policy(self):
        from gpt_agent.process import resolve_shell
        from gpt_agent.tools import ToolContext, ToolRegistry
        from gpt_agent.workspace import Workspace
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            ctx = ToolContext(
                workspace=Workspace(Path(tmp)), shell=resolve_shell("auto"),
                max_output=65536, shell_timeout=5,
            )
            policy = ToolPolicy("delegated", overrides={"read_file": "deny"})
            registry = ToolRegistry(ctx, tools_mode="delegated", policy=policy)
            names = sorted(registry.specs)
            self.assertNotIn("read_file", names)
            self.assertIn("write_file", names)  # delegated tools are advertised
            self.assertIn("run_shell", names)
            call_names = [s["function"]["name"] for s in registry.schemas()]
            self.assertNotIn("read_file", call_names)
            from gpt_agent.models import ToolCall
            self.assertEqual(registry.route(ToolCall(id="c", name="write_file", arguments="{}")).owner, "delegate")


if __name__ == "__main__":
    unittest.main()
