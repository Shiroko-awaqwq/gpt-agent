import io
import json
import unittest

from gpt_agent.render import Palette, Renderer, format_preview, sanitize_terminal


class SanitizeTests(unittest.TestCase):
    def test_escapes_controls_but_keeps_text(self):
        raw = "ok\x1b[31mred\x1b[0m\r\nnext\t中文"
        out = sanitize_terminal(raw)
        self.assertNotIn("\x1b", out)
        self.assertNotIn("\r", out)
        self.assertIn("\\x1b[31m", out)
        self.assertIn("\\x0d", out)
        self.assertIn("next\t中文", out)
        self.assertIn("\n", out)

    def test_escapes_c1_controls_and_bidi_overrides(self):
        out = sanitize_terminal("a\u009b" + "b‮" + "c")
        self.assertNotIn("\u009b", out)
        self.assertNotIn("‮", out)
        self.assertIn("\\x9b", out)
        self.assertIn("\\u202e", out)


class PreviewTests(unittest.TestCase):
    def test_shell_preview_escapes_command_and_cwd(self):
        pal = Palette(False)
        preview = {
            "kind": "shell",
            "command": "echo \x1b[31mX\x1b[0m\rhi",
            "shell": "bash (/bin/bash)",
            "cwd": "/w\x1b",
            "timeout": 10,
        }
        text = format_preview(preview, "echo", pal)
        self.assertNotIn("\x1b", text)
        self.assertNotIn("\r", text)
        self.assertIn("\\x1b[31m", text)
        self.assertIn("\\x0d", text)
        self.assertIn("Shell: bash (/bin/bash)", text)

    def test_file_preview_escapes_diff_and_path(self):
        pal = Palette(False)
        preview = {
            "kind": "file_change",
            "path": "a\x1b.txt",
            "new_file": False,
            "added": 1,
            "removed": 0,
            "diff": "--- a/x\n+++ b/x\n+evil\x1b[31m\rtext",
            "bytes": 10,
        }
        text = format_preview(preview, "x", pal)
        self.assertNotIn("\x1b", text)
        self.assertNotIn("\r", text)
        self.assertIn("evil\\x1b[31m\\x0dtext", text)
        self.assertIn("a\\x1b.txt", text)


class RendererTests(unittest.TestCase):
    def make(self, mode):
        out, err = io.StringIO(), io.StringIO()
        return Renderer(mode, out=out, err=err, color="never"), out, err

    def test_text_mode_streams_and_logs_tools(self):
        renderer, out, err = self.make("text")
        renderer.emit({"type": "model.request", "step": 1})
        renderer.emit({"type": "model.delta", "text": "Hello "})
        renderer.emit({"type": "model.delta", "text": "world"})
        renderer.emit({"type": "tool.call", "name": "read_file", "target": "a.txt", "preview": None})
        renderer.emit(
            {"type": "tool.result", "name": "read_file", "ok": True, "summary": "lines 1-2 of 2", "duration_ms": 3}
        )
        renderer.emit({"type": "model.delta", "text": "Done."})
        renderer.emit({"type": "model.turn", "content": "Done.", "finish_reason": "stop", "tool_calls": []})
        renderer.finish({"answer": "Done.", "status": "completed"})
        self.assertEqual(out.getvalue(), "Hello world\nDone.\n")
        self.assertIn("→", err.getvalue())
        self.assertIn("read_file a.txt", err.getvalue())
        self.assertIn("✓", err.getvalue())
        self.assertIn("lines 1-2 of 2", err.getvalue())

    def test_print_mode_suppresses_intermediate_text(self):
        renderer, out, err = self.make("print")
        renderer.emit({"type": "model.request", "step": 1})
        renderer.emit({"type": "model.delta", "text": "intermediate"})
        renderer.emit({"type": "tool.call", "name": "list_dir", "target": ".", "preview": None})
        renderer.emit({"type": "tool.result", "name": "list_dir", "ok": True, "summary": "1 of 1 entries", "duration_ms": 1})
        renderer.emit({"type": "model.delta", "text": "final answer"})
        renderer.emit({"type": "model.turn", "content": "final answer", "finish_reason": "stop", "tool_calls": []})
        self.assertEqual(out.getvalue(), "")
        renderer.finish({"answer": "final answer", "status": "completed"})
        self.assertEqual(out.getvalue(), "final answer\n")
        self.assertIn("list_dir", err.getvalue())
        self.assertNotIn("intermediate", out.getvalue())

    def test_non_stream_turn_content_is_printed_in_text_mode(self):
        renderer, out, err = self.make("text")
        renderer.emit({"type": "model.request", "step": 1})
        renderer.emit({"type": "model.turn", "content": "non stream answer", "finish_reason": "stop", "tool_calls": []})
        renderer.finish({"answer": "non stream answer", "status": "completed"})
        self.assertEqual(out.getvalue(), "non stream answer\n")

    def test_json_mode_only_writes_one_object_at_finish(self):
        renderer, out, err = self.make("json")
        renderer.emit({"type": "run.started"})
        renderer.emit({"type": "tool.call", "name": "list_dir", "target": ".", "preview": None})
        self.assertEqual(out.getvalue(), "")
        payload = {"status": "completed", "answer": "hi", "steps": 1}
        renderer.finish(payload)
        self.assertEqual(json.loads(out.getvalue()), payload)
        self.assertEqual(err.getvalue(), "")

    def test_jsonl_mode_writes_every_event(self):
        renderer, out, err = self.make("jsonl")
        events = [
            {"type": "run.started", "model": "m"},
            {"type": "tool.call", "name": "list_dir", "target": "."},
            {"type": "run.completed", "status": "completed", "answer": "ok"},
        ]
        for event in events:
            renderer.emit(event)
        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(lines, events)
        self.assertEqual(err.getvalue(), "")

    def test_tool_logs_are_sanitized(self):
        renderer, out, err = self.make("text")
        renderer.emit({"type": "tool.call", "name": "run_shell", "target": "echo \x1b[31mX", "preview": None})
        renderer.emit(
            {
                "type": "tool.result",
                "name": "run_shell",
                "ok": False,
                "error_code": "workspace_error",
                "error_message": "bad \x1b[31mthing\r",
                "duration_ms": 1,
            }
        )
        text = err.getvalue()
        self.assertNotIn("\x1b", text)
        self.assertNotIn("\r", text)
        self.assertIn("\\x1b[31mX", text)

    def test_approval_scope_messages(self):
        renderer, out, err = self.make("text")
        renderer.emit({"type": "tool.approval", "name": "run_shell", "decision": "always", "scope": "command"})
        renderer.emit({"type": "tool.approval", "name": "write_file", "decision": "always", "scope": "tool"})
        renderer.emit({"type": "tool.approval", "name": "run_shell", "decision": "deny", "scope": "tool"})
        self.assertIn("this exact command", err.getvalue())
        self.assertIn("every write_file call", err.getvalue())
        self.assertIn("denied", err.getvalue())

    def test_context_trimmed_notice(self):
        renderer, out, err = self.make("text")
        renderer.emit({"type": "context.trimmed", "dropped_messages": 4})
        self.assertIn("dropped 4", err.getvalue())


if __name__ == "__main__":
    unittest.main()
