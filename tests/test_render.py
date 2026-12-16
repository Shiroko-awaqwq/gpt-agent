import io
import json
import unittest

from gpt_agent.render import Renderer


class RendererTests(unittest.TestCase):
    def make(self, mode):
        out, err = io.StringIO(), io.StringIO()
        return Renderer(mode, out=out, err=err, color="never"), out, err

    def test_text_mode_streams_answer(self):
        renderer, out, err = self.make("text")
        renderer.emit({"type": "model.request", "step": 1})
        renderer.emit({"type": "model.delta", "text": "Hello "})
        renderer.emit({"type": "model.delta", "text": "world"})
        renderer.emit({"type": "model.turn", "content": "Hello world", "finish_reason": "stop"})
        renderer.finish({"answer": "Hello world", "status": "completed"})
        self.assertEqual(out.getvalue(), "Hello world\n")

    def test_print_mode_suppresses_intermediate_text(self):
        renderer, out, err = self.make("print")
        renderer.emit({"type": "model.request", "step": 1})
        renderer.emit({"type": "model.delta", "text": "intermediate"})
        renderer.emit({"type": "model.delta", "text": "final answer"})
        renderer.emit({"type": "model.turn", "content": "final answer", "finish_reason": "stop"})
        self.assertEqual(out.getvalue(), "")
        renderer.finish({"answer": "final answer", "status": "completed"})
        self.assertEqual(out.getvalue(), "final answer\n")

    def test_non_stream_turn_content_is_printed_in_text_mode(self):
        renderer, out, err = self.make("text")
        renderer.emit({"type": "model.request", "step": 1})
        renderer.emit({"type": "model.turn", "content": "non stream answer", "finish_reason": "stop"})
        renderer.finish({"answer": "non stream answer", "status": "completed"})
        self.assertEqual(out.getvalue(), "non stream answer\n")

    def test_json_mode_only_writes_one_object_at_finish(self):
        renderer, out, err = self.make("json")
        renderer.emit({"type": "run.started"})
        renderer.emit({"type": "model.delta", "text": "hi"})
        self.assertEqual(out.getvalue(), "")
        payload = {"status": "completed", "answer": "hi", "steps": 1}
        renderer.finish(payload)
        self.assertEqual(json.loads(out.getvalue()), payload)

    def test_jsonl_mode_writes_every_event(self):
        renderer, out, err = self.make("jsonl")
        events = [
            {"type": "run.started", "model": "m"},
            {"type": "model.delta", "text": "hi"},
            {"type": "run.completed", "status": "completed", "answer": "ok"},
        ]
        for event in events:
            renderer.emit(event)
        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(lines, events)

    def test_context_trimmed_notice(self):
        renderer, out, err = self.make("text")
        renderer.emit({"type": "context.trimmed", "dropped_messages": 4})
        self.assertIn("dropped 4", err.getvalue())


if __name__ == "__main__":
    unittest.main()
