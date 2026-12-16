import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from gpt_agent import process
from gpt_agent.models import UsageError
from gpt_agent.process import BoundedCapture, ShellSpec, decode_output, resolve_shell, run_shell


def py_cmd(shell_kind: str, code: str) -> str:
    """Build a Python one-liner invocation for the given shell kind (code uses single quotes)."""
    exe = sys.executable.replace("\\", "/")
    prefix = "& " if shell_kind == "powershell" else ""
    return f'{prefix}"{exe}" -c "{code}"'


class ShellSpecTests(unittest.TestCase):
    def test_argv_templates(self):
        self.assertEqual(ShellSpec("cmd", "cmd.exe").argv("echo hi"), ["cmd.exe", "/d", "/s", "/c", "echo hi"])
        self.assertEqual(
            ShellSpec("powershell", "pwsh.exe").argv("echo hi"),
            [
                "pwsh.exe",
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "echo hi\nexit $LASTEXITCODE",
            ],
        )
        self.assertEqual(ShellSpec("bash", "/bin/bash").argv("echo hi"), ["/bin/bash", "-lc", "echo hi"])
        self.assertEqual(ShellSpec("sh", "/bin/sh").argv("echo hi"), ["/bin/sh", "-c", "echo hi"])

    def test_auto_resolves_to_something_usable(self):
        spec = resolve_shell("auto")
        self.assertIn(spec.kind, ("bash", "sh", "powershell", "cmd"))
        self.assertTrue(spec.executable)

    def test_invalid_shell_requests_raise_usage_error(self):
        if os.name != "nt":
            with self.assertRaises(UsageError):
                resolve_shell("cmd")
        with self.assertRaises(UsageError):
            resolve_shell("nonsense")
        with mock.patch.object(process, "_find_bash", return_value=None):
            with self.assertRaises(UsageError):
                resolve_shell("bash")


class BoundedCaptureTests(unittest.TestCase):
    def test_under_limit_returns_everything(self):
        capture = BoundedCapture(10)
        capture.feed(b"abc")
        capture.feed(b"defghij")
        data, truncated, total = capture.result()
        self.assertEqual(data, b"abcdefghij")
        self.assertFalse(truncated)
        self.assertEqual(total, 10)

    def test_over_limit_keeps_head_and_tail(self):
        capture = BoundedCapture(64)
        full = b"0123456789" * 10  # 100 bytes
        capture.feed(full)
        data, truncated, total = capture.result()
        self.assertTrue(truncated)
        self.assertEqual(total, 100)
        self.assertTrue(data.startswith(full[:32]))
        self.assertTrue(data.endswith(full[-32:]))
        self.assertIn(b"36 bytes omitted", data)

    def test_many_small_chunks(self):
        capture = BoundedCapture(64)
        for _ in range(100):
            capture.feed(b"x")
        data, truncated, total = capture.result()
        self.assertTrue(truncated)
        self.assertEqual(total, 100)
        self.assertGreater(len(data), 64)
        self.assertTrue(data.startswith(b"x" * 32))
        self.assertTrue(data.endswith(b"x" * 32))


class DecodeOutputTests(unittest.TestCase):
    def test_utf8(self):
        self.assertEqual(decode_output("héllo 中文".encode("utf-8")), "héllo 中文")

    def test_empty(self):
        self.assertEqual(decode_output(b""), "")

    @unittest.skipUnless(os.name == "nt", "GBK console fallback is Windows-specific")
    def test_cp936_fallback_on_windows(self):
        import locale

        raw = "中文输出".encode("gbk")
        preferred = locale.getpreferredencoding(False).lower().replace("-", "")
        if preferred in ("cp936", "gbk", "gb18030"):
            self.assertEqual(decode_output(raw), "中文输出")
        else:
            # Non-Chinese Windows locales decode with their own ANSI code page first;
            # just make sure arbitrary legacy bytes never crash the decoder.
            self.assertIsInstance(decode_output(raw), str)

    def test_invalid_bytes_do_not_crash(self):
        self.assertIsInstance(decode_output(b"\xff\xfe\xfd"), str)


class RunShellTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.shell = resolve_shell("auto")
        if self.shell.kind in ("bash", "sh") and os.name == "nt":
            # Git Bash is present here; quoting helper uses forward-slash exe paths.
            pass

    def tearDown(self):
        self.tmp.cleanup()

    def run_cmd(self, command, timeout=20.0, max_output=65536, shell=None):
        return run_shell(
            command,
            workspace_root=self.root,
            shell=shell or self.shell,
            timeout=timeout,
            max_output=max_output,
        )

    def test_stdout_stderr_exit_code_and_cwd(self):
        code = (
            "import os, sys; print('out-line'); print(os.getcwd()); "
            "sys.stderr.write('err-line'); sys.exit(3)"
        )
        result = self.run_cmd(py_cmd(self.shell.kind, code))
        self.assertFalse(result["timed_out"])
        self.assertEqual(result["exit_code"], 3)
        self.assertIn("out-line", result["stdout"])
        self.assertIn("err-line", result["stderr"])
        self.assertEqual(Path(result["stdout"].splitlines()[1]).resolve(), self.root.resolve())
        self.assertFalse(result["truncated"])
        self.assertGreaterEqual(result["duration_ms"], 0)

    def test_success_exit_zero(self):
        result = self.run_cmd(py_cmd(self.shell.kind, "print('ok')"))
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["stdout"].strip(), "ok")
        self.assertEqual(result["stderr"], "")

    @unittest.skipUnless(os.name == "nt", "PowerShell is Windows-only")
    def test_powershell_preserves_native_exit_code(self):
        spec = resolve_shell("powershell")
        result = self.run_cmd(py_cmd("powershell", "import sys; sys.exit(3)"), shell=spec)
        self.assertEqual(result["exit_code"], 3)
        cmdlet = self.run_cmd("echo hi", shell=spec)
        self.assertEqual(cmdlet["exit_code"], 0)
        self.assertIn("hi", cmdlet["stdout"])

    def test_api_key_is_scrubbed_from_child_environment(self):
        with mock.patch.dict(os.environ, {"MODELFLARE_API_KEY": "secret-value"}):
            result = self.run_cmd(
                py_cmd(self.shell.kind, "import os; print(repr(os.environ.get('MODELFLARE_API_KEY')))")
            )
        self.assertEqual(result["stdout"].strip(), "None")

    def test_timeout_sets_flag_and_returns_promptly(self):
        started = time.monotonic()
        result = self.run_cmd(py_cmd(self.shell.kind, "import time; time.sleep(10)"), timeout=1.0)
        elapsed = time.monotonic() - started
        self.assertTrue(result["timed_out"])
        self.assertLess(elapsed, 8.0)

    def test_output_truncation_keeps_head_and_tail(self):
        code = (
            "print('HEAD-MARKER' + 'x' * 5000 + 'TAIL-MARKER')"
        )
        result = self.run_cmd(py_cmd(self.shell.kind, code), max_output=2048)
        self.assertTrue(result["truncated"])
        self.assertIn("HEAD-MARKER", result["stdout"])
        self.assertIn("TAIL-MARKER", result["stdout"])
        self.assertIn("omitted", result["stdout"])
        self.assertEqual(result["original_bytes"]["stdout"], len("HEAD-MARKER" + "x" * 5000 + "TAIL-MARKER") + len(os.linesep))

    def test_timeout_kills_descendant_processes(self):
        child = self.root / "child.py"
        parent = self.root / "parent.py"
        child.write_text(
            "import pathlib, time\n"
            "p = pathlib.Path('hb.txt')\n"
            "for _ in range(300):\n"
            "    p.write_text(str(time.time()))\n"
            "    time.sleep(0.1)\n",
            encoding="utf-8",
        )
        parent.write_text(
            "import subprocess, sys, time\n"
            "subprocess.Popen([sys.executable, 'child.py'])\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        result = self.run_cmd(self._script_cmd("parent.py"), timeout=1.5)
        self.assertTrue(result["timed_out"])
        heartbeat = self.root / "hb.txt"
        deadline = time.time() + 3
        while not heartbeat.exists() and time.time() < deadline:
            time.sleep(0.05)
        self.assertTrue(heartbeat.exists(), "child process never started")
        first = heartbeat.read_text()
        time.sleep(0.7)
        second = heartbeat.read_text()
        self.assertEqual(first, second, "grandchild process survived the timeout kill")

    def _script_cmd(self, script: str) -> str:
        exe = sys.executable.replace("\\", "/")
        prefix = "& " if self.shell.kind == "powershell" else ""
        return f'{prefix}"{exe}" {script}'


if __name__ == "__main__":
    unittest.main()
