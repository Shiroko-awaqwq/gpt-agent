import os
import shutil
import tempfile
import unittest
from pathlib import Path

from gpt_agent.models import WorkspaceError
from gpt_agent.workspace import (
    Workspace,
    atomic_write_bytes,
    decode_text_bytes,
    detect_newline,
    encode_text,
    normalize_newlines,
    trim_utf8,
)


class WorkspaceTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ws = Workspace(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel: str, data: bytes) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path


class PathContainmentTests(WorkspaceTestBase):
    def test_relative_and_nested_paths_allowed(self):
        (self.root / "src").mkdir()
        self.assertEqual(self.ws.resolve("src").name, "src")
        # Compare against the resolved path: temp dirs can involve symlinks
        # (/var -> /private/var on macOS) or 8.3 short names on Windows.
        self.assertEqual(self.ws.resolve("src/../new.txt"), (self.root / "new.txt").resolve())

    def test_parent_escape_rejected(self):
        with self.assertRaises(WorkspaceError):
            self.ws.resolve("../outside.txt")
        with self.assertRaises(WorkspaceError):
            (self.root / "sub").mkdir()
            self.ws.resolve("sub/../../outside.txt")

    def test_sibling_prefix_is_not_inside(self):
        sibling = Path(str(self.root) + "2")
        sibling.mkdir(exist_ok=True)
        self.addCleanup(lambda: shutil.rmtree(sibling, ignore_errors=True))
        with self.assertRaises(WorkspaceError):
            self.ws.resolve(str(sibling / "x.txt"))

    def test_absolute_outside_rejected_unless_allowed(self):
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(outside, ignore_errors=True))
        with self.assertRaises(WorkspaceError):
            self.ws.resolve(str(outside / "x.txt"))
        allowed = Workspace(self.root, allow_outside=True)
        self.assertEqual(allowed.resolve(str(outside / "x.txt")), (outside / "x.txt").resolve())

    def test_symlink_escape_rejected(self):
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(outside, ignore_errors=True))
        secret = outside / "secret.txt"
        secret.write_text("top secret", encoding="utf-8")
        link = self.root / "link.txt"
        try:
            os.symlink(secret, link)
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation not permitted here")
        with self.assertRaises(WorkspaceError):
            self.ws.read_file("link.txt")

    def test_empty_and_nul_paths_rejected(self):
        for bad in ("", "   ", "a\x00b"):
            with self.assertRaises(WorkspaceError):
                self.ws.resolve(bad)

    @unittest.skipUnless(os.name == "nt", "Windows-specific path rules")
    def test_windows_ads_and_device_names_rejected(self):
        for bad in ("file.txt:stream", "dir/file.txt:secret", "NUL", "aux.txt", "sub/CON", "\\\\.\\pipe\\x", "\\\\?\\C:\\x"):
            with self.assertRaises(WorkspaceError, msg=bad):
                self.ws.resolve(bad)


class ListReadTests(WorkspaceTestBase):
    def test_list_dir_sorted_dirs_first(self):
        self.write("b.txt", b"hello")
        (self.root / "adir").mkdir()
        self.write("adir/inner.txt", b"x")
        result = self.ws.list_dir(".")
        names = [e["name"] for e in result["entries"]]
        self.assertEqual(names, ["adir/", "b.txt"])
        self.assertEqual(result["total"], 2)
        self.assertFalse(result["truncated"])

    def test_list_dir_truncates(self):
        for i in range(5):
            self.write(f"f{i}.txt", b"x")
        result = self.ws.list_dir(".", max_entries=3)
        self.assertEqual(len(result["entries"]), 3)
        self.assertEqual(result["total"], 5)
        self.assertTrue(result["truncated"])

    def test_read_file_numbered_lines(self):
        self.write("a.txt", b"one\ntwo\nthree\n")
        result = self.ws.read_file("a.txt")
        self.assertEqual(result["content"], "1\tone\n2\ttwo\n3\tthree")
        self.assertEqual(result["total_lines"], 3)
        self.assertEqual(result["end_line"], 3)
        self.assertFalse(result["more_lines"])

    def test_read_file_ranges(self):
        self.write("a.txt", "".join(f"line{i}\n" for i in range(1, 11)).encode())
        result = self.ws.read_file("a.txt", start_line=3, max_lines=2)
        self.assertEqual(result["content"], "3\tline3\n4\tline4")
        self.assertEqual(result["start_line"], 3)
        self.assertEqual(result["end_line"], 4)
        self.assertTrue(result["more_lines"])
        self.assertFalse(result["truncated"])

    def test_read_file_byte_budget_truncates(self):
        self.write("big.txt", (("x" * 100 + "\n") * 50).encode())
        result = self.ws.read_file("big.txt", max_bytes=300)
        self.assertTrue(result["truncated"])
        self.assertLessEqual(len(result["content"].encode("utf-8")), 300)

    def test_read_file_rejects_binary(self):
        self.write("bin.dat", b"\x89PNG\x00\x00\x00abc")
        with self.assertRaises(WorkspaceError):
            self.ws.read_file("bin.dat")

    def test_read_file_missing_and_directory(self):
        with self.assertRaises(WorkspaceError):
            self.ws.read_file("nope.txt")
        with self.assertRaises(WorkspaceError):
            self.ws.read_file(".")

    def test_read_file_gbk_fallback(self):
        self.write("cn.txt", "中文内容\n第二行\n".encode("gb18030"))
        result = self.ws.read_file("cn.txt")
        self.assertIn("中文内容", result["content"])
        self.assertEqual(result["encoding"], "gb18030")


class WriteEditTests(WorkspaceTestBase):
    def test_write_new_file_creates_parents(self):
        result = self.ws.write_file("sub/dir/new.txt", "hello\nworld\n")
        self.assertTrue(result["created"])
        self.assertTrue(result["changed"])
        self.assertEqual((self.root / "sub/dir/new.txt").read_text(encoding="utf-8"), "hello\nworld\n")
        preview = self.ws.write_file_preview("sub/dir/other.txt", "x\n")
        self.assertTrue(preview["new_file"])
        self.assertIn("+++ b/sub/dir/other.txt", preview["diff"])
        self.assertEqual(preview["added"], 1)

    def test_write_existing_unchanged_is_noop(self):
        self.write("a.txt", b"same\n")
        result = self.ws.write_file("a.txt", "same\n")
        self.assertFalse(result["created"])
        self.assertFalse(result["changed"])

    def test_write_preserves_crlf_and_bom(self):
        self.write("win.txt", b"\xef\xbb\xbffirst\r\nsecond\r\n")
        preview = self.ws.write_file_preview("win.txt", "first\nsecond\nthird\n")
        self.assertIn("+third", preview["diff"])
        self.assertEqual(preview["removed"], 0)
        self.ws.write_file("win.txt", "first\nsecond\nthird\n")
        raw = (self.root / "win.txt").read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
        self.assertEqual(raw, b"\xef\xbb\xbf" + b"first\r\nsecond\r\nthird\r\n")

    def test_write_refuses_binary_existing_file(self):
        self.write("bin.dat", b"\x00\x01\x02")
        with self.assertRaises(WorkspaceError):
            self.ws.write_file("bin.dat", "text")

    def test_write_refuses_directory_and_escape(self):
        (self.root / "d").mkdir()
        with self.assertRaises(WorkspaceError):
            self.ws.write_file("d", "x")
        with self.assertRaises(WorkspaceError):
            self.ws.write_file("../escape.txt", "x")

    def test_edit_basic(self):
        self.write("a.py", b"def f():\n    return 1\n")
        preview = self.ws.edit_file_preview("a.py", "return 1", "return 2")
        self.assertEqual(preview["replacements"], 1)
        self.assertIn("-    return 1", preview["diff"])
        self.assertIn("+    return 2", preview["diff"])
        result = self.ws.edit_file("a.py", "return 1", "return 2")
        self.assertEqual(result["replacements"], 1)
        self.assertEqual((self.root / "a.py").read_text(), "def f():\n    return 2\n")

    def test_edit_crlf_file_with_lf_text(self):
        self.write("win.txt", b"alpha\r\nbeta\r\ngamma\r\n")
        self.ws.edit_file("win.txt", "beta\n", "BETA\n")
        self.assertEqual((self.root / "win.txt").read_bytes(), b"alpha\r\nBETA\r\ngamma\r\n")

    def test_edit_preserves_bom_and_gbk(self):
        self.write("bom.txt", b"\xef\xbb\xbfhello\n")
        self.ws.edit_file("bom.txt", "hello", "hi")
        self.assertEqual((self.root / "bom.txt").read_bytes(), b"\xef\xbb\xbfhi\n")

        self.write("gbk.txt", "原始内容\n".encode("gb18030"))
        self.ws.edit_file("gbk.txt", "原始", "修改后")
        self.assertEqual((self.root / "gbk.txt").read_bytes(), "修改后内容\n".encode("gb18030"))

    def test_edit_preserves_utf16(self):
        original = "line1\r\nline2\r\n".encode("utf-16")
        self.write("u16.txt", original)
        self.ws.edit_file("u16.txt", "line2\n", "LINE2\n")
        self.assertEqual((self.root / "u16.txt").read_bytes(), "line1\r\nLINE2\r\n".encode("utf-16"))

    def test_edit_match_count_errors_leave_file_untouched(self):
        original = b"a a\n"
        self.write("dup.txt", original)
        with self.assertRaises(WorkspaceError) as ctx:
            self.ws.edit_file("dup.txt", "zzz", "y")
        self.assertIn("matched 0", ctx.exception.message)
        with self.assertRaises(WorkspaceError) as ctx:
            self.ws.edit_file("dup.txt", "a", "b")
        self.assertIn("matched 2", ctx.exception.message)
        self.assertIn("expected_replacements=2", ctx.exception.message)
        self.assertEqual((self.root / "dup.txt").read_bytes(), original)

    def test_edit_expected_replacements_two(self):
        self.write("dup.txt", b"a a\n")
        result = self.ws.edit_file("dup.txt", "a", "b", expected_replacements=2)
        self.assertEqual(result["replacements"], 2)
        self.assertEqual((self.root / "dup.txt").read_bytes(), b"b b\n")

    def test_edit_rejects_empty_old_text_and_missing_file(self):
        self.write("x.txt", b"x")
        with self.assertRaises(WorkspaceError):
            self.ws.edit_file("x.txt", "", "y")
        with self.assertRaises(WorkspaceError):
            self.ws.edit_file("missing.txt", "a", "b")

    def test_atomic_write_leaves_no_temp_files(self):
        target = self.root / "atomic.txt"
        atomic_write_bytes(target, b"data")
        self.assertEqual(target.read_bytes(), b"data")
        leftovers = [p.name for p in self.root.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])


class SearchTests(WorkspaceTestBase):
    def test_regex_matches_with_path_and_line(self):
        self.write("src/a.py", b"import os\ndef hello():\n    return os.getcwd()\n")
        self.write("src/b.txt", b"nothing here\n")
        result = self.ws.search_text(r"\bos\b", path=".")
        self.assertEqual(result["match_count"], 2)
        paths = {(m["path"], m["line"]) for m in result["matches"]}
        self.assertEqual(paths, {("src/a.py", 1), ("src/a.py", 3)})
        self.assertFalse(result["truncated"])

    def test_glob_filter_and_ignore_case(self):
        self.write("a.py", b"Hello world\n")
        self.write("b.txt", b"hello world\n")
        result = self.ws.search_text("hello", glob="*.py", ignore_case=True)
        self.assertEqual([m["path"] for m in result["matches"]], ["a.py"])
        result2 = self.ws.search_text("HELLO", glob="*.py")
        self.assertEqual(result2["match_count"], 0)

    def test_skips_vcs_vendor_binary_and_large_files(self):
        self.write(".git/config", b"secret match\n")
        self.write("node_modules/pkg/index.js", b"secret match\n")
        self.write("bin.dat", b"secret match\x00binary\n")
        self.write("huge.txt", b"secret match\n" + b"x" * (1_100_000))
        self.write("keep.txt", b"secret match\n")
        result = self.ws.search_text("secret")
        self.assertEqual([m["path"] for m in result["matches"]], ["keep.txt"])

    def test_max_results_truncated(self):
        self.write("many.txt", "\n".join(f"match {i}" for i in range(10)).encode())
        result = self.ws.search_text("match", max_results=3)
        self.assertEqual(result["match_count"], 3)
        self.assertTrue(result["truncated"])

    def test_invalid_regex_is_error(self):
        with self.assertRaises(WorkspaceError):
            self.ws.search_text("([unclosed")

    def test_search_single_file(self):
        self.write("a.txt", b"needle\n")
        self.write("b.txt", b"needle\n")
        result = self.ws.search_text("needle", path="b.txt")
        self.assertEqual([m["path"] for m in result["matches"]], ["b.txt"])

    def test_symlink_to_outside_is_not_searched(self):
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(outside, ignore_errors=True))
        (outside / "secret.txt").write_text("outside needle\n", encoding="utf-8")
        try:
            os.symlink(outside / "secret.txt", self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation not permitted here")
        result = self.ws.search_text("needle")
        self.assertEqual(result["matches"], [])


class TextHelperTests(unittest.TestCase):
    def test_newline_helpers(self):
        self.assertEqual(detect_newline("a\r\nb\r\n"), "\r\n")
        self.assertEqual(detect_newline("a\nb\n"), "\n")
        self.assertEqual(normalize_newlines("a\nb", "\r\n"), "a\r\nb")
        self.assertEqual(normalize_newlines("a\r\nb", "\n"), "a\nb")

    def test_decode_encode_roundtrip(self):
        for encoding, raw in [
            ("utf-8", "héllo".encode("utf-8")),
            ("utf-8-sig", b"\xef\xbb\xbfhello"),
            ("gb18030", "你好".encode("gb18030")),
            ("utf-16-le-bom", "hi".encode("utf-16")),
        ]:
            text, detected = decode_text_bytes(raw)
            self.assertEqual(detected, encoding)
            self.assertEqual(encode_text(text, detected), raw)

    def test_decode_rejects_binary(self):
        with self.assertRaises(WorkspaceError):
            decode_text_bytes(b"abc\x00def")

    def test_trim_utf8_never_splits_characters(self):
        text = "汉" * 10  # 3 bytes each
        trimmed = trim_utf8(text, 8)
        self.assertEqual(trimmed, "汉汉")
        self.assertEqual(trim_utf8("abc", 10), "abc")
        self.assertEqual(trim_utf8("abc", 0), "")


if __name__ == "__main__":
    unittest.main()
