import contextlib
import importlib.util
import io
import re
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from parameterized import parameterized

_SPEC = importlib.util.spec_from_file_location(
    "check_media_tools",
    Path(__file__).parents[1] / "scripts" / "check_media_tools.py",
)
assert _SPEC is not None and _SPEC.loader is not None
checks = importlib.util.module_from_spec(_SPEC)
# Dataclasses resolve their annotations through sys.modules.
sys.modules[_SPEC.name] = checks
_SPEC.loader.exec_module(checks)


def _packets(count=60, rate=48000, start_ms=-21.0):
    return [
        checks.Packet(round(start_ms + index * 1024000 / rate), f"hash{index}",
                      1024 if index == 0 else 0, 576 if index == count - 1 else 0, str(index))
        for index in range(count)
    ]


class TestVerification(unittest.TestCase):
    def _assert_mismatch(self, where, verify, *args):
        with self.assertRaises(checks.Mismatch) as caught:
            verify(*args)
        self.assertEqual(caught.exception.where, where)
        return caught.exception

    def test_padding_is_only_accepted_on_the_outer_packets(self):
        packets = _packets()
        checks.verify_padding(packets, 1024, 576)
        self._assert_mismatch("packet 59", checks.verify_padding, packets, 1024, 0)
        packets[7] = replace(packets[7], discard=10)
        self._assert_mismatch("packet 7", checks.verify_padding, packets, 1024, 576)

    def test_control_requires_a_rejection_at_the_expected_place(self):
        def reject():
            raise checks.Mismatch("time", 1, 2, "packet 3")

        checks.require_rejection("shift", "packet 3", reject)
        with self.assertRaisesRegex(checks.Mismatch, "control: shift"):
            checks.require_rejection("shift", "packet 0", reject)
        with self.assertRaisesRegex(checks.Mismatch, "accepted"):
            checks.require_rejection("shift", "packet 3", lambda: None)


class TestCommand(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def _main(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = checks.main(["--work-dir", str(self.root), *args])
        return code, output.getvalue()

    @parameterized.expand([("mka",), ("mp4",)])
    def test_reports_a_decoder_that_exposes_priming(self, extension):
        # skip_manual returns all 25 access units on every FFmpeg version. The
        # declared padding is not under test, older readers describe it differently.
        def exposed(tools):
            name = f"aac_impulses.{extension}"
            shutil.copy(checks.STORED_MEDIA / name, tools.directory / name)
            exposing = checks.Toolbox(tools.paths, tools.directory, ["-flags2", "+skip_manual"])
            exposing.commands = tools.commands
            checks.verify_decoded_impulses(exposing, name, 0, 1024, 576)
            return "accepted"

        with patch.dict(checks.CASES, {"exposed": exposed}, clear=True):
            code, output = self._main()
        self.assertEqual(code, 1, output)
        self.assertIn("24000 samples expected and 25600 decoded", output)
        self.assertIn("first divergence: decoded frame 0", output)
        self.assertRegex(output, r"expected: 1024 samples at 0\.000 ms")
        self.assertRegex(output, r"observed: 1024 samples at -21\.\d+ ms")
        # The report identifies the binaries and repeats the exact commands on kept files.
        for tool in checks.TOOLS:
            self.assertRegex(output, rf"(?m)^{tool} +{re.escape(shutil.which(tool))}  {tool}.* v?\S*\d")
        self.assertRegex(output, r"ffmpeg\S* .*-flags2 \+skip_manual -i aac_impulses")
        self.assertRegex(output, r"Repeat the failed checks: .*--only exposed")
        kept, = self.root.iterdir()
        self.assertIn(f"Files kept in {kept}", output)
        self.assertTrue((kept / "exposed" / f"aac_impulses.{extension}").is_file())

    def test_unreadable_output_fails_one_case_and_continues(self):
        def broken(tools):
            return tools.missing_attribute

        with patch.dict(checks.CASES, {"broken": broken, "good": lambda tools: "fine"}, clear=True):
            code, output = self._main()
        self.assertEqual(code, 1)
        self.assertIn("AttributeError", output)
        self.assertRegex(output, r"(?m)^ok .*good  fine$")
        self.assertIn("1 of 2 checks passed", output)

    def test_success_removes_its_files_unless_asked_to_keep_them(self):
        with patch.dict(checks.CASES, {"good": lambda tools: "fine"}, clear=True):
            self.assertEqual(self._main()[0], 0)
            self.assertEqual(list(self.root.iterdir()), [])
            self.assertEqual(self._main("--keep")[0], 0)
            self.assertEqual(len(list(self.root.iterdir())), 1)

    def test_missing_binary_stops_before_any_check(self):
        code, output = self._main("--ffmpeg", str(self.root / "no-ffmpeg"))
        self.assertEqual(code, 2)
        self.assertIn("no-ffmpeg not found", output)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_unknown_case_name_is_an_error(self):
        with self.assertRaises(SystemExit) as caught:
            self._main("--only", "no such case")
        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
