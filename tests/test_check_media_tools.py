import contextlib
import importlib.util
import io
import re
import shutil
import sys
import tempfile
import unittest
import zlib
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock, patch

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

    def test_remux_accepts_one_millisecond_and_reports_the_first_larger_error(self):
        source = _packets()
        output = [replace(packet, pts_ms=packet.pts_ms + 137) for packet in source]
        self.assertEqual(checks.verify_remux(source, output, 137), 0)
        output[30] = replace(output[30], pts_ms=output[30].pts_ms + 1)
        self.assertEqual(checks.verify_remux(source, output, 137), 1)
        for index in (40, 50):
            output[index] = replace(output[index], pts_ms=output[index].pts_ms + 2)
        self._assert_mismatch("packet 40", checks.verify_remux, source, output, 137)

    @parameterized.expand([
        ("payload", {"payload": "other"}),
        ("skip", {"skip": 1024}),
        ("discard", {"discard": 576}),
        ("unknown_time", {"pts_ms": None}),
    ])
    def test_remux_rejects_altered_packet(self, _name, change):
        source = _packets()
        output = [*source[:20], replace(source[20], **change), *source[21:]]
        self._assert_mismatch("packet 20", checks.verify_remux, source, output, 0)

    def test_remux_rejects_missing_packet(self):
        source = _packets()
        self._assert_mismatch("packet 59", checks.verify_remux, source, source[:-1], 0)

    def test_empty_packet_reports_cannot_confirm_audio_properties(self):
        self._assert_mismatch("packet 0", checks.verify_padding, [], 1024, 576)
        self._assert_mismatch("packet 0", checks.verify_remux, [], [], 137)
        self._assert_mismatch("packet 0", checks.verify_packet_clock, [], 48000)

    @parameterized.expand([(44100,), (48000,), (96000,)])
    def test_packet_clock_separates_rounding_from_one_missing_packet(self, rate):
        packets = _packets(rate=rate)
        self.assertLessEqual(checks.verify_packet_clock(packets, rate), 1)
        error = self._assert_mismatch(
            "packet 40", checks.verify_packet_clock, packets[:40] + packets[41:], rate,
        )
        expected, observed = (float(value.split()[0]) for value in (error.expected, error.observed))
        self.assertAlmostEqual(observed - expected, 1024000 / rate, delta=1)

    def test_padding_is_only_accepted_on_the_outer_packets(self):
        packets = _packets()
        checks.verify_padding(packets, 1024, 576)
        self._assert_mismatch("packet 59", checks.verify_padding, packets, 1024, 0)
        packets[7] = replace(packets[7], discard=10)
        self._assert_mismatch("packet 7", checks.verify_padding, packets, 1024, 576)

    def test_pictures_report_the_first_wrong_time_or_content(self):
        pictures = [checks.Picture(index, Fraction(index * 40), f"hash{index}") for index in range(5)]
        checks.verify_pictures(pictures, list(pictures))
        late = [replace(picture, number=picture.number + 1) for picture in pictures]
        self._assert_mismatch("picture 0", checks.verify_pictures, pictures, late)
        moved = [*pictures[:3], replace(pictures[3], pts_ms=Fraction(121)), pictures[4]]
        self._assert_mismatch("picture 3", checks.verify_pictures, pictures, moved)
        self._assert_mismatch("picture 4", checks.verify_pictures, pictures, pictures[:4])

    def test_control_requires_a_rejection_at_the_expected_place(self):
        def reject():
            raise checks.Mismatch("time", 1, 2, "packet 3")

        confirm = Mock()
        checks.require_rejection("shift", "packet 3", reject, confirm=confirm)
        confirm.assert_called_once_with()
        with self.assertRaisesRegex(checks.Mismatch, "control: shift"):
            checks.require_rejection("shift", "packet 0", reject, confirm=confirm)
        with self.assertRaisesRegex(checks.Mismatch, "accepted"):
            checks.require_rejection("shift", "packet 3", lambda: None, confirm=confirm)

    @parameterized.expand([("missing_pts", None), ("two_packets", 43), ("negative", -21)])
    def test_gap_control_requires_one_positive_access_unit(self, _name, delta):
        source = _packets()
        gap = [*source[:40], *source[41:]]
        gap[40] = replace(gap[40], pts_ms=None if delta is None else source[40].pts_ms + delta)
        with patch.object(checks, "read_packets", side_effect=[source, source, gap, gap]):
            with self.assertRaises(checks.Mismatch):
                checks.check_packet_gap(Mock(), 48000)

    @parameterized.expand([("wrong_payload", {"payload": "wrong"}), ("extra_ms", {"pts_ms": -21 + 140})])
    def test_shift_control_requires_exactly_two_extra_milliseconds(self, _name, change):
        source = _packets()
        shifted = [replace(packet, pts_ms=packet.pts_ms + 139) for packet in source]
        shifted[0] = replace(shifted[0], **change)
        with patch.object(checks, "read_packets", side_effect=[source, shifted]):
            with self.assertRaises(checks.Mismatch):
                checks.check_shifted_remux_control(Mock())

    @parameterized.expand([("empty",), ("wrong_time",), ("wrong_picture",)])
    def test_late_control_requires_following_pictures_at_original_times(self, error):
        pictures = [checks.Picture(i, Fraction(i * 40), f"hash{i}") for i in range(100)]
        bounded = [pictures[48], *pictures[69:74]]
        late = [replace(pic, pts_ms=pic.pts_ms - 40) for pic in [pictures[48], *pictures[70:75]]]
        if error == "empty":
            late = late[:1]
        elif error == "wrong_time":
            late[1] = pictures[70]
        else:
            late[1] = replace(pictures[71], pts_ms=pictures[69].pts_ms)
        with patch.object(checks, "_extract", side_effect=[pictures, bounded, late]):
            with self.assertRaises(checks.Mismatch):
                checks.check_extraction(Mock(), "mkv")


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

    def test_windows_probe_uses_avio_for_json(self):
        tools = checks.Toolbox({"ffprobe": "ffprobe.exe"}, self.root)
        with patch.object(checks.os, "name", "nt"), \
             patch.object(checks.subprocess, "run", return_value=Mock(returncode=0, stdout=b'{"packets": []}')):
            tools.probe("input.mkv", "packets", "packet=pts")
        command, = tools.commands
        self.assertIn("-o", command)
        self.assertEqual(command[command.index("-o") + 1], "pipe:1")

    @parameterized.expand([
        ("sequential", (), [0, 1], [0, 2], 1),
        ("seek_origin", ("-ss", "2.76"), [48, 69], [1, 21], 0),
        ("seek_target", ("-ss", "2.76"), [48, 69], [0, 20], 1),
    ])
    def test_correct_images_and_times_cannot_hide_wrong_input_ordinals(self, _name, seek, numbers, ordinals, wrong):
        tools = checks.Toolbox({}, self.root)

        def decode(*args):
            fmt = args[args.index("-stats_enc_pre_fmt:v:0") + 1]
            stats = [fmt.format(ni=ordinal, pts=number * 40, tb="1/1000")
                     for number, ordinal in zip(numbers, ordinals)]
            (self.root / "pictures.txt").write_text("\n".join(stats))
            return b"".join(
                b"".join(bytes([255 if number & (1 << bit) else 0]) * 16 for bit in range(8)) * 64
                for number in numbers
            )

        with patch.object(tools, "ffmpeg", side_effect=decode):
            with self.assertRaisesRegex(checks.Mismatch, "input ordinal") as failure:
                checks._extract(tools, "numbered.mkv", "null", *seek)
            self.assertEqual(failure.exception.where, f"picture {wrong}")

    def test_removing_discard_padding_preserves_a_valid_cluster_checksum(self):
        original = (checks.STORED_MEDIA / "aac_impulses.mka").read_bytes()
        data = checks._without_discard_padding(original)
        self.assertEqual(len(data), len(original))
        self.assertNotIn(bytes.fromhex("75a28400b71b00"), data)
        # Cues follow the cluster in the stored file.
        cluster = data[data.index(bytes.fromhex("1f43b675")) + 6:data.rindex(bytes.fromhex("1c53bb6b"))]
        self.assertEqual(cluster[:2], b"\xbf\x84")
        self.assertEqual(int.from_bytes(cluster[2:6], "little"), zlib.crc32(cluster[6:]))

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
