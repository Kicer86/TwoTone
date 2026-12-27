import importlib.util
import io
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from common import FileCache, run_ffmpeg

_SPEC = importlib.util.spec_from_file_location("ci_ffmpeg", Path(__file__).parents[1] / "scripts" / "ci_ffmpeg.py")
assert _SPEC is not None and _SPEC.loader is not None
ci = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ci)


class TestRelease(unittest.TestCase):
    def test_selects_numerically_latest_stable_source_archive(self):
        index = "".join(f'<a href="ffmpeg-{name}">source</a>' for name in (
            "9.1.tar.xz", "9.10.2.tar.xz", "9.9.9.tar.xz", "10.0-rc1.tar.xz",
            "10.0.tar.xz.asc", "snapshot.tar.xz", "8.1.12.tar.xz",
        ))
        self.assertEqual(ci.latest_release(index), "9.10.2")
        self.assertEqual(ci.latest_release('<a href="ffmpeg-9.1.tar.xz">'), "9.1.0")

    def test_missing_or_stale_index_cannot_select_an_older_build(self):
        for index in ("", '<a href="ffmpeg-9.0.4.tar.xz">'):
            with self.subTest(index=index), self.assertRaises(RuntimeError):
                ci.latest_release(index)


class TestToolchain(unittest.TestCase):
    def test_rejects_mixed_versions_development_and_path_fallback(self):
        directory = Path.cwd()
        for version in ("9.0", "9.1.1", "N-12345-gabcdef", "9.1-20-gabc", "unknown"):
            with self.subTest(version=version), self.assertRaisesRegex(RuntimeError, "ffprobe"):
                ci.check_version("ffprobe", directory / "ffprobe", directory, f"ffprobe version {version}", "9.1.0")
        with self.assertRaisesRegex(RuntimeError, "ffmpeg"):
            ci.check_version("ffmpeg", directory / "system/ffmpeg", directory, "ffmpeg version 9.1", "9.1.0")
        for version in ("9.1", "n9.1", "9.1.0"):
            ci.check_version("ffmpeg", directory / "ffmpeg", directory, f"ffmpeg version {version} Copyright", "9.1.0")

    def test_capabilities_require_exact_names_in_the_correct_column(self):
        listing = " V....D libx264rgb  libx264\n A..... aac  AAC\n"
        with self.assertRaisesRegex(RuntimeError, "libx264"):
            ci.check_features("encoders", listing, {"libx264", "aac"})
        with self.assertRaisesRegex(RuntimeError, "framemd5"):
            ci.check_features("muxers", "  E  md5  MD5\n", {"framemd5"})
        ci.check_features("muxers", "  E  matroska  Matroska\n", {"matroska"})

    def test_matroska_listing_alone_cannot_confirm_mka_output(self):
        def listing(command, **kwargs):
            tool, option = command[0], command[-1]
            if option == "-version":
                return f"{Path(tool).name} version 9.1"
            return "\n".join(f" E {name} example" for name in ci.FEATURES[option[1:]])

        with (
            patch("builtins.print"),
            patch("shutil.which", side_effect=lambda name: str(Path.cwd() / name)),
            patch("subprocess.check_output", side_effect=listing),
            patch("subprocess.run", side_effect=subprocess.CalledProcessError(1, ["ffmpeg"])) as run,
            self.assertRaises(subprocess.CalledProcessError),
        ):
            ci.verify("9.1.0", Path.cwd())
        self.assertEqual(Path(run.call_args.args[0][-1]).suffix, ".mka")

    def test_fixture_cache_reuses_only_the_current_toolchain(self):
        with tempfile.TemporaryDirectory() as tmp, patch("common.user_cache_dir", return_value=tmp):
            generate = Mock(side_effect=lambda path: path.write_bytes(b"fixture"))
            paths = []
            for build in ("9.1", "9.1", "9.2"):
                with patch.dict(os.environ, TWOTONE_TEST_CACHE_DIR=str(Path(tmp) / build)):
                    paths.append(FileCache("TwoToneTests").get_or_generate("video", "1", "mkv", generate))
            self.assertEqual(paths[0], paths[1])
            self.assertNotEqual(paths[0], paths[2])
            self.assertEqual(generate.call_count, 2)

    def test_only_cached_fixtures_report_encoder_settings(self):
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "fixtures"
            with (
                patch.dict(os.environ, TWOTONE_TEST_CACHE_DIR=str(cache)),
                patch("common.process_utils.start_process", return_value=Mock(returncode=0, stderr="threads=4")),
                redirect_stdout(output),
            ):
                run_ffmpeg(["-c:v", "libx264", str(cache / "TwoToneTests" / "sample.mp4")])
                for track in (0, 1):
                    run_ffmpeg(["-c:a", "pcm_s16le", str(Path(tmp) / f"track_{track}.wav")])
        self.assertEqual(output.getvalue().splitlines(), ["Fixture sample.mp4: -c:v libx264 threads=4"])
