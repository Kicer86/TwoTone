import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from melt.helpers import MeltComponentFactories
from twotone.tools.melt.melt_common import MeltInputFiles
from twotone.tools.melt.melt_plan import MeltGroupPlan, MeltTitlePlan
from twotone.tools.melt.melt_performer import _PreparedStreams, _StreamEntry
from twotone.tools.melt.regional_output import _chapter_times, verify_regional_output
from twotone.tools.utils import process_utils, video_utils


class RegionalMuxTest(MeltComponentFactories, unittest.TestCase):
    def test_expected_chapters_are_clamped_like_mkvmerge(self):
        root = Path(self._make_performer().workspace.root)
        (root / "cue.srt").write_text("1\n00:00:01,000 --> 00:00:09,000\nText\n")
        atoms = "".join(
            f"<ChapterAtom><ChapterTimeStart>{start}</ChapterTimeStart><ChapterTimeEnd>{end}</ChapterTimeEnd></ChapterAtom>"
            for start, end in (("00:00:00.000", "00:00:00.100"), ("00:00:00.100", "00:00:05.000"))
        )
        chapters = str(root / "chapters.xml")
        Path(chapters).write_text(f"<?xml version='1.0'?><Chapters><EditionEntry>{atoms}</EditionEntry></Chapters>")
        for shift in (-120, 0, 120):
            with self.subTest(shift=shift):
                output, extracted = str(root / f"{shift}.mkv"), str(root / f"{shift}.xml")
                subprocess.run(["mkvmerge", "-q", "-o", output, "--chapter-sync", str(shift),
                                "--chapters", chapters, str(root / "cue.srt")], check=True)
                subprocess.run(["mkvextract", "-q", output, "chapters", extracted], check=True)
                self.assertEqual(_chapter_times(chapters, shift), _chapter_times(extracted, 0))

    def test_a_uid_shared_by_two_inputs_may_change_but_a_unique_one_may_not(self):
        performer = self._make_performer()
        root = Path(performer.workspace.root)
        paths = [str(root / name) for name in ("one.mkv", "two.mkv")]
        for path in paths:
            # Bit-exact Matroska numbers its track UIDs from one.
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=1", "-fflags", "+bitexact",
                            "-c:a", "flac", path], check=True)
        subtitle = root / "aligned.srt"
        subtitle.write_text("1\n00:00:00,100 --> 00:00:00,500\nText\n")
        details = {path: video_utils.normalize_mkvmerge_data(
            video_utils.get_video_full_info_mkvmerge(path), probe_info=video_utils.get_video_full_info(path),
        ) for path in paths}
        entries = [_StreamEntry("audio", 0, path, None) for path in paths]
        group = MeltGroupPlan(input_files=MeltInputFiles(paths), files_details=details)
        entries.append(_StreamEntry("subtitle", 0, str(subtitle), "pol", regional=True))
        prepared = _PreparedStreams(entries, {entry.path for entry in entries})
        with patch.object(performer, "_prepare_stream_entries", return_value=prepared):
            performer.process_duplicates([MeltTitlePlan("test", (group,))])
        output = str(Path(performer.output_dir) / "test" / "output.mkv")
        uids = [t["properties"]["uid"] for t in video_utils.get_video_full_info_mkvmerge(output)["tracks"]]
        self.assertIn(1, uids[:2])
        self.assertEqual(len(set(uids)), 3)
        # A second, unrelated warning must still stop publication.
        warning = ("Warning: 'two.mkv': Could not keep a track's UID 1 because it is already allocated "
                   "for another track. A new random UID will be allocated automatically.")
        status = process_utils.ProcessResult(1, warning + "\nWarning: damaged input", "")
        with patch.object(performer, "_prepare_stream_entries", return_value=prepared), \
             patch.object(process_utils, "start_process", return_value=status), \
             self.assertRaisesRegex(RuntimeError, "damaged input"):
            performer.process_duplicates([MeltTitlePlan("test", (group,))])

        details[paths[0]]["tracks"]["audio"][0]["uid"] = 12345
        with self.assertRaisesRegex(RuntimeError, "Unexpected selected track"):
            verify_regional_output(output, group, entries, None, performer.timeline, None, None, 0)
