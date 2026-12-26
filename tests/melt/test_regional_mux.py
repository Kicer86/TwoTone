import subprocess
import unittest
from pathlib import Path

from melt.helpers import MeltComponentFactories
from twotone.tools.melt.regional_output import _chapter_times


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
