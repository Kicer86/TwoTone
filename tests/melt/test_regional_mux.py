import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from parameterized import parameterized
from scipy.io import wavfile

from melt.helpers import FFPROBE, MeltComponentFactories, decoded_sample_times_ms
from twotone.tools.melt.melt_common import AttachmentRef, AudioStreamRef, MeltInputFiles, SubtitleStreamRef, VideoStreamRef
from twotone.tools.melt.melt_plan import MeltGroupPlan, MeltTitlePlan
from twotone.tools.melt.melt_performer import _PreparedStreams, _StreamEntry
from twotone.tools.melt.regional_output import _chapter_times, verify_regional_output
from twotone.tools.melt.source_aligner import AlignmentGroup
from twotone.tools.utils import process_utils, video_utils


def film_pictures():
    """150 distinct pictures and a 10-picture insertion, with hard scene cuts for discovery."""
    rng = np.random.default_rng(433)
    frames = [cv2.resize(rng.integers(0, 256, (45, 80), dtype=np.uint8),
                         (320, 180), interpolation=cv2.INTER_NEAREST) for _ in range(160)]
    return [frames[i - i % 2] if i % 20 < 4 else f for i, f in enumerate(frames)]


class RegionalMuxTest(MeltComponentFactories, unittest.TestCase):
    @parameterized.expand([
        ("tail_one_frame", 0, 1), ("tail_three_frames", 0, 3), ("head_two_frames", 50, 2), ("equal_tail", 0, 0),
    ])
    def test_shared_black_of_different_length_keeps_the_region_offset(self, _case, head, missing):
        aligner = self._make_source_aligner()
        root = Path(aligner.workspace.root)
        frames = film_pictures()
        black = np.zeros((180, 320), dtype=np.uint8)
        tail = 0 if head else 50
        base_pictures = [black] * head + frames[:150] + [black] * tail
        inserted = frames[:75] + frames[150:] + frames[75:150]
        source_pictures = [black] * (head - missing if head else 0) + inserted + [black] * (tail - missing if tail else 0)
        paths = []
        for name, pictures in (("base", base_pictures), ("source", source_pictures)):
            path = str(root / (name + ".avi"))
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), 25, (320, 180), False)
            self.assertTrue(writer.isOpened())
            for image in pictures:
                writer.write(image)
            writer.release()
            paths.append(path)
        base, source = paths
        group = AlignmentGroup(
            file_ids={base: 1, source: 2}, base_video=VideoStreamRef(base, 0, 0, None), base_audio=None,
            base_duration_ms=len(base_pictures) * 40, files_details={}, alignment_paths=frozenset({source}),
        )
        aligner._align_source(group, source, consumer="subtitle")
        first, last = group.placements[source].regions
        cut = head + 75
        shift = -missing if head else 0
        self.assertEqual((first.base_end, first.source_end), (cut * 40, (cut + shift) * 40))
        self.assertEqual((last.base_start, last.source_start), (cut * 40, (cut + shift + 10) * 40))
        # Only the shorter black run is shared, on the offset of its region.
        self.assertEqual((first.base_start, first.source_start), (missing * 40, 0) if head else (0, 0))
        self.assertLessEqual(abs(last.source_end - len(source_pictures) * 40), 40)
        self.assertEqual(last.source_end - last.base_end, last.source_start - last.base_start)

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
        for language in ("en", "en_US"):
            # MKVToolNix 71 on Windows advertises "en". Unix builds use "en_US".
            languages = process_utils.ProcessResult(0, f"  {language} (English)\n  pl_PL (Polish)\n", "")
            with self.subTest(language=language), \
                 patch.object(performer, "_prepare_stream_entries", return_value=prepared), \
                 patch.object(process_utils, "start_process", side_effect=[languages, status]) as run:
                with self.assertRaisesRegex(RuntimeError, "damaged input"):
                    performer.process_duplicates([MeltTitlePlan("test", (group,))])
                self.assertEqual(run.call_args_list[0].args, ("mkvmerge", ["--ui-language", "list"]))
                args = run.call_args.args[1]
                self.assertEqual(args[args.index("--ui-language") + 1], language)

        details[paths[0]]["tracks"]["audio"][0]["uid"] = 12345
        with self.assertRaisesRegex(RuntimeError, "Unexpected selected track"):
            verify_regional_output(output, group, entries, None, performer.timeline, None, None, 0)

    @parameterized.expand([("source_only", False), ("base_only", True)])
    def test_intermission_and_split_text_before_publication(self, _case, reverse):
        performer = self._make_performer()
        root = Path(performer.workspace.root)
        frames = film_pictures()
        cv2.imwrite(str(root / "cover.png"), frames[0])
        (root / "chapters.txt").write_text(";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=500\nEND=6000\ntitle=One\n")
        (root / "source.srt").write_text(
            "1\n00:00:02,800 --> 00:00:03,600\nCrossing\n\n"
            "2\n00:00:03,100 --> 00:00:03,200\nRemoved\n\n"
            "3\n00:00:04,000 --> 00:00:04,500\nAfter\n"
        )

        def media(name, pictures, extra):
            video = str(root / (name + ".avi"))
            writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"FFV1"), 25, (320, 180), False)
            self.assertTrue(writer.isOpened())
            for image in pictures:
                writer.write(image)
            writer.release()
            pcm = np.zeros(48000 * len(pictures) // 25, dtype=np.int16)
            for ms in (2900, 3200, 3500):
                pcm[ms * 48] = 30000
            wavfile.write(video + ".wav", 48000, pcm)
            path = str(root / (name + ".mkv"))
            subprocess.run([
                "ffmpeg", "-v", "error", "-i", video, "-i", video + ".wav",
                *extra, "-c:v", "copy", "-c:a", "flac", path,
            ], check=True)
            return path

        short = frames[:150]
        long = frames[:75] + frames[150:] + frames[75:150]
        base = media("base", long if reverse else short, [
            "-i", str(root / "chapters.txt"), "-map_chapters", "2", "-attach", str(root / "cover.png"),
            # FFmpeg can retain the full Windows path, which mkvmerge strips on remux.
            "-metadata:s:t", "filename=cover.png", "-metadata:s:t", "mimetype=image/png",
        ])
        source = media("source", short if reverse else long, ["-i", str(root / "source.srt")])
        details = {}
        for path in (base, source):
            raw = video_utils.get_video_full_info_mkvmerge(path)
            details[path] = video_utils.normalize_mkvmerge_data(raw, probe_info=video_utils.get_video_full_info(path))
            details[path]["chapters"] = raw.get("chapters", [])
        video = (VideoStreamRef(base, 0, 0, None),)
        audio = (AudioStreamRef(base, 1, 1, "eng"), AudioStreamRef(source, 1, 1, "pol"))
        subtitles = (SubtitleStreamRef(source, 2, 2, "pol"),)
        performer.timeline.set_input_file_ids({base: 1, source: 2})
        prep = performer.timeline.plan_preparation(video, audio, subtitles, {source}, base)
        group = MeltGroupPlan(
            input_files=MeltInputFiles([base, source]), video_streams=video, audio_streams=audio,
            subtitle_streams=subtitles, alignment_paths=(source,), files_details=details,
            preparation=prep, chapter_source=base, attachments=(AttachmentRef(base, 1),),
        )
        plan = [MeltTitlePlan("test", (group,))]
        output = Path(performer.output_dir) / "test" / "output.mkv"
        performer.process_duplicates(plan)

        data = video_utils.get_video_full_info_mkvmerge(str(output))
        self.assertEqual(len(data["attachments"]), 1)
        self.assertEqual(data["attachments"][0]["file_name"], "cover.png")
        self.assertEqual(data["chapters"][0]["num_entries"], 1)
        self.assertEqual([(t["properties"]["language"], t["properties"]["default_track"])
                          for t in data["tracks"][1:]], [("eng", True), ("pol", False), ("pol", False)])
        cues = json.loads(subprocess.check_output([
            *FFPROBE, "-v", "error", "-select_streams", "s:0", "-show_packets", "-of", "json", str(output),
        ]))["packets"]
        if reverse:
            expected_cues = [(2800, 200), (3400, 600), (3500, 100), (4400, 500)]
            expected_peaks = (2900, 3600, 3900)
        else:
            expected_cues = [(2800, 200), (3000, 200), (3600, 500)]
            expected_peaks = (2900, 3100)
        self.assertEqual([(cue["pts"], cue["duration"]) for cue in cues], expected_cues)
        audio_data = np.frombuffer(subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(output), "-map", "0:a:1", "-f", "f32le", "-",
        ]), dtype="<f4")
        times = decoded_sample_times_ms(str(output), 1, 48000, len(audio_data))
        peaks = times[np.abs(audio_data) > 0.1]
        self.assertTrue(all(np.min(abs(peaks - pos)) <= 1 for pos in expected_peaks))
        self.assertTrue(all(min(abs(p - pos) for pos in expected_peaks) <= 1 for p in peaks))

        # A mux can have the correct duration and counts but misplaced
        # chapters or audio. Do not replace the existing verified file.
        original = output.read_bytes()
        build = performer.build_mkvmerge_args

        def shifted(*args, **kwargs):
            options = build(*args, **kwargs)
            if reverse:
                index = options.index("--chapters")
                options[index:index] = ["--chapter-sync", "120"]
            else:
                index = next(i for i, value in enumerate(options) if value.endswith(".mka"))
                options[index:index] = ["--sync", "0:120"]
            return options

        with patch.object(performer, "build_mkvmerge_args", side_effect=shifted), \
             self.assertRaisesRegex(RuntimeError, "chapter placement" if reverse else "audio placement"):
            performer.process_duplicates(plan)
        self.assertEqual(output.read_bytes(), original)
