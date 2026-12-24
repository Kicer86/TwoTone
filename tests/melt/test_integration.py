
import os
import unittest

import pysubs2

from twotone.tools.utils import generic_utils, video_utils
from twotone.tools.melt.static_source import StaticSource
from common import (
    add_test_media,
    add_to_test_dir,
    build_test_video,
    hashes,
    list_files,
    run_ffmpeg,
    run_twotone,
    write_srt_subtitle,
)
from melt.helpers import (
    MeltTestBase,
    analyze_duplicates_helper,
    process_duplicates_helper,
)


class MeltIntegrationTest(MeltTestBase):

    def test_same_length_unrelated_videos_are_not_melted(self):
        """Equal durations alone must not make two unrelated videos mergeable."""
        def create_video(name, video_filter, frequency):
            path = os.path.join(self.wd.path, name)
            run_ffmpeg([
                "-f", "lavfi", "-i", video_filter,
                "-f", "lavfi", "-i", f"sine=frequency={frequency}:sample_rate=44100:d=6",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                "-shortest", path,
            ], expected_path=path)
            return path

        file1 = create_video("testsrc.mkv", "testsrc2=s=640x480:r=25:d=6", 440)
        file2 = create_video("bars.mkv", "smptebars=s=640x480:r=25:d=6", 880)
        self.assertEqual(video_utils.get_video_duration(file1), video_utils.get_video_duration(file2))

        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        duplicates.add_entry("Unrelated", file1)
        duplicates.add_entry("Unrelated", file2)
        duplicates.add_metadata(file1, "audio_lang", "eng")
        duplicates.add_metadata(file2, "audio_lang", "pol")

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        plan = analyze_duplicates_helper(self.logger.getChild("Melter"), duplicates, self.workspace)
        process_duplicates_helper(self.logger.getChild("Melter"), interruption, self.workspace, output_dir, plan)

        self.assertEqual(hashes(output_dir), {})

    def test_same_length_intro_outro_offset_requires_video_timeline_mismatch(self):
        """Equal total duration may still hide divergent intro and outro content."""
        file1 = add_to_test_dir(self.wd.path, self.edge_fixtures["diff_intro_same"][0])
        file2 = add_to_test_dir(self.wd.path, self.edge_fixtures["diff_outro"][0])
        self.assertEqual(video_utils.get_video_duration(file1), video_utils.get_video_duration(file2))

        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        duplicates.add_entry("Offset", file1)
        duplicates.add_entry("Offset", file2)
        duplicates.add_metadata(file1, "audio_lang", "eng")
        duplicates.add_metadata(file2, "audio_lang", "pol")

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        logger = self.logger.getChild("Melter")
        plan = analyze_duplicates_helper(logger, duplicates, self.workspace)
        process_duplicates_helper(logger, interruption, self.workspace, output_dir, plan)
        self.assertEqual(hashes(output_dir), {})

        plan = analyze_duplicates_helper(
            logger,
            duplicates,
            self.workspace,
            allow_video_timeline_mismatch=True,
        )
        process_duplicates_helper(logger, interruption, self.workspace, output_dir, plan)
        self.assertEqual(len(hashes(output_dir)), 1)

    def test_simple_duplicate_detection(self):
        def dicts_equal_skip_key(d1, d2, skip_keys):
            if isinstance(d1, dict) and isinstance(d2, dict):
                if set(d1) != set(d2):
                    return False
                return all(
                    k in skip_keys or dicts_equal_skip_key(v1, d2[k], skip_keys)
                    for k, v1 in d1.items()
                )
            elif isinstance(d1, list) and isinstance(d2, list):
                if len(d1) != len(d2):
                    return False
                return all(
                    dicts_equal_skip_key(i1, i2, skip_keys)
                    for i1, i2 in zip(d1, d2)
                )
            else:
                return d1 == d2

        file1 = add_test_media("Grass - 66810.mp4", self.wd.path, suffixes = ["v1"])[0]
        file2 = add_test_media("Grass - 66810.mp4", self.wd.path, suffixes = ["v2"])[0]

        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        duplicates.add_entry("Grass", file1)
        duplicates.add_entry("Grass", file2)

        input_file_hashes = hashes(self.wd.path)
        self.assertEqual(len(input_file_hashes), 2)

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        logger = self.logger.getChild("Melter")
        plan = analyze_duplicates_helper(logger, duplicates, self.workspace)
        process_duplicates_helper(logger, interruption, self.workspace, output_dir, plan)

        # expect output to be equal (in terms of streams count and type) as input file
        output_file_hash = hashes(output_dir)
        self.assertEqual(len(output_file_hash), 1)

        # check if file was not altered
        input_file_data = video_utils.get_video_data(file1)
        output_file = next(iter(output_file_hash))
        output_file_data = video_utils.get_video_data(output_file)
        self.assertTrue(dicts_equal_skip_key(input_file_data, output_file_data, {"length", "fps"})) # melt changes container so fps and length may change slightly


    def test_dry_run_is_being_respected(self):
        file1 = add_test_media("Grass - 66810.mp4", self.wd.path, suffixes = ["v1"])[0]
        file2 = add_test_media("Grass - 66810.mp4", self.wd.path, suffixes = ["v2"])[0]

        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        duplicates.add_entry("Grass", file1)
        duplicates.add_entry("Grass", file2)

        input_file_hashes = hashes(self.wd.path)
        self.assertEqual(len(input_file_hashes), 2)

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        logger = self.logger.getChild("Melter")
        # Dry run: only prepare plan, do not execute
        _ = analyze_duplicates_helper(logger, duplicates, self.workspace)

        # expect output to be empty
        output_file_hash = hashes(output_dir)
        self.assertEqual(len(output_file_hash), 0)

    def test_inputs_are_kept_by_default(self):
        file1 = add_test_media("Grass - 66810.mp4", self.wd.path, suffixes=["r1"])[0]
        file2 = add_test_media("Grass - 66810.mp4", self.wd.path, suffixes=["r2"])[0]

        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        duplicates.add_entry("Grass", file1)
        duplicates.add_entry("Grass", file2)

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        logger = self.logger.getChild("Melter")
        plan = analyze_duplicates_helper(logger, duplicates, self.workspace)
        process_duplicates_helper(logger, interruption, self.workspace, output_dir, plan)

        self.assertTrue(os.path.exists(file1))
        self.assertTrue(os.path.exists(file2))
        self.assertEqual(len(hashes(output_dir)), 1)


    def test_skip_on_length_mismatch(self):
        file1 = add_test_media("DSC_8073.MP4", self.wd.path)[0]
        file2 = add_test_media("moon.mp4", self.wd.path)[0]

        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        duplicates.add_entry("Video", file1)
        duplicates.add_entry("Video", file2)
        duplicates.add_metadata(file1, "audio_lang", "eng")
        duplicates.add_metadata(file2, "audio_lang", "de")

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        logger = self.logger.getChild("Melter")
        plan = analyze_duplicates_helper(logger, duplicates, self.workspace)
        process_duplicates_helper(logger, interruption, self.workspace, output_dir, plan)

        output_file_hash = hashes(output_dir)
        self.assertEqual(len(output_file_hash), 0)

    def _vhs_inputs(self):
        # The original stream-copy concatenation has overlapping AAC packets
        # at the joins. Keep both video streams intact and supply one continuous
        # audio timeline for the successful mux tests.
        source = os.path.join(self.wd.path, "continuous.mp4")
        run_ffmpeg([
            "-i", self.sample_video_file, "-c:v", "copy", "-af", "aresample=async=1:first_pts=0",
            "-c:a", "aac", source,
        ], expected_path=source)
        return source, add_to_test_dir(self.wd.path, self.sample_vhs_video_file)

    def _black_intro_inputs(self):
        return tuple(add_to_test_dir(self.wd.path, path) for path in self.edge_fixtures["black_intro_same"])

    def test_allow_video_timeline_mismatch(self):
        self._allow_video_timeline_mismatch(*self._black_intro_inputs())

    def test_allow_video_timeline_mismatch_vhs(self):
        self._allow_video_timeline_mismatch(*self._vhs_inputs())

    def _allow_video_timeline_mismatch(self, file1, file2):
        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        duplicates.add_entry("Video", file1)
        duplicates.add_entry("Video", file2)
        duplicates.add_metadata(file1, "audio_lang", "eng")
        duplicates.add_metadata(file2, "audio_lang", "de")

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        logger = self.logger.getChild("Melter")
        plan = analyze_duplicates_helper(
            logger,
            duplicates,
            self.workspace,
            allow_video_timeline_mismatch=True,
        )
        process_duplicates_helper(logger, interruption, self.workspace, output_dir, plan)

        output_file_hash = hashes(output_dir)
        self.assertEqual(len(output_file_hash), 1)

        output_file = next(iter(output_file_hash))
        output_file_data = video_utils.get_video_data_mkvmerge(output_file)
        self.assertEqual(len(output_file_data["tracks"]["audio"]), 2)

    def test_allow_video_timeline_mismatch_retimes_subtitles(self):
        base_source, subtitle_source = self.edge_fixtures["diff_intro_diff"]
        base_file = add_to_test_dir(self.wd.path, base_source)
        subtitle_video = os.path.join(self.wd.path, "subtitle-source.mkv")
        subtitle_path = os.path.join(self.wd.path, "source.srt")
        write_srt_subtitle(subtitle_path, [(8000, 9000, "Shared dialogue")])
        run_ffmpeg(
            [
                "-y",
                "-i", subtitle_source,
                "-i", subtitle_path,
                "-map", "0",
                "-map", "1",
                "-c", "copy",
                subtitle_video,
            ],
            expected_path=subtitle_video,
        )

        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        duplicates.add_entry("Video", base_file)
        duplicates.add_entry("Video", subtitle_video)
        duplicates.add_metadata(base_file, "use_video", True)
        duplicates.add_metadata(base_file, "audio_lang", "eng")
        duplicates.add_metadata(subtitle_video, "audio_lang", "pol")
        duplicates.add_metadata(subtitle_video, "subtitle_lang", "pol")

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)
        logger = self.logger.getChild("Melter")
        plan = analyze_duplicates_helper(
            logger,
            duplicates,
            self.workspace,
            allow_video_timeline_mismatch=True,
        )
        process_duplicates_helper(
            logger,
            interruption,
            self.workspace,
            output_dir,
            plan,
        )

        output_file = next(iter(hashes(output_dir)))
        extracted_path = os.path.join(self.wd.path, "aligned.srt")
        run_ffmpeg(
            [
                "-y",
                "-i", output_file,
                "-map", "0:s:0",
                extracted_path,
            ],
            expected_path=extracted_path,
        )
        subtitles = pysubs2.load(extracted_path)

        self.assertEqual(len(subtitles), 1)
        self.assertEqual(subtitles[0].text, "Shared dialogue")
        self.assertAlmostEqual(subtitles[0].start, 5090, delta=150)
        self.assertAlmostEqual(subtitles[0].end, 6120, delta=150)

    def test_mismatch_unused_file_ignored(self):
        file1 = build_test_video(
            os.path.join(self.wd.path, "rich.mkv"),
            self.wd.path,
            None,
            duration=1,
            width=1280,
            height=720,
            audio_name=(True, "eng"),
        )
        file2 = build_test_video(
            os.path.join(self.wd.path, "unused.mkv"),
            self.wd.path,
            None,
            duration=2,
            width=640,
            height=480,
        )

        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        duplicates.add_entry("Video", file1)
        duplicates.add_entry("Video", file2)
        duplicates.add_metadata(file1, "audio_lang", "eng")

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        logger = self.logger.getChild("Melter")
        plan = analyze_duplicates_helper(logger, duplicates, self.workspace)
        process_duplicates_helper(logger, interruption, self.workspace, output_dir, plan)

        output_file_hash = hashes(output_dir)
        self.assertEqual(len(output_file_hash), 1)

        output_file = next(iter(output_file_hash))
        output_file_data = video_utils.get_video_data_mkvmerge(output_file)
        self.assertEqual(len(output_file_data["tracks"]["audio"]), 1)


    def test_mismatch_unused_third_input(self):
        file1 = build_test_video(
            os.path.join(self.wd.path, "a.mkv"),
            self.wd.path,
            None,
            duration=1,
            width=1280,
            height=720,
            audio_name=(True, "eng"),
        )
        file2 = build_test_video(
            os.path.join(self.wd.path, "b.mkv"),
            self.wd.path,
            None,
            duration=1,
            width=640,
            height=480,
            audio_name=(True, "de"),
        )
        file3 = build_test_video(
            os.path.join(self.wd.path, "c.mkv"),
            self.wd.path,
            None,
            duration=2,
            width=320,
            height=240,
        )

        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        duplicates.add_entry("Video", file1)
        duplicates.add_entry("Video", file2)
        duplicates.add_entry("Video", file3)
        duplicates.add_metadata(file1, "audio_lang", "eng")
        duplicates.add_metadata(file2, "audio_lang", "de")

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        logger = self.logger.getChild("Melter")
        plan = analyze_duplicates_helper(logger, duplicates, self.workspace)
        process_duplicates_helper(logger, interruption, self.workspace, output_dir, plan)

        output_file_hash = hashes(output_dir)
        self.assertEqual(len(output_file_hash), 1)

        output_file = next(iter(output_file_hash))
        output_file_data = video_utils.get_video_data_mkvmerge(output_file)
        self.assertEqual(len(output_file_data["tracks"]["audio"]), 2)
        self.assertEqual({a["language"] for a in output_file_data["tracks"]["audio"]}, {"eng", "deu"})


    def test_same_multiscene_video_duplicate_detection(self):
        self._same_multiscene_video_duplicate_detection(*self._black_intro_inputs(), 1280, 720)

    def test_same_multiscene_video_duplicate_detection_vhs(self):
        self._same_multiscene_video_duplicate_detection(*self._vhs_inputs(), 1920, 1080)

    def _same_multiscene_video_duplicate_detection(self, file1, file2, width, height):
        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        duplicates.add_entry("video", file1)
        duplicates.add_entry("video", file2)
        duplicates.add_metadata(file1, "audio_lang", "eng")
        duplicates.add_metadata(file2, "audio_lang", "pol")

        input_file_hashes = hashes(self.wd.path)
        self.assertEqual(len(input_file_hashes), 2)

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        logger = self.logger.getChild("Melter")
        plan = analyze_duplicates_helper(
            logger,
            duplicates,
            self.workspace,
            allow_video_timeline_mismatch=True,
        )
        process_duplicates_helper(logger, interruption, self.workspace, output_dir, plan)

        # validate output
        output_file_hash = hashes(output_dir)
        self.assertEqual(len(output_file_hash), 1)

        output_file = next(iter(output_file_hash))

        output_file_data = video_utils.get_video_data(output_file)
        self.assertEqual(len(output_file_data["video"]), 1)
        self.assertEqual(output_file_data["video"][0]["height"], height)
        self.assertEqual(output_file_data["video"][0]["width"], width)

        self.assertEqual(len(output_file_data["audio"]), 2)
        self.assertEqual(output_file_data["audio"][0]["language"], "eng")
        self.assertEqual(output_file_data["audio"][1]["language"], "pol")


    def test_series_duplication(self):
        series1_dir = os.path.join(self.wd.path, "series1")
        series2_dir = os.path.join(self.wd.path, "series2")

        os.makedirs(series1_dir)
        os.makedirs(series2_dir)

        for episode in range(5):
            add_test_media("Grass - 66810.mp4", series1_dir, suffixes = [f"suf-S1E{episode}"])[0]
            add_test_media("Grass - 66810.mp4", series2_dir, suffixes = [f"S1E{episode}"])[0]

        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        duplicates.add_entry("Grass", series1_dir)
        duplicates.add_entry("Grass", series2_dir)
        duplicates.add_metadata(series1_dir, "audio_lang", "nor")
        duplicates.add_metadata(series2_dir, "audio_lang", "ger")

        input_file_hashes = hashes(self.wd.path)
        self.assertEqual(len(input_file_hashes), 10)

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        logger = self.logger.getChild("Melter")
        plan = analyze_duplicates_helper(logger, duplicates, self.workspace)
        process_duplicates_helper(logger, interruption, self.workspace, output_dir, plan)

        # validate output
        output_file_hash = hashes(output_dir)
        output_files = sorted(output_file_hash)

        for i, output_file in enumerate(output_files):
            output_file_name = os.path.basename(output_file)
            self.assertEqual(output_file_name, f"Grass - 66810-suf-S1E{i}.mkv")

            output_file_data = video_utils.get_video_data(output_file)
            self.assertEqual(len(output_file_data["video"]), 1)
            self.assertEqual(output_file_data["video"][0]["height"], 2160)
            self.assertEqual(output_file_data["video"][0]["width"], 3840)

            self.assertEqual(len(output_file_data["audio"]), 2)
            self.assertEqual(output_file_data["audio"][0]["language"], "deu")
            self.assertEqual(output_file_data["audio"][1]["language"], "nor")

    def test_languages_ordering(self):
        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        langs = ["pol", "en", "ger", "ja", "nor"]

        for i in range(5):
            file = add_test_media("Grass - 66810.mp4", self.wd.path, suffixes = [f"v{i}"])[0]
            duplicates.add_entry("Grass", file)
            duplicates.add_metadata(file, "audio_lang", langs[i])

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        logger = self.logger.getChild("Melter")
        plan = analyze_duplicates_helper(logger, duplicates, self.workspace)
        process_duplicates_helper(logger, interruption, self.workspace, output_dir, plan)

        # validate alphabetical order
        output_file_hash = hashes(output_dir)
        self.assertEqual(len(output_file_hash), 1)

        output_file = next(iter(output_file_hash))
        output_file_data = video_utils.get_video_data(output_file)
        self.assertEqual(output_file_data["audio"][0]["language"], "deu")
        self.assertEqual(output_file_data["audio"][1]["language"], "eng")
        self.assertEqual(output_file_data["audio"][2]["language"], "jpn")
        self.assertEqual(output_file_data["audio"][3]["language"], "nor")
        self.assertEqual(output_file_data["audio"][4]["language"], "pol")

    def test_unknown_language_streams_sorted_last(self):
        """Streams with unknown language should appear after all known-language streams."""
        video1 = build_test_video(os.path.join(self.wd.path, "o1.mkv"), self.wd.path, "sea-waves-crashing-on-beach-shore-4793288.mp4", subtitle = True)
        video2 = build_test_video(os.path.join(self.wd.path, "o2.mkv"), self.wd.path, "sea-waves-crashing-on-beach-shore-4793288.mp4", subtitle = True)

        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        duplicates.add_entry("Sea Waves", video1)
        duplicates.add_entry("Sea Waves", video2)
        duplicates.add_metadata(video1, "audio_lang", "eng")
        duplicates.add_metadata(video2, "audio_lang", "pol")
        duplicates.add_metadata(video1, "subtitle_lang", "pol")
        # video2 subtitle: unknown language, kept via keep-all flag
        duplicates.add_metadata(video2, "keep_all_audio_subtitle_streams", True)

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        logger = self.logger.getChild("Melter")
        plan = analyze_duplicates_helper(logger, duplicates, self.workspace)
        process_duplicates_helper(logger, interruption, self.workspace, output_dir, plan)

        output_file_hash = hashes(output_dir)
        self.assertEqual(len(output_file_hash), 1)
        output_file = next(iter(output_file_hash))

        output_file_data = video_utils.get_video_data(output_file)
        subtitles = output_file_data["subtitle"]
        self.assertEqual(len(subtitles), 2)
        # Known language (pol) should come first, unknown last
        self.assertEqual(subtitles[0]["language"], "pol")
        self.assertIsNone(subtitles[1]["language"])

    def test_default_language(self):
        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        langs = ["pol", "en", "ger", "ja", "nor"]

        for i in range(5):
            file = add_test_media("Grass - 66810.mp4", self.wd.path, suffixes = [f"v{i}"])[0]
            duplicates.add_entry("Grass", file)
            duplicates.add_metadata(file, "audio_lang", langs[i])
            duplicates.add_metadata(file, "audio_prod_lang", "ja")

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        logger = self.logger.getChild("Melter")
        plan = analyze_duplicates_helper(logger, duplicates, self.workspace)
        process_duplicates_helper(logger, interruption, self.workspace, output_dir, plan)

        # validate alphabetical order
        output_file_hash = hashes(output_dir)
        self.assertEqual(len(output_file_hash), 1)

        output_file = next(iter(output_file_hash))
        output_file_data = video_utils.get_video_data(output_file)
        self.assertEqual(output_file_data["audio"][0]["language"], "deu")
        self.assertEqual(output_file_data["audio"][1]["language"], "eng")
        self.assertEqual(output_file_data["audio"][2]["language"], "jpn")
        self.assertEqual(output_file_data["audio"][2]["default"], True)
        self.assertEqual(output_file_data["audio"][3]["language"], "nor")
        self.assertEqual(output_file_data["audio"][4]["language"], "pol")


    def test_subtitle_streams(self):
        video1 = build_test_video(os.path.join(self.wd.path, "o1.mkv"), self.wd.path, "sea-waves-crashing-on-beach-shore-4793288.mp4", subtitle = True)
        video2 = build_test_video(os.path.join(self.wd.path, "o2.mkv"), self.wd.path, "sea-waves-crashing-on-beach-shore-4793288.mp4", subtitle = True)

        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        duplicates.add_entry("Sea Waves", video1)
        duplicates.add_entry("Sea Waves", video2)
        duplicates.add_metadata(video1, "audio_lang", "eng")
        duplicates.add_metadata(video2, "audio_lang", "eng")
        duplicates.add_metadata(video1, "subtitle_lang", "jpn")
        duplicates.add_metadata(video2, "subtitle_lang", "br")

        input_file_hashes = hashes(self.wd.path)
        self.assertEqual(len(input_file_hashes), 2)

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        logger = self.logger.getChild("Melter")
        plan = analyze_duplicates_helper(logger, duplicates, self.workspace)
        process_duplicates_helper(logger, interruption, self.workspace, output_dir, plan)

        # validate output
        output_file_hash = hashes(output_dir)
        self.assertEqual(len(output_file_hash), 1)
        output_file = next(iter(output_file_hash))

        output_file_data = video_utils.get_video_data(output_file)
        self.assertEqual(len(output_file_data["video"]), 1)
        self.assertEqual(output_file_data["video"][0]["height"], 1080)
        self.assertEqual(output_file_data["video"][0]["width"], 1920)

        self.assertEqual(len(output_file_data["subtitle"]), 2)
        languages = { output_file_data["subtitle"][0]["language"],
                      output_file_data["subtitle"][1]["language"] }
        self.assertEqual(languages, {"jpn", "bre"})


    def test_additional_attachements(self):
        video1 = build_test_video(os.path.join(self.wd.path, "o1.mkv"), self.wd.path, "fog-over-mountainside-13008647.mp4", subtitle = True, thumbnail_name = "parrot.jpeg")
        video2 = build_test_video(os.path.join(self.wd.path, "o2.mkv"), self.wd.path, "fog-over-mountainside-13008647.mp4", subtitle = True)

        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        duplicates.add_entry("Fog", video1)
        duplicates.add_entry("Fog", video2)
        duplicates.add_metadata(video1, "audio_lang", "eng")
        duplicates.add_metadata(video2, "audio_lang", "eng")
        duplicates.add_metadata(video1, "subtitle_lang", "pol")
        duplicates.add_metadata(video2, "subtitle_lang", "eng")

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        logger = self.logger.getChild("Melter")
        plan = analyze_duplicates_helper(logger, duplicates, self.workspace)
        process_duplicates_helper(logger, interruption, self.workspace, output_dir, plan)

        # validate output
        output_file_hash = hashes(output_dir)
        self.assertEqual(len(output_file_hash), 1)
        output_file = next(iter(output_file_hash))

        output_file_data = video_utils.get_video_data_mkvmerge(output_file)
        self.assertEqual(len(output_file_data["tracks"]["video"]), 1)
        self.assertEqual(len(output_file_data["attachments"]), 1)


    def test_attachement_in_file_with_useless_streams(self):
        # video #1 comes with all interesting data. the only thing video #2 can offer is an attachment.
        video1 = build_test_video(os.path.join(self.wd.path, "o1.mkv"), self.wd.path, "fog-over-mountainside-13008647.mp4", subtitle = True)
        video2 = build_test_video(os.path.join(self.wd.path, "o2.mkv"), self.wd.path, "fog-over-mountainside-13008647.mp4", thumbnail_name = "parrot.jpeg")

        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        duplicates.add_metadata(video1, "subtitle_lang", "eng")
        duplicates.add_metadata(video1, "audio_lang", "eng")
        duplicates.add_metadata(video2, "audio_lang", "eng")
        duplicates.add_entry("Fog", video1)
        duplicates.add_entry("Fog", video2)

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        logger = self.logger.getChild("Melter")
        plan = analyze_duplicates_helper(logger, duplicates, self.workspace)
        process_duplicates_helper(logger, interruption, self.workspace, output_dir, plan)

        # validate output
        output_file_hash = hashes(output_dir)
        self.assertEqual(len(output_file_hash), 1)
        output_file = next(iter(output_file_hash))

        output_file_data = video_utils.get_video_data_mkvmerge(output_file)
        self.assertEqual(len(output_file_data["tracks"]["video"]), 1)
        self.assertEqual(len(output_file_data["attachments"]), 1)

    def test_cli_simple_duplicate(self):
        file1 = add_test_media("Grass - 66810.mp4", self.wd.path, suffixes=["v1"])[0]
        file2 = add_test_media("Grass - 66810.mp4", self.wd.path, suffixes=["v2"])[0]

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        run_twotone("melt", [
            "-t", "Grass",
            "-i", file1,
            "-i", file2,
            "-o", output_dir,
        ], ["--no-dry-run"])

        output_files = list_files(output_dir)
        self.assertEqual(len(output_files), 1)

    def test_cli_dry_run(self):
        file1 = add_test_media("Grass - 66810.mp4", self.wd.path, suffixes=["v1"])[0]
        file2 = add_test_media("Grass - 66810.mp4", self.wd.path, suffixes=["v2"])[0]

        output_dir = os.path.join(self.wd.path, "output")
        os.makedirs(output_dir)

        run_twotone("melt", [
            "-t", "Grass",
            "-i", file1,
            "-i", file2,
            "-o", output_dir,
        ])

        output_files = list_files(output_dir)
        self.assertEqual(len(output_files), 0)


if __name__ == '__main__':
    unittest.main()
