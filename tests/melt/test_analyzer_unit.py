import logging
import os
import unittest
from unittest.mock import Mock, patch

from common import TwoToneTestCase
from parameterized import parameterized

from twotone.tools.melt.static_source import StaticSource
from twotone.tools.melt.melt_analyzer import (
    AlignmentRequirement,
    MeltAnalyzer,
    UnsupportedMeltInputError,
)
from twotone.tools.melt.melt_common import (
    AudioStreamRef,
    MeltInputFiles,
    SubtitleStreamRef,
    VideoStreamRef,
)
from twotone.tools.melt.melt_plan import MeltGroupPlan, MeltTitlePlan
from twotone.tools.melt.streams_picker import StreamsPicker
from twotone.tools.tool import ToolRuntimeContext
from twotone.tools.utils import generic_utils, media_analysis, video_utils


class MeltAnalyzerTest(TwoToneTestCase):
    def setUp(self):
        super().setUp()
        interruption = generic_utils.InterruptibleProcess()
        duplicates = StaticSource(interruption)
        self.media_analysis = media_analysis.MediaAnalysisSession(
            self.workspace,
            interruption,
            self.logger.getChild("MediaAnalysis"),
        )
        self.context = ToolRuntimeContext(self.workspace, interruption, self.media_analysis)
        self.analyzer = MeltAnalyzer(
            self.logger,
            duplicates,
            self.context,
            allow_video_timeline_mismatch=False,
        )

    def test_series_input_mapping_includes_the_episode_number(self):
        input_files = MeltInputFiles(["/media/a.mkv", "/media/b.mkv"])

        with self.assertLogs(self.logger, "INFO") as logs:
            self.analyzer._log_group_inputs(
                "Movie",
                input_files,
                episode_number=2,
            )

        self.assertIn("Title Movie, episode #2: input files:", logs.output[0])
        self.assertIn("#1: /media/a.mkv", logs.output[1])
        self.assertIn("#2: /media/b.mkv", logs.output[2])

    def test_equal_length_matcher_receives_shared_media_session(self):
        session = Mock(spec=media_analysis.MediaAnalysisSession)
        context = ToolRuntimeContext(
            self.workspace,
            self.analyzer.duplicates_source.interruption,
            session,
        )
        analyzer = MeltAnalyzer(
            self.logger,
            self.analyzer.duplicates_source,
            context,
            allow_video_timeline_mismatch=False,
        )
        base_path = "/base.mkv"
        source_path = "/source.mkv"
        tracks = {
            base_path: {"video": [{"length": 6000}]},
            source_path: {"video": [{"length": 6000}]},
        }

        with patch("twotone.tools.melt.melt_analyzer.PairMatcher") as matcher:
            requirements = analyzer._find_alignment_requirements(
                tracks,
                {base_path: 1, source_path: 2},
                [VideoStreamRef(base_path, 0, 0, None)],
                [AudioStreamRef(source_path, 1, 1, None)],
                [],
            )

        self.assertEqual(requirements, [])
        self.assertIs(matcher.call_args.kwargs["media_analysis_session"], session)
        matcher.return_value.has_identical_timeline_content.assert_called_once_with()

    def test_missing_duration_does_not_authorize_unchecked_passthrough(self):
        for lengths in ((None, 6000), (6000, None), (None, None)):
            for identical in (True, False):
                with self.subTest(lengths=lengths, identical=identical), patch.object(
                    self.analyzer, "_videos_have_identical_timeline", return_value=identical,
                ) as check:
                    tracks = {path: {"video": [{"length": length}]}
                              for path, length in zip(("base", "source"), lengths)}
                    required = self.analyzer._find_alignment_requirements(
                        tracks, {"base": 1, "source": 2}, [VideoStreamRef("base", 0, 0, None)],
                        [AudioStreamRef("source", 1, 1, None)], [],
                    )
                    check.assert_called_once()
                    self.assertEqual(len(required), int(not identical))
                    if required:
                        self.assertIn("--allow-video-timeline-mismatch", required[0].issue)

    def test_duration_mismatch_reports_completed_alignment_precheck(self):
        base_path = "/base.mkv"
        source_path = "/source.mkv"
        tracks = {
            base_path: {"video": [{"length": 6000}]},
            source_path: {"video": [{"length": 7000}]},
        }

        with self.assertLogs(self.logger, "INFO") as logs:
            requirements = self.analyzer._find_alignment_requirements(
                tracks,
                {base_path: 2, source_path: 1},
                [VideoStreamRef(base_path, 0, 0, None)],
                [AudioStreamRef(source_path, 1, 1, None)],
                [],
            )

        self.assertEqual(requirements, [AlignmentRequirement(
            source_path,
            "Video length mismatch between #1 and #2 "
            "(use --allow-video-timeline-mismatch).",
        )])
        self.assertEqual(logs.output, [
            f"INFO:{self.logger.name}:Video alignment required: file #1 -> "
            "base video #2; durations differ "
            "(00:00:07,000 vs 00:00:06,000).",
        ])

    def test_equal_duration_match_reports_completed_alignment_precheck(self):
        base_path = "/base.mkv"
        source_path = "/source.mkv"
        tracks = {
            base_path: {"video": [{"length": 6000}]},
            source_path: {"video": [{"length": 6000}]},
        }

        with patch.object(
            self.analyzer,
            "_videos_have_identical_timeline",
            return_value=True,
        ), self.assertLogs(self.logger, "INFO") as logs:
            requirements = self.analyzer._find_alignment_requirements(
                tracks,
                {base_path: 2, source_path: 1},
                [VideoStreamRef(base_path, 0, 0, None)],
                [AudioStreamRef(source_path, 1, 1, None)],
                [],
            )

        self.assertEqual(requirements, [])
        self.assertEqual(logs.output, [
            f"INFO:{self.logger.name}:Video alignment not required: file #1 "
            "matches base video #2 at sampled timestamps.",
        ])

    def test_equal_duration_mismatch_reports_inconclusive_sample_check(self):
        base_path = "/base.mkv"
        source_path = "/source.mkv"
        tracks = {
            base_path: {"video": [{"length": 6000}]},
            source_path: {"video": [{"length": 6000}]},
        }

        with patch.object(
            self.analyzer,
            "_videos_have_identical_timeline",
            return_value=False,
        ), self.assertLogs(self.logger, "INFO") as logs:
            requirements = self.analyzer._find_alignment_requirements(
                tracks,
                {base_path: 2, source_path: 1},
                [VideoStreamRef(base_path, 0, 0, None)],
                [AudioStreamRef(source_path, 1, 1, None)],
                [],
            )

        self.assertEqual(len(requirements), 1)
        self.assertEqual(logs.output, [
            f"INFO:{self.logger.name}:Video alignment required: file #1 -> "
            "base video #2; the equal-duration sample check did not confirm "
            "identical timelines.",
        ])


    @staticmethod
    def _make_mkvmerge_info(**overrides):
        info = {
            "tracks": [],
            "attachments": [],
            "chapters": [],
            "global_tags": [],
            "track_tags": [],
        }
        info.update(overrides)
        return info

    @parameterized.expand([
        (
            "buttons_track",
            {"tracks": [{"id": 3, "type": "buttons", "properties": {}}]},
            "track type 'buttons'",
        ),
        (
            "unknown_track",
            {"tracks": [{"id": 4, "type": "control", "properties": {}}]},
            "track type 'control'",
        ),
        (
            "font_attachment",
            {
                "attachments": [{
                    "id": 5,
                    "content_type": "application/x-truetype-font",
                    "file_name": "font.ttf",
                    "properties": {},
                }],
            },
            "attachment 'font.ttf'",
        ),
        (
            "unknown_attachment",
            {
                "attachments": [{
                    "id": 6,
                    "content_type": "application/octet-stream",
                    "file_name": "payload.bin",
                    "properties": {},
                }],
            },
            "attachment 'payload.bin'",
        ),
    ])
    def test_probe_inputs_rejects_unsupported_elements(
        self,
        _name,
        raw_overrides,
        expected_description,
    ):
        # Exercise the Windows path that previously broke regex-based assertions,
        # even when this test runs on another platform.
        input_path = r"C:\Users\runneradmin\AppData\Local\Temp\input.mkv"
        raw_info = self._make_mkvmerge_info(**raw_overrides)

        with patch.object(video_utils, "get_video_full_info_mkvmerge", return_value=raw_info), \
             patch.object(self.media_analysis, "probe") as probe_info, \
             patch.object(video_utils, "normalize_mkvmerge_data") as normalize:
            with self.assertRaises(UnsupportedMeltInputError) as raised:
                self.analyzer._probe_inputs([input_path], {input_path: 1})

        message = str(raised.exception)
        self.assertTrue(message.startswith("File #1"))
        self.assertIn(expected_description, message)
        self.assertIn("not supported yet", message)
        self.assertIn("File #1", message)
        self.assertNotIn("Melt input", message)
        probe_info.assert_not_called()
        normalize.assert_not_called()

    def test_probe_inputs_rejects_multiple_thumbnails_across_group(self):
        first_path = os.path.join(self.wd.path, "first.mkv")
        second_path = os.path.join(self.wd.path, "second.mkv")
        first_info = self._make_mkvmerge_info(attachments=[{
            "id": 0,
            "content_type": "image/jpeg",
            "file_name": "first.jpg",
            "properties": {},
        }])
        second_info = self._make_mkvmerge_info(attachments=[{
            "id": 0,
            "content_type": "image/png",
            "file_name": "second.png",
            "properties": {},
        }])

        with patch.object(
            video_utils,
            "get_video_full_info_mkvmerge",
            side_effect=[first_info, second_info],
        ), patch.object(self.media_analysis, "probe") as probe_info, \
             patch.object(video_utils, "normalize_mkvmerge_data") as normalize:
            with self.assertRaisesRegex(
                UnsupportedMeltInputError,
                "2 thumbnails.*not supported yet",
            ):
                self.analyzer._probe_inputs([first_path, second_path], {first_path: 1, second_path: 2})

        probe_info.assert_not_called()
        normalize.assert_not_called()

    def test_probe_inputs_accepts_one_thumbnail_and_standard_tags(self):
        input_path = os.path.join(self.wd.path, "input.mkv")
        raw_info = self._make_mkvmerge_info(
            tracks=[
                {"id": 0, "type": "video", "properties": {}},
                {"id": 1, "type": "audio", "properties": {}},
                {"id": 2, "type": "subtitles", "properties": {}},
            ],
            attachments=[{
                "id": 0,
                "content_type": "image/jpeg",
                "file_name": "cover.jpg",
                "properties": {},
            }],
            global_tags=[{"num_entries": 1}],
            track_tags=[{"num_entries": 2, "track_id": 0}],
        )
        parsed_info = {
            "attachments": [{
                "tid": 0,
                "content_type": "image/jpeg",
                "file_name": "cover.jpg",
            }],
            "tracks": {
                "video": [{"tid": 0}],
                "audio": [{"tid": 1}],
                "subtitle": [{"tid": 2}],
            },
        }
        probe_info = {"format": {}, "streams": []}

        with patch.object(
            video_utils,
            "get_video_full_info_mkvmerge",
            return_value=raw_info,
        ) as raw_probe, patch.object(
            self.media_analysis,
            "probe",
            return_value=media_analysis.MediaProbeResult(
                input_path,
                probe_info,
                None,
            ),
        ) as ffprobe, patch.object(
            video_utils,
            "normalize_mkvmerge_data",
            return_value=parsed_info,
        ) as normalize:
            details, attachments, tracks = self.analyzer._probe_inputs([input_path], {input_path: 1})

        self.assertEqual(
            {input_path: {**parsed_info, "chapters": []}},
            details,
        )
        self.assertEqual({input_path: parsed_info["attachments"]}, attachments)
        self.assertEqual({input_path: parsed_info["tracks"]}, tracks)
        raw_probe.assert_called_once_with(input_path, logger=self.logger)
        ffprobe.assert_called_once_with(input_path)
        normalize.assert_called_once_with(
            raw_info,
            probe_info=probe_info,
            logger=self.logger,
        )

    def test_pick_chapter_source_prefers_base_video(self):
        base_path = os.path.join(self.wd.path, "base.mkv")
        other_path = os.path.join(self.wd.path, "other.mkv")
        details = {
            base_path: {"chapters": [{"num_entries": 2}]},
            other_path: {"chapters": [{"num_entries": 3}]},
        }
        tracks = {
            base_path: {"video": [{"tid": 0, "length": 1000}]},
            other_path: {"video": [{"tid": 0, "length": 2000}]},
        }

        source = self.analyzer._pick_chapter_source(
            details,
            tracks,
            [VideoStreamRef(base_path, 0, 0, None)],
            {base_path: 1, other_path: 2},
        )

        self.assertEqual(source, base_path)

    def test_pick_chapter_source_accepts_same_length_non_base_video(self):
        base_path = os.path.join(self.wd.path, "base.mkv")
        other_path = os.path.join(self.wd.path, "other.mkv")
        details = {
            base_path: {"chapters": []},
            other_path: {"chapters": [{"num_entries": 2}]},
        }
        tracks = {
            base_path: {"video": [{"tid": 0, "length": 1000}]},
            other_path: {"video": [{"tid": 0, "length": 1000}]},
        }

        with patch("twotone.tools.melt.melt_analyzer.PairMatcher") as matcher:
            matcher.return_value.has_identical_timeline_content.return_value = True
            source = self.analyzer._pick_chapter_source(
                details,
                tracks,
                [VideoStreamRef(base_path, 0, 0, None)],
                {base_path: 1, other_path: 2},
            )

        self.assertEqual(source, other_path)

    def test_pick_chapter_source_rejects_same_length_different_content(self):
        base_path = os.path.join(self.wd.path, "base.mkv")
        other_path = os.path.join(self.wd.path, "other.mkv")
        details = {
            base_path: {"chapters": []},
            other_path: {"chapters": [{"num_entries": 2}]},
        }
        tracks = {
            base_path: {"video": [{"tid": 0, "length": 1000}]},
            other_path: {"video": [{"tid": 0, "length": 1000}]},
        }

        with patch("twotone.tools.melt.melt_analyzer.PairMatcher") as matcher:
            matcher.return_value.has_identical_timeline_content.return_value = False
            source = self.analyzer._pick_chapter_source(
                details,
                tracks,
                [VideoStreamRef(base_path, 0, 0, None)],
                {base_path: 1, other_path: 2},
            )

        self.assertIsNone(source)

    def test_timeline_identity_check_is_reused_for_chapters(self):
        base_path = os.path.join(self.wd.path, "base.mkv")
        other_path = os.path.join(self.wd.path, "other.mkv")
        details = {
            base_path: {"chapters": []},
            other_path: {"chapters": [{"num_entries": 2}]},
        }
        tracks = {
            base_path: {"video": [{"tid": 0, "length": 1000}]},
            other_path: {"video": [{"tid": 0, "length": 1000}]},
        }
        ids = {base_path: 1, other_path: 2}

        with patch("twotone.tools.melt.melt_analyzer.PairMatcher") as matcher:
            matcher.return_value.has_identical_timeline_content.return_value = True
            self.analyzer._videos_have_identical_timeline(base_path, other_path, 1, 2)
            source = self.analyzer._pick_chapter_source(
                details,
                tracks,
                [VideoStreamRef(base_path, 0, 0, None)],
                ids,
            )

        self.assertEqual(source, other_path)
        matcher.assert_called_once()

    def test_pick_chapter_source_skips_different_length_non_base_video(self):
        base_path = os.path.join(self.wd.path, "base.mkv")
        other_path = os.path.join(self.wd.path, "other.mkv")
        details = {
            base_path: {"chapters": []},
            other_path: {"chapters": [{"num_entries": 2}]},
        }
        tracks = {
            base_path: {"video": [{"tid": 0, "length": 1000}]},
            other_path: {"video": [{"tid": 0, "length": 1001}]},
        }

        source = self.analyzer._pick_chapter_source(
            details,
            tracks,
            [VideoStreamRef(base_path, 0, 0, None)],
            {base_path: 1, other_path: 2},
        )

        self.assertIsNone(source)

    def test_analyze_duplicates_skips_only_group_with_unsupported_input(self):
        unsupported_path = os.path.join(self.wd.path, "unsupported.mkv")
        valid_path = os.path.join(self.wd.path, "valid.mkv")
        unsupported_group = MeltGroupPlan(
            input_files=MeltInputFiles((unsupported_path,)),
            output_name="unsupported",
        )
        valid_group = MeltGroupPlan(
            input_files=MeltInputFiles((valid_path,)),
            output_name="valid",
        )
        analyzed_group = MeltGroupPlan(
            input_files=valid_group.input_files,
            output_name=valid_group.output_name,
            video_streams=(VideoStreamRef(valid_path, 0, 0, None),),
        )
        base_plan = [MeltTitlePlan(
            title="Title",
            groups=(unsupported_group, valid_group),
        )]
        unsupported_issue = "Buttons are not supported yet"

        with self.assertLogs(self.logger, level="INFO") as logged, \
             patch.object(
                 self.analyzer,
                 "_prepare_duplicates_set",
                 return_value=base_plan,
             ), patch.object(
                 self.analyzer,
                 "_analyze_group",
                 side_effect=[
                     UnsupportedMeltInputError(unsupported_issue),
                     (analyzed_group, None),
                 ],
             ):
            plan = self.analyzer.analyze_duplicates({})

        first_input = next(index for index, message in enumerate(logged.output) if f"#1: {unsupported_path}" in message)
        issue = next(index for index, message in enumerate(logged.output) if unsupported_issue in message)
        self.assertLess(first_input, issue)
        self.assertNotIn("Title Title: Buttons are not supported yet", logged.output[issue])

        self.assertEqual(
            [MeltTitlePlan(
                title="Title",
                groups=(analyzed_group,),
                skipped_groups=(MeltGroupPlan(
                    input_files=unsupported_group.input_files,
                    output_name="unsupported",
                    issue=unsupported_issue,
                ),),
            )],
            plan,
        )

    def test_analyze_duplicates_propagates_unrelated_runtime_error(self):
        input_path = os.path.join(self.wd.path, "input.mkv")
        base_plan = [MeltTitlePlan(
            title="Title",
            groups=(MeltGroupPlan(
                input_files=MeltInputFiles((input_path,)),
                output_name="input",
            ),),
        )]

        with patch.object(
            self.analyzer,
            "_prepare_duplicates_set",
            return_value=base_plan,
        ), patch.object(
            self.analyzer,
            "_analyze_group",
            side_effect=RuntimeError("ffprobe failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "ffprobe failed"):
                self.analyzer.analyze_duplicates({})

    def test_analyze_duplicates_displays_paths_relative_to_input(self):
        input_dir = os.path.join(self.wd.path, "input")
        input_path = os.path.join(input_dir, "nested", "input.mkv")
        base_plan = [MeltTitlePlan(
            title="Title",
            groups=(MeltGroupPlan(
                input_files=MeltInputFiles((input_path,), (input_dir,)),
                output_name="input",
            ),),
        )]

        with self.assertLogs(self.logger, level="INFO") as logged, \
             patch.object(self.analyzer, "_prepare_duplicates_set", return_value=base_plan), \
             patch.object(
                 self.analyzer,
                 "_analyze_group",
                 return_value=(base_plan[0].groups[0], None),
             ):
            self.analyzer.analyze_duplicates({}, display_roots=(input_dir,))

        relative_path = os.path.join("nested", "input.mkv")
        self.assertTrue(any(
            f"#1 (input #1): {relative_path}" in message
            for message in logged.output
        ))

    def test_analyze_duplicates_lists_manual_input_sources_once(self):
        first_input = os.path.join(self.wd.path, "first")
        second_input = os.path.join(self.wd.path, "second")

        with (
            patch.object(self.analyzer, "_prepare_duplicates_set", return_value=[]),
            self.assertLogs(self.logger, level="INFO") as logged,
        ):
            self.analyzer.analyze_duplicates(
                {},
                display_roots=(first_input, second_input),
            )

        self.assertEqual(logged.output, [
            f"INFO:{self.logger.name}:Input sources:",
            f"INFO:{self.logger.name}:  input #1: {first_input}",
            f"INFO:{self.logger.name}:  input #2: {second_input}",
        ])

    def _mock_timing_probes(self):
        probe = patch.object(self.media_analysis, "probe", side_effect=lambda path: media_analysis.MediaProbeResult(
            path, {"streams": [{"codec_type": "video", "index": 0, "start_time": "1.25"}]}, None,
        ))
        probe.start()
        self.addCleanup(probe.stop)

    @parameterized.expand([
        ("content_mismatch_without_flag", "Video content mismatch", False),
        ("content_mismatch_with_flag", "Video content mismatch", True),
        ("length_mismatch_without_flag", "Video length mismatch", False),
        ("length_mismatch_with_flag", "Video length mismatch", True),
    ])
    def test_analyze_group_handles_subtitles_when_source_requires_timeline_alignment(
        self,
        _name,
        requirement_issue,
        allow_video_timeline_mismatch,
    ):
        base_path = os.path.join(self.wd.path, "base.mkv")
        subtitle_path = os.path.join(self.wd.path, "subtitle-source.mkv")
        tracks = {
            base_path: {"video": [{"tid": 0, "length": 6000}], "audio": [], "subtitle": []},
            subtitle_path: {"video": [{"tid": 0, "length": 6000}], "audio": [], "subtitle": []},
        }
        details = {path: {"tracks": value, "attachments": []} for path, value in tracks.items()}
        self._mock_timing_probes()
        self.analyzer.allow_video_timeline_mismatch = allow_video_timeline_mismatch

        with patch.object(self.analyzer, "_probe_inputs", return_value=(details, {base_path: [], subtitle_path: []}, tracks)), \
             patch.object(
                 StreamsPicker,
                 "pick_streams",
                 return_value=(
                     [VideoStreamRef(base_path, 0, 0, None)],
                     [AudioStreamRef(base_path, 1, 1, "eng")],
                     [SubtitleStreamRef(subtitle_path, 2, 2, "pol")],
                 ),
             ), patch.object(
                 self.analyzer,
                 "_find_alignment_requirements",
                 return_value=[AlignmentRequirement(subtitle_path, requirement_issue)],
             ), patch.object(self.analyzer, "_matching_request") as matching_request:
            plan, issue = self.analyzer._analyze_group(MeltGroupPlan(
                input_files=MeltInputFiles((base_path, subtitle_path)),
            ))

        if allow_video_timeline_mismatch:
            self.assertIsNotNone(plan)
            self.assertIsNone(issue)
            assert plan is not None
            self.assertEqual(plan.alignment_paths, (subtitle_path,))
            self.assertEqual(matching_request.call_count, 2)
        else:
            self.assertIsNone(plan)
            matching_request.assert_not_called()
            self.assertEqual(issue, requirement_issue)

    def test_analyze_group_requests_matching_data_needed_for_allowed_timeline_alignment(self):
        base_path = os.path.join(self.wd.path, "base.mkv")
        source_path = os.path.join(self.wd.path, "audio-source.mkv")
        tracks = {
            base_path: {
                "video": [{"tid": 0, "length": 6000, "fps": "25/1"}],
                "audio": [],
                "subtitle": [],
            },
            source_path: {
                "video": [{"tid": 0, "length": 7000, "fps": "25/1"}],
                "audio": [],
                "subtitle": [],
            },
        }
        details = {path: {"tracks": value, "attachments": []} for path, value in tracks.items()}
        self._mock_timing_probes()
        self.analyzer.allow_video_timeline_mismatch = True

        with patch.object(
            self.analyzer,
            "_probe_inputs",
            return_value=(details, {base_path: [], source_path: []}, tracks),
        ), patch.object(
            StreamsPicker,
            "pick_streams",
            return_value=(
                [VideoStreamRef(base_path, 0, 0, None)],
                [AudioStreamRef(source_path, 1, 1, "eng")],
                [],
            ),
        ), patch.object(
            self.analyzer,
            "_find_alignment_requirements",
            return_value=[AlignmentRequirement(source_path, "Video length mismatch")],
        ), self.assertLogs(self.logger, "INFO") as logged:
            plan, issue = self.analyzer._analyze_group(
                MeltGroupPlan(
                    input_files=MeltInputFiles((base_path, source_path)),
                ),
            )

        self.assertIsNone(issue)
        self.assertIsNotNone(plan)
        assert plan is not None
        requests = plan.media_analysis_requests
        self.assertEqual([request.path for request in requests], [base_path, source_path])
        self.assertEqual(
            [request.label for request in requests],
            ["file #1", "file #2"],
        )
        self.assertTrue(all(
            request.features == media_analysis.MediaAnalysisFeature.MATCHING
            for request in requests
        ))
        self.assertIn(
            "Full content matching is required during processing: "
            "file #2 -> base video #1.",
            logged.output[0],
        )

    def test_analyze_group_labels_matching_data_with_episode_and_input_context(self):
        first_root = os.path.join(self.wd.path, "first")
        second_root = os.path.join(self.wd.path, "second")
        base_path = os.path.join(first_root, "episode.mkv")
        source_path = os.path.join(second_root, "episode.mkv")
        tracks = {
            base_path: {
                "video": [{"tid": 0, "length": 6000, "fps": "25/1"}],
                "audio": [],
                "subtitle": [],
            },
            source_path: {
                "video": [{"tid": 0, "length": 7000, "fps": "25/1"}],
                "audio": [],
                "subtitle": [],
            },
        }
        details = {path: {"tracks": value, "attachments": []} for path, value in tracks.items()}
        self._mock_timing_probes()
        self.analyzer.allow_video_timeline_mismatch = True
        group = MeltGroupPlan(
            input_files=MeltInputFiles(
                (base_path, source_path),
                (first_root, second_root),
            ),
            output_name="01 - More Than Meets the Eye",
        )

        with patch.object(
            self.analyzer,
            "_probe_inputs",
            return_value=(details, {base_path: [], source_path: []}, tracks),
        ), patch.object(
            StreamsPicker,
            "pick_streams",
            return_value=(
                [VideoStreamRef(base_path, 0, 0, None)],
                [AudioStreamRef(source_path, 1, 1, "eng")],
                [],
            ),
        ), patch.object(
            self.analyzer,
            "_find_alignment_requirements",
            return_value=[AlignmentRequirement(source_path, "Video length mismatch")],
        ):
            plan, issue = self.analyzer._analyze_group(
                group,
                title="Transformers",
                episode_number=1,
                episode_count=16,
            )

        self.assertIsNone(issue)
        assert plan is not None
        self.assertEqual(
            [request.label for request in plan.media_analysis_requests],
            [
                "Transformers — episode #1 — input #1",
                "Transformers — episode #1 — input #2",
            ],
        )
        self.assertTrue(all(
            group.output_name not in request.label
            for request in plan.media_analysis_requests
        ))

class MeltInputFilesTest(unittest.TestCase):
    def test_assigns_stable_one_based_ids_and_formats_paths_from_inputs(self):
        files = MeltInputFiles(
            ["/media/first.mkv", "/media/input/nested/second.mkv", "/net/library/third.mkv"],
            display_roots=["/media/first.mkv", "/media/input"],
        )

        self.assertEqual(files.id_for("/media/first.mkv"), 1)
        self.assertEqual(files.id_for("/media/input/nested/second.mkv"), 2)
        self.assertEqual(files.reference("/media/input/nested/second.mkv"), "file #2")
        self.assertEqual(files.input_id_for("/media/first.mkv"), 1)
        self.assertEqual(
            files.input_id_for("/media/input/nested/second.mkv"),
            2,
        )
        self.assertIsNone(files.input_id_for("/net/library/third.mkv"))
        self.assertEqual(files.display_path("/media/first.mkv"), "/media/first.mkv")
        self.assertEqual(
            files.display_path("/media/input/nested/second.mkv"),
            os.path.join("nested", "second.mkv"),
        )
        self.assertEqual(files.display_path("/net/library/third.mkv"), "/net/library/third.mkv")
        self.assertEqual(files.ids, {
            "/media/first.mkv": 1,
            "/media/input/nested/second.mkv": 2,
            "/net/library/third.mkv": 3,
        })

    def test_render_distinguishes_same_named_files_from_different_inputs(self):
        files = MeltInputFiles(
            [
                "/media/first/episode.mkv",
                "/media/second/episode.mkv",
            ],
            display_roots=["/media/first", "/media/second"],
        )
        logger = logging.getLogger("MeltInputFilesTest")

        with self.assertLogs(logger, level="INFO") as logged:
            files.render(logger)

        self.assertEqual(logged.output, [
            "INFO:MeltInputFilesTest:#1 (input #1): episode.mkv",
            "INFO:MeltInputFilesTest:#2 (input #2): episode.mkv",
        ])


if __name__ == "__main__":
    unittest.main()
