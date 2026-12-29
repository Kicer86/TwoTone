
import argparse
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from twotone.tools.melt.melt_common import (
    AudioStreamRef,
    MeltInputFiles,
    SubtitleStreamRef,
    VideoStreamRef,
)
from twotone.tools.melt.melt_plan import MeltGroupPlan, MeltPlan, MeltTitlePlan
from twotone.tools.melt.melt_tool import MeltTool
from twotone.tools.utils import input_validation, media_analysis, process_utils


class MeltPlanMediaAnalysisTest(unittest.TestCase):
    def test_collects_requests_from_planned_groups_only(self):
        included = media_analysis.MediaAnalysisRequest(
            path="/media/included.mkv",
            label="#1",
            features=media_analysis.MediaAnalysisFeature.MATCHING,
        )
        skipped = media_analysis.MediaAnalysisRequest(
            path="/media/skipped.mkv",
            label="#2",
            features=media_analysis.MediaAnalysisFeature.MATCHING,
        )
        plan = MeltPlan(items=(MeltTitlePlan(
            title="Movie",
            groups=(MeltGroupPlan(media_analysis_requests=(included,)),),
            skipped_groups=(MeltGroupPlan(media_analysis_requests=(skipped,)),),
        ),), output_dir="/output")

        self.assertEqual(plan.media_analysis_requests(), (included,))
        self.assertEqual(tuple(MeltTool().media_analysis_requests(plan)), (included,))


class MeltPlanRenderTest(unittest.TestCase):
    def test_reports_when_no_input_groups_can_be_melted(self):
        plan = MeltPlan(
            items=(MeltTitlePlan(title="Series"),),
            output_dir="/output",
        )
        logger = logging.getLogger("MeltPlanRenderTest")

        with self.assertLogs(logger, level="INFO") as logged:
            plan.render(logger)

        self.assertEqual(logged.output, [
            "INFO:MeltPlanRenderTest:No suitable input groups found for melting.",
        ])


class MeltPlanInputValidationTest(unittest.TestCase):
    def test_validates_only_selected_audio_and_video_streams(self):
        first_audio_track_id = 2
        first_audio_ffprobe_index = 7
        second_video_track_id = 0
        second_video_ffprobe_index = 4
        second_audio_track_id = 1
        second_audio_ffprobe_index = 5
        first_subtitle_track_id = 3
        first_subtitle_ffprobe_index = 9
        plan = MeltPlan(items=(MeltTitlePlan(
            title="Movie",
            groups=(MeltGroupPlan(
                input_files=MeltInputFiles((
                    "/media/first.mkv",
                    "/media/second.mkv",
                )),
                video_streams=(VideoStreamRef(
                        "/media/second.mkv",
                        second_video_track_id,
                        second_video_ffprobe_index,
                        None,
                    ),),
                audio_streams=(
                    AudioStreamRef(
                            "/media/first.mkv",
                            first_audio_track_id,
                            first_audio_ffprobe_index,
                            "eng",
                        ),
                    AudioStreamRef(
                            "/media/second.mkv",
                            second_audio_track_id,
                            second_audio_ffprobe_index,
                            "pol",
                        ),
                ),
                subtitle_streams=(SubtitleStreamRef(
                        "/media/first.mkv",
                        first_subtitle_track_id,
                        first_subtitle_ffprobe_index,
                        "eng",
                    ),),
            ),),
        ),), output_dir="/output")

        self.assertEqual(plan.input_validation_targets(), (
            input_validation.InputValidationTarget(
                "/media/first.mkv",
                "#1",
                stream_indices=(first_audio_ffprobe_index,),
            ),
            input_validation.InputValidationTarget(
                "/media/second.mkv",
                "#2",
                stream_indices=(
                    second_video_ffprobe_index,
                    second_audio_ffprobe_index,
                ),
            ),
        ))

    def test_single_group_uses_the_existing_file_numbers(self):
        plan = MeltPlan(items=(MeltTitlePlan(
            title="Movie",
            groups=(MeltGroupPlan(input_files=MeltInputFiles((
                "/media/first.mkv",
                "/media/second.mkv",
            ))),),
        ),), output_dir="/output")

        targets = plan.input_validation_targets()

        self.assertEqual(targets, (
            input_validation.InputValidationTarget("/media/first.mkv", "#1"),
            input_validation.InputValidationTarget("/media/second.mkv", "#2"),
        ))
        self.assertEqual(tuple(MeltTool().input_validation_targets(plan)), targets)

    def test_analyzed_group_preserves_known_empty_stream_selection(self):
        path = "/media/subtitle-only.mkv"
        plan = MeltPlan(items=(MeltTitlePlan(
            title="Movie",
            groups=(MeltGroupPlan(
                input_files=MeltInputFiles((path,)),
                video_streams=(),
                audio_streams=(),
                subtitle_streams=(SubtitleStreamRef(path, 2, 4, "eng"),),
            ),),
        ),), output_dir="/output")

        self.assertEqual(plan.input_validation_targets(), (
            input_validation.InputValidationTarget(path, "#1", stream_indices=()),
        ))

    def test_multiple_groups_add_context_to_group_local_file_numbers(self):
        plan = MeltPlan(items=(
            MeltTitlePlan(
                title="Movie",
                groups=(
                    MeltGroupPlan(input_files=MeltInputFiles((
                        "/media/a.mkv", "/media/b.mkv",
                    ))),
                    MeltGroupPlan(input_files=MeltInputFiles(("/media/c.mkv",))),
                ),
            ),
            MeltTitlePlan(
                title="Other",
                groups=(MeltGroupPlan(
                    input_files=MeltInputFiles(("/media/d.mkv",)),
                ),),
            ),
        ), output_dir="/output")

        self.assertEqual(plan.input_validation_targets(), (
            input_validation.InputValidationTarget(
                "/media/a.mkv",
                "#1 (Movie, episode #1)",
            ),
            input_validation.InputValidationTarget(
                "/media/b.mkv",
                "#2 (Movie, episode #1)",
            ),
            input_validation.InputValidationTarget(
                "/media/c.mkv",
                "#1 (Movie, episode #2)",
            ),
            input_validation.InputValidationTarget("/media/d.mkv", "#1 (Other)"),
        ))


class MeltToolContextTest(unittest.TestCase):
    def test_required_tools_include_extracted_audio_and_subtitle_dependencies(self):
        self.assertEqual(
            MeltTool().required_tools(),
            {"ffmpeg", "ffprobe", "mkvextract", "mkvmerge"},
        )

    def test_parser_accepts_custom_temporary_frame_offset_limit(self):
        parser = argparse.ArgumentParser()
        MeltTool().setup_parser(parser)

        default_args = parser.parse_args(["-o", "/output"])
        custom_args = parser.parse_args([
            "-o",
            "/output",
            "--max-temporary-frame-offset",
            "5",
        ])

        self.assertEqual(default_args.max_temporary_frame_offset, 2.0)
        self.assertEqual(custom_args.max_temporary_frame_offset, 5.0)

    def test_analyze_and_perform_share_runtime_context(self):
        tool = MeltTool()
        tool.parser = Mock()
        logger = logging.getLogger("test.melt_tool")
        context = Mock()
        args = SimpleNamespace(
            cache_dir="/cache",
            jellyfin_server=None,
            input_entries=[{"path": "/input.mkv"}],
            title="Movie",
            allow_video_timeline_mismatch=False,
            max_temporary_frame_offset=5.0,
            output_dir="/output",
            fill_audio_gaps=False,
        )

        versions = [
            process_utils.ProcessResult(0, "ffmpeg version n8.0.1 Copyright\n", ""),
            process_utils.ProcessResult(0, "ffprobe version 9.0.2-1ubuntu1 Copyright\n", ""),
        ]
        with patch.object(process_utils, "start_process", side_effect=versions) as probe, \
             self.assertLogs(logger, level="WARNING") as logged, \
             patch("twotone.tools.melt.melt_tool.os.path.exists", return_value=True), \
             patch("twotone.tools.melt.melt_tool.StaticSource") as source, \
             patch("twotone.tools.melt.melt_tool.MeltAnalyzer") as analyzer, \
             patch("twotone.tools.melt.melt_tool.MeltPerformer") as performer, \
             patch("twotone.tools.melt.melt_tool.MeltCache") as cache:
            source.return_value.collect_duplicates.return_value = {"Movie": ["/input.mkv"]}
            analyzer.return_value.analyze_duplicates.return_value = []

            plan = tool.analyze(args, logger, context)
            tool.perform(args, logger, context, plan)

        self.assertEqual(probe.call_args_list, [call("ffmpeg", ["-version"]), call("ffprobe", ["-version"])])
        self.assertEqual(len(logged.records), 1)
        warning = logged.records[0].getMessage()
        for detail in ("ffmpeg n8.0.1", "ffprobe 9.0.2-1ubuntu1", "valid inputs", "timing", "9.1", "upgrade"):
            self.assertIn(detail, warning.lower())
        performer.return_value.process_duplicates.assert_called_once_with(plan.items)
        context.media_analysis.set_persistent_cache.assert_called_once_with(cache.return_value)
        self.assertIs(analyzer.call_args.args[2], context)
        analyzer.return_value.analyze_duplicates.assert_called_once_with(
            {"Movie": ["/input.mkv"]},
            display_roots=("/input.mkv",),
        )
        self.assertIs(performer.call_args.args[1], context)
        self.assertEqual(
            performer.call_args.kwargs["max_temporary_frame_offset"],
            5.0,
        )
        self.assertIs(source.call_args.kwargs["interruption"], context.interruption)


class MeltPlanFormatTrackLineTest(unittest.TestCase):
    """Unit tests for MeltPlan._format_track_line."""

    def test_format_track_line_audio_with_language(self):
        stream = {"tid": 1, "language": "eng", "channels": 6, "sample_rate": 48000}
        result = MeltPlan._format_track_line("audio", stream, used=True)
        self.assertIn("English", result)
        self.assertIn("used", result)

    def test_format_track_line_audio_unknown_language(self):
        stream = {"tid": 1, "channels": 2, "sample_rate": 44100}
        result = MeltPlan._format_track_line("audio", stream, used=True)
        self.assertIn("unknown", result)

    def test_format_track_line_audio_with_override_language(self):
        """When override_lang is provided, it should be shown instead of the stream's raw language."""
        stream = {"tid": 1, "channels": 6, "sample_rate": 48000}
        result = MeltPlan._format_track_line("audio", stream, used=True, override_lang="pol")
        self.assertIn("Polish", result)
        self.assertNotIn("unknown", result)

    def test_format_track_line_override_replaces_original(self):
        """Override language should replace the original one."""
        stream = {"tid": 1, "language": "eng", "channels": 6, "sample_rate": 48000}
        result = MeltPlan._format_track_line("audio", stream, used=True, override_lang="pol")
        self.assertIn("Polish", result)
        self.assertNotIn("English", result)


class MeltPlanCollectSelectedTest(unittest.TestCase):
    """Unit tests for MeltPlan._collect_selected."""

    def test_collect_selected_returns_language_overrides(self):
        group = MeltGroupPlan(
            video_streams=(VideoStreamRef("/a.mkv", 0, 0, None),),
            audio_streams=(
                AudioStreamRef("/a.mkv", 1, 1, "eng"),
                AudioStreamRef("/b.avi", 1, 1, "pol"),
            ),
            subtitle_streams=(SubtitleStreamRef("/a.mkv", 2, 2, "eng"),),
        )
        selected, _, lang_overrides = MeltPlan._collect_selected(group)

        # Basic selected IDs
        self.assertEqual(selected["audio"]["/a.mkv"], {1})
        self.assertEqual(selected["audio"]["/b.avi"], {1})

        # Language overrides
        self.assertEqual(lang_overrides["audio"][("/a.mkv", 1)], "eng")
        self.assertEqual(lang_overrides["audio"][("/b.avi", 1)], "pol")

    def test_collect_selected_none_language_not_in_overrides(self):
        group = MeltGroupPlan(
            video_streams=(VideoStreamRef("/a.mkv", 0, 0, None),),
        )
        _, _, lang_overrides = MeltPlan._collect_selected(group)
        self.assertEqual(lang_overrides["video"], {})


class MeltPlanRenderOverrideTest(unittest.TestCase):
    """Test that render() shows overridden languages for used streams."""

    def test_render_shows_overridden_audio_language(self):
        """File #2 audio with --audio-lang pl should show 'Polish' in rendered output."""
        group = MeltGroupPlan(
            input_files=MeltInputFiles(("/a.mkv", "/b.avi")),
            output_name="output",
            video_streams=(VideoStreamRef("/a.mkv", 0, 0, None),),
            audio_streams=(
                AudioStreamRef("/a.mkv", 1, 1, "eng"),
                AudioStreamRef("/b.avi", 1, 1, "pol"),
            ),
            files_details={
                "/a.mkv": {
                    "tracks": {
                        "video": [{"tid": 0, "width": 1920, "height": 1080, "fps": "24000/1001"}],
                        "audio": [{"tid": 1, "language": "eng", "channels": 6, "sample_rate": 48000}],
                        "subtitle": [],
                    },
                    "attachments": [],
                },
                "/b.avi": {
                    "tracks": {
                        "video": [{"tid": 0, "width": 720, "height": 384, "fps": "25/1"}],
                        "audio": [{"tid": 1, "channels": 6, "sample_rate": 48000}],
                        "subtitle": [],
                    },
                    "attachments": [],
                },
            },
        )
        plan = MeltPlan(
            items=(MeltTitlePlan(title="Test Movie", groups=(group,)),),
            output_dir="/output",
        )
        logger = logging.getLogger("test.render")
        messages: list[str] = []
        logger.handlers.clear()

        class Capture(logging.Handler):
            def emit(self, record):
                messages.append(record.getMessage())

        logger.addHandler(Capture())
        logger.setLevel(logging.DEBUG)

        plan.render(logger)

        # Find line for File #2 audio
        file2_audio_lines = [
            m for m in messages
            if "#1 (" in m and "audio" not in m.split("#1 (")[0].rsplit("\n", 1)[-1].lower()
        ]
        # More targeted: find the audio line under File #2
        all_lines = "\n".join(messages)
        self.assertIn("Polish", all_lines,
                       f"Expected 'Polish' in rendered plan output but got:\n{all_lines}")
        self.assertIn("Inputs: #1, #2", all_lines)
        self.assertNotIn("Inputs:\n", all_lines)
