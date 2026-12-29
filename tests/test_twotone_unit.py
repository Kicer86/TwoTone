import io
import logging
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass
from unittest.mock import Mock, patch

from twotone import twotone
from twotone.tools.tool import Tool
from twotone.tools.utils import input_validation, media_analysis, process_utils


@dataclass
class _TestPlan:
    paths: set[str]

    def is_empty(self) -> bool:
        return False

    def render(self, _logger) -> None:
        return None

    def input_files(self) -> set[str]:
        return self.paths


class _TestTool(Tool):
    def __init__(
        self,
        plan: _TestPlan,
        media_requests: tuple[media_analysis.MediaAnalysisRequest, ...] = (),
    ) -> None:
        self.plan = plan
        self.media_requests = media_requests
        self.performed = False
        self.analyze_context = None
        self.perform_context = None

    def setup_parser(self, _parser) -> None:
        return None

    def analyze(self, _args, logger, context) -> _TestPlan:
        self.analyze_context = context
        return self.plan

    def media_analysis_requests(self, plan):
        return self.media_requests

    def perform(self, _args, logger, context, plan) -> None:
        self.perform_context = context
        self.performed = True


class ToolInputValidationTest(unittest.TestCase):
    def test_default_targets_keep_paths_as_references(self):
        plan = _TestPlan({"/media/b.mkv", "/media/a.mkv"})

        targets = tuple(_TestTool(plan).input_validation_targets(plan))

        self.assertEqual(targets, (
            input_validation.InputValidationTarget("/media/a.mkv", "/media/a.mkv"),
            input_validation.InputValidationTarget("/media/b.mkv", "/media/b.mkv"),
        ))


class RuntimeVersionTest(unittest.TestCase):
    def test_version_option_prints_runtime_report_without_requiring_a_tool(self):
        output = io.StringIO()

        with patch.object(twotone, "_runtime_version_report", return_value="runtime info"), \
             redirect_stdout(output):
            twotone.execute(["--version"])

        self.assertEqual(output.getvalue(), "runtime info\n")

    def test_runtime_version_report_identifies_launcher_source_and_revision(self):
        git_result = process_utils.ProcessResult(0, "v1.3.0-2-g1234567-dirty\n", "")
        launcher = "/home/user/.local/bin/twotone"

        with patch("importlib.metadata.version", return_value="1.3.0"), \
             patch.object(twotone.shutil, "which", return_value="/usr/bin/git"), \
             patch.object(twotone.process_utils, "start_process", return_value=git_result) as start_process, \
             patch.object(sys, "argv", [launcher]):
            report = twotone._runtime_version_report()

        source_dir = os.path.dirname(os.path.abspath(twotone.__file__))
        expected_launcher = os.path.abspath(os.path.expanduser(launcher))
        self.assertIn("TwoTone 1.3.0", report)
        self.assertIn(f"Launcher: {expected_launcher}", report)
        self.assertIn(f"Source: {source_dir}", report)
        self.assertIn(f"Python: {sys.executable}", report)
        self.assertIn("Git: v1.3.0-2-g1234567-dirty", report)
        start_process.assert_called_once_with(
            "git",
            ["describe", "--always", "--dirty", "--long"],
            cwd=source_dir,
        )

    def test_runtime_version_report_does_not_require_git(self):
        with patch("importlib.metadata.version", return_value="1.3.0"), \
             patch.object(twotone.shutil, "which", return_value=None), \
             patch.object(twotone.process_utils, "start_process") as start_process:
            report = twotone._runtime_version_report()

        self.assertNotIn("Git:", report)
        start_process.assert_not_called()

    def test_executor_validates_plan_inputs_before_perform(self):
        with self.subTest("global validator receives only the analyzed plan inputs"):
            import tempfile

            with tempfile.TemporaryDirectory() as temp_dir:
                input_path = os.path.join(temp_dir, "input.mkv")
                with open(input_path, "wb") as file:
                    file.write(b"media")
                tool = _TestTool(_TestPlan({input_path}))
                report = twotone.input_validation.ValidationReport((), 1, 0)
                work_dir = os.path.join(temp_dir, "work")
                cache_dir = os.path.join(temp_dir, "cache")

                with patch.dict(twotone.TOOLS, {"test": (tool, "test tool", False)}, clear=True), \
                     patch.object(twotone.process_utils, "ensure_tools_exist"), \
                     patch.object(twotone.input_validation, "InputValidator") as validator:
                    validator.return_value.validate.return_value = report
                    twotone.execute([
                        "-r", "--working-dir", work_dir,
                        "--validation-cache-dir", cache_dir,
                        "test",
                    ])

                validator.assert_called_once()
                validator.return_value.validate.assert_called_once_with((
                    input_validation.InputValidationTarget(input_path, input_path),
                ))
                self.assertTrue(tool.performed)
                self.assertIs(tool.analyze_context, tool.perform_context)

    def test_live_executor_shares_media_analysis_session_with_tool_and_validator(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, "input.mkv")
            with open(input_path, "wb") as file:
                file.write(b"media")
            request = media_analysis.MediaAnalysisRequest(
                path=input_path,
                label="#1",
                features=media_analysis.MediaAnalysisFeature.MATCHING,
            )
            tool = _TestTool(_TestPlan({input_path}), (request,))
            report = twotone.input_validation.ValidationReport((), 1, 0)
            media_analysis_session = Mock()

            with patch.dict(twotone.TOOLS, {"test": (tool, "test tool", False)}, clear=True), \
                 patch.object(twotone.process_utils, "ensure_tools_exist"), \
                 patch.object(
                     twotone.media_analysis,
                     "MediaAnalysisSession",
                     return_value=media_analysis_session,
                 ), \
                 patch.object(twotone.input_validation, "InputValidator") as validator:
                validator.return_value.validate.return_value = report
                twotone.execute([
                    "-r",
                    "--working-dir", os.path.join(temp_dir, "work"),
                    "--validation-cache-dir", os.path.join(temp_dir, "cache"),
                    "test",
                ])

            self.assertIs(tool.analyze_context.media_analysis, media_analysis_session)
            self.assertIs(
                validator.call_args.kwargs["media_analysis_session"],
                media_analysis_session,
            )
            media_analysis_session.fulfill.assert_called_once_with(
                media_analysis.MediaAnalysisRequest(
                    path=input_path,
                    label="file 1/1 — #1",
                    features=media_analysis.MediaAnalysisFeature.MATCHING,
                ),
                raise_on_error=True,
            )
            validator.return_value.validate.assert_called_once_with((
                input_validation.InputValidationTarget(input_path, input_path),
            ))

    def test_prepare_media_analysis_aggregates_features_for_the_same_file(self):
        first_path = "/media/./first.mkv"
        canonical_first_path = "/media/first.mkv"
        second_path = "/media/second.mkv"
        requests = (
            media_analysis.MediaAnalysisRequest(
                path=first_path,
                label="#1",
                features=media_analysis.MediaAnalysisFeature.SCENE_CHANGES,
            ),
            media_analysis.MediaAnalysisRequest(
                path=second_path,
                label="#3",
                features=media_analysis.MediaAnalysisFeature.VALIDATE_STREAMS,
            ),
            media_analysis.MediaAnalysisRequest(
                path=canonical_first_path,
                label="#2",
                features=media_analysis.MediaAnalysisFeature.FRAME_TIMESTAMPS,
            ),
        )
        tool = _TestTool(_TestPlan(set()), requests)
        context = Mock()

        with self.assertLogs("MediaAnalysisAggregationTest", "INFO") as logged:
            twotone._prepare_media_analysis_for_perform(
                tool,
                tool.plan,
                context,
                {"ffmpeg"},
                logging.getLogger("MediaAnalysisAggregationTest"),
            )

        self.assertEqual(
            [call.args[0] for call in context.media_analysis.fulfill.call_args_list],
            [
                media_analysis.MediaAnalysisRequest(
                    path=first_path,
                    label="file 1/2 — #1, #2",
                    features=media_analysis.MediaAnalysisFeature.MATCHING,
                ),
                media_analysis.MediaAnalysisRequest(
                    path=second_path,
                    label="file 2/2 — #3",
                    features=media_analysis.MediaAnalysisFeature.VALIDATE_STREAMS,
                ),
            ],
        )
        self.assertTrue(all(
            call.kwargs == {"raise_on_error": True}
            for call in context.media_analysis.fulfill.call_args_list
        ))
        output = "\n".join(logged.output)
        self.assertIn("Preparing media data for 2 files.", output)
        self.assertIn("Preparing media data: file 1/2 — #1, #2", output)
        self.assertIn("Preparing media data: file 2/2 — #3", output)
        self.assertIn("Media data ready: 2 files prepared.", output)

    def test_prepare_matching_analysis_describes_timeline_stage(self):
        request = media_analysis.MediaAnalysisRequest(
            path="/media/episode.mkv",
            label="Series — episode 1/2: Pilot — input #1",
            features=media_analysis.MediaAnalysisFeature.MATCHING,
        )
        tool = _TestTool(_TestPlan(set()), (request,))
        context = Mock()

        with self.assertLogs("TimelinePreparationTest", "INFO") as logged:
            twotone._prepare_media_analysis_for_perform(
                tool,
                tool.plan,
                context,
                {"ffmpeg"},
                logging.getLogger("TimelinePreparationTest"),
            )

        prepared_request = context.media_analysis.fulfill.call_args.args[0]
        self.assertEqual(
            prepared_request.label,
            "file 1/1 — Series — episode 1/2: Pilot — input #1",
        )
        output = "\n".join(logged.output)
        self.assertIn("Preparing timeline data for 1 file.", output)
        self.assertIn(
            "Preparing timeline data: file 1/1 — Series — episode 1/2: Pilot — input #1",
            output,
        )
        self.assertIn("Timeline data ready: 1 file prepared.", output)

    def test_prepare_mixed_analysis_describes_media_stage(self):
        request = media_analysis.MediaAnalysisRequest(
            path="/media/episode.mkv",
            label="input #1",
            features=(
                media_analysis.MediaAnalysisFeature.MATCHING
                | media_analysis.MediaAnalysisFeature.VALIDATE_STREAMS
            ),
        )
        tool = _TestTool(_TestPlan(set()), (request,))
        context = Mock()

        with self.assertLogs("MixedMediaPreparationTest", "INFO") as logged:
            twotone._prepare_media_analysis_for_perform(
                tool,
                tool.plan,
                context,
                {"ffmpeg"},
                logging.getLogger("MixedMediaPreparationTest"),
            )

        output = "\n".join(logged.output)
        self.assertIn("Preparing media data for 1 file.", output)
        self.assertIn(
            "Preparing media data: file 1/1 — input #1",
            output,
        )
        self.assertIn("Media data ready: 1 file prepared.", output)
        self.assertNotIn("timeline data", output.lower())

    def test_live_executor_prepares_media_analysis_immediately_before_perform(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, "input.mkv")
            with open(input_path, "wb") as file:
                file.write(b"media")
            request = media_analysis.MediaAnalysisRequest(
                path=input_path,
                label="#1",
                features=media_analysis.MediaAnalysisFeature.MATCHING,
            )
            tool = _TestTool(_TestPlan({input_path}), (request,))
            report = twotone.input_validation.ValidationReport((), 1, 0)
            media_analysis_session = Mock()
            events = []
            media_analysis_session.fulfill.side_effect = (
                lambda *_, **__: events.append("prepare")
            )
            tool.required_tools = Mock(return_value=set())
            tool.perform = Mock(side_effect=lambda *_, **__: events.append("perform"))

            with patch.dict(twotone.TOOLS, {"test": (tool, "test tool", False)}, clear=True), \
                 patch.object(twotone.process_utils, "ensure_tools_exist"), \
                 patch.object(
                     twotone.media_analysis,
                     "MediaAnalysisSession",
                     return_value=media_analysis_session,
                 ), \
                 patch.object(twotone.input_validation, "InputValidator") as validator:
                validator.return_value.validate.side_effect = lambda *_: events.append("validate") or report
                twotone.execute([
                    "-r",
                    "--working-dir", os.path.join(temp_dir, "work"),
                    "--validation-cache-dir", os.path.join(temp_dir, "cache"),
                    "test",
                ])

            self.assertEqual(events, ["validate", "prepare", "perform"])

    def test_invalid_plan_inputs_skip_perform_media_analysis(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, "input.mkv")
            with open(input_path, "wb") as file:
                file.write(b"media")
            request = media_analysis.MediaAnalysisRequest(
                path=input_path,
                label="#1",
                features=media_analysis.MediaAnalysisFeature.MATCHING,
            )
            tool = _TestTool(_TestPlan({input_path}), (request,))
            report = Mock()
            report.is_valid = False
            media_analysis_session = Mock()

            with patch.dict(twotone.TOOLS, {"test": (tool, "test tool", False)}, clear=True), \
                 patch.object(twotone.process_utils, "ensure_tools_exist"), \
                 patch.object(
                     twotone.media_analysis,
                     "MediaAnalysisSession",
                     return_value=media_analysis_session,
                 ), \
                 patch.object(twotone.input_validation, "InputValidator") as validator:
                validator.return_value.validate.return_value = report
                twotone.execute([
                    "-r",
                    "--working-dir", os.path.join(temp_dir, "work"),
                    "--validation-cache-dir", os.path.join(temp_dir, "cache"),
                    "test",
                ])

            media_analysis_session.fulfill.assert_not_called()
            self.assertFalse(tool.performed)

    def test_dry_run_skips_media_analysis_needed_only_by_perform(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, "input.mkv")
            with open(input_path, "wb") as file:
                file.write(b"media")
            request = media_analysis.MediaAnalysisRequest(
                path=input_path,
                label="#1",
                features=media_analysis.MediaAnalysisFeature.MATCHING,
            )
            tool = _TestTool(_TestPlan({input_path}), (request,))
            report = twotone.input_validation.ValidationReport((), 1, 0)
            media_analysis_session = Mock()

            with patch.dict(twotone.TOOLS, {"test": (tool, "test tool", False)}, clear=True), \
                 patch.object(twotone.process_utils, "ensure_tools_exist"), \
                 patch.object(
                     twotone.media_analysis,
                     "MediaAnalysisSession",
                     return_value=media_analysis_session,
                 ), \
                 patch.object(twotone.input_validation, "InputValidator") as validator:
                validator.return_value.validate.return_value = report
                twotone.execute([
                    "--working-dir", os.path.join(temp_dir, "work"),
                    "--validation-cache-dir", os.path.join(temp_dir, "cache"),
                    "test",
                ])

            media_analysis_session.fulfill.assert_not_called()
            validator.return_value.validate.assert_called_once_with((
                input_validation.InputValidationTarget(input_path, input_path),
            ))

    def test_interactive_run_defers_media_analysis_until_confirmation(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, "input.mkv")
            with open(input_path, "wb") as file:
                file.write(b"media")
            request = media_analysis.MediaAnalysisRequest(
                path=input_path,
                label="#1",
                features=media_analysis.MediaAnalysisFeature.MATCHING,
            )
            report = twotone.input_validation.ValidationReport((), 1, 0)

            for answer, expected_fulfill_count in (("n", 0), ("y", 1)):
                with self.subTest(answer=answer):
                    tool = _TestTool(_TestPlan({input_path}), (request,))
                    media_analysis_session = Mock()

                    with patch.dict(twotone.TOOLS, {"test": (tool, "test tool", False)}, clear=True), \
                         patch.object(twotone.process_utils, "ensure_tools_exist"), \
                         patch.object(
                             twotone.media_analysis,
                             "MediaAnalysisSession",
                             return_value=media_analysis_session,
                         ), \
                         patch.object(twotone.input_validation, "InputValidator") as validator, \
                         patch("builtins.input", return_value=answer):
                        validator.return_value.validate.return_value = report
                        twotone.execute([
                            "--interactive",
                            "--working-dir", os.path.join(temp_dir, f"work-{answer}"),
                            "--validation-cache-dir", os.path.join(temp_dir, "cache"),
                            "test",
                        ])

                    self.assertEqual(
                        media_analysis_session.fulfill.call_count,
                        expected_fulfill_count,
                    )
                    self.assertEqual(tool.performed, answer == "y")

    def test_executor_checks_tool_and_validation_dependencies_together(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            tool = _TestTool(_TestPlan(set()))
            tool.required_tools = Mock(return_value={"mkvmerge"})
            report = twotone.input_validation.ValidationReport((), 0, 0)

            with patch.dict(twotone.TOOLS, {"test": (tool, "test tool", False)}, clear=True), \
                 patch.object(twotone.process_utils, "ensure_tools_exist") as ensure_tools, \
                 patch.object(twotone.input_validation, "InputValidator") as validator:
                validator.return_value.validate.return_value = report
                twotone.execute([
                    "--working-dir", os.path.join(temp_dir, "work"),
                    "--validation-cache-dir", os.path.join(temp_dir, "cache"),
                    "test",
                ])

            ensure_tools.assert_called_once()
            self.assertEqual(
                ensure_tools.call_args.args[0],
                ["ffmpeg", "ffprobe", "mkvmerge"],
            )


class MeltVersionTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        self.options = ["-w", os.path.join(self.directory, "work"), "--validate-inputs", "off"]
        self.melt = [*self.options, "melt", "-o", self.directory]
        completion = patch.object(twotone, "_refresh_completion_if_installed")
        completion.start()
        self.addCleanup(completion.stop)

    def test_checks_both_versions_on_each_invocation(self):
        for ffmpeg, ffprobe, expected in (
            ("9.1", "n9.1", ()),
            ("9.10.1", "10.0", ()),
            ("8.1.2", "9.1", ("ffmpeg 8.1.2",)),
            ("9.2", "9.0", ("ffprobe 9.0",)),
            ("N-123456-gabcdef", "9.1", ("ffmpeg", "N-123456-gabcdef", "unknown")),
            ("n9.0", "git-2026-01-02", ("ffmpeg n9.0", "ffprobe", "unknown")),
        ):
            versions = [
                process_utils.ProcessResult(0, f"ffmpeg version {ffmpeg} Copyright\n", ""),
                process_utils.ProcessResult(0, f"ffprobe version {ffprobe} Copyright\n", ""),
            ]
            with self.subTest(ffmpeg=ffmpeg, ffprobe=ffprobe), \
                 patch.object(twotone.shutil, "which", side_effect=lambda tool: tool), \
                 patch.object(process_utils, "start_process", side_effect=versions) as probe, \
                 self.assertLogs("TwoTone.melt", level="INFO") as logged:
                twotone.execute(self.melt)
                self.assertEqual(probe.call_count, 2)
                warnings = [r.getMessage() for r in logged.records if r.levelno >= logging.WARNING]
                self.assertEqual(len(warnings), int(bool(expected)))
                for detail in expected:
                    self.assertIn(detail, warnings[0])

    def test_missing_tool_still_fails_before_version_checks(self):
        for missing in ("ffmpeg", "ffprobe"):
            with self.subTest(missing=missing), \
                 patch.object(twotone.shutil, "which", side_effect=lambda tool: None if tool == missing else tool), \
                 patch.object(process_utils, "start_process") as probe:
                with self.assertRaisesRegex(RuntimeError, f"^{missing} not found in PATH$"):
                    twotone.execute(self.melt)
                probe.assert_not_called()

    def test_concatenate_does_not_probe_versions(self):
        with patch.object(twotone.shutil, "which", side_effect=lambda tool: tool), \
             patch.object(process_utils, "start_process") as probe:
            twotone.execute([*self.options, "concatenate", self.directory])
            probe.assert_not_called()


class DeleteWarningTest(unittest.TestCase):
    def test_destructive_tool_warns_and_waits_ten_seconds(self):
        logger = Mock(spec=logging.Logger)

        with patch.object(twotone.time, "sleep") as sleep:
            twotone._warn_before_deleting_inputs(True, logger)

        self.assertEqual(sleep.call_count, 10)
        sleep.assert_called_with(1)
        self.assertEqual(logger.warning.call_count, 11)

    def test_non_destructive_tool_does_not_warn_or_wait(self):
        logger = Mock(spec=logging.Logger)

        with patch.object(twotone.time, "sleep") as sleep:
            twotone._warn_before_deleting_inputs(False, logger)

        logger.warning.assert_not_called()
        sleep.assert_not_called()

    def test_live_run_warns_before_analyzing(self):
        tool = Mock()
        tool.required_tools.return_value = set()
        tool.media_analysis_requests.return_value = ()
        tool.input_validation_targets.return_value = ()
        plan = Mock()
        plan.is_empty.return_value = True
        plan.input_files.return_value = ()
        tool.analyze.return_value = plan
        events = []

        with patch.dict(twotone.TOOLS, {"test": (tool, "test tool", True)}, clear=True), \
             patch.object(twotone.files_utils, "open_workspace") as open_workspace, \
             patch.object(twotone, "_warn_before_deleting_inputs", side_effect=lambda *_: events.append("warning")):
            open_workspace.return_value.__enter__.return_value = Mock()
            tool.analyze.side_effect = lambda *_, **__: events.append("analyze") or plan
            twotone.execute(["--no-dry-run", "test"])

        tool.analyze.assert_called_once()
        self.assertEqual(events, ["warning", "analyze"])


if __name__ == "__main__":
    unittest.main()
