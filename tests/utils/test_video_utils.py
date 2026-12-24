
import json
import os
import unittest
from fractions import Fraction
from unittest.mock import Mock, patch

from common import (
    TwoToneTestCase,
    generate_subtitles,
    get_video,
    remove_key,
    run_ffmpeg,
    write_subtitle,
)
from parameterized import parameterized
from PIL import Image

from twotone.tools.melt.melt_cache import MeltCache

from twotone.tools.utils import generic_utils, media_analysis, process_utils, subtitles_utils, video_utils


class UtilsTests(TwoToneTestCase):
    def test_get_video_full_info_requests_ffprobe_error_details(self):
        result = process_utils.ProcessResult(
            0,
            '{"format": {}, "streams": []}',
            "",
        )

        with patch.object(process_utils, "start_process", return_value=result) as start:
            info = video_utils.get_video_full_info(
                "input.mkv",
                logger=self.logger,
                show_progress=True,
                progress_description="Reading media metadata",
            )

        self.assertEqual(info, {"format": {}, "streams": []})
        args = start.call_args.args[1]
        self.assertEqual(args[:3], ["-v", "error", "-show_error"])
        self.assertIn("-show_format", args)
        self.assertIn("-show_streams", args)
        self.assertEqual(
            start.call_args.kwargs,
            {
                "show_progress": True,
                "progress_description": "Reading media metadata",
                "logger": self.logger,
            },
        )

    def test_get_video_full_info_reports_structured_ffprobe_error(self):
        result = process_utils.ProcessResult(
            1,
            '{"error": {"code": -2, "string": "No such file or directory"}}',
            "input.mkv: No such file or directory",
        )

        with patch.object(process_utils, "start_process", return_value=result):
            with self.assertRaisesRegex(
                RuntimeError,
                r"ffprobe failed for input\.mkv: No such file or directory",
            ):
                video_utils.get_video_full_info("input.mkv", logger=self.logger)

    def test_get_video_full_info_reports_invalid_json(self):
        result = process_utils.ProcessResult(0, "not JSON", "")

        with patch.object(process_utils, "start_process", return_value=result):
            with self.assertRaisesRegex(
                RuntimeError,
                r"ffprobe returned invalid JSON for input\.mkv",
            ):
                video_utils.get_video_full_info("input.mkv", logger=self.logger)

    def test_get_video_full_info_requires_json_object(self):
        result = process_utils.ProcessResult(0, "[]", "")

        with patch.object(process_utils, "start_process", return_value=result):
            with self.assertRaisesRegex(
                RuntimeError,
                r"ffprobe returned invalid metadata for input\.mkv: expected a JSON object",
            ):
                video_utils.get_video_full_info("input.mkv", logger=self.logger)

    def test_scan_rejects_two_starts_in_one_millisecond(self):
        path = os.path.join(self.wd.path, "collision.nut")
        run_ffmpeg([
            "-f", "lavfi", "-i", "testsrc=size=32x24:rate=4000",
            "-frames:v", "4", "-c:v", "ffv1", path,
        ])
        session = media_analysis.MediaAnalysisSession(
            self.workspace, generic_utils.InterruptibleProcess(), self.logger,
        )
        with self.assertRaisesRegex(RuntimeError, r"collision.nut 0:v:0.*0 ms.*frame_id=0.*frame_id=1"):
            session.fulfill(media_analysis.MediaAnalysisRequest(
                path, "film", media_analysis.MediaAnalysisFeature.FRAME_TIMESTAMPS,
            ))

    @parameterized.expand([("ordinal", 2, 400), ("ticks", 1, 401)])
    def test_exact_extraction_rejects_wrong_image_at_same_millisecond(self, _case, ordinal, pts):
        observation = video_utils.FrameObservation(1, 400, Fraction(1, 10000))
        frames = media_analysis.FrameTimeline((observation,), None).legacy_frames("input.mkv")

        def extract(args, _interruption, **_kwargs):
            with open(args[args.index("-stats_enc_pre:v:0") + 1], "w") as file:
                file.write(f"{ordinal} {pts} 1/10000\n")
            with open(args[-1].replace("%08d", "00000001"), "wb") as file:
                file.write(b"frame")
            return Mock(returncode=0), []

        with patch.object(video_utils, "_start_ffmpeg_streaming", side_effect=extract):
            with self.assertRaisesRegex(RuntimeError, "input.mkv 0:v:0.*expected.*got"):
                video_utils.extract_frames_at_ranges("input.mkv", self.wd.path, [(1, 1)], frames)
        self.assertIsNone(frames[40]["path"])

    @parameterized.expand(["mp4", "mkv"])
    def test_cold_seek_matches_sequential_across_gops_and_reuses_images(self, ext):
        path = os.path.join(self.wd.path, "long." + ext)
        run_ffmpeg([
            "-f", "lavfi", "-i", "testsrc2=s=64x48:r=24000/1001:d=70",
            "-c:v", "libx264", "-bf", "3", "-g", "48", "-sc_threshold", "0",
            "-output_ts_offset", "3.123", path,
        ])
        session = media_analysis.MediaAnalysisSession(
            self.workspace, generic_utils.InterruptibleProcess(), self.logger,
        )
        frames = session.fulfill(media_analysis.MediaAnalysisRequest(
            path, "film", media_analysis.MediaAnalysisFeature.FRAME_TIMESTAMPS,
        )).frames_copy()
        requests = [(1536, 1537), (767, 769), (768, 769)]
        with patch.object(video_utils, "_start_ffmpeg_streaming",
                          wraps=video_utils._start_ffmpeg_streaming) as start:
            with self.assertLogs(self.logger, level="DEBUG") as logs:
                for _ in range(2):
                    video_utils.extract_frames_at_ranges(
                        path, self.wd.path, requests, frames, format="png", scale=1.0, logger=self.logger,
                    )
            self.assertEqual(start.call_count, 2)
            for call in start.call_args_list:
                self.assertIn("-ss", call.args[0])
            work = [r.args[0] for r in logs.records if r.msg.startswith("Decoded %s frames")]
            self.assertEqual(len(work), 2)
            self.assertTrue(all(0 < count < 200 for count in work), work)
        run_ffmpeg(["-i", path, "-vf", r"select=between(n\,767\,769)+between(n\,1536\,1537)",
                    "-fps_mode", "passthrough", os.path.join(self.wd.path, "ref_%d.png")])
        extracted = [info for info in frames.values() if info["path"]]
        self.assertEqual([f["frame_id"] for f in extracted], [767, 768, 769, 1536, 1537])
        for index, info in enumerate(extracted, 1):
            with Image.open(info["path"]) as actual, Image.open(os.path.join(self.wd.path, f"ref_{index}.png")) as ref:
                self.assertEqual(actual.tobytes(), ref.tobytes())

    def test_seek_rejects_wrong_absolute_ordinal_and_discards_previous_windows(self):
        observations = tuple(video_utils.FrameObservation(i, i * 40, Fraction(1, 1000)) for i in range(1001))
        frames = media_analysis.FrameTimeline(observations, None).legacy_frames("gap.mkv")
        target = os.path.join(self.wd.path, "selected")
        os.mkdir(target)

        with patch("shutil.disk_usage", return_value=Mock(free=0)), self.assertRaisesRegex(RuntimeError, "space"):
            video_utils.extract_frames_at_ranges("gap.mkv", target, [(0, 0)], frames, scale=(960, -2))

        def extract(args, _interruption, **_kwargs):
            # The second window returns the requested PTS but skips a picture.
            rows = ["0 36000 1/1000", "99 40000 1/1000"] if "-ss" in args else ["0 0 1/1000"]
            with open(args[args.index("-stats_enc_pre:v:0") + 1], "w") as stats:
                for index, row in enumerate(rows, 1):
                    print(row, file=stats)
                    with open(args[-1].replace("%08d", f"{index:08d}"), "wb") as file:
                        file.write(b"frame")
            return Mock(returncode=0), []

        with patch.object(video_utils, "_start_ffmpeg_streaming", side_effect=extract) as start:
            with self.assertRaisesRegex(RuntimeError, "40000.*expected.*frame_id=1000.*got.*frame_id=999"):
                video_utils.extract_frames_at_ranges("gap.mkv", target, [(0, 0), (1000, 1000)], frames)
        self.assertEqual(start.call_count, 3)
        commands = [call.args[0] for call in start.call_args_list[1:]]
        seeks = [float(args[args.index("-ss") + 1]) for args in commands]
        self.assertGreater(seeks[0], seeks[1])
        self.assertGreater(seeks[1], 0)
        self.assertTrue(all(info["path"] is None for info in frames.values()))
        self.assertEqual(os.listdir(target), [])

    @parameterized.expand(["-0.020", "0.120"])
    def test_exact_scan_cache_and_extraction_share_frame_identity(self, offset):
        path = os.path.join(self.wd.path, "timed.mkv")
        run_ffmpeg([
            "-f", "lavfi", "-i", "testsrc=size=32x24:rate=25:duration=1",
            "-vf", "negate=enable='gte(n,12)'",
            "-c:v", "ffv1", "-output_ts_offset", offset, "-avoid_negative_ts", "disabled", path,
        ])
        cache = MeltCache(os.path.join(self.wd.path, "cache"), self.logger)

        def session():
            result = media_analysis.MediaAnalysisSession(
                self.workspace, generic_utils.InterruptibleProcess(), self.logger,
            )
            result.set_persistent_cache(cache)
            return result

        matching = media_analysis.MediaAnalysisRequest(path, "film", media_analysis.MediaAnalysisFeature.MATCHING)
        cold = session()
        samples = cold.fulfill(media_analysis.MediaAnalysisRequest(
            path, "film", media_analysis.MediaAnalysisFeature.IDENTITY_SAMPLES,
        )).identity_samples
        fresh = cold.fulfill(matching)
        self.assertEqual(fresh.timeline.origin, Fraction(offset))
        self.assertEqual(fresh.timeline.interval(0), (Fraction(offset), Fraction(offset) + Fraction(1, 25)))
        self.assertEqual(len(fresh.frames), 25)
        self.assertIn(fresh.timeline.entries[12], [scene.observation for scene in fresh.scene_candidates])
        for sample in samples:
            self.assertEqual(fresh.timeline.entries[sample.frame_id], sample.observation)
            self.assertEqual(fresh.frames[sample.timestamp_ms]["path"], sample.path)

        warm = session()
        with patch.object(warm, "_scan", side_effect=AssertionError("unexpected rescan")):
            restored = warm.fulfill(matching)
        self.assertEqual(restored.timeline, fresh.timeline)
        self.assertEqual(restored.scene_candidates, fresh.scene_candidates)
        frames = restored.frames_copy()
        self.assertTrue(all(info["path"] is None for info in frames.values()))
        with patch.object(video_utils, "_showinfo_timestamp_correction_ms", side_effect=AssertionError("reprobe")):
            video_utils.extract_frames_at_ranges(
                path, self.wd.path, [(0, 0), (12, 12), (24, 24)], frames,
                format="png", scale=1.0, logger=self.logger,
            )

        # Independent sequential decode, without the timeline or select filter.
        run_ffmpeg(["-i", path, "-fps_mode", "passthrough", os.path.join(self.wd.path, "ref_%02d.png")])
        extracted = {info["frame_id"]: info["path"] for info in frames.values() if info["path"]}
        self.assertEqual(sorted(extracted), [0, 12, 24])
        for ordinal, image in extracted.items():
            reference = os.path.join(self.wd.path, f"ref_{ordinal + 1:02d}.png")
            with Image.open(image) as actual, Image.open(reference) as expected:
                self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_frame_ranges_use_separate_timestamps_when_frame_ids_restart(self):
        frames = {
            0: {"frame_id": 0, "path": None},
            40: {"frame_id": 1, "path": None},
            80: {"frame_id": 0, "path": None},
            120: {"frame_id": 1, "path": None},
        }

        ranges = video_utils._timestamp_ranges_for_frame_ranges(
            [(1, 1)],
            frames,
            correction_ms=-10,
        )

        self.assertEqual(ranges, [(0.05, 0.05), (0.13, 0.13)])
        expression = video_utils._balanced_timestamp_select_expr(ranges)
        self.assertIn(r"between(t\,0.049250\,0.050750)", expression)
        self.assertIn(r"between(t\,0.129250\,0.130750)", expression)

    def test_extract_frames_matches_rounded_showinfo_timestamps_to_precise_probes(self):
        target_dir = os.path.join(self.wd.path, "rounded-showinfo")
        os.mkdir(target_dir)
        frames = {
            1_001_167: {"frame_id": 0, "path": None},
            1_001_209: {"frame_id": 1, "path": None},
            1_001_251: {"frame_id": 2, "path": None},
        }

        def extract_with_legacy_showinfo(args, _interruption, on_line, logger):
            del logger
            output_pattern = args[-1]
            video_filter = args[args.index("-vf") + 1]
            self.assertIn("trim=end=1001.251000", video_filter)
            stats_index = args.index("-stats_enc_pre:v:0")
            stats_format_index = args.index("-stats_enc_pre_fmt:v:0")
            self.assertEqual(args[stats_format_index + 1], "{ni} {pts} {tb}")
            self.assertEqual(args[args.index("-enc_time_base:v:0") + 1], "filter")
            with open(args[stats_index + 1], "w", encoding="utf-8") as file:
                file.write("0 24028008 1/24000\n1 24029016 1/24000\n")
            for index, timestamp in enumerate(("1001.17", "1001.21"), start=1):
                with open(output_pattern.replace("%08d", f"{index:08d}"), "wb") as file:
                    file.write(b"frame")
                on_line(f"[Parsed_showinfo_1] n: {index - 1} pts: 0 pts_time:{timestamp}\n")
            return Mock(returncode=0), []

        with patch.object(video_utils, "_showinfo_timestamp_correction_ms", return_value=0), \
             patch.object(video_utils, "_start_ffmpeg_streaming", side_effect=extract_with_legacy_showinfo):
            video_utils.extract_frames_at_ranges(
                "input.mkv",
                target_dir,
                [(0, 1)],
                frames,
                format="png",
                logger=self.logger,
            )

        self.assertTrue(all(frames[timestamp]["path"] is not None for timestamp in (1_001_167, 1_001_209)))
        self.assertIsNone(frames[1_001_251]["path"])

    @parameterized.expand([
        ("missing_frame", "0 0 1/1000\n", 1, "missing.*501"),
        ("empty_output", "", 0, "missing.*0.*501"),
        ("wrong_timestamp", "0 0 1/1000\n1 500 1/1000\n", 2, "missing.*501"),
        ("missing_stats", "0 0 1/1000\n", 2, "Frame count mismatch"),
        ("missing_image", "0 0 1/1000\n1 501 1/1000\n", 1, "Frame count mismatch"),
    ])
    def test_extract_frames_rejects_incomplete_success(self, _name, stats, image_count, message):
        target_dir = os.path.join(self.wd.path, "incomplete")
        os.mkdir(target_dir)
        frames = {
            0: {"frame_id": 0, "path": None},
            42: {"frame_id": 1, "path": None},
            501: {"frame_id": 12, "path": None},
        }

        def extract(args, _interruption, **_kwargs):
            with open(args[args.index("-stats_enc_pre:v:0") + 1], "w", encoding="utf-8") as file:
                file.write(stats)
            for index in range(1, image_count + 1):
                with open(args[-1].replace("%08d", f"{index:08d}"), "wb") as file:
                    file.write(b"frame")
            return Mock(returncode=0), []

        with patch.object(video_utils, "_showinfo_timestamp_correction_ms", return_value=0), \
             patch.object(video_utils, "_start_ffmpeg_streaming", side_effect=extract) as start:
            with self.assertRaisesRegex(RuntimeError, message):
                video_utils.extract_frames_at_ranges(
                    "input.mkv", target_dir, [(0, 0), (12, 12)], frames, format="png",
                )

        start.assert_called_once()
        self.assertTrue(all(info["path"] is None for info in frames.values()))
        self.assertEqual(os.listdir(target_dir), [])

    @parameterized.expand([
        ("matroska", "mkv", "ffv1", []),
        ("avi_b_frames", "avi", "mpeg4", ["-bf", "2"]),
    ])
    def test_scan_and_extraction_preserve_decoded_timestamps(self, _name, extension, codec, options):
        video_path = os.path.join(self.wd.path, f"fractional_fps.{extension}")
        run_ffmpeg([
            "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=24000/1001",
            "-frames:v", "36", "-c:v", codec, *options, video_path,
        ], video_path)
        probe = process_utils.start_process("ffprobe", [
            "-v", "error", "-select_streams", "v:0", "-show_frames",
            "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", video_path,
        ])
        self.assertEqual(probe.returncode, 0, probe.stderr)
        expected = [
            round(float(frame["best_effort_timestamp_time"]) * 1000)
            if "best_effort_timestamp_time" in frame
            # AVI with B-frames omits the last PTS; the decoder generates it.
            else round(Fraction((index + 1) * 1001, 24))
            for index, frame in enumerate(json.loads(probe.stdout)["frames"])
        ]
        self.assertEqual(len(expected), 36)

        session = media_analysis.MediaAnalysisSession(
            self.workspace, generic_utils.InterruptibleProcess(), self.logger,
        )
        result = session.fulfill(media_analysis.MediaAnalysisRequest(
            video_path, "#1", media_analysis.MediaAnalysisFeature.FRAME_TIMESTAMPS
            | media_analysis.MediaAnalysisFeature.IDENTITY_SAMPLES,
        ))
        self.assertEqual(list(result.frames), expected)
        self.assertTrue(result.identity_samples)
        self.assertTrue(all(sample.timestamp_ms in expected for sample in result.identity_samples))

        # Sparse extraction exercises select as well as the encoder's time base.
        selected = [0, 12, 24, 35]
        frames = {ts: {**info, "path": None} for ts, info in result.frames.items()}
        target_dir = os.path.join(self.wd.path, "selected")
        os.mkdir(target_dir)
        with patch.object(video_utils, "_start_ffmpeg_streaming",
                          wraps=video_utils._start_ffmpeg_streaming) as start:
            video_utils.extract_frames_at_ranges(
                video_path, target_dir, [(index, index) for index in selected], frames,
                format="png", scale=1.0, logger=self.logger,
            )
        start.assert_called_once()
        self.assertEqual(
            [ts for ts, info in frames.items() if info["path"] is not None],
            [expected[index] for index in selected],
        )
        self.assertTrue(all(os.path.isfile(frames[expected[index]]["path"]) for index in selected))

    def test_normalize_video_data_uses_container_duration_without_io(self):
        probe_info = {
            "format": {"duration": "12.345"},
            "streams": [{
                "index": 0,
                "codec_type": "video",
                "codec_name": "h264",
                "r_frame_rate": "25/1",
                "width": 1920,
                "height": 1080,
            }],
        }

        with patch.object(video_utils, "get_video_full_info") as probe, \
             patch.object(video_utils, "get_video_duration") as duration_probe:
            parsed = video_utils.normalize_video_data(probe_info)

        self.assertEqual(parsed["video"][0]["length"], 12345)
        probe.assert_not_called()
        duration_probe.assert_not_called()

    def test_get_video_data_probes_then_normalizes(self):
        probe_info = {"format": {}, "streams": []}
        normalized = {"video": []}

        with patch.object(video_utils, "get_video_full_info", return_value=probe_info) as probe, \
             patch.object(video_utils, "normalize_video_data", return_value=normalized) as normalize:
            result = video_utils.get_video_data("input.mkv", logger=self.logger)

        self.assertIs(result, normalized)
        probe.assert_called_once_with("input.mkv", logger=self.logger)
        normalize.assert_called_once_with(probe_info)

    def test_get_video_data_mkvmerge_probes_then_normalizes(self):
        mkvmerge_info = {"tracks": [], "attachments": []}
        probe_info = {"format": {}, "streams": []}
        normalized = {"attachments": [], "tracks": {}}

        with patch.object(
            video_utils,
            "get_video_full_info_mkvmerge",
            return_value=mkvmerge_info,
        ) as identify, patch.object(
            video_utils,
            "get_video_full_info",
            return_value=probe_info,
        ) as probe, patch.object(
            video_utils,
            "normalize_mkvmerge_data",
            return_value=normalized,
        ) as normalize:
            result = video_utils.get_video_data_mkvmerge(
                "input.mkv",
                enrich=True,
                logger=self.logger,
            )

        self.assertIs(result, normalized)
        identify.assert_called_once_with("input.mkv", logger=self.logger)
        probe.assert_called_once_with("input.mkv", logger=self.logger)
        normalize.assert_called_once_with(
            mkvmerge_info,
            probe_info=probe_info,
            logger=self.logger,
        )

    def test_mkvmerge_enrichment_preserves_cyclic_native_track_mapping(self):
        mkvmerge_info = {
            "tracks": [
                {"id": 0, "type": "audio", "properties": {"number": 0x13}},
                {"id": 1, "type": "audio", "properties": {"number": 0x11}},
                {"id": 2, "type": "audio", "properties": {"number": 0x12}},
            ],
        }
        probe_info = {
            "streams": [
                {"index": 0, "id": "0x11", "codec_type": "audio"},
                {"index": 1, "id": "0x12", "codec_type": "audio"},
                {"index": 2, "id": "0x13", "codec_type": "audio"},
            ],
        }
        parsed_audio = [
            {"tid": 0, "channels": 1, "sample_rate": 44100, "language": "eng"},
            {"tid": 1, "channels": 2, "sample_rate": 48000, "language": "pol"},
            {"tid": 2, "channels": 6, "sample_rate": 96000, "language": "deu"},
        ]
        original_parsed_audio = [stream.copy() for stream in parsed_audio]

        with patch.object(
            video_utils,
            "normalize_video_data",
            return_value={"audio": parsed_audio},
        ):
            enriched = video_utils.normalize_mkvmerge_data(
                mkvmerge_info,
                probe_info=probe_info,
            )

        self.assertEqual(
            [
                (
                    stream["tid"],
                    stream["ffprobe_stream_index"],
                    stream["channels"],
                    stream["sample_rate"],
                    stream["language"],
                )
                for stream in enriched["tracks"]["audio"]
            ],
            [
                (0, 2, 6, 96000, "deu"),
                (1, 0, 1, 44100, "eng"),
                (2, 1, 2, 48000, "pol"),
            ],
        )
        self.assertEqual(parsed_audio, original_parsed_audio)

    def test_mkvmerge_enrichment_rejects_unmappable_track_counts(self):
        mkvmerge_info = {
            "tracks": [
                {"id": 0, "type": "audio", "properties": {}},
            ],
        }
        ffprobe_info = {"streams": []}

        with patch.object(video_utils, "get_video_full_info_mkvmerge", return_value=mkvmerge_info), \
             patch.object(video_utils, "get_video_full_info", return_value=ffprobe_info):
            with self.assertRaisesRegex(
                RuntimeError,
                "Cannot map audio tracks between mkvmerge and ffprobe",
            ):
                video_utils.get_video_data_mkvmerge("unmappable.mkv", enrich=True)

    def test_mkvmerge_enrichment_maps_track_id_with_intervening_mov_data_stream(self):
        ordered_path = os.path.join(self.wd.path, "video-data-audio.mov")
        source_path = os.path.join(self.wd.path, "source.mov")
        run_ffmpeg([
            "-y",
            "-f", "lavfi", "-i", "testsrc=size=64x64:rate=24:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=2",
            "-map", "0:v", "-map", "1:a",
            "-c:v", "mpeg4", "-c:a", "pcm_s16le",
            "-timecode", "00:00:00:00",
            source_path,
        ], expected_path=source_path)
        run_ffmpeg([
            "-y", "-i", source_path,
            "-map", "0:v", "-map", "0:d", "-map", "0:a",
            "-c", "copy",
            ordered_path,
        ], expected_path=ordered_path)

        full_info = video_utils.get_video_full_info(ordered_path, logger=self.logger)
        self.assertEqual(
            [(stream["index"], stream["codec_type"]) for stream in full_info["streams"]],
            [(0, "video"), (1, "data"), (2, "audio")],
        )

        enriched = video_utils.get_video_data_mkvmerge(ordered_path, enrich=True, logger=self.logger)
        self.assertEqual(enriched["tracks"]["video"][0]["tid"], 0)
        self.assertEqual(enriched["tracks"]["video"][0]["ffprobe_stream_index"], 0)
        self.assertEqual(enriched["tracks"]["audio"][0]["tid"], 1)
        self.assertEqual(enriched["tracks"]["audio"][0]["ffprobe_stream_index"], 2)

    def test_validate_media_output_rejects_empty_file(self):
        output_path = os.path.join(self.wd.path, "empty.mkv")
        with open(output_path, "wb"):
            pass

        with self.assertRaisesRegex(RuntimeError, "missing or empty"):
            video_utils.validate_media_output(output_path, logger=self.logger)

    def test_validate_media_output_rejects_file_without_streams(self):
        output_path = os.path.join(self.wd.path, "invalid.mkv")
        with open(output_path, "wb") as output_file:
            output_file.write(b"not empty")

        with patch.object(video_utils, "get_video_full_info", return_value={"format": {}, "streams": []}):
            with self.assertRaisesRegex(RuntimeError, "not a valid media file"):
                video_utils.validate_media_output(output_path, logger=self.logger)

    def test_validate_media_output_accepts_probed_container_with_streams(self):
        output_path = os.path.join(self.wd.path, "valid.mkv")
        with open(output_path, "wb") as output_file:
            output_file.write(b"media")

        info = {
            "format": {"format_name": "matroska", "duration": "2.000"},
            "streams": [{"index": 0, "codec_type": "video", "duration": "2.000"}],
        }
        with patch.object(video_utils, "get_video_full_info", return_value=info), \
             patch.object(video_utils, "_last_content_packet_timestamp_ms", return_value=1990):
            video_utils.validate_media_output(
                output_path,
                expected_stream_counts={"video": 1},
                expected_duration_ms=2000,
                logger=self.logger,
            )

    def test_generate_mkv_retries_invalid_mp4_with_separate_video_input(self):
        input_path = os.path.join(self.wd.path, "input.mp4")
        output_path = os.path.join(self.wd.path, "output.mkv")
        subtitle_path = os.path.join(self.wd.path, "subtitle.srt")
        subtitle = subtitles_utils.SubtitleFile(path=subtitle_path, language="pol")

        def fake_mkvmerge(_command, _options, **_kwargs):
            with open(output_path, "wb") as output_file:
                output_file.write(b"mkv")
            return process_utils.ProcessResult(0, "", "")

        with patch.object(process_utils, "start_process", side_effect=fake_mkvmerge) as start, \
             patch.object(
                 video_utils,
                 "validate_media_output",
                 side_effect=[RuntimeError("invalid mux"), None],
             ) as validate:
            video_utils.generate_mkv(
                output_path=output_path,
                input_video=input_path,
                subtitles=[subtitle],
                logger=self.logger,
            )

        self.assertEqual(validate.call_count, 2)
        self.assertEqual(start.call_count, 2)
        self.assertEqual(
            start.call_args_list[0].args[1],
            [
                "-o", output_path,
                input_path,
                "--language", "0:pol",
                "--default-track", "0:no",
                subtitle_path,
            ],
        )
        self.assertEqual(
            start.call_args_list[1].args[1],
            [
                "-o", output_path,
                "-A", "-S", input_path,
                "-D", "--no-chapters", "--no-global-tags", input_path,
                "--language", "0:pol",
                "--default-track", "0:no",
                subtitle_path,
            ],
        )

    def test_generate_mkv_does_not_retry_invalid_non_mp4_input(self):
        input_path = os.path.join(self.wd.path, "input.avi")
        output_path = os.path.join(self.wd.path, "output.mkv")

        def fake_mkvmerge(_command, _options, **_kwargs):
            with open(output_path, "wb") as output_file:
                output_file.write(b"mkv")
            return process_utils.ProcessResult(0, "", "")

        with patch.object(process_utils, "start_process", side_effect=fake_mkvmerge) as start, \
             patch.object(
                 video_utils,
                 "validate_media_output",
                 side_effect=RuntimeError("invalid mux"),
             ):
            with self.assertRaisesRegex(RuntimeError, "invalid mux"):
                video_utils.generate_mkv(
                    output_path=output_path,
                    input_video=input_path,
                    logger=self.logger,
                )

        self.assertEqual(start.call_count, 1)

    def test_validate_media_output_rejects_unexpected_stream_count(self):
        output_path = os.path.join(self.wd.path, "wrong-streams.mkv")
        with open(output_path, "wb") as output_file:
            output_file.write(b"media")

        info = {
            "format": {"duration": "2.000"},
            "streams": [
                {"index": 0, "codec_type": "video", "duration": "2.000"},
                {"index": 1, "codec_type": "audio", "duration": "2.000"},
            ],
        }
        with patch.object(video_utils, "get_video_full_info", return_value=info):
            with self.assertRaisesRegex(RuntimeError, "stream layout"):
                video_utils.validate_media_output(
                    output_path,
                    expected_stream_counts={"video": 1, "audio": 2},
                    expected_duration_ms=2000,
                    logger=self.logger,
                )

    def test_validate_media_output_rejects_probeable_truncated_mkv(self):
        valid_path = os.path.join(self.wd.path, "valid.mkv")
        truncated_path = os.path.join(self.wd.path, "truncated.mkv")
        run_ffmpeg([
            "-y",
            "-f", "lavfi",
            "-i", "testsrc=size=64x64:rate=24:duration=2",
            "-c:v", "ffv1",
            valid_path,
        ], expected_path=valid_path)
        with open(valid_path, "rb") as valid_file, open(truncated_path, "wb") as truncated_file:
            truncated_file.write(valid_file.read(4096))

        # The reproduction is intentionally stronger than an arbitrary broken
        # file: its Matroska header and stream metadata remain ffprobe-readable.
        truncated_info = video_utils.get_video_full_info(truncated_path, logger=self.logger)
        self.assertEqual(truncated_info["format"]["duration"], "2.000000")
        self.assertEqual(len(truncated_info["streams"]), 1)

        with self.assertRaisesRegex(RuntimeError, "packets near its expected end"):
            video_utils.validate_media_output(
                truncated_path,
                expected_stream_counts={"video": 1},
                expected_duration_ms=2000,
                logger=self.logger,
            )

    def _test_content(self, ext: str, content: str, valid: bool):
        subtitle_path = os.path.join(self.wd.path, f"subtitle.{ext}")

        if ext == "sub":
            generate_subtitles(subtitle_path, length=2, unit="seconds", fps=25, interval_ms=1000, event_ms=500)
        else:
            write_subtitle(subtitle_path, [content])

        if valid:
            self.assertTrue(subtitles_utils.is_subtitle(subtitle_path))
        else:
            self.assertFalse(subtitles_utils.is_subtitle(subtitle_path))


    def assertDictSubset(self, expected: dict, actual: dict, context: str) -> None:
        for key, value in expected.items():
            self.assertIn(key, actual, f"{context}: missing key '{key}'")
            self.assertEqual(value, actual[key], f"{context}: expected {key}={value!r}, got {actual[key]!r}")


    def assertStreamsSubset(self, expected_streams: dict, actual_streams: dict) -> None:
        actual_streams = dict(actual_streams)

        for stream_type, expected_stream_list in expected_streams.items():
            self.assertIn(stream_type, actual_streams, f"missing stream type '{stream_type}'")
            actual_stream_list = actual_streams[stream_type]
            self.assertEqual(
                len(expected_stream_list),
                len(actual_stream_list),
                f"stream type '{stream_type}': expected {len(expected_stream_list)} streams, got {len(actual_stream_list)}",
            )

            for idx, expected_stream in enumerate(expected_stream_list):
                self.assertDictSubset(expected_stream, actual_stream_list[idx], f"{stream_type}[{idx}]")


    subtitle_samples = [
        (
            "SubRip (SRT)",
            "srt",
            "1\n00:00:01,000 --> 00:00:03,000\nHello world\n\n",
            True,
        ),
        (
            "MicroDVD",
            "sub",
            "",
            True,
        ),
        (
            "WebVTT",
            "vtt",
            "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nHello world\n",
            True,
        ),
        (
            "Plain text file",
            "txt",
            "This is just a plain text file, not subtitles.",
            False,
        ),
    ]

    @parameterized.expand(subtitle_samples)
    def test_subtitle_detection(self, name, ext, content, valid):
        self._test_content(ext, content, valid)

    def test_idx_language_detection(self):
        subtitle_path = os.path.join(self.wd.path, "movie.idx")
        write_subtitle(
            subtitle_path,
            [
                "# VobSub index file, v7",
                "size: 720x576",
                "palette: 000000,ffffff",
                "id: zho, index: 0",
            ],
        )

        subtitle = subtitles_utils.build_subtitle_from_path(subtitle_path, language=None)
        self.assertEqual(subtitle.language, "zho")

    @parameterized.expand([
        ("negative_start", "-0.021000", -21),
        ("zero_start", "0.000000", 0),
        ("positive_start", "0.510000", 0),
    ])
    def test_showinfo_timestamp_correction_uses_only_negative_container_start(
        self,
        _name: str,
        ffprobe_output: str,
        expected_correction_ms: int,
    ):
        result = process_utils.ProcessResult(0, ffprobe_output, "")
        with patch.object(process_utils, "start_process", return_value=result):
            correction = video_utils._showinfo_timestamp_correction_ms("input.mkv", self.logger)

        self.assertEqual(expected_correction_ms, correction)

    def test_detect_scene_changes_accepts_unknown_duration(self):
        stderr_lines = [
            "[Parsed_showinfo_0] n: 0 pts: 25 pts_time:1.000\n",
            "[Parsed_showinfo_0] n: 1 pts: 50 pts_time:2.000\n",
        ]
        proc = unittest.mock.Mock(returncode=0)
        with patch.object(video_utils, "get_video_duration", return_value=None), \
             patch.object(video_utils, "_showinfo_timestamp_correction_ms", return_value=0), \
             patch.object(video_utils, "_start_ffmpeg_streaming", return_value=(proc, stderr_lines)):
            scenes = video_utils.detect_scene_changes("input.mkv", logger=self.logger)

        self.assertEqual(scenes, [1000, 2000])

    def test_probe_frame_timestamps_corrects_negative_container_start(self):
        stderr_lines = [
            "[Parsed_showinfo_0] n:   0 pts:     21 pts_time:0.021\n",
            "[Parsed_showinfo_0] n:   1 pts:     62 pts_time:0.062\n",
        ]
        proc = unittest.mock.Mock(returncode=0)

        def fake_start_ffmpeg_streaming(args, interruption=None, on_line=None, logger=None):
            for line in stderr_lines:
                on_line(line)
            return proc, stderr_lines

        with patch.object(video_utils, "get_video_frames_count", return_value=2), \
             patch.object(video_utils, "_showinfo_timestamp_correction_ms", return_value=-21), \
             patch.object(video_utils, "_start_ffmpeg_streaming", side_effect=fake_start_ffmpeg_streaming):
            mapping = video_utils.probe_frame_timestamps("input.mkv", logger=self.logger)

        self.assertEqual(
            {
                0: {"frame_id": 0, "path": None},
                41: {"frame_id": 1, "path": None},
            },
            mapping,
        )


    test_videos = [
        # case: merge all audio tracks
        (
            "MP4 - camera",
            # input
            "DSC_8073.MP4",
            # expected output
            {
                'video':
                [{
                    'fps': '30000/1001', 'length': 3403, 'width': 3840, 'height': 2160, 'bitrate': None, 'codec': 'hevc', 'tid': 0,
                    'default': True, 'forced': False
                }],
                'audio':
                [{
                    'language': 'eng', 'channels': 2, 'sample_rate': 48000, 'tid': 1,
                    'default': True, 'forced': False
                }]
            }
        ),
        (
            "MP4 - camera2",
            # input
            "moon.mp4",
            # expected output
            {
                'video':
                [{
                    'fps': '29999/500', 'length': 1000, 'width': 2160, 'height': 3840, 'bitrate': None, 'codec': 'hevc','tid': 0,
                    'default': True, 'forced': False
                }],
                'audio':
                [{
                    'language': 'eng', 'channels': 2, 'sample_rate': 48000, 'tid': 1,
                    'default': True, 'forced': False
                }]
            }
        ),
        (
            "MOV - no audio",
            # input
            "Blue_Sky_and_Clouds_Timelapse_0892__Videvo.mov",
            # expected output
            {
                'video':
                [{
                    'fps': '25/1', 'length': 15600, 'width': 1920, 'height': 1080, 'bitrate': None, 'codec': 'hevc', 'tid': 0,
                    'default': True, 'forced': False
                }]
            }
        ),
    ]

    @parameterized.expand(test_videos)
    def test_video_info(self, name, input, expected_streams):
        input_file_name = get_video(input)
        file_info = video_utils.get_video_data(input_file_name)

        self.assertStreamsSubset(expected_streams, file_info)

    test_videos_mkv = [
        # case: merge all audio tracks
        (
            "MP4 - camera",
            # input
            "DSC_8073.MP4",
            # expected output
            {
                "attachments": [],
                "tracks":
                {
                    'video':
                    [{
                        'default': False, 'enabled': True, 'forced': False, 'fps': '0', 'language': None, 'length': None, 'width': 3840, 'height': 2160, 'bitrate': None, 'codec': 'HEVC/H.265/MPEG-H', 'tid': 0, 'uid': None,
                    }],
                    'audio':
                    [{
                        'codec': 'AAC', 'default': False, 'enabled': True, 'forced': False, 'language': 'eng', 'length': None, 'channels': 2, 'sample_rate': 48000, 'tid': 1, 'uid': None,
                    }]
                }
            }
        ),
        (
            "MP4 - camera2",
            # input
            "moon.mp4",
            # expected output
            {
                "attachments": [],
                "tracks":
                {
                    'video':
                    [{
                        'default': False, 'enabled': True, 'forced': False, 'fps': '0', 'language': None, 'length': None, 'width': 2160, 'height': 3840, 'bitrate': None, 'codec': 'HEVC/H.265/MPEG-H', 'tid': 0, 'uid': None,
                    }],
                    'audio':
                    [{
                        'codec': 'AAC', 'default': False, 'enabled': True, 'forced': False,'language': 'eng', 'length': None, 'channels': 2, 'sample_rate': 48000, 'tid': 1, 'uid': None,
                    }]
                }
            }
        ),
        (
            "MOV - no audio",
            # input
            "Blue_Sky_and_Clouds_Timelapse_0892__Videvo.mov",
            # expected output
            {
                "attachments": [],
                "tracks":
                {
                    'video':
                    [{
                        'default': False, 'enabled': True, 'forced': False, 'fps': '0', 'language': None, 'length': None, 'width': 1920, 'height': 1080, 'bitrate': None, 'codec': 'HEVC/H.265/MPEG-H', 'tid': 0, 'uid': None,
                    }]
                }
            }
        ),
        (
            "MP4 - image attachment",
            # input
            "Chess alert 🚨 This is why you need to protect your king 🚨 [Iwj5vgXMeVE].mp4",
            # expected output
            {
                "attachments":
                [
                    {
                        'tid': 0, 'uid': 15146541822372754365, 'content_type': 'image/png', 'file_name': 'cover.png'
                    }
                ],
                "tracks":
                {
                    'video':
                    [{
                        'default': False, 'enabled': True, 'forced': False, 'fps': '0', 'language': None, 'length': None, 'width': 1080, 'height': 1112, 'bitrate': None, 'codec': 'VP9', 'tid': 0, 'uid': None,
                    }],
                    'audio':
                    [{
                        'codec': 'AAC', 'default': False, 'enabled': True, 'forced': False, 'language': None, 'length': None, 'channels': 2, 'sample_rate': 44100, 'tid': 1, 'uid': None,
                    }]
                }
            }
        ),
    ]

    @parameterized.expand(test_videos_mkv)
    def test_video_mkvinfo(self, name, input, expected_streams):
        self.maxDiff = None
        input_file_name = get_video(input)
        file_info = video_utils.get_video_data_mkvmerge(input_file_name)

        file_info = remove_key(file_info, "uid")
        expected_streams = remove_key(expected_streams, "uid")

        self.assertEqual(expected_streams, file_info)

    test_videos_mkv = [
        # case: merge all audio tracks
        (
            "MP4 - camera",
            # input
            "DSC_8073.MP4",
            # expected output
            {
                "attachments": [],
                "tracks":
                {
                    'video':
                    [{
                        'fps': '30000/1001', 'language': None, 'length': 3403, 'width': 3840, 'height': 2160, 'bitrate': None, 'codec': 'HEVC/H.265/MPEG-H', 'tid': 0, 'uid': None,
                        'default': True, 'forced': False, 'enabled': True,
                    }],
                    'audio':
                    [{
                        'codec': 'AAC', 'language': 'eng', 'length': None, 'channels': 2, 'sample_rate': 48000, 'tid': 1, 'uid': None,
                        'default': True, 'forced': False, 'enabled': True,
                    }]
                }
            }
        ),
        (
            "MP4 - camera2",
            # input
            "moon.mp4",
            # expected output
            {
                "attachments": [],
                "tracks":
                {
                    'video':
                    [{
                        'fps': '29999/500', 'language': None, 'length': 1000, 'width': 2160, 'height': 3840, 'bitrate': None, 'codec': 'HEVC/H.265/MPEG-H', 'tid': 0, 'uid': None,
                        'default': True, 'forced': False, 'enabled': True,
                    }],
                    'audio':
                    [{
                        'codec': 'AAC', 'language': 'eng', 'length': None, 'channels': 2, 'sample_rate': 48000, 'tid': 1, 'uid': None,
                        'default': True, 'forced': False, 'enabled': True,
                    }]
                }
            }
        ),
        (
            "MOV - no audio",
            # input
            "Blue_Sky_and_Clouds_Timelapse_0892__Videvo.mov",
            # expected output
            {
                "attachments": [],
                "tracks":
                {
                    'video':
                    [{
                        'fps': '25/1', 'language': None, 'length': 15600, 'width': 1920, 'height': 1080, 'bitrate': None, 'codec': 'HEVC/H.265/MPEG-H', 'tid': 0, 'uid': None,
                        'default': True, 'forced': False, 'enabled': True,
                    }]
                }
            }
        ),
        (
            "MP4 - image attachment",
            # input
            "Chess alert 🚨 This is why you need to protect your king 🚨 [Iwj5vgXMeVE].mp4",
            # expected output
            {
                "attachments":
                [
                    {
                        'tid': 0, 'uid': 7991968932496793124, 'content_type': 'image/png', 'file_name': 'cover.png'
                    }
                ],
                "tracks":
                {
                    'video':
                    [{
                        'fps': '60/1', 'language': None, 'length': 11583, 'width': 1080, 'height': 1112, 'bitrate': None, 'codec': 'VP9', 'tid': 0, 'uid': None,
                        'default': True, 'forced': False, 'enabled': True,
                    }],
                    'audio':
                    [{
                        'codec': 'AAC', 'language': 'und', 'length': None, 'channels': 2, 'sample_rate': 44100, 'tid': 1, 'uid': None,
                        'default': True, 'forced': False, 'enabled': True,
                    }]
                }
            }
        ),
    ]

    @parameterized.expand(test_videos_mkv)
    def test_video_mkvinfo_enriched(self, name, input, expected_streams):
        self.maxDiff = None
        input_file_name = get_video(input)
        file_info = video_utils.get_video_data_mkvmerge(input_file_name, enrich = True)

        file_info = remove_key(file_info, "uid")
        file_info = remove_key(file_info, "ffprobe_stream_index")
        expected_streams = remove_key(expected_streams, "uid")

        self.assertEqual(expected_streams, file_info)


if __name__ == '__main__':
    unittest.main()
