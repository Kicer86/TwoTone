
import logging
import os
import unittest
from collections.abc import Callable
from typing import cast
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from twotone.tools.melt import debug_routines, frame_comparison, mapping_validation, matching_analysis
from twotone.tools.melt.boundary_search import BoundarySearch
from twotone.tools.melt.melt_common import FrameSpan
from twotone.tools.melt.frame_comparison import (
    BoundaryVerifyContext,
    MatchingSide,
    VerifySide,
)
from twotone.tools.melt.pair_matcher import (
    GlobalLinearFit,
    MappingRelation,
    PairMatcher,
    SegmentsMappingResult,
)
from twotone.tools.melt.phash_cache import PhashCache
from twotone.tools.utils import (
    files_utils,
    generic_utils,
    image_utils,
    media_analysis,
    video_utils,
)


class _SyntheticHash:
    def __init__(self, path: str, distance: Callable[[str, str], int]):
        self.path = path
        self.distance = distance

    def __sub__(self, other: "_SyntheticHash") -> int:
        return self.distance(self.path, other.path)


class PairMatcherUnitTest(unittest.TestCase):
    """Unit tests for PairMatcher internal methods.

    These tests mock the shared metadata probe to avoid needing real video files,
    but use the real PairMatcher constructor. They target:
    - _extrapolate_through_low_entropy: 5% noise tolerance
    - snap_to_edges: snap threshold
    - find_boundary (via _look_for_boundaries): look_ahead robustness
    """

    def _make_pair_matcher(self, lhs_fps: float = 25.0, rhs_fps: float = 25.0) -> PairMatcher:
        """Create a PairMatcher using the real constructor with mocked externals."""
        fps_map = {"/fake/lhs.mp4": str(lhs_fps), "/fake/rhs.mp4": str(rhs_fps)}

        wd = files_utils.Workspace.temporary()
        self.addCleanup(wd.close)
        media_analysis_session = Mock(spec=media_analysis.MediaAnalysisSession)
        media_analysis_session.probe.side_effect = lambda path: media_analysis.MediaProbeResult(
            path,
            {},
            None,
            {"video": [{"fps": fps_map[path]}]},
        )
        pm = PairMatcher(
            interruption=generic_utils.InterruptibleProcess(),
            wd=wd.root,
            lhs_path="/fake/lhs.mp4",
            rhs_path="/fake/rhs.mp4",
            logger=logging.getLogger("test.PairMatcher"),
            media_analysis_session=media_analysis_session,
        )
        return pm

    @staticmethod
    def _validate(result: SegmentsMappingResult) -> None:
        """Apply the default melt acceptance check to a matcher result."""
        mapping_validation.validate_mapping(
            result,
            consumer="audio",
            lhs_id=1,
            rhs_id=2,
            max_temporary_frame_offset=mapping_validation.DEFAULT_MAX_TEMPORARY_FRAME_OFFSET,
            logger=logging.getLogger("test.mapping_validation"),
        )

    def _make_boundary_search(
        self, lhs_fps: float = 25.0, rhs_fps: float = 25.0,
    ) -> BoundarySearch:
        workspace = files_utils.Workspace.temporary()
        self.addCleanup(workspace.close)
        lhs = frame_comparison.MatchingSide.create(
            "/fake/lhs.mp4", "#1", lhs_fps, None, os.path.join(workspace.root, "lhs"),
        )
        rhs = frame_comparison.MatchingSide.create(
            "/fake/rhs.mp4", "#2", rhs_fps, None, os.path.join(workspace.root, "rhs"),
        )
        comparison = frame_comparison.FrameComparison(
            generic_utils.InterruptibleProcess(), logging.getLogger("test.FrameComparison"), lhs, rhs,
        )
        return BoundarySearch(logging.getLogger("test.BoundarySearch"), lhs, rhs, comparison)

    def test_reject_outliers_does_not_depend_on_global_random_state(self):
        matcher = self._make_pair_matcher()
        pairs = (
            [(timestamp, timestamp) for timestamp in range(0, 60_000, 10_000)]
            + [(timestamp, timestamp + 10_000) for timestamp in range(0, 60_000, 10_000)]
        )

        random_state = np.random.get_state()
        try:
            np.random.seed(0)
            first_result = matcher._reject_outliers(pairs)
            np.random.seed(1)
            second_result = matcher._reject_outliers(pairs)
        finally:
            np.random.set_state(random_state)

        self.assertEqual(first_result, second_result)

    def test_constructor_reuses_shared_probe_metadata(self):
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=24.0)

        self.assertEqual(pm.lhs.fps, 25.0)
        self.assertEqual(pm.rhs.fps, 24.0)
        self.assertEqual(
            [call.args[0] for call in pm.media_analysis.probe.call_args_list],
            [pm.lhs.path, pm.rhs.path],
        )

    def test_constructor_reads_display_aspect_with_sample_aspect_ratio(self):
        """An anamorphic 720x576 stream is displayed 16:9, a square-pixel one as stored."""
        probes = {
            "/fake/lhs.mp4": ({"streams": [{"index": 0, "sample_aspect_ratio": "64:45"}]},
                              {"fps": "25", "width": 720, "height": 576, "tid": 0}),
            "/fake/rhs.mp4": ({"streams": [{"index": 0, "sample_aspect_ratio": "1:1"}]},
                              {"fps": "25", "width": 1920, "height": 656, "tid": 0}),
        }
        wd = files_utils.Workspace.temporary()
        self.addCleanup(wd.close)
        session = Mock(spec=media_analysis.MediaAnalysisSession)
        session.probe.side_effect = lambda path: media_analysis.MediaProbeResult(
            path, probes[path][0], None, {"video": [probes[path][1]]},
        )

        pm = PairMatcher(
            interruption=generic_utils.InterruptibleProcess(),
            wd=wd.root,
            lhs_path="/fake/lhs.mp4",
            rhs_path="/fake/rhs.mp4",
            logger=logging.getLogger("test.PairMatcher"),
            media_analysis_session=session,
        )

        self.assertAlmostEqual(pm.lhs.display_aspect, 16 / 9)
        self.assertAlmostEqual(pm.rhs.display_aspect, 1920 / 656)

    def test_normalize_image_keeps_display_aspect(self):
        """Comparison images keep the displayed picture geometry instead of a square."""
        workspace = files_utils.Workspace.temporary()
        self.addCleanup(workspace.close)
        source = os.path.join(workspace.root, "frame.png")
        cv.imwrite(source, np.full((100, 200), 128, dtype=np.uint8))

        for display_aspect, expected_width in ((4.0, 1024), (None, 512)):
            with self.subTest(display_aspect=display_aspect):
                target = os.path.join(workspace.root, f"normalized_{display_aspect}.png")
                frame_comparison.normalize_image(source, target, display_aspect)
                self.assertEqual(
                    cv.imread(target, cv.IMREAD_GRAYSCALE).shape,
                    (frame_comparison.NORMALIZED_HEIGHT, expected_width),
                )

    def test_reject_outliers_is_deterministic(self):
        """Two equally supported timelines must not be picked at random.

        Repeated runs on one file pair have to keep the same scene anchors.
        """
        pm = self._make_pair_matcher()
        pairs = (
            [(index * 1000, index * 1000) for index in range(10)]
            + [(index * 1000 + 500, index * 1000 + 60500) for index in range(10)]
        )

        outcomes = {tuple(pm._reject_outliers(list(pairs))) for _ in range(30)}

        self.assertEqual(len(outcomes), 1)

    @staticmethod
    def _make_frames(timestamps: list[int], prefix: str = "fake") -> dict[int, dict]:
        """Build a synthetic FramesInfo dict with dummy paths."""
        return {ts: {"path": f"/{prefix}/{ts}.png", "frame_id": i} for i, ts in enumerate(timestamps)}

    @classmethod
    def _make_frames_at_fps(
        cls, frame_count: int, fps: float, prefix: str = "fake",
    ) -> dict[int, dict]:
        timestamps = [round(frame_id * 1000 / fps) for frame_id in range(frame_count)]
        return cls._make_frames(timestamps, prefix)

    @staticmethod
    def _timestamp_for_frame(frame_id: int, fps: float) -> int:
        return round(frame_id * 1000 / fps)

    def _frame_adjustment_case(
        self,
        pm: PairMatcher,
        distance: Callable[[int, int], int],
        *,
        lhs_timestamps: list[int] | None = None,
        rhs_timestamps: list[int] | None = None,
    ) -> tuple[dict[int, dict], dict[int, dict]]:
        lhs = self._make_frames(
            lhs_timestamps or [0, 40, 80, 120, 160, 200, 240], "lhs",
        )
        rhs = self._make_frames(
            rhs_timestamps or [0, 40, 80, 120, 160, 200, 240], "rhs",
        )
        frame_ids = {
            **{info["path"]: info["frame_id"] for info in lhs.values()},
            **{info["path"]: info["frame_id"] for info in rhs.values()},
        }
        phash_get = patch.object(
            pm.phash,
            "get",
            side_effect=lambda path: _SyntheticHash(
                path,
                lambda lhs_path, rhs_path: distance(
                    frame_ids[lhs_path], frame_ids[rhs_path],
                ),
            ),
        )
        phash_get.start()
        self.addCleanup(phash_get.stop)
        return lhs, rhs

    def test_frame_adjustment_uses_local_sequence_instead_of_single_best_frame(self):
        pm = self._make_pair_matcher()
        def distance(lhs_id: int, rhs_id: int) -> int:
            if lhs_id == 3 and rhs_id == 3:
                return 6
            if lhs_id - rhs_id == 1:
                return 8
            return 120

        lhs, rhs = self._frame_adjustment_case(pm, distance)

        pair = pm._best_phash_match(
            120, 80, lhs, rhs, timeline_ratio=1.0,
        )

        self.assertEqual(pair, (120, 80))

    def test_frame_adjustment_breaks_single_frame_tie_with_sequence_consistency(self):
        pm = self._make_pair_matcher()
        def distance(lhs_id: int, rhs_id: int) -> int:
            if lhs_id == 4 and rhs_id in (2, 3):
                return 10
            if lhs_id - rhs_id == 1:
                return 12
            return 120

        lhs, rhs = self._frame_adjustment_case(pm, distance)

        pair = pm._best_phash_match(
            120, 80, lhs, rhs, timeline_ratio=1.0,
        )

        self.assertEqual(pair, (120, 80))

    def test_frame_adjustment_can_still_correct_a_misaligned_scene_anchor(self):
        pm = self._make_pair_matcher()
        def distance(lhs_id: int, rhs_id: int) -> int:
            if lhs_id == 3 and rhs_id == 3:
                return 6
            if lhs_id - rhs_id == 1:
                return 8
            return 120

        lhs, rhs = self._frame_adjustment_case(pm, distance)

        pair = pm._best_phash_match(
            120, 120, lhs, rhs, timeline_ratio=1.0,
        )

        self.assertEqual(pair, (120, 80))

    def test_frame_adjustment_keeps_scene_anchor_when_sequence_similarity_is_weak(self):
        pm = self._make_pair_matcher()

        def distance(lhs_id: int, rhs_id: int) -> int:
            if lhs_id == rhs_id:
                return 78
            if lhs_id - rhs_id == 1:
                return 80
            return 120

        lhs, rhs = self._frame_adjustment_case(pm, distance)

        pair = pm._best_phash_match(
            120, 80, lhs, rhs, timeline_ratio=1.0,
        )

        self.assertEqual(pair, (120, 80))

    def test_frame_adjustment_applies_observed_timeline_ratio_to_sequence(self):
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=20.0)
        lhs, rhs = self._frame_adjustment_case(
            pm,
            lambda lhs_id, rhs_id: 8 if lhs_id - rhs_id == 1 else 120,
            lhs_timestamps=[0, 40, 80, 120, 160, 200, 240],
            rhs_timestamps=[0, 50, 100, 150, 200, 250, 300],
        )

        pair = pm._best_phash_match(
            120, 100, lhs, rhs, timeline_ratio=0.8,
        )

        self.assertEqual(pair, (120, 100))

    def test_history_uses_shorter_available_side(self):
        pm = self._make_pair_matcher()
        lhs = self._make_frames([0, 40, 80, 120], "lhs")
        rhs = self._make_frames([0, 80, 120], "rhs")

        def distance(lhs_path: str, rhs_path: str) -> int:
            lhs_timestamp = int(lhs_path.rsplit("/", 1)[1].split(".", 1)[0])
            rhs_timestamp = int(rhs_path.rsplit("/", 1)[1].split(".", 1)[0])
            return 4 if lhs_timestamp == rhs_timestamp else 100

        with patch.object(
            pm.phash,
            "get",
            side_effect=lambda path: _SyntheticHash(path, distance),
        ):
            accepted = pm._check_history((120, 120), lhs, rhs, cutoff=16)

        self.assertTrue(accepted)

    def test_history_rejects_unmatched_shorter_available_side(self):
        pm = self._make_pair_matcher()
        lhs = self._make_frames([0, 40, 80, 120], "lhs")
        rhs = self._make_frames([0, 80, 120], "rhs")

        with patch.object(
            pm.phash,
            "get",
            side_effect=lambda path: _SyntheticHash(
                path,
                lambda _lhs_path, _rhs_path: 100,
            ),
        ):
            accepted = pm._check_history((120, 120), lhs, rhs, cutoff=16)

        self.assertFalse(accepted)

    @staticmethod
    def _scene_analysis(
        path: str,
        candidates: list[tuple[int, float]],
    ) -> media_analysis.VideoScanResult:
        scene_candidates = tuple(
            media_analysis.SceneCandidate(timestamp, score)
            for timestamp, score in candidates
        )
        return media_analysis.VideoScanResult(
            path=path,
            features=media_analysis.MediaAnalysisFeature.SCENE_CHANGES,
            frames={},
            identity_samples=(),
            decode_error=None,
            scene_candidates=scene_candidates,
        )

    def test_scene_and_frame_stages_consume_one_shared_media_scan(self):
        pm = self._make_pair_matcher()
        analysis = media_analysis.VideoScanResult(
            path=pm.lhs.path,
            features=media_analysis.MediaAnalysisFeature.MATCHING,
            frames={0: {"frame_id": 0, "path": None}},
            identity_samples=(),
            decode_error=None,
            scene_candidates=(
                media_analysis.SceneCandidate(80, 0.2),
                media_analysis.SceneCandidate(120, 0.4),
            ),
        )
        with patch.object(video_utils, "detect_scene_changes", side_effect=AssertionError("legacy scene scan")), \
             patch.object(video_utils, "probe_frame_timestamps", side_effect=AssertionError("legacy frame probe")):
            scenes = pm._detect_scenes_for(analysis, pm.lhs.label)
            frames = pm._probe_frames_for(analysis, pm.lhs.label)

        self.assertEqual(scenes, [120])
        self.assertEqual(frames, {0: {"frame_id": 0, "path": None}})
        pm.media_analysis.fulfill.assert_not_called()

    def test_scene_detection_does_not_compare_scores_between_videos(self):
        pm = self._make_pair_matcher()
        lhs_analysis = media_analysis.VideoScanResult(
            path=pm.lhs.path,
            features=media_analysis.MediaAnalysisFeature.SCENE_CHANGES,
            frames={},
            identity_samples=(),
            decode_error=None,
            scene_candidates=tuple(
                media_analysis.SceneCandidate(timestamp, score)
                for timestamp, score in (
                    (100, 0.4),
                    (200, 0.25),
                    (300, 0.2),
                    (400, 0.15),
                )
            ),
        )
        rhs_analysis = media_analysis.VideoScanResult(
            path=pm.rhs.path,
            features=media_analysis.MediaAnalysisFeature.SCENE_CHANGES,
            frames={},
            identity_samples=(),
            decode_error=None,
            scene_candidates=tuple(
                media_analysis.SceneCandidate(timestamp, score)
                for timestamp, score in (
                    (100, 0.6),
                    (200, 0.5),
                    (300, 0.45),
                    (400, 0.4),
                    (500, 0.35),
                    (600, 0.2),
                )
            ),
        )

        lhs_scenes, rhs_scenes = pm._detect_scenes(lhs_analysis, rhs_analysis)

        self.assertEqual(lhs_scenes, [100])
        self.assertEqual(rhs_scenes, [100, 200, 300, 400, 500])


    def test_identical_timeline_uses_shared_media_scans(self):
        pm = self._make_pair_matcher()
        pm.lhs.duration_ms = 6000
        pm.rhs.duration_ms = 6000

        def scan(path: str, prefix: str) -> media_analysis.VideoScanResult:
            samples = tuple(
                media_analysis.VideoSample(timestamp, timestamp, index, f"/{prefix}/{timestamp}.png")
                for index, timestamp in enumerate((0, 1000, 2000, 3000, 4000, 5000, 5960))
            )
            return media_analysis.VideoScanResult(
                path=path,
                features=media_analysis.MediaAnalysisFeature.IDENTITY_SAMPLES,
                frames={},
                identity_samples=samples,
                decode_error=None,
            )

        session = Mock(spec=media_analysis.MediaAnalysisSession)
        session.result_for.return_value = None
        session.fulfill.side_effect = [
            scan(pm.lhs.path, "lhs"),
            scan(pm.rhs.path, "rhs"),
        ]
        pm.media_analysis = session

        with patch.object(frame_comparison.FrameComparison, "normalize_frames", side_effect=lambda frames, *_args, **_kwargs: frames), \
             patch.object(pm.phash, "get", return_value=0), \
             patch.object(PairMatcher, "_probe_frames", side_effect=AssertionError("legacy probe must not run")), \
             patch.object(video_utils, "extract_frames_at_ranges", side_effect=AssertionError("second decode must not run")):
            self.assertTrue(pm.has_identical_timeline_content())

        self.assertEqual(session.fulfill.call_count, 2)
        for call in session.fulfill.call_args_list:
            self.assertEqual(
                call.args[0].features,
                media_analysis.MediaAnalysisFeature.IDENTITY_SAMPLES,
            )
            self.assertEqual(call.kwargs, {"raise_on_error": True})

    def test_identity_check_requests_only_frame_timestamps_when_frame_rates_differ(self):
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=24.0)
        pm.lhs.duration_ms = 6000
        pm.rhs.duration_ms = 6000
        session = Mock(spec=media_analysis.MediaAnalysisSession)
        session.fulfill.side_effect = lambda request, **_kwargs: media_analysis.VideoScanResult(
            path=request.path,
            features=media_analysis.MediaAnalysisFeature.FRAME_TIMESTAMPS,
            frames={0: {"frame_id": 0, "path": None}},
            identity_samples=(),
            decode_error=None,
        )
        pm.media_analysis = session

        with patch.object(pm, "_extract_identity_samples", return_value=None):
            self.assertFalse(pm.has_identical_timeline_content())

        self.assertEqual(session.fulfill.call_count, 2)
        for call in session.fulfill.call_args_list:
            self.assertEqual(
                call.args[0].features,
                media_analysis.MediaAnalysisFeature.FRAME_TIMESTAMPS,
            )

    def test_pair_matcher_requests_fail_fast_media_analysis(self):
        pm = self._make_pair_matcher()
        scan = media_analysis.VideoScanResult(
            path=pm.lhs.path,
            features=media_analysis.MediaAnalysisFeature.IDENTITY_SAMPLES,
            frames={},
            identity_samples=(),
            decode_error="scan stopped after the first frame",
        )
        pm.media_analysis.fulfill.return_value = scan

        result = pm._analysis_result_for(
            pm.lhs.path,
            "#1",
            media_analysis.MediaAnalysisFeature.IDENTITY_SAMPLES,
        )

        self.assertIs(result, scan)
        pm.media_analysis.fulfill.assert_called_once_with(
            media_analysis.MediaAnalysisRequest(
                path=pm.lhs.path,
                label="#1",
                features=media_analysis.MediaAnalysisFeature.IDENTITY_SAMPLES,
            ),
            raise_on_error=True,
        )

    def test_identity_check_rejects_reused_sample_frame(self):
        pm = self._make_pair_matcher()
        pm.lhs.duration_ms = 6000
        pm.rhs.duration_ms = 6000
        samples = tuple(
            media_analysis.VideoSample(timestamp, 0, 0, "/sample/first.png")
            for timestamp in (0, 1000, 2000, 3000, 4000, 5000, 5960)
        )
        scan = media_analysis.VideoScanResult(
            path=pm.lhs.path,
            features=media_analysis.MediaAnalysisFeature.IDENTITY_SAMPLES,
            frames={},
            identity_samples=samples,
            decode_error=None,
        )

        with patch.object(frame_comparison.FrameComparison, "normalize_frames") as normalize:
            self.assertFalse(pm._scans_have_identical_timeline_content(scan, scan))

        normalize.assert_not_called()

    def test_single_pair_boundary_search_uses_rhs_over_lhs_fps_ratio(self):
        search = self._make_boundary_search(lhs_fps=25.0, rhs_fps=50.0)
        lhs = self._make_frames([0, 500, 1000, 1500], "lhs")
        rhs = self._make_frames([0, 500, 1000, 1500], "rhs")
        ratios = []

        def keep_boundary(context, _gap_seconds):
            ratios.append(context.ratio)
            return context.anchor, False

        with patch.object(search, "_edge_content_matches", return_value=False), \
             patch.object(search, "_find_boundary", side_effect=keep_boundary):
            search.look_for_boundaries(
                lhs,
                rhs,
                (1000, 500),
                (1000, 500),
                cutoff=20,
                extrapolate=False,
            )

        self.assertEqual(ratios, [2.0, 2.0])

    # ---- _extrapolate_through_low_entropy ----

    def test_extrapolate_pure_low_entropy_lhs_extends(self):
        """When all frames between boundary and edge are low-entropy, extrapolation happens."""
        search = self._make_boundary_search()

        # 100 frames at 40ms intervals from 0..3960ms
        lhs_keys = list(range(0, 4000, 40))
        rhs_keys = list(range(0, 4000, 40))
        lhs = self._make_frames(lhs_keys)
        rhs = self._make_frames(rhs_keys)

        boundary = (2000, 2000)

        with patch.object(frame_comparison, 'is_rich', return_value=False):
            result = search.extrapolate_through_low_entropy(
                lhs, rhs, boundary, ratio=1.0,
                direction=-1, entered_low_entropy=True,
            )

        # Should extrapolate to LHS edge (0ms) and snap RHS to nearest frame
        self.assertEqual(result[0], 0)
        self.assertEqual(result[1], 0)

    def test_extrapolate_not_entered_low_entropy_noop(self):
        """When entered_low_entropy=False, boundary is returned unchanged."""
        search = self._make_boundary_search()
        lhs = self._make_frames([0, 1000, 2000])
        rhs = self._make_frames([0, 1000, 2000])
        boundary = (1000, 1000)

        result = search.extrapolate_through_low_entropy(
            lhs, rhs, boundary, ratio=1.0,
            direction=-1, entered_low_entropy=False,
        )

        self.assertEqual(result, boundary)

    def test_extrapolate_all_high_entropy_gap_refuses(self):
        """When all gap frames are high-entropy, extrapolation is refused."""
        search = self._make_boundary_search()
        lhs = self._make_frames(list(range(0, 4000, 40)))
        rhs = self._make_frames(list(range(0, 4000, 40)))
        boundary = (2000, 2000)

        with patch.object(frame_comparison, 'is_rich', return_value=True):
            result = search.extrapolate_through_low_entropy(
                lhs, rhs, boundary, ratio=1.0,
                direction=-1, entered_low_entropy=True,
            )

        self.assertEqual(result, boundary)

    def test_extrapolate_noise_below_5pct_accepts(self):
        """When < 5% of gap frames are high-entropy, extrapolation proceeds."""
        search = self._make_boundary_search()

        # 200 frames from 0..7960ms at 40ms intervals
        lhs_keys = list(range(0, 8000, 40))
        rhs_keys = list(range(0, 8000, 40))
        lhs = self._make_frames(lhs_keys)
        rhs = self._make_frames(rhs_keys)

        boundary = (4000, 4000)
        # Gap: frames 0..3960 (100 frames), make 3 of them (3%) "rich"
        noisy_timestamps = {120, 2000, 3600}  # 3 out of 100 = 3%

        def mock_is_rich(path: str) -> bool:
            ts = int(path.split("/")[-1].replace(".png", ""))
            return ts in noisy_timestamps

        with patch.object(frame_comparison, 'is_rich', side_effect=mock_is_rich):
            result = search.extrapolate_through_low_entropy(
                lhs, rhs, boundary, ratio=1.0,
                direction=-1, entered_low_entropy=True,
            )

        # Should extrapolate — 3% noise is below 5% threshold
        self.assertEqual(result[0], 0)

    def test_extrapolate_noise_above_5pct_refuses(self):
        """When > 5% of gap frames are high-entropy, extrapolation is refused."""
        search = self._make_boundary_search()

        lhs_keys = list(range(0, 8000, 40))
        rhs_keys = list(range(0, 8000, 40))
        lhs = self._make_frames(lhs_keys)
        rhs = self._make_frames(rhs_keys)

        boundary = (4000, 4000)
        # Gap: frames 0..3960 (100 frames), make 10 of them (10%) "rich"
        noisy_timestamps = set(range(0, 400, 40))  # 10 out of 100 = 10%

        def mock_is_rich(path: str) -> bool:
            ts = int(path.split("/")[-1].replace(".png", ""))
            return ts in noisy_timestamps

        with patch.object(frame_comparison, 'is_rich', side_effect=mock_is_rich):
            result = search.extrapolate_through_low_entropy(
                lhs, rhs, boundary, ratio=1.0,
                direction=-1, entered_low_entropy=True,
            )

        # Should refuse — 10% noise exceeds 5% threshold
        self.assertEqual(result, boundary)

    def test_extrapolate_end_direction(self):
        """Extrapolation works in the forward (end) direction too."""
        search = self._make_boundary_search()

        lhs_keys = list(range(0, 8000, 40))
        rhs_keys = list(range(0, 8000, 40))
        lhs = self._make_frames(lhs_keys)
        rhs = self._make_frames(rhs_keys)

        boundary = (4000, 4000)

        with patch.object(frame_comparison, 'is_rich', return_value=False):
            result = search.extrapolate_through_low_entropy(
                lhs, rhs, boundary, ratio=1.0,
                direction=1, entered_low_entropy=True,
            )

        # Should extrapolate to LHS end edge
        self.assertEqual(result[0], lhs_keys[-1])

    def test_extrapolate_rhs_high_entropy_refuses(self):
        """When LHS is low-entropy but RHS gap is high-entropy, extrapolation is refused."""
        search = self._make_boundary_search()

        lhs_keys = list(range(0, 8000, 40))
        rhs_keys = list(range(0, 8000, 40))
        lhs = self._make_frames(lhs_keys, prefix="lhs")
        rhs = self._make_frames(rhs_keys, prefix="rhs")

        boundary = (4000, 4000)

        def smart_mock(path: str) -> bool:
            if path.startswith("/lhs/"):
                return False   # LHS gap: all low-entropy
            if path.startswith("/rhs/"):
                return True    # RHS gap: all high-entropy
            return False

        with patch.object(frame_comparison, 'is_rich', side_effect=smart_mock):
            result = search.extrapolate_through_low_entropy(
                lhs, rhs, boundary, ratio=1.0,
                direction=-1, entered_low_entropy=True,
            )

        # RHS is all high-entropy → should refuse
        self.assertEqual(result, boundary)

    # ---- snap_to_edges ----

    def test_snap_within_4_frames_snaps(self):
        """Pairs within 4 frames of edge should snap to video boundary."""
        search = self._make_boundary_search(lhs_fps=25.0, rhs_fps=25.0)
        # threshold = 4 * 1000 / 25 = 160ms

        search.lhs.all_frames = self._make_frames([0, 40, 80, 100, 5000, 9900, 9960, 10000])
        search.rhs.all_frames = self._make_frames([0, 40, 80, 100, 5000, 9900, 9960, 10000])

        matching_pairs = [(100, 100), (5000, 5000), (9900, 9900)]

        with patch.object(video_utils, 'get_video_duration', return_value=10000):
            result = search.snap_to_edges(matching_pairs, snap_frames=4)

        # 100ms is within 160ms threshold → snap to 0
        self.assertEqual(result[0], (0, 0))
        # 10000 - 9900 = 100ms is within 160ms threshold → snap to duration
        self.assertEqual(result[-1], (10000, 10000))

    def test_snap_beyond_4_frames_no_snap(self):
        """Pairs beyond 4 frames of edge should NOT snap."""
        search = self._make_boundary_search(lhs_fps=25.0, rhs_fps=25.0)
        # threshold = 160ms

        search.lhs.all_frames = self._make_frames([0, 200, 5000, 9700, 10000])
        search.rhs.all_frames = self._make_frames([0, 200, 5000, 9700, 10000])

        matching_pairs = [(200, 200), (5000, 5000), (9700, 9700)]

        with patch.object(video_utils, 'get_video_duration', return_value=10000):
            result = search.snap_to_edges(matching_pairs, snap_frames=4)

        # 200ms > 160ms → no snap
        self.assertEqual(result[0], (200, 200))
        # 10000 - 9700 = 300ms > 160ms → no snap
        self.assertEqual(result[-1], (9700, 9700))

    def test_snap_asymmetric_fps(self):
        """With different FPS per side, thresholds apply independently."""
        search = self._make_boundary_search(lhs_fps=25.0, rhs_fps=50.0)
        # LHS threshold = 4 * 1000 / 25 = 160ms
        # RHS threshold = 4 * 1000 / 50 = 80ms

        search.lhs.all_frames = self._make_frames([0, 100, 5000, 10000])
        search.rhs.all_frames = self._make_frames([0, 90, 5000, 10000])

        matching_pairs = [(100, 90), (5000, 5000)]

        with patch.object(video_utils, 'get_video_duration', return_value=10000):
            result = search.snap_to_edges(matching_pairs, snap_frames=4)

        # LHS: 100ms <= 160ms → snaps
        self.assertEqual(result[0][0], 0)
        # RHS: 90ms > 80ms → does NOT snap
        self.assertEqual(result[0][1], 90)

    def test_snap_uses_video_track_length_not_container_duration(self):
        """The last pair snaps to the video's end, not a longer container end."""
        search = self._make_boundary_search(lhs_fps=25.0, rhs_fps=25.0)
        # The container also spans an audio track that outlasts the video.
        search.lhs.duration_ms = 9960
        search.rhs.duration_ms = 9960

        search.lhs.all_frames = self._make_frames([0, 40, 80, 100, 5000, 9900, 9960])
        search.rhs.all_frames = self._make_frames([0, 40, 80, 100, 5000, 9900, 9960])

        matching_pairs = [(100, 100), (5000, 5000), (9900, 9900)]

        with patch.object(video_utils, 'get_video_duration', return_value=10000):
            result = search.snap_to_edges(matching_pairs, snap_frames=4)

        self.assertEqual(result[0], (0, 0))
        self.assertEqual(result[-1], (9960, 9960))

    def test_snap_measures_last_edge_from_the_first_decoded_frame(self):
        """A video starting at 2 s with a 4 s track ends at 6 s, not 4 s."""
        search = self._make_boundary_search(lhs_fps=25.0, rhs_fps=25.0)
        search.lhs.duration_ms = 4000
        search.rhs.duration_ms = 4000
        keys = list(range(2000, 6000, 40))
        search.lhs.all_frames = self._make_frames(keys)
        search.rhs.all_frames = self._make_frames(keys)

        matching_pairs = [(2000, 2000), (4000, 4000), (5920, 5920)]

        with patch.object(video_utils, 'get_video_duration', return_value=6000):
            result = search.snap_to_edges(matching_pairs, snap_frames=4)

        self.assertEqual(result, [(2000, 2000), (4000, 4000), (6000, 6000)])

    def test_snap_never_moves_the_last_pair_inward(self):
        """A track length shorter than the decoded frames keeps the last pair."""
        search = self._make_boundary_search(lhs_fps=25.0, rhs_fps=25.0)
        search.lhs.duration_ms = 9000
        search.rhs.duration_ms = 9000
        keys = list(range(0, 10000, 40))
        search.lhs.all_frames = self._make_frames(keys)
        search.rhs.all_frames = self._make_frames(keys)

        matching_pairs = [(400, 400), (5000, 5000), (9920, 9920)]

        with patch.object(video_utils, 'get_video_duration', return_value=10000):
            result = search.snap_to_edges(matching_pairs, snap_frames=4)

        self.assertEqual(result[-1], (9920, 9920))

    # ---- detect_global_linear ----
    #
    # detect_global_linear only *detects* the frame relation (slope / intercept /
    # constant-offset / precise audio time-scale).  It no longer decides the
    # first/last common pair — the boundaries come from the content/entropy-aware
    # walk (covered by the integration tests), which uses the fit as a predictor
    # and stops at genuine divergence.  These unit tests therefore assert the
    # detection and the precision of the fit, not extrapolated boundaries.

    def test_constant_offset_detected(self):
        """A constant +3 frame offset is detected as slope=1, intercept=-3."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)
        # frame offset lhs-rhs = +3 frames
        matching_pairs = [
            (2120, 2000),
            (4120, 4000),
            (6120, 6000),
            (8120, 8000),
        ]

        lhs_frames = self._make_frames(list(range(0, 10040, 40)), prefix="lhs")
        rhs_frames = self._make_frames(list(range(0, 10040, 40)), prefix="rhs")

        fit = pm.detect_global_linear(matching_pairs, lhs_frames, rhs_frames)

        self.assertIsNotNone(fit)
        self.assertTrue(fit.is_constant_offset)
        self.assertEqual(fit.slope, 1.0)
        self.assertEqual(fit.intercept, -3.0)   # rhs_frame = lhs_frame - 3
        self.assertAlmostEqual(fit.time_scale, 1.0, places=6)   # same fps, same speed

    def test_constant_offset_logs_technical_details_at_debug_and_summary_at_info(self):
        """Constant-offset logs should keep technical details out of info."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)
        matching_pairs = [
            (2120, 2000),
            (4120, 4000),
            (6120, 6000),
            (8120, 8000),
        ]

        lhs_frames = self._make_frames(list(range(0, 10040, 40)), prefix="lhs")
        rhs_frames = self._make_frames(list(range(0, 10040, 40)), prefix="rhs")

        with self.assertLogs("test.PairMatcher", level="DEBUG") as captured:
            pm.detect_global_linear(matching_pairs, lhs_frames, rhs_frames)

        debug_messages = [
            record.getMessage() for record in captured.records
            if record.levelno == logging.DEBUG
        ]
        info_messages = [
            record.getMessage() for record in captured.records
            if record.levelno == logging.INFO
        ]

        self.assertTrue(any(
            "Constant offset detected: 3 frame(s) (median=3.0, std=0.00)." in message
            for message in debug_messages
        ))
        self.assertFalse(any("median=" in message for message in info_messages))
        self.assertTrue(any(
            "Files #1 and #2 share content with" in message
            for message in info_messages
        ))
        self.assertTrue(any(
            "small constant frame offset of 3 frame(s)" in message
            for message in info_messages
        ))

    def test_constant_offset_negative(self):
        """A negative offset (rhs ahead of lhs) is detected as intercept=+3."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)

        matching_pairs = [
            (2000, 2120),
            (4000, 4120),
            (6000, 6120),
        ]

        lhs_frames = self._make_frames(list(range(0, 10040, 40)), prefix="lhs")
        rhs_frames = self._make_frames(list(range(0, 10040, 40)), prefix="rhs")

        fit = pm.detect_global_linear(matching_pairs, lhs_frames, rhs_frames)

        self.assertIsNotNone(fit)
        self.assertTrue(fit.is_constant_offset)
        self.assertEqual(fit.slope, 1.0)
        self.assertEqual(fit.intercept, 3.0)   # rhs_frame = lhs_frame + 3
        self.assertAlmostEqual(fit.time_scale, 1.0, places=6)

    def test_constant_offset_zero(self):
        """Identical timing is detected as slope=1, intercept=0."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)

        matching_pairs = [
            (2000, 2000),
            (4000, 4000),
            (6000, 6000),
            (8000, 8000),
        ]

        lhs_frames = self._make_frames(list(range(0, 10040, 40)), prefix="lhs")
        rhs_frames = self._make_frames(list(range(0, 10040, 40)), prefix="rhs")

        fit = pm.detect_global_linear(matching_pairs, lhs_frames, rhs_frames)

        self.assertIsNotNone(fit)
        self.assertTrue(fit.is_constant_offset)
        self.assertEqual(fit.slope, 1.0)
        self.assertEqual(fit.intercept, 0.0)
        self.assertAlmostEqual(fit.time_scale, 1.0, places=6)

    def test_global_linear_uses_presentation_slots_across_empty_frame_gap(self):
        """Empty decoder slots must not look like a permanent frame offset."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)
        lhs_frames = self._make_frames(list(range(0, 20040, 40)), prefix="lhs")
        # The rhs decoder exposes frame zero and then resumes at 480 ms.  Its
        # decode ordinals are shifted by 11, but presentation slots still line
        # up exactly with lhs.
        rhs_frames = self._make_frames([0, *range(480, 20040, 40)], prefix="rhs")
        matching_pairs = [(2000, 2000), (8000, 8000), (14000, 14000), (20000, 20000)]

        fit = pm.detect_global_linear(matching_pairs, lhs_frames, rhs_frames)

        self.assertIsNotNone(fit)
        self.assertTrue(fit.is_constant_offset)
        self.assertEqual(fit.slope, 1.0)
        self.assertEqual(fit.intercept, 0.0)
        self.assertAlmostEqual(fit.time_scale, 1.0, places=6)

    def test_global_linear_does_not_accumulate_approximate_fps_error(self):
        """Nominal FPS may classify local slots but must not create long-term drift."""
        reported_rhs_fps = 73 / 3
        actual_rhs_fps = 24 * 1.015
        pm = self._make_pair_matcher(lhs_fps=24.0, rhs_fps=reported_rhs_fps)
        lhs_frames = self._make_frames_at_fps(10001, 24.0, prefix="lhs")
        rhs_frames = self._make_frames_at_fps(10001, actual_rhs_fps, prefix="rhs")
        matching_frame_ids = [1000, 4000, 7000, 9000]
        matching_pairs = [
            (
                self._timestamp_for_frame(frame_id, 24.0),
                self._timestamp_for_frame(frame_id, actual_rhs_fps),
            )
            for frame_id in matching_frame_ids
        ]

        fit = pm.detect_global_linear(matching_pairs, lhs_frames, rhs_frames)

        self.assertIsNotNone(fit)
        self.assertTrue(fit.is_constant_offset)
        self.assertEqual(fit.slope, 1.0)
        self.assertEqual(fit.intercept, 0.0)

    def test_constant_offset_rejected_high_std(self):
        """When frame-number offsets vary too much (std > 1), returns None."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)
        # frame offsets: 3, 5, 1 → std ≈ 1.63 > 1.0; span too small for drift
        matching_pairs = [
            (2120, 2000),
            (4200, 4000),
            (6040, 6000),
        ]

        lhs_frames = self._make_frames(list(range(0, 10040, 40)), prefix="lhs")
        rhs_frames = self._make_frames(list(range(0, 10040, 40)), prefix="rhs")

        fit = pm.detect_global_linear(matching_pairs, lhs_frames, rhs_frames)

        self.assertIsNone(fit)

    def test_constant_offset_rejected_growing_offsets(self):
        """Growing offsets over a short span fit neither constant offset nor drift."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)
        # frame offsets: 2, 4, 6, 8 → std ≈ 2.24 > 1.0; span 156 frames < min 250
        matching_pairs = [
            (2080, 2000),
            (4160, 4000),
            (6240, 6000),
            (8320, 8000),
        ]

        lhs_frames = self._make_frames(list(range(0, 10040, 40)), prefix="lhs")
        rhs_frames = self._make_frames(list(range(0, 10040, 40)), prefix="rhs")

        fit = pm.detect_global_linear(matching_pairs, lhs_frames, rhs_frames)

        self.assertIsNone(fit)

    def test_linear_frame_drift_detected(self):
        """A 23/24 frame-count conversion (same speed) is detected as a drift."""
        pm = self._make_pair_matcher(lhs_fps=24.0, rhs_fps=23.0)

        # RHS has 23 frames for each 24 LHS frames while preserving playback
        # time: rhs_frame = 23/24 * lhs_frame + 1.
        lhs_frames = self._make_frames_at_fps(10001, 24.0, prefix="lhs")
        rhs_frames = self._make_frames_at_fps(9590, 23.0, prefix="rhs")

        matching_frame_ids = [1000, 4000, 7000, 9000]
        matching_pairs = [
            (
                self._timestamp_for_frame(lhs_id, 24.0),
                self._timestamp_for_frame(int(round((23 / 24) * lhs_id + 1)), 23.0),
            )
            for lhs_id in matching_frame_ids
        ]

        fit = pm.detect_global_linear(matching_pairs, lhs_frames, rhs_frames)

        self.assertIsNotNone(fit)
        self.assertFalse(fit.is_constant_offset)
        self.assertAlmostEqual(fit.slope, 23 / 24, places=3)
        # 23/24 frames scaled by 24/23 fps → same playback speed, no audio stretch.
        self.assertAlmostEqual(fit.time_scale, 1.0, places=2)

    def test_global_linear_accepts_time_scaled_drift(self):
        """A near-identity frame slope with an FPS speed change yields time_scale != 1."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=26.5)

        lhs_frames = self._make_frames_at_fps(10001, 25.0, prefix="lhs")
        rhs_frames = self._make_frames_at_fps(10291, 26.5, prefix="rhs")

        matching_frame_ids = [1000, 4000, 7000, 9000]
        matching_pairs = [
            (
                self._timestamp_for_frame(lhs_id, 25.0),
                self._timestamp_for_frame(int(round(1.028 * lhs_id)), 26.5),
            )
            for lhs_id in matching_frame_ids
        ]

        fit = pm.detect_global_linear(matching_pairs, lhs_frames, rhs_frames)

        self.assertIsNotNone(fit)
        self.assertFalse(fit.is_constant_offset)
        self.assertAlmostEqual(fit.slope, 1.028, places=3)
        # slope 1.028 * 25/26.5 ≈ 0.9698 → a real speed change, audio time-scaled.
        self.assertAlmostEqual(fit.time_scale, 1.028 * 25 / 26.5, places=4)
        self.assertGreater(abs(fit.time_scale - 1.0), 0.02)

    def test_linear_frame_drift_rejects_extreme_slope_delta(self):
        """Extreme frame-count conversion is not a near-identity drift → None."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)

        lhs_frames = self._make_frames_at_fps(10001, 25.0, prefix="lhs")
        rhs_frames = self._make_frames_at_fps(11001, 25.0, prefix="rhs")

        matching_frame_ids = [1000, 4000, 7000, 9000]
        matching_pairs = [
            (
                self._timestamp_for_frame(lhs_id, 25.0),
                self._timestamp_for_frame(int(round(1.08 * lhs_id + 1)), 25.0),
            )
            for lhs_id in matching_frame_ids
        ]

        fit = pm.detect_global_linear(matching_pairs, lhs_frames, rhs_frames)

        self.assertIsNone(fit)

    def test_constant_offset_two_nearby_pairs_are_insufficient(self):
        """Two nearby pairs do not cover enough content to prove a constant offset."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)

        matching_pairs = [(2120, 2000), (4120, 4000)]

        lhs_frames = self._make_frames(list(range(0, 10040, 40)), prefix="lhs")
        rhs_frames = self._make_frames(list(range(0, 10040, 40)), prefix="rhs")

        fit = pm.detect_global_linear(matching_pairs, lhs_frames, rhs_frames)

        self.assertIsNone(fit)

    def test_constant_offset_two_widely_separated_pairs_are_sufficient(self):
        """Two distant pairs can prove the constant frame offset seen on Ubuntu CI."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)

        lhs_frames = self._make_frames(list(range(480, 60441, 40)), prefix="lhs")
        rhs_frames = self._make_frames(list(range(0, 60441, 40)), prefix="rhs")
        matching_pairs = [
            (10480, 10480),
            (50480, 50480),
        ]

        fit = pm.detect_global_linear(matching_pairs, lhs_frames, rhs_frames)

        self.assertIsNotNone(fit)
        self.assertTrue(fit.is_constant_offset)
        self.assertEqual(fit.slope, 1.0)
        # The lhs stream starts 12 presentation frames later, but its first
        # decoded frame still has ordinal zero.
        self.assertEqual(fit.intercept, 12.0)

    def test_constant_offset_slight_jitter_within_tolerance(self):
        """Small jitter (< 1 frame) in frame-number offsets is still a constant offset."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)
        # frame offsets: 3, 3, 4, 3 → std ≈ 0.43 < 1.0, median 3
        matching_pairs = [
            (2120, 2000),
            (4120, 4000),
            (6160, 6000),
            (8120, 8000),
        ]

        lhs_frames = self._make_frames(list(range(0, 10040, 40)), prefix="lhs")
        rhs_frames = self._make_frames(list(range(0, 10040, 40)), prefix="rhs")

        fit = pm.detect_global_linear(matching_pairs, lhs_frames, rhs_frames)

        self.assertIsNotNone(fit)
        self.assertTrue(fit.is_constant_offset)
        self.assertEqual(fit.slope, 1.0)
        self.assertEqual(fit.intercept, -3.0)   # median offset 3

    def test_constant_offset_different_fps(self):
        """Same frames at different FPS (PAL speedup) → slope=1, time_scale=lhs/rhs fps."""
        pm = self._make_pair_matcher(lhs_fps=20.0, rhs_fps=25.0)
        # lhs_frame_ms=50ms, rhs_frame_ms=40ms; frame offset k=3
        matching_pairs = [
            (2500, 1880),   # LHS frame 50, RHS frame 47
            (5000, 3880),   # LHS frame 100, RHS frame 97
            (7500, 5880),   # LHS frame 150, RHS frame 147
        ]

        lhs_frames = self._make_frames(list(range(0, 10050, 50)), prefix="lhs")
        rhs_frames = self._make_frames(list(range(0, 8040, 40)), prefix="rhs")

        fit = pm.detect_global_linear(matching_pairs, lhs_frames, rhs_frames)

        self.assertIsNotNone(fit)
        self.assertTrue(fit.is_constant_offset)
        self.assertEqual(fit.slope, 1.0)
        self.assertEqual(fit.intercept, -3.0)
        # Same frames played at 20 vs 25 fps → a real 0.8x speed change.
        self.assertAlmostEqual(fit.time_scale, 20.0 / 25.0, places=6)

    def test_constant_offset_reports_implausible_speed_change(self):
        """The matcher reports what the frames show; plausibility is judged later."""
        pm = self._make_pair_matcher(lhs_fps=10.0, rhs_fps=25.0)
        matching_pairs = [
            (5000, 1880),    # LHS frame 50, RHS frame 47
            (10000, 3880),   # LHS frame 100, RHS frame 97
            (15000, 5880),   # LHS frame 150, RHS frame 147
        ]

        lhs_frames = self._make_frames(list(range(0, 20100, 100)), prefix="lhs")
        rhs_frames = self._make_frames(list(range(0, 8040, 40)), prefix="rhs")

        fit = pm.detect_global_linear(matching_pairs, lhs_frames, rhs_frames)

        self.assertIsNotNone(fit)
        self.assertTrue(fit.is_constant_offset)
        self.assertEqual(fit.slope, 1.0)
        self.assertAlmostEqual(fit.time_scale, 10.0 / 25.0, places=6)

    def test_create_segments_mapping_verified_extrapolation_for_global_linear(self):
        """Global-linear uses the fit's verified extrapolation, not the refine walk."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)
        pm.lhs.all_dir = "/tmp/lhs_all"
        pm.rhs.all_dir = "/tmp/rhs_all"
        pm.lhs.boundary_dir = "/tmp/lhs_boundary"
        pm.rhs.boundary_dir = "/tmp/rhs_boundary"
        pm.lhs.normalized_dir = "/tmp/lhs_norm"
        pm.rhs.normalized_dir = "/tmp/rhs_norm"
        pm.debug_wd = "/tmp/debug"

        class FakePhash:
            def get(self, path):
                return 0

        pm.phash = FakePhash()

        lhs_probed = self._make_frames([0, 40, 80], prefix="lhs_raw")
        rhs_probed = self._make_frames([0, 40, 80], prefix="rhs_raw")
        analyses = {
            pm.lhs.path: media_analysis.VideoScanResult(
                pm.lhs.path,
                media_analysis.MediaAnalysisFeature.MATCHING,
                lhs_probed,
                (),
                None,
                (media_analysis.SceneCandidate(40, 0.4),),
            ),
            pm.rhs.path: media_analysis.VideoScanResult(
                pm.rhs.path,
                media_analysis.MediaAnalysisFeature.MATCHING,
                rhs_probed,
                (),
                None,
                (media_analysis.SceneCandidate(40, 0.4),),
            ),
        }
        extrapolated_pairs = [(0, 0), (10000, 9880)]
        fit = GlobalLinearFit(slope=1.0, intercept=-3.0, is_constant_offset=True, time_scale=0.96)

        def fake_extract(_video_path, target_dir, _ranges, probed_metadata, **_kwargs):
            for ts, info in probed_metadata.items():
                info["path"] = f"{target_dir}/{ts}.png"

        def fake_normalize(frames_info, wd, *, display_aspect, desc="Normalizing frames", prefix=""):
            return {
                ts: {"path": f"{wd}/{prefix}{ts}.png", "frame_id": info["frame_id"]}
                for ts, info in frames_info.items()
            }

        with patch.object(
                 pm.media_analysis,
                 "fulfill",
                 side_effect=lambda request, **_kwargs: analyses[request.path],
             ) as scan, \
             patch.object(video_utils, 'extract_frames_at_ranges', side_effect=fake_extract), \
             patch('twotone.tools.melt.pair_matcher.DebugRoutines') as debug_cls, \
             patch.object(frame_comparison.FrameComparison, 'normalize_frames', side_effect=fake_normalize), \
             patch.object(PairMatcher, '_make_pairs', return_value=[(40, 40)]), \
             patch.object(PairMatcher, 'detect_global_linear', return_value=fit), \
             patch.object(BoundarySearch, 'extrapolate_and_verify_global_linear', return_value=extrapolated_pairs) as extrap, \
             patch.object(PairMatcher, '_extract_and_refine_boundaries', side_effect=AssertionError("refine walk must not run for global-linear")), \
             patch.object(BoundarySearch, 'snap_to_edges', side_effect=AssertionError("edge snap must not run for global-linear")):

            debug = debug_cls.return_value
            debug.dump_frames.return_value = None
            debug.dump_matches.return_value = None

            result = pm.create_segments_mapping()

        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)
        self.assertEqual(scan.call_count, 2)
        for call in scan.call_args_list:
            self.assertEqual(
                call.args[0].features,
                media_analysis.MediaAnalysisFeature.MATCHING,
            )
        # Boundaries come from the fit's content-verified extrapolation.
        extrap.assert_called_once()
        self.assertEqual(result.mapping, extrapolated_pairs)

    def test_create_segments_mapping_accepts_discontinuity_resolved_by_refinement(self):
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)
        initial_pairs = [(0, 0), (10000, 9600)]
        refined_pairs = [(0, 0), (5000, 4800), (10000, 9600)]
        extrapolated_pairs = [(0, 0), (10000, 9600)]
        initial_fit = GlobalLinearFit(1.0, 0.0, True, 1.0)
        refined_fit = GlobalLinearFit(1.0, -5.0, True, 1.0)
        gap = (0, 10000, 0, 9600, 400)

        with patch.object(pm, '_analysis_result_for'), \
             patch.object(pm, '_detect_scenes', return_value=([], [])), \
             patch.object(pm, '_probe_frames'), \
             patch.object(pm, '_extract_scene_frames', return_value=([], [])), \
             patch.object(pm, '_normalize_extracted', return_value=({}, {})), \
             patch.object(pm, '_match_key_frames', return_value=initial_pairs), \
             patch.object(
                 pm,
                 '_refine_global_linear_discontinuities',
                 return_value=refined_pairs,
             ), \
             patch.object(pm, '_log_relation_diagnostics'), \
             patch.object(
                 PairMatcher,
                 'detect_global_linear',
                 side_effect=[initial_fit, refined_fit],
             ) as detect, \
             patch.object(
                 matching_analysis,
                 'classify_global_linear_discontinuities',
                 side_effect=[
                     matching_analysis.GlobalLinearDiscontinuityReport([gap], []),
                     matching_analysis.GlobalLinearDiscontinuityReport([], []),
                     matching_analysis.GlobalLinearDiscontinuityReport([], []),
                     matching_analysis.GlobalLinearDiscontinuityReport([], []),
                 ],
             ), \
             patch.object(
                 BoundarySearch,
                 'extrapolate_and_verify_global_linear',
                 return_value=extrapolated_pairs,
             ) as extrap, \
             patch('twotone.tools.melt.pair_matcher.DebugRoutines'):
            result = pm.create_segments_mapping()

        self.assertEqual(result.mapping, extrapolated_pairs)
        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)
        self.assertEqual(result.frame_slope, refined_fit.slope)
        self.assertEqual(detect.call_args_list[1].args[0], refined_pairs)
        self.assertEqual(extrap.call_args.args[0], refined_pairs)

    def test_create_segments_mapping_removes_false_pair_before_scene_refinement(self):
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)
        initial_pairs = [(0, 0), (5000, 4400), (10000, 10000)]
        cleaned_pairs = [(0, 0), (10000, 10000)]
        initial_fit = GlobalLinearFit(1.0, 0.0, True, 1.0)
        cleaned_fit = GlobalLinearFit(1.0, 0.0, True, 1.0)
        gap = (0, 5000, 0, 4400, 600)

        with patch.object(pm, '_analysis_result_for'), \
             patch.object(pm, '_detect_scenes', return_value=([], [])), \
             patch.object(pm, '_probe_frames'), \
             patch.object(pm, '_extract_scene_frames', return_value=([], [])), \
             patch.object(pm, '_normalize_extracted', return_value=({}, {})), \
             patch.object(pm, '_match_key_frames', return_value=initial_pairs), \
             patch.object(pm, '_log_relation_diagnostics'), \
             patch.object(
                 pm,
                 '_drop_pairs_breaking_local_linearity',
                 return_value=cleaned_pairs,
             ) as drop, \
             patch.object(
                 pm,
                 '_refine_global_linear_discontinuities',
                 side_effect=AssertionError("resolved false pair reached scene refinement"),
             ), \
             patch.object(
                 PairMatcher,
                 'detect_global_linear',
                 side_effect=[initial_fit, cleaned_fit],
             ), \
             patch.object(
                 matching_analysis,
                 'classify_global_linear_discontinuities',
                 side_effect=[
                     matching_analysis.GlobalLinearDiscontinuityReport([gap], []),
                     matching_analysis.GlobalLinearDiscontinuityReport([], []),
                 ],
             ), \
             patch.object(
                 BoundarySearch,
                 'extrapolate_and_verify_global_linear',
                 return_value=cleaned_pairs,
             ), \
             patch('twotone.tools.melt.pair_matcher.DebugRoutines'):
            result = pm.create_segments_mapping()

        self.assertEqual(result.mapping, cleaned_pairs)
        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)
        drop.assert_called_once_with(initial_pairs, frame_slope=1.0)

    def test_create_segments_mapping_revalidates_relation_after_refinement(self):
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)
        pm.lhs.all_frames = self._make_frames(
            list(range(0, 1900001, 40)), prefix="lhs"
        )
        pm.rhs.all_frames = self._make_frames(
            list(range(0, 1900001, 40)), prefix="rhs"
        )
        initial_pairs = [
            (i * 100000, i * 100000 - (600 if i == 9 else 0))
            for i in range(20)
        ]
        refined_pairs = sorted({
            *initial_pairs,
            *(
                (
                    timestamp,
                    timestamp - round(
                        (1 - abs(timestamp - 900000) / 100000) * 600 / 40
                    ) * 40,
                )
                for timestamp in range(805000, 1000000, 5000)
            ),
        })

        initial_fit = pm.detect_global_linear(
            initial_pairs, pm.lhs.all_frames, pm.rhs.all_frames,
        )
        self.assertIsNotNone(initial_fit)
        self.assertIsNone(
            pm.detect_global_linear(
                refined_pairs, pm.lhs.all_frames, pm.rhs.all_frames,
            )
        )

        with patch.object(pm, '_analysis_result_for'), \
             patch.object(pm, '_detect_scenes', return_value=([], [])), \
             patch.object(pm, '_probe_frames'), \
             patch.object(pm, '_extract_scene_frames', return_value=([], [])), \
             patch.object(pm, '_normalize_extracted', return_value=({}, {})), \
             patch.object(pm, '_match_key_frames', return_value=initial_pairs), \
             patch.object(
                 pm,
                 '_refine_global_linear_discontinuities',
                 return_value=refined_pairs,
             ), \
             patch.object(pm, '_log_relation_diagnostics'), \
             patch.object(
                 pm.boundary_search,
                 'extrapolate_and_verify_global_linear',
                 side_effect=AssertionError("obsolete fit used for boundary prediction"),
             ), \
             patch.object(
                 pm,
                 '_extract_and_refine_boundaries',
                 return_value=refined_pairs,
             ) as refine_boundaries, \
             patch.object(pm.boundary_search, 'snap_to_edges', return_value=refined_pairs), \
             patch('twotone.tools.melt.pair_matcher.DebugRoutines'):
            result = pm.create_segments_mapping()

        self.assertEqual(result.mapping, refined_pairs)
        self.assertEqual(result.relation, MappingRelation.GENERIC)
        self.assertIsNone(result.frame_slope)
        refine_boundaries.assert_called_once()

    def test_create_segments_mapping_reports_generic_content_gaps(self):
        # 20 s of the source are missing between the second and third pair.
        pairs = [(0, 0), (100000, 100000), (200000, 180000), (300000, 280000)]
        pm = self._make_pair_matcher()

        with patch.object(pm, '_analysis_result_for'), \
             patch.object(pm, '_detect_scenes', return_value=([], [])), \
             patch.object(pm, '_probe_frames'), \
             patch.object(pm, '_extract_scene_frames', return_value=([], [])), \
             patch.object(pm, '_normalize_extracted', return_value=({}, {})), \
             patch.object(pm, '_match_key_frames', return_value=pairs), \
             patch.object(pm, '_log_relation_diagnostics'), \
             patch.object(pm, 'detect_global_linear', return_value=None), \
             patch.object(pm, '_extract_and_refine_boundaries', return_value=pairs), \
             patch.object(pm.boundary_search, 'snap_to_edges', return_value=pairs), \
             patch('twotone.tools.melt.pair_matcher.DebugRoutines'):
            result = pm.create_segments_mapping()

        self.assertEqual(result.relation, MappingRelation.GENERIC)
        self.assertEqual(
            [gap[:4] for gap in result.generic_content_discontinuities],
            [(100000, 200000, 100000, 180000)],
        )
        self.assertEqual(result.content_discontinuities, ())

    def test_create_segments_mapping_keeps_unresolved_sparse_steps(self):
        seeds = {
            "sparse_cut": [(i * 100000, i * 100000 - (600 if i >= 2 else 0))
                           for i in range(8)],
            "opposite_edits": [(i * 100000, i * 100000 - (600 if i == 5 else 0))
                               for i in range(12)],
        }
        for name, pairs in seeds.items():
            with self.subTest(name=name):
                pm = self._make_pair_matcher()
                pm.lhs.all_frames = self._make_frames_at_fps(27501, 25.0, "lhs")
                pm.rhs.all_frames = self._make_frames_at_fps(27501, 25.0, "rhs")
                fit = pm.detect_global_linear(pairs, pm.lhs.all_frames, pm.rhs.all_frames)
                self.assertIsNotNone(fit)
                suspected = matching_analysis.find_global_linear_content_discontinuities(
                    pairs, pm.lhs.all_frames, pm.rhs.all_frames,
                    frame_slope=fit.slope, lhs_fps=25.0, rhs_fps=25.0,
                )
                self.assertEqual(len(suspected), 1 if name == "sparse_cut" else 2)

                # Real orchestration, fit, detector and bounded refinement; no
                # additional scene evidence is available to resolve these steps.
                with patch.object(pm, '_analysis_result_for', return_value=self._scene_analysis("fake", [])), \
                     patch.object(pm, '_detect_scenes', return_value=([], [])), \
                     patch.object(pm, '_probe_frames'), \
                     patch.object(pm, '_extract_scene_frames', return_value=([], [])), \
                     patch.object(pm, '_normalize_extracted', return_value=({}, {})), \
                     patch.object(pm, '_make_pairs', return_value=pairs), \
                     patch.object(pm, '_log_relation_diagnostics'), \
                     patch.object(debug_routines, 'summarize_pairs'), \
                     patch.object(pm.boundary_search, 'extrapolate_and_verify_global_linear', return_value=pairs) as extrapolate, \
                     patch('twotone.tools.melt.pair_matcher.DebugRoutines'):
                    result = pm.create_segments_mapping()
                self.assertTrue(result.content_discontinuities)
                if name == "sparse_cut":
                    # A gap in the shared content leaves nothing to extend.
                    extrapolate.assert_not_called()
                else:
                    # A shift that returns keeps the shared content continuous;
                    # whether it is tolerated is the validation's decision.
                    extrapolate.assert_called_once()
                with self.assertRaises(RuntimeError) as raised:
                    self._validate(result)
                self.assertIn("local frame-sequence difference", str(raised.exception))
                if name == "opposite_edits":
                    self.assertIn("--max-temporary-frame-offset 15", str(raised.exception))
                else:
                    self.assertNotIn("--max-temporary-frame-offset", str(raised.exception))

    def test_create_segments_mapping_dumps_discontinuities_only_when_refused(self):
        # A 15-frame offset that returns at the next anchor: extracting every
        # frame it spans is needed only when validation refuses it.
        pairs = [(i * 100000, i * 100000 - (600 if i == 5 else 0)) for i in range(12)]
        pm = self._make_pair_matcher()
        pm.lhs.all_frames = self._make_frames_at_fps(27501, 25.0, "lhs")
        pm.rhs.all_frames = self._make_frames_at_fps(27501, 25.0, "rhs")

        with patch.object(pm, '_analysis_result_for', return_value=self._scene_analysis("fake", [])), \
             patch.object(pm, '_detect_scenes', return_value=([], [])), \
             patch.object(pm, '_probe_frames'), \
             patch.object(pm, '_extract_scene_frames', return_value=([], [])), \
             patch.object(pm, '_normalize_extracted', return_value=({}, {})), \
             patch.object(pm, '_make_pairs', return_value=pairs), \
             patch.object(pm, '_log_relation_diagnostics'), \
             patch.object(debug_routines, 'summarize_pairs'), \
             patch.object(pm.boundary_search, 'extrapolate_and_verify_global_linear', return_value=pairs), \
             patch('twotone.tools.melt.pair_matcher.DebugRoutines') as debug_type:
            dump = debug_type.return_value.dump_content_discontinuities
            dump.return_value = "/tmp/content-debug"
            result = pm.create_segments_mapping()
        self.assertTrue(result.content_discontinuities)
        dump.assert_not_called()

        with self.assertLogs("test.mapping_validation", level="WARNING"):
            mapping_validation.validate_mapping(
                result,
                consumer="audio",
                lhs_id=1,
                rhs_id=2,
                max_temporary_frame_offset=15.0,
                logger=logging.getLogger("test.mapping_validation"),
            )
        dump.assert_not_called()

        with self.assertRaisesRegex(RuntimeError, "include /tmp/content-debug"):
            self._validate(result)
        dump.assert_called_once()

    def test_create_segments_mapping_keeps_unresolved_outer_steps(self):
        for edge in ("first", "last"):
            for reverse in (False, True):
                with self.subTest(edge=edge, reverse=reverse):
                    pm = self._make_pair_matcher()
                    pm.lhs.all_frames = self._make_frames_at_fps(47501, 25.0, "lhs")
                    pm.rhs.all_frames = self._make_frames_at_fps(47501, 25.0, "rhs")
                    pairs = [(i * 100000, i * 100000 - (3000 if i >= (1 if edge == "first" else 19) else 0))
                             for i in range(20)]
                    if reverse:
                        pairs = [(rhs, lhs) for lhs, rhs in pairs]
                    fit = pm.detect_global_linear(pairs, pm.lhs.all_frames, pm.rhs.all_frames)
                    self.assertIsNotNone(fit)
                    suspected = matching_analysis.find_global_linear_content_discontinuities(
                        pairs, pm.lhs.all_frames, pm.rhs.all_frames,
                        frame_slope=fit.slope, lhs_fps=25.0, rhs_fps=25.0,
                    )
                    self.assertEqual(len(suspected), 1)
                    self.assertEqual(abs(suspected[0][-1]), 3000)

                    # Keep the real fit, detector and refinement orchestration.
                    # No visual evidence resolves this long, bracketed interval.
                    with patch.object(pm, '_analysis_result_for', return_value=self._scene_analysis("fake", [])), \
                         patch.object(pm, '_detect_scenes', return_value=([], [])), \
                         patch.object(pm, '_probe_frames'), \
                         patch.object(pm, '_extract_scene_frames', return_value=([], [])), \
                         patch.object(pm, '_normalize_extracted', return_value=({}, {})), \
                         patch.object(pm, '_make_pairs', return_value=pairs), \
                         patch.object(pm, '_log_relation_diagnostics'), \
                         patch.object(debug_routines, 'summarize_pairs'), \
                         patch.object(pm.boundary_search, 'extrapolate_and_verify_global_linear', return_value=pairs) as extrapolate, \
                         patch('twotone.tools.melt.pair_matcher.DebugRoutines'):
                        result = pm.create_segments_mapping()
                    extrapolate.assert_not_called()
                    self.assertTrue(result.content_discontinuities)
                    with self.assertRaisesRegex(RuntimeError, "local frame-sequence difference"):
                        self._validate(result)

    def test_create_segments_mapping_preserves_pts_step_before_boundary_prediction(self):
        for reverse, refine in ((False, False), (True, False), (False, True)):
            with self.subTest(reverse=reverse, refine=refine):
                pm = self._make_pair_matcher()
                pm.lhs.all_frames = self._make_frames_at_fps(48000, 25.0, "lhs")
                pm.rhs.all_frames = self._make_frames(
                    [i * 40 + (3000 if i >= 40000 else 0) for i in range(48000)], "rhs",
                )
                pairs = [(j * 100000, j * 100000 + (3000 if j >= 16 else 0)) for j in range(20)]
                if reverse:
                    pm.lhs.all_frames, pm.rhs.all_frames = pm.rhs.all_frames, pm.lhs.all_frames
                    pairs = [(rhs, lhs) for lhs, rhs in pairs]
                initial_pairs = list(pairs)
                if refine:
                    # Refinement can also expose smooth timing variation that
                    # invalidates the fit. The independent PTS step must still
                    # block generic boundary search and audio execution.
                    initial_pairs[9] = (900000, 899400)
                    pairs = sorted({
                        *initial_pairs,
                        *((t, t - round((1 - abs(t - 900000) / 100000) * 600 / 40) * 40)
                          for t in range(805000, 1000000, 5000)),
                    })
                    self.assertIsNone(pm.detect_global_linear(pairs, pm.lhs.all_frames, pm.rhs.all_frames))
                self.assertIsNotNone(pm.detect_global_linear(initial_pairs, pm.lhs.all_frames, pm.rhs.all_frames))
                with patch.object(pm, '_analysis_result_for', return_value=self._scene_analysis("fake", [])), \
                     patch.object(pm, '_detect_scenes', return_value=([], [])), \
                     patch.object(pm, '_probe_frames'), \
                     patch.object(pm, '_extract_scene_frames', return_value=([], [])), \
                     patch.object(pm, '_normalize_extracted', return_value=({}, {})), \
                     patch.object(pm, '_match_key_frames', return_value=initial_pairs), \
                     patch.object(
                         pm,
                         '_refine_global_linear_discontinuities',
                         return_value=pairs,
                     ), \
                     patch.object(debug_routines, 'summarize_pairs'), \
                     patch.object(pm.boundary_search, 'extrapolate_and_verify_global_linear', return_value=pairs) as extrapolate, \
                     patch.object(pm, '_extract_and_refine_boundaries', return_value=pairs) as generic, \
                     patch('twotone.tools.melt.pair_matcher.DebugRoutines') as debug_type:
                    debug_type.return_value.dump_timing_discontinuities.return_value = "/tmp/timing-debug"
                    result = pm.create_segments_mapping()
                self.assertEqual(result.mapping, pairs)
                self.assertEqual(len(result.timing_discontinuities), 1)
                self.assertEqual(abs(result.timing_discontinuities[0][-1]), 3000)
                self.assertEqual(
                    result.timing_discontinuity_debug_path,
                    "/tmp/timing-debug",
                )
                debug_type.return_value.dump_timing_discontinuities.assert_called_once()
                extrapolate.assert_not_called()
                generic.assert_not_called()

    def test_create_segments_mapping_preserves_linear_pts_with_nominal_fps_rounding(self):
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=24.99)
        # Both transfers have the same brief VFR cadence (60/20 ms instead
        # of 40/40 ms), with a constant two-second stream offset. Rounding
        # 60 ms to nominal frame slots differs at 25 versus 24.99 fps, but
        # every observed timestamp and decoded ordinal still agrees.
        timestamps = [
            i * 40 + (20 if 40000 <= i < 40020 and i % 2 else 0)
            for i in range(48000)
        ]
        pm.lhs.all_frames = self._make_frames(timestamps, "lhs")
        pm.rhs.all_frames = self._make_frames([t + 2000 for t in timestamps], "rhs")
        pairs = [(timestamps[i], timestamps[i] + 2000) for i in range(0, 48000, 2500)]
        self.assertIsNotNone(pm.detect_global_linear(pairs, pm.lhs.all_frames, pm.rhs.all_frames))

        # Only media I/O and boundary images are mocked. Keep the real fit,
        # discontinuity classifier and final mapping policy.
        with patch.object(pm, '_analysis_result_for'), \
             patch.object(pm, '_detect_scenes', return_value=([], [])), \
             patch.object(pm, '_probe_frames'), \
             patch.object(pm, '_extract_scene_frames', return_value=([], [])), \
             patch.object(pm, '_normalize_extracted', return_value=({}, {})), \
             patch.object(pm, '_make_pairs', return_value=pairs), \
             patch.object(debug_routines, 'summarize_pairs'), \
             patch.object(pm.boundary_search, 'extrapolate_and_verify_global_linear', return_value=pairs), \
             patch('twotone.tools.melt.pair_matcher.DebugRoutines'):
            result = pm.create_segments_mapping()

        self.assertEqual(result.mapping, pairs)
        self.assertEqual(result.timing_discontinuities, ())
        self.assertEqual(result.content_discontinuities, ())
        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)

    # ---- _extrapolate_and_verify_global_linear ----

    def _make_pm_with_frames(self, lhs_ts, rhs_ts):
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)
        pm.lhs.all_frames = self._make_frames(lhs_ts, prefix="lhs")
        pm.rhs.all_frames = self._make_frames(rhs_ts, prefix="rhs")
        return pm

    def _make_frame_comparison(self, lhs_ts, rhs_ts):
        search = self._make_boundary_search(lhs_fps=25.0, rhs_fps=25.0)
        search.lhs.all_frames = self._make_frames(lhs_ts, prefix="lhs")
        search.rhs.all_frames = self._make_frames(rhs_ts, prefix="rhs")
        return search.comparison

    @staticmethod
    def _patch_verify_ctx():
        """Patch the verify-context builder — the tests patch the consumer
        (_boundary_content_matches), so the real builder's image work is
        neither needed nor possible on the fake frame paths."""
        return patch.object(
            frame_comparison.FrameComparison,
            'build_boundary_verify_context',
            return_value=None,
        )

    def _make_verify_ctx(self, phash_values: dict, cutoff: float,
                         lhs_images: dict, rhs_images: dict) -> BoundaryVerifyContext:
        """Build a context with pre-seeded comparison images and a fake phash."""
        class FakePhash:
            def get(self, path):
                return phash_values[path]

        def side(images):
            return VerifySide(
                MatchingSide.create("/fake", "#1", 25.0, None, "/fake_wd"),
                crop_fn=None, comparison_cache=dict(images),
            )

        return BoundaryVerifyContext(
            lhs=side(lhs_images), rhs=side(rhs_images),
            phash=cast(PhashCache, FakePhash()), cutoff=cutoff,
        )

    def test_verified_extrapolation_extends_to_edges_when_content_matches(self):
        """When the extrapolated boundary frames verify, the boundary reaches the edge."""
        pm = self._make_pm_with_frames(list(range(0, 10040, 40)), list(range(0, 10040, 40)))
        # Zero offset, matches only in the middle of the video.
        matching_pairs = [(4000, 4000), (6000, 6000)]

        with self._patch_verify_ctx(), \
             patch.object(frame_comparison.FrameComparison, 'boundary_content_matches', return_value=True):
            result = pm.boundary_search.extrapolate_and_verify_global_linear(
                matching_pairs)

        self.assertEqual(result[0], (0, 0))
        self.assertEqual(result[-1], (10000, 10000))

    def test_verified_extrapolation_fits_all_observed_pairs_with_noisy_outer_anchor(self):
        pm = self._make_pm_with_frames(
            [0, 490, 61560],
            [0, 500, 62791],
        )
        matching_pairs = [
            (6250, 6416), (8700, 8875), (11397, 11625),
            (13235, 13500), (16258, 16583), (21813, 22250),
            (23570, 24041), (25694, 26208), (26838, 27375),
            (32066, 32708), (37132, 37875), (41666, 42500),
            (42279, 43125), (47426, 48375), (51511, 52541),
            (55555, 56666), (57720, 58875),
        ]
        pm.lhs.all_frames.update(self._make_frames(
            [lhs_ts for lhs_ts, _ in matching_pairs], prefix="lhs_match",
        ))
        pm.rhs.all_frames.update(self._make_frames(
            [rhs_ts for _, rhs_ts in matching_pairs], prefix="rhs_match",
        ))

        with self._patch_verify_ctx(), patch.object(
            BoundarySearch, '_maybe_insert_verified_boundary',
        ) as insert_boundary:
            pm.boundary_search.extrapolate_and_verify_global_linear(
                matching_pairs
            )

        slopes = [call.args[2] for call in insert_boundary.call_args_list]
        intercepts = [call.args[3] for call in insert_boundary.call_args_list]
        self.assertEqual(len(slopes), 2)
        for slope in slopes:
            self.assertAlmostEqual(slope, 1.02, delta=0.0001)
        for intercept in intercepts:
            self.assertLess(abs(intercept), 0.1 * 1000 / pm.rhs.fps)

    def test_verified_extrapolation_predictor_uses_observed_timestamps_directly(self):
        pm = self._make_pair_matcher(lhs_fps=20.0, rhs_fps=25.0)
        pm.lhs.all_frames = self._make_frames(
            [0, 2000, 4000, 6000, 8000, 10000], prefix="lhs",
        )
        pm.rhs.all_frames = self._make_frames(
            [1000, 2600, 4200, 5800, 7400, 9000], prefix="rhs",
        )
        matching_pairs = [(2000, 2600), (4000, 4200), (6000, 5800), (8000, 7400)]

        with self._patch_verify_ctx(), patch.object(
            BoundarySearch, '_maybe_insert_verified_boundary',
        ) as insert_boundary:
            pm.boundary_search.extrapolate_and_verify_global_linear(
                matching_pairs
            )

        for call in insert_boundary.call_args_list:
            self.assertAlmostEqual(call.args[2], 0.8)
            self.assertAlmostEqual(call.args[3], 1000.0)

    def test_verified_extrapolation_does_not_round_verified_overlap_inward(self):
        pm = self._make_pm_with_frames(
            [490, 62009],
            [0, 64030],
        )
        matching_pairs = [
            (6290, 5994), (8700, 8545), (13194, 13222),
            (16217, 16369), (16544, 16709), (21813, 22151),
            (25694, 26232), (26879, 27465), (27736, 28358),
            (37132, 38137), (43341, 44600), (47426, 48852),
            (51470, 53061), (52573, 54209), (55555, 57312),
        ]
        pm.lhs.all_frames.update(self._make_frames(
            [lhs_ts for lhs_ts, _ in matching_pairs], prefix="lhs_match",
        ))
        pm.rhs.all_frames.update(self._make_frames(
            [rhs_ts for _, rhs_ts in matching_pairs], prefix="rhs_match",
        ))

        with self._patch_verify_ctx(), patch.object(
            frame_comparison.FrameComparison, 'boundary_content_matches', return_value=True,
        ):
            result = pm.boundary_search.extrapolate_and_verify_global_linear(
                matching_pairs
            )

        self.assertEqual(result[0], (490, 0))
        self.assertEqual(result[-1], (62009, 64030))

    def test_verified_extrapolation_preserves_sparse_outro_timeline(self):
        """A held black outro uses its timeline edge, not its decode ordinal."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)
        pm.lhs.all_frames = self._make_frames(list(range(0, 10040, 40)), prefix="lhs")
        pm.rhs.all_frames = self._make_frames(
            [*range(0, 9640, 40), 10000], prefix="rhs",
        )
        matching_pairs = [(4000, 4000), (6000, 6000), (9000, 9000)]

        with self._patch_verify_ctx(), \
             patch.object(frame_comparison.FrameComparison, 'boundary_content_matches', return_value=True):
            result = pm.boundary_search.extrapolate_and_verify_global_linear(
                matching_pairs
            )

        self.assertEqual(result[-1], (10000, 10000))

    def test_verified_extrapolation_crosses_held_frames_on_either_side(self):
        dense = list(range(0, 10040, 40))
        for side in ("lhs", "rhs"):
            for sparse in ([0, *range(2000, 10040, 40)], [*range(0, 8040, 40), 10000]):
                with self.subTest(side=side, sparse_start=sparse[1]):
                    pm = self._make_pm_with_frames(
                        sparse if side == "lhs" else dense,
                        sparse if side == "rhs" else dense,
                    )
                    with self._patch_verify_ctx(), \
                         patch.object(frame_comparison.FrameComparison, 'boundary_content_matches', return_value=True) as verify:
                        result = pm.boundary_search.extrapolate_and_verify_global_linear(
                            [(4000, 4000), (6000, 6000)]
                        )
                    self.assertEqual(result[0], (0, 0))
                    self.assertEqual(result[-1], (10000, 10000))
                    # The image comes from the preceding decoded frame, not
                    # the nearest frame (which can lie in the future).
                    held, sample = (0, 1600) if sparse[1] == 2000 else (8000, 9840)
                    pair = (held, sample) if side == "lhs" else (sample, held)
                    self.assertIn((None, *pair), [call.args for call in verify.call_args_list])

    def test_verified_extrapolation_crosses_different_held_ranges_on_both_sides(self):
        """Each side resolves its own empty slots to its displayed frame."""
        pm = self._make_pm_with_frames(
            [0, *range(2000, 10040, 40)],
            [*range(0, 8040, 40), 10000],
        )

        with self._patch_verify_ctx(), \
             patch.object(frame_comparison.FrameComparison, 'boundary_content_matches', return_value=True) as verify:
            result = pm.boundary_search.extrapolate_and_verify_global_linear(
                [(4000, 4000), (6000, 6000)]
            )

        self.assertEqual(result[0], (0, 0))
        self.assertEqual(result[-1], (10000, 10000))
        calls = [call.args for call in verify.call_args_list]
        self.assertIn((None, 0, 1600), calls)
        self.assertIn((None, 9840, 8000), calls)

    def test_verified_extrapolation_keeps_sample_time_inside_held_frame(self):
        for side in ("lhs", "rhs"):
            with self.subTest(side=side):
                sparse = [0, *range(2000, 10040, 40)]
                dense = list(range(0, 10040, 40))
                pm = self._make_pm_with_frames(
                    sparse if side == "lhs" else dense,
                    dense if side == "lhs" else sparse,
                )
                # Projected overlap starts at slot 10 (400ms) on the
                # sparse side, while its displayed image still has PTS 0.
                pairs = [(4000, 3600), (6000, 5600)] if side == "lhs" else [(3600, 4000), (5600, 6000)]
                with self._patch_verify_ctx(), \
                     patch.object(frame_comparison.FrameComparison, 'boundary_content_matches', return_value=True):
                    result = pm.boundary_search.extrapolate_and_verify_global_linear(
                        pairs
                    )
                self.assertEqual(result[0], (400, 0) if side == "lhs" else (0, 400))

    def test_verified_extrapolation_rejects_divergent_held_tail_on_either_side(self):
        for side in ("lhs", "rhs"):
            with self.subTest(side=side):
                dense = list(range(0, 10040, 40))
                sparse = [*range(0, 6040, 40), 10000]
                pm = self._make_pm_with_frames(
                    sparse if side == "lhs" else dense,
                    dense if side == "lhs" else sparse,
                )

                def matches(_ctx, lhs_ts, rhs_ts):
                    # The held picture diverges; only the final black frame
                    # matches again. It must not bridge the different outro.
                    return lhs_ts == rhs_ts

                with self._patch_verify_ctx(), \
                     patch.object(frame_comparison.FrameComparison, 'boundary_content_matches', side_effect=matches) as verify, \
                     patch.object(BoundarySearch, '_is_recovery_boundary_match', return_value=False):
                    result = pm.boundary_search.extrapolate_and_verify_global_linear(
                        [(2000, 2000), (6000, 6000)]
                    )
                self.assertEqual(result[-1], (6000, 6000))
                self.assertTrue(any(max(call.args[1:]) > 6000 for call in verify.call_args_list))
                self.assertNotIn((None, 10000, 10000), [call.args for call in verify.call_args_list])

    def test_verified_extrapolation_checks_sparse_intro_before_black_edge(self):
        """A black edge must not hide divergent content after empty AVI slots."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)
        pm.lhs.all_frames = self._make_frames(
            [0, *range(960, 10040, 40)], prefix="lhs",
        )
        pm.rhs.all_frames = self._make_frames(
            list(range(0, 10040, 40)), prefix="rhs",
        )
        matching_pairs = [(1000, 1000), (4000, 4000), (8000, 8000)]

        def content_matches(_ctx, lhs_ts, rhs_ts):
            # The shared body and the isolated black edge match, but the intro
            # between them differs and must stop boundary extension.
            return lhs_ts == rhs_ts and (lhs_ts == 0 or lhs_ts >= 1000)

        with self._patch_verify_ctx(), \
             patch.object(frame_comparison.FrameComparison, 'boundary_content_matches', side_effect=content_matches), \
             patch.object(BoundarySearch, '_is_recovery_boundary_match', return_value=False):
            result = pm.boundary_search.extrapolate_and_verify_global_linear(
                matching_pairs
            )

        self.assertEqual(result[0], (1000, 1000))

    def test_verified_extrapolation_stops_at_outermost_match_when_divergent(self):
        """When the extrapolated boundary frames do NOT verify, the boundary stays put."""
        pm = self._make_pm_with_frames(list(range(0, 10040, 40)), list(range(0, 10040, 40)))
        matching_pairs = [(3000, 3000), (6000, 6000)]

        with self._patch_verify_ctx(), \
             patch.object(frame_comparison.FrameComparison, 'boundary_content_matches', return_value=False):
            result = pm.boundary_search.extrapolate_and_verify_global_linear(
                matching_pairs)

        # No extension — divergent intro/outro is not crossed.
        self.assertEqual(result[0], (3000, 3000))
        self.assertEqual(result[-1], (6000, 6000))

    def test_verified_extrapolation_recovers_after_temporary_degradation(self):
        """A bounded blurry region must not hide matching rich content before it."""
        pm = self._make_pm_with_frames(
            list(range(0, 10040, 40)),
            list(range(0, 10040, 40)),
        )

        def matches(_context, lhs_timestamp, rhs_timestamp):
            return lhs_timestamp == rhs_timestamp and not 2000 <= lhs_timestamp < 6000

        with self._patch_verify_ctx(), \
             patch.object(
                 frame_comparison.FrameComparison,
                 'boundary_content_matches',
                 side_effect=matches,
             ), \
             patch.object(BoundarySearch, '_is_recovery_boundary_match', return_value=True):
            result = pm.boundary_search.extrapolate_and_verify_global_linear(
                [(6000, 6000), (8000, 8000)]
            )

        self.assertEqual(result[0], (0, 0))

    def test_verified_extrapolation_does_not_recover_through_black_edge(self):
        """Several shared black samples cannot bridge a divergent intro."""
        pm = self._make_pm_with_frames(
            list(range(0, 10040, 40)),
            list(range(0, 10040, 40)),
        )

        def matches(_context, lhs_timestamp, rhs_timestamp):
            return lhs_timestamp == rhs_timestamp and lhs_timestamp < 2000

        with self._patch_verify_ctx(), \
             patch.object(
                 frame_comparison.FrameComparison,
                 'boundary_content_matches',
                 side_effect=matches,
             ), \
             patch.object(BoundarySearch, '_is_recovery_boundary_match', return_value=False):
            result = pm.boundary_search.extrapolate_and_verify_global_linear(
                [(6000, 6000), (8000, 8000)]
            )

        self.assertEqual(result[0], (6000, 6000))

    def test_boundary_recovery_uses_phash_for_flat_lit_frames(self):
        """Recovery evidence must not depend on an encoder-sensitive entropy cutoff."""
        pm = self._make_pm_with_frames([0], [0])
        matching = self._make_verify_ctx(
            {"/l.png": 0, "/r.png": 80},
            cutoff=96,
            lhs_images={0: "/l.png"},
            rhs_images={0: "/r.png"},
        )
        divergent = self._make_verify_ctx(
            {"/l.png": 0, "/r.png": 124},
            cutoff=96,
            lhs_images={0: "/l.png"},
            rhs_images={0: "/r.png"},
        )

        with self._patch_entropy({"/l.png": 3.0, "/r.png": 3.0}):
            self.assertTrue(
                pm.boundary_search._is_recovery_boundary_match(matching, 0, 0)
            )
            self.assertFalse(
                pm.boundary_search._is_recovery_boundary_match(divergent, 0, 0)
            )
        with self._patch_entropy({"/l.png": 0.0, "/r.png": 0.0}):
            self.assertFalse(
                pm.boundary_search._is_recovery_boundary_match(matching, 0, 0)
            )

    def test_verified_extrapolation_snaps_equal_length_lead_in_to_edge(self):
        """A small fit residual at the lhs edge snaps the rhs onto its edge → (0,0)."""
        pm = self._make_pm_with_frames(list(range(0, 10040, 40)), list(range(0, 10040, 40)))
        matching_pairs = [(4000, 4120), (6000, 6120)]
        # rhs_frame = lhs_frame + 3 → at lhs edge (0) the line predicts rhs frame 3;
        # within snap tolerance of the rhs edge, so it maps edge-to-edge.

        with self._patch_verify_ctx(), \
             patch.object(frame_comparison.FrameComparison, 'boundary_content_matches', return_value=True):
            result = pm.boundary_search.extrapolate_and_verify_global_linear(
                matching_pairs)

        self.assertEqual(result[0], (0, 0))

    def test_verified_extrapolation_keeps_offset_lead_in_position(self):
        """A large offset (2s vs 6s black) is far past the snap tolerance and is kept."""
        pm = self._make_pm_with_frames(list(range(0, 10040, 40)), list(range(0, 10040, 40)))
        matching_pairs = [(4000, 6000), (6000, 8000)]
        # rhs_frame = lhs_frame + 50 (a 2s offset) → at lhs edge (0) the line
        # predicts rhs frame 50 (2000ms), well past the snap tolerance.

        with self._patch_verify_ctx(), \
             patch.object(frame_comparison.FrameComparison, 'boundary_content_matches', return_value=True):
            result = pm.boundary_search.extrapolate_and_verify_global_linear(
                matching_pairs)

        self.assertEqual(result[0], (0, 2000))

    @staticmethod
    def _patch_entropy(values: dict):
        """Patch image entropy per comparison-image path."""
        return patch.object(image_utils, 'image_entropy', side_effect=lambda path: values[path])

    def test_boundary_content_matches_accepts_both_black(self):
        """Two low-entropy (black) boundary frames verify as a shared lead-in/out."""
        comparison = self._make_frame_comparison([0, 40], [0, 40])
        # No phash values — both-black short-circuits before any hash lookup.
        ctx = self._make_verify_ctx({}, cutoff=16,
                                    lhs_images={0: "/l.png"}, rhs_images={0: "/r.png"})
        with self._patch_entropy({"/l.png": 0.5, "/r.png": 0.5}):
            self.assertTrue(comparison.boundary_content_matches(ctx, 0, 0))

    def test_boundary_content_matches_rejects_black_vs_content(self):
        """A decisively black frame vs a rich frame never verifies (one lead-in is black)."""
        comparison = self._make_frame_comparison([0, 40], [0, 40])
        ctx = self._make_verify_ctx({}, cutoff=16,
                                    lhs_images={0: "/l.png"}, rhs_images={0: "/r.png"})
        with self._patch_entropy({"/l.png": 0.5, "/r.png": 5.0}):
            self.assertFalse(comparison.boundary_content_matches(ctx, 0, 0))

    def test_boundary_content_matches_flat_vs_rich_falls_through_to_phash(self):
        """A flat-but-lit frame (title card, sky) vs a rich one is not a
        black-vs-content mismatch; the phash comparison decides.

        A framing difference between two transfers can push one side of a
        genuinely shared flat scene just under the richness threshold — a
        hard reject there would collapse the boundary in front of it.
        """
        comparison = self._make_frame_comparison([0, 40], [0, 40])
        ctx = self._make_verify_ctx({"/l.png": 0, "/r.png": 12}, cutoff=16,
                                    lhs_images={0: "/l.png"}, rhs_images={0: "/r.png"})
        with self._patch_entropy({"/l.png": 3.2, "/r.png": 5.0}):
            self.assertTrue(comparison.boundary_content_matches(ctx, 0, 0))

    def test_boundary_content_matches_accepts_within_cutoff(self):
        """A distance within the pair-calibrated cutoff verifies as the same frame."""
        comparison = self._make_frame_comparison([0, 40], [0, 40])
        ctx = self._make_verify_ctx({"/l.png": 0, "/r.png": 12}, cutoff=16,
                                    lhs_images={0: "/l.png"}, rhs_images={0: "/r.png"})
        with self._patch_entropy({"/l.png": 5.0, "/r.png": 5.0}):
            self.assertTrue(comparison.boundary_content_matches(ctx, 0, 0))

    def test_boundary_content_matches_rejects_beyond_cutoff(self):
        """Divergent content (e.g. grass vs atoms intros) lands far above the
        calibrated cutoff and is rejected, keeping the extrapolation from
        crossing a different intro/outro."""
        comparison = self._make_frame_comparison([0, 40], [0, 40])
        ctx = self._make_verify_ctx({"/l.png": 0, "/r.png": 124}, cutoff=16,
                                    lhs_images={0: "/l.png"}, rhs_images={0: "/r.png"})
        with self._patch_entropy({"/l.png": 5.0, "/r.png": 5.0}):
            self.assertFalse(comparison.boundary_content_matches(ctx, 0, 0))

    def test_boundary_content_matches_rejects_missing_comparison_image(self):
        """A frame whose comparison image cannot be produced never verifies."""
        comparison = self._make_frame_comparison([0, 40], [0, 40])
        ctx = self._make_verify_ctx({}, cutoff=16,
                                    lhs_images={0: None}, rhs_images={0: "/r.png"})
        self.assertFalse(comparison.boundary_content_matches(ctx, 0, 0))

    def test_boundary_image_extraction_uses_decoded_frame_id(self):
        """A presentation timestamp must resolve to its decoder ordinal."""
        pm = self._make_pair_matcher()
        pm.lhs.all_frames = {
            2000: {"path": None, "frame_id": 7},
        }

        def extract(_video_path, _out_dir, ranges, probed_frames, **_kwargs):
            self.assertEqual(ranges, [(7, 7)])
            probed_frames[2000]["path"] = "/decoded/frame_7.png"

        with patch.object(video_utils, 'extract_frames_at_ranges', side_effect=extract):
            path = pm.frame_comparison.ensure_boundary_image(pm.lhs, 2000)

        self.assertEqual(path, "/decoded/frame_7.png")

    def test_boundary_prefetch_propagates_extraction_failure(self):
        pm = self._make_pair_matcher()
        pm.lhs.all_frames = {501: {"path": None, "frame_id": 12}}
        with patch.object(video_utils, "extract_frames_at_ranges",
                          side_effect=RuntimeError("missing frame at 501ms")) as extract:
            with self.assertRaisesRegex(RuntimeError, "missing frame at 501ms"):
                pm.frame_comparison.prefetch(pm.lhs, [501])
        extract.assert_called_once()

    def test_boundary_comparison_propagates_extraction_failure(self):
        pm = self._make_pair_matcher()
        pm.lhs.all_frames = {501: {"path": None, "frame_id": 12}}
        side = VerifySide(pm.lhs, crop_fn=None)
        with patch.object(video_utils, "extract_frames_at_ranges",
                          side_effect=RuntimeError("missing frame at 501ms")) as extract:
            with self.assertRaisesRegex(RuntimeError, "missing frame at 501ms"):
                pm.frame_comparison.comparison_image(side, 501)
        extract.assert_called_once()
        self.assertNotIn(501, side.comparison_cache)

    # ---- _look_for_boundaries: look_ahead robustness ----

    @staticmethod
    def _mock_phash_always_match():
        """Return a context manager that replaces PhashCache with an always-matching stub."""
        class FakeHash:
            def __sub__(self, other): return 0
            def __abs__(self): return 0
        class FakePhashCache:
            def __init__(self, hash_size=16): pass
            def get(self, path): return FakeHash()
        return patch('twotone.tools.melt.boundary_search.PhashCache', FakePhashCache)

    def test_boundary_search_survives_transient_dark_frame(self):
        """A single dark frame at a scene cut should not stop boundary search."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)

        lhs_keys = list(range(0, 10000, 40))
        rhs_keys = list(range(0, 10000, 40))
        lhs = self._make_frames(lhs_keys)
        rhs = self._make_frames(rhs_keys)

        dark_timestamps = {3000}

        def mock_is_rich(path: str) -> bool:
            ts = int(path.split("/")[-1].replace(".png", ""))
            return ts not in dark_timestamps

        first = (5000, 5000)
        last = (8000, 8000)

        with (
            patch.object(frame_comparison, 'is_rich', side_effect=mock_is_rich),
            patch.object(pm.boundary_search, '_edge_content_matches', return_value=True),
            self._mock_phash_always_match(),
        ):
            result_first, _ = pm.boundary_search.look_for_boundaries(
                lhs, rhs, first, last, cutoff=16, extrapolate=False,
            )

        self.assertLess(result_first[0], 3000,
            "Boundary should extend past the transient dark frame at 3000ms")

    def test_boundary_search_stops_at_sustained_dark_zone(self):
        """A sustained dark zone (>1.5s of dark frames) should stop the search."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)

        lhs_keys = list(range(0, 10000, 40))
        rhs_keys = list(range(0, 10000, 40))
        lhs = self._make_frames(lhs_keys)
        rhs = self._make_frames(rhs_keys)

        dark_zone = {ts for ts in lhs_keys if ts <= 2500}

        def mock_is_rich(path: str) -> bool:
            ts = int(path.split("/")[-1].replace(".png", ""))
            return ts not in dark_zone

        first = (5000, 5000)
        last = (8000, 8000)

        with (
            patch.object(frame_comparison, 'is_rich', side_effect=mock_is_rich),
            patch.object(pm.boundary_search, '_edge_content_matches', return_value=True),
            self._mock_phash_always_match(),
        ):
            result_first, _ = pm.boundary_search.look_for_boundaries(
                lhs, rhs, first, last, cutoff=16, extrapolate=False,
            )

        self.assertGreaterEqual(result_first[0], 2500,
            "Boundary should not extend into a sustained dark zone")

    def test_boundary_search_consecutive_scene_cuts_dont_stop(self):
        """Two brief dark frames close together should not stop the search."""
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)

        lhs_keys = list(range(0, 10000, 40))
        rhs_keys = list(range(0, 10000, 40))
        lhs = self._make_frames(lhs_keys)
        rhs = self._make_frames(rhs_keys)

        dark_timestamps = {3000, 3200}

        def mock_is_rich(path: str) -> bool:
            ts = int(path.split("/")[-1].replace(".png", ""))
            return ts not in dark_timestamps

        first = (5000, 5000)
        last = (8000, 8000)

        with (
            patch.object(frame_comparison, 'is_rich', side_effect=mock_is_rich),
            patch.object(pm.boundary_search, '_edge_content_matches', return_value=True),
            self._mock_phash_always_match(),
        ):
            result_first, _ = pm.boundary_search.look_for_boundaries(
                lhs, rhs, first, last, cutoff=16, extrapolate=False,
            )

        self.assertLess(result_first[0], 3000,
            "Boundary should extend past two isolated dark frames")

    def test_boundary_search_jumps_over_mid_movie_dark_zone(self):
        """A dark zone in the middle of matching content should be jumped over.

        This reproduces the Jumanji scenario: content matches before and after
        a sustained dark zone (scene transition), so the walk should continue
        past the dark zone rather than declaring it a boundary.
        """
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)

        # 500 frames at 40ms intervals: 0..19960ms
        lhs_keys = list(range(0, 20000, 40))
        rhs_keys = list(range(0, 20000, 40))
        lhs = self._make_frames(lhs_keys)
        rhs = self._make_frames(rhs_keys)

        # Sustained dark zone from 8000ms..10000ms (2s, ~50 frames)
        dark_zone = {ts for ts in lhs_keys if 8000 <= ts <= 10000}

        def mock_is_rich(path: str) -> bool:
            ts = int(path.split("/")[-1].replace(".png", ""))
            return ts not in dark_zone

        first = (14000, 14000)
        last = (18000, 18000)

        with (
            patch.object(frame_comparison, 'is_rich', side_effect=mock_is_rich),
            patch.object(pm.boundary_search, '_edge_content_matches', return_value=True),
            self._mock_phash_always_match(),
        ):
            result_first, _ = pm.boundary_search.look_for_boundaries(
                lhs, rhs, first, last, cutoff=16, extrapolate=False,
            )

        # The walk should have jumped over the dark zone at 8000-10000ms
        # and found matches before it, reaching near the video start.
        self.assertLess(result_first[0], 8000,
            "Boundary should jump over mid-movie dark zone and find earlier matches")

    def test_boundary_search_stops_when_content_differs_after_dark_zone(self):
        """When content on the other side of a dark zone does NOT match,
        the walk should stop (dark zone is the real boundary).
        """
        pm = self._make_pair_matcher(lhs_fps=25.0, rhs_fps=25.0)

        lhs_keys = list(range(0, 20000, 40))
        rhs_keys = list(range(0, 20000, 40))
        lhs = self._make_frames(lhs_keys)
        rhs = self._make_frames(rhs_keys)

        # Dark zone from 8000ms..10000ms
        dark_zone = {ts for ts in lhs_keys if 8000 <= ts <= 10000}

        def mock_is_rich(path: str) -> bool:
            ts = int(path.split("/")[-1].replace(".png", ""))
            return ts not in dark_zone

        first = (14000, 14000)
        last = (18000, 18000)

        class SelectivePhashCache:
            """Phash that matches for ts > 10000 but fails for ts <= 8000."""
            def __init__(self, hash_size=16): pass
            def get(self, path):
                ts = int(path.split("/")[-1].replace(".png", ""))
                return type('Hash', (), {
                    'value': ts,
                    '__sub__': lambda s, o: 0 if s.value > 10000 or o.value > 10000 else 99,
                    '__abs__': lambda s: s,
                    '__lt__': lambda s, o: s.value < (o if isinstance(o, (int, float)) else o.value),
                    '__le__': lambda s, o: s.value <= (o if isinstance(o, (int, float)) else o.value),
                    '__gt__': lambda s, o: s.value > (o if isinstance(o, (int, float)) else o.value),
                    '__int__': lambda s: s.value,
                    '__float__': lambda s: float(s.value),
                })()

        with (
            patch.object(frame_comparison, 'is_rich', side_effect=mock_is_rich),
            patch.object(pm.boundary_search, '_edge_content_matches', return_value=True),
            patch('twotone.tools.melt.boundary_search.PhashCache', SelectivePhashCache),
        ):
            result_first, _ = pm.boundary_search.look_for_boundaries(
                lhs, rhs, first, last, cutoff=16, extrapolate=False,
            )

        # Content doesn't match after the dark zone — walk should stop at/near it
        self.assertGreaterEqual(result_first[0], 8000,
            "Boundary should stop at dark zone when content doesn't match on the other side")

    # ---- find_content_discontinuities ----

    def test_global_linear_discontinuity_uses_absolute_frame_error(self):
        # Real matched anchors from Le Gendarme de Saint-Tropez (24 fps 4K
        # master vs 25 fps PAL transfer). The global fit accepts the mapping
        # despite several local errors. The first three advances miss that fit
        # by 15.23, 6.02 and 13.84 frames; two later advances also exceed the
        # stricter two-frame default. The first gap contains the reported
        # 06:36 / 06:05 edit.
        rows = [
            (182126, 159080, 4371, 3976),
            (484418, 448600, 11626, 11214),
            (1333626, 1263400, 32007, 31584),
            (2214126, 2107920, 53139, 52697),
            (2245626, 2138200, 53895, 53454),
            (2262668, 2154560, 54304, 53863),
            (2409335, 2295360, 57824, 57383),
            (2556460, 2436600, 61355, 60914),
            (3668168, 3503480, 88036, 87586),
            (3728668, 3561560, 89488, 89038),
            (3762501, 3594040, 90300, 89850),
            (3872210, 3699360, 92933, 92483),
            (3895626, 3721840, 93495, 93045),
            (3923335, 3748440, 94160, 93710),
            (3930001, 3754840, 94320, 93870),
            (3975543, 3798440, 95413, 94960),
            (3980710, 3803360, 95537, 95083),
            (3987335, 3809720, 95696, 95242),
            (4006710, 3828320, 96161, 95707),
            (4349043, 4157000, 104377, 103924),
            (4528835, 4329560, 108692, 108238),
            (4936668, 4721000, 118480, 118024),
            (5182126, 4956600, 124371, 123914),
            (5205210, 4978720, 124925, 124467),
        ]
        mapping = [(lhs_ts, rhs_ts) for lhs_ts, rhs_ts, _, _ in rows]
        lhs_frames = {
            lhs_ts: {"frame_id": lhs_frame, "path": None}
            for lhs_ts, _, lhs_frame, _ in rows
        }
        rhs_frames = {
            rhs_ts: {"frame_id": rhs_frame, "path": None}
            for _, rhs_ts, _, rhs_frame in rows
        }

        result = matching_analysis.find_global_linear_content_discontinuities(
            mapping, lhs_frames, rhs_frames,
            frame_slope=0.999755636, lhs_fps=24.0, rhs_fps=25.0,
        )

        self.assertEqual(result, [
            (182126, 484418, 159080, 448600, 609),
            (484418, 1333626, 448600, 1263400, 241),
            (1333626, 2214126, 1263400, 2107920, 553),
            (2556460, 3668168, 2436600, 3503480, 99),
            (3930001, 3975543, 3754840, 3798440, 109),
        ])

    def test_global_linear_discontinuity_tolerates_four_frame_endpoint_error(self):
        mapping = [(0, 0), (10000, 9840), (20000, 19840)]
        lhs_frames = {
            timestamp: {"frame_id": frame, "path": None}
            for timestamp, frame in [(0, 0), (10000, 250), (20000, 500)]
        }
        rhs_frames = {
            timestamp: {"frame_id": frame, "path": None}
            for timestamp, frame in [(0, 0), (9840, 246), (19840, 496)]
        }

        result = matching_analysis.find_global_linear_content_discontinuities(
            mapping, lhs_frames, rhs_frames,
            frame_slope=1.0, lhs_fps=25.0, rhs_fps=25.0,
        )

        self.assertEqual(result, [])

    def test_global_linear_discontinuity_ignores_timestamp_only_step(self):
        # The second source has a PTS jump, but both decoders advanced through
        # the same 250 frames. This is a timeline irregularity, not content
        # removed from one transfer.
        mapping = [(0, 0), (10000, 10000), (20000, 19600), (30000, 29600)]
        lhs_frames = {
            timestamp: {"frame_id": frame, "path": None}
            for timestamp, frame in [(0, 0), (10000, 250), (20000, 500), (30000, 750)]
        }
        rhs_frames = {
            timestamp: {"frame_id": frame, "path": None}
            for timestamp, frame in [(0, 0), (10000, 250), (19600, 500), (29600, 750)]
        }

        result = matching_analysis.find_global_linear_content_discontinuities(
            mapping, lhs_frames, rhs_frames,
            frame_slope=1.0, lhs_fps=25.0, rhs_fps=25.0,
        )

        self.assertEqual(result, [])

    def test_global_linear_discontinuity_rejects_decoded_continuity_with_pts_step(self):
        # The decoded frames are continuous, but the source timeline jumps by
        # three seconds at frame 40000.  Equal decode advances do not prove
        # that one global audio transform can represent the mapping.
        lhs_frames = {
            timestamp: {"frame_id": index, "path": None}
            for index in range(48000)
            for timestamp in [index * 40]
        }
        rhs_frames = {
            timestamp: {"frame_id": index, "path": None}
            for index in range(48000)
            for timestamp in [index * 40 + (3000 if index >= 40000 else 0)]
        }
        mapping = [
            (index * 100000, index * 100000 + (3000 if index >= 16 else 0))
            for index in range(20)
        ]

        report = matching_analysis.classify_global_linear_discontinuities(
            mapping, lhs_frames, rhs_frames,
            frame_slope=1.0, lhs_fps=25.0, rhs_fps=25.0,
        )

        self.assertEqual(report.content, [])
        self.assertEqual(len(report.timing), 1)
        self.assertEqual(report.timing[0][-1], -3000)

    def test_global_linear_timing_discontinuity_without_empty_slots(self):
        lhs_timestamps = [i * 40 for i in range(48000)]
        # Ten 20 ms intervals shorten the presentation timeline by 200 ms.
        # Each still occupies one inferred slot, with continuous decode order.
        rhs_timestamps = [t - min(10, max(0, i - 40000)) * 20
                          for i, t in enumerate(lhs_timestamps)]
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                lhs, rhs = (rhs_timestamps, lhs_timestamps) if reverse else (lhs_timestamps, rhs_timestamps)
                pm = self._make_pm_with_frames(lhs, rhs)
                pairs = [(lhs[i], rhs[i]) for i in range(0, 48000, 2500)]
                fit = pm.detect_global_linear(pairs, pm.lhs.all_frames, pm.rhs.all_frames)
                self.assertIsNotNone(fit)

                report = matching_analysis.classify_global_linear_discontinuities(
                    pairs, pm.lhs.all_frames, pm.rhs.all_frames,
                    frame_slope=fit.slope, lhs_fps=25.0, rhs_fps=25.0,
                )

                self.assertEqual(report.content, [])
                self.assertEqual(report.timing, [
                    (lhs[40000], lhs[42500], rhs[40000], rhs[42500], -200 if reverse else 200),
                ])

    def test_global_linear_timing_preserves_variable_pts_at_observed_speed(self):
        lhs_timestamps = [i * 40 + (20 if 40000 <= i < 40020 and i % 2 else 0)
                          for i in range(48000)]
        for rhs_fps, time_slope in ((24.99, 1.0), (24.0, 25 / 24), (24000 / 1001, 25025 / 24000)):
            rhs_timestamps = [round(t * time_slope) + 2000 for t in lhs_timestamps]
            for reverse in (False, True):
                with self.subTest(rhs_fps=rhs_fps, reverse=reverse):
                    lhs, rhs = (rhs_timestamps, lhs_timestamps) if reverse else (lhs_timestamps, rhs_timestamps)
                    lhs_rate, rhs_rate = (rhs_fps, 25.0) if reverse else (25.0, rhs_fps)
                    pm = self._make_pair_matcher(lhs_fps=lhs_rate, rhs_fps=rhs_rate)
                    pm.lhs.all_frames = self._make_frames(lhs, "lhs")
                    pm.rhs.all_frames = self._make_frames(rhs, "rhs")
                    pairs = [(lhs[i], rhs[i]) for i in range(0, 48000, 2500)]
                    fit = pm.detect_global_linear(pairs, pm.lhs.all_frames, pm.rhs.all_frames)
                    self.assertIsNotNone(fit)

                    report = matching_analysis.classify_global_linear_discontinuities(
                        pairs, pm.lhs.all_frames, pm.rhs.all_frames,
                        frame_slope=fit.slope, lhs_fps=lhs_rate, rhs_fps=rhs_rate,
                    )

                    self.assertEqual(report.content, [])
                    self.assertEqual(report.timing, [])

    def test_global_linear_discontinuity_preserves_compensating_steps(self):
        lhs_timestamps = list(range(0, 7000, 1000))
        rhs_timestamps = [0, 1000, 2000, 2600, 4000, 5000, 6000]
        mapping = list(zip(lhs_timestamps, rhs_timestamps))
        lhs_frames = {
            timestamp: {"frame_id": frame * 25, "path": None}
            for frame, timestamp in enumerate(lhs_timestamps)
        }
        rhs_frames = {
            timestamp: {"frame_id": frame, "path": None}
            for timestamp, frame in zip(
                rhs_timestamps,
                [0, 25, 50, 65, 100, 125, 150],
            )
        }

        result = matching_analysis.find_global_linear_content_discontinuities(
            mapping, lhs_frames, rhs_frames,
            frame_slope=1.0, lhs_fps=25.0, rhs_fps=25.0,
        )

        self.assertEqual(result, [
            (2000, 3000, 2000, 2600, 400),
            (3000, 4000, 2600, 4000, -400),
        ])

    def test_global_linear_discontinuity_preserves_step_near_first_matched_pair(self):
        mapping = [(0, 0), (400, 400), (10000, 9600), (20000, 19600)]
        lhs_frames = {
            timestamp: {"frame_id": frame, "path": None}
            for timestamp, frame in [(0, 0), (400, 10), (10000, 250), (20000, 500)]
        }
        rhs_frames = {
            timestamp: {"frame_id": frame, "path": None}
            for timestamp, frame in [(0, 0), (400, 10), (9600, 240), (19600, 490)]
        }

        result = matching_analysis.find_global_linear_content_discontinuities(
            mapping, lhs_frames, rhs_frames,
            frame_slope=1.0, lhs_fps=25.0, rhs_fps=25.0,
        )

        self.assertEqual(result, [(400, 10000, 400, 9600, 400)])

    def test_global_linear_discontinuity_preserves_step_near_last_matched_pair(self):
        mapping = [(0, 0), (10000, 10000), (19600, 19200), (20000, 19600)]
        lhs_frames = {
            timestamp: {"frame_id": frame, "path": None}
            for timestamp, frame in [(0, 0), (10000, 250), (19600, 490), (20000, 500)]
        }
        rhs_frames = {
            timestamp: {"frame_id": frame, "path": None}
            for timestamp, frame in [(0, 0), (10000, 250), (19200, 480), (19600, 490)]
        }

        result = matching_analysis.find_global_linear_content_discontinuities(
            mapping, lhs_frames, rhs_frames,
            frame_slope=1.0, lhs_fps=25.0, rhs_fps=25.0,
        )

        self.assertEqual(result, [(10000, 19600, 10000, 19200, 400)])

    def test_scene_extraction_completes_cached_ranges_without_reextracting(self):
        pm = self._make_pm_with_frames([0, 40, 80, 120], [0])
        for info in pm.lhs.all_frames.values():
            info["path"] = None
        pm.cache = Mock()

        def restore(*_args):
            pm.lhs.all_frames[0]["path"] = "/cached/0.png"
            return True

        def extract(_path, _directory, ranges, frames, **_kwargs):
            for ts, info in frames.items():
                if any(start <= info["frame_id"] <= end for start, end in ranges):
                    info["path"] = f"/extracted/{ts}.png"

        pm.cache.load_scene_frames.side_effect = restore
        with patch.object(video_utils, "extract_frames_at_ranges", side_effect=extract) as extraction:
            for ranges in ([(0, 2)], [(0, 3)], [(0, 3)]):
                pm._extract_scene_frames_for(pm.lhs, ranges)

        self.assertEqual([call.args[2] for call in extraction.call_args_list], [
            [(1, 2)], [(3, 3)],
        ])
        self.assertEqual(pm.lhs.all_frames[0]["path"], "/cached/0.png")
        pm.cache.load_scene_frames.assert_called_once()
        pm.cache.save_scene_frames.assert_not_called()

    def test_scene_extraction_does_not_log_selected_frame_counts_as_progress(self):
        pm = self._make_pm_with_frames([0, 40, 80], [0, 40, 80])

        with patch.object(pm, "_extract_scene_frames_for"), \
             self.assertLogs(pm.logger, level="DEBUG") as captured:
            pm._extract_scene_frames([40], [40])

        self.assertFalse(any(
            "Selective extraction" in line
            for line in captured.output
        ))

    def test_scene_normalization_preserves_existing_frames_and_only_adds_missing(self):
        pm = self._make_pm_with_frames([0, 40, 80], [0])
        pm.lhs.all_frames[80]["path"] = None
        lhs = pm.lhs.normalized_frames

        with patch.object(pm.frame_comparison, "normalize_frames", side_effect=lambda frames, *_a, **_kw: {
            ts: {**info, "path": f"/normalized/{ts}.png"} for ts, info in frames.items()
        }) as normalize:
            first = pm._normalize_extracted([0, 40], [0])
            existing = lhs[0]
            pm.lhs.all_frames[80]["path"] = "/extracted/80.png"
            second = pm._normalize_extracted([40, 80], [0])
            pm._normalize_extracted([40, 80], [0])

        self.assertEqual(set(first[0]), {0, 40})
        self.assertIs(pm.lhs.normalized_frames, lhs)
        self.assertIs(lhs[0], existing)
        self.assertEqual(set(second[0]), {40, 80})
        self.assertEqual([set(call.args[0]) for call in normalize.call_args_list], [
            {0, 40}, {0}, {80},
        ])

    def test_local_scene_refinement_starts_with_cached_candidates_from_sparser_side(self):
        timestamps = list(range(0, 60001, 40))
        pm = self._make_pm_with_frames(timestamps, timestamps)
        lhs_normalized = {
            timestamp: pm.lhs.all_frames[timestamp].copy()
            for timestamp in (0, 60000)
        }
        rhs_normalized = {
            timestamp: pm.rhs.all_frames[timestamp].copy()
            for timestamp in (0, 10000, 20000, 59600)
        }
        pm.lhs.normalized_frames = lhs_normalized
        pm.rhs.normalized_frames = rhs_normalized
        lhs_scenes: list[int] = []
        rhs_scenes = [10000, 20000]
        original = [(0, 0), (60000, 59600)]
        analysis = self._scene_analysis(pm.lhs.path, [(15000, 0.2)])

        with patch.object(pm, '_analysis_result_for', return_value=analysis) as select, \
             patch.object(video_utils, 'detect_scene_changes', side_effect=AssertionError("unexpected FFmpeg scan")), \
             patch.object(pm, '_extract_scene_frames_for'), \
             patch.object(pm.frame_comparison, 'normalize_frames', return_value={
                 15000: pm.lhs.all_frames[15000].copy(),
             }), \
             patch.object(pm, '_make_pairs', return_value=[
                 (0, 0), (15000, 10000), (60000, 59600),
             ]):
            refined = pm._refine_global_linear_discontinuities(
                original,
                lhs_scenes,
                rhs_scenes,
                frame_slope=1.0,
            )

        self.assertIn((15000, 10000), refined)
        self.assertEqual(lhs_scenes, [15000])
        self.assertEqual(
            select.call_args_list[0].args,
            (
                pm.lhs.path,
                pm.lhs.label,
                media_analysis.MediaAnalysisFeature.SCENE_CHANGES,
            ),
        )

    def test_local_scene_refinement_tries_other_side_when_first_has_no_candidates(self):
        timestamps = list(range(0, 40001, 40))
        pm = self._make_pm_with_frames(timestamps, timestamps)
        analyses = {
            pm.lhs.path: self._scene_analysis(pm.lhs.path, []),
            pm.rhs.path: self._scene_analysis(
                pm.rhs.path,
                [(15000, 0.3), (25000, 0.2)],
            ),
        }
        lhs_scenes: list[int] = []
        rhs_scenes = [10000, 20000]

        with patch.object(
                 pm,
                 '_analysis_result_for',
                 side_effect=lambda path, *_args: analyses[path],
             ) as select:
            lhs_region, rhs_region, added = pm._refine_scenes_in_region(
                (0, 40000, 0, 40000, 400),
                lhs_scenes,
                rhs_scenes,
            )

        self.assertTrue(added)
        self.assertEqual(lhs_scenes, [])
        self.assertEqual(rhs_scenes, [10000, 20000, 15000])
        self.assertEqual(lhs_region, [0, 40000])
        self.assertEqual(rhs_region, [0, 10000, 15000, 20000, 40000])
        self.assertEqual(
            [call.args[0] for call in select.call_args_list],
            [pm.lhs.path, pm.rhs.path],
        )

    def test_local_scene_refinement_revisits_only_narrowed_gaps(self):
        timestamps = list(range(0, 40001, 40))
        pm = self._make_pm_with_frames(timestamps, timestamps)
        original = [(0, 0), (40000, 39600)]
        matches = [
            [(0, 0), (16000, 16000), (24000, 23600), (40000, 39600)],
            [(16000, 16000), (19600, 19600), (20400, 20000), (24000, 23600)],
        ]
        analyses = {
            pm.lhs.path: self._scene_analysis(
                pm.lhs.path,
                [
                    (16000, 0.25),
                    (19600, 0.2),
                    (20400, 0.2),
                    (24000, 0.25),
                ],
            ),
            pm.rhs.path: self._scene_analysis(pm.rhs.path, []),
        }
        pm.lhs.normalized_frames = dict(pm.lhs.all_frames)
        pm.rhs.normalized_frames = dict(pm.rhs.all_frames)

        with patch.object(
                 pm,
                 '_analysis_result_for',
                 side_effect=lambda path, *_args: analyses[path],
             ) as select, \
             patch.object(pm, '_extract_scene_frames_for'), \
             patch.object(pm, '_make_pairs', side_effect=matches), \
             patch.object(pm, '_refine_scenes_in_region', wraps=pm._refine_scenes_in_region) as refine:
            refined = pm._refine_global_linear_discontinuities(
                original,
                [],
                [],
                frame_slope=1.0,
            )

        self.assertEqual(
            [call.args[0] for call in refine.call_args_list],
            [
                (0, 40000, 0, 39600, 400),
                (16000, 24000, 16000, 23600, 400),
                (19600, 20400, 19600, 20000, 400),
            ],
        )
        self.assertEqual(
            refined,
            sorted(set(original + matches[0] + matches[1])),
        )
        self.assertEqual(
            matching_analysis.find_global_linear_content_discontinuities(
                refined, pm.lhs.all_frames, pm.rhs.all_frames,
                frame_slope=1.0, lhs_fps=25.0, rhs_fps=25.0,
                require_decoded_confirmation=False,
            ),
            [(19600, 20400, 19600, 20000, 400)],
        )
        self.assertEqual(
            [call.args[0] for call in select.call_args_list],
            [pm.lhs.path, pm.lhs.path, pm.lhs.path, pm.rhs.path],
        )

    def test_local_scene_refinement_exhausts_candidates_without_matches(self):
        timestamps = list(range(0, 60001, 40))
        pm = self._make_pm_with_frames(timestamps, timestamps)
        original = [(0, 0), (60000, 59600)]
        candidates = [(1000 + i * 80, 0.29 - i * 0.0001) for i in range(520)]
        analyses = {
            path: self._scene_analysis(path, candidates)
            for path in (pm.lhs.path, pm.rhs.path)
        }
        for frames in (pm.lhs.all_frames, pm.rhs.all_frames):
            for info in frames.values():
                info["path"] = None
        lhs_normalized = pm.lhs.normalized_frames
        rhs_normalized = pm.rhs.normalized_frames
        lhs_scenes: list[int] = []
        rhs_scenes: list[int] = []
        normalized_timestamps: dict[str, set[int]] = {}
        matched_evidence = set()

        def extract(_path, _directory, ranges, frames, **_kwargs):
            for ts, info in frames.items():
                if any(start <= info["frame_id"] <= end for start, end in ranges):
                    self.assertIsNone(info["path"], "frame extracted more than once")
                    info["path"] = f"/extracted/{ts}.png"

        def normalize(frames, directory, **_kwargs):
            previous = normalized_timestamps.setdefault(directory, set())
            self.assertTrue(previous.isdisjoint(frames), "frame normalized more than once")
            previous.update(frames)
            return {ts: {**info, "path": f"/normalized/{ts}.png"} for ts, info in frames.items()}

        def match(lhs, rhs, *_args):
            evidence = (tuple(sorted(lhs)), tuple(sorted(rhs)))
            self.assertNotIn(evidence, matched_evidence, "same evidence rematched")
            matched_evidence.add(evidence)
            return []

        with patch.object(pm, '_analysis_result_for', side_effect=lambda path, *_args: analyses[path]), \
             patch.object(video_utils, 'detect_scene_changes', side_effect=AssertionError("unexpected FFmpeg scan")), \
             patch.object(video_utils, 'extract_frames_at_ranges', side_effect=extract), \
             patch.object(pm.frame_comparison, 'normalize_frames', side_effect=normalize), \
             patch.object(pm, '_make_pairs', side_effect=match) as matching, \
             patch.object(
                 matching_analysis,
                 'timeline_frame_ids',
                 wraps=matching_analysis.timeline_frame_ids,
             ) as coordinates:
            refined = pm._refine_global_linear_discontinuities(
                original, lhs_scenes, rhs_scenes,
                frame_slope=1.0,
            )

        self.assertEqual(refined, original)
        self.assertEqual(
            matching_analysis.find_global_linear_content_discontinuities(
                refined, pm.lhs.all_frames, pm.rhs.all_frames,
                frame_slope=1.0, lhs_fps=25.0, rhs_fps=25.0,
                require_decoded_confirmation=False,
            ),
            [(0, 60000, 0, 59600, 400)],
        )
        self.assertEqual(sorted(lhs_scenes), [ts for ts, _ in candidates])
        self.assertEqual(sorted(rhs_scenes), [ts for ts, _ in candidates])
        self.assertEqual(matching.call_count, 2 * len(candidates))
        self.assertEqual(coordinates.call_count, 2)
        self.assertEqual(set(lhs_normalized), normalized_timestamps[pm.lhs.normalized_dir])
        self.assertEqual(set(rhs_normalized), normalized_timestamps[pm.rhs.normalized_dir])

    def test_local_scene_refinement_without_new_scenes_keeps_original_gap(self):
        timestamps = list(range(0, 40001, 40))
        pm = self._make_pm_with_frames(timestamps, timestamps)
        original = [(0, 0), (40000, 39600)]
        analysis = self._scene_analysis(pm.lhs.path, [])

        with patch.object(pm, '_analysis_result_for', return_value=analysis) as select, \
             patch.object(video_utils, 'detect_scene_changes', side_effect=AssertionError("unexpected FFmpeg scan")), \
             patch.object(pm, '_extract_scene_frames') as extract, \
             patch.object(pm, '_normalize_extracted') as normalize, \
             patch.object(pm, '_make_pairs') as match, \
             patch('twotone.tools.melt.pair_matcher.tqdm') as tqdm, \
             self.assertLogs(pm.logger, level='DEBUG') as logs:
            progress = tqdm.return_value.__enter__.return_value
            pm.lhs.normalized_frames = dict(pm.lhs.all_frames)
            pm.rhs.normalized_frames = dict(pm.rhs.all_frames)
            refined = pm._refine_global_linear_discontinuities(
                original,
                [],
                [],
                frame_slope=1.0,
            )

        self.assertEqual(refined, original)
        self.assertEqual(
            matching_analysis.find_global_linear_content_discontinuities(
                refined, pm.lhs.all_frames, pm.rhs.all_frames,
                frame_slope=1.0, lhs_fps=25.0, rhs_fps=25.0,
                require_decoded_confirmation=False,
            ),
            [(0, 40000, 0, 39600, 400)],
        )
        match.assert_not_called()
        extract.assert_not_called()
        normalize.assert_not_called()
        tqdm.assert_called_once_with(
            total=None,
            desc="Refining suspicious regions: #1 ↔ #2",
            unit="region",
            **generic_utils.get_tqdm_defaults(),
        )
        progress.update.assert_called_once_with(1)
        progress.set_postfix.assert_called_once_with(
            {"pending": 0, "new matches": 0},
            refresh=False,
        )
        self.assertEqual(
            [call.args[0] for call in select.call_args_list],
            [pm.lhs.path, pm.rhs.path],
        )
        self.assertTrue(any(
            'INFO' in line
            and 'Starting local scene refinement for 1 suspicious timing region(s)' in line
            for line in logs.output
        ))
        self.assertTrue(any(
            'DEBUG' in line and 'Refining suspicious region:' in line
            for line in logs.output
        ))
        self.assertTrue(any(
            'DEBUG' in line and 'found no new candidates' in line
            for line in logs.output
        ))
        self.assertTrue(any(
            'INFO' in line and 'Local scene refinement complete:' in line
            for line in logs.output
        ))

    # ---- _drop_pairs_breaking_local_linearity ----

    def _false_pair_sequence(self):
        pm = self._make_pm_with_frames(list(range(0, 18040, 40)), list(range(0, 18040, 40)))
        pairs = [(0, 0), (2000, 2000), (8000, 7400), (14000, 14000),
                 (16000, 16000), (18000, 18000)]
        pm.lhs.normalized_frames = pm.lhs.all_frames
        pm.rhs.normalized_frames = pm.rhs.all_frames
        lhs_images = {ts: info['path'] for ts, info in pm.lhs.all_frames.items()}
        rhs_images = {ts: info['path'] for ts, info in pm.rhs.all_frames.items()}
        hashes = {path: ts * 10 for images in (lhs_images, rhs_images)
                  for ts, path in images.items()}
        entropies = {path: 8.0 for path in hashes}
        ctx = self._make_verify_ctx(hashes, 96, lhs_images, rhs_images)
        return pm, pairs, ctx, hashes, entropies

    def test_false_pair_uses_sequence_past_unusable_original_sample(self):
        for unavailable in (False, True):
            with self.subTest(unavailable=unavailable):
                pm, pairs, ctx, hashes, entropies = self._false_pair_sequence()
                # The original +250 ms sample repeats the expected picture;
                # +500 ms is black or missing. Neither disproves the original,
                # but later rich samples do. Replacement evidence stays usable.
                lhs = pm._nearest_frame_timestamp(pm.lhs.all_frames, 8250)
                hashes[ctx.rhs.comparison_cache[lhs - 600]] = hashes[ctx.lhs.comparison_cache[lhs]]
                original = pm._nearest_frame_timestamp(pm.lhs.all_frames, 8500) - 600
                entropies[ctx.rhs.comparison_cache[original]] = 0.0
                if unavailable:
                    ctx.rhs.comparison_cache[original] = None

                with patch.object(pm.frame_comparison, 'build_boundary_verify_context', return_value=ctx), \
                     patch.object(pm.frame_comparison, 'prefetch') as prefetch, \
                     patch.object(image_utils, 'image_entropy', side_effect=entropies.__getitem__):
                    result = pm._drop_pairs_breaking_local_linearity(
                        pairs, frame_slope=1.0,
                    )

                self.assertEqual(result, [pair for pair in pairs if pair != (8000, 7400)])
                self.assertEqual(matching_analysis.find_global_linear_content_discontinuities(
                    result, pm.lhs.all_frames, pm.rhs.all_frames,
                    frame_slope=1.0, lhs_fps=25.0, rhs_fps=25.0,
                ), [])
                # Extend in local batches, retaining the same comparison cache.
                self.assertGreater(prefetch.call_count, 2)
                self.assertTrue(all(len(call.args[1]) <= 10 for call in prefetch.call_args_list))
                pm.media_analysis.fulfill.assert_not_called()

    def test_false_pair_ignores_low_entropy_replacement_without_counting_it(self):
        for black_region, expected in (("centre", True), ("after", False)):
            with self.subTest(black_region=black_region):
                pm, pairs, ctx, _, entropies = self._false_pair_sequence()
                for ts, path in ctx.rhs.comparison_cache.items():
                    if ts == 8000 or (black_region == "after" and 8000 < ts < 14000):
                        entropies[path] = 0.0
                with patch.object(pm.frame_comparison, 'build_boundary_verify_context', return_value=ctx), \
                     patch.object(pm.frame_comparison, 'prefetch'), \
                     patch.object(image_utils, 'image_entropy', side_effect=entropies.__getitem__):
                    self.assertEqual(pm._verify_false_pair(
                        pairs[1], pairs[2], pairs[3],
                    ), expected)

    def test_false_pair_preserves_ambiguous_sequences_and_compensating_edits(self):
        for case in ("static", "repeated", "black", "opposite_edits"):
            with self.subTest(case=case):
                pm, pairs, ctx, hashes, entropies = self._false_pair_sequence()
                if case in ("static", "repeated"):
                    for side in (ctx.lhs, ctx.rhs):
                        for ts, path in side.comparison_cache.items():
                            hashes[path] = 0 if case == "static" else (ts % 600) * 10
                elif case == "black":
                    entropies = dict.fromkeys(entropies, 0.0)
                else:
                    # A cut and insertion restore the outer offset, but the
                    # middle anchor and its original sequence really match.
                    for ts, path in ctx.rhs.comparison_cache.items():
                        if 6000 <= ts <= 10000:
                            hashes[path] = (ts + 600) * 10

                with patch.object(pm.frame_comparison, 'build_boundary_verify_context', return_value=ctx), \
                     patch.object(pm.frame_comparison, 'prefetch'), \
                     patch.object(image_utils, 'image_entropy', side_effect=entropies.__getitem__):
                    result = pm._drop_pairs_breaking_local_linearity(
                        pairs, frame_slope=1.0,
                    )
                self.assertEqual(result, pairs)
                gaps = matching_analysis.find_global_linear_content_discontinuities(
                    result, pm.lhs.all_frames, pm.rhs.all_frames,
                    frame_slope=1.0, lhs_fps=25.0, rhs_fps=25.0,
                )
                self.assertEqual([gap[4] for gap in gaps], [600, -600])
                self.assertEqual(matching_analysis.group_content_discontinuities(gaps), [gaps])
                with self.assertLogs("test.mapping_validation", level="DEBUG") as captured, \
                     self.assertRaisesRegex(
                         RuntimeError,
                         "local frame-sequence difference",
                     ):
                    self._validate(SegmentsMappingResult(
                        mapping=result,
                        lhs_all_frames=pm.lhs.all_frames,
                        rhs_all_frames=pm.rhs.all_frames,
                        relation=MappingRelation.GLOBAL_LINEAR,
                        lhs_fps=25.0,
                        rhs_fps=25.0,
                        content_discontinuities=tuple(gaps),
                    ))
                self.assertTrue(any(
                    "first and last matched frames use the same 0-frame offset" in message
                    and "inside this range the match shifts by 15 frames" in message
                    for message in captured.output
                ))
                self.assertTrue(any(
                    "Suspected content discontinuity between matched anchors" in message
                    and "DEBUG" in message
                    for message in captured.output
                ))

    def test_extract_discontinuity_frames_requests_complete_spans(self):
        pm = self._make_pair_matcher()
        pm.lhs.all_frames = {
            timestamp: {"frame_id": frame_id, "path": None}
            for frame_id, timestamp in enumerate((0, 40, 80, 120, 160))
        }
        pm.rhs.all_frames = {
            timestamp: {"frame_id": frame_id, "path": None}
            for frame_id, timestamp in enumerate((0, 40, 80, 120, 160, 200))
        }
        groups = [[
            (40, 80, 40, 120, -40),
            (80, 120, 120, 160, 40),
        ]]

        def fake_extract(_path, target_dir, ranges, metadata, **_kwargs):
            for timestamp, info in metadata.items():
                if any(start <= info["frame_id"] <= end for start, end in ranges):
                    info["path"] = f"{target_dir}/{timestamp}.png"

        with patch.object(video_utils, "extract_frames_at_ranges", side_effect=fake_extract) as extract:
            pm._extract_discontinuity_frames(groups)

        self.assertEqual(extract.call_count, 2)
        self.assertEqual(extract.call_args_list[0].args[2], [(1, 3)])
        self.assertEqual(extract.call_args_list[1].args[2], [(1, 4)])
        self.assertTrue(all(
            pm.lhs.all_frames[timestamp]["path"] is not None
            for timestamp in (40, 80, 120)
        ))
        self.assertTrue(all(
            pm.rhs.all_frames[timestamp]["path"] is not None
            for timestamp in (40, 80, 120, 160)
        ))

    def test_false_pair_requires_independent_replacement_samples_on_both_sides(self):
        for before in (True, False):
            with self.subTest(before=before):
                pm, pairs, ctx, _, entropies = self._false_pair_sequence()
                # Only one usable LHS image on this side: repeated checks and
                # the rich centre image cannot make it a supported sequence.
                retained = pm._nearest_frame_timestamp(pm.lhs.all_frames, 7750 if before else 8250)
                for ts in ctx.lhs.comparison_cache:
                    if ts != retained and ((2000 < ts < 8000) if before else (8000 < ts < 14000)):
                        ctx.lhs.comparison_cache[ts] = None
                with patch.object(pm.frame_comparison, 'build_boundary_verify_context', return_value=ctx), \
                     patch.object(pm.frame_comparison, 'prefetch'), \
                     patch.object(image_utils, 'image_entropy', side_effect=entropies.__getitem__):
                    self.assertFalse(pm._verify_false_pair(
                        pairs[1], pairs[2], pairs[3],
                    ))

    def test_local_linearity_filter_drops_mismatched_gendarme_pair(self):
        # Real pairs #310-#329 from a Gendarme Gets Married melt (24 fps
        # BluRay vs 25 fps AVI transfer, slope 0.96).  The pair
        # (3671813, 3527080) matched two near-identical shots 2.8 s apart,
        # bending the line: gap deficits -2800/+2800 ms around it cancel
        # once it is removed.
        pm = self._make_pair_matcher()
        good = [
            (3608813, 3463840), (3611938, 3466840), (3626188, 3480560),
            (3644438, 3498000), (3648771, 3502160), (3656021, 3509160),
            (3668313, 3520960), (3669605, 3522160), (3670563, 3523080),
            (3678355, 3530560), (3681021, 3533120), (3682980, 3535000),
            (3684105, 3536120), (3688813, 3540600), (3690730, 3542400),
            (3693855, 3545440), (3698313, 3549720), (3704605, 3555760),
            (3708980, 3559960),
        ]
        rogue = (3671813, 3527080)

        # Timestamp geometry nominates the pair but cannot disprove it. Keep
        # the original removal oracle once content verification supplies that
        # evidence; inconclusive verification must preserve the same fixture.
        with patch.object(pm, "_verify_false_pair", return_value=False):
            self.assertEqual(
                pm._drop_pairs_breaking_local_linearity(sorted(good + [rogue])),
                sorted(good + [rogue]),
            )
        with patch.object(pm, "_verify_false_pair", return_value=True) as verify:
            result = pm._drop_pairs_breaking_local_linearity(sorted(good + [rogue]))
        verify.assert_called_once()

        self.assertEqual(result, good)
        self.assertEqual(matching_analysis.find_content_discontinuities(result), [])

    def test_local_linearity_filter_keeps_genuine_content_cut(self):
        # A commercial-break cut shifts the offset persistently: its deficit
        # is one-sided, no removal can cancel it, so every pair must survive
        # for find_content_discontinuities to report the hole.
        pm = self._make_pair_matcher()
        mapping = [
            (lhs, round(lhs * 0.9864) - (7000 if lhs > 300000 else 0))
            for lhs in range(0, 600001, 10000)
        ]

        result = pm._drop_pairs_breaking_local_linearity(mapping)

        self.assertEqual(result, mapping)
        self.assertEqual(len(matching_analysis.find_content_discontinuities(result)), 1)

    def test_local_linearity_filter_keeps_adjacent_same_sign_cuts(self):
        # Two cuts in consecutive gaps push the deficit the same way; they do
        # not cancel, so the pair between them is genuine and must survive.
        pm = self._make_pair_matcher()
        mapping = []
        for lhs in range(0, 600001, 10000):
            cut = (7000 if lhs > 300000 else 0) + (7000 if lhs > 310000 else 0)
            mapping.append((lhs, lhs - cut))

        result = pm._drop_pairs_breaking_local_linearity(mapping)

        self.assertEqual(result, mapping)

    def test_local_linearity_filter_keeps_unverified_opposite_edits(self):
        pm = self._make_pair_matcher()
        mapping = [(i * 10000, i * 10000 - (3000 if i == 5 else 0))
                   for i in range(12)]

        self.assertEqual(pm._drop_pairs_breaking_local_linearity(mapping), mapping)

    def test_local_linearity_filter_tolerates_speed_waviness(self):
        # VHS-style wobble oscillates below the deficit threshold — no gap
        # gets flagged and no pair gets dropped.
        pm = self._make_pair_matcher()
        mapping = [(0, 0)]
        lhs = rhs = 0
        for i in range(60):
            lhs += 10000
            rhs += round(10000 * (1.03 if i % 2 else 0.97))
            mapping.append((lhs, rhs))

        result = pm._drop_pairs_breaking_local_linearity(mapping)

        self.assertEqual(result, mapping)

    def test_local_linearity_filter_drops_multiple_isolated_rogue_pairs(self):
        # Each mismatched pair bends the line locally; removals repeat until
        # every remaining gap follows the median slope again.
        pm = self._make_pair_matcher()
        base = [(i * 10000, i * 10000) for i in range(40)]
        corrupted = list(base)
        corrupted[10] = (100000, 103000)
        corrupted[30] = (300000, 297200)

        with patch.object(pm, "_verify_false_pair", return_value=True) as verify:
            result = pm._drop_pairs_breaking_local_linearity(corrupted)
        self.assertEqual(verify.call_count, 2)

        expected = [p for i, p in enumerate(base) if i not in (10, 30)]
        self.assertEqual(result, expected)

    # ---- detect_global_linear on refined generic pairs ----

    def test_detect_global_linear_certifies_refined_linear_pairs(self):
        # 24 fps base vs a 25 fps frame-for-frame transfer: the refined pairs
        # lie on one line, so the detection certifies the frame relation and
        # the implied time scale — earning the mapping the verified boundary
        # extension in the GENERIC branch.
        pm = self._make_pair_matcher(lhs_fps=24.0, rhs_fps=25.0)
        pm.lhs.all_frames = {i * 500: {"frame_id": i * 12} for i in range(121)}
        pm.rhs.all_frames = {i * 480: {"frame_id": i * 12} for i in range(121)}
        pairs = [(i * 500, i * 480) for i in (0, 30, 60, 90, 120)]

        fit = pm.detect_global_linear(pairs, pm.lhs.all_frames, pm.rhs.all_frames)

        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit.slope, 1.0, places=6)
        self.assertAlmostEqual(fit.intercept, 0.0, places=6)
        self.assertAlmostEqual(fit.time_scale, 24.0 / 25.0, places=6)

    def test_detect_global_linear_rejects_piecewise_refined_pairs(self):
        # 7 s of content missing on the rhs side halfway through: the pairs do
        # not lie on one line, so no boundary predictor may be built and the
        # edges stay where the content search left them.
        pm = self._make_pair_matcher(lhs_fps=24.0, rhs_fps=24.0)
        pm.lhs.all_frames = {i * 500: {"frame_id": i * 12} for i in range(121)}
        pm.rhs.all_frames = {i * 500: {"frame_id": i * 12} for i in range(121)}
        pairs = [
            (i * 500, i * 500 - (7000 if i >= 60 else 0))
            for i in (0, 30, 45, 60, 90, 120)
        ]

        self.assertIsNone(
            pm.detect_global_linear(pairs, pm.lhs.all_frames, pm.rhs.all_frames)
        )


class SegmentsMappingResultTest(unittest.TestCase):
    def test_frame_spans_summarize_the_decoded_timelines(self):
        result = SegmentsMappingResult(
            mapping=[(0, 500)],
            lhs_all_frames={40: {"frame_id": 1, "path": None}, 0: {"frame_id": 0, "path": None},
                            80: {"frame_id": 2, "path": None}},
            rhs_all_frames={},
            relation=MappingRelation.GENERIC,
            lhs_fps=25.0,
            rhs_fps=25.0,
        )

        self.assertEqual(result.lhs_frame_span, FrameSpan(0, 80, 3))
        self.assertEqual(result.lhs_frame_span.duration_ms, 80)
        self.assertIsNone(result.rhs_frame_span)


if __name__ == '__main__':
    unittest.main()
