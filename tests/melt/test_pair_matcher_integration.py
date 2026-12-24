
import logging
import os
import subprocess
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from parameterized import parameterized

from common import add_to_test_dir

from melt.benchmark_matching import edge_control, film_baseline
from melt.helpers import MeltTestBase
from twotone.tools.melt import mapping_validation, matching_analysis
from twotone.tools.melt.pair_matcher import MappingRelation, PairMatcher
from twotone.tools.utils import files_utils, generic_utils, media_analysis, video_utils


def _validate(result) -> None:
    """Apply the default melt acceptance check to a matcher result."""
    mapping_validation.validate_mapping(
        result,
        consumer="audio",
        lhs_id=1,
        rhs_id=2,
        max_temporary_frame_offset=mapping_validation.DEFAULT_MAX_TEMPORARY_FRAME_OFFSET,
        logger=logging.getLogger("test.mapping_validation"),
    )


class DiscontinuityContentTest(unittest.TestCase):
    """Same anchor residuals, different actual content around the suspect pair."""

    def test_refine_both_outer_edges_between_walk_samples(self):
        rng = np.random.default_rng(42)
        frames = [cv.resize(rng.integers(0, 256, (45, 80), dtype=np.uint8),
                            (320, 180), interpolation=cv.INTER_NEAREST) for _ in range(200)]
        matcher = self._make_content_matcher(frames[:150], frames[150:167] + frames[17:131] + frames[167:186])
        anchors = [i * 40 for i in (38, 63, 88, 113)]
        with patch.object(matcher, "_detect_scenes", return_value=(anchors, anchors)), \
             patch.object(matcher, "_make_pairs", return_value=list(zip(anchors, anchors))):
            result = matcher.create_segments_mapping()
        self.assertEqual(result.mapping[0], (680, 680))
        self.assertEqual(result.mapping[-1], (5200, 5200))
        region, = result.regional.regions
        self.assertEqual(region.start.at_ms, (680, 680))
        self.assertEqual(region.end.at_ms, (5240, 5240))
        self.assertEqual(region.observations, tuple(zip(anchors, anchors)))

    @parameterized.expand(["lhs_only", "rhs_only", "replaced", "opposing", "static", "black"])
    def test_localize_edits_between_sparse_anchors(self, case):
        rng = np.random.default_rng(42)
        frames = [cv.resize(rng.integers(0, 256, (45, 80), dtype=np.uint8),
                            (320, 180), interpolation=cv.INTER_NEAREST) for _ in range(152)]
        lhs = frames[:150]
        if case in ("static", "black"):
            still = frames[0] if case == "static" else np.zeros_like(frames[0])
            lhs[8:24] = [still] * 16
        rhs = lhs[:15] + lhs[16:]
        expected = [("lhs_only", (600, 600), (640, 600))]
        if case == "rhs_only":
            lhs, rhs = rhs, lhs
            expected = [("rhs_only", (600, 600), (600, 640))]
        elif case == "replaced":
            rhs = lhs[:135] + frames[150:] + lhs[137:]
            expected = [("replaced", (5400, 5400), (5480, 5480))]
        elif case == "opposing":
            rhs.insert(22, frames[150])
            expected.append(("rhs_only", (920, 880), (920, 920)))
        pairs = [(0, 0)] + [((i + len(lhs) - 150) * 40, (i + len(rhs) - 150) * 40)
                            for i in (30, 60, 90, 120, 149)]
        pm = self._make_content_matcher(lhs, rhs)
        with patch.object(pm, "_detect_scenes", return_value=tuple(map(list, zip(*pairs)))), \
             patch.object(pm, "_make_pairs", return_value=pairs):
            result = pm.create_segments_mapping()
        self.assertEqual(result.relation, MappingRelation.UNRESOLVED)
        with self.assertRaises(RuntimeError):
            _validate(result)
        evidence = result.regional
        self.assertLessEqual(sum(map(len, evidence.inspected)), 512)
        if case in ("static", "black"):
            self.assertEqual([gap.kind for gap in evidence.gaps], ["unresolved"])
            self.assertEqual(evidence.regions[0].end.status, "unresolved")
        else:
            self.assertEqual([(g.kind, g.start_ms, g.end_ms) for g in evidence.gaps], expected)
            self.assertEqual(evidence.clock.tempo, 1)
            for a, b, gap in zip(evidence.regions, evidence.regions[1:], evidence.gaps):
                self.assertEqual(a.end.at_ms, gap.start_ms)
                self.assertEqual(b.start.at_ms, gap.end_ms)
                self.assertEqual((a.end.status, b.start.status), ("observed", "observed"))

    @parameterized.expand([
        (case, reverse)
        for case in ("false_match", "false_match_flat_sample", "opposite_edits", "sparse_cut",
                     "static", "repeated", "black")
        for reverse in (False, True)
    ])
    def test_false_pair_discriminates_similar_sequences(self, case, reverse):
        # A mostly static textured scene with a changing central region gives
        # distinct rich pictures whose hash distances still fit the permissive
        # boundary-gap cutoff. Interior evidence must distinguish them.
        rng = np.random.default_rng(44)
        background = rng.integers(0, 256, (45, 80), dtype=np.uint8)
        frames = []
        for _ in range(301):
            frame = background.copy()
            frame[10:35, 25:55] = rng.integers(0, 256, (25, 30), dtype=np.uint8)
            frames.append(cv.resize(frame, (320, 180), interpolation=cv.INTER_NEAREST))
        frames[110] = frames[125].copy()
        if case == "false_match_flat_sample":
            # The second coarse replacement sample is unusable in either
            # orientation. Other distinct rich frames remain inside the same
            # neighbour-bounded radius and must be sampled before giving up.
            frames[115] = np.zeros_like(frames[115])
            frames[130] = np.zeros_like(frames[130])
        elif case == "static":
            frames = [frames[0] if 50 <= i < 225 else frame
                      for i, frame in enumerate(frames)]
        elif case == "repeated":
            frames = [frames[i % 15] for i in range(len(frames))]
        elif case == "black":
            frames = [np.zeros_like(frame) if 50 <= i < 225 else frame
                      for i, frame in enumerate(frames)]
        rhs_frames = list(frames)
        pairs = [(i * 1000, i * 1000 - (600 if i == 5 else 0)) for i in range(12)]
        if case == "opposite_edits":
            rhs_frames = frames[:105] + frames[120:150] + frames[200:215] + frames[150:]
        elif case == "sparse_cut":
            rhs_frames = frames[:50] + frames[65:]
            pairs = [(i * 1600, i * 1600 - (600 if i >= 2 else 0)) for i in range(8)]
        for lhs, rhs in pairs:
            np.testing.assert_array_equal(frames[lhs // 40], rhs_frames[rhs // 40])
        if reverse:
            frames, rhs_frames = rhs_frames, frames
            pairs = [(rhs, lhs) for lhs, rhs in pairs]
        pm = self._make_content_matcher(frames, rhs_frames)

        # Keep the suspect anchors available; extraction, shared-crop
        # calibration, sequence evidence and the final blocker all run for real.
        with patch.object(pm, '_detect_scenes', return_value=([l for l, _ in pairs], [r for _, r in pairs])), \
             patch.object(pm, '_make_pairs', return_value=pairs), \
             patch.object(pm, '_refine_scenes_in_region', return_value=([], [], False)), \
             patch('twotone.tools.melt.pair_matcher.DebugRoutines'):
            if case.startswith("false_match"):
                result = pm.create_segments_mapping()
                self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)
                self.assertEqual(result.content_discontinuities, ())
                self.assertEqual(result.timing_discontinuities, ())
                self.assertTrue(all(lhs == rhs for lhs, rhs in result.mapping))
                self.assertEqual(result.mapping[0], (0, 0))
                self.assertEqual(result.mapping[-1], (12000, 12000))
            else:
                result = pm.create_segments_mapping()
                self.assertTrue(result.content_discontinuities)
                with self.assertRaisesRegex(RuntimeError, "local frame-sequence difference"):
                    _validate(result)

    @parameterized.expand(["false_match", "opposite_edits", "sparse_cut", "ambiguous_black"])
    def test_sparse_step_requires_content_evidence(self, case):
        rng = np.random.default_rng(42)
        frames = [cv.resize(rng.integers(0, 256, (45, 80), dtype=np.uint8), (320, 180),
                            interpolation=cv.INTER_NEAREST)
                  for _ in range(301)]
        # Two identical pictures in an otherwise varying sequence allow a
        # convincing but false single-frame match in two identical videos.
        frames[110] = frames[125].copy()
        rhs_frames = list(frames)
        pairs = [(i * 1000, i * 1000 - (600 if i == 5 else 0)) for i in range(12)]
        if case == "opposite_edits":
            # Remove 15 frames, then insert 15 different frames before the
            # next anchor. Net duration is unchanged and (5000, 4400) is real.
            rhs_frames = frames[:105] + frames[120:150] + frames[200:215] + frames[150:]
        elif case == "sparse_cut":
            rhs_frames = frames[:50] + frames[65:]
            pairs = [(i * 1600, i * 1600 - (600 if i >= 2 else 0)) for i in range(8)]
        elif case == "ambiguous_black":
            frames = [np.zeros_like(frame) if 50 <= i < 225 else frame
                      for i, frame in enumerate(frames)]
            rhs_frames = list(frames)

        # A single image cannot distinguish these cases: every seeded anchor
        # really has identical pictures, including the false match.
        for lhs, rhs in pairs:
            np.testing.assert_array_equal(frames[lhs // 40], rhs_frames[rhs // 40])

        pm = self._make_content_matcher(frames, rhs_frames)
        # Seed the ambiguous visual match; leave decoding, normalization,
        # cropping, sequence checks, fitting and final mapping decisions real.
        with patch.object(pm, '_detect_scenes', return_value=([l for l, _ in pairs], [r for _, r in pairs])), \
             patch.object(pm, '_make_pairs', return_value=pairs), \
             patch.object(pm, '_refine_scenes_in_region', return_value=([], [], False)), \
             patch('twotone.tools.melt.pair_matcher.DebugRoutines'):
            if case == "false_match":
                result = pm.create_segments_mapping()
                self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)
                self.assertEqual(result.frame_slope, 1.0)
                self.assertNotIn((5000, 4400), result.mapping)
                self.assertTrue(all(lhs == rhs for lhs, rhs in result.mapping))
                self.assertEqual(result.mapping[0], (0, 0))
                self.assertEqual(result.mapping[-1], (12000, 12000))
            else:
                result = pm.create_segments_mapping()
                self.assertTrue(result.content_discontinuities)
                with self.assertRaisesRegex(RuntimeError, "local frame-sequence difference"):
                    _validate(result)

    @parameterized.expand([
        (edge, reverse, content)
        for edge in ("first", "last")
        for reverse in (False, True)
        for content in ("cut", "ambiguous_black")
    ])
    def test_outer_interval_requires_content_evidence(self, edge, reverse, content):
        rng = np.random.default_rng(43)
        frames = [cv.resize(rng.integers(0, 256, (45, 80), dtype=np.uint8), (320, 180),
                            interpolation=cv.INTER_NEAREST)
                  for _ in range(601)]
        cut_start = 15 if edge == "first" else 555
        if content == "ambiguous_black":
            # Both anchors look identical, but black cannot establish whether
            # an edit or a spurious pairing produced the timeline step.
            frames = [np.zeros_like(frame)
                      if (i <= 30 if edge == "first" else i >= 555) else frame
                      for i, frame in enumerate(frames)]
        rhs_frames = frames[:cut_start] + frames[cut_start + 15:]
        pairs = [(i * 1200, i * 1200 - (600 if i >= (1 if edge == "first" else 19) else 0))
                 for i in range(20)]
        for lhs, rhs in pairs:
            np.testing.assert_array_equal(frames[lhs // 40], rhs_frames[rhs // 40])
        if reverse:
            frames, rhs_frames = rhs_frames, frames
            pairs = [(rhs, lhs) for lhs, rhs in pairs]
        pm = self._make_content_matcher(frames, rhs_frames)

        # Real extraction, normalization, fitting, detector and local matching.
        # Seed only the sparse initial anchors; cached candidates may refine
        # the interval, but must never erase verified common content at its edge.
        make_pairs = pm._make_pairs

        def seed_initial_pairs(*args, initial=False):
            if initial:
                return pairs
            else:
                return make_pairs(*args)

        with patch.object(pm, '_detect_scenes', return_value=([l for l, _ in pairs], [r for _, r in pairs])), \
             patch.object(pm, '_make_pairs', side_effect=seed_initial_pairs), \
             patch('twotone.tools.melt.pair_matcher.DebugRoutines'):
            result = pm.create_segments_mapping()
        self.assertTrue(result.content_discontinuities)
        with self.assertRaisesRegex(RuntimeError, "local frame-sequence difference"):
            _validate(result)

    def _make_content_matcher(self, frames, rhs_frames):
        workspace = files_utils.Workspace.temporary()
        self.addCleanup(workspace.close)
        paths = []
        for name, images in (("lhs", frames), ("rhs", rhs_frames)):
            path = os.path.join(workspace.root, name + ".avi")
            writer = cv.VideoWriter(path, cv.VideoWriter_fourcc(*"FFV1"), 25.0, (320, 180), False)
            self.assertTrue(writer.isOpened())
            try:
                for frame in images:
                    writer.write(frame)
            finally:
                writer.release()
            paths.append(path)

        interruption = generic_utils.InterruptibleProcess()
        logger = logging.getLogger("test.DiscontinuityContent")
        return PairMatcher(
            interruption, workspace.root, *paths, logger,
            media_analysis_session=media_analysis.MediaAnalysisSession(workspace, interruption, logger),
        )


class BoundaryPredictionTest(unittest.TestCase):
    def test_equal_aspect_crop_rejects_unrelated_edges(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                result = edge_control(reverse)
                self.assertEqual(result["accepted_unrelated"], 0)
                self.assertEqual(result["observed_ms"], result["expected_ms"])

    def test_moving_crop_covers_both_ends(self):
        for result in film_baseline():
            with self.subTest(lhs=result["lhs"]):
                self.assertEqual(result["relation"], "GLOBAL_LINEAR")
                self.assertEqual(result["edges"], [(0, 0), (62240, 62240)])

    @parameterized.expand([
        (edge, reverse) for edge in ("tail", "head") for reverse in (False, True)
    ])
    def test_verified_boundaries_with_nominal_fps_rounding(self, edge, reverse):
        workspace = files_utils.Workspace.temporary()
        self.addCleanup(workspace.close)
        raw, lhs, rhs = [os.path.join(workspace.root, name)
                         for name in ("raw.avi", "lhs.mkv", "rhs.mkv")]
        rng = np.random.default_rng(45)
        writer = cv.VideoWriter(raw, cv.VideoWriter_fourcc(*"FFV1"), 25.0, (320, 180), False)
        self.assertTrue(writer.isOpened())
        try:
            for _ in range(500):
                writer.write(cv.resize(rng.integers(0, 256, (45, 80), dtype=np.uint8),
                                       (320, 180), interpolation=cv.INTER_NEAREST))
        finally:
            writer.release()

        def run(*args):
            return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT)

        # Keep F04's tail anchors and media recipe. The head variant puts the
        # same cadence before the first anchor to exercise leading extension.
        cadence_start = 400 if edge == "tail" else 0
        run("ffmpeg", "-v", "error", "-y", "-i", raw, "-vf",
            f"settb=1/1000,setpts=N*40+if(between(N\\,{cadence_start}\\,{cadence_start + 19})*mod(N\\,2)\\,20\\,0)",
            "-enc_time_base", "1/1000", "-fps_mode", "passthrough", "-c:v", "ffv1", lhs)
        run("ffmpeg", "-v", "error", "-y", "-itsoffset", "2", "-i", lhs, "-c", "copy", rhs)
        run("mkvpropedit", lhs, "--edit", "track:v1", "--set", "default-duration=40000000")
        run("mkvpropedit", rhs, "--edit", "track:v1", "--set", "default-duration=40016006")
        hashes = []
        for path in (lhs, rhs):
            lines = run("ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0",
                        "-fps_mode", "passthrough", "-f", "framemd5", "-").splitlines()
            hashes.append([line.rsplit(",", 1)[1].strip()
                           for line in lines if not line.startswith("#")])
        self.assertEqual(len(hashes[0]), 500)
        self.assertEqual(hashes[0], hashes[1])
        interruption = generic_utils.InterruptibleProcess()
        logger = logging.getLogger("test.BoundaryPrediction")
        analysis = media_analysis.MediaAnalysisSession(workspace, interruption, logger)
        scans = [analysis.fulfill(media_analysis.MediaAnalysisRequest(
            path, path, media_analysis.MediaAnalysisFeature.MATCHING,
        )) for path in (lhs, rhs)]
        timestamps = [sorted(scan.frames) for scan in scans]
        self.assertEqual(timestamps[0], timestamps[1])
        self.assertEqual(timestamps[0], [
            i * 40 + (20 if cadence_start <= i < cadence_start + 20 and i % 2 else 0)
            for i in range(500)
        ])
        pairs = [(timestamps[0][i], timestamps[1][i])
                 for i in range(0 if edge == "tail" else 25, 500, 25)]
        paths = (rhs, lhs) if reverse else (lhs, rhs)
        pm = PairMatcher(interruption, os.path.join(workspace.root, "matcher"), *paths, logger,
                         media_analysis_session=analysis)
        self.assertEqual((pm.lhs.fps, pm.rhs.fps), (24.99, 25.0) if reverse else (25.0, 24.99))
        # Only candidate selection is seeded: fit, classification, extraction,
        # normalization, shared-crop calibration and boundary checks run for real.
        with patch.object(pm, '_detect_scenes', return_value=([l for l, _ in pairs], [r for _, r in pairs])), \
             patch.object(pm, '_make_pairs', return_value=pairs):
            result = pm.create_segments_mapping()
        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)
        self.assertEqual(result.content_discontinuities, ())
        self.assertEqual(result.timing_discontinuities, ())
        for side in (0, 1):
            self.assertLessEqual(abs(result.mapping[0][side] - timestamps[side][0]), 80)
            self.assertLessEqual(abs(result.mapping[-1][side] - timestamps[side][-1]), 80)


class PairMatcherIntegrationTest(MeltTestBase):

    def _make_pair_matcher(
        self,
        interruption: generic_utils.InterruptibleProcess,
        lhs_path: str,
        rhs_path: str,
        logger: logging.Logger | None = None,
    ) -> PairMatcher:
        session = media_analysis.MediaAnalysisSession(
            self.workspace,
            interruption,
            self.logger.getChild("MediaAnalysis"),
        )
        return PairMatcher(
            interruption,
            self.wd.path,
            lhs_path,
            rhs_path,
            logger or self.logger,
            media_analysis_session=session,
        )

    def test_scene_detection_is_stable_and_content_driven(self):
        """Scene detection must be stable — the whole frame-matching pipeline
        keys off it, so non-deterministic cuts would make the mapping unstable.

        Validates three properties on the real fixtures:
        1. Deterministic: identical scene-change timestamps across repeated runs.
        2. Finds the known synthetic cut: the 3s intro boundary is detected.
        3. Content-driven: bbb_gi3 (grass intro) and bbb_bi3 (black intro) share
           the same bbb body starting at 3s, so their cuts from 3s onward match —
           the detector keys off content, not the differing intro.
        """
        grass_intro, _ = self.edge_fixtures["diff_intro_same"]   # bbb_gi3: 3s grass intro + bbb
        black_intro, _ = self.edge_fixtures["black_intro_same"]  # bbb_bi3: 3s black intro + bbb

        interruption = generic_utils.InterruptibleProcess()
        scenes_grass = video_utils.detect_scene_changes(
            grass_intro, threshold=0.3, interruption=interruption, logger=self.logger,
        )
        scenes_grass_again = video_utils.detect_scene_changes(
            grass_intro, threshold=0.3, interruption=interruption, logger=self.logger,
        )

        # 1. Deterministic across runs.
        self.assertEqual(scenes_grass, scenes_grass_again)

        # 2. The known 3s intro boundary is detected (within ~3 frames).
        self.assertTrue(
            any(abs(t - 3000) <= 120 for t in scenes_grass),
            f"expected a scene cut near 3000ms, got {scenes_grass}",
        )

        # 3. Content-driven & stable: the bbb body cuts match across fixtures that
        #    share it, regardless of the (grass vs black) intro before it.
        scenes_black = video_utils.detect_scene_changes(
            black_intro, threshold=0.3, interruption=interruption, logger=self.logger,
        )
        body_grass = [t for t in scenes_grass if t >= 3000]
        body_black = [t for t in scenes_black if t >= 3000]
        self.assertEqual(body_grass, body_black)
        # A real movie body has several cuts — this is not a degenerate match.
        self.assertGreaterEqual(len(body_grass), 5)

    @parameterized.expand([("original", False), ("vhs", True)])
    def test_pair_matcher_vhs_long_shots(self, _name, reverse):
        """Five long shots at 1.05x speed with a moving crop, blur and frame resampling."""
        paths = [self.sample_video_file, self.sample_vhs_video_file]
        if reverse:
            paths.reverse()
        matcher = self._make_pair_matcher(generic_utils.InterruptibleProcess(), *paths)
        result = matcher.create_segments_mapping()
        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR, result.unresolved_reason)
        self.assertGreaterEqual(len(result.discovery.pairs), 6)
        self.assertGreaterEqual(len(result.mapping), 6)
        self.assertEqual(result.mapping[0], (min(matcher.lhs.all_frames), min(matcher.rhs.all_frames)))
        self.assertEqual(result.mapping[-1], (max(matcher.lhs.all_frames), max(matcher.rhs.all_frames)))
        start = min((matcher.rhs if reverse else matcher.lhs).all_frames)
        for left, right in result.mapping:
            original, degraded = (right, left) if reverse else (left, right)
            self.assertAlmostEqual(original - start, degraded * 1.05, delta=80)
        _validate(result)

    def test_pair_matcher_black_intro_same_length(self):
        """Both files have the same length black intro — boundary should extend through it."""
        file1_path, file2_path = self.edge_fixtures["black_intro_same"]

        interruption = generic_utils.InterruptibleProcess()
        pair_matcher = self._make_pair_matcher(interruption, file1_path, file2_path)
        result = pair_matcher.create_segments_mapping()
        mappings = result.mapping
        # The fixtures are related by a 1.03x linear speed change, so the
        # detected relation must be GLOBAL_LINEAR (stable across ffmpeg builds).
        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)

        # 3s black intro on both files — boundary extends through black to edge
        # LHS: bbb_bi3 (65.3s), RHS: bi3_deg103 (63.4s)
        self.assertGreaterEqual(len(mappings), 3)
        # Edge: first pair snapped to (0, 0) through black intro
        self.assertEqual(mappings[0], (0, 0))
        # Edge: last pair near video duration
        self.assertAlmostEqual(mappings[-1][0], 65337, delta=500)
        self.assertAlmostEqual(mappings[-1][1], 63433, delta=500)

        coverage = matching_analysis.coverage_summary(
            mappings,
            video_utils.get_video_duration(file1_path),
            video_utils.get_video_duration(file2_path),
            lhs_fps=pair_matcher.lhs.fps,
            rhs_fps=pair_matcher.rhs.fps,
        )
        self.assertTrue(coverage["full_coverage"])

    def test_pair_matcher_black_intro_different_length(self):
        """Files have different length black intros — algorithm should find content pairs despite offset."""
        file1_path, file2_path = self.edge_fixtures["black_intro_diff"]

        interruption = generic_utils.InterruptibleProcess()
        pair_matcher = self._make_pair_matcher(interruption, file1_path, file2_path)
        result = pair_matcher.create_segments_mapping()
        mappings = result.mapping
        # The fixtures are related by a 1.03x linear speed change, so the
        # detected relation must be GLOBAL_LINEAR (stable across ffmpeg builds).
        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)

        # LHS: bbb_bi2 (64.3s, 2s black intro), RHS: bi6_deg103 (66.5s, 6s black intro)
        # LHS extends to edge through black; RHS starts inside its 6s intro (3-6.5s)
        self.assertGreaterEqual(len(mappings), 3)
        # Edge: LHS snapped to 0; RHS somewhere inside its 6s black intro (3-6.5s)
        self.assertEqual(mappings[0][0], 0)
        self.assertGreater(mappings[0][1], 3000)
        self.assertLess(mappings[0][1], 6500)
        # Edge: both near video duration
        self.assertAlmostEqual(mappings[-1][0], 64103, delta=500)
        self.assertAlmostEqual(mappings[-1][1], 66325, delta=500)

        coverage = matching_analysis.coverage_summary(
            mappings,
            video_utils.get_video_duration(file1_path),
            video_utils.get_video_duration(file2_path),
            lhs_fps=pair_matcher.lhs.fps,
            rhs_fps=pair_matcher.rhs.fps,
        )
        # LHS snapped to 0, RHS inside its 6s black intro — RHS start gap < 6s.
        # Both ends reach their video boundary.
        self.assertFalse(coverage["full_coverage"])
        self.assertEqual(coverage["lhs_start_gap_s"], 0.0)
        self.assertGreater(coverage["rhs_start_gap_s"], 3.0)
        self.assertLess(coverage["rhs_start_gap_s"], 6.5)
        self.assertLess(coverage["lhs_end_gap_s"], 0.5)
        self.assertLess(coverage["rhs_end_gap_s"], 0.5)

    def test_pair_matcher_black_outro(self):
        """Both files have black outro — last pair should extend through it to edge."""
        file1_path, file2_path = self.edge_fixtures["black_outro"]

        interruption = generic_utils.InterruptibleProcess()
        pair_matcher = self._make_pair_matcher(interruption, file1_path, file2_path)
        result = pair_matcher.create_segments_mapping()
        mappings = result.mapping
        # The fixtures are related by a 1.03x linear speed change, so the
        # detected relation must be GLOBAL_LINEAR (stable across ffmpeg builds).
        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)

        # LHS: bbb_bo3 (65.3s, 3s black outro), RHS: bo3_deg103 (63.4s, 3s black outro)
        self.assertGreaterEqual(len(mappings), 3)
        # Edge: first pair snapped to (0, 0) — shared content from the start
        self.assertEqual(mappings[0], (0, 0))
        # Edge: last pair snapped to video duration (through black outro)
        self.assertAlmostEqual(mappings[-1][0], 65337, delta=500)
        self.assertAlmostEqual(mappings[-1][1], 63433, delta=500)

        coverage = matching_analysis.coverage_summary(
            mappings,
            video_utils.get_video_duration(file1_path),
            video_utils.get_video_duration(file2_path),
            lhs_fps=pair_matcher.lhs.fps,
            rhs_fps=pair_matcher.rhs.fps,
        )
        self.assertTrue(coverage["full_coverage"])

    def test_pair_matcher_both_intro_and_outro_black(self):
        """Files have black intro AND outro — both boundaries should be handled."""
        file1_path, file2_path = self.edge_fixtures["both_black"]

        interruption = generic_utils.InterruptibleProcess()
        pair_matcher = self._make_pair_matcher(interruption, file1_path, file2_path)
        result = pair_matcher.create_segments_mapping()
        mappings = result.mapping
        # The fixtures are related by a 1.03x linear speed change, so the
        # detected relation must be GLOBAL_LINEAR (stable across ffmpeg builds).
        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)

        # LHS: bi2_bo2 (66.3s, 2s black intro + 2s black outro)
        # RHS: bi2_bo2_deg103 (64.4s, same + 1.03x speed)
        self.assertGreaterEqual(len(mappings), 3)
        # Edge: first pair snapped to (0, 0) through black intro
        self.assertEqual(mappings[0], (0, 0))
        # Edge: last pair snapped to video duration through black outro
        self.assertAlmostEqual(mappings[-1][0], 66343, delta=500)
        self.assertAlmostEqual(mappings[-1][1], 64415, delta=500)

        coverage = matching_analysis.coverage_summary(
            mappings,
            video_utils.get_video_duration(file1_path),
            video_utils.get_video_duration(file2_path),
            lhs_fps=pair_matcher.lhs.fps,
            rhs_fps=pair_matcher.rhs.fps,
        )
        # Both edges snapped through black intro/outro to video boundaries.
        self.assertTrue(coverage["full_coverage"])

    def test_pair_matcher_no_speed_change(self):
        """Same content with no speed change (ratio ~1.0), only quality degradation."""
        file1_path, file2_path = self.edge_fixtures["no_speed"]

        interruption = generic_utils.InterruptibleProcess()
        pair_matcher = self._make_pair_matcher(interruption, file1_path, file2_path)
        result = pair_matcher.create_segments_mapping()
        mappings = result.mapping
        # Same speed, zero offset: a constant-offset global-linear relation.
        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)

        # LHS: bbb (62.3s), RHS: bbb_deg10 (62.3s, same speed, degraded quality)
        self.assertGreaterEqual(len(mappings), 3)
        # Edge: first pair at (0, 0)
        self.assertEqual(mappings[0], (0, 0))
        # Edge: last pair near video duration (~62.3s)
        self.assertAlmostEqual(mappings[-1][0], 62314, delta=500)
        self.assertAlmostEqual(mappings[-1][1], 62313, delta=500)

        coverage = matching_analysis.coverage_summary(
            mappings,
            video_utils.get_video_duration(file1_path),
            video_utils.get_video_duration(file2_path),
            lhs_fps=pair_matcher.lhs.fps,
            rhs_fps=pair_matcher.rhs.fps,
        )
        self.assertTrue(coverage["full_coverage"])

    def test_pair_matcher_open_matte_vs_widescreen_crop(self):
        """Same content in two transfers of different picture geometry.

        LHS is the full 16:9 (open-matte) master; RHS is a widescreen
        ~2.35:1 crop of it, degraded and speed-changed by 1.03 — the same
        relation as a 4K open-matte release vs an SD widescreen rip of one
        film.  The mapping must still cover both videos edge to edge.

        Regression: the global-linear boundary verification compared raw
        extracted frames, where the geometry difference pushes even the
        exact same picture past any fixed phash gate.  Every gap sample
        failed, the boundaries collapsed to the outermost scene-change
        matches and several minutes of shared content were cut on a real
        4K 16:9 release vs an SD 2.35:1 release of the same film.
        """
        file1_path, file2_path = self.edge_fixtures["open_matte"]

        interruption = generic_utils.InterruptibleProcess()
        pair_matcher = self._make_pair_matcher(interruption, file1_path, file2_path)
        result = pair_matcher.create_segments_mapping()

        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)

        coverage = matching_analysis.coverage_summary(
            result.mapping,
            video_utils.get_video_duration(file1_path),
            video_utils.get_video_duration(file2_path),
            lhs_fps=pair_matcher.lhs.fps,
            rhs_fps=pair_matcher.rhs.fps,
        )
        self.assertTrue(coverage["full_coverage"])

    @parameterized.expand([("wide_base", False), ("pan_and_scan_base", True)])
    def test_pair_matcher_ultra_wide_vs_pan_and_scan(self, _name, reverse):
        """Same content: an ultra-wide master and a pan & scan transfer of it.

        LHS is a spliced ~2.93:1 master (the geometry of a Cinerama
        "smilebox" Blu-ray); RHS shows a full-height window of only ~47% of
        its width, downscaled and lower quality, like a 4:3 TV transfer.
        The window jumps between shots and pans during one of them.  Both
        share one timeline, so every pair must be exact and the mapping
        must cover both videos edge to edge.

        Regression: frames were squashed to a square before hashing, so a
        pan & scan window never resembled its ultra-wide original.  On a
        real Blu-ray vs TV transfer of one film, scene matching found no
        pairs at all ("No matching pairs found between the two files").
        """
        file1_path, file2_path = self.edge_fixtures["pan_and_scan"]
        if reverse:
            file1_path, file2_path = file2_path, file1_path

        interruption = generic_utils.InterruptibleProcess()
        pair_matcher = self._make_pair_matcher(interruption, file1_path, file2_path)
        result = pair_matcher.create_segments_mapping()

        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)
        self.assertEqual({rhs - lhs for lhs, rhs in result.mapping}, {0})

        self.assertEqual(result.mapping[0], (0, 0))
        self.assertEqual(result.mapping[-1], (max(pair_matcher.lhs.all_frames), max(pair_matcher.rhs.all_frames)))
        coverage = matching_analysis.coverage_summary(
            result.mapping,
            video_utils.get_video_duration(file1_path),
            video_utils.get_video_duration(file2_path),
            lhs_fps=pair_matcher.lhs.fps,
            rhs_fps=pair_matcher.rhs.fps,
        )
        self.assertTrue(coverage["full_coverage"])

    def test_pair_matcher_different_intro_same_length(self):
        """Files have different high-entropy intros of similar length, then shared content."""
        file1_path, file2_path = self.edge_fixtures["diff_intro_same"]

        interruption = generic_utils.InterruptibleProcess()
        pair_matcher = self._make_pair_matcher(interruption, file1_path, file2_path)
        result = pair_matcher.create_segments_mapping()
        mappings = result.mapping
        # The shared bodies are related by a 1.03x linear speed change, so
        # the detected relation must be GLOBAL_LINEAR regardless of the
        # divergent intros/outros around them.
        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)

        # LHS: bbb_gi3 (65.3s, 3s grass intro), RHS: atoms_i3_deg (63.5s, 3s atoms intro)
        self.assertGreaterEqual(len(mappings), 3)
        # First pair NOT at edge — content starts at ~3s (after different intros)
        self.assertAlmostEqual(mappings[0][0], 3023, delta=500)
        self.assertAlmostEqual(mappings[0][1], 3057, delta=500)
        # Last pair snapped to video duration (fine-sweep extends to edge)
        self.assertAlmostEqual(mappings[-1][0], 65302, delta=100)
        self.assertAlmostEqual(mappings[-1][1], 63471, delta=100)

        coverage = matching_analysis.coverage_summary(
            mappings,
            video_utils.get_video_duration(file1_path),
            video_utils.get_video_duration(file2_path),
            lhs_fps=pair_matcher.lhs.fps,
            rhs_fps=pair_matcher.rhs.fps,
        )
        # Both files have 3s intros (grass / atoms). Common content starts at ~3s.
        # Start gaps must match the known intro duration within 1s tolerance.
        # End gaps effectively 0 — verified extrapolation reaches the video edge.
        self.assertFalse(coverage["full_coverage"])
        self.assertAlmostEqual(coverage["lhs_start_gap_s"], 3.0, delta=1.0)
        self.assertAlmostEqual(coverage["rhs_start_gap_s"], 3.0, delta=1.0)
        self.assertLess(coverage["lhs_end_gap_s"], 0.1)
        self.assertLess(coverage["rhs_end_gap_s"], 0.1)

    def test_pair_matcher_different_intro_different_length(self):
        """Files have different high-entropy intros of DIFFERENT lengths."""
        file1_path, file2_path = self.edge_fixtures["diff_intro_diff"]

        interruption = generic_utils.InterruptibleProcess()
        pair_matcher = self._make_pair_matcher(interruption, file1_path, file2_path)
        result = pair_matcher.create_segments_mapping()
        mappings = result.mapping
        # The shared bodies are related by a 1.03x linear speed change, so
        # the detected relation must be GLOBAL_LINEAR regardless of the
        # divergent intros/outros around them.
        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)

        # LHS: bbb_gi2 (64.3s, 2s grass intro), RHS: atoms_i5_deg (65.5s, 5s atoms intro)
        self.assertGreaterEqual(len(mappings), 3)
        # First pair NOT at edge — after different intros (2s vs 5s)
        self.assertAlmostEqual(mappings[0][0], 2023, delta=500)
        self.assertAlmostEqual(mappings[0][1], 5057, delta=500)
        # Last pair snapped to video duration (fine-sweep extends to edge)
        self.assertAlmostEqual(mappings[-1][0], 64302, delta=100)
        self.assertAlmostEqual(mappings[-1][1], 65471, delta=100)

        coverage = matching_analysis.coverage_summary(
            mappings,
            video_utils.get_video_duration(file1_path),
            video_utils.get_video_duration(file2_path),
            lhs_fps=pair_matcher.lhs.fps,
            rhs_fps=pair_matcher.rhs.fps,
        )
        # LHS has 2s grass intro, RHS has 5s atoms intro.
        # Start gaps must match known intro durations within 1s tolerance.
        # End gaps effectively 0 — verified extrapolation reaches the video edge.
        self.assertFalse(coverage["full_coverage"])
        self.assertAlmostEqual(coverage["lhs_start_gap_s"], 2.0, delta=1.0)
        self.assertAlmostEqual(coverage["rhs_start_gap_s"], 5.0, delta=1.0)
        self.assertLess(coverage["lhs_end_gap_s"], 0.1)
        self.assertLess(coverage["rhs_end_gap_s"], 0.1)

    def test_pair_matcher_different_outro(self):
        """Files share content but have different high-entropy outros."""
        file1_path, file2_path = self.edge_fixtures["diff_outro"]

        interruption = generic_utils.InterruptibleProcess()
        pair_matcher = self._make_pair_matcher(interruption, file1_path, file2_path)
        result = pair_matcher.create_segments_mapping()
        mappings = result.mapping
        # The fixtures are related by a 1.03x linear speed change, so the
        # detected relation must be GLOBAL_LINEAR (stable across ffmpeg builds).
        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)

        # LHS: bbb_wo3 (65.3s, 3s woman outro), RHS: deg103_atoms_o3 (63.5s, 3s atoms outro)
        self.assertGreaterEqual(len(mappings), 3)
        # Edge: first pair snapped to (0, 0) — shared content from the start
        self.assertEqual(mappings[0], (0, 0))
        # Last pair NOT at edge — content ends before the divergent outros
        # (~62s lhs, ~60s rhs); the walk stops at the last shared frame.
        self.assertAlmostEqual(mappings[-1][0], 62103, delta=1000)
        self.assertAlmostEqual(mappings[-1][1], 60325, delta=1000)

        coverage = matching_analysis.coverage_summary(
            mappings,
            video_utils.get_video_duration(file1_path),
            video_utils.get_video_duration(file2_path),
            lhs_fps=pair_matcher.lhs.fps,
            rhs_fps=pair_matcher.rhs.fps,
        )
        # Start snapped to edge. Both files have 3s outros (woman / atoms) that
        # differ, so the shared range ends before them — end gaps ≈ the outro.
        self.assertFalse(coverage["full_coverage"])
        self.assertEqual(coverage["lhs_start_gap_s"], 0.0)
        self.assertEqual(coverage["rhs_start_gap_s"], 0.0)
        self.assertAlmostEqual(coverage["lhs_end_gap_s"], 3.0, delta=1.0)
        self.assertAlmostEqual(coverage["rhs_end_gap_s"], 3.0, delta=1.0)

    def test_pair_matcher_different_intro_and_outro(self):
        """Files share content but have BOTH different intros AND different outros."""
        file1_path, file2_path = self.edge_fixtures["diff_both"]

        interruption = generic_utils.InterruptibleProcess()
        pair_matcher = self._make_pair_matcher(interruption, file1_path, file2_path)
        result = pair_matcher.create_segments_mapping()
        mappings = result.mapping
        # The shared bodies are related by a 1.03x linear speed change, so
        # the detected relation must be GLOBAL_LINEAR regardless of the
        # divergent intros/outros around them.
        self.assertEqual(result.relation, MappingRelation.GLOBAL_LINEAR)

        # LHS: gi3_wo3 (57.1s, 3s grass intro + 3s woman outro)
        # RHS: ai3d_swo3 (66.5s, 3s atoms intro + 3s seawaves outro)
        self.assertGreaterEqual(len(mappings), 3)
        # First pair NOT at edge — content starts at ~3s (after different intros)
        self.assertAlmostEqual(mappings[0][0], 3263, delta=500)
        self.assertAlmostEqual(mappings[0][1], 3208, delta=500)

        coverage = matching_analysis.coverage_summary(
            mappings,
            video_utils.get_video_duration(file1_path),
            video_utils.get_video_duration(file2_path),
            lhs_fps=pair_matcher.lhs.fps,
            rhs_fps=pair_matcher.rhs.fps,
        )
        # Both files have 3s intros and 3s outros — start/end gaps expected.
        self.assertFalse(coverage["full_coverage"])
        self.assertAlmostEqual(coverage["lhs_start_gap_s"], 3.0, delta=1.0)
        self.assertAlmostEqual(coverage["lhs_end_gap_s"], 3.0, delta=1.0)
        self.assertAlmostEqual(coverage["rhs_start_gap_s"], 3.0, delta=1.0)
        self.assertAlmostEqual(coverage["rhs_end_gap_s"], 3.0, delta=1.0)

    # ---- coverage_summary tests ----

    def test_coverage_summary_full_coverage(self):
        """Pairs touching both edges → full_coverage=True."""
        mappings = [(10, 5), (50000, 47500), (99920, 99920)]
        result = matching_analysis.coverage_summary(
            mappings, 100000, 100000, lhs_fps=25.0, rhs_fps=25.0,
        )
        self.assertTrue(result["full_coverage"])
        self.assertAlmostEqual(result["lhs_start_gap_s"], 0.01, places=3)
        self.assertAlmostEqual(result["rhs_start_gap_s"], 0.005, places=3)
        self.assertAlmostEqual(result["lhs_end_gap_s"], 0.08, places=3)
        self.assertAlmostEqual(result["rhs_end_gap_s"], 0.08, places=3)

    def test_coverage_summary_start_mismatch(self):
        """First pair far from start → full_coverage=False, start gaps reported."""
        mappings = [(3000, 5000), (60000, 58000)]
        result = matching_analysis.coverage_summary(
            mappings, 62000, 60000, lhs_fps=25.0, rhs_fps=25.0,
        )
        self.assertFalse(result["full_coverage"])
        self.assertAlmostEqual(result["lhs_start_gap_s"], 3.0, places=1)
        self.assertAlmostEqual(result["rhs_start_gap_s"], 5.0, places=1)
        # End gaps should be small
        self.assertAlmostEqual(result["lhs_end_gap_s"], 2.0, places=1)
        self.assertAlmostEqual(result["rhs_end_gap_s"], 2.0, places=1)

    def test_coverage_summary_end_mismatch(self):
        """Last pair far from end → full_coverage=False, end gaps reported."""
        mappings = [(20, 15), (55000, 53000)]
        result = matching_analysis.coverage_summary(
            mappings, 62000, 60000, lhs_fps=25.0, rhs_fps=25.0,
        )
        self.assertFalse(result["full_coverage"])
        self.assertAlmostEqual(result["lhs_end_gap_s"], 7.0, places=1)
        self.assertAlmostEqual(result["rhs_end_gap_s"], 7.0, places=1)

    def test_coverage_summary_with_real_no_speed(self):
        """Use actual no_speed fixture — should be full_coverage."""
        file1_path, file2_path = self.edge_fixtures["no_speed"]

        interruption = generic_utils.InterruptibleProcess()
        pair_matcher = self._make_pair_matcher(interruption, file1_path, file2_path)
        mappings = pair_matcher.create_segments_mapping().mapping

        d1 = video_utils.get_video_duration(file1_path)
        d2 = video_utils.get_video_duration(file2_path)
        result = matching_analysis.coverage_summary(
            mappings,
            d1,
            d2,
            lhs_fps=pair_matcher.lhs.fps,
            rhs_fps=pair_matcher.rhs.fps,
        )
        self.assertTrue(result["full_coverage"])

    def test_coverage_summary_with_real_diff_intro(self):
        """Use actual diff_intro_same fixture — should NOT be full_coverage (start gap)."""
        file1_path, file2_path = self.edge_fixtures["diff_intro_same"]

        interruption = generic_utils.InterruptibleProcess()
        pair_matcher = self._make_pair_matcher(interruption, file1_path, file2_path)
        mappings = pair_matcher.create_segments_mapping().mapping

        d1 = video_utils.get_video_duration(file1_path)
        d2 = video_utils.get_video_duration(file2_path)
        result = matching_analysis.coverage_summary(
            mappings,
            d1,
            d2,
            lhs_fps=pair_matcher.lhs.fps,
            rhs_fps=pair_matcher.rhs.fps,
        )
        # Both files have 3s intros. Start gaps must match intro duration.
        self.assertFalse(result["full_coverage"])
        self.assertAlmostEqual(result["lhs_start_gap_s"], 3.0, delta=1.0)
        self.assertAlmostEqual(result["rhs_start_gap_s"], 3.0, delta=1.0)
        self.assertLess(result["lhs_end_gap_s"], 0.1)
        self.assertLess(result["rhs_end_gap_s"], 0.1)
