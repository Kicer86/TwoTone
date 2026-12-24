import unittest

from twotone.tools.melt import matching_analysis


class MatchingAnalysisUnitTest(unittest.TestCase):
    def test_nearest_three_sorts_and_keeps_sparse_edge_windows(self):
        timestamps = [90, 10, 50]

        self.assertEqual(matching_analysis.nearest_three(timestamps, 5), [10, 50])
        self.assertEqual(matching_analysis.nearest_three(timestamps, 55), [50, 90])
        self.assertEqual(matching_analysis.nearest_three(timestamps, 100), [90])

    def test_snap_to_nearest_frame_prefers_lower_timestamp_on_tie(self):
        self.assertEqual(matching_analysis.snap_to_nearest_frame([10, 90], 50), 10)

    def test_snap_to_nearest_frame_handles_edges_and_empty_input(self):
        self.assertEqual(matching_analysis.snap_to_nearest_frame([10, 50, 90], 5), 10)
        self.assertEqual(matching_analysis.snap_to_nearest_frame([10, 50, 90], 100), 90)
        with self.assertRaises(ValueError):
            matching_analysis.snap_to_nearest_frame([], 50)

    def test_content_discontinuity_flags_commercial_cut(self):
        mapping = [
            (lhs, round(lhs * 0.9864) - (7000 if lhs > 300000 else 0))
            for lhs in range(0, 600001, 10000)
        ]

        result = matching_analysis.find_content_discontinuities(mapping)

        self.assertEqual(result, [(300000, 310000, 295920, 298784, 7000)])

    def test_content_discontinuity_tolerates_speed_waviness(self):
        mapping = [(0, 0)]
        lhs = rhs = 0
        for index in range(60):
            lhs += 10000
            rhs += round(10000 * (1.03 if index % 2 else 0.97))
            mapping.append((lhs, rhs))

        self.assertEqual(matching_analysis.find_content_discontinuities(mapping), [])

    def test_content_discontinuity_threshold_scales_with_gap_length(self):
        base = [(index * 10000, index * 10000) for index in range(30)]
        last_lhs, last_rhs = base[-1]
        sparse = base + [(last_lhs + 160000, last_rhs + 157500)]
        dense = base + [(last_lhs + 20000, last_rhs + 17500)]

        self.assertEqual(matching_analysis.find_content_discontinuities(sparse), [])
        self.assertEqual(
            matching_analysis.find_content_discontinuities(dense),
            [(last_lhs, last_lhs + 20000, last_rhs, last_rhs + 17500, 2500)],
        )

    def test_coverage_summary_accepts_at_most_2_frames_per_edge(self):
        # The last frame starts one frame before the stream end, so an accepted
        # 2-frame boundary error appears as a 3-frame timestamp gap at the end.
        mappings = [(80, 40), (9880, 9940)]

        result = matching_analysis.coverage_summary(
            mappings, 10000, 10000, lhs_fps=25.0, rhs_fps=50.0,
        )

        self.assertTrue(result["full_coverage"])

    def test_coverage_summary_rejects_more_than_2_frames_at_an_edge(self):
        mappings = [(81, 40), (9920, 9960)]

        result = matching_analysis.coverage_summary(
            mappings, 10000, 10000, lhs_fps=25.0, rhs_fps=50.0,
        )

        self.assertFalse(result["full_coverage"])

    def test_coverage_summary_rejects_more_than_2_frames_at_the_end(self):
        mappings = [(80, 40), (9840, 9920)]

        result = matching_analysis.coverage_summary(
            mappings, 10000, 10000, lhs_fps=25.0, rhs_fps=50.0,
        )

        self.assertFalse(result["full_coverage"])

    def test_strict_mapping_collapses_ambiguous_boundary_matches(self):
        mapping = [
            (0, 510),
            (500, 510),
            (24041, 24532),
            (63250, 64540),
            (63250, 65050),
        ]

        result = matching_analysis.strict_mapping(mapping)

        self.assertEqual(
            result,
            [
                (500, 510),
                (24041, 24532),
                (63250, 64540),
            ],
        )

    def test_temporary_frame_offset_excursion_requires_restored_outer_offset(self):
        lhs_frames = {0: {"frame_id": 0}, 1000: {"frame_id": 25}, 2000: {"frame_id": 50}}
        rhs_frames = {0: {"frame_id": 1}, 800: {"frame_id": 21}, 2000: {"frame_id": 51}}
        group = [(0, 1000, 0, 800, 200), (1000, 2000, 800, 2000, -200)]

        self.assertEqual(
            matching_analysis.temporary_frame_offset_excursion(group, lhs_frames, rhs_frames, rhs_fps=25),
            (5, -1),
        )
        self.assertIsNone(
            matching_analysis.temporary_frame_offset_excursion(group[:1], lhs_frames, rhs_frames, rhs_fps=25),
        )
        rhs_frames[2000] = {"frame_id": 53}
        self.assertIsNone(
            matching_analysis.temporary_frame_offset_excursion(group, lhs_frames, rhs_frames, rhs_fps=25),
        )

    @staticmethod
    def _fit_linear_drift(lhs_frame_ids, rhs_frame_ids):
        import numpy as np
        return matching_analysis.fit_linear_drift(
            np.asarray(lhs_frame_ids, dtype=float),
            np.asarray(rhs_frame_ids, dtype=float),
            lhs_fps=25.0,
            rhs_fps=24000 / 1001,
            max_slope_delta=0.05,
            max_median_residual_frames=1.5,
            max_p95_residual_frames=4.0,
            max_outlier_ratio=0.25,
            min_span_frames=250,
        )

    def test_crossing_pairs_drop_the_match_off_the_line(self):
        # Pairs matched in sea-wave footage sped up 1.05x: the match at
        # 47303 ms lands after the next match's source time.
        pairs = [
            (44503, 42377), (44543, 42415), (45303, 43170), (47183, 44943),
            (47303, 45547), (47423, 45094), (48183, 45925), (49423, 47094),
            (53783, 51245), (68303, 65057),
        ]

        kept, dropped = matching_analysis.drop_crossing_pairs(pairs)

        self.assertEqual(dropped, [(47303, 45547)])
        self.assertEqual(kept, [pair for pair in pairs if pair != (47303, 45547)])

    def test_crossing_pairs_can_drop_the_earlier_match(self):
        pairs = [(0, 0), (1000, 1000), (2000, 2600), (2100, 2100), (3000, 3000), (4000, 4000)]

        kept, dropped = matching_analysis.drop_crossing_pairs(pairs)

        self.assertEqual(dropped, [(2000, 2600)])
        self.assertEqual(kept, [(0, 0), (1000, 1000), (2100, 2100), (3000, 3000), (4000, 4000)])

    def test_crossing_pairs_drop_a_repeated_source_time(self):
        pairs = [(0, 0), (1000, 1000), (1100, 1000), (2000, 2000), (3000, 3000)]

        kept, dropped = matching_analysis.drop_crossing_pairs(pairs)

        self.assertEqual(dropped, [(1100, 1000)])
        self.assertEqual(len(kept), 4)

    def test_order_preserving_pairs_are_kept(self):
        pairs = [(0, 100), (1000, 1050), (2000, 2300), (3000, 3000)]

        self.assertEqual(matching_analysis.drop_crossing_pairs(pairs), (pairs, []))

    def test_linear_drift_fits_a_constant_pal_speedup(self):
        lhs = list(range(0, 50000, 1000))
        slope, intercept = self._fit_linear_drift(lhs, [x * 0.95904 + 300 for x in lhs])

        self.assertAlmostEqual(slope, 0.95904, places=5)
        self.assertAlmostEqual(intercept, 300, places=2)

    def test_linear_drift_explains_offset_steps_it_cannot_fit(self):
        # A constant PAL speedup whose offset steps between several levels,
        # as editorial differences between two prints produce.
        lhs = list(range(0, 50000, 1000))
        levels = (0, 12, -9, 30, -20)
        rhs = [x * 0.95904 + levels[index // 10] for index, x in enumerate(lhs)]

        self.assertRegex(
            self._fit_linear_drift(lhs, rhs),
            r"^\d+% of 50 matched pairs lie off the best line \(limit 25%\)$",
        )

    def test_linear_drift_explains_insufficient_pairs(self):
        self.assertEqual(
            self._fit_linear_drift([0, 1000, 2000], [0, 959, 1918]),
            "only 3 matched pair(s); one line needs at least 4",
        )
        self.assertEqual(
            self._fit_linear_drift([0, 50, 100, 150], [0, 48, 96, 144]),
            "the matched pairs span only 150 frames; one line needs at least 250",
        )
