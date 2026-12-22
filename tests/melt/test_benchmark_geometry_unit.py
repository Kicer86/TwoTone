import unittest

import cv2 as cv
import numpy as np

from melt.benchmark_geometry import calibrate, rank, sequence_scores
from twotone.tools.melt.picture_geometry import compare, describe


class GeometryBenchmarkTest(unittest.TestCase):
    def test_overlap_and_prediction_across_a_reframe(self):
        rng = np.random.default_rng(42)
        image = cv.GaussianBlur(rng.integers(0, 256, (256, 640), dtype=np.uint8), (3, 3), 0)
        for method in ("orb", "sift"):
            with self.subTest(method=method):
                master = describe(image, method)
                left = describe(image[:, :320], method)
                right = describe(image[:, 320:], method)
                match = compare(master, left)
                self.assertIsNotNone(match)
                self.assertAlmostEqual(match.overlap, 0.5, delta=0.01)
                self.assertLessEqual(match.distance, 4)
                self.assertTrue(compare(master, left, match.transform).reused)
                moved = compare(master, right, match.transform)
                self.assertFalse(moved.reused)
                self.assertAlmostEqual(moved.transform[1], -320, delta=1)
                self.assertIsNone(compare(left, right))

    def test_repeated_texture_and_small_logo_do_not_prove_a_match(self):
        rng = np.random.default_rng(8)
        logo = np.zeros((256, 456), dtype=np.uint8)
        logo[60:105, 50:110] = rng.integers(0, 256, (45, 60), dtype=np.uint8)
        for image in (logo, np.zeros_like(logo), np.tile(logo[60:105, 50:110], (8, 8))):
            features = describe(image, "sift")
            self.assertIsNone(compare(features, features))

    def test_calibration_rejects_uninformative_pairs_and_caps_outliers(self):
        self.assertIsNone(calibrate([], [100]))
        self.assertIsNone(calibrate([90, 100, 120], [80]))
        limits = calibrate([4, 5, 6, 8, 120], [35, 38])
        self.assertLess(limits["mad"], 35)
        self.assertLess(limits["capped"], 35)
        self.assertGreater(limits["current"], 35)

    def test_sequence_uses_complete_runs_and_never_crosses_a_cut(self):
        matrix = [[0 if i == j else 5 for j in range(8)] for i in range(8)]
        matrix[1][2] = 0
        self.assertEqual(rank(matrix[1], 1), "tie")
        runs = sequence_scores(matrix, 4)
        self.assertEqual(len(runs), 4)
        self.assertEqual(rank(runs[0], 0), "correct")
        matrix[1][1] = None
        self.assertIsNone(sequence_scores(matrix, 4)[0][0])

    def test_ranking_does_not_count_ties_or_missing_evidence_as_recall(self):
        self.assertEqual(rank([4, 4, 9], 0), "tie")
        self.assertEqual(rank([None, 4, None], 0), "unsupported")
        self.assertEqual(rank([3, 4, 9], 1), "adjacent")
        self.assertEqual(rank([5, 4, 3, 9], 1, 2), "other")
        self.assertEqual(rank([3, 4, 9], 2), "other")
        self.assertEqual(rank([3, 4, 9], 0), "correct")
