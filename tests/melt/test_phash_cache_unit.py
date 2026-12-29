import os
import unittest

import cv2 as cv
import imagehash
import numpy as np
from PIL import Image

from twotone.tools.melt.phash_cache import PhashCache, compute_phash
from twotone.tools.utils import files_utils


class PhashCacheTest(unittest.TestCase):
    def setUp(self):
        workspace = files_utils.Workspace.temporary()
        self.addCleanup(workspace.close)
        self.root = workspace.root
        rng = np.random.default_rng(7)
        # Smooth texture: pHash sees structure, not pixel noise.
        self.wide = cv.resize(
            rng.integers(0, 256, (12, 36), dtype=np.uint8), (768, 256), interpolation=cv.INTER_CUBIC,
        )
        self.other = cv.resize(
            rng.integers(0, 256, (12, 36), dtype=np.uint8), (768, 256), interpolation=cv.INTER_CUBIC,
        )

    def _write(self, name: str, image: np.ndarray) -> str:
        path = os.path.join(self.root, name)
        cv.imwrite(path, image)
        return path

    def test_same_geometry_matches_plain_phash(self):
        """Without a geometry difference the distance is the plain pHash distance."""
        lhs = self._write("lhs.png", self.wide)
        rhs = self._write("rhs.png", self.other)
        cache = PhashCache(aspects=(3.0, 3.0))

        expected = imagehash.phash(Image.open(lhs), hash_size=16) - imagehash.phash(Image.open(rhs), hash_size=16)

        self.assertEqual(len(cache.get(lhs).windows), 0)
        self.assertEqual(cache.get(lhs) - cache.get(rhs), expected)

    def test_pan_and_scan_window_matches_its_ultra_wide_source(self):
        """A full-height window anywhere in the wide picture matches it closely.

        Windows advance in 2% steps; a position between two of them costs a
        few bits but stays far below unrelated content.
        """
        cache = PhashCache(aspects=(3.0, 1.375))
        wide = self._write("wide.png", self.wide)
        unrelated = self._write("unrelated.png", self.other)
        for left in (0, 100, 200, 300, 416):
            with self.subTest(left=left):
                window = self._write(f"window_{left}.png", self.wide[:, left:left + 352])

                self.assertLessEqual(cache.get(window) - cache.get(wide), 32)
                self.assertLessEqual(cache.get(wide) - cache.get(window), 32)
                self.assertGreater(cache.get(window) - cache.get(unrelated), 90)

    def test_letterboxed_window_matches_its_open_matte_source(self):
        """A full-width band of a taller picture matches it the other way round."""
        tall = cv.resize(self.wide[:, :352], (352, 256), interpolation=cv.INTER_AREA)
        cache = PhashCache(aspects=(1.375, 2.4))
        source = self._write("tall.png", tall)
        band = self._write("band.png", tall[55:202, :])

        self.assertLessEqual(cache.get(band) - cache.get(source), 24)

    def test_compute_phash_without_aspects_has_no_windows(self):
        path = self._write("frame.png", self.wide)

        self.assertEqual(len(compute_phash(path).windows), 0)
