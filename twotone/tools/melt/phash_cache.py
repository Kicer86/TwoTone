"""Perceptual hashes of comparison-space frame images.

Two transfers of one film may frame the picture differently: a 4:3 pan and
scan window of a scope film, a scope crop of an open-matte master, or a
letterboxed copy of a full-frame one.  The window position can change from
shot to shot.  A frame's hash therefore also carries the hashes of every
window of the image that has the other video's picture geometry, and the
distance between two frames is the best match of either frame with any
window of the other.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil

import imagehash
import numpy as np

from PIL import Image


# Picture geometries closer than this relative difference are the same one.
SAME_ASPECT_TOLERANCE = 0.03
# Window positions advance by this fraction of the image along the free axis.
WINDOW_STEP = 0.02
# One transfer may also show a slightly different part across the window.
WINDOW_SCALES = (1.0, 0.9)


@dataclass(frozen=True)
class FrameHash:
    """Bits of one frame's pHash and of its other-geometry windows."""

    full: np.ndarray
    windows: np.ndarray

    def __sub__(self, other: "FrameHash") -> int:
        distance = int(np.count_nonzero(self.full != other.full))
        if len(other.windows):
            distance = min(distance, int(np.min(np.count_nonzero(other.windows != self.full, axis=1))))
        if len(self.windows):
            distance = min(distance, int(np.min(np.count_nonzero(self.windows != other.full, axis=1))))
        return distance


def _hash_bits(image: Image.Image, hash_size: int) -> np.ndarray:
    return imagehash.phash(image, hash_size=hash_size).hash.flatten()


def _windows(image: Image.Image, aspect: float) -> list[Image.Image]:
    """Crop every window of *image* that has the picture geometry *aspect*."""
    width, height = image.size
    boxes: list[tuple[float, float, float, float]] = []
    for scale in WINDOW_SCALES:
        if aspect < width / height:
            window_height = height * scale
            window_width = window_height * aspect
            free = width - window_width
            positions = max(1, ceil(free / (WINDOW_STEP * width))) + 1
            top = (height - window_height) / 2
            boxes.extend(
                (free * index / (positions - 1), top, free * index / (positions - 1) + window_width, top + window_height)
                for index in range(positions)
            )
        else:
            window_width = width * scale
            window_height = window_width / aspect
            free = height - window_height
            positions = max(1, ceil(free / (WINDOW_STEP * height))) + 1
            left = (width - window_width) / 2
            boxes.extend(
                (left, free * index / (positions - 1), left + window_width, free * index / (positions - 1) + window_height)
                for index in range(positions)
            )
    return [image.crop(box) for box in boxes]


def compute_phash(
    image_path: str,
    hash_size: int = 16,
    aspects: Sequence[float] = (),
) -> FrameHash:
    """Hash the image as it is on disk right now, without caching.

    *aspects* are the picture geometries of the compared videos; every one
    that differs from the image's own geometry contributes its windows.
    """
    with Image.open(image_path) as img:
        image = img.convert("L")
    own_aspect = image.size[0] / image.size[1]
    windows = [
        _hash_bits(window, hash_size)
        for aspect in aspects
        if abs(aspect / own_aspect - 1) > SAME_ASPECT_TOLERANCE
        for window in _windows(image, aspect)
    ]
    return FrameHash(
        full=_hash_bits(image, hash_size),
        windows=np.array(windows, dtype=bool).reshape(len(windows), hash_size * hash_size),
    )


class PhashCache:
    def __init__(self, hash_size: int = 16, aspects: Sequence[float] = ()):
        self.hash_size = hash_size
        self.aspects = tuple(aspects)
        self._memory_cache: dict[str, FrameHash] = {}

    def get(self, image_path: str) -> FrameHash:
        if image_path in self._memory_cache:
            return self._memory_cache[image_path]

        phash = compute_phash(image_path, hash_size=self.hash_size, aspects=self.aspects)

        self._memory_cache[image_path] = phash
        return phash
