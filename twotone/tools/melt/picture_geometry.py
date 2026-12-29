"""Estimate shared picture geometry from mutual local features."""

from dataclasses import dataclass

import cv2 as cv
import imagehash
import numpy as np
from PIL import Image


# Isotropic scale, horizontal and vertical displacement in normalized pixels.
Transform = tuple[float, float, float]


@dataclass
class Features:
    image: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray | None
    norm: int

    @property
    def size(self) -> int:
        return self.points.nbytes + (self.descriptors.nbytes if self.descriptors is not None else 0)


@dataclass
class Evidence:
    transform: Transform
    inliers: int
    spread: float
    error: float
    overlap: float
    distance: int
    reused: bool


def describe(image: np.ndarray, method: str) -> Features:
    if method == "orb":
        detector: cv.Feature2D = cv.ORB.create(nfeatures=1000)
    elif method == "sift":
        detector = cv.SIFT.create(nfeatures=1000)
    else:
        raise ValueError(method)
    points, descriptors = detector.detectAndCompute(image, None)
    return Features(image, np.asarray([p.pt for p in points], dtype=np.float32), descriptors, detector.defaultNorm())


def overlap_distance(lhs: np.ndarray, rhs: np.ndarray, transform: Transform) -> tuple[float, int] | None:
    """Compare only shared pixels. The same intersection serves both query directions."""
    scale, x, y = transform
    if scale <= 0:
        return None
    height, width = rhs.shape
    left, top = max(0, int(np.ceil(x))), max(0, int(np.ceil(y)))
    right = min(width, int(np.floor(x + scale * lhs.shape[1])))
    bottom = min(height, int(np.floor(y + scale * lhs.shape[0])))
    w, h = right - left, bottom - top
    if min(w, h) < 16:
        return None
    overlap = w * h / max(rhs.size, lhs.size * scale ** 2)
    # Keep interpolation independent of OpenCV's version-specific warpAffine
    # rounding. Pillow maps output to input, with pixel centres at half-integers
    # instead of the integer coordinates used by the feature fit.
    inverse = (1 / scale, 0, (left - x - 0.5) / scale + 0.5,
               0, 1 / scale, (top - y - 0.5) / scale + 0.5)
    warped = Image.fromarray(lhs).transform((w, h), Image.Transform.AFFINE, inverse, Image.Resampling.BILINEAR)
    a = imagehash.phash(warped, hash_size=16)
    b = imagehash.phash(Image.fromarray(rhs[top:bottom, left:right]), hash_size=16)
    return overlap, int(a - b)


def compare(lhs: Features, rhs: Features, prediction: Transform | None = None) -> Evidence | None:
    """Mutual distinct neighbours, robust fit and independent spatial support on both sides."""
    if min(len(lhs.points), len(rhs.points)) < 10:
        return None
    matcher = cv.BFMatcher(lhs.norm)

    def unique(a, b):
        return {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(a, b, k=2)
                if m.distance < 0.75 * n.distance}

    forward = unique(lhs.descriptors, rhs.descriptors)
    reverse = unique(rhs.descriptors, lhs.descriptors)
    pairs = [(i, j) for i, j in forward.items() if reverse.get(j) == i]
    if len(pairs) < 10:
        return None
    i, j = np.asarray(pairs).T
    src, dst = lhs.points[i], rhs.points[j]

    def verify(transform: Transform, reused: bool) -> Evidence | None:
        scale, x, y = transform
        # Bound forward and inverse residuals, regardless of which image is larger.
        errors = np.linalg.norm(src * scale + (x, y) - dst, axis=1) / min(1.0, scale)
        good = errors <= 3
        count = int(good.sum())
        if count < 10:
            return None
        spread = min(cv.contourArea(cv.convexHull(points[good])) / image.size
                     for points, image in ((src, lhs.image), (dst, rhs.image)))
        if spread < 0.05:
            return None
        result = overlap_distance(lhs.image, rhs.image, transform)
        if result is None or result[0] < 0.1:
            return None
        return Evidence(transform, count, spread, float(np.median(errors[good])), *result, reused)

    if prediction is not None:
        supported = verify(prediction, True)
        if supported is not None:
            return supported

    _, mask = cv.estimateAffinePartial2D(src, dst, method=cv.RANSAC, ransacReprojThreshold=3)
    if mask is None or mask.sum() < 10:
        return None
    # Refit without rotation or shear. A rotated logo is not a camera crop.
    a, b = src[mask.ravel() != 0], dst[mask.ravel() != 0]
    centered = a - a.mean(axis=0)
    denominator = np.sum(centered ** 2)
    if not denominator:
        return None
    scale = float(np.sum(centered * (b - b.mean(axis=0))) / denominator)
    if scale <= 0:
        return None
    x, y = np.median(b - scale * a, axis=0)
    return verify((scale, float(x), float(y)), False)
