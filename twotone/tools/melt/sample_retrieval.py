"""Bounded candidate retrieval on informative scene and long-shot samples."""

from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache
from heapq import nsmallest
from logging import Logger

import cv2 as cv
import numpy as np

from . import matching_analysis, picture_geometry
from .frame_comparison import MIN_PHASH_CUTOFF, extracted_path
from .melt_common import FramesInfo
from .ordered_matching import Candidate, Discovery, Pair, discover
from .phash_cache import PhashCache


def distinct_samples(frames: FramesInfo, phash: PhashCache) -> dict[int, str]:
    """A held picture supplies only one observation, even across sampling passes."""
    samples = {}
    previous = None
    for t, info in sorted(frames.items()):
        path = extracted_path(info)
        bits = phash.get(path).full
        if previous is None or np.count_nonzero(bits != previous) > 4:
            samples[t] = path
            previous = bits
    return samples


def hash_candidates(lhs: dict[int, str], rhs: dict[int, str], phash: PhashCache) -> list[Candidate]:
    targets = [(r, phash.get(path)) for r, path in rhs.items()]
    candidates: list[Candidate] = []
    for l, path in lhs.items():
        query = phash.get(path)
        matches = nsmallest(4, ((query - target, r) for r, target in targets))
        candidates.extend(Candidate(l, r, distance) for distance, r in matches)
    return candidates


def _read(path: str) -> np.ndarray:
    image = cv.imread(path, cv.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Unable to read normalized image {path}")
    return image


def _words(path: str) -> set[tuple[int, int]]:
    """Index independent byte pairs of ORB descriptors, ignoring keypoint order."""
    image = _read(path)
    _, descriptors = cv.ORB.create(nfeatures=256).detectAndCompute(image, None)
    if descriptors is None:
        return set()
    return {(i, int(word)) for row in descriptors.view(np.uint16) for i, word in enumerate(row[:4])}


def orb_candidates(lhs: dict[int, str], rhs: dict[int, str]) -> set[tuple[int, int]]:
    index: dict[tuple[int, int], list[int]] = defaultdict(list)
    for r, path in rhs.items():
        for word in _words(path):
            index[word].append(r)
    pairs: set[tuple[int, int]] = set()
    for l, path in lhs.items():
        votes: Counter[int] = Counter()
        for word in _words(path):
            targets = index.get(word, [])
            if len(targets) <= 16:
                votes.update(targets)
        pairs.update((l, r) for r in nsmallest(4, votes, key=lambda t: (-votes[t], t)))
    return pairs


def verify_samples(lhs: dict[int, str], rhs: dict[int, str], hashes: list[Candidate],
                   checked: dict[tuple[int, int], int | None], logger: Logger) -> Discovery:
    """Verify the union of two shortlists. Never retry a rejected correspondence."""
    by_hash = {(c.left, c.right) for c in hashes}
    by_orb = orb_candidates(lhs, rhs)

    verify_pairs(lhs, rhs, by_hash | by_orb, checked)
    supported = [Candidate(l, r, distance) for (l, r), distance in checked.items()
                 if distance is not None and l in lhs and r in rhs]
    logger.debug("Verified samples %s", supported)
    result = discover(supported)
    pairs = set(result.pairs)
    logger.debug("Ordered anchors %d (hash %d/%d, indexed ORB %d/%d, SIFT supported %d/%d): %s",
                 len(pairs), len(pairs & by_hash), len(by_hash), len(pairs & by_orb), len(by_orb),
                 len(supported), len(checked), result.runs)
    return result


def verify_pairs(
    lhs: dict[int, str], rhs: dict[int, str], pairs: set[Pair], checked: dict[Pair, int | None],
) -> None:
    @lru_cache(maxsize=32)
    def features(path: str) -> picture_geometry.Features:
        return picture_geometry.describe(_read(path), "sift")

    for l, r in sorted(pairs - checked.keys()):
        evidence = picture_geometry.compare(features(lhs[l]), features(rhs[r]))
        checked[l, r] = evidence.distance if evidence else None


def adjacent_candidates(
    pairs: list[Pair], lhs: list[int], rhs: list[int], checked: dict[Pair, int | None],
) -> dict[Pair, tuple[list[Pair], int]]:
    """Propose one-frame corrections for sampling jitter in a single run.

    Keep the original discovery intact. Only propose neighbours that
    improve timing without crossing another anchor or moving an edge.
    """
    prediction = matching_analysis.timestamp_predictor(pairs)
    if prediction is None:
        return {}
    slope, intercept = prediction
    candidates = {}
    for n, (l, r) in enumerate(pairs):
        i, j = bisect_left(lhs, l), bisect_left(rhs, r)
        if not (0 < i < len(lhs) - 1 and 0 < j < len(rhs) - 1):
            continue
        residual = r - (slope * l + intercept)
        step = 1 if residual > 0 else -1
        a, b = lhs[i + step], rhs[j - step]
        frame = min((l - lhs[i - 1]) * slope, (lhs[i + 1] - l) * slope,
                    r - rhs[j - 1], rhs[j + 1] - r)
        if not 0.5 * frame < abs(residual) < matching_analysis.MAX_GLOBAL_LINEAR_STEP_ERROR_FRAMES * frame:
            continue
        # A tie in picture quality favours the more consistent timestamp.
        # Beyond one frame, require an independently strong match within
        # one frame instead of ranking tiny hash differences across crops.
        distance = checked[l, r]
        if distance is None:
            continue
        limit = MIN_PHASH_CUTOFF if abs(residual) > frame else min(distance, MIN_PHASH_CUTOFF)
        options = []
        for x, y in ((a, r), (l, b)):
            if n and (x <= pairs[n - 1][0] or y <= pairs[n - 1][1]):
                continue
            if n + 1 < len(pairs) and (x >= pairs[n + 1][0] or y >= pairs[n + 1][1]):
                continue
            # A neighbour separated by a missing frame is not sampling jitter.
            if max(abs(x - l) * slope, abs(y - r)) >= 2 * frame:
                continue
            if abs(y - (slope * x + intercept)) < min(abs(residual), frame):
                options.append((x, y))
        if options:
            candidates[l, r] = (options, limit)
    return candidates
