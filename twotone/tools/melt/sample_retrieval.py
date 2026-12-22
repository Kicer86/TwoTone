"""Bounded candidate retrieval on informative scene and long-shot samples."""

from collections import Counter, defaultdict
from functools import lru_cache
from heapq import nsmallest
from logging import Logger

import cv2 as cv
import numpy as np

from . import picture_geometry
from .frame_comparison import extracted_path
from .melt_common import FramesInfo
from .ordered_matching import Candidate, Discovery, discover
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

    @lru_cache(maxsize=32)
    def features(path: str) -> picture_geometry.Features:
        return picture_geometry.describe(_read(path), "sift")

    for l, r in sorted((by_hash | by_orb) - checked.keys()):
        evidence = picture_geometry.compare(features(lhs[l]), features(rhs[r]))
        checked[l, r] = evidence.distance if evidence else None
    supported = [Candidate(l, r, distance) for (l, r), distance in checked.items()
                 if distance is not None and l in lhs and r in rhs]
    logger.debug("Verified samples %s", supported)
    result = discover(supported)
    pairs = set(result.pairs)
    logger.debug("Ordered anchors %d (hash %d/%d, indexed ORB %d/%d, SIFT supported %d/%d): %s",
                 len(pairs), len(pairs & by_hash), len(by_hash), len(pairs & by_orb), len(by_orb),
                 len(supported), len(checked), result.runs)
    return result
