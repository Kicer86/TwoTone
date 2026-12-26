"""Chronological picture evidence. Only observations inside a run vote on tempo."""

from bisect import bisect_right
from dataclasses import dataclass, replace
from fractions import Fraction
from statistics import median
from typing import Literal, NamedTuple

import numpy as np

from ..utils.media_analysis import FrameTimeline
from . import matching_analysis
from .frame_comparison import FrameComparison, MatchingSide, MIN_PHASH_CUTOFF, VerifySide, is_rich, phash_distance
from .ordered_matching import Discovery, Pair, Run

# Times on the matching clock, before millisecond rounding when PTS is available.
Position = tuple[Fraction | None, Fraction | None]
Times = tuple[tuple[float, float], ...]
GapKind = Literal["lhs_only", "rhs_only", "replaced", "unresolved"]
MAX_LOCAL_IMAGES = 512
MAX_WINDOW = 96
GRID_DIVISIONS = 32


class Edge(NamedTuple):
    """Exact half-open bound, decoded support and the predicted frame placement.

    For a right edge, placement_ms is the start of the final shared image.
    at_ms is its exclusive end, which may be unknown on either input.
    """
    at_ms: Position
    support: Pair
    status: Literal["observed", "inferred", "unresolved"]
    placement_ms: Pair


class Region(NamedTuple):
    start: Edge
    end: Edge
    observations: Run
    offset_ms: float | None


class Gap(NamedTuple):
    kind: GapKind
    start_ms: Position
    end_ms: Position


class Clock(NamedTuple):
    tempo: float | None
    offsets: tuple[float | None, ...]
    max_residual_ms: float | None
    uncertainty: str | None


@dataclass(frozen=True)
class RegionalMapping:
    """Ordered runs separated by internal gaps. Inspection is deliberately sparse."""
    regions: tuple[Region, ...]
    gaps: tuple[Gap, ...]
    clock: Clock
    pts_defects: tuple[matching_analysis.Discontinuity, ...]
    correspondence_uncertainty: str | None
    # Actual decoded samples, including separated strips at long insertions.
    inspected: tuple[tuple[int, ...], tuple[int, ...]] = ((), ())
    local_edits: bool = False


def _spread(run: Times) -> Times:
    """One vote per time bin in a multi-region fit, even at a burst of cuts."""
    if len(run) <= 2:
        return run
    start = run[0][0]
    width = max(1, (run[-1][0] - start) / 16)
    bins: dict[int, tuple[float, float]] = {}
    for pair in run:
        bins.setdefault(int((pair[0] - start) / width), pair)
    return tuple(bins.values())


def _shared_rate(runs: tuple[Times, ...]) -> float | None:
    """Median of within-run rates, weighted by the time each pair spans.

    Timestamp rounding affects a rate in inverse proportion to its span. A
    short run must not set the tempo used across a feature-length one.
    """
    rates: list[tuple[float, float]] = []
    for run in runs:
        # Divide the run's duration among its pairs. Otherwise the number
        # of votes grows quadratically with the density of scene changes.
        pairs = [((r2 - r1) / (l2 - l1), l2 - l1)
                 for i, (l1, r1) in enumerate(run) for l2, r2 in run[i + 1:] if l2 > l1]
        if pairs:
            scale = (run[-1][0] - run[0][0]) / sum(span for _, span in pairs)
            rates.extend((rate, span * scale) for rate, span in pairs)
    half = sum(span for _, span in rates) / 2
    covered = 0.0
    for rate, span in sorted(rates):
        covered += span
        if covered >= half:
            return rate
    return None


def fit_clock(runs: tuple[Times, ...], frame_ms: float) -> Clock:
    """Use all pairs on one run. Cross-check a shared rate on separated stretches."""
    samples = runs if len(runs) == 1 else tuple(map(_spread, runs))
    unknown = (None,) * len(runs)
    if len(runs) == 1:
        fit = matching_analysis.timestamp_predictor(runs[0])
        rate = fit[0] if fit else None
    else:
        rate = _shared_rate(samples)
    if rate is None or rate <= 0:
        return Clock(None, unknown, None, "insufficient within-run timing evidence")
    tempo = float(rate)
    offsets = tuple(float(median(r - tempo * l for l, r in run)) for run in samples)
    residual = max(abs(r - tempo * l - offset)
                   for run, offset in zip(runs, offsets) for l, r in run)
    if residual > frame_ms * matching_analysis.MAX_GLOBAL_LINEAR_STEP_ERROR_FRAMES:
        return Clock(None, unknown, residual, "stretches disagree on a common playback ratio")
    uncertainty = "isolated correspondence" if any(len(run) < 2 for run in runs) else None
    return Clock(tempo, offsets, residual, uncertainty)


def partition(pairs: list[Pair], starts: set[Pair], frame_ms: float) -> tuple[Run, ...]:
    """Split only. A later fit must never silently erase a suspected step."""
    runs = tuple(tuple(pairs[i:j]) for i, j in _intervals(pairs, starts))
    for _ in range(3):
        rates = [median((d - b) / (c - a) for (a, b), (c, d) in zip(run, run[1:]))
                 for run in map(_spread, runs) if len(run) >= 2]
        if not rates:
            break
        rate = median(rates)
        splits = {p for run in runs for (a, b), p in zip(run, run[1:])
                  if abs(p[1] - b - rate * (p[0] - a)) >
                  matching_analysis.MAX_GLOBAL_LINEAR_STEP_ERROR_FRAMES * frame_ms}
        if not splits:
            break
        starts = starts | splits
        runs = tuple(tuple(pairs[i:j]) for i, j in _intervals(pairs, starts))
    return runs


def _intervals(pairs: list[Pair], starts: set[Pair]):
    indices = [0, *(i for i, p in enumerate(pairs) if i and p in starts), len(pairs)]
    return zip(indices, indices[1:])


class _Timeline:
    def __init__(self, side: MatchingSide, timeline: FrameTimeline | None):
        self.side = side
        self.timeline = timeline
        self.keys = sorted(side.all_frames)

    def time(self, t: int, end: bool = False) -> Fraction | None:
        i = bisect_right(self.keys, t) - 1
        if i < 0:
            return None
        if self.timeline is not None:
            index = self.side.all_frames[self.keys[i]]["frame_id"]
            interval = self.timeline.interval(index)
            value = interval[int(end)] if interval else None
            if value is None:
                return None
            return (value - (self.timeline.origin or 0)) * 1000 + self.timeline.correction_ms
        if end:
            return Fraction(self.keys[i + 1]) if i + 1 < len(self.keys) else None
        return Fraction(self.keys[i])

    def observed_ms(self, t: int) -> float:
        start = self.time(t)
        return float(start if start is not None else t)


def _align(left: list[int | None], right: list[int | None]) -> list[tuple[int, int, int, int, GapKind]]:
    """Local sequence alignment with free skips, bounded by the two trusted pairs.

    A rich picture can still be static. Use only mutually unambiguous matches
    and require two consecutive independent pictures on *each* side of a cut.
    """
    distances = np.array([[(l ^ r).bit_count() if l is not None and r is not None else 256
                           for r in right] for l in left])
    close = distances <= MIN_PHASH_CUTOFF
    unique = close & (close.sum(axis=0) == 1) & (close.sum(axis=1)[:, None] == 1)
    # Longest increasing subsequence of mutual matches. This is equivalent
    # to skipping unmatched images on either side of the small window.
    matches = [(int(i), int(j)) for i, j in zip(*np.nonzero(unique))]
    paths: list[list[Pair]] = []
    for i, j in matches:
        prefix = max((path for path in paths if path[-1][1] < j), key=len, default=[])
        paths.append([*prefix, (i, j)])
    path = max(paths, key=len, default=[])
    edits: list[tuple[int, int, int, int, GapKind]] = []
    for prev, (a, b), (c, d), after in zip(path, path[1:], path[2:], path[3:]):
        if c == a + 1 and d == b + 1:
            continue
        if prev != (a - 1, b - 1) or after != (c + 1, d + 1):
            continue
        x, y = left[a + 1:c], right[b + 1:d]
        kind: GapKind
        if None in x or None in y or close[a + 1:c].any() or close[:, b + 1:d].any():
            if len(x) == len(y):
                continue
            kind = "unresolved"
        elif not x:
            kind = "rhs_only"
        elif not y:
            kind = "lhs_only"
        elif distances[a + 1:c, b + 1:d].min() > 2 * MIN_PHASH_CUTOFF:
            kind = "replaced"
        else:
            continue
        edits.append((a, b, c, d, kind))
    return edits


class RegionalSearch:
    """Refine short brackets in decoded order. Leave uninspected spans explicit."""

    def __init__(self, comparison: FrameComparison, lhs: FrameTimeline | None, rhs: FrameTimeline | None):
        self.comparison = comparison
        self.left = _Timeline(comparison.lhs, lhs)
        self.right = _Timeline(comparison.rhs, rhs)
        self.frame_ms = 1000 / comparison.rhs.fps
        self.views = VerifySide(comparison.lhs), VerifySide(comparison.rhs)

    def _pictures(self, side: VerifySide, times: list[int]) -> list[int | None]:
        result: list[int | None] = []
        for t in times:
            path = self.comparison.comparison_image(side, t)
            if path and is_rich(path):
                bits = self.comparison.phash.get(path).full
                result.append(int.from_bytes(np.packbits(bits).tobytes(), "big"))
            else:
                result.append(None)
        return result

    def _narrow(
        self, views: tuple[VerifySide, VerifySide], x: list[int], y: list[int],
    ) -> tuple[list[int], list[int]]:
        """Test *both* offsets across the full bracket, on the shorter timeline.

        Bound sparse work to 33 triples. Only a distinct switch from the old
        to the new offset justifies a consecutive sweep. On the longer side
        the two predictions may be minutes apart, so decode separate strips.
        """
        reverse = len(x) > len(y)
        short, long = (y, x) if reverse else (x, y)
        first, second = views[::-1] if reverse else views
        delta = len(long) - len(short)
        grid = sorted({round(i * (len(short) - 1) / GRID_DIVISIONS) for i in range(GRID_DIVISIONS + 1)})
        targets = [short[i] for i in grid]
        alternatives = [long[i + shift] for shift in ((0, delta) if delta else (0,)) for i in grid]
        self.comparison.prefetch(first.source, targets)
        self.comparison.prefetch(second.source, alternatives)
        images = self._pictures(first, targets)
        candidates = self._pictures(second, alternatives)
        if not delta:
            # A replacement or opposing edits can leave both ends on the
            # same line. A mismatch nominates a window, never a verdict.
            misses = [i for i, a, b in zip(grid, images, candidates)
                      if a is not None and b is not None and (a ^ b).bit_count() > MIN_PHASH_CUTOFF]
            if not misses:
                return [], []
            lo = max(0, misses[0] - MAX_WINDOW // 2)
            return x[lo:lo + MAX_WINDOW], y[lo:lo + MAX_WINDOW]
        votes = []
        for i, image, old, new in zip(grid, images, candidates, candidates[len(grid):]):
            if image is None or old is None or new is None:
                continue
            before = (image ^ old).bit_count() <= MIN_PHASH_CUTOFF
            after = (image ^ new).bit_count() <= MIN_PHASH_CUTOFF
            if before != after:
                votes.append((i, before))
        switches = [(i, j) for (i, old), (j, new) in zip(votes, votes[1:]) if old != new]
        if len(switches) != 1 or not votes[0][1]:
            return [], []
        a, b = switches[0]
        lo, hi = max(0, a - 2), min(len(short), b + 3)
        if hi - lo > MAX_WINDOW:
            return [], []
        near = short[lo:hi]
        far = long[lo:hi] + long[max(hi, lo + delta):hi + delta]
        return (far, near) if reverse else (near, far)

    def _inspect(
        self, pairs: list[Pair], starts: set[Pair],
    ) -> dict[tuple[Pair, Pair], GapKind]:
        # A skip in a frame-rate conversion is not an edit. Require the
        # observed decoded advances to support frame-for-frame comparison.
        left, right = self.left, self.right
        indices = [(left.side.all_frames[l]["frame_id"], right.side.all_frames[r]["frame_id"]) for l, r in pairs]
        advances = [d - b - (c - a) for (a, b), (c, d) in zip(indices, indices[1:])]
        if not advances or median(advances) != 0:
            return {}
        views = self.views
        windows = []
        budget = MAX_LOCAL_IMAGES
        # Give suspected steps and the two outer intervals priority.
        last = len(advances) - 1
        order = sorted(range(last + 1), key=lambda i: (pairs[i + 1] not in starts, not advances[i],
                                                       i not in (0, last)))
        for i in order:
            p, q = pairs[i:i + 2]
            (a, b), (c, d) = indices[i:i + 2]
            if min(c - a, d - b) < 3 or budget < 8:
                continue
            if not all(t in view.source.normalized_frames for pair in (p, q) for t, view in zip(pair, views)):
                continue
            # This local detector is for high-confidence transfers. A failed
            # hash on a degraded transfer is not proof of missing content.
            if any(phash_distance(self.comparison.phash, left.side.normalized_frames[l],
                                  right.side.normalized_frames[r]) > 4
                   for l, r in (p, q)):
                continue
            x, y = left.keys[a:c + 1], right.keys[b:d + 1]
            if not x or not y or (x[0], y[0]) != p or (x[-1], y[-1]) != q:
                continue
            if max(len(x), len(y)) > MAX_WINDOW + 1:
                cost = (GRID_DIVISIONS + 1) * (3 if advances[i] else 2)
                if budget < cost:
                    continue
                self.comparison.interruption.check_for_stop()
                x, y = self._narrow(views, x, y)
                budget -= cost
            if not x or len(x) + len(y) > budget:
                continue
            windows.append((x, y))
            budget -= len(x) + len(y)
        for k, view in enumerate(views):
            self.comparison.prefetch(view.source, [t for window in windows for t in window[k]])
        cuts: dict[tuple[Pair, Pair], GapKind] = {}
        for x, y in windows:
            self.comparison.interruption.check_for_stop()
            for a, b, c, d, kind in _align(self._pictures(views[0], x), self._pictures(views[1], y)):
                cuts[(x[a], y[b]), (x[c], y[d])] = kind
        return cuts

    def analyze(
        self, pairs: list[Pair], discovery: Discovery,
        content: tuple[matching_analysis.Discontinuity, ...],
        timing: tuple[matching_analysis.Discontinuity, ...], *, certified: bool,
    ) -> RegionalMapping:
        starts = {run[0] for run in discovery.runs[1:]}
        reason = "competing ordered correspondences" if discovery.alternative else None
        if not pairs or any(l not in self.left.side.all_frames or r not in self.right.side.all_frames
                            for l, r in pairs) or any(a >= c or b >= d for (a, b), (c, d) in zip(pairs, pairs[1:])):
            return RegionalMapping((), (), fit_clock((), self.frame_ms), timing, "invalid observations")
        if not certified and not timing and not reason:
            # Discovery can separate runs before the global classifier ever
            # sees them. Its PTS check uses observed decode and time ratios
            # independently of the candidate frame slope.
            left, right = self.left.side, self.right.side
            report = matching_analysis.classify_global_linear_discontinuities(
                pairs, left.all_frames, right.all_frames, frame_slope=1,
                lhs_fps=left.fps, rhs_fps=right.fps,
            )
            timing = tuple(report.timing)
        starts.update((s[1], s[3]) for s in (*content, *timing))
        # For a certified single run keep the robust predictor. Short
        # resampling intervals can give wildly noisy adjacent slopes.
        runs = (tuple(pairs),) if certified and not starts else partition(pairs, starts, self.frame_ms)
        starts = {run[0] for run in runs[1:]}
        cuts = {} if reason or timing else self._inspect(pairs, starts)
        if cuts:
            # Replace a coarse bracket only with direct sequence support.
            for before, after in zip(pairs, pairs[1:]):
                if any(before <= l < r <= after for l, r in cuts):
                    starts.discard(after)
            starts.update(r for _, r in cuts)
            pairs = sorted(set(pairs).union(*(set(cut) for cut in cuts)))
            runs = partition(pairs, starts, self.frame_ms)
        exact = tuple(tuple((self.left.observed_ms(l), self.right.observed_ms(r))
                            for l, r in run) for run in runs)
        if reason:
            clock = Clock(None, (None,) * len(runs), None, reason)
        else:
            clock = fit_clock(exact, self.frame_ms)
        regions: list[Region] = []
        gaps = []
        for i, run in enumerate(runs):
            start = self._edge(run[0], False)
            end = self._edge(run[-1], True)
            if reason:
                start = start._replace(status="unresolved")
                end = end._replace(status="unresolved")
            if i:
                previous = regions[-1]
                kind = cuts.get((previous.observations[-1], run[0]), "unresolved")
                if kind == "unresolved":
                    start = start._replace(status="unresolved")
                    regions[-1] = previous._replace(end=previous.end._replace(status="unresolved"))
                gaps.append(Gap(kind, previous.end.at_ms, start.at_ms))
            regions.append(Region(start, end, run, clock.offsets[i]))
        inspected = tuple(sorted(self.views[0].comparison_cache)), tuple(sorted(self.views[1].comparison_cache))
        return RegionalMapping(tuple(regions), tuple(gaps), clock, timing, reason, inspected, bool(cuts))

    def _edge(self, pair: Pair, end: bool, support: Pair | None = None) -> Edge:
        bounds = self.left.time(pair[0], end), self.right.time(pair[1], end)
        return Edge(bounds, support or pair, "unresolved" if None in bounds else
                    "inferred" if support else "observed", pair)

    def with_boundaries(self, evidence: RegionalMapping, mapping: list[Pair], support: dict[Pair, Pair]) -> RegionalMapping:
        regions = list(evidence.regions)
        if regions and mapping:
            if mapping[0] in support:
                regions[0] = regions[0]._replace(start=self._edge(mapping[0], False, support[mapping[0]]))
            if mapping[-1] in support:
                regions[-1] = regions[-1]._replace(end=self._edge(mapping[-1], True, support[mapping[-1]]))
        return replace(evidence, regions=tuple(regions))
