"""Half-open edit placements shared by audio and text subtitles."""

from fractions import Fraction
from math import isfinite
from typing import NamedTuple

from .matching_analysis import Discontinuity
from .regional_matching import Gap, RegionalMapping


class Placement(NamedTuple):
    base_start: Fraction
    base_end: Fraction
    source_start: Fraction
    source_end: Fraction


class PlacementPlan(NamedTuple):
    tempo: Fraction  # source milliseconds per base millisecond
    regions: tuple[Placement, ...]
    gaps: tuple[Gap, ...]

    def to_base(self, region: Placement, source_ms: Fraction) -> Fraction:
        """Anchor each cut independently, without changing tempo to hit the far edge."""
        return min(region.base_end, region.base_start + (source_ms - region.source_start) / self.tempo)


def plan_regions(evidence: RegionalMapping, steps: tuple[Discontinuity, ...]) -> PlacementPlan:
    """Require direct support on both sides of every splice and inside each run."""
    clock = evidence.clock
    if not evidence.local_edits or not evidence.gaps or len(evidence.regions) != len(evidence.gaps) + 1:
        raise ValueError("incomplete internal edit evidence")
    if clock.uncertainty or clock.tempo is None or not isfinite(clock.tempo) or clock.tempo <= 0:
        raise ValueError(clock.uncertainty or "no common playback rate")
    tempo = Fraction(str(clock.tempo))
    placements: list[Placement] = []
    for i, region in enumerate(evidence.regions):
        start, end = region.start, region.end
        left, right = start.at_ms
        stop, limit = end.at_ms
        label = f"internal edit region {i + 1}"
        # Matroska often lacks an exclusive stream end. At the outer tail
        # only, stop at the last verified start on both sides. Never infer
        # the length of that picture or apply this rule to a splice.
        bounded_tail = (i == len(evidence.regions) - 1 and end.status == "unresolved"
                        and None in end.at_ms and end.support == end.placement_ms)
        if bounded_tail:
            stop, limit = Fraction(end.support[0]), Fraction(end.support[1])
        extended_head = i == 0 and start.status == "inferred" and start.support == start.placement_ms
        extended_tail = (i == len(evidence.regions) - 1 and end.status == "inferred"
                         and end.support == end.placement_ms)
        if ((start.status != "observed" and not extended_head)
                or (end.status != "observed" and not extended_tail and not bounded_tail) or
                left is None or right is None or stop is None or limit is None):
            raise ValueError(f"{label} lacks observed boundaries")
        pairs = region.observations
        if (len(pairs) < 3 or (not extended_head and pairs[0] != start.support)
                or (i < len(evidence.gaps) and pairs[-1] != end.support) or
                any(a >= c or b >= d for (a, b), (c, d) in zip(pairs, pairs[1:]))):
            raise ValueError(f"{label} needs two ordered edges and an independent interior match")
        if (stop <= left or limit <= right or abs(start.support[0] - left) > 1 or abs(start.support[1] - right) > 1
                or pairs[0][0] < start.support[0] or pairs[0][1] < start.support[1]
                or pairs[-1][0] > end.support[0] or pairs[-1][1] > end.support[1]
                or (not bounded_tail and (end.support[0] >= stop or end.support[1] >= limit))):
            raise ValueError(f"{label} has inconsistent bounds")
        # Paired observations are rounded to ms. Check them against the exact
        # start and check the exclusive stop independently, including VFR tails.
        if (abs((limit - right) - tempo * (stop - left)) > 2 or
                any(abs((source - right) - tempo * (base - left)) > 2 for base, source in pairs)):
            raise ValueError(f"{label} disagrees with the common tempo near {left}–{stop} ms")
        if i:
            gap = evidence.gaps[i - 1]
            previous = placements[-1]
            dl, dr = left - previous.base_end, right - previous.source_end
            kind = "replaced" if dl and dr else "lhs_only" if dl else "rhs_only"
            if (dl < 0 or dr < 0 or not (dl or dr) or gap.kind != kind
                    or gap.start_ms != evidence.regions[i - 1].end.at_ms or gap.end_ms != start.at_ms):
                raise ValueError(f"unverified or inconsistent gap before {label}")
        placements.append(Placement(left, stop, right, limit))

    # A localized cut can explain an older coarse discontinuity only inside
    # its original observation bracket. Never waive a separate step.
    for step in steps:
        if not any(
            step.lhs_from <= before.end.support[0] < after.start.support[0] <= step.lhs_to
            and step.rhs_from <= before.end.support[1] < after.start.support[1] <= step.rhs_to
            for before, after in zip(evidence.regions, evidence.regions[1:])
        ):
            raise ValueError(f"unexplained frame step at {step.lhs_from} ms")
    return PlacementPlan(tempo, tuple(placements), evidence.gaps)
