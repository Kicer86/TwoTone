"""Pure calculations over matched video timestamps and frame coordinates."""

import logging
from collections.abc import Sequence
from typing import NamedTuple, TypedDict

import numpy as np
from sklearn.linear_model import LinearRegression, RANSACRegressor

from . import video_timeline
from .melt_common import FramesInfo

MAX_BOUNDARY_ERROR_FRAMES = 2
MAX_RELATIVE_RATIO_ERROR = 0.05
MAX_GAP_TIME_DEFICIT_MS = 2000
MAX_GAP_TIME_DEFICIT_RATIO = 0.02
MAX_GLOBAL_LINEAR_STEP_ERROR_FRAMES = 2.0


class Discontinuity(NamedTuple):
    """One suspicious step between two adjacent matched pairs."""

    lhs_from: int
    lhs_to: int
    rhs_from: int
    rhs_to: int
    deficit_ms: int


DiscontinuityGroup = list[Discontinuity]


class GlobalLinearDiscontinuityReport(NamedTuple):
    """Suspected content cuts and timestamp steps with continuous decode order.

    Content entries remain unresolved until verified against images. Timing
    entries also prohibit audio execution: equal decoded advances do not make
    the source PTS representable by one supported audio transform. Inferred
    frame steps nominate refinement regions but alone prove neither verdict.
    """

    content: list[Discontinuity]
    timing: list[Discontinuity]
    frame_steps: tuple[Discontinuity, ...] = ()


class CoverageSummary(TypedDict):
    """Human-readable coverage report for two matched files."""

    full_coverage: bool
    lhs_start_gap_s: float
    rhs_start_gap_s: float
    lhs_end_gap_s: float
    rhs_end_gap_s: float
    ratio: float


class RelationDiagnostics(NamedTuple):
    """Frame-space metrics used to explain a mapping-relation decision."""

    expected_ratio: float
    matched_pairs: int
    coordinates_available: bool
    median_offset: float | None = None
    std_offset: float | None = None
    lhs_span: float | None = None
    observed_ratio: float | None = None
    frame_slope: float | None = None
    time_scale: float | None = None


class DiscontinuityRegionDescription(NamedTuple):
    """Shared calculated facts for one discontinuity diagnostic region."""

    group: tuple[Discontinuity, ...]
    lhs_range: tuple[int, int]
    rhs_range: tuple[int, int]
    lhs_frame_range: tuple[int, int]
    rhs_frame_range: tuple[int, int]
    step_frame_ranges: tuple[tuple[int, int, int, int], ...]
    frame_errors: tuple[float, ...]
    compensating: bool


def nearest_three(timestamps: list[int], target: int) -> list[int]:
    """Return the timestamp immediately around *target*, plus its neighbors."""
    timestamps = sorted(timestamps)
    index = int(np.searchsorted(timestamps, target))
    return timestamps[max(0, index - 1):index + 2]


def snap_to_nearest_frame(keys: list[int], target: int) -> int:
    """Return the sorted timestamp closest to *target*, preferring the lower tie."""
    index = int(np.searchsorted(keys, target))
    candidates = []
    if index > 0:
        candidates.append(keys[index - 1])
    if index < len(keys):
        candidates.append(keys[index])
    return min(candidates, key=lambda key: abs(key - target))


def _compensating(frame_errors: tuple[float, ...], tolerance: float) -> bool:
    return min(frame_errors) < 0 < max(frame_errors) and abs(sum(frame_errors)) <= tolerance


def describe_discontinuity_regions(
    groups: list[DiscontinuityGroup],
    lhs_all_frames: FramesInfo,
    rhs_all_frames: FramesInfo,
    *,
    rhs_fps: float,
    compensation_tolerance_frames: float,
) -> tuple[DiscontinuityRegionDescription, ...]:
    """Calculate facts shared by user-facing and debug diagnostics."""
    descriptions = []
    for group in groups:
        lhs_from, _, rhs_from, _, _ = group[0]
        _, lhs_to, _, rhs_to, _ = group[-1]
        step_frame_ranges = tuple(
            (
                int(lhs_all_frames[step_lhs_from]["frame_id"]),
                int(lhs_all_frames[step_lhs_to]["frame_id"]),
                int(rhs_all_frames[step_rhs_from]["frame_id"]),
                int(rhs_all_frames[step_rhs_to]["frame_id"]),
            )
            for step_lhs_from, step_lhs_to, step_rhs_from, step_rhs_to, _ in group
        )
        frame_errors = tuple(
            deficit_ms * rhs_fps / 1000
            for *_, deficit_ms in group
        )
        descriptions.append(DiscontinuityRegionDescription(
            group=tuple(group),
            lhs_range=(lhs_from, lhs_to),
            rhs_range=(rhs_from, rhs_to),
            lhs_frame_range=(step_frame_ranges[0][0], step_frame_ranges[-1][1]),
            rhs_frame_range=(step_frame_ranges[0][2], step_frame_ranges[-1][3]),
            step_frame_ranges=step_frame_ranges,
            frame_errors=frame_errors,
            compensating=_compensating(frame_errors, compensation_tolerance_frames),
        ))
    return tuple(descriptions)


def timestamp_predictor(pairs: Sequence[tuple[float, float]]) -> tuple[float, float] | None:
    """Robust timestamp prediction from observations, independent of declared rates."""
    observed_pairs = np.asarray(pairs, dtype=float)
    pair_slopes = [
        (rhs2 - rhs1) / (lhs2 - lhs1)
        for index, (lhs1, rhs1) in enumerate(observed_pairs)
        for lhs2, rhs2 in observed_pairs[index + 1:]
        if lhs2 != lhs1
    ]
    if not pair_slopes:
        return None
    slope = float(np.median(pair_slopes))
    intercept = float(np.median(
        observed_pairs[:, 1] - slope * observed_pairs[:, 0]
    ))
    return slope, intercept


def calculate_ratio(pairs: list[tuple[int, int]]) -> float:
    ratios = [
        (right[0] - left[0]) / (right[1] - left[1])
        for left, right in zip(pairs[:-1], pairs[1:])
        if right[1] - left[1] != 0
    ]
    if not ratios:
        return float("nan")
    return float(np.median(ratios))


def drop_crossing_pairs(
    pairs: list[tuple[int, int]],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Split *pairs* into an order-preserving mapping and the dropped matches.

    Shared content keeps its order in both videos, and neither a cut nor an
    insertion reverses it, so two matches whose order differs between the
    timelines cannot both be true.  Of each such pair the match farther from
    the line through all matches (median step ratio, median offset) is
    dropped.
    """
    result = sorted(pairs)
    dropped: list[tuple[int, int]] = []
    if len(result) < 2:
        return result, dropped

    ratio = calculate_ratio(result)
    if not np.isfinite(ratio) or ratio <= 0:
        return result, dropped
    intercept = float(np.median([rhs - lhs / ratio for lhs, rhs in result]))

    def residual(pair: tuple[int, int]) -> float:
        return abs(pair[1] - (pair[0] / ratio + intercept))

    index = 0
    while index + 1 < len(result):
        first, second = result[index], result[index + 1]
        if second[0] > first[0] and second[1] > first[1]:
            index += 1
            continue
        drop_index = index if residual(first) > residual(second) else index + 1
        dropped.append(result.pop(drop_index))
        index = max(0, index - 1)
    return result, dropped


def is_ratio_acceptable(ratio: float, perfect_ratio: float) -> bool:
    return abs(ratio - perfect_ratio) < MAX_RELATIVE_RATIO_ERROR * perfect_ratio


def _flagged_gap_deficits(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return ``(gap_index, deficit_ms)`` for gaps that defy the median slope."""
    if len(pairs) < 3:
        return []

    slopes = [
        (rhs2 - rhs1) / (lhs2 - lhs1)
        for (lhs1, rhs1), (lhs2, rhs2) in zip(pairs[:-1], pairs[1:])
        if lhs2 > lhs1
    ]
    if not slopes:
        return []
    median_slope = float(np.median(slopes))

    flagged: list[tuple[int, int]] = []
    for index, ((lhs1, rhs1), (lhs2, rhs2)) in enumerate(zip(pairs[:-1], pairs[1:])):
        gap = lhs2 - lhs1
        if gap <= 0:
            continue
        deficit = round(gap * median_slope - (rhs2 - rhs1))
        threshold = max(MAX_GAP_TIME_DEFICIT_MS, MAX_GAP_TIME_DEFICIT_RATIO * gap)
        if abs(deficit) > threshold:
            flagged.append((index, deficit))
    return flagged


def find_content_discontinuities(
    mapping: list[tuple[int, int]],
) -> list[Discontinuity]:
    """Locate holes in the shared scene sequence of a matched pair."""
    pairs = sorted(mapping)
    return [
        Discontinuity(pairs[index][0], pairs[index + 1][0], pairs[index][1], pairs[index + 1][1], deficit)
        for index, deficit in _flagged_gap_deficits(pairs)
    ]


def classify_global_linear_discontinuities(
    mapping: list[tuple[int, int]],
    lhs_all_frames: FramesInfo,
    rhs_all_frames: FramesInfo,
    *,
    frame_slope: float,
    lhs_fps: float,
    rhs_fps: float,
) -> GlobalLinearDiscontinuityReport:
    pairs = sorted(mapping)
    if len(pairs) < 2 or frame_slope <= 0 or lhs_fps <= 0 or rhs_fps <= 0:
        return GlobalLinearDiscontinuityReport([], [])

    lhs_ids = video_timeline.presentation_coordinates(lhs_all_frames, lhs_fps)
    rhs_ids = video_timeline.presentation_coordinates(rhs_all_frames, rhs_fps)
    try:
        frame_pairs = [(lhs_ids[lhs_ts], rhs_ids[rhs_ts]) for lhs_ts, rhs_ts in pairs]
        decoded_frame_pairs = [
            (
                int(lhs_all_frames[lhs_ts]["frame_id"]),
                int(rhs_all_frames[rhs_ts]["frame_id"]),
            )
            for lhs_ts, rhs_ts in pairs
        ]
    except KeyError:
        return GlobalLinearDiscontinuityReport(find_content_discontinuities(pairs), [])

    decoded_slopes = [
        (rhs2 - rhs1) / (lhs2 - lhs1)
        for (lhs1, rhs1), (lhs2, rhs2) in zip(decoded_frame_pairs, decoded_frame_pairs[1:])
        if lhs2 > lhs1 and rhs2 > rhs1
    ]
    decoded_slope = float(np.median(decoded_slopes)) if decoded_slopes else None
    timestamp_slopes = [
        (rhs2 - rhs1) / (lhs2 - lhs1)
        for (lhs1, rhs1), (lhs2, rhs2) in zip(pairs, pairs[1:])
        if lhs2 > lhs1 and rhs2 > rhs1
    ]
    timestamp_slope = float(np.median(timestamp_slopes)) if timestamp_slopes else None

    content_result: list[Discontinuity] = []
    timing_result: list[Discontinuity] = []
    frame_steps: list[Discontinuity] = []
    for index, (
        (lhs1, rhs1),
        (lhs2, rhs2),
        (lhs_decoded1, rhs_decoded1),
        (lhs_decoded2, rhs_decoded2),
    ) in enumerate(
        zip(
            frame_pairs,
            frame_pairs[1:],
            decoded_frame_pairs,
            decoded_frame_pairs[1:],
        )
    ):
        lhs_advance = lhs2 - lhs1
        rhs_advance = rhs2 - rhs1
        if lhs_advance <= 0 or rhs_advance <= 0:
            continue
        deficit_frames = lhs_advance * frame_slope - rhs_advance
        if abs(deficit_frames) > MAX_GLOBAL_LINEAR_STEP_ERROR_FRAMES:
            frame_steps.append(Discontinuity(
                pairs[index][0],
                pairs[index + 1][0],
                pairs[index][1],
                pairs[index + 1][1],
                round(deficit_frames * 1000 / rhs_fps),
            ))

        decoded_deficit = None
        if decoded_slope is not None:
            decoded_lhs_advance = lhs_decoded2 - lhs_decoded1
            decoded_rhs_advance = rhs_decoded2 - rhs_decoded1
            if decoded_lhs_advance > 0 and decoded_rhs_advance > 0:
                decoded_deficit = decoded_lhs_advance * decoded_slope - decoded_rhs_advance

        if (
            decoded_deficit is not None
            and abs(decoded_deficit) <= MAX_GLOBAL_LINEAR_STEP_ERROR_FRAMES
        ):
            if timestamp_slope is None:
                continue
            lhs_from, rhs_from = pairs[index]
            lhs_to, rhs_to = pairs[index + 1]
            deficit_ms = (lhs_to - lhs_from) * timestamp_slope - (rhs_to - rhs_from)
            deficit_frames = deficit_ms * rhs_fps / 1000
            # A step both measurements agree on is no timestamp defect, but it
            # still nominates the region for closer matching.
            # Each interval has two endpoints rounded to milliseconds.
            # Allow 1 ms per clock, converting the left error to right time.
            decoded_ms = decoded_deficit * 1000 / rhs_fps
            agrees = abs(deficit_ms - decoded_ms) <= 1 + timestamp_slope
            result = frame_steps if agrees else timing_result
        else:
            deficit_ms = deficit_frames * 1000 / rhs_fps
            result = content_result

        if abs(deficit_frames) > MAX_GLOBAL_LINEAR_STEP_ERROR_FRAMES:
            result.append(Discontinuity(
                pairs[index][0],
                pairs[index + 1][0],
                pairs[index][1],
                pairs[index + 1][1],
                round(deficit_ms),
            ))

    return GlobalLinearDiscontinuityReport(content_result, timing_result, tuple(frame_steps))


def find_global_linear_content_discontinuities(
    mapping: list[tuple[int, int]],
    lhs_all_frames: FramesInfo,
    rhs_all_frames: FramesInfo,
    *,
    frame_slope: float,
    lhs_fps: float,
    rhs_fps: float,
    require_decoded_confirmation: bool = True,
) -> list[Discontinuity]:
    report = classify_global_linear_discontinuities(
        mapping,
        lhs_all_frames,
        rhs_all_frames,
        frame_slope=frame_slope,
        lhs_fps=lhs_fps,
        rhs_fps=rhs_fps,
    )
    if require_decoded_confirmation:
        return report.content
    gaps = {gap[:4]: gap for gap in (*report.frame_steps, *report.content, *report.timing)}
    return sorted(gaps.values())


def coverage_summary(
    mappings: list[tuple[int, int]],
    lhs_duration_ms: int,
    rhs_duration_ms: int,
    *,
    lhs_fps: float,
    rhs_fps: float,
) -> CoverageSummary:
    """Compute the exact unmatched edges and full-coverage verdict."""
    first = mappings[0]
    last = mappings[-1]

    lhs_start_gap = first[0]
    rhs_start_gap = first[1]
    lhs_end_gap = max(0, lhs_duration_ms - last[0])
    rhs_end_gap = max(0, rhs_duration_ms - last[1])

    if lhs_fps <= 0 or rhs_fps <= 0:
        raise ValueError("FPS values must be positive")

    lhs_frame_duration_ms = 1000 / lhs_fps
    rhs_frame_duration_ms = 1000 / rhs_fps
    lhs_edge_tolerance_ms = MAX_BOUNDARY_ERROR_FRAMES * lhs_frame_duration_ms
    rhs_edge_tolerance_ms = MAX_BOUNDARY_ERROR_FRAMES * rhs_frame_duration_ms

    lhs_end_error = max(0, lhs_end_gap - lhs_frame_duration_ms)
    rhs_end_error = max(0, rhs_end_gap - rhs_frame_duration_ms)
    full_coverage = (
        lhs_start_gap <= lhs_edge_tolerance_ms
        and lhs_end_error <= lhs_edge_tolerance_ms
        and rhs_start_gap <= rhs_edge_tolerance_ms
        and rhs_end_error <= rhs_edge_tolerance_ms
    )

    return {
        "full_coverage": full_coverage,
        "lhs_start_gap_s": lhs_start_gap / 1000,
        "rhs_start_gap_s": rhs_start_gap / 1000,
        "lhs_end_gap_s": lhs_end_gap / 1000,
        "rhs_end_gap_s": rhs_end_gap / 1000,
        "ratio": calculate_ratio(mappings),
    }


def fit_constant_offset(
    lhs_frame_ids: np.ndarray,
    rhs_frame_ids: np.ndarray,
    matching_pairs: list[tuple[int, int]],
    *,
    lhs_fps: float,
    rhs_fps: float,
    max_std: float,
    min_two_pair_span: int,
    logger: logging.Logger,
) -> tuple[float, float] | None:
    """Fit ``rhs_frame = lhs_frame + intercept`` when the offset is stable."""
    if len(matching_pairs) == 2:
        span = min(int(np.ptp(lhs_frame_ids)), int(np.ptp(rhs_frame_ids)))
        if span < min_two_pair_span:
            logger.debug(
                "Constant-offset check: only two pairs spanning %d frames — skipping",
                span,
            )
            return None

    offsets = lhs_frame_ids - rhs_frame_ids
    std_offset = float(np.std(offsets))
    if std_offset > max_std:
        logger.debug(
            "Constant-offset check: frame-number std=%.2f exceeds %.1f — skipping",
            std_offset,
            max_std,
        )
        return None

    ratio = calculate_ratio(matching_pairs)
    expected_ratio = rhs_fps / lhs_fps
    if not is_ratio_acceptable(ratio, expected_ratio):
        logger.debug(
            "Constant-offset check: ratio=%.4f too far from expected %.4f — skipping",
            ratio,
            expected_ratio,
        )
        return None

    offset = round(float(np.median(offsets)))
    logger.debug(
        "Constant offset detected: %d frame(s) (median=%.1f, std=%.2f).",
        offset,
        float(np.median(offsets)),
        std_offset,
    )
    return (1.0, float(-offset))


def fit_linear_drift(
    lhs_frame_ids: np.ndarray,
    rhs_frame_ids: np.ndarray,
    *,
    lhs_fps: float,
    rhs_fps: float,
    max_slope_delta: float,
    max_median_residual_frames: float,
    max_p95_residual_frames: float,
    max_outlier_ratio: float,
    min_span_frames: int,
) -> tuple[float, float] | str:
    """Fit a near-identity or nominal-FPS drift line with RANSAC.

    Returns ``(slope, intercept)``, or why the pairs do not support one line.
    """
    pair_count = len(lhs_frame_ids)
    if pair_count < 4:
        return f"only {pair_count} matched pair(s); one line needs at least 4"

    lhs_span = float(np.max(lhs_frame_ids) - np.min(lhs_frame_ids))
    if lhs_span < min_span_frames:
        return (
            f"the matched pairs span only {lhs_span:.0f} frames; "
            f"one line needs at least {min_span_frames}"
        )

    ransac = RANSACRegressor(
        LinearRegression(),
        residual_threshold=max_p95_residual_frames,
        random_state=0,
    )
    ransac.fit(lhs_frame_ids.reshape(-1, 1), rhs_frame_ids)
    inliers = ransac.inlier_mask_
    if inliers is None:
        inliers = np.ones(pair_count, dtype=bool)

    inlier_count = int(np.sum(inliers))
    if inlier_count < 4:
        return f"only {inlier_count} of {pair_count} matched pairs lie on one line"

    outlier_ratio = 1.0 - inlier_count / pair_count
    if outlier_ratio > max_outlier_ratio:
        return (
            f"{outlier_ratio:.0%} of {pair_count} matched pairs lie off the best "
            f"line (limit {max_outlier_ratio:.0%})"
        )

    model = LinearRegression()
    model.fit(lhs_frame_ids[inliers].reshape(-1, 1), rhs_frame_ids[inliers])
    slope = float(model.coef_[0])
    intercept = float(model.intercept_)

    if slope <= 0:
        return f"the best line has a non-positive frame slope {slope:.6f}"

    nominal_fps_ratio = rhs_fps / lhs_fps if lhs_fps else 1.0
    slope_delta = min(abs(slope / anchor - 1.0) for anchor in (1.0, nominal_fps_ratio))
    if slope_delta > max_slope_delta:
        return (
            f"the best line's frame slope {slope:.6f} differs from both 1 and the "
            f"frame-rate ratio {nominal_fps_ratio:.6f} by more than {max_slope_delta:.0%}"
        )

    predicted_rhs = model.predict(lhs_frame_ids[inliers].reshape(-1, 1))
    residuals = np.abs(rhs_frame_ids[inliers] - predicted_rhs)
    median_residual = float(np.median(residuals))
    p95_residual = float(np.percentile(residuals, 95))
    if median_residual > max_median_residual_frames or p95_residual > max_p95_residual_frames:
        return (
            f"the matched pairs deviate from the best line by {median_residual:.2f} "
            f"(median) / {p95_residual:.2f} (95th percentile) frames; limits "
            f"{max_median_residual_frames:g} / {max_p95_residual_frames:g}"
        )

    return (slope, intercept)


def relation_diagnostics(
    matching_pairs: list[tuple[int, int]],
    lhs_all_frames: FramesInfo,
    rhs_all_frames: FramesInfo,
    *,
    lhs_fps: float,
    rhs_fps: float,
) -> RelationDiagnostics:
    expected_ratio = rhs_fps / lhs_fps if lhs_fps else float("nan")
    if len(matching_pairs) < 2:
        return RelationDiagnostics(expected_ratio, len(matching_pairs), True)

    lhs_coordinates = video_timeline.presentation_coordinates(lhs_all_frames, lhs_fps)
    rhs_coordinates = video_timeline.presentation_coordinates(rhs_all_frames, rhs_fps)
    try:
        lhs_frame_ids = np.array(
            [lhs_coordinates[lhs] for lhs, _ in matching_pairs],
            dtype=float,
        )
        rhs_frame_ids = np.array(
            [rhs_coordinates[rhs] for _, rhs in matching_pairs],
            dtype=float,
        )
    except KeyError:
        return RelationDiagnostics(expected_ratio, len(matching_pairs), False)

    frame_offsets = lhs_frame_ids - rhs_frame_ids
    lhs_span = float(np.ptp(lhs_frame_ids))
    if lhs_span > 0:
        slope = float(np.polyfit(lhs_frame_ids, rhs_frame_ids, 1)[0])
    else:
        slope = float("nan")
    time_scale = slope * lhs_fps / rhs_fps if rhs_fps else float("nan")
    return RelationDiagnostics(
        expected_ratio=expected_ratio,
        matched_pairs=len(matching_pairs),
        coordinates_available=True,
        median_offset=float(np.median(frame_offsets)),
        std_offset=float(np.std(frame_offsets)),
        lhs_span=lhs_span,
        observed_ratio=calculate_ratio(matching_pairs),
        frame_slope=slope,
        time_scale=time_scale,
    )


def group_content_discontinuities(
    discontinuities: list[Discontinuity],
) -> list[DiscontinuityGroup]:
    """Group adjacent errors that share their middle matched anchor."""
    groups: list[DiscontinuityGroup] = []
    for discontinuity in sorted(discontinuities):
        if (
            groups
            and groups[-1][-1][1] == discontinuity[0]
            and groups[-1][-1][3] == discontinuity[2]
        ):
            groups[-1].append(discontinuity)
        else:
            groups.append([discontinuity])
    return groups


def temporary_frame_offset_excursion(
    group: DiscontinuityGroup,
    lhs_all_frames: FramesInfo,
    rhs_all_frames: FramesInfo,
    *,
    rhs_fps: float,
) -> tuple[int, int] | None:
    """Return the temporary shift and outer offset for one restored jump.

    Opposing steps whose outer anchors share one frame offset describe a
    local shift that returns at the next anchor.  Any other group is not a
    temporary excursion.
    """
    if len(group) != 2:
        return None

    lhs_from, lhs_middle, rhs_from, rhs_middle, first = group[0]
    _, lhs_to, _, rhs_to, second = group[1]
    errors = first * rhs_fps / 1000, second * rhs_fps / 1000
    if not _compensating(errors, MAX_GLOBAL_LINEAR_STEP_ERROR_FRAMES):
        return None
    lhs_frame_from = int(lhs_all_frames[lhs_from]["frame_id"])
    lhs_frame_middle = int(lhs_all_frames[lhs_middle]["frame_id"])
    lhs_frame_to = int(lhs_all_frames[lhs_to]["frame_id"])
    rhs_frame_from = int(rhs_all_frames[rhs_from]["frame_id"])
    rhs_frame_middle = int(rhs_all_frames[rhs_middle]["frame_id"])
    rhs_frame_to = int(rhs_all_frames[rhs_to]["frame_id"])
    outer_offset = lhs_frame_from - rhs_frame_from
    if lhs_frame_to - rhs_frame_to != outer_offset:
        return None

    temporary_offset = abs(
        (lhs_frame_middle - rhs_frame_middle) - outer_offset
    )
    return temporary_offset, outer_offset


def strict_mapping(mapping: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Collapse duplicate or non-monotonic matches before retiming tracks."""
    if len(mapping) < 2:
        return mapping

    result: list[tuple[int, int]] = []
    for lhs_time, rhs_time in sorted(mapping):
        if result and rhs_time == result[-1][1]:
            result[-1] = (lhs_time, rhs_time)
            continue
        if result and (lhs_time <= result[-1][0] or rhs_time < result[-1][1]):
            continue
        result.append((lhs_time, rhs_time))

    return result if result else mapping
