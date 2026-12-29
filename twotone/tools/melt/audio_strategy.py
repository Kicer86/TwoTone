"""Audio strategy selection for melt timeline mappings.

Pure decisions only: given a validated ``SegmentsMappingResult`` and the
probed facts it cannot carry itself (the effective-fps tempo ratio and the
mapping-to-stream bias), choose how the source audio is fitted to the base
video and build the mapping that strategy is executed with.  Probing stays
with the caller; execution lives in ``audio_patcher``.
"""

import math
import statistics
from dataclasses import dataclass

from . import matching_analysis
from .audio_patcher import AudioStrategy, segment_range
from .pair_matcher import SegmentsMappingResult
from .regional_placement import PlacementPlan

FPS_RATIO_TOLERANCE = 0.001
# Effective-fps ratios closer to 1.0 than this are treated as the same
# playback speed (probe noise), not a real tempo difference.
MIN_TEMPO_RATIO_DELTA = 0.005
# A mapping counts as pure frame-rate drift only when the matched spans
# agree in wall-clock duration within this fraction.
MAX_SAME_SPEED_SPAN_DELTA = 0.01


@dataclass(frozen=True)
class AudioPlan:
    """The chosen strategy and everything it is executed with."""

    strategy: AudioStrategy
    mapping: list[tuple[int, int]]
    unscaled_shift_ms: int = 0
    placement: PlacementPlan | None = None


def plan_audio(
    matching: SegmentsMappingResult,
    *,
    tempo_ratio: float | None,
    stream_bias_ms: int,
    placement: PlacementPlan | None = None,
) -> AudioPlan:
    """Choose the strategy and build its mapping and placement shift.

    *tempo_ratio* is the base-over-source effective-fps ratio (``None`` when
    unknown); *stream_bias_ms* is the base-minus-source mapping-to-stream
    bias used to place an unscaled track (see ``unscaled_timeline_shift_ms``).
    """
    if placement is not None:
        return AudioPlan(AudioStrategy.REGIONAL, [], placement=placement)
    strategy = choose_strategy(matching, tempo_ratio)
    if strategy == AudioStrategy.UNSCALED:
        # Keep an off-grid origin exactly when all observations agree
        # with it. A resampled first frame alone cannot establish that
        # shift, so measure noisy offsets in stream space as usual.
        lhs, rhs = matching.lhs_frame_span, matching.rhs_frame_span
        if lhs and rhs and all(
            left - lhs.first_ms == right - rhs.first_ms for left, right in matching.mapping
        ):
            shift = lhs.first_ms - rhs.first_ms + stream_bias_ms
        else:
            shift = unscaled_timeline_shift_ms(
                matching.mapping,
                matching.lhs_fps,
                stream_bias_ms=stream_bias_ms,
                rhs_fps=matching.rhs_fps,
            )
        return AudioPlan(strategy, matching.mapping, unscaled_shift_ms=shift)

    return AudioPlan(strategy, matching_analysis.strict_mapping(matching.mapping))


def choose_strategy(
    matching: SegmentsMappingResult,
    tempo_ratio: float | None,
) -> AudioStrategy:
    """Pick the strategy for fitting the source audio to the base video.

    *matching* is a validated mapping, so it describes one global linear
    relation.  UNSCALED applies when no time-scale is needed: a constant
    offset, or a frame-rate conversion that preserves playback time
    (different fps but same speed).  Only a genuine playback-speed
    difference (e.g. a 25 fps PAL transfer vs 24 fps) is time-scaled with
    GLOBAL_TIME_SCALE.  UNSCALED still normalizes through the FLAC-domain
    flow because mismatched inputs need deterministic trimming and
    placement; a constant timeline shift carried by the mapping (shared
    content genuinely starting on different wall-clock positions, with no
    container offset recording it) is applied at placement time — see
    ``unscaled_timeline_shift_ms``.

    The mapping the chosen strategy must be applied with is built by
    ``plan_audio``: UNSCALED keeps the raw pairs (they only derive a
    placement shift); GLOBAL_TIME_SCALE needs the strict cleanup for its
    trim ranges.  Mapping edges are not touched here — boundary decisions
    belong to ``PairMatcher``.
    """
    seg_raw = segment_range(matching.mapping)
    raw_source_span = seg_raw.rhs_end - seg_raw.rhs_start
    raw_base_span = seg_raw.lhs_end - seg_raw.lhs_start
    raw_source_per_base = raw_source_span / raw_base_span if raw_base_span else 1.0
    frame_rate_only_drift = is_frame_rate_only_drift(
        matching.mapping,
        tempo_ratio,
        matching.lhs_fps,
        matching.rhs_fps,
    )
    # Scale only when the span ratio is a real speed change and not merely
    # a same-speed frame-rate conversion.
    needs_scaling = needs_fps_scaling(raw_source_per_base) and not frame_rate_only_drift
    return AudioStrategy.GLOBAL_TIME_SCALE if needs_scaling else AudioStrategy.UNSCALED


def needs_fps_scaling(ratio: float) -> bool:
    """Classify a global span as a real playback-speed change.

    This is a strategy-selection policy, not a decision to skip a
    physical transform for an individual audio part.  Per-part scaling is
    instead determined by the sample-derived duration budget in
    :meth:`AudioPatcher._scale_audio_part`.
    """
    return (
        ratio >= 1.0 + FPS_RATIO_TOLERANCE
        or ratio <= 1.0 - FPS_RATIO_TOLERANCE
    )


def is_frame_rate_only_drift(
    mapping: list[tuple[int, int]],
    tempo_ratio: float | None,
    lhs_nominal_fps: float | None,
    rhs_nominal_fps: float | None,
) -> bool:
    """Whether the pairs show a frame-rate change at unchanged playback speed."""
    if len(mapping) < 2 or lhs_nominal_fps is None or rhs_nominal_fps is None or rhs_nominal_fps <= 0:
        return False
    if tempo_ratio is None:
        return False
    nominal_ratio = lhs_nominal_fps / rhs_nominal_fps
    if abs(tempo_ratio - 1.0) < MIN_TEMPO_RATIO_DELTA:
        return False
    if abs(tempo_ratio / nominal_ratio - 1.0) >= MIN_TEMPO_RATIO_DELTA:
        return False

    observed_pairs = sorted(mapping)
    if len(observed_pairs) >= 4:
        observed_pairs = observed_pairs[1:-1]

    seg = segment_range(observed_pairs)
    target_duration = seg.lhs_end - seg.lhs_start
    source_duration = seg.rhs_end - seg.rhs_start
    if target_duration <= 0 or source_duration <= 0:
        return False

    observed_ratio = source_duration / target_duration
    return abs(observed_ratio - 1.0) < MAX_SAME_SPEED_SPAN_DELTA


def unscaled_timeline_shift_ms(
    mapping: list[tuple[int, int]],
    lhs_fps: float | None,
    stream_bias_ms: int = 0,
    rhs_fps: float | None = None,
) -> int:
    """Base-minus-source timeline shift carried by an unscaled mapping.

    UNSCALED plays the source audio without changing speed, so the only degree of
    freedom left is where the track starts on the base timeline.  The
    matched pairs yield that shift as the median of ``lhs - rhs``,
    corrected by ``stream_bias_ms`` — the difference of the two sides'
    mapping-to-stream biases (see ``SourceAligner._mapping_to_video_ms``)
    — so the shift lands in stream space, the space tracks are placed in.
    There a container start offset cancels out: content restored to its
    canonical position by such an offset yields a zero shift and keeps being
    placed by its content start alone.

    A delta close to the base's whole-frame grid is the unambiguous case
    (for example, dropped leading frames) and stays snapped to that grid.
    Small off-grid deltas are timestamp phase noise: two independently
    quantized frame timestamps can differ by up to half a frame from each
    side.  A delta larger than that ambiguity can nevertheless be real when
    the inputs use different frame rates; accept its millisecond median
    when both its robust spread and its beginning-to-end drift remain
    within the same quantization budget.
    """
    if not mapping or not lhs_fps or lhs_fps <= 0:
        return 0

    lhs_frame_ms = 1000 / lhs_fps
    ordered_deltas = [
        lhs - rhs + stream_bias_ms
        for lhs, rhs in sorted(mapping)
    ]
    median_delta = statistics.median(ordered_deltas)
    frames = round(median_delta / lhs_frame_ms)
    snapped_delta = frames * lhs_frame_ms
    if abs(median_delta - snapped_delta) <= lhs_frame_ms / 4:
        return round(snapped_delta)

    rhs_frame_ms = (
        1000 / rhs_fps
        if rhs_fps is not None and rhs_fps > 0
        else lhs_frame_ms
    )
    quantization_budget_ms = (lhs_frame_ms + rhs_frame_ms) / 2
    if abs(median_delta) <= quantization_budget_ms:
        return 0

    deviations = sorted(abs(delta - median_delta) for delta in ordered_deltas)
    p95_index = math.ceil(0.95 * len(deviations)) - 1
    p95_deviation = deviations[p95_index]
    edge_count = max(1, len(ordered_deltas) // 5)
    edge_drift = abs(
        statistics.median(ordered_deltas[:edge_count])
        - statistics.median(ordered_deltas[-edge_count:])
    )
    if (
        p95_deviation > quantization_budget_ms
        or edge_drift > quantization_budget_ms
    ):
        return 0

    return round(median_delta)
