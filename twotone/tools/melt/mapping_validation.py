"""Decide whether a melt video mapping may drive track alignment.

``PairMatcher`` reports what it observed about two videos: the matched
pairs, their relation and any discontinuities.  This module compares those
observations with what the user permits and what melt can execute, and
refuses a mapping that must not reach audio or subtitle alignment.  It is the
single place such a refusal is raised.
"""

import logging

from . import debug_routines, matching_analysis
from .matching_analysis import Discontinuity
from .melt_common import format_timestamp
from .pair_matcher import MappingRelation, SegmentsMappingResult
from .regional_matching import Gap, RegionalMapping
from .regional_placement import PlacementPlan, plan_regions

# Smallest accepted ``--max-temporary-frame-offset``: a temporary shift of at
# most this many frames is already within the global-linear step tolerance.
DEFAULT_MAX_TEMPORARY_FRAME_OFFSET = 2.0
# Two transfers of one film never differ in playback speed by more than this
# fraction; a mapping implying more is an implausible match.
MAX_PLAYBACK_SPEED_DELTA = 0.30


def matching_failure_error(
    message: str,
    *,
    lhs_id: int,
    rhs_id: int,
    context_label: str | None,
    logger: logging.Logger,
) -> RuntimeError:
    """Build and log a self-contained user-facing matching failure."""
    pair_label = f"base file #{lhs_id} ↔ source file #{rhs_id}"
    failure_context = (
        f"{context_label}: {pair_label}"
        if context_label is not None
        else pair_label
    )
    error = RuntimeError(f"Content matching failed for {failure_context}. {message}")
    logger.error("%s", error)
    return error


def validate_mapping(
    matching: SegmentsMappingResult,
    *,
    consumer: str,
    lhs_id: int,
    rhs_id: int,
    max_temporary_frame_offset: float,
    logger: logging.Logger,
    context_label: str | None = None,
    allow_regional: bool = False,
) -> PlacementPlan | None:
    """Return placements for a regional executor, None for one global line.

    *consumer* names the track type being aligned (``"audio"`` or
    ``"subtitle"``) in the error.  A temporary frame offset that returns at
    the next matched anchor is accepted up to *max_temporary_frame_offset*
    frames. An internal edit requires an explicit regional executor and
    separate evidence for every splice, regardless of that tolerance.
    """
    lhs_label, rhs_label = f"#{lhs_id}", f"#{rhs_id}"

    def failure(reason: str) -> RuntimeError:
        return matching_failure_error(
            f"Cannot align {consumer}: {reason}.",
            lhs_id=lhs_id, rhs_id=rhs_id, logger=logger, context_label=context_label,
        )

    regional = matching.regional
    if not matching.mapping:
        raise failure("no shared video timeline mapping was found")
    for before, after in zip(matching.mapping, matching.mapping[1:]):
        if after[0] <= before[0] or after[1] <= before[1]:
            raise failure(f"unsupported picture order between {before} and {after} ms")
    if regional and regional.correspondence_uncertainty:
        raise failure(regional.correspondence_uncertainty)

    def check_ratio(ratio: float | None) -> None:
        if ratio is not None and abs(ratio - 1.0) > MAX_PLAYBACK_SPEED_DELTA:
            raise failure(
                f"the matched video content of {rhs_label} plays at {ratio:.3f}x the speed "
                f"of {lhs_label}, beyond the plausible ±{MAX_PLAYBACK_SPEED_DELTA:.0%}. "
                "The videos were most likely matched incorrectly"
            )

    timing = matching.timing_discontinuities or (regional.pts_defects if regional else ())
    if regional and regional.gaps:
        # A span crossing a cut measures the insertion as playback drift.
        check_ratio(regional.clock.tempo)
        if allow_regional and regional.local_edits and not timing:
            try:
                return plan_regions(regional, matching.content_discontinuities)
            except ValueError as error:
                raise failure(str(error)) from error
        gap = _unsupported_gap(regional, matching.content_discontinuities)
        if gap is not None:
            location = debug_routines.gap_location(gap, lhs_id, rhs_id)
            if gap.kind != "unresolved" or regional.local_edits:
                raise failure(
                    f"local frame-sequence difference {location}. "
                    "An internal edit or an uncertain cut cannot be executed"
                )
            if not timing:
                raise failure(f"unresolved gap {location} ({matching.unresolved_reason or 'uncertain boundary'})")
    else:
        check_ratio(playback_speed_ratio(matching.mapping))

    unresolved, temporary = _classify_offsets(matching, max_temporary_frame_offset)
    if unresolved:
        _refuse_content_discontinuities(
            matching,
            unresolved,
            max_temporary_frame_offset,
            lhs_id=lhs_id,
            rhs_id=rhs_id,
            logger=logger,
            context_label=context_label,
        )

    if timing:
        debug_routines.log_timing_discontinuities(
            logger,
            timing,
            consumer=consumer,
            lhs_id=lhs_id,
            rhs_id=rhs_id,
            debug_path=matching.timing_discontinuity_debug_path,
        )
        raise matching_failure_error(
            f"Unsupported {consumer} timeline discontinuity: the matched PTS mapping "
            "has a PTS step despite continuous decoded video",
            lhs_id=lhs_id,
            rhs_id=rhs_id,
            context_label=context_label,
            logger=logger,
        )

    if matching.relation is MappingRelation.UNRESOLVED:
        raise failure(
            "the matched video content does not support one time offset with a constant "
            f"playback speed ({matching.unresolved_reason or 'insufficient evidence'}). "
            "Internal content edits and variable playback speed are not supported"
        )

    if regional and regional.clock.tempo is None:
        raise failure(regional.clock.uncertainty or "no supported constant playback rate")
    if regional and regional.gaps:
        # A tolerated excursion still runs through the global executor.
        check_ratio(playback_speed_ratio(matching.mapping))
    for step, temporary_offset, outer_offset in temporary:
        logger.warning(
            "Accepting temporary %d-frame alignment offset between "
            "%s frame %d at %s and %s frame %d at %s; the next "
            "matched frames return to the same outer offset of %+d frame(s).",
            temporary_offset,
            lhs_label,
            int(matching.lhs_all_frames[step.lhs_to]["frame_id"]),
            format_timestamp(step.lhs_to),
            rhs_label,
            int(matching.rhs_all_frames[step.rhs_to]["frame_id"]),
            format_timestamp(step.rhs_to),
            outer_offset,
        )
    return None


def playback_speed_ratio(mapping: list[tuple[int, int]]) -> float | None:
    """Source-over-base duration of the matched span, or ``None`` if undefined.

    This is the speed change the audio would have to be scaled by, measured
    from matched timestamps rather than declared frame rates.
    """
    if len(mapping) < 2:
        return None
    lhs_timestamps, rhs_timestamps = zip(*mapping)
    lhs_span = max(lhs_timestamps) - min(lhs_timestamps)
    if lhs_span <= 0:
        return None
    return (max(rhs_timestamps) - min(rhs_timestamps)) / lhs_span


def _unsupported_gap(regional: RegionalMapping, steps: tuple[Discontinuity, ...]) -> Gap | None:
    """Only exact step brackets may proceed to the temporary-offset check."""
    for gap in regional.gaps:
        if gap.kind != "unresolved":
            return gap
    if regional.local_edits:
        return regional.gaps[0]

    brackets = {
        ((step.lhs_from, step.rhs_from), (step.lhs_to, step.rhs_to))
        for step in steps
    }
    for i, gap in enumerate(regional.gaps):
        if i + 1 >= len(regional.regions):
            return gap
        before = regional.regions[i].observations[-1]
        after = regional.regions[i + 1].observations[0]
        if (before, after) not in brackets:
            return gap
    return None


def _classify_offsets(
    matching: SegmentsMappingResult,
    max_temporary_frame_offset: float,
) -> tuple[list[Discontinuity], list[tuple[Discontinuity, int, int]]]:
    """Keep accepted steps for logging only after all checks succeed."""
    remaining: list[Discontinuity] = []
    temporary = []
    for group in matching_analysis.group_content_discontinuities(list(matching.content_discontinuities)):
        excursion = matching_analysis.temporary_frame_offset_excursion(
            group, matching.lhs_all_frames, matching.rhs_all_frames, rhs_fps=matching.rhs_fps,
        )
        if excursion and DEFAULT_MAX_TEMPORARY_FRAME_OFFSET < excursion[0] <= max_temporary_frame_offset:
            temporary.append((group[0], *excursion))
        else:
            remaining.extend(group)
    return remaining, temporary


def _refuse_content_discontinuities(
    matching: SegmentsMappingResult,
    discontinuities: list[Discontinuity],
    max_temporary_frame_offset: float,
    *,
    lhs_id: int,
    rhs_id: int,
    logger: logging.Logger,
    context_label: str | None,
) -> None:
    """Dump and log the unresolved regions, then raise the user-facing error."""
    lhs_label = f"base file #{lhs_id}"
    rhs_label = f"source file #{rhs_id}"
    groups = matching_analysis.group_content_discontinuities(discontinuities)
    suggested_temporary_offsets: list[int] = []
    for group in groups:
        excursion = matching_analysis.temporary_frame_offset_excursion(
            group, matching.lhs_all_frames, matching.rhs_all_frames, rhs_fps=matching.rhs_fps,
        )
        if excursion is not None and excursion[0] > max_temporary_frame_offset:
            suggested_temporary_offsets.append(excursion[0])
    debug_path = (
        matching.dump_content_discontinuities(discontinuities)
        if matching.dump_content_discontinuities is not None
        else None
    )
    error = debug_routines.unresolved_content_discontinuities_error(
        logger,
        groups,
        matching.lhs_all_frames,
        matching.rhs_all_frames,
        lhs_label=lhs_label,
        rhs_label=rhs_label,
        rhs_fps=matching.rhs_fps,
        compensation_tolerance_frames=matching_analysis.MAX_GLOBAL_LINEAR_STEP_ERROR_FRAMES,
        suggested_temporary_offsets=suggested_temporary_offsets,
        debug_path=debug_path,
    )
    raise matching_failure_error(
        error,
        lhs_id=lhs_id,
        rhs_id=rhs_id,
        context_label=context_label,
        logger=logger,
    )
