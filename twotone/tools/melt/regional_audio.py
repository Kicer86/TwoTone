"""Render independently trimmed audio regions onto one absolute sample grid."""

from fractions import Fraction
from typing import TYPE_CHECKING, NamedTuple

from .melt_common import AudioStreamRef
from .track_timeline import TrackTimeline

if TYPE_CHECKING:
    from .audio_patcher import AudioPatchRequest


# The FLAC encoder rejects shorter files.
_MIN_FLAC_SAMPLES = 16


class _Piece(NamedTuple):
    start: int
    stop: int
    stream: AudioStreamRef | None
    first_ms: Fraction
    last_ms: Fraction
    tempo: Fraction


def _pieces(request: "AudioPatchRequest", timeline: TrackTimeline, rate: int) -> list[_Piece]:
    """Clip to playable samples, then take the complement on the base clock."""
    plan = request.placement
    assert plan is not None
    source = request.source_audio
    clock = request.source_timeline
    coverage = timeline.audio_coverage(source.path, source.ffprobe_stream_index)
    origin = Fraction(clock.rebased_audio_to_video_ms(0))
    limit = origin + Fraction(coverage.sample_count * 1000, coverage.sample_rate)
    begin = round(Fraction(request.output_interval.start_ms * rate, 1000))
    end = round(Fraction(request.output_interval.end_ms * rate, 1000))

    def gap(start: int, stop: int) -> _Piece:
        silence = _Piece(start, stop, None, Fraction(0), Fraction(0), Fraction(1))
        if not request.fill_gaps_from_base:
            return silence
        base = request.base_audio
        if base is None or request.base_timeline is None:
            raise RuntimeError("Cannot fill audio gaps without a selected base audio stream.")
        shift = request.base_timeline.mapping_to_video_ms
        first = Fraction(start * 1000, rate) + shift
        last = Fraction(stop * 1000, rate) + shift
        available = timeline.audio_coverage(base.path, base.ffprobe_stream_index)
        head = Fraction(request.base_timeline.audio_content_start_ms)
        tail = head + Fraction(available.sample_count * 1000, available.sample_rate)
        if first < head - 1 or last > tail + 1:
            timeline.logger.info(
                "Base audio does not cover the whole gap at samples [%d, %d). The rest stays silent.", start, stop,
            )
        if min(last, tail) - max(first, head) < 1:
            return silence
        return _Piece(start, stop, base, first, last, Fraction(1))

    parts: list[_Piece] = []
    cursor = begin
    rounding = round(rate / 1000)
    for region in plan.regions:
        first = max(origin, region.source_start)
        last = min(limit, region.source_end)
        if last <= first:
            continue
        start = round(plan.to_base(region, first) * rate / 1000)
        final = region.base_end if last == region.source_end else plan.to_base(region, last)
        stop = round(final * rate / 1000)
        if stop - start < _MIN_FLAC_SAMPLES:
            # Audio that only touches the edge of a region is inaudible.
            continue
        if not parts and abs(cursor - start) <= rounding:
            # The output starts at a rounded time, the first picture does not.
            cursor = start
        if start < cursor or stop <= start or stop > end + rounding:
            raise RuntimeError(f"Invalid regional audio placement at samples [{start}, {stop}).")
        if start > cursor and (parts or request.fill_gaps_from_base):
            parts.append(gap(cursor, start))
        parts.append(_Piece(start, stop, source, first + clock.mapping_to_video_ms,
                            last + clock.mapping_to_video_ms, plan.tempo))
        cursor = stop
    if not parts:
        raise RuntimeError("Source audio has no playable samples in shared regions.")
    if request.fill_gaps_from_base and end - cursor > rounding:
        parts.append(gap(cursor, end))
    return parts
