"""Render independently trimmed audio regions onto one absolute sample grid."""

import os
from fractions import Fraction
from typing import TYPE_CHECKING, NamedTuple

from ..utils import process_utils, video_utils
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


def _rate_filter(tempo: Fraction, rate: int, total_samples: int) -> str:
    """One rational rate pair for every region, independent of clip length."""
    for bound in (192000, 1920000, 19200000, 192000000):
        ratio = tempo.limit_denominator(bound)
        if abs(total_samples / ratio - total_samples / tempo) <= 1:
            break
    else:
        raise RuntimeError("Cannot represent the regional tempo within one sample across the track.")
    multiplier = max(1, round(rate / ratio.denominator))
    return (f"asetrate={ratio.numerator * multiplier},"
            f"aresample={ratio.denominator * multiplier},asetrate={rate}")


def render_regions(
    request: "AudioPatchRequest", timeline: TrackTimeline, params: tuple[int, int, str],
    layout: str | None,
) -> tuple[list[str], int, int]:
    """Prepare lossless pieces. Verify every start and stop before the one AAC encode."""
    channels, rate, fmt = params
    parts = _pieces(request, timeline, rate)
    # Decode each input and strip its priming once. Each window then seeks in
    # the verified, zero-based FLAC at whole seconds and cuts at exact samples
    # before resampling.
    prepared: dict[AudioStreamRef, tuple[str, int, int]] = {}
    for name, stream, clock in (("source", request.source_audio, request.source_timeline),
                                ("base", request.base_audio, request.base_timeline)):
        ends = [p.last_ms for p in parts if stream is not None and p.stream == stream]
        if stream is None or clock is None or not ends:
            continue
        decoded = os.path.join(request.working_dir, f"{name}.flac")
        timeline.decode_audio_stream_to_flac(
            stream, decoded, trim_end_ms=max(ends), normalize_to=params, logger=timeline.logger,
        )
        info = video_utils.get_video_full_info(decoded, logger=timeline.logger)["streams"][0]
        prepared[stream] = decoded, clock.audio_content_start_ms, int(info["duration_ts"])
    paths = []
    cursor = parts[0].start
    for i, part in enumerate(parts):
        if timeline.media_analysis:
            timeline.media_analysis.interruption.check_for_stop()
        path = os.path.join(request.working_dir, f"region_{i}.flac")
        count = part.stop - part.start
        filters = []
        if part.stream is not None:
            decoded, anchor, samples = prepared[part.stream]
            first = round((part.first_ms - anchor) * rate / 1000)
            last = round((part.last_ms - anchor) * rate / 1000)
            if part.stream == request.base_audio:
                # The base track may start after its video or stop before it.
                # Keep its position and leave the uncovered part silent.
                if first < 0:
                    filters.append(f"adelay={-first}S:all=1")
                first, last = max(0, first), min(last, samples)
            elif last == samples + 1:
                # Rate conversion may round the final sample away. Pad it below.
                last = samples
            if not 0 <= first < last <= samples:
                raise RuntimeError(f"Invalid prepared sample window [{first}, {last}).")
            seek = max(0, first // rate - 1)
            inputs = ["-ss", str(seek), "-i", decoded]
            filters.insert(0, f"atrim=start_sample={first - seek * rate}:end_sample={last - seek * rate},"
                              "asetpts=PTS-STARTPTS")
            if part.tempo != 1:
                filters.append(_rate_filter(part.tempo, rate, samples))
            if part.stream != request.base_audio and abs((last - first) / part.tempo - count) > rate * 0.003 + 2:
                raise RuntimeError(f"Audio tempo disagrees with splice at sample {part.stop}.")
        else:
            channel_layout = layout if layout and layout != "unknown" else f"{channels}c"
            inputs = ["-f", "lavfi", "-i", f"anullsrc=r={rate}:cl={channel_layout}"]
        # Flush resampler delay and restrict any rounding correction to this
        # piece. Never pull samples from the other side of a splice.
        padding = count if part.stream == request.base_audio else round(rate * 0.003) + 1
        filters += [f"apad=pad_len={padding}", f"atrim=end_sample={count}", "asetpts=N/SR/TB"]
        process_utils.raise_on_error(process_utils.start_process(
            "ffmpeg", ["-y", "-xerror", *inputs, "-af", ",".join(filters), "-sample_fmt", fmt, "-c:a", "flac", path],
            logger=timeline.logger,
        ))
        info = video_utils.get_video_full_info(path, logger=timeline.logger)["streams"][0]
        if (info.get("time_base") != f"1/{rate}" or info.get("duration_ts") != count
                or info.get("channels") != channels or info.get("sample_fmt") != fmt
                or cursor != part.start):
            raise RuntimeError(f"Invalid rendered audio at samples [{part.start}, {part.stop}).")
        paths.append(path)
        cursor += count
    return paths, parts[0].start, cursor
