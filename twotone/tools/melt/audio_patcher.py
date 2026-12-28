"""Audio execution for melt timeline mappings.

Strategy selection and mapping recovery live in ``audio_strategy``.  This
module only executes an already selected request.
"""

import enum
import logging
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, NamedTuple

from ..utils import process_utils, video_utils
from .melt_common import AudioStreamRef
from .regional_audio import render_regions
from .regional_placement import PlacementPlan
from .track_timeline import TrackTimeline


class SegmentRange(NamedTuple):
    lhs_start: int
    lhs_end: int
    rhs_start: int
    rhs_end: int


def segment_range(pairs: Sequence[tuple[int, int]]) -> SegmentRange:
    """Return the bounding lhs/rhs range from a list of matched pairs."""
    left, right = zip(*pairs)
    return SegmentRange(min(left), max(left), min(right), max(right))


class AudioStrategy(enum.Enum):
    """How a mismatched source audio track is fitted to the base video."""

    UNSCALED = "unscaled_normalized"
    GLOBAL_TIME_SCALE = "global_time_scale"
    REGIONAL = "regional"


# Raw and scaled FLAC part labels per strategy.
_STRATEGY_PART_LABELS = {
    AudioStrategy.GLOBAL_TIME_SCALE: ("source_trimmed", "source_scaled"),
    AudioStrategy.UNSCALED: ("source_unscaled", "source_unscaled_normalized"),
}
# Result transformation names per strategy.
_STRATEGY_TRANSFORMATIONS = {
    AudioStrategy.UNSCALED: "unscaled-normalization",
    AudioStrategy.GLOBAL_TIME_SCALE: "global-time-scale",
}


@dataclass(frozen=True)
class TimelineInterval:
    """A closed-open interval on a named millisecond timeline."""

    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        if self.end_ms < self.start_ms:
            raise ValueError("Timeline interval end precedes its start.")

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass(frozen=True)
class VideoToAudioTimeline:
    """Translate PairMatcher video timestamps to one selected audio stream."""

    mapping_to_video_ms: int
    audio_content_start_ms: int
    audio_content_end_ms: int | None = None

    def video_to_stream_ms(self, timestamp_ms: int) -> int:
        return timestamp_ms + self.mapping_to_video_ms

    def video_to_rebased_audio_ms(self, timestamp_ms: int) -> int:
        return self.video_to_stream_ms(timestamp_ms) - self.audio_content_start_ms

    def rebased_audio_to_video_ms(self, timestamp_ms: int) -> int:
        return timestamp_ms - self.mapping_to_video_ms + self.audio_content_start_ms


@dataclass(frozen=True)
class AudioPatchRequest:
    """All immutable inputs shared by melt audio patch strategies."""

    working_dir: str
    output_path: str
    source_audio: AudioStreamRef
    base_audio: AudioStreamRef | None
    mapping: tuple[tuple[int, int], ...]
    target_interval: TimelineInterval
    output_interval: TimelineInterval
    source_timeline: VideoToAudioTimeline
    base_timeline: VideoToAudioTimeline | None
    fill_gaps_from_base: bool
    strategy: AudioStrategy
    output_mapping_to_video_ms: int = 0
    # Base-minus-source placement shift for UNSCALED.
    unscaled_shift_ms: int = 0
    placement: PlacementPlan | None = None


@dataclass(frozen=True)
class AudioPatchResult:
    """A validated patched audio track and its output-timeline placement."""

    stream: AudioStreamRef
    timeline_start_ms: int
    duration_ms: int
    transformation: str


@dataclass(frozen=True)
class _AudioMappingSegment:
    target: TimelineInterval
    source: TimelineInterval


@dataclass(frozen=True)
class AudioSourceWindow:
    """A requested source window and the physical samples available in it."""

    requested: TimelineInterval
    available: TimelineInterval

    def __post_init__(self) -> None:
        if self.available.start_ms < self.requested.start_ms \
                or self.available.end_ms > self.requested.end_ms:
            raise ValueError("Available audio must be contained in its requested window.")

    @property
    def missing_prefix_ms(self) -> int:
        return self.available.start_ms - self.requested.start_ms

    @property
    def missing_suffix_ms(self) -> int:
        return self.requested.end_ms - self.available.end_ms


@dataclass(frozen=True)
class _AudioPart:
    path: str
    duration_ms: int
    source_window: AudioSourceWindow | None = None


class AudioPatcher:
    """Decode, transform, concatenate, encode, and validate audio requests."""

    _SIGNIFICANT_START_CORRECTION_MS = 50
    _PREFERRED_RATIONAL_SCALE_RATE = 192000
    _MAX_RATIONAL_SCALE_RATE = 2147483647
    _AAC_STANDARD_LAYOUTS = frozenset({
        "mono", "stereo", "3.0", "4.0", "5.0", "5.1", "6.1", "7.1",
    })

    _AAC_SAMPLE_RATES = (
        96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
    )

    def __init__(
        self,
        logger: logging.Logger,
        timeline: TrackTimeline,
    ) -> None:
        self.logger = logger
        self.timeline = timeline
        self.workspace = timeline.workspace
        self._normalized_audio_cache: dict[
            tuple[str, int, int | None], str
        ] = {}

    def reset_cache(self) -> None:
        self._normalized_audio_cache.clear()

    def execute(self, request: AudioPatchRequest) -> AudioPatchResult:
        """Execute one fully specified audio patch request."""
        strategy = request.strategy
        working_dir = os.path.join(request.working_dir, "audio_extraction")
        os.makedirs(working_dir, exist_ok=True)

        source_params = self._get_audio_params(request.source_audio)
        normalized_params = (
            source_params[0],
            source_params[1],
            self._flac_safe_fmt(source_params[2]),
        )
        if strategy == AudioStrategy.REGIONAL:
            return self._execute_regional(request, normalized_params)
        segments = self._build_strategy_audio_segments(request)
        covered_target_interval = TimelineInterval(
            segments[0].target.start_ms,
            segments[-1].target.end_ms,
        )

        self.logger.info(
            "Audio patch for %s (%s): base=[%d…%d] ms, source=[%d…%d] ms, segments=%d",
            self.timeline.audio_source_description(request.source_audio),
            strategy.value,
            request.target_interval.start_ms,
            request.target_interval.end_ms,
            segments[0].source.start_ms,
            segments[-1].source.end_ms,
            len(segments),
        )

        source_parts: list[_AudioPart] = []
        for segment in segments:
            raw_label, scaled_label = _STRATEGY_PART_LABELS[strategy]
            raw_part = self._decode_audio_window(
                request.source_audio,
                request.source_timeline,
                segment.source,
                os.path.join(working_dir, f"{raw_label}.flac"),
                normalized_params,
                label=f"{raw_label} audio",
            )
            source_per_base = segment.source.duration_ms / segment.target.duration_ms
            source_parts.append(self._scale_audio_part(
                raw_part,
                source_per_base,
                os.path.join(working_dir, f"{scaled_label}.flac"),
                source_params[1],
                strategy,
                label=f"{scaled_label} audio",
                progress_source=self.timeline.audio_source_description(request.source_audio),
            ))

        physical_source_interval = self._source_patch_target_interval(
            segments,
            source_parts,
        )
        source_timeline_start_ms = physical_source_interval.start_ms
        start_correction_ms = source_timeline_start_ms - covered_target_interval.start_ms
        if request.fill_gaps_from_base and start_correction_ms > self._SIGNIFICANT_START_CORRECTION_MS:
            raise RuntimeError(
                f"Audio start correction of {start_correction_ms} ms detected "
                "in fill-audio-gaps mode. The source container's audio starts "
                "later than its video, which cannot be compensated when head/tail "
                "are filled from the base file. Use default (silence) mode instead."
            )

        head_part, tail_part = self._prepare_audio_gap_parts(
            request,
            physical_source_interval,
            normalized_params,
            working_dir,
        )
        timeline_start_ms = request.output_mapping_to_video_ms + source_timeline_start_ms
        if head_part is not None:
            assert request.base_timeline is not None
            head_start_on_base = max(0, request.base_timeline.video_to_rebased_audio_ms(0))
            timeline_start_ms = (
                request.output_mapping_to_video_ms
                + request.base_timeline.rebased_audio_to_video_ms(head_start_on_base)
            )

        ordered_parts = (
            ([head_part] if head_part is not None else [])
            + source_parts
            + ([tail_part] if tail_part is not None else [])
        )
        self._concat_and_encode(
            [part.path for part in ordered_parts],
            os.path.join(working_dir, "concat.txt"),
            request.output_path,
            channel_layout=self._get_audio_channel_layout(request.source_audio),
            progress_description=(
                "Encoding aligned audio from "
                f"{self.timeline.audio_source_description(request.source_audio)}: FLAC -> AAC"
            ),
            logger=self.logger,
        )

        expected_duration_ms = sum(part.duration_ms for part in ordered_parts)
        actual_duration_ms = self.timeline.decoded_audio_duration_ms(request.output_path, 0)
        self._validate_audio_duration(
            actual_duration_ms,
            expected_duration_ms,
            "final patched audio",
            sample_rate=source_params[1],
            segment_count=len(source_parts),
            encoded=True,
        )
        expected_end_ms = (
            request.output_mapping_to_video_ms + request.output_interval.end_ms
            if head_part is not None or tail_part is not None
            else request.output_mapping_to_video_ms + physical_source_interval.end_ms
        )
        self._validate_audio_placement(
            timeline_start_ms,
            actual_duration_ms,
            expected_end_ms,
            source_params[1],
            len(source_parts),
        )

        return AudioPatchResult(
            stream=AudioStreamRef(request.output_path, 0, 0, request.source_audio.language),
            timeline_start_ms=timeline_start_ms,
            duration_ms=actual_duration_ms,
            transformation=_STRATEGY_TRANSFORMATIONS[strategy],
        )

    def _execute_regional(self, request: AudioPatchRequest, params: tuple[int, int, str]) -> AudioPatchResult:
        layout = self._get_audio_channel_layout(request.source_audio)
        # Cut on the grid of the encoded track. AAC has no rate above 96 kHz.
        params = (params[0], self._aac_sample_rate(params[1]), params[2])
        paths, first, stop = render_regions(request, self.timeline, params, layout)
        # Decode each FLAC with its own STREAMINFO. The concat demuxer can
        # silently drop blocks when a short first clip has a smaller block size.
        args = ["-y", "-xerror", "-filter_complex_threads", "1"]
        for path in paths:
            args.extend(["-threads", "1", "-i", path])
        inputs = "".join(f"[{i}:a]" for i in range(len(paths)))
        filters = [f"{inputs}concat=n={len(paths)}:v=0:a=1", "asetpts=N/SR/TB", *self._layout_filters(layout)]
        process_utils.raise_on_error(process_utils.start_process(
            "ffmpeg", [*args, "-filter_complex", ",".join(filters), "-c:a", "aac", request.output_path],
            logger=self.logger,
        ))
        rate = params[1]
        coverage = self.timeline.audio_coverage(request.output_path, 0)
        # A final AAC-LC packet can have unsignalled trailing padding.
        if (coverage.progression_error or coverage.sample_rate != rate or
                not 0 <= coverage.sample_count - (stop - first) < 1024):
            raise RuntimeError(f"Invalid regional AAC coverage for samples [{first}, {stop}): {coverage}")
        return AudioPatchResult(
            AudioStreamRef(request.output_path, 0, 0, request.source_audio.language),
            request.output_mapping_to_video_ms + round(Fraction(first * 1000, rate)),
            round(Fraction((stop - first) * 1000, rate)), AudioStrategy.REGIONAL.value,
        )

    def _build_strategy_audio_segments(
        self,
        request: AudioPatchRequest,
    ) -> list[_AudioMappingSegment]:
        strategy = request.strategy
        if strategy == AudioStrategy.UNSCALED:
            source_start_ms = (
                -request.unscaled_shift_ms
                + request.output_mapping_to_video_ms
                - request.source_timeline.mapping_to_video_ms
            )
            return [_AudioMappingSegment(
                request.output_interval,
                TimelineInterval(
                    source_start_ms,
                    source_start_ms + request.output_interval.duration_ms,
                ),
            )]
        source_range = segment_range(request.mapping)
        return [_AudioMappingSegment(
            request.target_interval,
            TimelineInterval(source_range.rhs_start, source_range.rhs_end),
        )]

    def _decode_audio_window(
        self,
        stream: AudioStreamRef,
        timeline: VideoToAudioTimeline,
        video_interval: TimelineInterval,
        output_path: str,
        normalize_to: tuple[int, int, str],
        *,
        label: str,
    ) -> _AudioPart:
        stream_start_ms = timeline.video_to_stream_ms(video_interval.start_ms)
        stream_end_ms = timeline.video_to_stream_ms(video_interval.end_ms)
        requested_window = TimelineInterval(stream_start_ms, stream_end_ms)
        available_start_ms = max(requested_window.start_ms, timeline.audio_content_start_ms)
        available_end_ms = requested_window.end_ms
        if timeline.audio_content_end_ms is not None:
            available_end_ms = min(available_end_ms, timeline.audio_content_end_ms)
        available_window = TimelineInterval(
            available_start_ms,
            max(available_start_ms, available_end_ms),
        )
        planned_source_window = AudioSourceWindow(requested_window, available_window)
        if planned_source_window.available.duration_ms <= 0:
            raise RuntimeError(f"{label} lies outside the selected audio stream.")

        self.timeline.decode_audio_stream_to_flac(
            stream,
            output_path,
            trim_start_ms=planned_source_window.available.start_ms,
            trim_end_ms=planned_source_window.available.end_ms,
            normalize_to=normalize_to,
            logger=self.logger,
        )
        actual_duration_ms = video_utils.get_video_duration(output_path, logger=self.logger)
        if actual_duration_ms is None:
            raise RuntimeError(f"Could not determine duration for {label}.")
        if actual_duration_ms > planned_source_window.available.duration_ms:
            raise RuntimeError(
                f"Decoded {label} exceeds its requested source window: got "
                f"{actual_duration_ms} ms, expected at most "
                f"{planned_source_window.available.duration_ms} ms."
            )
        if actual_duration_ms == planned_source_window.available.duration_ms:
            self._validate_audio_duration(
                actual_duration_ms,
                planned_source_window.available.duration_ms,
                label,
                sample_rate=normalize_to[1],
            )

        actual_available_window = TimelineInterval(
            planned_source_window.available.start_ms,
            planned_source_window.available.start_ms + actual_duration_ms,
        )
        source_window = AudioSourceWindow(requested_window, actual_available_window)
        return _AudioPart(output_path, actual_duration_ms, source_window)

    def _scale_audio_part(
        self,
        source_part: _AudioPart,
        source_per_base: float,
        output_path: str,
        sample_rate: int,
        strategy: AudioStrategy,
        *,
        label: str,
        progress_source: str | None = None,
    ) -> _AudioPart:
        if source_per_base > 0:
            target_duration_ms = round(source_part.duration_ms / source_per_base)
            no_filter_tolerance_ms = self._audio_duration_tolerance_ms(sample_rate)
            duration_deviation_ms = abs(source_part.duration_ms - target_duration_ms)
            needs_time_scale = (
                strategy != AudioStrategy.UNSCALED
                and duration_deviation_ms > no_filter_tolerance_ms
            )
        else:
            raise RuntimeError("Audio mapping has no positive source duration.")

        if needs_time_scale:
            filter_arg = self._global_time_scale_filter(
                source_part.duration_ms,
                target_duration_ms,
                sample_rate,
            )
            process_utils.raise_on_error(
                process_utils.start_process("ffmpeg", [
                    "-y", "-i", source_part.path,
                    "-filter:a", filter_arg,
                    "-sample_fmt", "s32", "-c:a", "flac",
                    output_path,
                ], show_progress=True,
                    progress_description=(
                        f"Time-scaling {progress_source}: FLAC -> FLAC"
                        if progress_source is not None
                        else "Time-scaling audio"
                    ),
                    logger=self.logger)
            )
            actual_duration_ms = video_utils.get_video_duration(output_path, logger=self.logger)
            if actual_duration_ms is not None:
                self._validate_audio_duration(
                    actual_duration_ms,
                    target_duration_ms,
                    label,
                    sample_rate=sample_rate,
                )
                scaled_part = _AudioPart(output_path, actual_duration_ms, source_part.source_window)
            else:
                raise RuntimeError(f"Could not determine duration for {label}.")
        else:
            scaled_part = source_part
        return scaled_part

    @classmethod
    def _global_time_scale_filter(
        cls,
        source_duration_ms: int,
        target_duration_ms: int,
        sample_rate: int,
    ) -> str:
        if source_duration_ms > 0 and target_duration_ms > 0:
            requested_ratio = Fraction(source_duration_ms, target_duration_ms)
        else:
            raise ValueError("Global audio scaling requires positive source and target durations.")

        if 0 < sample_rate <= cls._MAX_RATIONAL_SCALE_RATE:
            source_samples = round(Fraction(source_duration_ms * sample_rate, 1000))
            target_samples = round(Fraction(target_duration_ms * sample_rate, 1000))
            duration_tolerance_ms = cls._audio_duration_tolerance_ms(sample_rate)
        else:
            raise ValueError(
                "Global rational audio scaling supports sample rates from 1 to "
                f"{cls._MAX_RATIONAL_SCALE_RATE} Hz."
            )

        selected_rates: tuple[int, int] | None = None
        direct_virtual_sample_rate = round(Fraction(
            source_duration_ms * sample_rate,
            target_duration_ms,
        ))
        if 0 < direct_virtual_sample_rate <= cls._MAX_RATIONAL_SCALE_RATE:
            direct_scaled_samples = round(Fraction(
                source_samples * sample_rate,
                direct_virtual_sample_rate,
            ))
            direct_sample_error = abs(direct_scaled_samples - target_samples)
            if direct_sample_error * 1000 <= duration_tolerance_ms * sample_rate:
                selected_rates = (direct_virtual_sample_rate, sample_rate)

        rate_limit = max(sample_rate, cls._PREFERRED_RATIONAL_SCALE_RATE)
        while rate_limit <= cls._MAX_RATIONAL_SCALE_RATE and selected_rates is None:
            ratio = requested_ratio.limit_denominator(rate_limit)
            largest_ratio_component = max(ratio.numerator, ratio.denominator)
            maximum_multiplier = cls._MAX_RATIONAL_SCALE_RATE // largest_ratio_component
            if maximum_multiplier > 0:
                preferred_multiplier = max(1, round(sample_rate / ratio.denominator))
                rate_multiplier = min(preferred_multiplier, maximum_multiplier)
                virtual_sample_rate = ratio.numerator * rate_multiplier
                resample_rate = ratio.denominator * rate_multiplier
                if (
                    0 < virtual_sample_rate <= cls._MAX_RATIONAL_SCALE_RATE
                    and 0 < resample_rate <= cls._MAX_RATIONAL_SCALE_RATE
                ):
                    scaled_samples = round(Fraction(
                        source_samples * resample_rate,
                        virtual_sample_rate,
                    ))
                    sample_error = abs(scaled_samples - target_samples)
                    if sample_error * 1000 <= duration_tolerance_ms * sample_rate:
                        selected_rates = (virtual_sample_rate, resample_rate)

            if selected_rates is None and rate_limit < cls._MAX_RATIONAL_SCALE_RATE:
                rate_limit = min(cls._MAX_RATIONAL_SCALE_RATE, rate_limit * 2)
            else:
                break

        if selected_rates is not None:
            virtual_sample_rate, resample_rate = selected_rates
            filters = [
                f"asetrate={virtual_sample_rate}",
                f"aresample={resample_rate}",
            ]
            if resample_rate != sample_rate:
                filters.append(f"asetrate={sample_rate}")
            return ",".join(filters)

        raise RuntimeError(
            "Cannot represent global audio scaling from "
            f"{source_duration_ms} ms to {target_duration_ms} ms within the "
            f"{duration_tolerance_ms} ms duration budget using FFmpeg rates up to "
            f"{cls._MAX_RATIONAL_SCALE_RATE} Hz."
        )

    def _source_patch_start_ms(
        self,
        first_segment: _AudioMappingSegment,
        first_part: _AudioPart,
    ) -> int:
        if first_part.source_window is None:
            raise RuntimeError("Decoded audio part is missing its source window.")
        source_per_base = first_segment.source.duration_ms / first_segment.target.duration_ms
        return first_segment.target.start_ms + round(
            first_part.source_window.missing_prefix_ms / source_per_base
        )

    def _source_patch_target_interval(
        self,
        segments: Sequence[_AudioMappingSegment],
        source_parts: Sequence[_AudioPart],
    ) -> TimelineInterval:
        if not segments or len(segments) != len(source_parts):
            raise RuntimeError("Audio patch has no one-to-one segment and part layout.")
        first_part = source_parts[0]
        last_part = source_parts[-1]
        if first_part.source_window is None or last_part.source_window is None:
            raise RuntimeError("Decoded audio part is missing its source window.")

        start_ms = self._source_patch_start_ms(segments[0], first_part)
        last_segment = segments[-1]
        source_per_base = last_segment.source.duration_ms / last_segment.target.duration_ms
        end_ms = last_segment.target.end_ms - round(
            last_part.source_window.missing_suffix_ms / source_per_base
        )
        return TimelineInterval(start_ms, max(start_ms, end_ms))

    def _prepare_audio_gap_parts(
        self,
        request: AudioPatchRequest,
        physical_source_interval: TimelineInterval,
        normalize_to: tuple[int, int, str],
        working_dir: str,
    ) -> tuple[_AudioPart | None, _AudioPart | None]:
        if not request.fill_gaps_from_base:
            return None, None
        if request.base_audio is None or request.base_timeline is None:
            raise RuntimeError("Cannot fill audio gaps without an explicitly selected base audio stream.")

        head_part = None
        tail_part = None
        if physical_source_interval.start_ms > request.output_interval.start_ms:
            head_part = self._decode_audio_window(
                request.base_audio,
                request.base_timeline,
                TimelineInterval(request.output_interval.start_ms, physical_source_interval.start_ms),
                os.path.join(working_dir, "head.flac"),
                normalize_to,
                label="base-audio head",
            )
        if physical_source_interval.end_ms < request.output_interval.end_ms:
            tail_part = self._decode_audio_window(
                request.base_audio,
                request.base_timeline,
                TimelineInterval(physical_source_interval.end_ms, request.output_interval.end_ms),
                os.path.join(working_dir, "tail.flac"),
                normalize_to,
                label="base-audio tail",
            )
        return head_part, tail_part

    def _required_audio_stream_info(self, audio_stream: AudioStreamRef) -> dict[str, Any]:
        stream = self.timeline.audio_stream_info(audio_stream)
        if stream is None:
            raise RuntimeError(
                f"ffprobe audio stream #{audio_stream.ffprobe_stream_index} "
                f"not found in {audio_stream.path}."
            )
        return stream

    def _get_audio_params(self, audio_stream: AudioStreamRef) -> tuple[int, int, str]:
        stream = self._required_audio_stream_info(audio_stream)
        return int(stream["channels"]), int(stream["sample_rate"]), stream["sample_fmt"]

    def _get_audio_channel_layout(self, audio_stream: AudioStreamRef) -> str | None:
        return self._required_audio_stream_info(audio_stream).get("channel_layout") or None

    @staticmethod
    def _audio_duration_tolerance_ms(
        sample_rate: int,
        *,
        segment_count: int = 1,
        encoded: bool = False,
    ) -> int:
        if sample_rate <= 0:
            raise ValueError("Audio sample rate must be positive.")
        sample_rounding_ms = math.ceil(max(1, segment_count) * 1000 / sample_rate)
        aac_frame_ms = math.ceil(1024 * 1000 / sample_rate) if encoded else 0
        probe_rounding_ms = 2
        return sample_rounding_ms + aac_frame_ms + probe_rounding_ms

    def _validate_audio_duration(
        self,
        actual_ms: int,
        expected_ms: int,
        label: str,
        *,
        sample_rate: int = 48000,
        segment_count: int = 1,
        encoded: bool = False,
    ) -> None:
        tolerance_ms = self._audio_duration_tolerance_ms(
            sample_rate,
            segment_count=segment_count,
            encoded=encoded,
        )
        deviation_ms = abs(actual_ms - expected_ms)
        if deviation_ms > tolerance_ms:
            raise RuntimeError(
                f"Audio duration mismatch in {label}: got {actual_ms} ms, "
                f"expected {expected_ms} ms (difference: {deviation_ms} ms, "
                f"max allowed: {tolerance_ms} ms)."
            )

    def _validate_audio_placement(
        self,
        start_ms: int,
        duration_ms: int,
        expected_end_ms: int,
        sample_rate: int,
        segment_count: int,
    ) -> None:
        actual_end_ms = start_ms + duration_ms
        tolerance_ms = self._audio_duration_tolerance_ms(
            sample_rate,
            segment_count=segment_count,
            encoded=True,
        )
        if abs(actual_end_ms - expected_end_ms) > tolerance_ms:
            raise RuntimeError(
                "Patched audio placement mismatch: "
                f"track ends at {actual_end_ms} ms, expected {expected_end_ms} ms "
                f"(max allowed: {tolerance_ms} ms)."
            )

    @staticmethod
    def _flac_safe_fmt(sample_fmt: str) -> str:
        base = sample_fmt.removesuffix("p")
        if base in ("flt", "dbl"):
            return "s32"
        return sample_fmt

    @classmethod
    def _aac_sample_rate(cls, rate: int) -> int:
        """The highest AAC rate not above *rate*, preferably an integer fraction of it."""
        lower = [r for r in cls._AAC_SAMPLE_RATES if r <= rate] or [cls._AAC_SAMPLE_RATES[-1]]
        return next((r for r in lower if r >= 44100 and rate % r == 0), lower[0])

    @classmethod
    def _layout_filters(cls, channel_layout: str | None) -> list[str]:
        if channel_layout is not None and channel_layout not in cls._AAC_STANDARD_LAYOUTS:
            return ["aformat=channel_layouts=" + "|".join(sorted(cls._AAC_STANDARD_LAYOUTS))]
        return []

    @classmethod
    def _concat_and_encode(
        cls,
        parts: list[str],
        concat_list_path: str,
        output_path: str,
        channel_layout: str | None = None,
        progress_description: str = "Encoding audio to AAC",
        logger: logging.Logger | None = None,
    ) -> None:
        def _esc(path: str) -> str:
            return path.replace("'", "'\\''")

        with open(concat_list_path, "w", encoding="utf-8") as concat_file:
            concat_file.writelines(f"file '{_esc(part)}'\n" for part in parts)

        filters = cls._layout_filters(channel_layout)
        layout_args = ["-af", ",".join(filters)] if filters else []

        process_utils.raise_on_error(
            process_utils.start_process("ffmpeg", [
                "-y", "-f", "concat", "-safe", "0",
                "-i", concat_list_path,
                *layout_args,
                "-c:a", "aac",
                output_path,
            ], show_progress=True, progress_description=progress_description, logger=logger)
        )

    def temporary_audio_path(self, label: str, ffprobe_stream_index: int) -> str:
        return self.workspace.unique_file(f"{label}_{ffprobe_stream_index}", "mka")

    def remux_aac(self, source: AudioStreamRef) -> AudioStreamRef:
        """Translate MP4 edits to Matroska padding without re-encoding whole packets."""
        coverage = self.timeline.continuous_audio_coverage(source)
        description = self.timeline.audio_source_description(source)
        if coverage.requires_end_trim:
            self.logger.info("The edit ends inside an AAC packet. Decoding %s for an exact cut.", description)
            return self.prepare_normalized_unscaled_audio(source)

        path = self.temporary_audio_path("remux", source.ffprobe_stream_index)
        process_utils.raise_on_error(process_utils.start_process(
            "ffmpeg", [
                "-y", "-i", source.path, "-map", f"0:{source.ffprobe_stream_index}",
                "-map_chapters", "-1", "-c:a", "copy", path,
            ], show_progress=True, progress_description=f"Remuxing {description}", logger=self.logger,
        ))
        result = AudioStreamRef(path, 0, 0, source.language)
        actual = self.timeline.continuous_audio_coverage(result)
        original = self._required_audio_stream_info(source)
        copied = self._required_audio_stream_info(result)
        if actual != coverage or any(original.get(key) != copied.get(key) for key in (
            "codec_name", "profile", "channels", "channel_layout",
        )):
            raise RuntimeError(f"{description}: AAC remux changed format or playable samples ({coverage} -> {actual}).")
        return result

    def prepare_normalized_unscaled_audio(
        self,
        source_stream: AudioStreamRef,
        desired_end_ms: int | None = None,
    ) -> AudioStreamRef:
        """Normalize one stream without changing its playback speed."""
        source_path = source_stream.path
        ffprobe_stream_index = source_stream.ffprobe_stream_index
        cache_key = (source_path, ffprobe_stream_index, desired_end_ms)
        cached_path = self._normalized_audio_cache.get(cache_key)
        if cached_path is not None:
            return AudioStreamRef(cached_path, 0, 0, source_stream.language)

        flac_path = self.workspace.unique_file(f"normalized_unscaled_{ffprobe_stream_index}", "flac")
        expected_samples = self.timeline.decode_audio_stream_to_flac(
            source_stream,
            flac_path,
            sample_fmt="s32",
            trim_end_ms=desired_end_ms,
            logger=self.logger,
        )

        output_path = self.temporary_audio_path("normalized_unscaled_audio", ffprobe_stream_index)
        channel_layout = self._get_audio_channel_layout(source_stream)
        self._concat_and_encode(
            [flac_path],
            self.workspace.unique_file(
                f"normalized_unscaled_concat_{ffprobe_stream_index}",
                "txt",
            ),
            output_path,
            channel_layout=channel_layout,
            progress_description=(
                "Encoding normalized audio from "
                f"{self.timeline.audio_source_description(source_stream)}: FLAC -> AAC"
            ),
            logger=self.logger,
        )

        encoded = self.timeline.audio_coverage(output_path, 0)
        if encoded.progression_error:
            raise RuntimeError(f"Normalized audio: {encoded.progression_error}")
        # A muxer without trailing discard signalling can expose up to
        # one incomplete AAC access unit. Lost samples are never acceptable.
        if not expected_samples <= encoded.sample_count < expected_samples + 1024:
            raise RuntimeError(
                f"Normalized audio has {encoded.sample_count} samples, expected {expected_samples}."
            )
        self._normalized_audio_cache[cache_key] = output_path
        return AudioStreamRef(output_path, 0, 0, source_stream.language)
