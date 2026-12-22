"""Run-scoped media analysis shared by planning, validation, and execution."""

import enum
import logging
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Protocol

from tqdm import tqdm

from . import generic_utils, video_utils
from .files_utils import Workspace
from .generic_utils import InterruptibleProcess
from .video_utils import FrameObservation

_SCENE_FRAME_RE = re.compile(
    r"^frame:\d+\s+pts:\S+\s+pts_time:\S+"
)
_SCENE_SCORE_RE = re.compile(
    r"^lavfi\.scene_score=([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)$"
)
_PROGRESS_TIME_RE = re.compile(r"^out_time_ms=(\d+)$")
_PROGRESS_PREFIXES = (
    "bitrate=",
    "drop_frames=",
    "dup_frames=",
    "fps=",
    "frame=",
    "out_time=",
    "out_time_ms=",
    "out_time_us=",
    "progress=",
    "speed=",
    "stream_",
    "total_size=",
)
_IDENTITY_SAMPLE_COUNT = 7


class MediaAnalysisFeature(enum.IntFlag):
    NONE = 0
    IDENTITY_SAMPLES = enum.auto()
    SCENE_CHANGES = enum.auto()
    FRAME_TIMESTAMPS = enum.auto()
    VALIDATE_STREAMS = enum.auto()

    MATCHING = SCENE_CHANGES | FRAME_TIMESTAMPS


_FEATURE_LABELS = (
    (MediaAnalysisFeature.IDENTITY_SAMPLES, "identity_samples"),
    (MediaAnalysisFeature.SCENE_CHANGES, "scene_changes"),
    (MediaAnalysisFeature.FRAME_TIMESTAMPS, "frame_timestamps"),
    (MediaAnalysisFeature.VALIDATE_STREAMS, "validate_streams"),
)


def _format_features(features: MediaAnalysisFeature) -> str:
    names = [name for feature, name in _FEATURE_LABELS if features & feature]
    return ", ".join(names) if names else "none"


def identity_timestamps(duration_ms: int, fps: float) -> tuple[int, ...]:
    if duration_ms <= 0 or fps <= 0:
        return (0,)

    last_timestamp = max(0, duration_ms - max(1, round(1000 / fps)))
    return tuple(sorted({
        round(last_timestamp * index / (_IDENTITY_SAMPLE_COUNT - 1))
        for index in range(_IDENTITY_SAMPLE_COUNT)
    }))


@dataclass(frozen=True)
class FrameTimeline:
    """Ordered filter observations, including slots with missing timestamps.

    FFmpeg subtracts the format start by default. Keep that transform separate
    from the historical negative-only correction used by millisecond clients.
    stream_end is in source seconds, from the video stream alone.
    """
    entries: tuple[FrameObservation, ...]
    origin: Fraction | None
    stream_end: Fraction | None = None

    @classmethod
    def read(cls, path: str, probe: "MediaProbeResult") -> "FrameTimeline":
        try:
            origin = Fraction(str(probe.data["format"]["start_time"]))
        except (KeyError, ValueError, TypeError, ZeroDivisionError):
            origin = None
        stream: dict = next((s for s in probe.data.get("streams", []) if s.get("codec_type") == "video"), {})
        end = None
        try:
            duration = int(stream["duration_ts"])
            base = Fraction(stream["time_base"])
            if duration > 0 and base > 0:
                end = (int(stream["start_pts"]) + duration) * base
        except (KeyError, ValueError, TypeError, ZeroDivisionError):
            pass
        return cls(video_utils.read_frame_observations(path), origin, end)

    @property
    def correction_ms(self) -> int:
        return min(0, round(self.origin * 1000)) if self.origin is not None else 0

    def interval(self, index: int) -> tuple[Fraction, Fraction | None] | None:
        """Half-open start-to-next-start bounds in source seconds (filter
        seconds for unknown origin). A gap does not prove a hold or an edit.
        """
        if index < 0:
            index += len(self.entries)
            if index < 0:
                raise IndexError(index)
        start = self.entries[index].start
        if start is None:
            return None
        start += self.origin or 0
        if index + 1 < len(self.entries):
            end = self.entries[index + 1].start
            if end is not None:
                end += self.origin or 0
        else:
            end = self.stream_end if self.origin is not None else None
        return start, end if end is not None and end > start else None

    def legacy_entries(self, path: str, *, require_pts: bool = False) -> Iterator[tuple[int, FrameObservation]]:
        """Validate before indexing by the clamped, rounded matching clock."""
        correction = self.correction_ms
        previous_ms = -1
        previous = None
        for frame in self.entries:
            if frame.pts is None:
                if require_pts:
                    raise RuntimeError(f"{path} 0:v:0 missing filter PTS at frame {frame.frame_id}")
                continue
            timestamp = frame.legacy_ms(correction)
            if timestamp <= previous_ms:
                raise RuntimeError(
                    f"{path} 0:v:0 ambiguous millisecond timeline at {timestamp} ms: "
                    f"{previous} followed by {frame}"
                )
            yield timestamp, frame
            previous_ms, previous = timestamp, frame

    def legacy_frames(self, path: str) -> dict[int, dict]:
        return {
            ms: {"frame_id": frame.frame_id, "path": None, "observation": frame}
            for ms, frame in self.legacy_entries(path)
        }


@dataclass(frozen=True)
class VideoSample:
    target_ms: int
    timestamp_ms: int
    frame_id: int
    path: str
    observation: FrameObservation | None = None


@dataclass(frozen=True)
class SceneCandidate:
    timestamp_ms: int
    score: float
    observation: FrameObservation | None = None


@dataclass(frozen=True)
class MediaAnalysisRequest:
    path: str
    label: str
    features: MediaAnalysisFeature
    validation_stream_indices: tuple[int, ...] | None = None


@dataclass(frozen=True)
class MediaProbeResult:
    path: str
    data: dict
    error: str | None
    normalized_data: dict = field(default_factory=dict)

    @property
    def has_audio(self) -> bool:
        return any(stream.get("codec_type") == "audio" for stream in self.data.get("streams", []))

    @property
    def has_video(self) -> bool:
        return any(stream.get("codec_type") == "video" for stream in self.data.get("streams", []))

    @property
    def has_decodable_stream(self) -> bool:
        return self.has_audio or self.has_video

    @property
    def primary_video_track(self) -> dict | None:
        normalized_tracks = self.normalized_data.get("video", [])
        tracks_by_index = {
            track.get("tid"): track
            for track in normalized_tracks
        }
        for stream in self.data.get("streams", []):
            if (
                stream.get("codec_type") == "video"
                and not stream.get("disposition", {}).get("attached_pic", 0)
            ):
                track = tracks_by_index.get(stream.get("index"))
                if track is not None:
                    # FFmpeg writes an absolute Matroska end. Identity samples
                    # address the video span in FFmpeg's format-relative time.
                    try:
                        start = Fraction(stream.get("start_time") or 0)
                        origin = Fraction(self.data.get("format", {}).get("start_time") or 0)
                    except (ValueError, TypeError, ZeroDivisionError):
                        return track
                    result = track.copy()
                    if start != origin:
                        result["filter_start_ms"] = round((start - origin) * 1000)
                    tag = stream.get("tags", {}).get("DURATION")
                    if tag and not stream.get("duration") and not video_utils.has_duration_statistic(stream):
                        result["length"] = generic_utils.time_to_ms(tag) - round(start * 1000)
                    return result
        return None


@dataclass(frozen=True)
class VideoScanResult:
    path: str
    features: MediaAnalysisFeature
    frames: dict[int, dict]
    identity_samples: tuple[VideoSample, ...]
    decode_error: str | None
    scene_candidates: tuple[SceneCandidate, ...] = ()
    validated_stream_indices: frozenset[int] | None = None
    timeline: FrameTimeline | None = None

    def __post_init__(self) -> None:
        if self.timeline is None:
            return
        for kind, items in (("scene", self.scene_candidates), ("identity", self.identity_samples)):
            for item in items:
                if item.observation is None:
                    continue
                info = self.frames.get(item.timestamp_ms)
                if info is None or info["observation"] != item.observation:
                    raise RuntimeError(
                        f"{self.path} 0:v:0 inconsistent {kind} observation at {item.timestamp_ms} ms: "
                        f"{item.observation}"
                    )
        for sample in self.identity_samples:
            self.frames[sample.timestamp_ms]["path"] = sample.path

    def supports(self, features: MediaAnalysisFeature) -> bool:
        return self.features & features == features

    @property
    def validated_all_streams(self) -> bool:
        return (
            self.supports(MediaAnalysisFeature.VALIDATE_STREAMS)
            and self.validated_stream_indices is None
        )

    def validates_streams(self, stream_indices: tuple[int, ...] | None) -> bool:
        if not self.supports(MediaAnalysisFeature.VALIDATE_STREAMS):
            return False
        if self.validated_stream_indices is None:
            return True
        if stream_indices is None:
            return False
        return set(stream_indices).issubset(self.validated_stream_indices)

    def frames_copy(self) -> dict[int, dict]:
        """Return mutable frame metadata isolated from other consumers."""
        return {timestamp: info.copy() for timestamp, info in self.frames.items()}

    def scene_changes_at(self, threshold: float) -> tuple[int, ...]:
        return tuple(
            candidate.timestamp_ms
            for candidate in self.scene_candidates
            if candidate.score > threshold
        )


class PersistentMediaAnalysisCache(Protocol):
    def load_scene_candidates(
        self,
        video_path: str,
    ) -> tuple[SceneCandidate, ...] | None: ...

    def save_scene_candidates(
        self,
        video_path: str,
        candidates: tuple[SceneCandidate, ...],
    ) -> None: ...

    def load_frame_probes(self, video_path: str) -> FrameTimeline | None: ...

    def save_frame_probes(self, video_path: str, probes: FrameTimeline) -> None: ...


class MediaAnalysisSession:
    """Collect and reuse requested media-analysis data throughout one tool run."""

    _MIN_SCENE_SCORE = 0.1

    def __init__(
        self,
        workspace: Workspace,
        interruption: InterruptibleProcess,
        logger: logging.Logger,
    ) -> None:
        self.workspace = workspace
        self.interruption = interruption
        self.logger = logger
        self._cache: dict[tuple[object, ...], VideoScanResult] = {}
        self._probe_cache: dict[tuple[object, ...], MediaProbeResult] = {}
        self._path_results: dict[str, VideoScanResult] = {}
        self._persistent_cache: PersistentMediaAnalysisCache | None = None

    def set_persistent_cache(self, cache: PersistentMediaAnalysisCache) -> None:
        self._persistent_cache = cache
        self.logger.debug(
            "Persistent media analysis cache configured: %s.",
            type(cache).__name__,
        )

    def probe(self, path: str) -> MediaProbeResult:
        real_path = os.path.realpath(path)
        self.logger.debug("Media probe requested for %s.", real_path)
        key = self._file_key(real_path)
        cached = self._probe_cache.get(key)
        if cached is not None:
            self.logger.debug("Media probe restored from this run's cache: %s", path)
            self._log_probe_result("Media probe cache hit", cached)
            return cached

        self.logger.debug("Running ffprobe for media metadata: %s.", real_path)
        try:
            data = video_utils.get_video_full_info(
                real_path,
                logger=self.logger,
                show_progress=True,
                progress_description="Reading media metadata",
            )
            normalized_data = video_utils.normalize_video_data(data)
            result = MediaProbeResult(
                path=real_path,
                data=data,
                error=None,
                normalized_data=normalized_data,
            )
        except RuntimeError as error:
            result = MediaProbeResult(real_path, {}, str(error))

        self._probe_cache[key] = result
        self._log_probe_result("Media probe completed", result)
        return result

    def fulfill(
        self,
        request: MediaAnalysisRequest,
        *,
        raise_on_error: bool = True,
    ) -> VideoScanResult:
        """Collect the requested feature set, reusing all available cached data."""
        path = request.path
        label = request.label
        features = request.features
        validation_stream_indices = request.validation_stream_indices
        real_path = os.path.realpath(path)
        key = self._file_key(real_path)
        if features == MediaAnalysisFeature.NONE:
            raise ValueError("At least one media analysis feature must be requested")

        self.logger.debug(
            "Fulfilling media analysis request for %s (%s): features=[%s].",
            label,
            real_path,
            _format_features(features),
        )

        cached = self._cache.get(key)
        if cached is None:
            self.logger.debug("Media analysis run cache for %s is empty.", label)
        else:
            self._log_scan_result("Media analysis run cache contains data", label, cached)

        missing_features = self._missing_features(
            features,
            validation_stream_indices,
            cached,
        )
        persistent = self._restore_persistent(real_path, missing_features)
        if persistent is not None:
            self._log_scan_result("Persistent media analysis cache restored data", label, persistent)
            cached = self._merge_results(cached, persistent) if cached is not None else persistent
            self._cache[key] = cached
        elif self._persistent_cache is not None and missing_features:
            self.logger.debug(
                "Persistent media analysis cache for %s did not provide=[%s].",
                label,
                _format_features(missing_features),
            )

        if self._request_is_cached(
            cached,
            features,
            validation_stream_indices,
        ):
            assert cached is not None
            self.logger.debug("Media scan for %s restored from cache.", label)
            self._log_scan_result("Media analysis satisfied without FFmpeg", label, cached)
            self._path_results[real_path] = cached
            return self._handle_scan_error(cached, label, raise_on_error)

        missing_features = self._missing_features(
            features,
            validation_stream_indices,
            cached,
        )

        self.logger.debug(
            "Media analysis for %s requires a fresh scan: missing=[%s].",
            label,
            _format_features(missing_features),
        )
        if (
            missing_features & MediaAnalysisFeature.VALIDATE_STREAMS
            and validation_stream_indices is not None
        ):
            scanned = self._scan(
                real_path,
                label,
                missing_features,
                validation_stream_indices=validation_stream_indices,
            )
        else:
            scanned = self._scan(real_path, label, missing_features)
        self._log_scan_result("Fresh media analysis collected", label, scanned)
        self._store_persistent(scanned)
        result = self._merge_results(cached, scanned) if cached is not None else scanned
        self._cache[key] = result
        self._path_results[real_path] = result
        self._log_scan_result("Media analysis satisfied", label, result)
        return self._handle_scan_error(result, label, raise_on_error)

    @staticmethod
    def _missing_features(
        requested: MediaAnalysisFeature,
        validation_stream_indices: tuple[int, ...] | None,
        cached: VideoScanResult | None,
    ) -> MediaAnalysisFeature:
        if cached is None:
            return requested
        missing = requested & ~cached.features
        if (
            requested & MediaAnalysisFeature.VALIDATE_STREAMS
            and not cached.validates_streams(validation_stream_indices)
        ):
            missing |= MediaAnalysisFeature.VALIDATE_STREAMS
        return missing

    @staticmethod
    def _request_is_cached(
        cached: VideoScanResult | None,
        requested: MediaAnalysisFeature,
        validation_stream_indices: tuple[int, ...] | None,
    ) -> bool:
        if cached is None or not cached.supports(requested):
            return False
        if requested & MediaAnalysisFeature.VALIDATE_STREAMS:
            return cached.validates_streams(validation_stream_indices)
        return True

    @staticmethod
    def _handle_scan_error(
        result: VideoScanResult,
        label: str,
        raise_on_error: bool,
    ) -> VideoScanResult:
        if raise_on_error and result.decode_error is not None:
            raise RuntimeError(
                f"Media analysis failed for {label}: {result.decode_error}"
            )
        return result

    def _restore_persistent(
        self,
        path: str,
        requested_features: MediaAnalysisFeature,
    ) -> VideoScanResult | None:
        if self._persistent_cache is None:
            return None

        features = MediaAnalysisFeature.NONE
        scene_candidates: tuple[SceneCandidate, ...] = ()
        timeline = None
        if requested_features & MediaAnalysisFeature.SCENE_CHANGES:
            cached_candidates = self._persistent_cache.load_scene_candidates(path)
            if cached_candidates is not None:
                features |= MediaAnalysisFeature.SCENE_CHANGES
                scene_candidates = cached_candidates
        if requested_features & MediaAnalysisFeature.FRAME_TIMESTAMPS:
            timeline = self._persistent_cache.load_frame_probes(path)
            if timeline is not None:
                features |= MediaAnalysisFeature.FRAME_TIMESTAMPS

        if features == MediaAnalysisFeature.NONE:
            return None
        return VideoScanResult(
            path=path,
            features=features,
            timeline=timeline,
            frames=timeline.legacy_frames(path) if timeline else {},
            identity_samples=(),
            decode_error=None,
            scene_candidates=scene_candidates,
        )

    def _store_persistent(self, result: VideoScanResult) -> None:
        if self._persistent_cache is None:
            return
        if result.decode_error is not None:
            self.logger.debug(
                "Persistent media analysis cache not updated for %s because the scan failed: %s.",
                result.path,
                result.decode_error,
            )
            return
        if result.supports(MediaAnalysisFeature.SCENE_CHANGES):
            self._persistent_cache.save_scene_candidates(result.path, result.scene_candidates)
            self.logger.debug("Persistent media analysis cache stored %d scene candidates for %s.",
                              len(result.scene_candidates), result.path)
        if result.timeline is not None:
            self._persistent_cache.save_frame_probes(result.path, result.timeline)
            self.logger.debug("Persistent media analysis cache stored %d frame timestamps for %s.",
                              len(result.timeline.entries), result.path)

    def result_for(self, path: str) -> VideoScanResult | None:
        real_path = os.path.realpath(path)
        result = self._path_results.get(real_path)
        if result is None:
            self.logger.debug("Media analysis result lookup for %s: miss.", real_path)
        else:
            self._log_scan_result("Media analysis result lookup", real_path, result)
        return result

    def _log_probe_result(self, action: str, result: MediaProbeResult) -> None:
        streams = result.data.get("streams", [])
        streams = streams if isinstance(streams, list) else []
        has_video = any(
            isinstance(stream, dict) and stream.get("codec_type") == "video"
            for stream in streams
        )
        has_audio = any(
            isinstance(stream, dict) and stream.get("codec_type") == "audio"
            for stream in streams
        )
        self.logger.debug(
            "%s for %s: streams=%d, video=%s, audio=%s, error=%s.",
            action,
            result.path,
            len(streams),
            has_video,
            has_audio,
            result.error or "none",
        )

    def _log_scan_result(
        self,
        action: str,
        label: str,
        result: VideoScanResult,
    ) -> None:
        self.logger.debug(
            "%s for %s: features=[%s], frames=%d, scene_candidates=%d, "
            "identity_samples=%d, decode_error=%s.",
            action,
            label,
            _format_features(result.features),
            len(result.frames),
            len(result.scene_candidates),
            len(result.identity_samples),
            result.decode_error or "none",
        )

    @staticmethod
    def _file_key(path: str) -> tuple[object, ...]:
        stat = os.stat(path)
        return (
            path,
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
        )

    @staticmethod
    def _progress_description(
        label: str,
        features: MediaAnalysisFeature,
    ) -> str:
        purposes = []
        if features & MediaAnalysisFeature.VALIDATE_STREAMS:
            purposes.append("decode validation")
        if features & MediaAnalysisFeature.MATCHING:
            purposes.append("timeline matching")
        if features & MediaAnalysisFeature.IDENTITY_SAMPLES:
            purposes.append("sample comparison")

        if len(purposes) > 1:
            return f"Analyzing input {label} ({', '.join(purposes)})"
        if purposes == ["decode validation"]:
            return f"Checking input {label} for decoding errors"
        if purposes == ["timeline matching"]:
            return f"Preparing timeline data: {label}"
        if purposes == ["sample comparison"]:
            return f"Sampling input {label} for comparison"
        return f"Analyzing input {label}"

    def _scan(
        self,
        path: str,
        label: str,
        features: MediaAnalysisFeature,
        *,
        validation_stream_indices: tuple[int, ...] | None = None,
    ) -> VideoScanResult:
        probe = self.probe(path)
        primary_video = probe.primary_video_track or {}
        duration_ms = primary_video.get("length")
        fps_value = primary_video.get("fps")
        try:
            fps = generic_utils.fps_str_to_float(str(fps_value))
        except (TypeError, ValueError):
            fps = None

        if features & MediaAnalysisFeature.IDENTITY_SAMPLES:
            valid_duration = isinstance(duration_ms, int) and duration_ms > 0
            valid_fps = fps is not None and fps > 0
            if not valid_duration or not valid_fps:
                raise ValueError(
                    f"Cannot collect identity samples for {label}: probe did not report "
                    "a positive video duration and frame rate"
                )
            assert isinstance(duration_ms, int)
            assert fps is not None
            start_ms = primary_video.get("filter_start_ms", 0)
            target_timestamps = tuple(start_ms + t for t in identity_timestamps(duration_ms, fps))
            sample_select = self._sample_select_expression(target_timestamps)
        else:
            target_timestamps = ()
            sample_select = ""

        if (
            features == MediaAnalysisFeature.VALIDATE_STREAMS
            and (probe.error is not None or not probe.has_decodable_stream)
        ):
            self.logger.debug(
                "FFmpeg media scan skipped for %s: validation-only request, "
                "decodable_stream=%s, probe_error=%s.",
                label,
                probe.has_decodable_stream,
                probe.error or "none",
            )
            return VideoScanResult(
                path=path,
                features=features,
                frames={},
                identity_samples=(),
                decode_error=probe.error,
            )

        has_primary_video = probe.has_video
        scan_dir = self.workspace.unique_dir("media_scan")
        frame_stats_path = os.path.join(scan_dir, "frames.txt")
        # Keep metadata off stderr: FFmpeg's progress and metadata writers can
        # interleave there, leaving score fragments that look like decode errors.
        # FFmpeg writes it to stdout, which the parent opens once as this file;
        # pointing the filter at the file directly truncates it on graph reinit.
        scene_metadata_path = os.path.join(scan_dir, "scenes.txt")
        scene_stats_path = os.path.join(scan_dir, "scene_frames.txt")
        sample_stats_path = os.path.join(scan_dir, "identity.txt")
        sample_pattern = os.path.join(scan_dir, "identity_%08d.png")

        branches: list[str] = []
        if features & MediaAnalysisFeature.FRAME_TIMESTAMPS:
            branches.append("vframes")
        elif (
            features != MediaAnalysisFeature.VALIDATE_STREAMS
            and features & MediaAnalysisFeature.VALIDATE_STREAMS
            and has_primary_video
        ):
            branches.append("vvalidate")
        if features & MediaAnalysisFeature.SCENE_CHANGES:
            branches.append("vscenes")
        if features & MediaAnalysisFeature.IDENTITY_SAMPLES:
            branches.append("vsamples")

        filter_parts: list[str] = []
        if len(branches) > 1:
            outputs = "".join(f"[{branch}]" for branch in branches)
            filter_parts.append(f"[0:v:0]split={len(branches)}{outputs}")

        def branch_source(name: str) -> str:
            return f"[{name}]" if len(branches) > 1 else "[0:v:0]"

        if len(branches) == 1 and branches[0] in {"vframes", "vvalidate"}:
            filter_parts.append(f"[0:v:0]null[{branches[0]}]")

        if features & MediaAnalysisFeature.SCENE_CHANGES:
            filter_parts.append(
                f"{branch_source('vscenes')}"
                f"select='gt(scene,{self._MIN_SCENE_SCORE})',"
                "metadata=mode=print:key=lavfi.scene_score:"
                "file='pipe\\:1'[scenes]"
            )

        if features & MediaAnalysisFeature.IDENTITY_SAMPLES:
            filter_parts.append(
                f"{branch_source('vsamples')}select='{sample_select}',scale=960:-2[identity]"
            )

        args = [
            "-v", "error",
            "-nostats",
            "-progress", "pipe:2",
        ]

        if features & MediaAnalysisFeature.VALIDATE_STREAMS:
            args.append("-xerror")

        args.extend(["-i", path])

        if filter_parts:
            args.extend(["-filter_complex", ";".join(filter_parts)])

        needs_primary_null_output = bool(features & (
            MediaAnalysisFeature.FRAME_TIMESTAMPS
            | MediaAnalysisFeature.VALIDATE_STREAMS
        ))

        if needs_primary_null_output:
            if features & MediaAnalysisFeature.FRAME_TIMESTAMPS:
                args.extend(["-map", "[vframes]"])
            elif "vvalidate" in branches:
                args.extend(["-map", "[vvalidate]"])

        validation_output_streams: tuple[int, ...] = ()
        if features & MediaAnalysisFeature.VALIDATE_STREAMS:
            if validation_stream_indices is not None:
                if features != MediaAnalysisFeature.VALIDATE_STREAMS:
                    raise ValueError(
                        "Selective stream validation cannot share an FFmpeg scan "
                        "with other media-analysis features"
                    )
                validation_output_streams = validation_stream_indices
                for stream_index in validation_output_streams:
                    args.extend(["-map", f"0:{stream_index}"])
            else:
                if has_primary_video:
                    args.extend(["-map", "0:V?"])
                    if "vframes" in branches or "vvalidate" in branches:
                        args.extend(["-map", "-0:v:0?"])
                args.extend(["-map", "0:a?"])
        elif needs_primary_null_output:
            args.append("-an")

        if needs_primary_null_output:
            args.extend(["-sn", "-dn", "-fps_mode", "passthrough"])
            if features & MediaAnalysisFeature.FRAME_TIMESTAMPS:
                args.extend([
                    # Keep decoded timestamps instead of quantizing them to nominal FPS.
                    "-enc_time_base:v:0", "filter",
                    "-stats_enc_pre:v:0", frame_stats_path,
                    "-stats_enc_pre_fmt:v:0", "{ni} {pts} {tb}",
                ])
            args.extend(["-f", "null", "-"])

        if features & MediaAnalysisFeature.SCENE_CHANGES:
            args.extend([
                # Keep sparse scene packets out of the primary null muxer. Otherwise
                # it may retain every full-resolution frame while waiting to
                # interleave the next scene packet.
                "-map", "[scenes]",
                "-an", "-sn", "-dn",
                "-fps_mode", "passthrough",
                # metadata's textual pts_time has only six significant digits.
                # Preserve exact PTS and time base for long-running videos.
                "-enc_time_base:v:0", "filter",
                "-stats_enc_pre:v:0", scene_stats_path,
                "-stats_enc_pre_fmt:v:0", "{ni} {pts} {tb}",
                "-f", "null", "-",
            ])

        if features & MediaAnalysisFeature.IDENTITY_SAMPLES:
            args.extend([
                "-map", "[identity]",
                "-an", "-sn", "-dn",
                "-fps_mode", "passthrough",
                "-enc_time_base:v:0", "filter",
                "-stats_enc_pre:v:0", sample_stats_path,
                "-stats_enc_pre_fmt:v:0", "{ni} {pts} {tb}",
                sample_pattern,
            ])

        self.logger.debug(
            "FFmpeg media scan pipeline for %s: features=[%s], video_branches=[%s], "
            "identity_targets=%d, validates_all_streams=%s.",
            label,
            _format_features(features),
            ", ".join(branches) if branches else "none",
            len(target_timestamps),
            bool(
                features & MediaAnalysisFeature.VALIDATE_STREAMS
                and validation_stream_indices is None
            ),
        )

        duration_s = duration_ms / 1000 if duration_ms is not None and duration_ms > 0 else None
        last_progress_s = 0.0

        progress = tqdm(
            total=duration_s,
            desc=self._progress_description(label, features),
            unit="s",
            **generic_utils.get_tqdm_defaults(),
        )

        def on_line(line: str) -> None:
            nonlocal last_progress_s

            stripped = line.strip()
            progress_match = _PROGRESS_TIME_RE.match(stripped)
            if progress_match:
                current_s = int(progress_match.group(1)) / 1_000_000
                bounded_current_s = min(duration_s, current_s) if duration_s is not None else current_s
                delta = bounded_current_s - last_progress_s
                if delta > 0:
                    progress.update(delta)
                    last_progress_s += delta

        process, stderr_lines = video_utils._start_ffmpeg_streaming(
            args,
            self.interruption,
            on_line=on_line,
            logger=self.logger,
            stdout_path=(
                scene_metadata_path
                if features & MediaAnalysisFeature.SCENE_CHANGES
                else None
            ),
        )
        decode_error = self._decode_error(process.returncode, stderr_lines)
        if decode_error is not None and validation_output_streams:
            decode_error = self._annotate_validation_streams(
                decode_error,
                validation_output_streams,
            )
        if (
            decode_error is None
            and duration_s is not None
            and last_progress_s < duration_s
        ):
            progress.update(duration_s - last_progress_s)
        progress.close()

        validated = frozenset(validation_output_streams) if validation_stream_indices is not None else None
        # Incomplete statistics must not mask FFmpeg's original error.
        if decode_error is not None:
            return VideoScanResult(path, features, {}, (), decode_error, validated_stream_indices=validated)

        timeline = (
            FrameTimeline.read(frame_stats_path, probe)
            if features & MediaAnalysisFeature.FRAME_TIMESTAMPS else None
        )
        frames = timeline.legacy_frames(path) if timeline else {}
        scene_candidates = (
            self._read_scene_candidates(scene_metadata_path, FrameTimeline.read(scene_stats_path, probe), path)
            if features & MediaAnalysisFeature.SCENE_CHANGES else ()
        )
        if features & MediaAnalysisFeature.IDENTITY_SAMPLES:
            sample_entries = FrameTimeline.read(sample_stats_path, probe)
            sample_files = sorted(
                os.path.join(scan_dir, filename)
                for filename in os.listdir(scan_dir)
                if filename.startswith("identity_") and filename.endswith(".png")
            )
            samples = self._build_samples(
                target_timestamps,
                sample_entries,
                sample_files,
                path,
            )
        else:
            samples = ()

        return VideoScanResult(
            path=path,
            features=features,
            frames=frames,
            timeline=timeline,
            identity_samples=samples,
            decode_error=decode_error,
            scene_candidates=scene_candidates,
            validated_stream_indices=validated,
        )

    @staticmethod
    def _annotate_validation_streams(
        output: str,
        input_stream_indices: tuple[int, ...],
    ) -> str:
        def replace(match: re.Match[str]) -> str:
            output_index = int(match.group(1))
            if output_index >= len(input_stream_indices):
                return match.group(0)
            return (
                f"in output stream {output_index} "
                f"(input stream #{input_stream_indices[output_index]})"
            )

        return re.sub(r"in stream (\d+)", replace, output)

    @staticmethod
    def _merge_results(
        cached: VideoScanResult,
        scanned: VideoScanResult,
    ) -> VideoScanResult:
        errors = tuple(
            dict.fromkeys(
                error
                for error in (cached.decode_error, scanned.decode_error)
                if error is not None
            )
        )
        validation_coverages = [
            result.validated_stream_indices
            for result in (cached, scanned)
            if result.supports(MediaAnalysisFeature.VALIDATE_STREAMS)
        ]
        if any(coverage is None for coverage in validation_coverages):
            validated_stream_indices = None
        else:
            validated_stream_indices = frozenset().union(
                *(coverage for coverage in validation_coverages if coverage is not None)
            )
        return VideoScanResult(
            path=scanned.path,
            features=cached.features | scanned.features,
            timeline=scanned.timeline or cached.timeline,
            frames=(
                scanned.frames
                if scanned.supports(MediaAnalysisFeature.FRAME_TIMESTAMPS)
                else cached.frames
            ),
            identity_samples=(
                scanned.identity_samples
                if scanned.supports(MediaAnalysisFeature.IDENTITY_SAMPLES)
                else cached.identity_samples
            ),
            decode_error=" | ".join(errors) if errors else None,
            scene_candidates=(
                scanned.scene_candidates
                if scanned.supports(MediaAnalysisFeature.SCENE_CHANGES)
                else cached.scene_candidates
            ),
            validated_stream_indices=validated_stream_indices,
        )

    @staticmethod
    def _sample_select_expression(timestamps_ms: tuple[int, ...]) -> str:
        parts = ["isnan(prev_pts)"]
        for timestamp_ms in timestamps_ms[1:]:
            timestamp_s = timestamp_ms / 1000
            parts.append(
                f"lt(prev_pts*TB,{timestamp_s:.6f})*gte(t,{timestamp_s:.6f})"
            )
        return "+".join(parts)

    @staticmethod
    def _read_scene_candidates(
        metadata_path: str,
        timeline: FrameTimeline,
        path: str,
    ) -> tuple[SceneCandidate, ...]:
        if not timeline.entries and not os.path.exists(metadata_path):
            return ()
        with open(metadata_path, encoding="utf-8") as file:
            lines = file.readlines()
        expect_score = False
        scores: list[float] = []
        for line in lines:
            stripped = line.strip()
            if _SCENE_FRAME_RE.match(stripped):
                expect_score = True
                continue

            score_match = _SCENE_SCORE_RE.match(stripped)
            if score_match and expect_score:
                scores.append(float(score_match.group(1)))
                expect_score = False

        if len(scores) != len(timeline.entries):
            raise RuntimeError(f"{path} 0:v:0 inconsistent scene scores and timestamps")
        return tuple(
            SceneCandidate(ms, score, frame)
            for (ms, frame), score in zip(timeline.legacy_entries(path, require_pts=True), scores)
        )

    @staticmethod
    def _build_samples(
        targets: tuple[int, ...],
        timeline: FrameTimeline,
        files: list[str],
        path: str,
    ) -> tuple[VideoSample, ...]:
        if len(timeline.entries) != len(files):
            raise RuntimeError(f"{path} 0:v:0 inconsistent identity images and timestamps")
        samples: list[VideoSample] = []
        unmatched_targets = list(targets)
        for (timestamp_ms, frame), image in zip(timeline.legacy_entries(path, require_pts=True), files):
            if not unmatched_targets:
                break
            target_ms = min(unmatched_targets, key=lambda target: abs(timestamp_ms - target))
            unmatched_targets.remove(target_ms)
            samples.append(VideoSample(target_ms, timestamp_ms, frame.frame_id, image, frame))
        return tuple(sorted(samples, key=lambda sample: sample.target_ms))

    @staticmethod
    def _decode_error(returncode: int, stderr_lines: list[str]) -> str | None:
        errors = [
            line.strip()
            for line in stderr_lines
            if line.strip()
            and not line.startswith(_PROGRESS_PREFIXES)
            and _SCENE_FRAME_RE.match(line.strip()) is None
            and not line.startswith("lavfi.scene_score=")
        ]
        if returncode == 0 and not errors:
            return None

        if errors:
            return " | ".join(dict.fromkeys(errors[-3:]))
        return f"ffmpeg exited with code {returncode}"
