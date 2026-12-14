"""Content-aware boundary algorithms for melt frame mappings."""

import logging
from bisect import bisect_right
from collections.abc import Callable
from math import ceil, floor

import numpy as np

from ..utils import image_utils
from . import frame_comparison
from .frame_comparison import BoundaryVerifyContext, FrameComparison, MatchingSide


# One isolated miss may be pHash noise.  More misses require sustained rich
# content before the walk may resume.  A boundary still lands only on a
# verified sample.
MAX_BOUNDARY_GAP_MISSES = 1
# A short degraded region may hide otherwise shared content.  Resume only
# after several consecutive rich matches, and never bridge an unverified gap
# longer than this.
MAX_BOUNDARY_RECOVERY_GAP_SECONDS = 15.0
MIN_BOUNDARY_RECOVERY_MATCHES = 3
# Fitted predictions can land a frame or two away across ffmpeg builds.
BOUNDARY_PREDICTION_JITTER_FRAMES = 2


class BoundarySearch:
    """Find common-content boundaries without access to the matcher object."""

    def __init__(
        self,
        logger: logging.Logger,
        lhs: MatchingSide,
        rhs: MatchingSide,
        comparison: FrameComparison,
    ) -> None:
        self.logger = logger
        self.lhs = lhs
        self.rhs = rhs
        self.comparison = comparison

    def extrapolate_and_verify_global_linear(
        self,
        matching_pairs: list[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        """Extend certified global-linear pairs only through verified content.

        Callers pass pairs that already passed global-linear certification.
        The boundary predictor is fitted to these pairs' observed timestamps.
        """
        result = sorted(matching_pairs)
        if len(result) < 2:
            return result

        verify_context = self.comparison.build_boundary_verify_context(
            matching_pairs,
        )
        observed_pairs = np.asarray(result, dtype=float)
        pair_slopes = [
            (rhs2 - rhs1) / (lhs2 - lhs1)
            for index, (lhs1, rhs1) in enumerate(observed_pairs)
            for lhs2, rhs2 in observed_pairs[index + 1:]
            if lhs2 != lhs1
        ]
        if not pair_slopes:
            return result
        slope = float(np.median(pair_slopes))
        intercept = float(np.median(
            observed_pairs[:, 1] - slope * observed_pairs[:, 0]
        ))

        lhs_timestamps = sorted(self.lhs.all_frames)
        rhs_timestamps = sorted(self.rhs.all_frames)
        lhs_snap_tolerance_ms = 4 * 1000 / self.lhs.fps
        rhs_snap_tolerance_ms = 4 * 1000 / self.rhs.fps

        for edge, lhs_edge, rhs_edge, inward in (
            ("start", lhs_timestamps[0], rhs_timestamps[0], max),
            ("end", lhs_timestamps[-1], rhs_timestamps[-1], min),
        ):
            # Project the video-edge overlap through the predictor; a small
            # residual at both edges maps the boundary edge-to-edge.
            lhs_time = inward(lhs_edge, (rhs_edge - intercept) / slope)
            rhs_time = slope * lhs_time + intercept
            if (
                abs(lhs_time - lhs_edge) <= lhs_snap_tolerance_ms
                and abs(slope * lhs_edge + intercept - rhs_edge)
                <= rhs_snap_tolerance_ms
            ):
                lhs_time = lhs_edge
                rhs_time = rhs_edge
            rhs_time = max(rhs_timestamps[0], min(rhs_timestamps[-1], rhs_time))
            self._maybe_insert_verified_boundary(
                result,
                edge,
                slope,
                intercept,
                lhs_time,
                rhs_time,
                lhs_timestamps,
                rhs_timestamps,
                verify_context,
            )
        return result

    @staticmethod
    def _resolve_timestamp_samples(
        timestamps: list[int],
        sample_times: list[float],
        round_sample: Callable[[float], int] = round,
    ) -> dict[float, tuple[int, int]]:
        samples: dict[float, tuple[int, int]] = {}
        for sample_time in set(sample_times):
            index = bisect_right(timestamps, sample_time)
            if index > 0 and timestamps[index - 1] == sample_time:
                timestamp = timestamps[index - 1]
                samples[sample_time] = timestamp, timestamp
            elif 0 < index < len(timestamps):
                previous, following = timestamps[index - 1], timestamps[index]
                image_timestamp = previous
                sample_timestamp = round_sample(sample_time)
                if sample_timestamp == following:
                    image_timestamp = sample_timestamp
                samples[sample_time] = sample_timestamp, image_timestamp
        return samples

    def _maybe_insert_verified_boundary(
        self,
        result: list[tuple[int, int]],
        side: str,
        slope: float,
        intercept: float,
        lhs_time: float,
        rhs_time: float,
        lhs_timestamps: list[int],
        rhs_timestamps: list[int],
        verify_context: BoundaryVerifyContext,
    ) -> None:
        lhs_sample = self._resolve_timestamp_samples(
            lhs_timestamps,
            [lhs_time],
        ).get(lhs_time)
        rhs_sample = self._resolve_timestamp_samples(
            rhs_timestamps,
            [rhs_time],
        ).get(rhs_time)
        if lhs_sample is None or rhs_sample is None:
            return
        lhs_timestamp, rhs_timestamp = lhs_sample[0], rhs_sample[0]
        anchor = result[0] if side == "start" else result[-1]
        if side == "start":
            beyond = lhs_timestamp < anchor[0] or rhs_timestamp < anchor[1]
        else:
            beyond = lhs_timestamp > anchor[0] or rhs_timestamp > anchor[1]
        if not beyond or (lhs_timestamp, rhs_timestamp) == anchor:
            return

        verified = self._walk_shared_boundary(
            slope,
            intercept,
            anchor[0],
            lhs_time,
            rhs_time,
            lhs_timestamps,
            rhs_timestamps,
            verify_context,
        )
        if verified is None or verified == anchor:
            self.logger.debug(
                "Global-linear %s gap diverges before any shared frame — "
                "keeping the boundary at the outermost match",
                side,
            )
        elif side == "start":
            result.insert(0, verified)
        else:
            result.append(verified)

    def _walk_shared_boundary(
        self,
        slope: float,
        intercept: float,
        anchor_lhs_time: float,
        boundary_lhs_time: float,
        boundary_rhs_time: float,
        lhs_timestamps: list[int],
        rhs_timestamps: list[int],
        verify_context: BoundaryVerifyContext,
    ) -> tuple[int, int] | None:
        step_ms = max(1, int(self.lhs.fps * 0.5)) * 1000 / self.lhs.fps
        distance = boundary_lhs_time - anchor_lhs_time
        direction = 1 if distance >= 0 else -1
        lhs_sample_times = [
            anchor_lhs_time + direction * step_ms * index
            for index in range(1, int(np.ceil(abs(distance) / step_ms)))
        ]
        jitter = BOUNDARY_PREDICTION_JITTER_FRAMES
        rhs_frame_ms = 1000 / self.rhs.fps
        if (
            lhs_sample_times
            and abs(slope * (boundary_lhs_time - lhs_sample_times[-1]))
            <= jitter * rhs_frame_ms
        ):
            previous = (
                lhs_sample_times[-2]
                if len(lhs_sample_times) > 1
                else anchor_lhs_time
            )
            lhs_sample_times[-1] = round((previous + boundary_lhs_time) / 2)
        samples = [
            (lhs_time, slope * lhs_time + intercept)
            for lhs_time in lhs_sample_times
        ]
        samples.append((boundary_lhs_time, boundary_rhs_time))

        lhs_samples = self._resolve_timestamp_samples(
            lhs_timestamps,
            [lhs_time for lhs_time, _ in samples],
        )
        rhs_samples = self._resolve_timestamp_samples(
            rhs_timestamps,
            [
                rhs_time + delta * rhs_frame_ms
                for _, rhs_time in samples
                for delta in range(-jitter, jitter + 1)
            ],
        )
        boundary_round = floor if direction < 0 else ceil
        lhs_samples.update(self._resolve_timestamp_samples(
            lhs_timestamps,
            [boundary_lhs_time],
            boundary_round,
        ))
        rhs_samples.update(self._resolve_timestamp_samples(
            rhs_timestamps,
            [boundary_rhs_time],
            boundary_round,
        ))
        self.comparison.prefetch(
            self.lhs,
            [image_timestamp for _, image_timestamp in lhs_samples.values()],
        )
        self.comparison.prefetch(
            self.rhs,
            [image_timestamp for _, image_timestamp in rhs_samples.values()],
        )

        best: tuple[int, int] | None = None
        gap_samples = 0
        recovery_matches = 0
        max_gap_samples = max(
            MIN_BOUNDARY_RECOVERY_MATCHES,
            round(MAX_BOUNDARY_RECOVERY_GAP_SECONDS * 1000 / step_ms),
        )
        for sample_index, (lhs_time, rhs_time) in enumerate(samples):
            lhs_sample = lhs_samples.get(lhs_time)
            rhs_sample = rhs_samples.get(rhs_time)
            if lhs_sample is None or rhs_sample is None:
                break
            if (
                gap_samples > MAX_BOUNDARY_GAP_MISSES
                and sample_index == len(samples) - 1
            ):
                # An isolated matching edge (commonly a black frame) cannot
                # prove that the divergent gap before it is shared content.
                break
            matched_pair = self._shared_content_at_prediction(
                verify_context,
                rhs_time,
                lhs_sample[1],
                rhs_samples,
            )
            if matched_pair is not None and gap_samples <= MAX_BOUNDARY_GAP_MISSES:
                best = lhs_sample[0], rhs_sample[0]
                gap_samples = 0
                recovery_matches = 0
            elif matched_pair is not None and self._is_recovery_boundary_match(
                verify_context,
                *matched_pair,
            ):
                gap_samples += 1
                recovery_matches += 1
                if recovery_matches >= MIN_BOUNDARY_RECOVERY_MATCHES:
                    self.logger.debug(
                        "Boundary verification recovered after a temporary "
                        "degradation at %dms vs %dms",
                        lhs_sample[0],
                        rhs_sample[0],
                    )
                    best = lhs_sample[0], rhs_sample[0]
                    gap_samples = 0
                    recovery_matches = 0
            else:
                gap_samples += 1
                recovery_matches = 0
            if gap_samples >= max_gap_samples:
                break
        return best

    def _shared_content_at_prediction(
        self,
        verify_context: BoundaryVerifyContext,
        rhs_time: float,
        lhs_timestamp: int,
        rhs_samples: dict[float, tuple[int, int]],
    ) -> tuple[int, int] | None:
        jitter = BOUNDARY_PREDICTION_JITTER_FRAMES
        rhs_frame_ms = 1000 / self.rhs.fps
        for delta in sorted(range(-jitter, jitter + 1), key=abs):
            candidate = rhs_samples.get(rhs_time + delta * rhs_frame_ms)
            if candidate is not None and self.comparison.boundary_content_matches(
                verify_context,
                lhs_timestamp,
                candidate[1],
            ):
                return lhs_timestamp, candidate[1]
        return None

    def _is_recovery_boundary_match(
        self,
        verify_context: BoundaryVerifyContext,
        lhs_timestamp: int,
        rhs_timestamp: int,
    ) -> bool:
        """Whether a verified pair independently proves boundary recovery.

        Shared black frames may occur again at the edge of genuinely different
        intros/outros, so they can verify an uninterrupted walk but cannot
        reconnect one after a run of mismatches.  Flat-but-lit frames are
        allowed only when their pHash independently passes the calibrated
        content cutoff; this avoids making recovery depend on encoder-specific
        entropy around the generic rich-frame threshold.
        """
        lhs_path = self.comparison.comparison_image(
            verify_context.lhs,
            lhs_timestamp,
        )
        rhs_path = self.comparison.comparison_image(
            verify_context.rhs,
            rhs_timestamp,
        )
        if lhs_path is None or rhs_path is None:
            return False
        if min(
            image_utils.image_entropy(lhs_path),
            image_utils.image_entropy(rhs_path),
        ) < frame_comparison.BLACK_FRAME_ENTROPY:
            return False
        distance = abs(
            verify_context.phash.get(lhs_path)
            - verify_context.phash.get(rhs_path)
        )
        return distance <= verify_context.cutoff

