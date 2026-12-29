"""Content-aware boundary algorithms for melt frame mappings."""

import logging
from bisect import bisect_left, bisect_right
from math import ceil, floor

import numpy as np

from ..utils import image_utils
from . import frame_comparison, matching_analysis, video_timeline
from .frame_comparison import BoundaryVerifyContext, FrameComparison, MatchingSide
from .ordered_matching import Pair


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
        # Predicted placement -> actual decoded pictures, including jitter
        # corrections and held images. Never feed these back into the fit.
        self.support: dict[Pair, Pair] = {}

    def extrapolate_and_verify_global_linear(
        self,
        matching_pairs: list[tuple[int, int]],
        *,
        outer_edge: str | None = None,
        prediction: tuple[float, float] | None = None,
    ) -> list[tuple[int, int]]:
        """Extend certified global-linear pairs only through verified content.

        Callers pass pairs that already passed global-linear certification.
        The boundary predictor is fitted to these pairs' observed timestamps.
        A supplied *prediction* is authoritative: its overlap is never snapped
        to both video edges, because lengths may differ by a few pictures.
        """
        self.support.clear()
        result = sorted(matching_pairs)
        if len(result) < 2:
            return result

        verify_context = self.comparison.build_boundary_verify_context(
            matching_pairs,
        )
        snap = prediction is None
        if prediction is None:
            prediction = matching_analysis.timestamp_predictor(result)
        if prediction is None:
            return result
        slope, intercept = prediction

        lhs_timestamps = sorted(self.lhs.all_frames)
        rhs_timestamps = sorted(self.rhs.all_frames)
        lhs_snap_tolerance_ms = 4 * 1000 / self.lhs.fps
        rhs_snap_tolerance_ms = 4 * 1000 / self.rhs.fps

        for edge, lhs_edge, rhs_edge, inward in (
            ("start", lhs_timestamps[0], rhs_timestamps[0], max),
            ("end", lhs_timestamps[-1], rhs_timestamps[-1], min),
        ):
            if outer_edge is not None and edge != outer_edge:
                continue
            # Project the video-edge overlap through the predictor; a small
            # residual at both edges maps the boundary edge-to-edge.
            lhs_time = inward(lhs_edge, (rhs_edge - intercept) / slope)
            rhs_time = slope * lhs_time + intercept
            if (
                snap
                and abs(lhs_time - lhs_edge) <= lhs_snap_tolerance_ms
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
        lhs_sample = video_timeline.resolve_samples(
            lhs_timestamps,
            [lhs_time],
        ).get(lhs_time)
        rhs_sample = video_timeline.resolve_samples(
            rhs_timestamps,
            [rhs_time],
        ).get(rhs_time)
        if lhs_sample is None or rhs_sample is None:
            return
        lhs_timestamp, rhs_timestamp = lhs_sample.presentation_ms, rhs_sample.presentation_ms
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

        # A rate conversion can drop the predicted image on either side.
        # Move only one image at a time within the same jitter limit. At
        # the actual edge always verify the predicted base image itself.
        deltas = sorted(range(-jitter, jitter + 1), key=abs)
        probes = []
        lhs_frame_ms = 1000 / self.lhs.fps
        for index, (l, r) in enumerate(samples):
            positions = [(l, r + delta * rhs_frame_ms) for delta in deltas]
            if self.comparison.verify_geometry and index < len(samples) - 1:
                positions.extend((l + delta * lhs_frame_ms, r) for delta in deltas if delta)
            probes.append(positions)

        lhs_samples = video_timeline.resolve_samples(
            lhs_timestamps, (l for positions in probes for l, _ in positions),
        )
        rhs_samples = video_timeline.resolve_samples(
            rhs_timestamps, (r for positions in probes for _, r in positions),
        )
        boundary_round = floor if direction < 0 else ceil
        lhs_samples.update(video_timeline.resolve_samples(
            lhs_timestamps,
            [boundary_lhs_time],
            boundary_round,
        ))
        rhs_samples.update(video_timeline.resolve_samples(
            rhs_timestamps,
            [boundary_rhs_time],
            boundary_round,
        ))
        self.comparison.prefetch(
            self.lhs,
            [sample.image_ms for sample in lhs_samples.values()],
        )
        self.comparison.prefetch(
            self.rhs,
            [sample.image_ms for sample in rhs_samples.values()],
        )

        best: Pair | None = None
        evidence = None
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
                verify_context, probes[sample_index], lhs_samples, rhs_samples,
            )
            if matched_pair is not None and gap_samples <= MAX_BOUNDARY_GAP_MISSES:
                best = lhs_sample.presentation_ms, rhs_sample.presentation_ms
                evidence = matched_pair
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
                        lhs_sample.presentation_ms,
                        rhs_sample.presentation_ms,
                    )
                    best = lhs_sample.presentation_ms, rhs_sample.presentation_ms
                    evidence = matched_pair
                    gap_samples = 0
                    recovery_matches = 0
            else:
                gap_samples += 1
                recovery_matches = 0
            if gap_samples >= max_gap_samples:
                break
        if best and evidence:
            self.support[best] = evidence

        # The coarse walk can stop half a second inside the shared shot.
        # Inspect consecutive starts from its trusted side up to the first
        # failed probe. Never bridge a miss in this final short sweep.
        start = best[0] if best else anchor_lhs_time
        if verify_context and abs(boundary_lhs_time - start) > lhs_frame_ms:
            if direction > 0:
                i = bisect_right(lhs_timestamps, start)
                times = lhs_timestamps[i:i + 24]
            else:
                i = bisect_left(lhs_timestamps, start)
                times = lhs_timestamps[max(0, i - 24):i][::-1]
            times = [t for t in times if abs(t - start) <= step_ms and direction * (boundary_lhs_time - t) >= 0]
            pairs = [(t, matching_analysis.snap_to_nearest_frame(rhs_timestamps, round(slope * t + intercept)))
                     for t in times]
            self.comparison.prefetch(self.lhs, times)
            self.comparison.prefetch(self.rhs, [r for _, r in pairs])
            for l, r in pairs:
                if abs(r - slope * l - intercept) > rhs_frame_ms:
                    break
                if not self.comparison.boundary_content_matches(verify_context, l, r):
                    break
                if not self._is_recovery_boundary_match(verify_context, l, r):
                    break
                best = (l, r)
                self.support[best] = best
        return best

    def _shared_content_at_prediction(
        self,
        verify_context: BoundaryVerifyContext,
        positions: list[tuple[float, float]],
        lhs_samples: dict[float, video_timeline.PresentationSample],
        rhs_samples: dict[float, video_timeline.PresentationSample],
    ) -> tuple[int, int] | None:
        for left, right in positions:
            lhs = lhs_samples.get(left)
            rhs = rhs_samples.get(right)
            if lhs and rhs and self.comparison.boundary_content_matches(verify_context, lhs.image_ms, rhs.image_ms):
                return lhs.image_ms, rhs.image_ms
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
        return distance <= verify_context.cutoff or (lhs_timestamp, rhs_timestamp) in verify_context.verified_overlaps
