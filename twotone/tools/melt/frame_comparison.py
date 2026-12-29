"""Frame state and image preparation shared by melt matching stages.

This module owns the representation of one matching side and all operations
that turn decoded frames into comparison-space images.  Matching and boundary
algorithms consume these facilities; they do not need to know how images are
extracted, normalized, or cached.
"""

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2 as cv
import numpy as np
from tqdm import tqdm

from ..utils import files_utils, generic_utils, image_utils, video_utils
from . import picture_geometry
from .melt_common import FrameInfo, FramesInfo
from .phash_cache import PhashCache, WINDOW_SCALES


# The adaptive pHash cutoff (median + 2*std of matched pairs) collapses to zero
# for pixel-perfect pairs.  Neighbour comparisons must still tolerate ordinary
# transfer and frame-selection noise.
MIN_PHASH_CUTOFF = 16
# Boundary-gap samples add prediction jitter to ordinary transfer noise.  The
# floor keeps degraded and differently framed transfers of one picture
# verifiable. Above this distance even unrelated crops often pass, so
# require independent geometry instead of relaxing the hash check.
MIN_BOUNDARY_GAP_PHASH_CUTOFF = 96
# Frames above this entropy contain enough texture for dependable pHash/ORB.
RICH_FRAME_ENTROPY = 3.5
# Only decisively black frames may veto a rich opposite side.  Flat-but-lit
# content can straddle the richer threshold across differently framed transfers
# and therefore falls through to pHash comparison.
BLACK_FRAME_ENTROPY = 2.0
# Extracted frames are downscaled to this width (keeping aspect ratio) before
# normalization; every matching stage shares the same source resolution.
EXTRACTION_SCALE = (960, -2)
# Comparison-space images have this height and their display aspect ratio.
NORMALIZED_HEIGHT = 256


@dataclass
class MatchingSide:
    """Run-scoped frame state and work directories for one input video."""

    path: str
    label: str
    fps: float
    duration_ms: int | None
    # Width/height of the displayed picture (sample aspect ratio applied);
    # ``None`` when the probe does not report the frame size.
    display_aspect: float | None
    all_dir: str
    boundary_dir: str
    normalized_dir: str
    boundary_comparison_dir: str
    all_frames: FramesInfo = field(default_factory=dict)
    # Comparison-space images keyed like ``all_frames``; filled as frames are
    # extracted and shared by every matching stage of the run.
    normalized_frames: FramesInfo = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        path: str,
        label: str,
        fps: float,
        duration_ms: int | None,
        working_dir: str,
        *,
        display_aspect: float | None = None,
    ) -> "MatchingSide":
        return cls(
            path=path,
            label=label,
            fps=fps,
            duration_ms=duration_ms,
            display_aspect=display_aspect,
            all_dir=os.path.join(working_dir, "all"),
            boundary_dir=os.path.join(working_dir, "boundary"),
            normalized_dir=os.path.join(working_dir, "norm"),
            boundary_comparison_dir=os.path.join(working_dir, "boundary_cmp"),
        )

    def directories(self) -> tuple[str, ...]:
        return (
            self.all_dir,
            self.boundary_dir,
            self.normalized_dir,
            self.boundary_comparison_dir,
        )


@dataclass
class VerifySide:
    """One video's comparison-image cache for boundary-gap verification."""

    source: MatchingSide
    comparison_cache: dict[int, str | None] = field(default_factory=dict)


@dataclass
class BoundaryVerifyContext:
    """Pair-calibrated comparison state for boundary-gap verification."""

    lhs: VerifySide
    rhs: VerifySide
    phash: PhashCache
    cutoff: float
    verified_overlaps: set[tuple[int, int]] = field(default_factory=set)
    check_overlap: bool = False
    allow_correlated_crop: bool = False


def extracted_path(info: FrameInfo) -> str:
    """Return an extracted frame path, failing loudly on incomplete state."""
    path = info["path"]
    if path is None:
        raise AssertionError("frame used before extraction")
    return path


def phash_distance(phash: PhashCache, lhs: FrameInfo, rhs: FrameInfo) -> int:
    """Return the perceptual-hash distance between two extracted frames."""
    return abs(phash.get(extracted_path(lhs)) - phash.get(extracted_path(rhs)))


def path_or_none(frames: FramesInfo, timestamp: int) -> str | None:
    info = frames.get(timestamp)
    return info["path"] if info else None


def with_path(info: FrameInfo, path: str) -> FrameInfo:
    result = info.copy()
    result["path"] = path
    return result


def assert_frames_extracted(frames: FramesInfo, context: str = "") -> None:
    for timestamp, info in frames.items():
        if info.get("path") is None:
            frame_id = info.get("frame_id", "?")
            raise AssertionError(
                f"Frame at {timestamp}ms (frame_id={frame_id}) has not been "
                f"extracted to disk.  This is a bug — the frame should "
                f"have been included in the extraction range.  "
                f"Context: {context}"
            )


def normalize_image(src_path: str, dst_path: str, display_aspect: float | None) -> None:
    """Bring one frame into the grayscale, border-cropped comparison space.

    The image keeps the picture geometry it is displayed with
    (*display_aspect*, or its stored shape when unknown), so frames of two
    differently framed transfers can be compared window by window.
    """
    image = cv.imread(src_path, cv.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Failed to read frame from {src_path}")
    height, width = image.shape
    dx = int(width * 0.05)
    dy = int(height * 0.05)
    image = image[dy:height - dy, dx:width - dx]
    aspect = display_aspect if display_aspect is not None else image.shape[1] / image.shape[0]
    size = (max(1, round(NORMALIZED_HEIGHT * aspect)), NORMALIZED_HEIGHT)
    image = cv.resize(image, size, interpolation=cv.INTER_AREA)
    cv.imwrite(dst_path, image)


def is_rich(frame_path: str) -> bool:
    return image_utils.image_entropy(frame_path) > RICH_FRAME_ENTROPY


def filter_low_detail(frames: FramesInfo) -> FramesInfo:
    return {
        timestamp: info
        for timestamp, info in frames.items()
        if is_rich(extracted_path(info))
    }


def frames_for_timestamps(
    timestamps: list[int],
    frames: FramesInfo,
) -> FramesInfo:
    return {
        timestamp: info
        for timestamp, info in frames.items()
        if timestamp in timestamps
    }


def calculate_cutoff(
    phash: PhashCache,
    pairs: list[tuple[int, int]],
    lhs: FramesInfo,
    rhs: FramesInfo,
) -> float:
    if not pairs:
        return MIN_PHASH_CUTOFF
    distances = [
        phash_distance(phash, lhs[lhs_timestamp], rhs[rhs_timestamp])
        for lhs_timestamp, rhs_timestamp in pairs
    ]
    values = np.array(distances)
    return float(np.median(values) + np.std(values) * 2)


def floored_phash_cutoff(cutoff: float) -> float:
    return max(cutoff, MIN_PHASH_CUTOFF)


class FrameComparison:
    """Prepare, cache, and compare frame images for a pair of inputs."""

    def __init__(
        self,
        interruption: generic_utils.InterruptibleProcess,
        logger: logging.Logger,
        lhs: MatchingSide,
        rhs: MatchingSide,
    ) -> None:
        self.verify_geometry = False
        self.interruption = interruption
        self.logger = logger
        self.lhs = lhs
        self.rhs = rhs
        # One cache serves every comparison of the run: each frame is hashed
        # once, together with its windows of the other picture geometry.
        self.phash = PhashCache(aspects=tuple(
            side.display_aspect for side in (lhs, rhs) if side.display_aspect is not None
        ))

    def extract_frames(
        self,
        video_path: str,
        output_dir: str,
        ranges: list[tuple[int, int]],
        frames: FramesInfo,
        desc: str,
    ) -> None:
        """Extract inclusive frame-id *ranges* and record paths in *frames*."""
        video_utils.extract_frames_at_ranges(
            video_path,
            output_dir,
            ranges,
            frames,
            scale=EXTRACTION_SCALE,
            format="png",
            interruption=self.interruption,
            desc=desc,
            logger=self.logger,
        )

    def normalize_frames(
        self,
        frames: FramesInfo,
        output_dir: str,
        *,
        display_aspect: float | None,
        desc: str = "Normalizing frames",
        prefix: str = "",
    ) -> FramesInfo:
        assert_frames_extracted(frames, f"normalize_frames({desc})")

        def process_frame(item: tuple[int, FrameInfo]) -> tuple[int, FrameInfo]:
            timestamp, info = item
            self.interruption.check_for_stop()
            source_path = extracted_path(info)
            _, filename, extension = files_utils.split_path(source_path)
            target_path = os.path.join(
                output_dir,
                prefix + filename + "." + extension,
            )
            normalize_image(source_path, target_path, display_aspect)
            return timestamp, with_path(info, target_path)

        with ThreadPoolExecutor() as executor:
            results_iter = executor.map(process_frame, frames.items())
            results = []
            with tqdm(
                total=len(frames),
                desc=desc,
                unit="frame",
                **generic_utils.get_tqdm_defaults(),
            ) as progress:
                for result in results_iter:
                    results.append(result)
                    progress.update(1)
        return dict(results)

    def build_boundary_verify_context(
        self,
        matching_pairs: list[tuple[int, int]],
        *,
        minimum_cutoff: int = MIN_BOUNDARY_GAP_PHASH_CUTOFF,
    ) -> BoundaryVerifyContext:
        lhs_normalized_frames = self.lhs.normalized_frames
        rhs_normalized_frames = self.rhs.normalized_frames
        lhs_side = VerifySide(self.lhs)
        rhs_side = VerifySide(self.rhs)
        phash = self.phash
        lhs_comparison: FramesInfo = {}
        rhs_comparison: FramesInfo = {}
        for lhs_timestamp, rhs_timestamp in matching_pairs:
            lhs_image = self.comparison_image(lhs_side, lhs_timestamp)
            rhs_image = self.comparison_image(rhs_side, rhs_timestamp)
            if lhs_image is None or rhs_image is None:
                continue
            lhs_comparison[lhs_timestamp] = with_path(
                lhs_normalized_frames[lhs_timestamp],
                lhs_image,
            )
            rhs_comparison[rhs_timestamp] = with_path(
                rhs_normalized_frames[rhs_timestamp],
                rhs_image,
            )

        usable_pairs = [
            (lhs_timestamp, rhs_timestamp)
            for lhs_timestamp, rhs_timestamp in matching_pairs
            if lhs_timestamp in lhs_comparison
            and rhs_timestamp in rhs_comparison
        ]
        cutoff = max(
            calculate_cutoff(
                phash,
                usable_pairs,
                lhs_comparison,
                rhs_comparison,
            ),
            minimum_cutoff,
        )
        # A moving crop can need geometric verification on either side of
        # the calibration threshold. Keep interior false-pair checks separate.
        check_overlap = minimum_cutoff == MIN_BOUNDARY_GAP_PHASH_CUTOFF
        noisy_calibration = cutoff > MIN_BOUNDARY_GAP_PHASH_CUTOFF
        if noisy_calibration:
            cutoff = minimum_cutoff
        self.logger.debug(
            "Boundary verification cutoff: %.1f (calibrated on %d matched pair(s))",
            cutoff,
            len(usable_pairs),
        )
        return BoundaryVerifyContext(
            lhs_side, rhs_side, phash, cutoff, check_overlap=check_overlap,
            allow_correlated_crop=check_overlap and noisy_calibration,
        )

    def comparison_image(
        self,
        side: VerifySide,
        timestamp: int,
    ) -> str | None:
        if timestamp in side.comparison_cache:
            return side.comparison_cache[timestamp]

        normalized_info = side.source.normalized_frames.get(timestamp)
        raw_path = None
        if normalized_info is None:
            raw_path = self.ensure_boundary_image(side.source, timestamp)

        path: str | None = None
        try:
            if normalized_info is not None:
                path = normalized_info["path"]
            elif raw_path is not None:
                path = os.path.join(
                    side.source.boundary_comparison_dir,
                    f"n_{timestamp}.png",
                )
                normalize_image(raw_path, path, side.source.display_aspect)
        except Exception as error:  # pragma: no cover - non-fatal preparation failure
            self.logger.debug(
                "Comparison image preparation failed for %dms: %s",
                timestamp,
                error,
            )
            path = None

        side.comparison_cache[timestamp] = path
        return path

    def boundary_content_matches(
        self,
        context: BoundaryVerifyContext,
        lhs_timestamp: int,
        rhs_timestamp: int,
    ) -> bool:
        lhs_path = self.comparison_image(context.lhs, lhs_timestamp)
        rhs_path = self.comparison_image(context.rhs, rhs_timestamp)
        if lhs_path is None or rhs_path is None:
            self.logger.debug(
                "Boundary gap sample %dms vs %dms: no comparison image (%s, %s)",
                lhs_timestamp,
                rhs_timestamp,
                lhs_path,
                rhs_path,
            )
            return False

        lhs_entropy = image_utils.image_entropy(lhs_path)
        rhs_entropy = image_utils.image_entropy(rhs_path)
        if lhs_entropy <= RICH_FRAME_ENTROPY and rhs_entropy <= RICH_FRAME_ENTROPY:
            return True
        if min(lhs_entropy, rhs_entropy) < BLACK_FRAME_ENTROPY:
            self.logger.debug(
                "Boundary gap sample %dms vs %dms: black vs content "
                "(entropies %.2f, %.2f)",
                lhs_timestamp,
                rhs_timestamp,
                lhs_entropy,
                rhs_entropy,
            )
            return False
        distance = abs(context.phash.get(lhs_path) - context.phash.get(rhs_path))
        self.logger.debug(
            "Boundary gap sample %dms vs %dms: phash distance %d vs cutoff %.1f",
            lhs_timestamp,
            rhs_timestamp,
            distance,
            context.cutoff,
        )
        if distance <= context.cutoff:
            return True
        # An independently verified overlap can explain a failed whole-frame
        # comparison on a moving crop. Require the strict scene hash cutoff
        # on shared pixels, never raise the calibrated boundary cutoff.
        if self.verify_geometry or context.check_overlap:
            lhs = cv.imread(lhs_path, cv.IMREAD_GRAYSCALE)
            rhs = cv.imread(rhs_path, cv.IMREAD_GRAYSCALE)
            if lhs is not None and rhs is not None:
                evidence = picture_geometry.compare(
                    picture_geometry.describe(lhs, "sift"), picture_geometry.describe(rhs, "sift"),
                )
                supported = evidence is not None and evidence.distance <= MIN_PHASH_CUTOFF
                if evidence is None and context.allow_correlated_crop and self.verify_geometry:
                    # A blurred fade may lack keypoints. Require independent
                    # agreement across a large crop on the geometry-backed
                    # long-shot path. Never use this for interior vetoes.
                    supported = self._correlated_crop(lhs, rhs)
                if supported:
                    context.verified_overlaps.add((lhs_timestamp, rhs_timestamp))
                    return True
        return False

    @staticmethod
    def _correlated_crop(lhs: np.ndarray, rhs: np.ndarray) -> bool:
        for image, template in ((lhs, rhs), (rhs, lhs)):
            for scale in WINDOW_SCALES:
                size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
                crop = cv.resize(template, size, interpolation=cv.INTER_AREA)
                if not crop.std():
                    continue
                _, score, _, (x, y) = cv.minMaxLoc(cv.matchTemplate(image, crop, cv.TM_CCOEFF_NORMED))
                if score >= 0.95:
                    return True
                # Compression noise can dominate a fade with few keypoints.
                # Recheck the same window one octave down. A common sky or
                # brightness gradient alone must not establish a match.
                window = image[y:y + size[1], x:x + size[0]]
                small = cv.pyrDown(crop).astype(np.float32)
                other = cv.pyrDown(window).astype(np.float32)
                if not small.std() or cv.matchTemplate(other, small, cv.TM_CCOEFF_NORMED)[0, 0] < 0.95:
                    continue
                detail = small - cv.GaussianBlur(small, (0, 0), 4)
                reference = other - cv.GaussianBlur(other, (0, 0), 4)
                if detail.std() and cv.matchTemplate(reference, detail, cv.TM_CCOEFF_NORMED)[0, 0] >= 0.5:
                    return True
        return False

    def prefetch(self, side: MatchingSide, timestamps: list[int]) -> None:
        """Extract the not-yet-extracted frames of *side* at *timestamps*."""
        frames = side.all_frames
        missing = sorted({
            int(frames[timestamp]["frame_id"])
            for timestamp in timestamps
            if timestamp in frames and not frames[timestamp].get("path")
        })
        if not missing:
            return
        self.extract_frames(
            side.path,
            side.boundary_dir,
            [(frame_id, frame_id) for frame_id in missing],
            frames,
            "Verifying boundary gap",
        )

    def ensure_boundary_image(
        self,
        side: MatchingSide,
        timestamp: int,
    ) -> str | None:
        frames = side.all_frames
        info = frames.get(timestamp)
        if info is None:
            return None
        if info.get("path"):
            return info["path"]
        frame_id = int(info["frame_id"])
        self.extract_frames(
            side.path,
            side.boundary_dir,
            [(frame_id, frame_id)],
            frames,
            "Verifying boundary frame",
        )
        return path_or_none(frames, timestamp)
