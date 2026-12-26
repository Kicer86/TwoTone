"""Text-subtitle extraction and transformation for melt alignment."""

import logging
import os
import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import pysubs2

from ..utils import files_utils, process_utils, subtitles_utils, video_utils
from . import matching_analysis
from .melt_common import SubtitleStreamRef, file_tracks, find_track
from .pair_matcher import SegmentsMappingResult
from .regional_placement import PlacementPlan
from .track_timeline import mkvmerge_preserves_start


class SubtitleAlignment:
    """Validate, extract, retime, and serialize one subtitle track."""

    def __init__(self, workspace: files_utils.Workspace, logger: logging.Logger) -> None:
        self.workspace = workspace
        self.logger = logger

    @staticmethod
    def track_details(
        stream: SubtitleStreamRef,
        files_details: Mapping[str, Any],
    ) -> dict[str, Any]:
        return find_track(
            file_tracks(files_details, stream.path, "subtitle"),
            stream.mkvmerge_track_id,
        ) or {}

    @staticmethod
    def validate_text_track(
        subtitle_stream: SubtitleStreamRef,
        file_ids: Mapping[str, int],
        files_details: Mapping[str, Any],
    ) -> tuple[dict[str, Any], str, str]:
        details = SubtitleAlignment.track_details(subtitle_stream, files_details)
        subtitle_format = str(details.get("format") or details.get("codec") or "unknown")
        normalized_format = subtitle_format.lower()
        image_format_markers = ("pgs", "vobsub", "dvd_subtitle", "dvb_subtitle")
        description = (
            f"subtitle track #{subtitle_stream.mkvmerge_track_id} "
            f"from file #{file_ids[subtitle_stream.path]}"
        )
        if any(marker in normalized_format for marker in image_format_markers):
            raise RuntimeError(
                f"Cannot align {description}: image-based subtitle format "
                f"'{subtitle_format}' is not supported."
            )
        return details, subtitle_format, description

    @staticmethod
    def map_timestamp(
        timestamp_ms: int,
        mapping: Sequence[tuple[int, int]],
    ) -> int:
        """Map a source timestamp along the line through the outermost anchors."""
        if len(mapping) < 2:
            raise RuntimeError("Subtitle timeline mapping needs at least two anchors.")

        lhs_start, rhs_start = mapping[0]
        lhs_end, rhs_end = mapping[-1]

        rhs_span = rhs_end - rhs_start
        if rhs_span <= 0:
            raise RuntimeError("Subtitle timeline mapping is not strictly monotonic.")
        lhs_span = lhs_end - lhs_start
        return round(lhs_start + (timestamp_ms - rhs_start) * lhs_span / rhs_span)

    @classmethod
    def retime_content(
        cls,
        content: pysubs2.SSAFile,
        matching: SegmentsMappingResult,
        *,
        source_mapping_to_video_ms: int,
        output_mapping_to_video_ms: int,
        source_description: str,
        placement: PlacementPlan | None = None,
    ) -> None:
        if placement is not None:
            cls._retime_regions(content, placement, source_mapping_to_video_ms,
                                output_mapping_to_video_ms, source_description)
            return
        mapping = matching_analysis.strict_mapping(matching.mapping)
        if len(mapping) < 2:
            raise RuntimeError(
                f"Cannot align {source_description}: fewer than two monotonic mapping anchors."
            )

        first_rhs = mapping[0][1]
        last_rhs = mapping[-1][1]
        frame_ms = 1000 / matching.rhs_fps
        edge_tolerance_ms = round(matching_analysis.MAX_BOUNDARY_ERROR_FRAMES * frame_ms)
        rhs_span = matching.rhs_frame_span
        accepted_start = first_rhs
        accepted_end = last_rhs
        if rhs_span is not None:
            if first_rhs - rhs_span.first_ms <= edge_tolerance_ms:
                accepted_start = rhs_span.first_ms
            if rhs_span.last_ms - last_rhs <= edge_tolerance_ms:
                accepted_end = round(rhs_span.last_ms + frame_ms)

        for index, event in enumerate(content, start=1):
            source_start = event.start - source_mapping_to_video_ms
            source_end = event.end - source_mapping_to_video_ms
            if source_start < accepted_start or source_end > accepted_end:
                raise RuntimeError(
                    f"Cannot align {source_description}: subtitle event #{index} "
                    f"({event.start}-{event.end} ms) extends beyond verified shared content "
                    f"({accepted_start + source_mapping_to_video_ms}-"
                    f"{accepted_end + source_mapping_to_video_ms} ms)."
                )

            mapped_start = cls.map_timestamp(
                min(max(source_start, first_rhs), last_rhs),
                mapping,
            )
            mapped_end = cls.map_timestamp(
                min(max(source_end, first_rhs), last_rhs),
                mapping,
            )
            event.start = mapped_start + output_mapping_to_video_ms
            event.end = mapped_end + output_mapping_to_video_ms
            if event.end <= event.start:
                raise RuntimeError(
                    f"Cannot align {source_description}: subtitle event #{index} "
                    "has no positive duration after retiming."
                )

    @staticmethod
    def _retime_regions(
        content: pysubs2.SSAFile, plan: PlacementPlan, source_bias: int, output_bias: int, description: str,
    ) -> None:
        """Intersect cues with shared intervals. Never display text over a base gap.

        Comments are never shown, so they carry no timing worth aligning.
        """
        events = []
        for index, event in enumerate(content, 1):
            if event.is_comment:
                continue
            start, end = Fraction(event.start - source_bias), Fraction(event.end - source_bias)
            for region in plan.regions:
                first = max(start, region.source_start)
                last = min(end, region.source_end)
                if last <= first:
                    continue
                was_cut = first != start or last != end
                if (was_cut or plan.tempo != 1) and (
                    event.effect or re.search(r"\\(?:[kK]|move|fad|t\()", event.text)
                ):
                    raise RuntimeError(f"Cannot split or scale timed effects in {description} event #{index}.")
                cue = event.copy()
                cue.start = round(plan.to_base(region, first)) + output_bias
                cue.end = round(plan.to_base(region, last)) + output_bias
                # ASS stores centiseconds. A cut can leave a fragment too
                # short to store or see, but a whole cue must not vanish.
                vanishes = (cue.end + 5) // 10 <= (cue.start + 5) // 10
                if vanishes and was_cut:
                    continue
                if cue.start < 0 or vanishes:
                    raise RuntimeError(f"Cannot represent {description} event #{index} after splitting.")
                events.append(cue)
        if not events:
            raise RuntimeError(f"Cannot align {description}: no cues remain in shared content.")
        content.events = sorted(events, key=lambda cue: cue.start)

    def align(
        self,
        subtitle_stream: SubtitleStreamRef,
        matching: SegmentsMappingResult,
        *,
        details: dict[str, Any],
        subtitle_format: str,
        description: str,
        source_mapping_to_video_ms: int,
        output_mapping_to_video_ms: int,
        placement: PlacementPlan | None = None,
    ) -> tuple[SubtitleStreamRef, dict[str, Any]]:
        if mkvmerge_preserves_start(subtitle_stream.path):
            extracted_base = self.workspace.unique_file("subtitle_source")
            extracted = video_utils.extract_subtitle_to_temp(
                subtitle_stream.path,
                [subtitle_stream.mkvmerge_track_id],
                extracted_base,
                logger=self.logger,
            ).get(subtitle_stream.mkvmerge_track_id)
        else:
            extracted = self.workspace.unique_file("subtitle_source", "ass")
            process_utils.raise_on_error(
                process_utils.start_process(
                    "ffmpeg",
                    [
                        # Retime source-clock cues, as with mkvextract.
                        "-y", "-copyts",
                        "-i", subtitle_stream.path,
                        "-map", f"0:{subtitle_stream.ffprobe_stream_index}",
                        "-c:s", "ass",
                        extracted,
                    ],
                    logger=self.logger,
                )
            )
        if extracted is None or not os.path.exists(extracted):
            raise RuntimeError(f"Cannot align {description}: subtitle extraction failed.")

        content = subtitles_utils.open_subtitle_file(extracted, logger=self.logger)
        if content is None:
            raise RuntimeError(
                f"Cannot align {description}: extracted format '{subtitle_format}' "
                "cannot be parsed as text subtitles."
            )

        self.retime_content(
            content,
            matching,
            source_mapping_to_video_ms=source_mapping_to_video_ms,
            output_mapping_to_video_ms=output_mapping_to_video_ms,
            source_description=description,
            placement=placement,
        )
        output_path = self.workspace.unique_file("aligned_subtitle", "ass")
        content.save(output_path, format_="ass", encoding="utf-8")
        return (
            SubtitleStreamRef(output_path, 0, 0, subtitle_stream.language),
            details,
        )
