import logging
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from tqdm import tqdm

from ..tool import ToolRuntimeContext
from ..utils import (
    files_utils,
    generic_utils,
    language_utils,
    media_analysis,
    video_utils,
)
from .attachments_picker import AttachmentsPicker
from .duplicates_source import DuplicatesSource
from .melt_common import (
    AttachmentRef,
    AudioStreamRef,
    MeltInputFiles,
    StreamType,
    SubtitleStreamRef,
    VideoStreamRef,
    _is_length_mismatch,
    content_video_tracks,
    find_track,
    stream_short_details,
)
from .melt_plan import MeltGroupPlan, MeltTitlePlan
from .pair_matcher import PairMatcher
from .streams_picker import StreamsPicker
from .track_timeline import TrackTimeline


class UnsupportedMeltInputError(RuntimeError):
    """Raised when an input group contains an element Melt cannot model yet."""


@dataclass(frozen=True)
class AlignmentRequirement:
    path: str
    issue: str


class MeltAnalyzer:
    def __init__(
        self,
        logger: logging.Logger,
        duplicates_source: DuplicatesSource,
        context: ToolRuntimeContext,
        allow_video_timeline_mismatch: bool,
    ) -> None:
        self.logger = logger
        self.duplicates_source = duplicates_source
        self.workspace = context.workspace
        self.allow_video_timeline_mismatch = allow_video_timeline_mismatch
        self.media_analysis = context.media_analysis
        self._timeline_identity_cache: dict[tuple[str, str], bool] = {}

    def analyze_duplicates(
        self,
        duplicates: dict[str, list[str]],
        *,
        display_roots: tuple[str, ...] = (),
    ) -> list[MeltTitlePlan]:
        if display_roots:
            self.logger.info("Input sources:")
            for input_id, display_root in enumerate(display_roots, start=1):
                self.logger.info("  input #%d: %s", input_id, display_root)

        base_plan = self._prepare_duplicates_set(duplicates, display_roots)

        analysis_plan: list[MeltTitlePlan] = []
        for item in tqdm(base_plan, desc="Titles", unit="title", **generic_utils.get_tqdm_defaults()):
            title = item.title
            groups = item.groups

            analyzed_groups: list[MeltGroupPlan] = []
            skipped_groups: list[MeltGroupPlan] = []
            groups_iter: Iterable[MeltGroupPlan]
            if len(groups) > 1:
                groups_iter = tqdm(
                    groups,
                    desc="Episodes",
                    unit="episode",
                    position=1,
                    **generic_utils.get_tqdm_defaults(),
                )
            else:
                groups_iter = groups

            for group_index, group in enumerate(groups_iter, start=1):
                self._log_group_inputs(
                    title,
                    group.input_files,
                    episode_number=group_index if len(groups) > 1 else None,
                )

                # analysis for group
                try:
                    analyzed_group, issue = self._analyze_group(
                        group,
                        title=title,
                        episode_number=group_index,
                        episode_count=len(groups),
                    )
                except UnsupportedMeltInputError as err:
                    analyzed_group = None
                    issue = str(err)

                if analyzed_group is None:
                    self._log_group_issue(issue or "Unknown issue.")
                    skipped_groups.append(
                        replace(group, issue=issue or "Unknown issue."),
                    )
                else:
                    analyzed_groups.append(analyzed_group)

            analysis_plan.append(MeltTitlePlan(
                title=title,
                groups=tuple(analyzed_groups),
                skipped_groups=tuple(skipped_groups),
            ))

        return analysis_plan

    @staticmethod
    def _pick_track_by_tid(streams: Sequence[dict[str, Any]], tid: int) -> dict[str, Any]:
        track = find_track(streams, tid)
        if track is None:
            raise RuntimeError(f"Track #{tid} not found.")
        return track

    @staticmethod
    def _pick_primary_video_track(streams: Sequence[dict[str, Any]], file_id: int) -> dict[str, Any]:
        tracks = content_video_tracks(streams)
        if not tracks:
            raise RuntimeError(f"No video track found in file #{file_id}.")
        return tracks[0]

    def _print_file_details(self, file: str, details: dict[str, Any], ids: dict[str, int]) -> None:
        def formatter(key: str, value: Any) -> str:
            if key == "fps":
                try:
                    fps = generic_utils.fps_str_to_float(str(value))
                    return f"{fps:.3f}"
                except Exception:
                    return str(value)
            if key == "length":
                return generic_utils.ms_to_time(value) if value else "-"
            return str(value) if value else "-"

        def show(key: str) -> bool:
            return key != "tid"

        file_id = ids[file]
        self.logger.debug("File #%s details:", file_id)
        tracks = details["tracks"]
        attachments = details["attachments"]

        for stream_type, streams in tracks.items():
            self.logger.debug("  %s: %d track(s)", stream_type, len(streams))
            for stream in streams:
                lang_name = language_utils.language_name(stream.get("language"))
                short = stream_short_details(stream_type, stream)

                info = lang_name
                if short:
                    info += f" ({short})"

                sid = stream.get("tid")
                self.logger.debug("    #%s: %s", sid, info)

        for attachment in attachments:
            file_name = attachment["file_name"]
            self.logger.debug("  attachment: %s", file_name)

        # more details for debug
        for stream_type, streams in tracks.items():
            self.logger.debug("\t%s:", stream_type)

            for stream in streams:
                sid = stream.get("tid")
                self.logger.debug("\t#%s:", sid)
                for key, value in stream.items():
                    if show(key):
                        key_title = key + ":"
                        self.logger.debug("\t\t%-16s%s", key_title, formatter(key, value))

    def _print_streams_details(
        self,
        ids: dict[str, int],
        all_streams: Iterable[
            tuple[StreamType, Iterable[VideoStreamRef | AudioStreamRef | SubtitleStreamRef]]
        ],
        tracks: dict[str, dict],
    ) -> None:
        for stype, type_stream in all_streams:
            for stream in type_stream:
                path = stream.path
                tid = stream.mkvmerge_track_id
                language = language_utils.language_name(stream.language)

                stream_details = None
                track_infos = tracks.get(path, {}).get(stype, [])
                for info in track_infos:
                    if info.get("tid") == tid:
                        stream_details = stream_short_details(stype, info)
                        break

                extra = f" ({stream_details})" if stream_details else ""

                file_id = ids[path]
                self.logger.debug("%s track #%s: %s from file #%s%s", stype, tid, language, file_id, extra)

    def _print_attachments_details(self, ids: dict[str, int], all_attachments: Iterable[AttachmentRef]) -> None:
        for stream in all_attachments:
            path = stream.path
            tid = stream.mkvmerge_attachment_id

            file_id = ids[path]
            self.logger.debug("Attachment ID #%s from file #%s", tid, file_id)

    @staticmethod
    def _validate_supported_elements(raw_details: dict[str, dict[str, Any]], ids: dict[str, int]) -> None:
        thumbnails: list[tuple[str, str]] = []

        for path, details in raw_details.items():
            for track in details.get("tracks", []):
                track_type = track.get("type")
                if track_type not in ("video", "audio", "subtitle", "subtitles"):
                    raise UnsupportedMeltInputError(
                        f"File #{ids[path]} contains unsupported track type '{track_type}' (not supported yet)."
                    )

            for attachment in details.get("attachments", []):
                file_name = attachment.get("file_name", f"attachment #{attachment.get('id', '?')}")
                content_type = attachment.get("content_type")
                if isinstance(content_type, str) and content_type.startswith("image/"):
                    thumbnails.append((path, file_name))
                else:
                    raise UnsupportedMeltInputError(
                        f"File #{ids[path]} contains unsupported attachment '{file_name}' "
                        f"with content type '{content_type}' (not supported yet)."
                    )

        if len(thumbnails) > 1:
            locations = ", ".join(f"'{name}' from file #{ids[path]}" for path, name in thumbnails)
            raise UnsupportedMeltInputError(
                f"Melt input group contains {len(thumbnails)} thumbnails, which are not supported yet; "
                f"at most one thumbnail is supported: {locations}"
            )

    def _probe_inputs(self, files: Sequence[str], ids: dict[str, int]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        raw_details = {
            file: video_utils.get_video_full_info_mkvmerge(file, logger=self.logger)
            for file in files
        }
        self._validate_supported_elements(raw_details, ids)

        probes: dict[str, media_analysis.MediaProbeResult] = {}
        for file in files:
            probe = self.media_analysis.probe(file)
            if probe.error is not None:
                raise RuntimeError(probe.error)
            probes[file] = probe
        details_full = {
            file: video_utils.normalize_mkvmerge_data(
                raw_details[file],
                probe_info=probes[file].data,
                logger=self.logger,
            )
            for file in files
        }
        for file, details in details_full.items():
            details["chapters"] = raw_details[file].get("chapters", [])
            primary = probes[file].primary_video_track
            for track in details["tracks"].get("video", []):
                if primary and primary.get("length") and track.get("ffprobe_stream_index") == primary["tid"]:
                    track["length"] = primary["length"]
        attachments = {file: info["attachments"] for file, info in details_full.items()}
        tracks = {file: info["tracks"] for file, info in details_full.items()}
        return details_full, attachments, tracks

    def _prepare_duplicates_set(
        self,
        duplicates: dict[str, list[str]],
        display_roots: tuple[str, ...] = (),
    ) -> list[MeltTitlePlan]:
        """Prepare groups of duplicate files and output names per title."""
        def process_entries(entries: list[str]) -> list[tuple[list[str], str]]:
            # Returns list of: (group of duplicates, output base name)

            def file_without_ext(path: str) -> str:
                dir, name, _ = files_utils.split_path(path)
                return os.path.join(dir, name)

            def collect_media_files(dir_path: str) -> list[str]:
                media_files = video_utils.collect_video_files(dir_path, self.duplicates_source.interruption)
                media_files.sort()
                return media_files

            if all(os.path.isdir(p) for p in entries):
                dirs = entries

                if len(dirs) == 1:
                    # Special case: single dir → treat all files as one group of duplicates
                    dir_path = dirs[0]
                    media_files = collect_media_files(dir_path)
                    output_name = file_without_ext(os.path.relpath(media_files[0], dir_path)) if media_files else "output"
                    return [(media_files, output_name)]

                # Multiple dirs → group matching files by position
                files_per_dir = []
                for dir_path in dirs:
                    files_per_dir.append(collect_media_files(dir_path))

                lengths = [len(files) for files in files_per_dir]
                if len(set(lengths)) != 1:
                    raise RuntimeError(f"Input directories have different counts of video files: {lengths}")

                sorted_file_lists = [list(entry) for entry in zip(*files_per_dir)]
                first_file_fullnames = [os.path.relpath(path[0], dirs[0]) for path in sorted_file_lists]
                first_file_names = [file_without_ext(path) for path in first_file_fullnames]

                return [(files_group, output_name) for files_group, output_name in zip(sorted_file_lists, first_file_names)]

            else:
                # List of individual files
                first_file_fullname = os.path.basename(entries[0])
                first_file_name = Path(first_file_fullname).stem
                return [(entries, first_file_name)]

        plan: list[MeltTitlePlan] = []
        for title, entries in duplicates.items():
            files_groups = process_entries(entries)
            plan.append(MeltTitlePlan(
                title=title,
                groups=tuple(
                    MeltGroupPlan(
                        input_files=MeltInputFiles(files, display_roots),
                        output_name=output_name,
                    )
                    for files, output_name in files_groups
                ),
            ))

        return plan

    @staticmethod
    def _has_chapters(details: dict[str, Any]) -> bool:
        return bool(details.get("chapters", []))

    def _pick_chapter_source(
        self,
        files_details: dict[str, dict[str, Any]],
        tracks: dict[str, Any],
        video_streams: Sequence[VideoStreamRef],
        ids: dict[str, int],
    ) -> str | None:
        """Pick chapters only when their source timeline already matches base video."""
        base_video = video_streams[0]
        base_path = base_video.path
        if self._has_chapters(files_details[base_path]):
            return base_path

        base_track = self._pick_track_by_tid(
            tracks[base_path]["video"], base_video.mkvmerge_track_id,
        )
        base_length = base_track.get("length")
        for path, details in files_details.items():
            if path == base_path or not self._has_chapters(details):
                continue

            file_id = ids[path]
            source_track = self._pick_primary_video_track(tracks[path]["video"], file_id)
            if source_track.get("length") == base_length:
                if self._videos_have_identical_timeline(
                    base_path,
                    path,
                    ids[base_path],
                    file_id,
                ):
                    return path

                self.logger.debug(
                    "Not copying chapters from file #%d because its video content differs from the base video.",
                    file_id,
                )
                continue

            self.logger.debug(
                "Not copying chapters from file #%d because its video length differs from the base video.",
                file_id,
            )

        return None

    def _videos_have_identical_timeline(
        self,
        base_path: str,
        source_path: str,
        base_file_id: int,
        source_file_id: int,
    ) -> bool:
        key = (base_path, source_path)
        if key in self._timeline_identity_cache:
            return self._timeline_identity_cache[key]

        with self.workspace.scoped_dir("equal_length_content") as matching_wd:
            matcher = PairMatcher(
                self.duplicates_source.interruption,
                matching_wd,
                base_path,
                source_path,
                self.logger.getChild("PairMatcher"),
                lhs_label=f"#{base_file_id}",
                rhs_label=f"#{source_file_id}",
                media_analysis_session=self.media_analysis,
            )
            result = matcher.has_identical_timeline_content()

        self._timeline_identity_cache[key] = result
        return result

    def _log_group_inputs(
        self,
        title: str,
        input_files: MeltInputFiles,
        *,
        episode_number: int | None = None,
    ) -> None:
        if episode_number is not None:
            self.logger.info(
                "Title %s, episode #%d: input files:",
                title,
                episode_number,
            )
        else:
            self.logger.info("Title %s: input files:", title)
        input_files.render(self.logger, prefix="  ")

    def _log_group_issue(self, issue: str) -> None:
        self.logger.warning("%s", issue)

    def _find_alignment_requirements(
        self,
        tracks: dict[str, Any],
        ids: dict[str, int],
        video_streams: list[VideoStreamRef],
        audio_streams: list[AudioStreamRef],
        subtitle_streams: list[SubtitleStreamRef],
    ) -> list[AlignmentRequirement]:
        stream_paths = {stream.path for stream in (video_streams + audio_streams + subtitle_streams)}

        if len(stream_paths) <= 1:
            return []

        base_path = video_streams[0].path
        base_file_id = ids[base_path]
        base_length = self._pick_primary_video_track(tracks[base_path]["video"], base_file_id).get("length")
        requirements: list[AlignmentRequirement] = []

        for path in sorted(stream_paths - {base_path}, key=ids.__getitem__):
            file_id = ids[path]
            length = self._pick_primary_video_track(tracks[path]["video"], file_id).get("length")

            if base_length is None or length is None:
                self.logger.info(
                    "Video alignment precheck skipped for file #%d -> base "
                    "video #%d because a video duration is unavailable.",
                    file_id,
                    base_file_id,
                )
                issue = None
            elif _is_length_mismatch(base_length, length):
                self.logger.info(
                    "Video alignment required: file #%d -> base video #%d; "
                    "durations differ (%s vs %s).",
                    file_id,
                    base_file_id,
                    generic_utils.ms_to_time(length),
                    generic_utils.ms_to_time(base_length),
                )
                issue = f"Video length mismatch between #{file_id} and #{base_file_id} (use --allow-video-timeline-mismatch)."
            else:
                if self._videos_have_identical_timeline(
                    base_path,
                    path,
                    base_file_id,
                    file_id,
                ):
                    self.logger.info(
                        "Video alignment not required: file #%d matches base "
                        "video #%d at sampled timestamps.",
                        file_id,
                        base_file_id,
                    )
                    issue = None
                else:
                    self.logger.info(
                        "Video alignment required: file #%d -> base video #%d; "
                        "the equal-duration sample check did not confirm "
                        "identical timelines.",
                        file_id,
                        base_file_id,
                    )
                    issue = f"Video content mismatch between #{file_id} and #{base_file_id} (use --allow-video-timeline-mismatch)."

            if issue is not None:
                requirements.append(AlignmentRequirement(path, issue))

        return requirements

    def _matching_request(
        self,
        path: str,
        file_id: int,
        *,
        context: str | None = None,
        input_id: int | None = None,
    ) -> media_analysis.MediaAnalysisRequest:
        source_label = (
            f"input #{input_id}" if input_id is not None else f"file #{file_id}"
        )
        label = f"{context} — {source_label}" if context is not None else source_label
        return media_analysis.MediaAnalysisRequest(
            path=path,
            label=label,
            features=media_analysis.MediaAnalysisFeature.MATCHING,
        )

    def _analyze_group(
        self,
        group: MeltGroupPlan,
        *,
        title: str | None = None,
        episode_number: int | None = None,
        episode_count: int | None = None,
    ) -> tuple[MeltGroupPlan | None, str | None]:
        files = group.input_files.paths
        ids = group.input_files.ids
        # Probe inputs and print details
        details_full, attachments, tracks = self._probe_inputs(files, ids)
        for file, file_details in details_full.items():
            self._print_file_details(file, file_details, ids)

        # Pick streams
        try:
            video_streams, audio_streams, subtitle_streams = StreamsPicker(
                self.logger,
                self.duplicates_source,
            ).pick_streams(tracks, ids)
        except RuntimeError as err:
            self.logger.debug(err)
            return None, str(err)

        if not video_streams:
            self.logger.debug("No video streams found.")
            return None, "No video streams found."

        requirements = self._find_alignment_requirements(tracks, ids, video_streams, audio_streams, subtitle_streams)
        alignment_paths = {requirement.path for requirement in requirements}

        if requirements:
            if self.allow_video_timeline_mismatch:
                matching_paths = [video_streams[0].path] + [requirement.path for requirement in requirements]
                if title is not None and episode_number is not None and episode_count is not None:
                    if episode_count > 1:
                        matching_context = f"{title} — episode #{episode_number}"
                    else:
                        matching_context = title
                else:
                    matching_context = None
                media_analysis_requests = [
                    self._matching_request(
                        path,
                        ids[path],
                        context=matching_context,
                        input_id=group.input_files.input_id_for(path),
                    )
                    for path in matching_paths
                ]
                base_file_id = ids[video_streams[0].path]
                for requirement in requirements:
                    self.logger.info(
                        "Full content matching is required during processing: "
                        "file #%d -> base video #%d.",
                        ids[requirement.path],
                        base_file_id,
                    )
                    self.logger.debug(
                        "%s Continuing due to allow-video-timeline-mismatch; full content matching runs during processing.",
                        requirement.issue,
                    )
            else:
                return None, "\n".join(requirement.issue for requirement in requirements)
        else:
            media_analysis_requests = []

        chapter_source = self._pick_chapter_source(details_full, tracks, video_streams, ids)

        # Attachments picking
        picked_attachments = AttachmentsPicker().pick_attachments(attachments)
        audio_prod_lang = cast(
            str | None,
            self.duplicates_source.get_metadata_for(video_streams[0].path).get(
                "audio_prod_lang",
            ),
        )

        # Present proposed output
        self.logger.debug("Streams used to create output video file:")
        self._print_streams_details(
            ids,
            (
                ("video", video_streams),
                ("audio", audio_streams),
                ("subtitle", subtitle_streams),
            ),
            tracks,
        )
        self._print_attachments_details(ids, picked_attachments)

        timeline = TrackTimeline(self.workspace, self.logger, self.media_analysis)
        timeline.set_input_file_ids(ids)
        preparation = timeline.plan_preparation(
            video_streams, audio_streams, subtitle_streams, alignment_paths, chapter_source,
        )
        # Prepare plan entity
        return replace(
            group,
            preparation=preparation,
            video_streams=tuple(video_streams),
            audio_streams=tuple(audio_streams),
            subtitle_streams=tuple(subtitle_streams),
            attachments=tuple(picked_attachments),
            chapter_source=chapter_source,
            audio_prod_lang=audio_prod_lang,
            files_details=details_full,
            alignment_paths=tuple(sorted(alignment_paths)),
            media_analysis_requests=tuple(media_analysis_requests),
        ), None
