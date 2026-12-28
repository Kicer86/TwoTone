"""Check Matroska track UIDs and verify regional edits before publication."""

import json
import os
import re
from collections import Counter
from collections.abc import Sequence
from itertools import zip_longest
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree

import pysubs2

from ..utils import generic_utils, language_utils, process_utils, video_utils
from .melt_common import file_tracks, find_track
from .melt_plan import MeltGroupPlan
from .track_timeline import TrackTimeline

if TYPE_CHECKING:
    from .melt_performer import _StreamEntry


def _language(value: str | None) -> str:
    return language_utils.unify_lang(value) if value else "und"


def _verify_audio(path: str, index: int, entry: "_StreamEntry", timeline: TrackTimeline) -> None:
    """Compare every encoded packet with its prepared counterpart.

    The encoder output already passed the sample-clock check. Each container
    independently quantizes PTS to milliseconds. Comparing the remux against
    its own rounded first PTS instead can introduce a second rounding error.
    """
    def packets(file: str, stream: int, report: str) -> None:
        result = process_utils.start_process("ffprobe", [
            "-v", "error", "-select_streams", str(stream), "-show_packets",
            "-show_data_hash", "sha256", "-show_entries",
            "packet=pts_time,data_hash:packet_side_data=skip_samples,discard_padding",
            "-of", "flat", "-o", report, file,
        ], logger=timeline.logger)
        process_utils.raise_on_error(result)

    original = timeline.stream_info(entry.path, "audio", 0) or {}
    actual = timeline.stream_info(path, "audio", index) or {}
    if any(original.get(key) != actual.get(key)
           for key in ("codec_name", "sample_rate", "channels", "initial_padding")):
        raise RuntimeError(f"Incorrect audio format in output stream #{index}.")
    # Keep two feature-length packet lists off the Python heap. Flat keys
    # include the packet number, so missing or reordered fields also fail.
    with timeline.workspace.scoped_dir("audio_check") as directory:
        before = os.path.join(directory, "before.txt")
        after = os.path.join(directory, "after.txt")
        packets(entry.path, 0, before)
        packets(path, index, after)
        timestamps = hashes = 0
        with open(before, encoding="utf-8") as source, open(after, encoding="utf-8") as output:
            for a, b in zip_longest(source, output, fillvalue=""):
                if timeline.media_analysis and timestamps % 4096 == 0:
                    timeline.media_analysis.interruption.check_for_stop()
                key, _, value = a.partition("=")
                if key.endswith(".pts_time") and b.startswith(key + "="):
                    expected = round(float(json.loads(value)) * 1000) + (entry.sync_offset_ms or 0)
                    observed = round(float(json.loads(b.partition("=")[2])) * 1000)
                    if abs(observed - expected) > 1:
                        raise RuntimeError(
                            f"Incorrect audio placement in output stream #{index} at packet {timestamps}. "
                            f"Expected {expected} ms, got {observed} ms."
                        )
                    timestamps += 1
                elif a != b:
                    raise RuntimeError(f"Incorrect audio content in output stream #{index} near packet {hashes}.")
                elif key.endswith(".data_hash"):
                    hashes += 1
        if not timestamps or timestamps != hashes:
            raise RuntimeError(f"Incomplete packet evidence for output stream #{index}.")


def _verify_cues(path: str, index: int, entry: "_StreamEntry", timeline: TrackTimeline) -> None:
    result = process_utils.start_process("ffprobe", [
        "-v", "error", "-select_streams", str(index), "-show_packets",
        "-show_entries", "packet=pts_time,duration_time", "-of", "json", path,
    ], logger=timeline.logger)
    process_utils.raise_on_error(result)
    shift = entry.sync_offset_ms or 0
    expected = sorted((cue.start + shift, cue.duration) for cue in pysubs2.load(entry.path) if not cue.is_comment)
    actual = sorted(
        (round(float(p["pts_time"]) * 1000), round(float(p["duration_time"]) * 1000))
        for p in json.loads(result.stdout)["packets"]
    )
    if not expected or actual != expected:
        raise RuntimeError(f"Incorrect subtitle placement in output stream #{index}.")


def _chapter_times(xml: str, shift: int) -> list[int]:
    """Shifted times, clamped to zero as mkvmerge does."""
    return [
        max(0, generic_utils.time_to_ms(node.text) + shift)
        for node in ElementTree.parse(xml).iter()
        if node.tag in ("ChapterTimeStart", "ChapterTimeEnd") and node.text
    ]


def _selected_uids(group: MeltGroupPlan, entries: Sequence["_StreamEntry"]) -> list[int | None]:
    uids = []
    for entry in entries:
        tracks = file_tracks(group.files_details, entry.path, entry.stream_type)
        track = find_track(tracks, entry.mkvmerge_track_id)
        uids.append(track.get("uid") if track else None)
    return uids


def uid_reassignments(group: MeltGroupPlan, entries: Sequence["_StreamEntry"]) -> dict[int, int]:
    counts = Counter(uid for uid in _selected_uids(group, entries) if uid)
    return {uid: count - 1 for uid, count in counts.items() if count > 1}


def uid_warning_language() -> list[str]:
    """Use the English identifier advertised by this mkvmerge build."""
    result = process_utils.start_process("mkvmerge", ["--ui-language", "list"])
    process_utils.raise_on_error(result)
    for line in result.stdout.splitlines():
        code, _, name = line.strip().partition(" ")
        if name.strip() == "(English)":
            return ["--ui-language", code]
    # Keep the default language. Unrecognized warnings still block publication.
    return []


def only_uid_reassignments(status: process_utils.ProcessResult, expected: dict[int, int]) -> bool:
    """Accept exit 1 only for exactly the collisions among the selected original tracks."""
    if status.stderr.strip():
        return False
    warnings: Counter[int] = Counter()
    for line in status.stdout.splitlines():
        if line.startswith("Warning:"):
            match = re.fullmatch(
                r"Warning: '.*': Could not keep a track's UID (\d+) because it is already allocated "
                r"for another track\. A new random UID will be allocated automatically\.", line,
            )
            if not match:
                return False
            warnings[int(match[1])] += 1
    return bool(warnings) and warnings == expected


def verify_track_uids(
    group: MeltGroupPlan, entries: Sequence["_StreamEntry"], tracks: Sequence[dict[str, Any]],
) -> None:
    # One member of each collision keeps its UID. The other members must
    # receive fresh IDs, independently of the order mkvmerge reads inputs.
    originals = _selected_uids(group, entries)
    actual = [track["properties"].get("uid") for track in tracks]
    retained = {uid for uid, result in zip(originals, actual) if uid == result}
    if (len(actual) != len(entries) or not all(actual) or len(set(actual)) != len(actual)
            or any(uid and uid not in retained for uid in originals)):
        raise RuntimeError("Unexpected selected track UID after mux.")


def verify_regional_output(
    path: str, group: MeltGroupPlan, entries: Sequence["_StreamEntry"],
    preferred: "_StreamEntry | None", timeline: TrackTimeline, duration_ms: int | None,
    chapters_file: str | None, chapter_shift_ms: int,
) -> None:
    mux = video_utils.get_video_full_info_mkvmerge(path, logger=timeline.logger)
    streams = [s for s in timeline.media_info(path)["streams"]
               if s["codec_type"] in ("audio", "video", "subtitle") and not s["disposition"].get("attached_pic")]
    if len(entries) != len(mux["tracks"]) or len(entries) != len(streams):
        raise RuntimeError("Unexpected stream count after regional mux.")
    verify_track_uids(group, entries, mux["tracks"])
    for entry, track, stream in zip(entries, mux["tracks"], streams):
        kind = entry.stream_type
        props = track["properties"]
        index = stream["index"]
        if (kind != stream["codec_type"] or kind != track["type"].removesuffix("s")
                or _language(entry.language) != _language(props.get("language"))):
            raise RuntimeError(f"Unexpected selected track or language at output stream #{index}.")
        default = entry == preferred if preferred and kind != "video" else entry.default
        if default is not None and props.get("default_track") != default:
            raise RuntimeError(f"Incorrect default flag on output stream #{index}.")
        if entry.forced is not None and props.get("forced_track") != entry.forced:
            raise RuntimeError(f"Incorrect forced flag on output stream #{index}.")
        if kind == "video" and duration_ms is not None:
            end = timeline.stream_end_offset_ms(stream)
            start = timeline.stream_start_offset_ms(stream)
            if end is None or abs(end - start - duration_ms) > 2:
                raise RuntimeError(f"Unexpected output video duration for stream #{index}.")
        if entry.regional and kind == "audio":
            _verify_audio(path, index, entry, timeline)
        if entry.regional and kind == "subtitle":
            _verify_cues(path, index, entry, timeline)

    attachments = []
    for source, tid in group.attachments:
        attachment = find_track(group.files_details[source]["attachments"], tid)
        if attachment is None:
            raise RuntimeError(f"Unknown selected attachment #{tid}.")
        attachments.append((attachment["file_name"], attachment["content_type"]))
    if Counter(attachments) != Counter((a["file_name"], a["content_type"]) for a in mux.get("attachments", [])):
        raise RuntimeError("Output attachments do not match the regional mux plan.")
    chapters = group.files_details[group.chapter_source].get("chapters", []) if group.chapter_source else []
    if [c["num_entries"] for c in chapters] != [c["num_entries"] for c in mux.get("chapters", [])]:
        raise RuntimeError("Output chapters do not match the regional mux plan.")
    if chapters_file:
        actual_xml = timeline.workspace.unique_file("output_chapters", "xml")
        process_utils.raise_on_error(process_utils.start_process(
            "mkvextract", [path, "chapters", actual_xml], logger=timeline.logger,
        ))
        if _chapter_times(chapters_file, chapter_shift_ms) != _chapter_times(actual_xml, 0):
            raise RuntimeError("Incorrect chapter placement in regional output.")
