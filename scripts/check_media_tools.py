"""Check the FFmpeg and MKVToolNix behavior melt depends on.

Run it before the long media tests, or after changing either toolchain:

    python scripts/check_media_tools.py
    python scripts/check_media_tools.py --ffmpeg /opt/ffmpeg/ffmpeg --ffprobe /opt/ffmpeg/ffprobe

The cases use the real binaries on tiny disposable inputs and only the
standard library, never TwoTone itself. A failure therefore describes the
toolchain, not the matcher or its cache. Expected values come from the known
positions of impulses, the 1024-sample AAC access unit and pictures that carry
their own number. Controls feed known incompatible results to the same
verification and fail if it accepts them.

``reader`` cases decode the stored files in tests/media/toolchain, so only the
installed decoder can change their result. All other cases also exercise the
installed encoders and muxers. The stored files were written by FFmpeg 9.1:

    ffmpeg -f lavfi -i "aevalsrc=eq(n\\,960)+eq(n\\,23040):s=48000:d=0.5" -c:a aac -b:a 32k
        -fflags +bitexact -flags +bitexact -map_metadata -1 aac_impulses.{mka,mp4}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial
from itertools import zip_longest
from pathlib import Path
from typing import Any

TOOLS = ("ffmpeg", "ffprobe", "mkvmerge")
STORED_MEDIA = Path(__file__).resolve().parents[1] / "tests" / "media" / "toolchain"

ACCESS_UNIT = 1024
# 24,000 samples after 1,024 priming samples fill 25 access units with 576 to discard.
RATE = 48000
SAMPLES = 24000
FINAL_DISCARD = 576
IMPULSES = (960, 23040)
IMPULSE_SOURCE = r"aevalsrc=eq(n\,960)+eq(n\,23040):s=48000:d=0.5"

# Matroska stores milliseconds. The timestamps of two events are each rounded by up to 0.5 ms.
ROUNDING_MS = 1.0
# mkvmerge laces audio by default, which can move a packet by another millisecond.
# A missing access unit is at least 10.7 ms at 96 kHz, well beyond both effects.
LACED_ROUNDING_MS = 2.0

FRAME_MS = 40
PICTURE_WIDTH, PICTURE_HEIGHT = 128, 64
STRIPES = 8
# Black and white stripes spell the picture number in binary and survive lossy encoding.
NUMBERED_PICTURES = (
    rf"geq=lum='if(mod(floor(N/pow(2\,floor(X/{PICTURE_WIDTH // STRIPES})))\,2)\,235\,16)':cb=128:cr=128"
)


class CheckError(Exception):
    """The toolchain did not produce the expected result."""


class Mismatch(CheckError):
    def __init__(self, what: str, expected: object, observed: object, where: str | None = None) -> None:
        super().__init__(what)
        self.what = what
        self.expected = expected
        self.observed = observed
        self.where = where

    def __str__(self) -> str:
        lines = [self.what]
        if self.where:
            lines.append(f"first divergence: {self.where}")
        return "\n".join([*lines, f"expected: {self.expected}", f"observed: {self.observed}"])


class Toolbox:
    """Run the selected binaries in one case's directory and remember the commands."""

    def __init__(self, paths: dict[str, str], directory: Path, decoder_options: Sequence[str] = ()) -> None:
        self.paths = paths
        self.directory = directory
        self.decoder_options = tuple(decoder_options)
        self.commands: list[list[str]] = []

    def run(self, tool: str, *args: str) -> subprocess.CompletedProcess[bytes]:
        command = [self.paths[tool], *args]
        self.commands.append(command)
        result = subprocess.run(
            command, cwd=self.directory, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=False,
        )
        if result.returncode:
            output = (result.stderr + result.stdout).decode(errors="replace").strip()
            raise CheckError(f"{tool} exited with code {result.returncode}\n{output[-2000:]}")
        return result

    def ffmpeg(self, *args: str) -> bytes:
        return self.run("ffmpeg", "-v", "error", "-nostdin", "-y", *args).stdout

    def probe(self, path: str, section: str, entries: str, *args: str) -> list[dict[str, Any]]:
        # Use AVIO on Windows so ffprobe flushes the JSON footer before exit.
        output = ("-o", "pipe:1") if os.name == "nt" else ()
        result = self.run(
            "ffprobe", *output, "-v", "error", *args, f"-show_{section}", "-show_entries", entries, "-of", "json", path,
        )
        return json.loads(result.stdout)[section]


def _ms(seconds: str | None) -> float | None:
    return None if seconds is None else float(seconds) * 1000


def _off(observed: float | None, expected: float, limit: float) -> bool:
    # Allow for binary fractions such as 0.021 s at exactly the limit.
    return observed is None or abs(observed - expected) > limit + 1e-6


def require_rejection(
    description: str, where: str, verify: Callable[[], object], *, confirm: Callable[[], object],
) -> None:
    """Require the first divergence at *where* and verify the injected defect itself."""
    try:
        verify()
    except Mismatch as error:
        if error.where != where:
            raise Mismatch(f"control: {description}", f"first divergence at {where}", str(error)) from error
        confirm()
        return
    raise Mismatch(f"control: {description}", f"rejected at {where}", "accepted")


# --- Audio -------------------------------------------------------------------


@dataclass(frozen=True)
class Packet:
    pts_ms: float | None
    payload: str
    skip: int
    discard: int
    position: str | None


def read_packets(tools: Toolbox, path: str) -> list[Packet]:
    rows = tools.probe(
        path, "packets", "packet=pts_time,pos,data_hash:packet_side_data=skip_samples,discard_padding",
        "-select_streams", "a:0", "-show_data_hash", "sha256",
    )
    return [
        Packet(
            _ms(row.get("pts_time")), row["data_hash"],
            sum(int(side.get("skip_samples") or 0) for side in row.get("side_data_list", [])),
            sum(int(side.get("discard_padding") or 0) for side in row.get("side_data_list", [])),
            row.get("pos"),
        )
        for row in rows
    ]


def _first_packet(packets: Sequence[Packet]) -> Packet:
    if not packets:
        raise Mismatch("AAC packet count", "at least one packet", 0, "packet 0")
    return packets[0]


def verify_padding(packets: Sequence[Packet], skip: int, discard: int) -> None:
    """Padding may only be declared on the outer packets."""
    _first_packet(packets)
    for index, packet in enumerate(packets):
        expected = (skip if index == 0 else 0, discard if index == len(packets) - 1 else 0)
        if (packet.skip, packet.discard) != expected:
            raise Mismatch(
                "declared AAC padding (skip, discard)", expected, (packet.skip, packet.discard), f"packet {index}",
            )


def verify_decoded_impulses(
    tools: Toolbox, path: str, start_ms: float, skip: int, discard: int, limit_ms: float = ROUNDING_MS,
) -> None:
    """Check every decoded frame, the sample count and both impulses.

    *start_ms* is the intended time of the first sample after the priming.
    *skip* and *discard* are the padding the file declares. Undeclared padding
    must stay in the decoded audio, where it precedes *start_ms*.
    """
    options = tools.decoder_options
    frames = [
        (_ms(row.get("pts_time")), int(row["nb_samples"]))
        for row in tools.probe(path, "frames", "frame=pts_time,nb_samples", *options, "-select_streams", "a:0")
    ]
    pcm = array("h", tools.ffmpeg(*options, "-i", path, "-map", "0:a:0", "-f", "s16le", "-"))
    probed = sum(samples for _, samples in frames)
    if probed != len(pcm):
        raise Mismatch("decoded samples in ffmpeg and ffprobe", probed, len(pcm))

    count = SAMPLES + ACCESS_UNIT + FINAL_DISCARD - skip - discard
    first_ms = start_ms + (skip - ACCESS_UNIT) * 1000 / RATE
    expected_frames = [
        (first_ms + sample * 1000 / RATE, min(ACCESS_UNIT, count - sample))
        for sample in range(0, count, ACCESS_UNIT)
    ]
    for index, (wanted, actual) in enumerate(zip_longest(expected_frames, frames)):
        if wanted is None or actual is None or wanted[1] != actual[1] or _off(actual[0], wanted[0], limit_ms):
            raise Mismatch(
                f"decoded audio frames of {path}, {count} samples expected and {len(pcm)} decoded",
                _describe_frame(wanted), _describe_frame(actual), f"decoded frame {index}",
            )

    middle = len(pcm) // 2
    for impulse, window in zip(IMPULSES, (range(middle), range(middle, len(pcm)))):
        peak = max(window, key=lambda sample: abs(pcm[sample]))
        if peak != impulse + ACCESS_UNIT - skip:
            raise Mismatch(
                f"position of the impulse from input sample {impulse} in {path}",
                f"decoded sample {impulse + ACCESS_UNIT - skip}", f"decoded sample {peak}",
                f"decoded frame {peak // ACCESS_UNIT}",
            )


def _describe_frame(frame: tuple[float | None, int] | None) -> str:
    if frame is None:
        return "no frame"
    return f"{frame[1]} samples at {'an unknown time' if frame[0] is None else f'{frame[0]:.3f} ms'}"


def verify_remux(
    source: Sequence[Packet], output: Sequence[Packet], shift_ms: int, *, limit_ms: float = ROUNDING_MS,
) -> int:
    """Compare every packet as E2 does. Return the largest timestamp deviation."""
    _first_packet(source)
    largest = 0
    for index, (before, after) in enumerate(zip_longest(source, output)):
        where = f"packet {index}"
        if before is None or after is None:
            raise Mismatch("packet count after the remux", len(source), len(output), where)
        for what, wanted, actual in (
            ("packet payload", before.payload, after.payload),
            ("packet padding (skip, discard)", (before.skip, before.discard), (after.skip, after.discard)),
        ):
            if wanted != actual:
                raise Mismatch(f"{what} after the remux", wanted, actual, where)
        if before.pts_ms is None or after.pts_ms is None:
            raise Mismatch("packet timestamps", "known timestamps", (before.pts_ms, after.pts_ms), where)
        expected = round(before.pts_ms) + shift_ms
        deviation = round(after.pts_ms) - expected
        if abs(deviation) > limit_ms:
            raise Mismatch("packet time after the remux", f"{expected} ms", f"{round(after.pts_ms)} ms", where)
        largest = max(largest, abs(deviation))
    return largest


def verify_packet_clock(packets: Sequence[Packet], rate: int, *, missing: int | None = None) -> float:
    """Require timestamps to follow the sample count. Return the largest deviation in ms."""
    largest = 0.0
    first = _first_packet(packets).pts_ms
    for index, packet in enumerate(packets):
        slot = index + 1 if missing is not None and index >= missing else index
        expected = (first or 0) + slot * ACCESS_UNIT * 1000 / rate
        if first is None or _off(packet.pts_ms, expected, LACED_ROUNDING_MS):
            raise Mismatch(
                "packet time on the sample clock", f"{expected:.3f} ms", f"{packet.pts_ms} ms", f"packet {index}",
            )
        largest = max(largest, abs((packet.pts_ms or 0) - expected))
    return largest


def _without_discard_padding(data: bytes) -> bytes:
    """Reproduce older writers on the fixed MKA fixture, preserving its cluster CRC."""
    # The fixture has one cluster with a two-byte size and a leading CRC-32 element.
    start = data.index(bytes.fromhex("1f43b675")) + 4
    size = int.from_bytes(data[start:start + 2], "big")
    if size >> 14 != 1 or data[start + 2:start + 4] != b"\xbf\x84":
        raise CheckError("Unexpected cluster header in aac_impulses.mka")
    end = start + 2 + (size & 0x3fff)
    payload = data[start + 8:end]
    # Replace the 576-sample DiscardPadding with a Void of equal size.
    element = bytes.fromhex("75a28400b71b00")
    if payload.count(element) != 1:
        raise CheckError("Expected one DiscardPadding element in aac_impulses.mka")
    payload = payload.replace(element, b"\xec\x85" + bytes(5))
    return data[:start + 4] + zlib.crc32(payload).to_bytes(4, "little") + payload + data[end:]


def check_reader(tools: Toolbox, extension: str, discard: int = FINAL_DISCARD) -> str:
    name = f"aac_impulses.{extension}"
    data = (STORED_MEDIA / name).read_bytes()
    if not discard:
        data = _without_discard_padding(data)
    (tools.directory / name).write_bytes(data)
    verify_padding(read_packets(tools, name), ACCESS_UNIT, discard)
    verify_decoded_impulses(tools, name, 0, ACCESS_UNIT, discard)
    return f"{SAMPLES + FINAL_DISCARD - discard} samples, skip {ACCESS_UNIT}, discard {discard}"


def check_exposed_priming_control(tools: Toolbox) -> str:
    """Older Matroska readers return the priming as audio. ``skip_manual`` does the same."""
    exposing = Toolbox(tools.paths, tools.directory, ["-flags2", "+skip_manual"])
    exposing.commands = tools.commands
    require_rejection("decoder that ignores the declared padding", "decoded frame 0",
                      partial(check_reader, exposing, "mka"),
                      confirm=partial(verify_decoded_impulses, exposing, "aac_impulses.mka", 0, 0, 0))
    return "exposed priming rejected"


def check_round_trip(tools: Toolbox, extension: str, offset_ms: int) -> str:
    """Encode impulses *offset_ms* after the first picture and find them again."""
    path = f"offset.{extension}"
    video_start, audio_start = max(0, -offset_ms), max(0, offset_ms)
    tools.ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=s=64x64:r=25:d=0.8", "-f", "lavfi", "-i", IMPULSE_SOURCE,
        "-filter_complex",
        f"[0:v]setpts=PTS+{video_start}/1000/TB[v];[1:a]asetpts=PTS+{audio_start}/1000/TB[a]",
        "-map", "[v]", "-map", "[a]", "-fps_mode", "passthrough",
        "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", "-c:a", "aac",
        # Keep edit lists exact to the sample.
        *(["-movie_timescale", str(RATE)] if extension == "mp4" else []), path,
    )
    pictures = tools.probe(path, "frames", "frame=pts_time", "-select_streams", "v:0")
    first_picture = _ms(pictures[0].get("pts_time"))
    if first_picture is None or len(pictures) != 20:
        raise Mismatch(f"pictures in {path}", "20 pictures with a known start", (len(pictures), first_picture))
    packets = read_packets(tools, path)
    if extension == "mp4" and offset_ms > 0 and _first_packet(packets).skip == 0:
        # The MP4 muxer declares no edit for the priming of a delayed track.
        # All 25 access units then remain playable, with the impulses in place.
        verify_padding(packets, 0, 0)
        skip = discard = 0
    else:
        skip, discard = ACCESS_UNIT, FINAL_DISCARD
        verify_padding(packets, skip, discard)
    verify_decoded_impulses(tools, path, first_picture + offset_ms, skip, discard)
    return f"impulses at {offset_ms:+d} ms from the video, skip {skip}, discard {discard}"


def _write_remux_source(tools: Toolbox, rate: int) -> None:
    # Without a picture track mkvmerge selects a finer clock than the millisecond of melt's output.
    tools.ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=s=64x64:r=25:d=3", "-f", "lavfi", "-i", f"sine=r={rate}:d=3",
        "-map", "0", "-map", "1", "-c:v", "ffv1", "-c:a", "aac", "source.mkv",
    )


def check_remux(tools: Toolbox, rate: int, lacing: bool) -> str:
    shift = 137
    _write_remux_source(tools, rate)
    tools.run("mkvmerge", "-q", "-o", "remux.mkv", *([] if lacing else ["--disable-lacing"]),
              "--sync", f"1:{shift}", "source.mkv")
    source, output = read_packets(tools, "source.mkv"), read_packets(tools, "remux.mkv")
    deviation = verify_remux(source, output, shift)
    blocks = len({packet.position for packet in output})
    if lacing == (blocks == len(output)):
        raise Mismatch("Matroska blocks", "laced" if lacing else len(output), blocks)
    return f"{len(output)} packets in {blocks} blocks, at most {deviation} ms off"


def check_shifted_remux_control(tools: Toolbox) -> str:
    _write_remux_source(tools, RATE)
    tools.run("mkvmerge", "-q", "-o", "shifted.mkv", "--disable-lacing", "--sync", "1:139", "source.mkv")
    source, output = read_packets(tools, "source.mkv"), read_packets(tools, "shifted.mkv")
    require_rejection("remux shifted by an extra 2 ms", "packet 0", partial(verify_remux, source, output, 137),
                      confirm=partial(verify_remux, source, output, 139, limit_ms=0))
    return "2 ms shift rejected"


def check_packet_gap(tools: Toolbox, rate: int) -> str:
    """Tell timestamp rounding from a single missing access unit."""
    missing = 40
    _write_remux_source(tools, rate)
    tools.ffmpeg("-i", "source.mkv", "-map", "0", "-c", "copy", "-bsf:a", rf"noise=drop=eq(n\,{missing})", "gap.mkv")
    deviations = []
    for name in ("source", "gap"):
        tools.run("mkvmerge", "-q", "-o", f"{name}_remux.mkv", f"{name}.mkv")
        for path in (f"{name}.mkv", f"{name}_remux.mkv"):
            packets = read_packets(tools, path)
            if name == "source":
                deviations.append(verify_packet_clock(packets, rate))
            else:
                require_rejection(f"missing access unit in {path}", f"packet {missing}",
                                  partial(verify_packet_clock, packets, rate),
                                  confirm=partial(verify_packet_clock, packets, rate, missing=missing))
    return f"rounding up to {max(deviations):.2f} ms, {ACCESS_UNIT * 1000 / rate:.2f} ms gap rejected"


# --- Pictures ----------------------------------------------------------------


@dataclass(frozen=True)
class Picture:
    number: int | None
    pts_ms: Fraction
    digest: str

    def __str__(self) -> str:
        number = "" if self.number is None else f"picture {self.number} "
        return f"{number}at {float(self.pts_ms):.3f} ms, {self.digest[:12]}"


def verify_pictures(expected: Sequence[Picture], observed: Sequence[Picture]) -> None:
    for index, (wanted, actual) in enumerate(zip_longest(expected, observed)):
        if wanted != actual:
            raise Mismatch(f"pictures, {len(expected)} expected and {len(observed)} decoded",
                           wanted or "no picture", actual or "no picture", f"picture {index}")


def _picture_hashes(tools: Toolbox, path: str) -> list[Picture]:
    """Presentation times relative to the first picture, without numbers."""
    rows = [
        line.split(",")
        for line in tools.ffmpeg(
            "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough", "-enc_time_base:v", "1/1000",
            "-f", "framemd5", "-",
        ).decode().splitlines()
        if not line.startswith("#")
    ]
    origin = int(rows[0][2])
    return [Picture(None, Fraction(int(row[2]) - origin), row[5].strip()) for row in rows]


def check_missing_picture(tools: Toolbox, delay_ms: int) -> str:
    """A missing picture is a longer interval, not a timestamp error or a shift."""
    missing, count = 25, 75
    tools.ffmpeg(
        "-f", "lavfi", "-i", f"testsrc2=s=128x96:r=25:d={count // 25}", "-f", "lavfi", "-i", IMPULSE_SOURCE,
        "-vf", rf"select=not(eq(n\,{missing}))", "-fps_mode", "passthrough",
        "-af", f"asetpts=PTS+{delay_ms}/1000/TB", "-c:v", "ffv1", "-c:a", "aac", "source.mkv",
    )
    tools.ffmpeg("-i", "source.mkv", "-map", "0", "-c", "copy", "copy.mkv")
    tools.run("mkvmerge", "-q", "-o", "remux.mkv", "source.mkv")
    source = _picture_hashes(tools, "source.mkv")
    if len({picture.digest for picture in source}) != count - 1:
        raise Mismatch("distinct source pictures", count - 1, len({picture.digest for picture in source}))
    expected = [
        Picture(None, Fraction(slot * FRAME_MS), picture.digest)
        for slot, picture in zip((slot for slot in range(count) if slot != missing), source)
    ]
    for path, limit_ms in (
        ("source.mkv", ROUNDING_MS), ("copy.mkv", ROUNDING_MS), ("remux.mkv", LACED_ROUNDING_MS),
    ):
        verify_pictures(expected, _picture_hashes(tools, path))
        first = _ms(tools.probe(path, "frames", "frame=pts_time", "-select_streams", "v:0")[0].get("pts_time"))
        verify_decoded_impulses(tools, path, (first or 0) + delay_ms, ACCESS_UNIT, FINAL_DISCARD, limit_ms)
    tools.ffmpeg("-i", "source.mkv", "-an", "-vf", "fps=25", "-c:v", "ffv1", "cfr.mkv")
    constant = _picture_hashes(tools, "cfr.mkv")
    duplicate = replace(expected[missing - 1], pts_ms=Fraction(missing * FRAME_MS))
    filled = [*expected[:missing], duplicate, *expected[missing:]]
    require_rejection("picture duplicated by a constant frame rate", f"picture {missing}",
                      partial(verify_pictures, expected, constant), confirm=partial(verify_pictures, filled, constant))
    return f"{2 * FRAME_MS} ms interval kept, constant frame rate rejected"


def _extract(tools: Toolbox, path: str, filters: str, *seek: str) -> list[Picture]:
    """Decode with the options melt uses and read each picture's own number."""
    stats = tools.directory / "pictures.txt"
    stats.unlink(missing_ok=True)
    raw = tools.ffmpeg(
        "-xerror", *seek, "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
        "-enc_time_base:v:0", "filter", "-vf", filters,
        "-stats_enc_pre:v:0", stats.name, "-stats_enc_pre_fmt:v:0", "{ni} {pts} {tb}",
        "-pix_fmt", "gray", "-f", "rawvideo", "-",
    )
    rows = stats.read_text().splitlines()
    size = PICTURE_WIDTH * PICTURE_HEIGHT
    if len(raw) != size * len(rows):
        raise Mismatch(f"picture bytes from {path}", size * len(rows), len(raw))
    pictures = []
    stripe = PICTURE_WIDTH // STRIPES
    origin = 0
    for index, line in enumerate(rows):
        ordinal, pts, base = line.split()
        pts_ms = int(pts) * Fraction(base) * 1000
        image = raw[index * size:(index + 1) * size]
        row = image[size // 2:size // 2 + PICTURE_WIDTH]
        number = sum((row[bit * stripe + stripe // 2] > 127) << bit for bit in range(STRIPES))
        # Both seek filters keep the first decoded picture. Its stripes give
        # the absolute origin independently of FFmpeg's local input ordinal.
        if seek and index == 0:
            origin = number
        if int(ordinal) != number - origin:
            raise Mismatch(f"input ordinal of picture {number} in {path}", number - origin,
                           int(ordinal), f"picture {index}")
        pictures.append(Picture(number, pts_ms, hashlib.sha256(image).hexdigest()))
    return pictures


def check_extraction(tools: Toolbox, extension: str) -> str:
    """Seek to pictures around a keyframe and compare them with a full decode."""
    path = f"numbered.{extension}"
    count, group = 100, 24
    tools.ffmpeg(
        "-f", "lavfi", "-i", f"color=s={PICTURE_WIDTH}x{PICTURE_HEIGHT}:r=25:d={count // 25}",
        # The nonzero origin separates file time from presentation time.
        "-vf", f"{NUMBERED_PICTURES},setpts=PTS+1/TB", "-fps_mode", "passthrough",
        "-c:v", "libx264", "-threads", "1", "-g", str(group), "-bf", "2", "-sc_threshold", "0",
        "-pix_fmt", "yuv420p", path,
    )
    sequential = _extract(tools, path, "null")
    verify_pictures([Picture(number, Fraction(number * FRAME_MS), picture.digest)
                     for number, picture in zip(range(count), sequential)], sequential)
    if len(sequential) != count:
        raise Mismatch("sequentially decoded pictures", count, len(sequential))

    keyframe = 3 * group
    wanted = range(keyframe - 3, keyframe + 2)
    start, stop = wanted[0] * FRAME_MS / 1000, wanted[-1] * FRAME_MS / 1000
    selection = rf"between(t\,{start - 0.001:.3f}\,{stop + 0.001:.3f})"
    seek = ("-ss", f"{start:.3f}", "-noaccurate_seek", "-copyts", "-start_at_zero")
    window = rf"select='eq(n\,0)+{selection}'"
    witness, *bounded = _extract(tools, path, window, *seek)
    if witness not in sequential[1:wanted[0]]:
        raise Mismatch("first picture after the seek", f"one of pictures 1 to {wanted[0] - 1} at its own time", witness)
    expected = sequential[wanted.start:wanted.stop]
    verify_pictures(expected, bounded)

    late = _extract(tools, path, f"setpts=PTS-{FRAME_MS}/1000/TB,{window}", *seek)[1:]
    following = [replace(sequential[i + 1], pts_ms=sequential[i].pts_ms) for i in wanted]
    require_rejection("correct times on the following pictures", "picture 0",
                      partial(verify_pictures, expected, late), confirm=partial(verify_pictures, following, late))
    return f"pictures {wanted[0]} to {wanted[-1]} match, seek starts at {witness.number}, one-frame error rejected"


# --- Command -----------------------------------------------------------------

Case = Callable[[Toolbox], str]

CASES: dict[str, Case] = {
    "reader-mka": partial(check_reader, extension="mka"),
    "reader-mp4": partial(check_reader, extension="mp4"),
    "reader-mka-without-discard": partial(check_reader, extension="mka", discard=0),
    "reader-control": check_exposed_priming_control,
    **{
        f"aac-{extension}{offset:+d}ms": partial(check_round_trip, extension=extension, offset_ms=offset)
        for extension in ("mp4", "mkv") for offset in (0, 240, -240)
    },
    **{
        f"remux-{rate}-{'laced' if lacing else 'unlaced'}": partial(check_remux, rate=rate, lacing=lacing)
        for rate in (44100, 48000, 96000) for lacing in (True, False)
    },
    "remux-control": check_shifted_remux_control,
    **{f"packet-gap-{rate}": partial(check_packet_gap, rate=rate) for rate in (44100, 48000, 96000)},
    **{f"missing-picture+{delay}ms": partial(check_missing_picture, delay_ms=delay) for delay in (0, 250)},
    **{f"extraction-{extension}": partial(check_extraction, extension=extension) for extension in ("mp4", "mkv")},
}


def format_command(command: Sequence[str]) -> str:
    return subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)


def resolve_tools(requested: dict[str, str]) -> dict[str, str]:
    paths = {}
    for tool in TOOLS:
        path = shutil.which(requested.get(tool) or tool)
        if path is None:
            raise CheckError(f"{requested.get(tool) or tool} not found")
        # Cases run in their own directories. Keep symbolic links, some builds select a tool by name.
        paths[tool] = os.path.abspath(path)
    return paths


def tool_version(tool: str, path: str) -> str:
    result = subprocess.run(
        [path, "--version" if tool == "mkvmerge" else "-version"],
        stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=False,
    )
    lines = result.stdout.decode(errors="replace").splitlines()
    if result.returncode or not lines:
        raise CheckError(f"Could not read the version of {path}")
    return lines[0]


def run_cases(paths: dict[str, str], names: Sequence[str], root: Path) -> list[str]:
    """Run every named case and return the names of the failures."""
    failures = []
    for name in names:
        tools = Toolbox(paths, root / name)
        tools.directory.mkdir()
        started = time.perf_counter()
        try:
            summary, details = CASES[name](tools), []
        except Exception as error:  # noqa: BLE001 - unreadable tool output is a finding, check the other cases
            failures.append(name)
            summary = ""
            details = (str(error) if isinstance(error, CheckError) else f"{type(error).__name__}: {error}").splitlines()
            details += ["reproduce:", f"  cd {format_command([str(tools.directory)])}"]
            details += [f"  {command}" for command in dict.fromkeys(map(format_command, tools.commands))]
        elapsed = time.perf_counter() - started
        print(f"{'FAIL' if details else 'ok':4} {elapsed:5.2f}s  {name}  {summary}".rstrip(), flush=True)
        for line in details:
            print(f"      {line}", flush=True)
    return failures


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check the FFmpeg and MKVToolNix behavior melt depends on.",
        epilog="Exit codes: 0 all checks passed, 1 a check failed, 2 the checks could not run.",
    )
    for tool in TOOLS:
        parser.add_argument(f"--{tool}", metavar="PATH", help=f"{tool} binary to check (default: from PATH)")
    parser.add_argument("--only", metavar="TEXT", action="append", help="run only cases whose name contains TEXT")
    parser.add_argument("--work-dir", type=Path, help="where to create the temporary directory")
    parser.add_argument("--keep", action="store_true", help="keep the generated files even if all checks pass")
    args = parser.parse_args(argv)

    names = [name for name in CASES if not args.only or any(text in name for text in args.only)]
    if not names:
        parser.error(f"no case matches {args.only}. Available: {', '.join(CASES)}")
    started = time.perf_counter()
    try:
        paths = resolve_tools({tool: getattr(args, tool) for tool in TOOLS})
        for tool, path in paths.items():
            print(f"{tool:8}  {path}  {tool_version(tool, path)}", flush=True)
        root = Path(tempfile.mkdtemp(prefix="check_media_tools_", dir=args.work_dir)).resolve()
    except (CheckError, OSError, subprocess.SubprocessError) as error:
        print(f"Cannot run the checks: {error}", file=sys.stderr)
        return 2

    keep = True
    try:
        failures = run_cases(paths, names, root)
        keep = args.keep or bool(failures)
    finally:
        if keep:
            print(f"Files kept in {root}")
        else:
            shutil.rmtree(root)
    print(f"{len(names) - len(failures)} of {len(names)} checks passed in {time.perf_counter() - started:.1f}s")
    if failures:
        rerun = [sys.executable, os.path.abspath(__file__)]
        for tool, path in paths.items():
            rerun += [f"--{tool}", path]
        for name in failures:
            rerun += ["--only", name]
        print(f"Repeat the failed checks: {format_command(rerun)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
