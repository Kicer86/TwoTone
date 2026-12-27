"""Resolve the stable FFmpeg release once and verify each CI runner's PATH."""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

RELEASES = "https://ffmpeg.org/releases/"
BASELINE = "9.1.0"
FEATURES = {
    "encoders": {
        "libx264", "libx265", "ffv1", "mpeg4", "mjpeg", "png", "rawvideo", "aac", "alac",
        "flac", "libopus", "pcm_s16le", "pcm_s32le", "pcm_f32le", "ass", "mov_text", "srt",
    },
    "decoders": {"h264", "hevc", "ffv1", "mpeg4", "aac", "flac", "opus", "ass", "mov_text", "srt"},
    "muxers": {
        "matroska", "mp4", "mov", "avi", "adts", "h264", "flac", "wav", "s16le", "s32le", "f32le",
        "framemd5", "image2", "rawvideo", "null", "ass", "srt",
    },
}


def version_tuple(version: str) -> tuple[int, ...]:
    # Upstream's 9.1 archive is packaged as 9.1.0 by conda-forge.
    parts = tuple(map(int, version.split(".")))
    return parts + (0,) if len(parts) == 2 else parts


def latest_release(index: str) -> str:
    versions = re.findall(r'href="ffmpeg-([0-9]+\.[0-9]+(?:\.[0-9]+)?)\.tar\.xz"', index)
    if not versions:
        raise RuntimeError(f"No stable FFmpeg source archives found at {RELEASES}")
    latest = max(map(version_tuple, versions))
    if latest < version_tuple(BASELINE):
        raise RuntimeError(f"Latest FFmpeg at {RELEASES} is older than {BASELINE}")
    return ".".join(map(str, latest))


def check_version(tool: str, path: Path, directory: Path, banner: str, release: str) -> None:
    match = re.match(rf"{tool} version n?([0-9]+\.[0-9]+(?:\.[0-9]+)?)(?:\s|$)", banner)
    if path.parent != directory or not match or version_tuple(match[1]) != version_tuple(release):
        raise RuntimeError(f"Expected {tool} {release} in {directory}, got {path} ({banner})")


def check_features(kind: str, listing: str, required: set[str]) -> None:
    available = {fields[1] for line in listing.splitlines() if len(fields := line.split()) >= 2}
    missing = required - available
    if missing:
        raise RuntimeError(f"Missing FFmpeg {kind}: {', '.join(sorted(missing))}")


def verify(release: str, directory: Path) -> None:
    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        if not path:
            raise RuntimeError(f"{tool} {release} not found on PATH")
        banner = subprocess.check_output([path, "-version"], text=True, errors="replace").partition("\n")[0]
        print(f"{path}: {banner}", flush=True)
        check_version(tool, Path(path), directory, banner, release)

    for kind, required in FEATURES.items():
        listing = subprocess.check_output(["ffmpeg", "-hide_banner", f"-{kind}"], text=True, errors="replace")
        check_features(kind, listing, required)
        print(f"Verified {kind}: {', '.join(sorted(required))}")

    # The audio-only Matroska muxer shares the name shown for MKV in -muxers.
    sample = Path(__file__).resolve().parents[1] / "tests" / "media" / "toolchain" / "aac_impulses.mp4"
    with tempfile.TemporaryDirectory() as work:
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-i", str(sample), "-c:a", "copy", str(Path(work) / "audio.mka"),
        ], check=True)
    print("Verified AAC stream copy to .mka")
    print(f"Logical CPUs: {os.cpu_count()}. Fixture encoders use automatic threads unless explicitly set.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("resolve")
    check = commands.add_parser("verify")
    check.add_argument("release")
    check.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "resolve":
        with urlopen(RELEASES, timeout=30) as response:
            release = latest_release(response.read().decode())
        print(f"Latest stable FFmpeg at {RELEASES}: {release} (baseline {BASELINE})")
        if "GITHUB_OUTPUT" in os.environ:
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
                print(f"release={release}", f"baseline={BASELINE}", sep="\n", file=output)
    else:
        verify(args.release, args.directory)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"FFmpeg setup failed: {error}")
