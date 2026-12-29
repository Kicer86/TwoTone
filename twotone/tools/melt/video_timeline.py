"""Translate one video's presentation positions into decoded image references.

The current scan index uses milliseconds. Keep its origin and never synthesize
a decoded frame for an inferred display slot. Whether the content matches
another video, or a gap is safe for audio, requires independent evidence.
"""

from bisect import bisect_right
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple

from .melt_common import FramesInfo


class PresentationSample(NamedTuple):
    """The requested position and the actual image used to inspect it."""

    presentation_ms: int
    image_ms: int


def presentation_coordinates(frames: FramesInfo, fps: float) -> dict[int, int]:
    """Map timestamps to decode ordinals augmented with empty timeline slots.

    A nominal FPS can be slightly inaccurate, so using ``timestamp * fps``
    as an absolute coordinate accumulates a false drift across long videos.
    Instead, retain decoder ordinals and infer empty presentation slots from
    local PTS gaps. A slot difference alone cannot establish a timing
    discontinuity; that requires observed timestamp evidence.
    """
    timestamps = sorted(frames)
    if not timestamps:
        return {}

    first_timestamp = timestamps[0]
    coordinate = int(frames[first_timestamp]["frame_id"])
    result = {first_timestamp: coordinate}
    previous_timestamp = first_timestamp
    previous_decode_id = coordinate

    for timestamp in timestamps[1:]:
        decode_id = int(frames[timestamp]["frame_id"])
        decode_advance = max(1, decode_id - previous_decode_id)
        timeline_advance = max(1, round((timestamp - previous_timestamp) * fps / 1000))
        coordinate += max(decode_advance, timeline_advance)
        result[timestamp] = coordinate
        previous_timestamp = timestamp
        previous_decode_id = decode_id

    return result


def resolve_samples(
    timestamps: Sequence[int],
    positions: Iterable[float],
    round_sample: Callable[[float], int] = round,
) -> dict[float, PresentationSample]:
    """Look up positions in sorted frame starts, without extrapolating past either edge.

    Between starts, use the preceding decoded image as a candidate. Rounding
    onto the next start selects that image. The final start is observable but
    its duration is unknown, so only the start itself is available there.
    """
    samples: dict[float, PresentationSample] = {}
    if timestamps:
        for position in set(positions):
            if timestamps[0] <= position <= timestamps[-1]:
                presentation_ms = round_sample(position)
                image_ms = timestamps[bisect_right(timestamps, presentation_ms) - 1]
                samples[position] = PresentationSample(presentation_ms, image_ms)
    return samples
