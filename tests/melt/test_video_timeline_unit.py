import unittest
from math import ceil, floor

from twotone.tools.melt import video_timeline
from twotone.tools.melt.melt_common import FrameInfo


class VideoTimelineTest(unittest.TestCase):
    def test_sparse_presentation_keeps_the_decoded_image_until_the_next_start(self):
        timestamps = [2000, 2040, 2120, 2160]
        frames = {ts: FrameInfo(frame_id=i, path=None) for i, ts in enumerate(timestamps)}

        self.assertEqual(
            video_timeline.presentation_coordinates(frames, 25),
            {2000: 0, 2040: 1, 2120: 3, 2160: 4},
        )
        self.assertEqual(
            video_timeline.resolve_samples(timestamps, [1999, 2000, 2040, 2080, 2120, 2160, 2161]),
            {2000: (2000, 2000), 2040: (2040, 2040), 2080: (2080, 2040),
             2120: (2120, 2120), 2160: (2160, 2160)},
        )
        self.assertEqual(len(frames), 4)

    def test_rounded_boundary_selects_the_image_at_that_position(self):
        timestamps = [0, 40, 80]
        start = video_timeline.resolve_samples(timestamps, [39.75], floor)[39.75]
        end = video_timeline.resolve_samples(timestamps, [39.75], ceil)[39.75]
        self.assertEqual((start.presentation_ms, start.image_ms), (39, 0))
        self.assertEqual((end.presentation_ms, end.image_ms), (40, 40))

    def test_decode_advance_survives_short_pts_steps_and_a_nonzero_origin(self):
        frames = {
            1_000_080: FrameInfo(frame_id=15, path=None),
            1_000_000: FrameInfo(frame_id=12, path=None),
            1_000_005: FrameInfo(frame_id=13, path=None),
        }
        self.assertEqual(
            video_timeline.presentation_coordinates(frames, 24),
            {1_000_000: 12, 1_000_005: 13, 1_000_080: 15},
        )

    def test_empty_input_has_no_coordinates_or_images(self):
        self.assertEqual(video_timeline.presentation_coordinates({}, 25), {})
        self.assertEqual(video_timeline.resolve_samples([], [0]), {})
