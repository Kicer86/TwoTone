import unittest
from unittest.mock import patch

from parameterized import parameterized

from melt.helpers import MeltComponentFactories
from twotone.tools.melt import audio_strategy
from twotone.tools.melt.audio_patcher import AudioStrategy
from twotone.tools.melt.melt_common import FrameSpan
from twotone.tools.melt.pair_matcher import MappingRelation, SegmentsMappingResult
from twotone.tools.utils import video_utils


def _matching(
    mapping: list[tuple[int, int]],
    relation: MappingRelation,
    *,
    lhs_frames: dict | None = None,
    fps: float = 24.0,
) -> SegmentsMappingResult:
    return SegmentsMappingResult(
        mapping=mapping,
        lhs_all_frames=lhs_frames or {},
        rhs_all_frames={},
        relation=relation,
        lhs_fps=fps,
        rhs_fps=fps,
    )


class AudioStrategyPlanTest(unittest.TestCase):
    def test_unscaled_plan_keeps_raw_pairs_and_places_by_their_shift(self):
        # Same-speed global-linear relation: no time-scale, only a placement
        # shift.  The raw pairs (including the duplicate rhs observation) are
        # kept because they only derive that shift.
        mapping = [(500, 292), (10000, 9792), (10040, 9792), (60000, 59792)]

        plan = audio_strategy.plan_audio(
            _matching(mapping, MappingRelation.GLOBAL_LINEAR),
            tempo_ratio=None,
            stream_bias_ms=0,
        )

        self.assertEqual(plan.strategy, AudioStrategy.UNSCALED)
        self.assertEqual(plan.mapping, mapping)
        self.assertEqual(plan.unscaled_shift_ms, 208)

    def test_unscaled_plan_applies_stream_bias(self):
        mapping = [(lhs, lhs + 495) for lhs in (0, 10000, 30000, 60000)]

        plan = audio_strategy.plan_audio(
            _matching(mapping, MappingRelation.GLOBAL_LINEAR),
            tempo_ratio=None,
            stream_bias_ms=500,
        )

        self.assertEqual(plan.strategy, AudioStrategy.UNSCALED)
        self.assertEqual(plan.unscaled_shift_ms, 0)

    def test_resampled_video_start_is_not_a_shared_audio_offset(self):
        # The 23 fps conversion starts at 11/23 s after removing a 0.5 s
        # black lead-in. These are observed pairs from fd00/fd05.
        pairs = [(515, 478), (11625, 11608), (13458, 13435), (22125, 22087),
                 (24083, 24043), (27375, 27348), (37875, 37869), (42541, 42521),
                 (53625, 53608), (56708, 56695), (58875, 58869), (62795, 62782)]
        matching = _matching(pairs, MappingRelation.GLOBAL_LINEAR)._replace(
            lhs_all_frames={0: {"frame_id": 0}, 63250: {"frame_id": 1518}},
            rhs_all_frames={478: {"frame_id": 0}, 62782: {"frame_id": 1433}},
            rhs_fps=23.0,
        )
        plan = audio_strategy.plan_audio(matching, tempo_ratio=24 / 23, stream_bias_ms=0)
        self.assertEqual(plan.unscaled_shift_ms, 0)

    def test_global_time_scale_plan_uses_strict_mapping(self):
        # A real 0.96 speed change.  The duplicate rhs observation collapses
        # to its latest lhs before the trim ranges are derived.
        mapping = [(0, 0), (30000, 28800), (30040, 28800), (60000, 57600)]

        plan = audio_strategy.plan_audio(
            _matching(mapping, MappingRelation.GLOBAL_LINEAR),
            tempo_ratio=None,
            stream_bias_ms=0,
        )

        self.assertEqual(plan.strategy, AudioStrategy.GLOBAL_TIME_SCALE)
        self.assertEqual(plan.mapping, [(0, 0), (30040, 28800), (60000, 57600)])
        self.assertEqual(plan.unscaled_shift_ms, 0)

class AudioStrategyDecisionTest(MeltComponentFactories, unittest.TestCase):
    """Strategy selection and unscaled placement shift."""

    def test_unscaled_timeline_shift_accepts_whole_frame_offsets(self):
        # 5 dropped leading frames at 24 fps: deltas sit on the whole-frame grid.
        mapping = [(lhs, lhs - 208) for lhs in (500, 10000, 30000, 60000)]

        shift = audio_strategy.unscaled_timeline_shift_ms(mapping, 24.0)

        self.assertEqual(shift, 208)

    def test_unscaled_timeline_shift_rejects_off_grid_medians_as_noise(self):
        # Frame-rate-drift pairs are quantized to the coarser 23 fps grid; a
        # +21 ms median is phase noise, not a genuine 1-frame (42 ms) shift.
        mapping = [(lhs, lhs - 21) for lhs in (500, 10000, 30000, 60000)]

        shift = audio_strategy.unscaled_timeline_shift_ms(mapping, 24.0)

        self.assertEqual(shift, 0)

    def test_unscaled_timeline_shift_accepts_large_stable_cross_fps_offset(self):
        # Regression: a 29.97 fps base and a 23.976 fps source share the same
        # playback speed, but their independently quantized timestamps put the
        # real ~1.15 s content offset between base-frame grid positions.  The
        # offset stays stable across the whole film and must not be discarded
        # merely because its median is off the base frame grid.
        mapping = [
            (4371, 3212),
            (1_000_000, 998_850),
            (2_700_000, 2_698_851),
            (4_000_000, 3_998_858),
            (5_408_208, 5_407_068),
        ]

        shift = audio_strategy.unscaled_timeline_shift_ms(
            mapping,
            29.97,
            rhs_fps=24000 / 1001,
        )

        self.assertEqual(shift, 1149)

    def test_unscaled_timeline_shift_applies_stream_bias_correction(self):
        # A container start offset present in one side's frame times only
        # (mkv rebases to zero, mp4 keeps the offset) must cancel out instead
        # of being read as a genuine 12-frame shift.
        mapping = [(lhs, lhs + 495) for lhs in (0, 10000, 30000, 60000)]

        shift = audio_strategy.unscaled_timeline_shift_ms(mapping, 24.0, stream_bias_ms=500)

        self.assertEqual(shift, 0)

    def test_frame_rate_only_drift_mapping_detected(self):
        aligner = self._make_source_aligner()
        # A 23<->24 fps resample preserving playback time: the effective fps
        # differ (tempo far from 1) and match the nominal ratio, while the
        # matched spans agree in wall-clock duration.  Such pairs must go the
        # UNSCALED route — audio_strategy.choose_strategy excludes them before any
        # linear-mapping recovery runs.
        mapping = [
            (739, 0),
            (16522, 16063),
            (26217, 25730),
            (53609, 53147),
            (62739, 62272),
            (62826, 62814),
        ]
        lhs_frames = {
            0: {"path": "lhs_0.jpg"},
            62826: {"path": "lhs_62826.jpg"},
        }
        rhs_frames = {
            0: {"path": "rhs_0.jpg"},
            62814: {"path": "rhs_62814.jpg"},
        }

        def fake_full_info(path, **_kwargs):
            if path == "/tmp/base.mkv":
                return {
                    "streams": [
                        {
                            "codec_type": "video",
                            "start_time": "0.000000",
                            "duration": "62.826000",
                            "nb_frames": "1446",
                        }
                    ]
                }
            return {
                "streams": [
                    {
                        "codec_type": "video",
                        "start_time": "0.500000",
                        "duration": "62.332000",
                        "nb_frames": "1496",
                    }
                ]
            }

        with patch.object(video_utils, "get_video_full_info", side_effect=fake_full_info):
            tempo_ratio = aligner._effective_tempo_ratio(
                "/tmp/base.mkv",
                "/tmp/source.mp4",
                FrameSpan.of(lhs_frames),
                FrameSpan.of(rhs_frames),
            )
        result = audio_strategy.is_frame_rate_only_drift(
            mapping,
            tempo_ratio,
            lhs_nominal_fps=23.0,
            rhs_nominal_fps=24.0,
        )

        self.assertTrue(result)

    @parameterized.expand([
        ("below_positive", 1.000999, False),
        ("at_positive", 1.001, True),
        ("above_positive", 1.001001, True),
        ("below_negative", 0.999001, False),
        ("at_negative", 0.999, True),
        ("above_negative", 0.998999, True),
    ])
    def test_global_speed_classification_has_a_stable_ratio_threshold(
        self,
        _name: str,
        source_per_base: float,
        expected: bool,
    ):
        """The strategy-classification threshold must not depend on float artifacts."""
        self.assertEqual(audio_strategy.needs_fps_scaling(source_per_base), expected)


if __name__ == "__main__":
    unittest.main()
