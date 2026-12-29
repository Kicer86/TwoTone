import logging
import os
import unittest
from unittest.mock import Mock

from twotone.tools.melt import mapping_validation, matching_analysis
from twotone.tools.melt.matching_analysis import Discontinuity
from twotone.tools.melt.pair_matcher import MappingRelation, SegmentsMappingResult
from twotone.tools.melt.regional_matching import Clock, Gap, RegionalMapping


def _frames(timestamps: list[int], frame_ids: list[int]) -> dict[int, dict]:
    return {
        timestamp: {"frame_id": frame_id, "path": None}
        for timestamp, frame_id in zip(timestamps, frame_ids)
    }


def _matching(**fields) -> SegmentsMappingResult:
    mapping = fields.pop("mapping", [(0, 0), (60000, 60000)])
    return SegmentsMappingResult(
        mapping=mapping,
        lhs_all_frames=fields.pop("lhs_all_frames", {}),
        rhs_all_frames=fields.pop("rhs_all_frames", {}),
        relation=fields.pop("relation", MappingRelation.GLOBAL_LINEAR),
        lhs_fps=25.0,
        rhs_fps=25.0,
        **fields,
    )


GAP = Discontinuity(100000, 200000, 100000, 180000, -20000)
TIMING_STEP = Discontinuity(1600000, 1700000, 1600000, 1703000, -3000)


class MappingValidationTest(unittest.TestCase):
    def _validate(
        self,
        matching: SegmentsMappingResult,
        consumer: str = "audio",
        *,
        lhs_id: int = 1,
        rhs_id: int = 2,
        max_temporary_frame_offset: float = mapping_validation.DEFAULT_MAX_TEMPORARY_FRAME_OFFSET,
        context_label: str | None = None,
    ) -> None:
        mapping_validation.validate_mapping(
            matching,
            consumer=consumer,
            lhs_id=lhs_id,
            rhs_id=rhs_id,
            max_temporary_frame_offset=max_temporary_frame_offset,
            logger=logging.getLogger("test.mapping_validation"),
            context_label=context_label,
        )

    def test_accepts_continuous_mapping(self):
        self._validate(_matching())

    def test_internal_edits_cannot_be_authorized_by_temporary_offset_limit(self):
        pairs = [(0, 0), (1000, 1000), (2000, 1800), (3000, 3000)]
        steps = (Discontinuity(1000, 2000, 1000, 1800, 200),
                 Discontinuity(2000, 3000, 1800, 3000, -200))
        regional = RegionalMapping(
            (), (Gap("lhs_only", (1200, 1200), (1400, 1200)), Gap("rhs_only", (2200, 2000), (2200, 2200))),
            Clock(1, (0, -200, 0), 0, None), (), None, local_edits=True,
        )
        matching = _matching(
            mapping=pairs, regional=regional, content_discontinuities=steps,
            lhs_all_frames=_frames([l for l, _ in pairs], [0, 25, 50, 75]),
            rhs_all_frames=_frames([r for _, r in pairs], [0, 25, 45, 75]),
        )
        with self.assertLogs("test.mapping_validation", "WARNING") as logs, \
             self.assertRaisesRegex(RuntimeError, "internal edit"):
            self._validate(matching, max_temporary_frame_offset=100)
        self.assertNotIn("Accepting temporary", " ".join(logs.output))
        self.assertNotIn("--max-temporary-frame-offset", " ".join(logs.output))

    def test_regional_ratio_excludes_an_intermission_and_retains_speed_limits(self):
        gap = Gap("rhs_only", (3000, 3000), (3000, 603000))
        for tempo, reason in ((1, "internal edit"), (1.5, "1.500x"), (None, "internal edit")):
            with self.subTest(tempo=tempo):
                regional = RegionalMapping((), (gap,), Clock(tempo, (), None, None), (), None, local_edits=True)
                matching = _matching(mapping=[(0, 0), (6000, 606000)], regional=regional,
                                     relation=MappingRelation.UNRESOLVED)
                with self.assertRaisesRegex(RuntimeError, reason):
                    self._validate(matching)

    def test_regional_ambiguity_pts_and_order_refuse_even_with_a_candidate_line(self):
        regional = RegionalMapping((), (), Clock(1, (), 0, None), (), None)
        for evidence, reason in (
            (RegionalMapping((), (), regional.clock, (), "competing paths"), "competing paths"),
            (RegionalMapping((), (), regional.clock, (TIMING_STEP,), None), "PTS step"),
            (RegionalMapping((), (Gap("unresolved", (1000, 1000), (2000, 3000)),),
                             regional.clock, (), None), "unresolved gap"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(RuntimeError, reason):
                self._validate(_matching(regional=evidence), max_temporary_frame_offset=100)
        with self.assertRaisesRegex(RuntimeError, "order.*2000"):
            self._validate(_matching(mapping=[(0, 0), (1000, 2000), (2000, 1000), (3000, 3000)]))

    def test_refuses_unresolved_relation_with_its_reason(self):
        reason = "50% of 20 matched pairs lie off the best line (limit 25%)"
        with self.assertLogs("test.mapping_validation", level="ERROR"), \
             self.assertRaises(RuntimeError) as raised:
            self._validate(
                _matching(
                    relation=MappingRelation.UNRESOLVED,
                    unresolved_reason=reason,
                ),
                context_label="output #3",
            )
        self.assertIn(
            "Content matching failed for output #3: "
            "base file #1 ↔ source file #2. Cannot align audio: the matched video "
            f"content does not support one time offset with a constant playback speed ({reason}).",
            str(raised.exception),
        )

    def test_temporary_frame_offset_limit_allows_only_compensated_excursion(self):
        lhs_timestamps = [0, 1000, 2000, 3000]
        rhs_timestamps = [0, 1000, 1800, 3000]
        mapping = list(zip(lhs_timestamps, rhs_timestamps))
        lhs_frames = _frames(lhs_timestamps, [0, 25, 50, 75])
        rhs_frames = _frames(rhs_timestamps, [0, 25, 45, 75])
        gaps = matching_analysis.find_global_linear_content_discontinuities(
            mapping, lhs_frames, rhs_frames,
            frame_slope=1.0, lhs_fps=25.0, rhs_fps=25.0,
        )
        self.assertEqual([gap[4] for gap in gaps], [200, -200])

        dump = Mock(return_value="/tmp/debug")

        def matching(content: list[Discontinuity]) -> SegmentsMappingResult:
            return _matching(
                mapping=mapping,
                lhs_all_frames=lhs_frames,
                rhs_all_frames=rhs_frames,
                relation=MappingRelation.GLOBAL_LINEAR,
                content_discontinuities=tuple(content),
                dump_content_discontinuities=dump,
            )

        with self.assertLogs("test.mapping_validation", level="WARNING") as captured:
            self._validate(matching(gaps), max_temporary_frame_offset=5.0)
        self.assertTrue(any(
            "Accepting temporary 5-frame alignment offset" in message
            and "00:00:02,000 (2000 ms)" in message
            and "00:00:01,800 (1800 ms)" in message
            for message in captured.output
        ))
        # An accepted offset needs no frame diagnostics.
        dump.assert_not_called()

        # One step alone does not return to the outer offset.
        with self.assertLogs("test.mapping_validation", level="ERROR"), \
             self.assertRaisesRegex(RuntimeError, "local frame-sequence difference"):
            self._validate(matching(gaps[:1]), max_temporary_frame_offset=5.0)
        dump.assert_called_once_with(gaps[:1])

        # A return to the same decoded offset alone cannot explain two
        # same-direction residuals, or an independent PTS defect.
        for result, reason in (
            (matching([gaps[0], gaps[1]._replace(deficit_ms=200)]), "local frame-sequence difference"),
            (matching([gaps[0], gaps[1]._replace(deficit_ms=-80)]), "local frame-sequence difference"),
            (matching(gaps)._replace(timing_discontinuities=(TIMING_STEP,)), "PTS step"),
        ):
            with self.subTest(reason=reason), self.assertLogs("test.mapping_validation", "WARNING") as logs, \
                 self.assertRaisesRegex(RuntimeError, reason):
                self._validate(result, max_temporary_frame_offset=5)
            self.assertNotIn("Accepting temporary", " ".join(logs.output))

    def test_default_temporary_frame_offset_limit_rejects_three_frames(self):
        lhs_timestamps = [0, 1000, 2000, 3000]
        rhs_timestamps = [0, 1000, 1880, 3000]
        mapping = list(zip(lhs_timestamps, rhs_timestamps))
        lhs_frames = _frames(lhs_timestamps, [0, 25, 50, 75])
        rhs_frames = _frames(rhs_timestamps, [0, 25, 47, 75])
        gaps = matching_analysis.find_global_linear_content_discontinuities(
            mapping, lhs_frames, rhs_frames,
            frame_slope=1.0, lhs_fps=25.0, rhs_fps=25.0,
        )
        self.assertEqual([gap[4] for gap in gaps], [120, -120])

        with self.assertLogs("test.mapping_validation", level="ERROR"), \
             self.assertRaises(RuntimeError) as raised:
            self._validate(_matching(
                mapping=mapping,
                lhs_all_frames=lhs_frames,
                rhs_all_frames=rhs_frames,
                relation=MappingRelation.GLOBAL_LINEAR,
                content_discontinuities=tuple(gaps),
            ))
        self.assertIn("local frame-sequence difference", str(raised.exception))
        self.assertIn("--max-temporary-frame-offset 3", str(raised.exception))

    def test_compensating_discontinuity_reports_outer_offset_and_inner_shift(self):
        lhs_frames = {
            2473639: {"frame_id": 59307},
            2476726: {"frame_id": 59381},
            2485901: {"frame_id": 59601},
        }
        rhs_frames = {
            2473558: {"frame_id": 59306},
            2476853: {"frame_id": 59385},
            2485821: {"frame_id": 59600},
        }
        gaps = (
            Discontinuity(2473639, 2476726, 2473558, 2476853, -209),
            Discontinuity(2476726, 2485901, 2476853, 2485821, 209),
        )

        dump = Mock(return_value="/tmp/debug")
        with self.assertLogs("test.mapping_validation", level="DEBUG") as captured, \
             self.assertRaises(RuntimeError) as raised:
            self._validate(
                _matching(
                    lhs_all_frames=lhs_frames,
                    rhs_all_frames=rhs_frames,
                    relation=MappingRelation.GLOBAL_LINEAR,
                    content_discontinuities=gaps,
                    dump_content_discontinuities=dump,
                ),
                lhs_id=2,
                rhs_id=1,
                context_label="episode #4",
            )
        dump.assert_called_once_with(list(gaps))

        summary = next(
            message for message in captured.output
            if "Local frame-sequence difference" in message
        )
        self.assertTrue(any(
            "Content matching failed for episode #4: "
            "base file #2 ↔ source file #1." in message
            for message in captured.output
        ))
        self.assertIn(
            "first and last matched frames use the same 1-frame offset "
            "(base file #2 = source file #1 + 1)",
            summary,
        )
        self.assertIn("inside this range the match shifts by 5 frames", summary)
        self.assertIn(
            "base file #2: frames 59307-59601; "
            "00:41:13,639-00:41:25,901 (2473639-2485901 ms)",
            summary,
        )
        self.assertIn(
            "source file #1: frames 59306-59600; "
            "00:41:13,558-00:41:25,821 (2473558-2485821 ms)",
            summary,
        )
        details_path = os.path.join("/tmp/debug", "details.txt")
        self.assertTrue(any(
            f"Full frame diagnostics: {details_path}" in message
            for message in captured.output
        ))
        self.assertIn("Inspect the reported region", str(raised.exception))
        self.assertIn(
            "Content matching failed for episode #4: "
            "base file #2 ↔ source file #1.",
            str(raised.exception),
        )
        self.assertIn(details_path, str(raised.exception))
        self.assertIn(
            "--max-temporary-frame-offset 5",
            str(raised.exception),
        )
        self.assertIn("report a PairMatcher bug", str(raised.exception))
        self.assertIn("include /tmp/debug", str(raised.exception))

    def test_permanent_discontinuity_does_not_suggest_temporary_offset_option(self):
        with self.assertLogs("test.mapping_validation", level="DEBUG"), \
             self.assertRaises(RuntimeError) as raised:
            self._validate(_matching(
                lhs_all_frames={0: {"frame_id": 0}, 1000: {"frame_id": 25}},
                rhs_all_frames={0: {"frame_id": 0}, 1200: {"frame_id": 30}},
                relation=MappingRelation.GLOBAL_LINEAR,
                content_discontinuities=(Discontinuity(0, 1000, 0, 1200, -200),),
                dump_content_discontinuities=Mock(return_value="/tmp/debug"),
            ))

        message = str(raised.exception)
        self.assertIn("Inspect the reported region", message)
        self.assertIn("report a PairMatcher bug", message)
        self.assertNotIn("--max-temporary-frame-offset", message)

    def test_frame_exact_content_gap_is_reported_before_timing_step(self):
        with self.assertLogs("test.mapping_validation", level="ERROR"), \
             self.assertRaisesRegex(RuntimeError, "local frame-sequence difference"):
            self._validate(_matching(
                lhs_all_frames={0: {"frame_id": 0}, 1000: {"frame_id": 25}},
                rhs_all_frames={0: {"frame_id": 0}, 1200: {"frame_id": 30}},
                relation=MappingRelation.GLOBAL_LINEAR,
                content_discontinuities=(Discontinuity(0, 1000, 0, 1200, -200),),
                timing_discontinuities=(TIMING_STEP,),
            ))

    def test_accepts_a_plausible_speed_change(self):
        # 20 fps frames shown at 25 fps: a real 0.8x speed change.
        self._validate(_matching(
            mapping=[(0, 0), (60000, 48000)],
            relation=MappingRelation.GLOBAL_LINEAR,
        ))

    def test_refuses_an_implausible_speed_change_for_any_relation(self):
        for relation, mapping in (
            (MappingRelation.GLOBAL_LINEAR, [(0, 0), (30000, 12000), (60000, 24000)]),
            (MappingRelation.UNRESOLVED, [(0, 0), (30000, 45000), (60000, 90000)]),
        ):
            with self.subTest(relation=relation), \
                 self.assertRaises(RuntimeError) as raised:
                self._validate(
                    _matching(mapping=mapping, relation=relation),
                    context_label="output #3",
                )
            self.assertIn(
                "Content matching failed for output #3: "
                "base file #1 ↔ source file #2.",
                str(raised.exception),
            )
            self.assertRegex(
                str(raised.exception),
                "Cannot align audio: .* #2 plays at (0.400|1.500)x the speed of #1",
            )

    def test_implausible_speed_is_reported_before_content_gaps(self):
        with self.assertRaisesRegex(RuntimeError, "most likely matched incorrectly"):
            self._validate(_matching(
                mapping=[(0, 0), (60000, 24000)],
                relation=MappingRelation.GLOBAL_LINEAR,
                content_discontinuities=(GAP,),
                timing_discontinuities=(TIMING_STEP,),
            ))

    def test_refuses_empty_mapping(self):
        with self.assertRaises(RuntimeError) as raised:
            self._validate(_matching(mapping=[]), context_label="output #3")
        self.assertIn(
            "Content matching failed for output #3: "
            "base file #1 ↔ source file #2.",
            str(raised.exception),
        )
        self.assertIn("no shared video timeline mapping", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
