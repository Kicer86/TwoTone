import logging
import random
import unittest
from dataclasses import replace
from fractions import Fraction
from unittest.mock import Mock

import pysubs2

from twotone.tools.melt import mapping_validation
from twotone.tools.melt.audio_patcher import AudioPatchRequest, AudioStrategy, TimelineInterval, VideoToAudioTimeline
from twotone.tools.melt.matching_analysis import Discontinuity
from twotone.tools.melt.melt_common import AudioStreamRef
from twotone.tools.melt.pair_matcher import MappingRelation, SegmentsMappingResult
from twotone.tools.melt.regional_audio import _pieces
from twotone.tools.melt.regional_matching import Clock, Edge, Gap, Region, RegionalMapping, fit_clock
from twotone.tools.melt.regional_placement import Placement, PlacementPlan, plan_regions
from twotone.tools.melt.subtitle_alignment import SubtitleAlignment
from twotone.tools.melt.track_timeline import AudioCoverage


def edited_mapping():
    # 200 ms source-only, 100 ms base-only, then replace 80 ms with 40 ms.
    spans = [(0, 1000, 0, 1000), (1000, 2000, 1200, 2200),
             (2100, 3100, 2200, 3200), (3180, 4180, 3240, 4240)]
    regions = []
    for left, end, right, stop in spans:
        pairs = ((left, right), (left + 500, right + 500), (end - 40, stop - 40))
        regions.append(Region(Edge(pairs[0], pairs[0], "observed", pairs[0]),
                              Edge((end, stop), pairs[-1], "observed", pairs[-1]), pairs, right - left))
    gaps = tuple(Gap(kind, before.end.at_ms, after.start.at_ms)
                 for kind, before, after in zip(("rhs_only", "lhs_only", "replaced"), regions, regions[1:]))
    clock = Clock(1, tuple(r.offset_ms for r in regions), 0, None)
    pairs = [p for region in regions for p in region.observations]
    evidence = RegionalMapping(tuple(regions), gaps, clock, (), None, local_edits=True)
    return SegmentsMappingResult(pairs, {}, {}, MappingRelation.UNRESOLVED, 25, 25, regional=evidence)


def validate(match):
    return mapping_validation.validate_mapping(
        match, consumer="audio", lhs_id=1, rhs_id=2, max_temporary_frame_offset=100,
        logger=logging.getLogger("test.regional"), allow_regional=True,
    )


class RegionalPlacementTest(unittest.TestCase):
    def test_fractional_frame_splices_do_not_accumulate_sample_rounding(self):
        frame = Fraction(1001, 24)
        regions = tuple(Placement(i * 5 * frame, (i * 5 + 4) * frame, i * 4 * frame, (i + 1) * 4 * frame)
                        for i in range(1000))
        gaps = tuple(Gap("lhs_only", (a.base_end, a.source_end), (b.base_start, b.source_start))
                     for a, b in zip(regions, regions[1:]))
        duration = TimelineInterval(0, round(regions[-1].base_end))
        request = AudioPatchRequest(
            "", "", AudioStreamRef("source", 1, 1, None), None, (), duration, duration,
            VideoToAudioTimeline(0, 0), None, False, AudioStrategy.REGIONAL,
            placement=PlacementPlan(Fraction(1), regions, gaps),
        )
        timeline = Mock()
        rate = 44100
        timeline.audio_coverage.return_value = AudioCoverage(rate, 0, 200 * rate, None)
        pieces = _pieces(request, timeline, rate)
        self.assertEqual(len(pieces), 1999)
        for piece, region in zip(pieces[::2], regions, strict=True):
            self.assertEqual(piece.start, round(region.base_start * rate / 1000))
            self.assertEqual(piece.stop, round(region.base_end * rate / 1000))
        self.assertEqual(sum(p.stop - p.start for p in pieces), pieces[-1].stop)

    def test_output_may_start_within_a_millisecond_of_the_first_picture(self):
        frame = Fraction(1001, 24)
        for begin, fill in ((42, False), (42, True), (41, True)):
            with self.subTest(begin=begin, fill=fill):
                regions = (Placement(frame, 10 * frame, frame, 10 * frame),
                           Placement(20 * frame, 100 * frame, 10 * frame, 90 * frame))
                end = TimelineInterval(begin, round(100 * frame))
                request = AudioPatchRequest(
                    "", "", AudioStreamRef("source", 1, 1, None), AudioStreamRef("base", 1, 1, None), (), end, end,
                    VideoToAudioTimeline(0, 0), VideoToAudioTimeline(0, 0), fill, AudioStrategy.REGIONAL,
                    placement=PlacementPlan(Fraction(1), regions, ()),
                )
                timeline = Mock()
                timeline.audio_coverage.return_value = AudioCoverage(48000, 0, 10 * 48000, None)
                pieces = _pieces(request, timeline, 48000)
                # No sub-millisecond piece remains. FLAC cannot store it.
                self.assertEqual([(p.start, p.stop) for p in pieces],
                                 [(2002, 20020), (20020, 40040), (40040, 200200)])

    def test_a_single_early_cut_does_not_set_the_tempo_of_a_long_film(self):
        for seed in range(20):
            rnd = random.Random(seed)
            with self.subTest(seed=seed):
                self._check_transfer([
                    (stop, skipped, sorted({first, stop - 1, *rnd.sample(range(first, stop), (stop - first) // 500)}))
                    for first, stop, skipped in ((0, 7500, 0), (7500, 150000, 50))
                ])

    def test_dense_short_run_does_not_outweigh_two_sparse_long_runs(self):
        # The first five minutes supply more pairs than the following 48
        # minutes combined. Weighting each pair by its span alone misses
        # the end of the second region by 2.33 ms.
        self._check_transfer([
            (7500, 0, [0, 599, 1416, 1915, 2450, 2992, 3281, 3766, 4259, 5045, 5504, 5737, 6365, 6934, 7215, 7499]),
            (45000, 50, [7500, 16416, 17922, 44999]),
            (80000, 100, [45000, 70658, 72392, 79999]),
        ])

    def _check_transfer(self, spans):
        # Exact matches of a 25 fps and a 23.976 fps transfer, as rounded by Matroska.
        rate = Fraction(1001 * 25, 24000)
        regions, runs = [], []
        for stop, skipped, frames in spans:
            def times(i):
                return i * 40, round((i + skipped) * 40 * rate)

            run = tuple(map(times, frames))
            runs.append(run)
            regions.append(Region(Edge(run[0], run[0], "observed", run[0]),
                                  Edge(times(stop), run[-1], "observed", run[-1]), run, None))
        clock = fit_clock(tuple(runs), 1000 / 24)
        gaps = tuple(Gap("rhs_only", a.end.at_ms, b.start.at_ms) for a, b in zip(regions, regions[1:]))
        evidence = RegionalMapping(tuple(regions), gaps, clock, (), None, local_edits=True)
        self.assertEqual(len(plan_regions(evidence, ()).regions), len(spans))

    def test_confirmed_edits_form_separate_half_open_intervals(self):
        plan = validate(edited_mapping())
        self.assertEqual(plan.tempo, Fraction(1))
        self.assertEqual([(r.base_start, r.base_end, r.source_start, r.source_end) for r in plan.regions],
                         [(0, 1000, 0, 1000), (1000, 2000, 1200, 2200),
                          (2100, 3100, 2200, 3200), (3180, 4180, 3240, 4240)])
        self.assertEqual([g.kind for g in plan.gaps], ["rhs_only", "lhs_only", "replaced"])

    def test_incomplete_or_inconsistent_evidence_cannot_drive_an_executor(self):
        match = edited_mapping()
        evidence = match.regional
        first = evidence.regions[0]
        for change in (
            first._replace(end=first.end._replace(status="inferred")),
            first._replace(start=first.start._replace(at_ms=(0, None))),
            first._replace(observations=first.observations[::2]),
            first._replace(observations=((0, 0), (500, 530), (960, 960))),
            first._replace(end=first.end._replace(at_ms=(1000, 1030))),
        ):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                validate(match._replace(regional=replace(evidence, regions=(change, *evidence.regions[1:]))))
        for bad in (
            replace(evidence, clock=evidence.clock._replace(tempo=1.04)),
            replace(evidence, clock=evidence.clock._replace(tempo=None)),
            replace(evidence, local_edits=False),
            replace(evidence, gaps=evidence.gaps[:-1]),
            replace(evidence, gaps=(evidence.gaps[0]._replace(kind="unresolved"), *evidence.gaps[1:])),
            replace(evidence, pts_defects=((0, 1, 0, 2, 1),)),
        ):
            with self.subTest(evidence=bad), self.assertRaises(RuntimeError):
                validate(match._replace(regional=bad))

    def test_cues_split_at_cuts_and_disappear_only_in_removed_material(self):
        match = edited_mapping()
        cues = pysubs2.SSAFile()
        cues.events = [
            pysubs2.SSAEvent(start=950, end=1300, text="split", style="A"),
            pysubs2.SSAEvent(start=1050, end=1250, text="removed"),
            pysubs2.SSAEvent(start=2200, end=2300, text="base gap"),
            pysubs2.SSAEvent(start=3240, end=3350, text="replacement"),
        ]
        SubtitleAlignment.retime_content(
            cues, match, source_mapping_to_video_ms=50, output_mapping_to_video_ms=100,
            source_description="test", placement=validate(match),
        )
        self.assertEqual([(cue.start, cue.end, cue.text) for cue in cues], [
            (1000, 1100, "split"), (1100, 1150, "split"),
            (2050, 2100, "base gap"), (2200, 2250, "base gap"),
            (3190, 3200, "replacement"), (3280, 3340, "replacement"),
        ])
        self.assertEqual([cue.style for cue in cues[:2]], ["A", "A"])

    def test_a_cut_fragment_too_short_to_store_is_dropped(self):
        match = edited_mapping()
        cues = pysubs2.SSAFile()
        cues.events = [
            pysubs2.SSAEvent(start=500, end=1204, text="ends just after the cut"),
            pysubs2.SSAEvent(start=1050, end=1203, text="removed but for 3 ms"),
        ]
        plan = validate(match)
        SubtitleAlignment.retime_content(
            cues, match, source_mapping_to_video_ms=0, output_mapping_to_video_ms=0,
            source_description="test", placement=plan,
        )
        self.assertEqual([(cue.start, cue.end) for cue in cues], [(500, 1000)])
        cues.events = [pysubs2.SSAEvent(start=500, end=503, text="whole")]
        with self.assertRaisesRegex(RuntimeError, "Cannot represent"):
            SubtitleAlignment.retime_content(
                cues, match, source_mapping_to_video_ms=0, output_mapping_to_video_ms=0,
                source_description="test", placement=plan,
            )

    def test_comments_do_not_restrict_retiming(self):
        match = edited_mapping()
        cues = pysubs2.SSAFile()
        cues.events = [
            pysubs2.SSAEvent(start=950, end=1300, text=r"{\k20}template", effect="karaoke", type="Comment"),
            pysubs2.SSAEvent(start=100, end=300, text="shown"),
        ]
        SubtitleAlignment.retime_content(
            cues, match, source_mapping_to_video_ms=0, output_mapping_to_video_ms=0,
            source_description="test", placement=validate(match),
        )
        self.assertEqual([cue.text for cue in cues], ["shown"])

    def test_only_the_outer_tail_can_stop_at_the_last_verified_picture_start(self):
        match = edited_mapping()
        evidence = match.regional
        last = evidence.regions[-1]
        tail = last._replace(end=last.end._replace(status="unresolved", at_ms=(None, None)))
        bounded = replace(evidence, regions=(*evidence.regions[:-1], tail))
        plan = validate(match._replace(regional=bounded))
        self.assertEqual((plan.regions[-1].base_end, plan.regions[-1].source_end), last.end.support)

    def test_separate_unexplained_step_is_not_authorized_by_a_cut(self):
        match = edited_mapping()
        with self.assertRaisesRegex(RuntimeError, "unexplained frame step"):
            validate(match._replace(content_discontinuities=(Discontinuity(0, 500, 0, 500, 120),)))

    def test_refuse_empty_track_and_timed_effects_across_a_cut(self):
        match = edited_mapping()
        for start, text, reason in ((1050, "missing", "no cues"), (950, r"{\k20}song", "timed effects")):
            with self.subTest(text=text), self.assertRaisesRegex(RuntimeError, reason):
                cues = pysubs2.SSAFile()
                cues.append(pysubs2.SSAEvent(start=start, end=1100, text=text))
                SubtitleAlignment.retime_content(
                    cues, match, source_mapping_to_video_ms=0, output_mapping_to_video_ms=0,
                    source_description="test", placement=validate(match),
                )
