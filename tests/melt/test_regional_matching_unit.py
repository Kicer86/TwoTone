import unittest
from dataclasses import replace
from fractions import Fraction
from random import Random
from unittest.mock import Mock, patch

from twotone.tools.melt.frame_comparison import MatchingSide
from twotone.tools.melt.ordered_matching import Discovery
from twotone.tools.melt.regional_matching import RegionalSearch, fit_clock, partition
from twotone.tools.utils.media_analysis import FrameTimeline
from twotone.tools.utils.video_utils import FrameObservation


class RegionalClockTest(unittest.TestCase):
    def test_intermission_does_not_change_tempo(self):
        for ratio in (1, 24 / 25, 25 / 24):
            runs = tuple(tuple((i * 3000, i * 3000 * ratio + offset) for i in indices)
                         for indices, offset in ((range(5), 0), (range(5, 10), 600000)))
            clock = fit_clock(runs, 40)
            self.assertAlmostEqual(clock.tempo, ratio)
            self.assertAlmostEqual(clock.offsets[0], 0)
            self.assertAlmostEqual(clock.offsets[1], 600000)
            self.assertIsNone(clock.uncertainty)

    def test_dense_cluster_cannot_outvote_separated_support(self):
        cluster = [(40000 + i * 40, 40000 + i * 40.2) for i in range(100)]
        runs = (tuple(sorted(cluster + [(i, i) for i in range(0, 100001, 10000) if i != 40000])),
                ((200000, 210000), (300000, 310000)))
        self.assertAlmostEqual(fit_clock(runs, 40).tempo, 1)

    def test_rate_disagreement_is_not_variable_speed_evidence(self):
        runs = (((0, 0), (5000, 5000), (10000, 10000)),
                ((12000, 16000), (17000, 16500), (22000, 17000)))
        clock = fit_clock(runs, 40)
        self.assertIsNone(clock.tempo)
        self.assertTrue(clock.uncertainty)

    def test_isolated_excursion_does_not_set_the_rate(self):
        for shifted in ({5}, set(range(5, 12)), {0}, {11}):
            pairs = [(i * 100000, i * 100000 - (600 if i in shifted else 0)) for i in range(12)]
            runs = partition(pairs, set(), 40)
            self.assertEqual(len(runs), 3 if shifted == {5} else 2)
            self.assertEqual(fit_clock(runs, 40).tempo, 1)


class RegionalSearchTest(unittest.TestCase):
    def setUp(self):
        comparison = Mock()
        self.lhs = comparison.lhs = MatchingSide.create("", "", 25, None, "")
        self.rhs = comparison.rhs = MatchingSide.create("", "", 25, None, "")
        comparison.phash.get.return_value = 0
        self.comparison = comparison

    def test_exact_half_open_extent_and_inferred_support(self):
        timeline = FrameTimeline(tuple(FrameObservation(i, i, Fraction(1, 24)) for i in range(5)),
                                 Fraction(2), Fraction(2) + Fraction(5, 24))
        self.lhs.all_frames = timeline.legacy_frames("left")
        self.rhs.all_frames = timeline.legacy_frames("right")
        search = RegionalSearch(self.comparison, timeline, replace(timeline, stream_end=None))
        pairs = [(42, 42), (125, 125)]
        result = search.analyze(pairs, Discovery(), (), (), certified=True)
        self.assertEqual(result.regions[0].start.at_ms, (Fraction(1000, 24),) * 2)
        self.assertEqual(result.regions[0].end.at_ms, (Fraction(4000, 24),) * 2)
        support = {(0, 0): (0, 42), (167, 167): (167, 167)}
        result = search.with_boundaries(result, [(0, 0), *pairs, (167, 167)], support)
        region, = result.regions
        self.assertEqual(region.start.status, "inferred")
        self.assertEqual(region.start.support, (0, 42))
        self.assertEqual(region.end.at_ms, (Fraction(5000, 24), None))
        self.assertEqual(region.end.status, "unresolved")
        self.assertEqual(region.observations, tuple(pairs))

    def test_equal_length_replacement_inside_a_long_bracket(self):
        pairs = [(t, t) for t in (0, 100000, 200000, 300000)]
        for side in (self.lhs, self.rhs):
            side.all_frames = {i * 40: {"frame_id": i, "path": None} for i in range(7501)}
            side.normalized_frames = {t: {"frame_id": t // 40, "path": str(t)} for t, _ in pairs}
        search = RegionalSearch(self.comparison, None, None)

        def pictures(view, times):
            return [Random(t + int(view.source is self.rhs and 249920 <= t < 250120)).getrandbits(256)
                    for t in times]

        with patch.object(search, "_pictures", side_effect=pictures):
            result = search.analyze(pairs, Discovery(), (), (), certified=True)
        gap, = result.gaps
        self.assertEqual((gap.kind, gap.start_ms, gap.end_ms),
                         ("replaced", (249920, 249920), (250120, 250120)))

    def test_pts_jump_between_discovered_runs_is_not_an_insertion(self):
        self.lhs.all_frames = {i * 40: {"frame_id": i, "path": None} for i in range(301)}
        self.rhs.all_frames = {i * 40 + (3000 if i >= 150 else 0): {"frame_id": i, "path": None}
                               for i in range(301)}
        pairs = list(zip(list(self.lhs.all_frames)[::30], list(self.rhs.all_frames)[::30]))
        discovery = Discovery((tuple(pairs[:5]), tuple(pairs[5:])))
        result = RegionalSearch(self.comparison, None, None).analyze(pairs, discovery, (), (), certified=False)
        self.assertEqual(result.gaps[0].kind, "unresolved")
        self.assertEqual(result.pts_defects, ((4800, 6000, 4800, 9000, -3000),))
        self.assertEqual(result.clock.tempo, 1)

    def test_localize_insertion_without_decoding_the_whole_bracket(self):
        for length in (1, 15, 15000):
            with self.subTest(length=length):
                cut = 3791
                pairs = [(i * 40, (i + (length if i >= cut else 0)) * 40)
                         for i in range(0, 10001, 2500)]
                for k, side in enumerate((self.lhs, self.rhs)):
                    side.all_frames = {i * 40: {"frame_id": i, "path": None}
                                       for i in range(10001 + k * length)}
                    side.normalized_frames = {p[k]: {"frame_id": p[k] // 40, "path": str(p[k])}
                                              for p in pairs}
                search = RegionalSearch(self.comparison, None, None)
                seen = set()

                def pictures(view, times):
                    values = []
                    for t in times:
                        seen.add((view.source.label, t))
                        index = t // 40
                        if view.source is self.rhs and index >= cut:
                            index = index - length if index >= cut + length else -100000 - index
                        values.append(Random(index).getrandbits(256))
                    return values

                self.lhs.label, self.rhs.label = "lhs", "rhs"
                with patch.object(search, "_pictures", side_effect=pictures):
                    result = search.analyze(pairs, Discovery(), (), (), certified=length == 1)
                gap, = result.gaps
                self.assertEqual(gap.kind, "rhs_only")
                self.assertEqual(gap.start_ms, (cut * 40, cut * 40))
                self.assertEqual(gap.end_ms, (cut * 40, (cut + length) * 40))
                self.assertEqual(result.clock.tempo, 1)
                self.assertLessEqual(len(seen), 512)
