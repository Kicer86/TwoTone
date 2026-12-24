import unittest

from twotone.tools.melt.ordered_matching import Candidate, discover


class OrderedMatchingTests(unittest.TestCase):
    def test_intermission_in_either_direction(self):
        before = ((0, 0), (3000, 3000), (6000, 6000))
        after = ((9000, 609000), (12000, 612000))
        for runs in ((before, after), tuple(tuple((r, l) for l, r in run) for run in (before, after))):
            result = discover([Candidate(l, r, 0) for run in runs for l, r in run])
            self.assertEqual(result.runs, runs)
            self.assertFalse(result.alternative)

    def test_opposing_edits_keep_short_middle(self):
        runs = (((0, 0), (3000, 3000)), ((5000, 9000), (5400, 9400)), ((12000, 12000), (15000, 15000)))
        self.assertEqual(discover([Candidate(*p, 0) for run in runs for p in run]).runs, runs)

    def test_local_winner_loses_to_sequence_and_unrelated_ends_are_free(self):
        run = ((1000, 3000), (3000, 5000), (5000, 7000), (7000, 9000))
        candidates = [Candidate(*p, 12) for p in run]
        candidates.extend([Candidate(3000, 6100, 0), Candidate(4000, 80000, 1), Candidate(50000, 90001, 4)])
        self.assertEqual(discover(candidates).runs, (run,))

    def test_two_equal_sequences_stay_ambiguous(self):
        copies = [tuple((i, i + shift) for i in range(0, 10000, 2000)) for shift in (0, 30000)]
        result = discover([Candidate(*p, 0) for run in copies for p in run])
        self.assertCountEqual([result.runs[0], result.alternative], copies)

    def test_isolated_match_after_edit_does_not_make_a_second_path(self):
        run = ((0, 0), (2000, 2000), (4000, 4000))
        result = discover([Candidate(*p, 0) for p in run] + [Candidate(6000, 606000, 0)])
        self.assertEqual(result.runs, (run,))
        self.assertFalse(result.alternative)

    def test_skip_many_incompatible_matches_during_intermission(self):
        before = ((0, 0), (2000, 2000), (4000, 4000))
        after = ((606000, 6000), (608000, 8000))
        noise = [Candidate(5000 + i * 1000, 500000, 4) for i in range(300)]
        result = discover([Candidate(*p, 0) for p in before + after] + noise)
        self.assertEqual(result.runs, (before, after))
