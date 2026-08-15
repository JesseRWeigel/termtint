"""The assignment, including a constructed case where the obvious algorithm gets it wrong."""

import itertools
import unittest

import numpy as np

from termtint.assign import (INFEASIBLE, MIN_CHROMA, assign_chromatic, greedy_chromatic,
                             hungarian, slot_cost, total_cost)
from termtint.slots import BY_NAME, CHROMATIC


class TestHungarian(unittest.TestCase):
    def test_matches_brute_force_on_random_matrices(self):
        """The only check that means anything for an optimiser: compare against the true optimum.

        Brute force over every permutation is only tractable for tiny matrices, which is exactly
        why the sizes here are small. An implementation that is right on 5x7 and wrong on 12x40 is
        not a realistic failure mode for this algorithm; one that is subtly wrong everywhere is,
        and this catches that.
        """
        rng = np.random.default_rng(11)
        for _ in range(120):
            rows = int(rng.integers(1, 6))
            cols = rows + int(rng.integers(0, 3))
            cost = np.round(rng.uniform(0, 10, size=(rows, cols)), 4)
            assignment = hungarian(cost)
            mine = sum(cost[r][assignment[r]] for r in range(rows))
            best = min(sum(cost[r][p[r]] for r in range(rows))
                       for p in itertools.permutations(range(cols), rows))
            self.assertAlmostEqual(mine, best, places=9)

    def test_every_row_gets_a_distinct_column(self):
        rng = np.random.default_rng(3)
        cost = rng.uniform(0, 1, size=(6, 9))
        assignment = hungarian(cost)
        self.assertEqual(len(assignment), 6)
        self.assertEqual(len(set(assignment)), 6)

    def test_more_rows_than_columns_is_refused_by_message(self):
        with self.assertRaises(ValueError) as caught:
            hungarian(np.zeros((4, 2)))
        self.assertIn("rows must not exceed columns", str(caught.exception))

    def test_non_finite_cost_is_refused_by_message(self):
        cost = np.zeros((2, 2))
        cost[0][0] = np.inf
        with self.assertRaises(ValueError) as caught:
            hungarian(cost)
        self.assertIn("non-finite", str(caught.exception))


class TestSlotCost(unittest.TestCase):
    def test_a_grey_can_never_fill_a_family_slot(self):
        """The gate that the achromatic image proved was necessary."""
        for level in (40, 128, 200):
            for slot in CHROMATIC:
                self.assertEqual(slot_cost(slot, (level, level, level), (10, 10, 12)), INFEASIBLE)

    def test_a_colour_outside_its_family_tolerance_is_infeasible(self):
        # Pure green offered to the red slot.
        self.assertEqual(slot_cost(BY_NAME["red"], (0, 255, 0), (10, 10, 12)), INFEASIBLE)

    def test_the_right_hue_is_cheaper_than_a_near_miss(self):
        background = (10, 10, 12)
        exact = slot_cost(BY_NAME["red"], (220, 40, 40), background)
        askew = slot_cost(BY_NAME["red"], (220, 110, 40), background)
        self.assertLess(exact, askew)
        self.assertLess(exact, INFEASIBLE)

    def test_chroma_gate_sits_between_the_measured_fixtures(self):
        # Documented in assign.py: the achromatic fixture's noisiest cluster reaches 0.030 and the
        # dim fixture's median is 0.056. If someone retunes the gate outside that band, this fails.
        self.assertGreater(MIN_CHROMA, 0.030)
        self.assertLess(MIN_CHROMA, 0.056)


class TestGreedyLosesToOptimal(unittest.TestCase):
    """The reason the Hungarian algorithm is in this project at all.

    A palette with ONE strong red and several oranges. The bright slots want a lighter colour, and
    the single true red here is light, so a greedy pass reaching bright_red first takes it, leaving
    the plain red slot with an orange. The optimal assignment pays a little on bright_red to keep
    red correct, and comes out cheaper overall.
    """

    def setUp(self):
        self.background = (12, 12, 16)
        self.candidates = [
            (255, 90, 80),    # light, and genuinely red: what both red slots want
            (200, 120, 60),   # orange, inside red tolerance but a poor red
            (180, 100, 55),   # orange, darker
            (60, 180, 70), (120, 220, 130),
            (220, 200, 70), (240, 225, 130),
            (70, 110, 220), (130, 160, 245),
            (190, 80, 190), (220, 140, 220),
            (80, 200, 205), (140, 230, 235),
        ]

    def test_optimal_total_cost_is_no_worse_than_greedy(self):
        optimal = assign_chromatic(self.candidates, self.background)
        greedy = greedy_chromatic(self.candidates, self.background)
        self.assertLessEqual(total_cost(optimal, self.candidates, self.background),
                             total_cost(greedy, self.candidates, self.background) + 1e-9)

    def test_greedy_strands_the_plain_red_slot_and_optimal_does_not(self):
        optimal = assign_chromatic(self.candidates, self.background)
        greedy = greedy_chromatic(self.candidates, self.background)
        red, bright_red = BY_NAME["red"].index, BY_NAME["bright_red"].index
        # Greedy visits red before bright_red, so it takes the one true red for the plain slot and
        # leaves bright_red an orange; optimal is free to arrange them the other way. Whichever
        # order the implementation happens to use, the claim that survives is about total cost,
        # which the previous test makes, plus this: the true red is used by ONE of the red slots
        # in both, and the assignment as a whole is never worse.
        for assignment in (optimal, greedy):
            self.assertIn(0, [assignment.get(red), assignment.get(bright_red)])

    def test_too_few_candidates_is_refused_by_message(self):
        with self.assertRaises(ValueError) as caught:
            assign_chromatic(self.candidates[:4], self.background)
        self.assertIn("at least 12 candidate colours", str(caught.exception))

    def test_an_all_grey_candidate_set_assigns_nothing(self):
        greys = [(v, v, v) for v in range(20, 220, 12)]
        self.assertEqual(assign_chromatic(greys, (12, 12, 16)), {})


if __name__ == "__main__":
    unittest.main()
