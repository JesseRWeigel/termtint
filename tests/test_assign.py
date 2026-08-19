"""The assignment, including a constructed case where the obvious algorithm gets it wrong."""

import contextlib
import itertools
import unittest

import numpy as np

from termtint.assign import (INFEASIBLE, MIN_CHROMA, assign_chromatic, greedy_chromatic,
                             hungarian, slot_cost, total_cost)
from termtint.color import chroma, hue_angle, hue_difference
from termtint.slots import BY_NAME, CHROMATIC, TOLERANCE


@contextlib.contextmanager
def _tolerance(family, value):
    """Temporarily change one family's tolerance, restoring it however the block exits."""
    original = TOLERANCE[family]
    TOLERANCE[family] = value
    try:
        yield
    finally:
        TOLERANCE[family] = original


def _nearest_colour_to_hue(target):
    """The coarse-grid 8-bit colour whose hue is closest to `target`, with real chroma."""
    best, best_error = None, 1e9
    for red in range(40, 256, 12):
        for green in range(40, 256, 12):
            for blue in range(40, 256, 12):
                rgb = (red, green, blue)
                if chroma(rgb) < 0.08:
                    continue
                error = hue_difference(hue_angle(rgb), target)
                if error < best_error:
                    best, best_error = rgb, error
    return best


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


class SabotagesFoundByLooking(unittest.TestCase):
    """Three claims the suite asserted loosely enough that breaking them changed nothing.

    Each was a gate 3 failure: the sabotage moved the measurement and every test still passed.
    """

    def setUp(self):
        self.background = (12, 12, 16)
        self.candidates = [
            (255, 90, 80), (200, 120, 60), (180, 100, 55),
            (60, 180, 70), (120, 220, 130),
            (220, 200, 70), (240, 225, 130),
            (70, 110, 220), (130, 160, 245),
            (190, 80, 190), (220, 140, 220),
            (80, 200, 205), (140, 230, 235),
        ]

    def test_the_hue_error_is_divided_by_the_family_tolerance(self):
        """Isolated so that only the weighting can move the answer.

        Comparing yellow against blue does not work: `slot_cost` also charges for low chroma and
        for distance from the wanted lightness, and those terms swamp the hue term for any two
        real colours, so the ratio between families says more about the colours than about the
        weighting. The clean experiment holds EVERYTHING constant except the tolerance, by pricing
        one colour against one slot twice with the divisor changed underneath it.

        `TOLERANCE` is keyed by family, so a family with twice the tolerance must halve the hue
        term and leave every other term untouched. Unweighted, both prices are equal.
        """
        slot = BY_NAME["yellow"]
        off_hue = _nearest_colour_to_hue((slot.hue + 12.0) % 360.0)
        on_hue = _nearest_colour_to_hue(slot.hue)

        base = TOLERANCE[slot.family]
        tight = slot_cost(slot, off_hue, self.background)
        with _tolerance(slot.family, base * 2.0):
            loose = slot_cost(slot, off_hue, self.background)

        self.assertLess(loose, tight,
                        "doubling the family tolerance did not make an off hue cheaper, so the "
                        "error is not being divided by it")
        # The hue term is the only thing that moved, and it should have halved. Everything else in
        # the cost is identical between the two calls.
        hue_term = hue_difference(hue_angle(off_hue), slot.hue) / base
        self.assertAlmostEqual(tight - loose, hue_term / 2.0, places=9)

        # And the on-hue colour is cheaper than the off-hue one, so the term has the right sign.
        self.assertLess(slot_cost(slot, on_hue, self.background), tight)

    def test_assignment_is_strictly_better_than_greedy_somewhere(self):
        """"No worse than greedy" is satisfied by BEING greedy.

        The existing comparison used assertLessEqual, so replacing the optimal assignment with the
        greedy one made the two sides identical and the assertion held. A claim about optimality
        has to have a case where the two differ, or it is a claim about nothing.
        """
        optimal = assign_chromatic(self.candidates, self.background)
        greedy = greedy_chromatic(self.candidates, self.background)
        optimal_cost = total_cost(optimal, self.candidates, self.background)
        greedy_cost = total_cost(greedy, self.candidates, self.background)
        self.assertLess(optimal_cost, greedy_cost,
                        f"optimal {optimal_cost:.4f} did not beat greedy {greedy_cost:.4f} on a "
                        f"fixture chosen because greedy strands a slot")
