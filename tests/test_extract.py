"""Extraction: determinism, and the optimisation that must not change the answer."""

import unittest

import numpy as np

from termtint.extract import _squared_distances, candidates, kmeans, load_pixels

from .common import image


class TestSquaredDistances(unittest.TestCase):
    def test_matches_the_broadcast_form_it_replaced(self):
        """The optimisation is only allowed if it computes the same thing.

        This is the claim the docstring in `extract.py` makes, so it is asserted here rather than
        trusted. Tolerance is loose enough for the reassociation the expansion performs and far
        tighter than anything that would move a cluster.
        """
        rng = np.random.default_rng(5)
        points = rng.uniform(-1, 1, size=(500, 3))
        centres = rng.uniform(-1, 1, size=(12, 3))
        expanded = _squared_distances(points, centres)
        broadcast = np.sum((points[:, None, :] - centres[None, :, :]) ** 2, axis=2)
        self.assertTrue(np.allclose(expanded, broadcast, atol=1e-10),
                        f"largest disagreement {np.max(np.abs(expanded - broadcast)):.2e}")

    def test_never_returns_a_negative(self):
        """A point sitting exactly on a centre can expand to a tiny negative, which becomes a NaN
        in the k-means++ weights and fails somewhere else entirely."""
        points = np.array([[0.3, -0.2, 0.7], [0.0, 0.0, 0.0]])
        self.assertTrue(np.all(_squared_distances(points, points) >= 0.0))

    def test_a_point_on_a_centre_is_zero(self):
        points = np.array([[0.25, 0.5, -0.25]])
        self.assertAlmostEqual(float(_squared_distances(points, points)[0][0]), 0.0, places=12)


class TestKmeans(unittest.TestCase):
    def test_is_deterministic_for_a_seed(self):
        rng = np.random.default_rng(2)
        points = rng.uniform(0, 1, size=(4000, 3))
        first = kmeans(points, 8, seed=17)
        second = kmeans(points, 8, seed=17)
        self.assertTrue(np.array_equal(first, second))

    def test_different_seeds_can_differ(self):
        rng = np.random.default_rng(2)
        points = rng.uniform(0, 1, size=(4000, 3))
        self.assertFalse(np.array_equal(kmeans(points, 8, seed=1), kmeans(points, 8, seed=999)))

    def test_always_returns_exactly_k_centres(self):
        """Empty clusters are re-seeded rather than dropped. Duplicated points are the case that
        produces them, and a short return would silently shrink the candidate set."""
        points = np.repeat(np.array([[0.5, 0.0, 0.0]]), 300, axis=0)
        self.assertEqual(len(kmeans(points, 6, seed=0)), 6)

    def test_refuses_more_clusters_than_points_by_message(self):
        with self.assertRaises(ValueError) as caught:
            kmeans(np.zeros((3, 3)), 9, seed=0)
        self.assertIn("cannot form 9 clusters from 3 points", str(caught.exception))

    def test_refuses_a_non_positive_k_by_message(self):
        with self.assertRaises(ValueError) as caught:
            kmeans(np.zeros((3, 3)), 0, seed=0)
        self.assertIn("k must be positive", str(caught.exception))


class TestCandidates(unittest.TestCase):
    def test_weights_sum_to_one_and_are_sorted(self):
        colors, weights = candidates(image("vivid"), count=20, seed=0)
        self.assertEqual(len(colors), 20)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=9)
        self.assertEqual(list(weights), sorted(weights, reverse=True))

    def test_the_same_image_gives_the_same_candidates(self):
        first, _ = candidates(image("forest"), count=16, seed=4)
        second, _ = candidates(image("forest"), count=16, seed=4)
        self.assertEqual(first, second)

    def test_pixels_are_eight_bit_triples(self):
        pixels = load_pixels(image("vivid"))
        self.assertEqual(pixels.shape[1], 3)
        self.assertEqual(pixels.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
