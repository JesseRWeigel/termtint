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


class OrderingAndRefusals(unittest.TestCase):
    """Two rules the suite asserted nowhere, each found by the sabotage suite as a gate 3 miss."""

    def test_candidate_order_is_total_so_equal_weights_cannot_swap(self):
        """Sorting by weight alone leaves ties to the sort's input order.

        Python's sort is stable, so a tie keeps whatever order the clusters happened to come out
        in, and that order depends on k-means, which depends on floating point summation over the
        pixels. Two runs on the same image can then emit the same palette in a different order,
        which changes the assignment and therefore the theme. The fix is a total key: weight
        first, then the colour itself. This asserts the property rather than the implementation.
        """
        from termtint.extract import candidates

        colours, weights = candidates("tests/images/vivid.png", seed=0)
        keys = list(zip([-w for w in weights], list(colours)))
        self.assertEqual(keys, sorted(keys),
                         "the emitted order is not the total order the key claims")
        # And the key really is total: no two candidates compare equal on it.
        self.assertEqual(len(set(map(tuple, colours))), len(colours),
                         "two candidates are identical, so their order is undefined")

    def test_repeated_extraction_is_byte_identical(self):
        from termtint.extract import candidates
        first = candidates("tests/images/vivid.png", seed=0)
        second = candidates("tests/images/vivid.png", seed=0)
        self.assertEqual(list(first[0]), list(second[0]))

    def test_an_impossible_contrast_target_is_refused_by_message(self):
        """A guard that fires on nothing the fixtures contain, so only a test can hold it.

        A ratio below 1.0 is not merely unreachable, it is not a ratio: contrast is defined so
        that identical colours give exactly 1.0. Without the guard the search simply returns the
        input unchanged, and the caller is told a floor was met that never could be.
        """
        from termtint.repair import repair_contrast

        with self.assertRaises(ValueError) as caught:
            repair_contrast((120, 90, 60), (12, 14, 20), 0.5)
        self.assertIn("0.5", str(caught.exception))

        for bad in (0.0, -3.0, 0.999):
            with self.assertRaises(ValueError):
                repair_contrast((120, 90, 60), (12, 14, 20), bad)

    def test_a_ratio_of_exactly_one_is_allowed(self):
        """The boundary. 1.0 is meaningful and always satisfiable, so it must not be refused."""
        from termtint.repair import repair_contrast
        repaired, report = repair_contrast((120, 90, 60), (12, 14, 20), 1.0)
        self.assertFalse(report["changed"])


class DormantGuardsInExtraction(unittest.TestCase):
    """Guards that never fire on the shipped fixtures, so only a test can hold them."""

    def test_the_fast_distance_never_returns_a_negative(self):
        """A squared distance is a squared distance.

        `_squared_distances` expands ||a-b||^2 as ||a||^2 - 2a.b + ||b||^2, which is much faster
        than the broadcast form and is not exact: when a point sits almost exactly on a centre the
        three terms nearly cancel and the result comes out slightly below zero. Downstream that
        becomes a negative under a square root, or a nonsensical nearest-centre. The clip is the
        guard, and it does not change any fixture's clustering, so nothing but this asserts it.
        """
        import numpy as np
        from termtint.extract import _squared_distances

        # Points sitting exactly on their centres, which is where the cancellation bites.
        centres = np.array([[0.5, 0.1, -0.2], [0.9, -0.3, 0.4], [0.0, 0.0, 0.0]])
        points = np.vstack([centres, centres + 1e-9, centres * (1 + 1e-12)])
        distances = _squared_distances(points, centres)
        self.assertGreaterEqual(float(distances.min()), 0.0,
                                f"a squared distance came back negative: {distances.min()}")

        # And it still agrees with the honest formula everywhere else, so the clip is not hiding
        # an error that matters.
        broadcast = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        self.assertLess(float(np.abs(distances - broadcast).max()), 1e-9)

    def test_asking_for_more_centres_than_there_are_colours_still_returns_k(self):
        """The claim the re-seeding actually supports, which is about COUNT, not position.

        Every caller downstream assumes it got the k it asked for, so returning fewer would
        silently change the candidate set size. This holds even when the input cannot support k
        meaningfully distinct centres, which is the case that empties clusters in the first place.
        """
        import numpy as np
        from termtint.extract import kmeans

        points = np.repeat(np.array([[0.1, 0.0, 0.0], [0.9, 0.0, 0.0]]), 50, axis=0)
        for seed in (0, 1, 2):
            centres = kmeans(points, k=5, seed=seed)
            self.assertEqual(len(centres), 5, "fewer centres came back than were asked for")
            self.assertTrue(np.all(np.isfinite(centres)), "a centre came back non-finite")

    def test_downsampling_never_invents_a_colour_outside_its_own_block(self):
        """Why the resize filter is BOX and not something prettier.

        A box reduction is an average, so every output pixel lies between the inputs it averaged.
        Filters with negative lobes, Lanczos among them, extrapolate past both ends at a hard
        edge: they ring. On a palette that means a colour appearing in the theme that is in no
        pixel of the image.

        The bound has to be LOCAL. Checking that the output stays inside the image's overall range
        proves nothing, because the fixture already spans 0 to 255 and no overshoot can escape
        that; the first version of this test did exactly that and the sabotage walked past it. The
        claim that bites is per block: this fixture is 640 square and the limit is 320, so the
        reduction is exactly 2x and every output pixel must sit inside its own 2x2 source block.
        """
        import numpy as np
        from PIL import Image
        from termtint.extract import load_pixels

        path = "tests/images/oversize.png"
        with Image.open(path) as handle:
            original = np.asarray(handle.convert("RGB"), dtype=np.int16)
        height, width = original.shape[:2]
        self.assertEqual((height, width), (640, 640), "the fixture is no longer exactly 2x")

        loaded = np.asarray(load_pixels(path), dtype=np.int16).reshape(320, 320, 3)

        # Each 2x2 block of the source, as its own min and max.
        blocks = original.reshape(320, 2, 320, 2, 3)
        low = blocks.min(axis=(1, 3))
        high = blocks.max(axis=(1, 3))

        below = int((loaded < low).sum())
        above = int((loaded > high).sum())
        self.assertEqual((below, above), (0, 0),
                         f"{below} output values fell below their source block and {above} rose "
                         f"above it, which is a filter inventing colours")
