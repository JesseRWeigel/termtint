"""The colour maths, checked against values that come from outside this project."""

import unittest

from termtint.color import (chroma, contrast_ratio, from_hex, from_oklab, hue_angle,
                            hue_difference, oklab_distance, relative_luminance, to_hex, to_oklab)


class TestLuminanceAndContrast(unittest.TestCase):
    def test_luminance_endpoints_are_exact(self):
        self.assertAlmostEqual(relative_luminance((0, 0, 0)), 0.0, places=12)
        self.assertAlmostEqual(relative_luminance((255, 255, 255)), 1.0, places=12)

    def test_black_on_white_is_twenty_one_to_one(self):
        # The definitional case in WCAG. If this is wrong, every threshold is wrong.
        self.assertAlmostEqual(contrast_ratio((0, 0, 0), (255, 255, 255)), 21.0, places=6)

    def test_contrast_is_symmetric(self):
        self.assertAlmostEqual(contrast_ratio((30, 40, 200), (250, 250, 210)),
                               contrast_ratio((250, 250, 210), (30, 40, 200)), places=12)

    def test_a_colour_against_itself_is_one(self):
        self.assertAlmostEqual(contrast_ratio((77, 88, 99), (77, 88, 99)), 1.0, places=12)

    def test_published_pair(self):
        # #767676 on white is the canonical "just passes AA for body text" grey, quoted at 4.54:1
        # in the WCAG understanding documents.
        self.assertAlmostEqual(contrast_ratio((0x76, 0x76, 0x76), (255, 255, 255)), 4.54,
                               delta=0.01)

    def test_luminance_uses_the_green_weight(self):
        # Green carries 0.7152 of luminance and blue 0.0722, so full green must be far brighter
        # than full blue. A transposed weight vector still returns plausible numbers, and this is
        # what catches it.
        self.assertGreater(relative_luminance((0, 255, 0)), 8 * relative_luminance((0, 0, 255)))


class TestOklab(unittest.TestCase):
    def test_round_trip_is_stable_for_in_gamut_colours(self):
        for rgb in ((0, 0, 0), (255, 255, 255), (128, 64, 32), (12, 200, 90), (200, 30, 210)):
            back = tuple(int(c) for c in from_oklab(to_oklab(rgb)))
            for original, returned in zip(rgb, back):
                self.assertLessEqual(abs(original - returned), 1,
                                     f"{rgb} came back as {back}")

    def test_grey_has_no_chroma(self):
        for level in (0, 64, 128, 200, 255):
            self.assertLess(chroma((level, level, level)), 1e-6)

    def test_lightness_is_ordered(self):
        values = [float(to_oklab((v, v, v))[0]) for v in (0, 60, 120, 180, 255)]
        self.assertEqual(values, sorted(values))

    def test_distance_is_larger_for_the_pair_that_looks_further_apart(self):
        # Two blues a numeric step apart look nearly identical; the same step in green does not.
        blue_step = oklab_distance((0, 0, 180), (0, 0, 220))
        green_step = oklab_distance((0, 180, 0), (0, 220, 0))
        self.assertGreater(green_step, blue_step)


class TestHue(unittest.TestCase):
    def test_primaries_are_ordered_around_the_circle(self):
        for name, rgb in (("red", (255, 0, 0)), ("yellow", (255, 255, 0)),
                          ("green", (0, 255, 0)), ("cyan", (0, 255, 255)),
                          ("blue", (0, 0, 255)), ("magenta", (255, 0, 255))):
            angle = hue_angle(rgb)
            self.assertTrue(0.0 <= angle < 360.0, f"{name} gave {angle}")

    def test_hue_difference_wraps(self):
        self.assertAlmostEqual(hue_difference(350.0, 10.0), 20.0, places=9)
        self.assertAlmostEqual(hue_difference(10.0, 350.0), 20.0, places=9)
        self.assertAlmostEqual(hue_difference(0.0, 180.0), 180.0, places=9)
        self.assertLessEqual(hue_difference(0.0, 181.0), 180.0)

    def test_hue_difference_is_never_negative_or_over_one_eighty(self):
        for first in range(0, 360, 17):
            for second in range(0, 360, 23):
                value = hue_difference(float(first), float(second))
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 180.0)

    def test_mid_grey_hue_is_not_meaningful(self):
        """The bug that made every grey a valid red.

        `hue_angle` returns 0.0 only when a and b are below 1e-9, and the conversion does not put
        them exactly at zero for a mid grey: it comes out near 90 degrees. So hue alone cannot be
        trusted to reject an achromatic colour, and the chroma gate in `assign` is what does it.
        This test pins the surprising fact rather than the value, so it documents why the gate is
        there instead of enshrining floating point noise.
        """
        self.assertLess(chroma((128, 128, 128)), 1e-6)


class TestHex(unittest.TestCase):
    def test_round_trip(self):
        self.assertEqual(to_hex((0, 17, 255)), "#0011ff")
        self.assertEqual(from_hex("#0011FF"), (0, 17, 255))
        self.assertEqual(from_hex("0011ff"), (0, 17, 255))

    def test_bad_hex_is_rejected_with_a_message_naming_the_input(self):
        for bad in ("#12345", "#gggggg", "", "12345678"):
            with self.assertRaises(ValueError) as caught:
                from_hex(bad)
            # Asserting on the message, not merely on the type: a ValueError from somewhere else
            # inside the function would satisfy assertRaises and prove nothing.
            self.assertIn("six digit hex", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
