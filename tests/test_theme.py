"""End to end theme building, and a regression test for every bug found by looking at output.

Each of the four tests in `TestBugsFoundByLooking` corresponds to a defect that shipped into a
working pipeline and that no test then in existence detected. They are grouped together on purpose:
the group is the argument for rendering a thing and reading it, rather than trusting a green suite.
"""

import json
import os
import unittest

from termtint.color import contrast_ratio, oklab_distance, to_hex, to_oklab
from termtint.emit import FORMATS, windows_terminal
from termtint.slots import PAIRS, SLOTS
from termtint.theme import MIN_CONTRAST, MIN_PAIR_DISTANCE, build

from .common import cached_build, image


class TestBuild(unittest.TestCase):
    def test_vivid_image_fills_every_slot_from_the_image(self):
        theme = cached_build("vivid")
        self.assertEqual(theme.substituted, [],
                         "an image containing all six families should need no substitution")
        self.assertEqual(len(theme.colors), 16)

    def test_every_text_slot_clears_the_contrast_floor(self):
        for name in ("vivid", "forest", "dim"):
            theme = cached_build(name)
            self.assertEqual(theme.failing(MIN_CONTRAST), [],
                             f"{name} produced illegible text slots")

    def test_every_chromatic_slot_lands_in_its_own_family(self):
        for name in ("vivid", "forest", "dim"):
            theme = cached_build(name)
            for report in theme.reports:
                if report.family is None:
                    continue
                tolerance = SLOTS[report.index].tolerance
                self.assertLessEqual(report.hue_error, tolerance,
                                     f"{name}: {report.name} is {report.hue_error:.1f} degrees "
                                     f"from {report.family}, past a tolerance of {tolerance}")

    def test_the_same_image_and_seed_give_the_same_theme(self):
        first, second = build(image("vivid"), seed=3), build(image("vivid"), seed=3)
        self.assertEqual(first.fingerprint(), second.fingerprint())
        self.assertEqual(first.colors, second.colors)

    def test_an_achromatic_image_is_refused_rather_than_invented(self):
        with self.assertRaises(ValueError) as caught:
            build(image("grey"))
        message = str(caught.exception)
        self.assertIn("no colour in it", message)
        self.assertIn("invented", message)

    def test_an_image_with_no_red_says_so_instead_of_faking_one(self):
        theme = cached_build("forest")
        self.assertIn("red", theme.substituted)
        by_name = {r.name: r for r in theme.reports}
        self.assertEqual(by_name["red"].source, "substituted")
        self.assertEqual(by_name["green"].source[:5], "image")


class TestBugsFoundByLooking(unittest.TestCase):
    def test_bright_variants_stay_separated_from_their_partners(self):
        """Separation and contrast were solved in sequence, and the second undid the first.

        Every pair reported success while collapsing to an Oklab distance of 0.004, which is
        invisible. Bold text was rendering in a colour indistinguishable from normal text.
        """
        for name in ("vivid", "forest", "dim"):
            theme = cached_build(name)
            for normal_index, bright_index in PAIRS:
                if normal_index in theme.dim_slots and bright_index in theme.dim_slots:
                    continue
                distance = oklab_distance(theme.colors[normal_index], theme.colors[bright_index])
                self.assertGreaterEqual(
                    distance, MIN_PAIR_DISTANCE - 1e-9,
                    f"{name}: {SLOTS[normal_index].name} and {SLOTS[bright_index].name} are "
                    f"{distance:.4f} apart, which is not a visible difference")

    def test_slot_names_mean_what_they_say_on_a_light_theme(self):
        """The ramp was measured from the background, so slot 7 'white' came out black.

        A program that prints in colour 7 expects something light. Building the ramp relative to
        the background inverted it on light themes, and nothing in the numbers looked wrong.
        """
        for dark in (True, False):
            theme = cached_build("paper", dark=dark)
            lightness = {SLOTS[i].name: float(to_oklab(theme.colors[i])[0]) for i in range(16)}
            self.assertLess(lightness["black"], lightness["white"],
                            f"dark={dark}: black is lighter than white")
            self.assertLess(lightness["black"], lightness["bright_black"])
            self.assertLess(lightness["white"], lightness["bright_white"])

    def test_the_foreground_is_a_colour_from_the_finished_palette(self):
        """The foreground was read before the contrast repair, so it named a colour that had
        since been changed and appeared nowhere in the theme that shipped."""
        for name, dark in (("vivid", True), ("paper", False)):
            theme = cached_build(name, dark=dark)
            self.assertIn(theme.foreground, theme.colors,
                          f"{name}: foreground {to_hex(theme.foreground)} is in no slot")
            self.assertGreaterEqual(contrast_ratio(theme.foreground, theme.background),
                                    MIN_CONTRAST)

    def test_a_grey_never_reaches_a_family_slot(self):
        """A grey's hue angle is floating point noise, not zero, and it landed inside red's
        tolerance. An achromatic image produced a theme whose every colour was a near-white."""
        from termtint.assign import MIN_CHROMA
        from termtint.color import chroma
        theme = cached_build("dim")
        for report in theme.reports:
            if report.family is None or report.source == "substituted":
                continue
            self.assertGreaterEqual(chroma(theme.colors[report.index]), MIN_CHROMA * 0.5,
                                    f"{report.name} is effectively grey")


class TestEmitters(unittest.TestCase):
    def setUp(self):
        self.theme = cached_build("vivid")

    def test_every_format_mentions_all_sixteen_colours(self):
        for name, (render, _) in sorted(FORMATS.items()):
            text = render(self.theme, "vivid")
            for index in range(16):
                self.assertIn(to_hex(self.theme.colors[index]).lower(), text.lower(),
                              f"{name} is missing colour {index}")

    def test_windows_terminal_output_is_valid_json_with_the_keys_it_requires(self):
        payload = json.loads(windows_terminal(self.theme, "vivid"))
        # Windows Terminal calls magenta "purple" and silently ignores a scheme that gets it wrong.
        for key in ("name", "background", "foreground", "black", "brightWhite", "purple",
                    "brightPurple"):
            self.assertIn(key, payload)
        self.assertNotIn("magenta", payload)

    def test_a_hostile_theme_name_cannot_break_the_output(self):
        payload = json.loads(windows_terminal(self.theme, 'evil" , "background": "#ff0000'))
        self.assertEqual(payload["background"], to_hex(self.theme.background))


if __name__ == "__main__":
    unittest.main()


class TestNamesCannotSmuggle(unittest.TestCase):
    """The privacy scan found this leak in working code, so it is pinned here as well.

    A theme file gets published to a dotfiles repository. Whatever is in its name goes with it.
    """

    def test_a_key_shaped_filename_does_not_survive_into_a_theme(self):
        from termtint.emit import _safe_name
        secret = "sk-live-" + "A1B2C3D4E5F6G7H8"
        cleaned = _safe_name(secret)
        self.assertNotIn(secret, cleaned)
        self.assertNotIn("A1B2C3D4E5F6G7H8", cleaned)

    def test_a_path_keeps_only_its_last_component(self):
        from termtint.emit import _safe_name
        for path in ("/home/someuser/Pictures/dawn.png", r"C:\Users\someuser\pics\dawn.png"):
            cleaned = _safe_name(path)
            self.assertNotIn("someuser", cleaned, f"{path} leaked the user name")
            self.assertIn("dawn", cleaned)

    def test_a_plain_label_is_left_alone(self):
        from termtint.emit import _safe_name
        # The sanitiser has to keep working names usable, or it will simply be bypassed.
        self.assertEqual(_safe_name("sunset over water 2024"), "sunset over water 2024")

    def test_the_default_name_is_distinct_per_theme_and_survives_sanitising(self):
        from termtint.cli import _letters
        from termtint.emit import _safe_name
        first, second = cached_build("vivid"), cached_build("forest")
        names = [f"termtint {_letters(t.fingerprint()[:8])}" for t in (first, second)]
        self.assertNotEqual(names[0], names[1])
        for name in names:
            self.assertEqual(_safe_name(name), name,
                             "the default name is eaten by the project's own sanitiser")
