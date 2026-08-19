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


class RepairTakesTheSmallestMove(unittest.TestCase):
    """The claim `repair_contrast` makes in its own comment, asserted rather than assumed.

    A gate 3 failure found this: replacing `if best is None or move < best[0]` with
    `if best is None` makes the function keep the FIRST lightness that clears the bar instead of
    the closest one. The grid runs from 0.0 upward, so on a dark background the first acceptable
    lightness is roughly the darkest one that works, and the result is defensible enough to look
    fine. Every test still passed, because they all asked whether the floor was cleared and none
    asked whether the palette had been thrown away to clear it.
    """

    # A LIGHT background, deliberately. On a dark one this bug is invisible: the lightness grid
    # ascends from 0.0, so the first value that clears the floor is also the closest one, and
    # "keep the first" and "keep the closest" agree. They only diverge when the nearest fix is
    # DOWNWARD, which is every slot of every light theme. The first version of this test used a
    # dark background and the sabotage suite walked straight past it.
    BACKGROUND = (242, 238, 227)
    FLOOR = 4.5

    def test_no_closer_lightness_would_have_cleared_the_floor(self):
        """Recompute the search independently and require the answer to be the true minimum."""
        from termtint.repair import CHROMA_STEPS, LIGHTNESS_STEPS, _recolor, repair_contrast
        from termtint.color import contrast_ratio, to_oklab
        import numpy as np

        colour = (196, 150, 60)         # a golden yellow, unreadable on light paper
        repaired, report = repair_contrast(colour, self.BACKGROUND, self.FLOOR)
        self.assertTrue(report["changed"])
        self.assertGreaterEqual(contrast_ratio(repaired, self.BACKGROUND), self.FLOOR)

        lab = to_oklab(colour)
        start = float(lab[0])
        chosen_move = abs(report["lightness_shift"])

        # Every lightness on the same grid, at the chroma level the repair settled on.
        closer_that_would_work = []
        for lightness in np.linspace(0.0, 1.0, LIGHTNESS_STEPS):
            move = abs(float(lightness) - start)
            if move >= chosen_move - 1e-12:
                continue
            candidate = _recolor(lab, float(lightness), report["chroma_scale"])
            if contrast_ratio(candidate, self.BACKGROUND) >= self.FLOOR:
                closer_that_would_work.append((move, candidate))

        self.assertEqual(closer_that_would_work, [],
                         f"the repair moved {chosen_move:.4f} in lightness when "
                         f"{len(closer_that_would_work)} closer options also cleared the floor")

    def test_it_does_not_overshoot_to_black(self):
        """The failure mode the smallest-move rule exists to prevent, measured.

        Keeping the first acceptable lightness instead of the closest turns this golden yellow
        into (0, 4, 0) at contrast 17.8, when (144, 100, 0) at 4.52 was available. That is not a
        dimmer yellow, it is black, and every warm slot in a light theme goes the same way.
        """
        from termtint.repair import repair_contrast
        from termtint.color import contrast_ratio
        repaired, report = repair_contrast((196, 150, 60), self.BACKGROUND, self.FLOOR)
        self.assertGreater(max(repaired), 60,
                           f"the repair collapsed the colour to near black: {repaired}")
        # It cleared the floor without hugely overshooting it, which is what "closest" means here.
        self.assertLess(report["contrast"], self.FLOOR * 2.0,
                        f"contrast {report['contrast']:.2f} is far past the {self.FLOOR} floor, "
                        f"so the colour was moved much further than it needed to be")

    def test_a_colour_that_already_clears_the_floor_is_left_alone(self):
        from termtint.repair import repair_contrast
        bright = (20, 18, 16)
        repaired, report = repair_contrast(bright, self.BACKGROUND, self.FLOOR)
        self.assertFalse(report["changed"])
        self.assertEqual(repaired, bright)


class SeparationSolvesBothConstraintsAtOnce(unittest.TestCase):
    """The joint constraint, asserted rather than described in a docstring.

    `separate_pair` accepts a lightness only if it clears the distance floor AND the contrast
    floor together. Solving them in sequence looks correct and is not: separating first and
    repairing contrast afterwards drags the colour back toward the partner it was just moved away
    from, and on an achromatic image that collapsed every bright/normal pair to a distance of
    0.004 while both halves reported success.

    None of the four shipped fixtures reproduces that, so the sabotage that restores the
    sequential bug moved no fingerprint at all. The case is constructed here instead.
    """

    def test_the_returned_bright_clears_both_floors(self):
        from termtint.color import contrast_ratio, oklab_distance
        from termtint.repair import separate_pair

        background = (14, 14, 18)
        # A pair that starts far too close together AND too dark to read, so both constraints bind
        # at once, which is exactly where solving them in sequence goes wrong.
        normal = (86, 40, 40)
        bright = (88, 42, 42)
        result, report = separate_pair(normal, bright, background,
                                       minimum_distance=0.10, minimum_contrast=4.5)

        self.assertGreaterEqual(oklab_distance(normal, result), 0.10 - 1e-9,
                                f"{result} is only {oklab_distance(normal, result):.4f} from its "
                                f"partner")
        self.assertGreaterEqual(contrast_ratio(result, background), 4.5 - 1e-9,
                                f"{result} is only {contrast_ratio(result, background):.2f} "
                                f"against the background")
        self.assertTrue(report["changed"])

    def test_a_pair_already_clearing_both_floors_is_left_alone(self):
        from termtint.repair import separate_pair
        background = (14, 14, 18)
        result, report = separate_pair((150, 60, 60), (240, 150, 150), background,
                                       minimum_distance=0.10, minimum_contrast=4.5)
        self.assertFalse(report["changed"])
        self.assertEqual(result, (240, 150, 150))

    def test_it_is_the_bright_one_that_moves(self):
        """The normal slots carry the colours the image supplied; the bright ones are derived."""
        from termtint.repair import separate_pair
        normal = (86, 40, 40)
        result, _ = separate_pair(normal, (88, 42, 42), (14, 14, 18), 0.10, 4.5)
        self.assertNotEqual(result, normal)
