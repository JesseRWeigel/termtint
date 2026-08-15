"""Assemble sixteen slots, a background and a foreground into a theme, and measure the result.

The output of this module is a theme AND a report, and the report is the more important half. A
theme generator that hands back sixteen colours has told you nothing about whether they work. This
one hands back, for every slot, the contrast it achieves against the background, how far its hue
sits from the family it is supposed to belong to, and whether the colour is the image's or was
moved to make it legible.

That matters because of what the tool cannot do. If a photograph contains no red, no algorithm can
extract one. The choice is to invent a red, which makes the theme a lie about its source, or to
report the slot as unfilled and substitute one derived from the family reference, which is honest
and which the report then says out loud. This module does the second.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .assign import assign_chromatic
from .color import (contrast_ratio, from_oklab, hue_angle, hue_difference, oklab_distance,
                    to_hex, to_oklab)
from .extract import candidates
from .repair import highest_possible_contrast, repair_contrast, separate_pair
from .slots import ACHROMATIC, PAIRS, REFERENCE, SLOTS

MIN_CONTRAST = 4.5          # WCAG AA for body text, and the reason this project exists
MIN_PAIR_DISTANCE = 0.10    # Oklab units between a normal slot and its bright partner


@dataclass
class SlotReport:
    index: int
    name: str
    hex: str
    contrast: float
    hue_error: float | None
    family: str | None
    source: str              # "image", "image, relit", or "substituted"
    pair_distance: float | None = None


@dataclass
class Theme:
    background: tuple[int, int, int]
    foreground: tuple[int, int, int]
    colors: list[tuple[int, int, int]]
    reports: list[SlotReport] = field(default_factory=list)
    source_name: str = ""
    substituted: list[str] = field(default_factory=list)
    dim_slots: frozenset = frozenset()

    def is_dim(self, index: int) -> bool:
        """Dim slots sit at the background's end of the ramp and are exempt from the floor."""
        return index in self.dim_slots

    def failing(self, min_contrast: float = MIN_CONTRAST) -> list[str]:
        """Slots that carry text and do not clear the contrast floor. Empty means legible."""
        return [r.name for r in self.reports
                if not self.is_dim(r.index) and r.contrast < min_contrast]

    def worst_contrast(self) -> float:
        return min(r.contrast for r in self.reports)

    def worst_pair_distance(self) -> float:
        return min(r.pair_distance for r in self.reports if r.pair_distance is not None)

    def worst_hue_error(self) -> float:
        errors = [r.hue_error for r in self.reports if r.hue_error is not None]
        return max(errors) if errors else 0.0

    def fingerprint(self) -> str:
        """A digest of the MEASUREMENTS, not of a verdict.

        Recording pass or fail here would make the sabotage suite unable to tell the difference
        between a change that broke the output and a change that broke the check, because both
        would show up as the same flipped bit.
        """
        import hashlib

        parts = [to_hex(self.background), to_hex(self.foreground)]
        for report in self.reports:
            hue = "-" if report.hue_error is None else f"{report.hue_error:.3f}"
            pair = "-" if report.pair_distance is None else f"{report.pair_distance:.4f}"
            parts.append(f"{report.index}:{report.hex}:{report.contrast:.4f}:{hue}:{pair}:"
                         f"{report.source}")
        return hashlib.sha256("|".join(parts).encode()).hexdigest()


def pick_background(colors, weights, dark: bool = True) -> tuple[int, int, int]:
    """The background is the colour the image is mostly made of, at the right end of the ramp.

    Weighted by how much of the image it covers rather than simply taking the darkest pixel,
    because the darkest pixel in a photograph is often a single crushed shadow that has nothing to
    do with what the picture looks like.
    """
    lightness = np.array([float(to_oklab(c)[0]) for c in colors])
    keep = lightness < 0.45 if dark else lightness > 0.6
    if not keep.any():
        # No candidate sits at the right end, so take the extreme one and let the contrast
        # requirement deal with the consequences rather than failing here.
        index = int(np.argmin(lightness)) if dark else int(np.argmax(lightness))
        return tuple(int(c) for c in colors[index])
    indices = np.flatnonzero(keep)
    best = max(indices, key=lambda i: (weights[i], -lightness[i] if dark else lightness[i]))
    return tuple(int(c) for c in colors[best])


def _substitute(family: str, background) -> tuple[int, int, int]:
    """Build a slot colour from the family reference when the image supplied nothing usable."""
    reference = to_oklab(REFERENCE[family])
    background_lightness = float(to_oklab(background)[0])
    direction = 1.0 if background_lightness < 0.5 else -1.0
    lightness = min(max(background_lightness + direction * 0.42, 0.0), 1.0)
    return tuple(int(c) for c in from_oklab(np.array([lightness, reference[1], reference[2]])))


def build(image_path: str, dark: bool = True, seed: int = 0,
          min_contrast: float = MIN_CONTRAST,
          min_pair_distance: float = MIN_PAIR_DISTANCE,
          candidate_count: int = 40) -> Theme:
    colors, weights = candidates(image_path, count=candidate_count, seed=seed)
    background = pick_background(colors, weights, dark=dark)

    ceiling = highest_possible_contrast(background)
    if ceiling < min_contrast:
        raise ValueError(
            f"the background this image gives, {to_hex(background)}, is mid grey enough that "
            f"nothing reaches contrast {min_contrast:.1f} against it: the ceiling is "
            f"{ceiling:.2f}. Try --light, or a different image.")

    assignment = assign_chromatic(colors, background)
    if not assignment:
        raise ValueError(
            "this image has no colour in it: not one cluster carries enough chroma to stand for "
            "red, green, yellow, blue, magenta or cyan. A theme could still be produced, but "
            "every one of its sixteen colours would have been invented here rather than taken "
            "from the picture, so it would not be a theme from this image at all.")

    chosen: dict[int, tuple[int, int, int]] = {}
    sources: dict[int, str] = {}
    substituted: list[str] = []
    for slot in SLOTS:
        if slot.family is None:
            continue
        if slot.index in assignment:
            chosen[slot.index] = colors[assignment[slot.index]]
            sources[slot.index] = "image"
        else:
            chosen[slot.index] = _substitute(slot.family, background)
            sources[slot.index] = "substituted"
            substituted.append(slot.name)

    # The four achromatic slots are a ramp from the background to the foreground rather than
    # extracted, because "black" and "white" in a terminal palette are structural positions on
    # that ramp, and an image's darkest and lightest clusters are usually the background itself
    # and a specular highlight.
    background_lightness = float(to_oklab(background)[0])
    # ABSOLUTE positions on the lightness axis, not offsets from the background. Measuring from
    # the background reads well and produces nonsense on a light theme: the ramp runs downward, so
    # slot 7, the one every program on earth calls "white", comes out black. A slot's name is a
    # promise about what it is, and `black` must be dark and `white` light on both kinds of theme.
    RAMP = {"black": 0.16, "bright_black": 0.36, "white": 0.84, "bright_white": 1.0}
    for slot in ACHROMATIC:
        lab = to_oklab(background)
        # Tinted toward the background's own hue at a third strength, so the greys belong to the
        # image rather than being the same four greys for every picture.
        chosen[slot.index] = tuple(int(c) for c in from_oklab(
            np.array([RAMP[slot.name], lab[1] * 0.30, lab[2] * 0.30])))
        sources[slot.index] = "image"

    # The contrast floor applies to slots that carry TEXT. The achromatic slots sitting at the
    # background's own end of the ramp are the dim ones, used for decoration, box drawing and
    # de-emphasis, and every real theme has them at low contrast: Solarized Light puts colour 7 at
    # about 1.1 to 1 against its own background, and it is not a broken theme. Which slots those
    # are is derived from where the background actually sits rather than hardcoded per theme, so
    # the rule is the same sentence in both directions.
    dim_slots = {slot.index for slot in ACHROMATIC
                 if abs(RAMP[slot.name] - background_lightness) < 0.30}

    reports: list[SlotReport] = []
    for slot in SLOTS:
        color = chosen[slot.index]
        if slot.index not in dim_slots:
            color, detail = repair_contrast(color, background, min_contrast)
            if detail["changed"] and sources[slot.index] == "image":
                sources[slot.index] = "image, relit"
        chosen[slot.index] = color

    # Bright variants are separated from their partners only after both have been made legible,
    # because relighting moves them and could have collapsed a pair that was fine beforehand.
    for normal_index, bright_index in PAIRS:
        if normal_index in dim_slots and bright_index in dim_slots:
            continue   # both ends of this pair are dim by design, so leave them where they are
        separated, _ = separate_pair(chosen[normal_index], chosen[bright_index], background,
                                     min_pair_distance, min_contrast)
        if separated != chosen[bright_index]:
            chosen[bright_index] = separated
            if sources[bright_index] == "image":
                sources[bright_index] = "image, relit"
        # No contrast repair afterwards. `separate_pair` already refuses any lightness that would
        # break the contrast floor, and repairing here is exactly the sequential fix that used to
        # undo the separation it was meant to protect.

    # The foreground is whatever the white slot finally became, read AFTER repair rather than
    # before it. Reading it early shipped a theme whose foreground was a colour that appeared
    # nowhere in its own palette.
    foreground = max((chosen[slot.index] for slot in ACHROMATIC),
                     key=lambda c: contrast_ratio(c, background))

    for slot in SLOTS:
        color = chosen[slot.index]
        hue_error = None
        if slot.family is not None:
            hue_error = hue_difference(hue_angle(color), slot.hue)
        pair_distance = None
        for normal_index, bright_index in PAIRS:
            if slot.index == bright_index:
                pair_distance = oklab_distance(chosen[normal_index], color)
        reports.append(SlotReport(
            index=slot.index, name=slot.name, hex=to_hex(color),
            contrast=contrast_ratio(color, background), hue_error=hue_error,
            family=slot.family, source=sources[slot.index], pair_distance=pair_distance))

    return Theme(background=background, foreground=foreground,
                 colors=[chosen[s.index] for s in SLOTS], reports=reports,
                 substituted=substituted, dim_slots=frozenset(dim_slots))
