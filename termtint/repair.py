"""Make a colour legible against the background without changing what colour it is.

An extracted palette is pretty and frequently unusable. A photograph of a dim room gives a
background at lightness 0.18 and a red at 0.24, which is a contrast ratio of about 1.4 to 1. Text
in that red on that background is not hard to read, it is invisible. Some terminal themes ship
exactly this.

So each foreground is moved along the lightness axis until it clears a contrast threshold, keeping
hue and chroma. Two things about how that is done are deliberate.

*A grid search, not a bisection.* Contrast against a fixed background is very nearly monotonic in
Oklab lightness, and bisecting would be the obvious implementation. Very nearly is not the same as
monotonic: converting back to sRGB clips out-of-gamut channels independently, and a clipped
channel can move luminance in the direction the search did not expect. A bisection over a function
that is not monotonic does not fail loudly, it returns a confident wrong answer. Evaluating a
fixed grid costs a few hundred conversions, which is nothing, and cannot be fooled by a local
reversal.

*Chroma is given up only after lightness has been exhausted.* Desaturating is the last resort
because it is the change a reader is most likely to notice as "that is the wrong colour", and it
is the change that can push a slot outside its family tolerance and make the palette wrong in the
way `slots.py` exists to prevent.
"""

from __future__ import annotations

import math

import numpy as np

from .color import contrast_ratio, from_oklab, hue_angle, hue_difference, to_oklab

LIGHTNESS_STEPS = 257     # 0.0 to 1.0 inclusive, in steps of 1/256
CHROMA_STEPS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.35, 0.2, 0.0)


def _recolor(lab: np.ndarray, lightness: float, chroma_scale: float):
    return from_oklab(np.array([lightness, lab[1] * chroma_scale, lab[2] * chroma_scale]))


def repair_contrast(color, background, minimum: float) -> tuple[tuple[int, int, int], dict]:
    """Return a colour meeting `minimum` contrast against `background`, and a report.

    The report says what was actually done, because a caller that cannot tell a colour it asked
    for from a colour that was rescued has no way to tell the user which of their slots are the
    image's and which are this function's.

    Raises ValueError only when the requirement is impossible at any lightness and any chroma,
    which for a background that is not itself mid grey means the caller asked for a ratio that
    black and white cannot deliver against it.
    """
    if minimum < 1.0:
        raise ValueError(f"a contrast ratio below 1.0 is not meaningful, got {minimum}")

    original = tuple(int(c) for c in color)
    achieved = contrast_ratio(original, background)
    if achieved >= minimum:
        return original, {"changed": False, "contrast": achieved, "chroma_scale": 1.0,
                          "hue_drift": 0.0, "lightness_shift": 0.0}

    lab = to_oklab(original)
    start_hue = hue_angle(original)
    grid = np.linspace(0.0, 1.0, LIGHTNESS_STEPS)

    best = None
    for chroma_scale in CHROMA_STEPS:
        for lightness in grid:
            candidate = _recolor(lab, float(lightness), chroma_scale)
            ratio = contrast_ratio(candidate, background)
            if ratio < minimum:
                continue
            # Among everything that clears the bar, take the smallest perceptual move. Overshooting
            # to white would always satisfy the constraint and would throw the palette away.
            move = abs(float(lightness) - float(lab[0]))
            if best is None or move < best[0]:
                best = (move, candidate, ratio, chroma_scale, float(lightness))
        if best is not None:
            break   # this chroma level worked, so do not desaturate further

    if best is None:
        raise ValueError(
            f"no colour of any lightness or chroma reaches contrast {minimum:.1f} against "
            f"{tuple(int(c) for c in background)}; the highest achievable is "
            f"{max(contrast_ratio((0, 0, 0), background), contrast_ratio((255, 255, 255), background)):.2f}")

    _, candidate, ratio, chroma_scale, lightness = best
    result = tuple(int(c) for c in candidate)
    drift = hue_difference(hue_angle(result), start_hue) if chroma_scale > 0 else 0.0
    return result, {"changed": True, "contrast": ratio, "chroma_scale": chroma_scale,
                    "hue_drift": drift, "lightness_shift": lightness - float(lab[0])}


def separate_pair(normal, bright, background, minimum_distance: float,
                  minimum_contrast: float) -> tuple:
    """Push a bright variant away from its normal partner until they are visibly different.

    Bold text in many terminals is drawn by swapping slot n for slot n+8. If the two are a
    perceptual hair apart, every program that has been distinguishing normal from bold for thirty
    years is distinguishing nothing, and nothing in the output looks broken enough to notice.

    The two requirements are solved TOGETHER, and that is the shape of this function rather than
    an optimisation. Solving them in sequence looks correct and is not: separate first, and the
    contrast repair afterwards drags the colour back toward the partner it was just moved away
    from. On an achromatic image that collapsed every pair to a distance of 0.004 while both steps
    reported success, which is the worst kind of bug, one where each half is individually right.
    So a candidate lightness is accepted only if it clears the distance floor AND the contrast
    floor at once.

    The bright one moves, never the normal one, because the normal slots carry the palette the
    image actually supplied and the bright slots are already a derived thing.
    """
    from .color import oklab_distance

    distance_now = oklab_distance(normal, bright)
    if distance_now >= minimum_distance and contrast_ratio(bright, background) >= minimum_contrast:
        return tuple(int(c) for c in bright), {"changed": False, "distance": distance_now}

    lab = to_oklab(bright)
    background_lightness = float(to_oklab(background)[0])
    away = 1.0 if background_lightness < 0.5 else -1.0

    def acceptable(lightness: float):
        if not 0.0 <= lightness <= 1.0:
            return None
        candidate = _recolor(lab, lightness, 1.0)
        distance = oklab_distance(normal, candidate)
        if distance < minimum_distance:
            return None
        if contrast_ratio(candidate, background) < minimum_contrast:
            return None
        return candidate, distance

    # Away from the background first, because that direction raises contrast as it separates. The
    # opposite direction is tried only when the first runs out of room: a bright slot darker than
    # its normal partner is odd, but odd and legible beats tidy and invisible.
    for direction in (away, -away):
        for step in range(1, LIGHTNESS_STEPS):
            found = acceptable(float(lab[0]) + direction * step / 256.0)
            if found is not None:
                candidate, distance = found
                return tuple(int(c) for c in candidate), {"changed": True, "distance": distance}

    raise ValueError(
        f"cannot separate {tuple(int(c) for c in bright)} from {tuple(int(c) for c in normal)} by "
        f"{minimum_distance} while holding contrast {minimum_contrast:.1f} against "
        f"{tuple(int(c) for c in background)}: no lightness satisfies both")


def highest_possible_contrast(background) -> float:
    """The best any colour can do against this background. Useful for an honest error message."""
    return max(contrast_ratio((0, 0, 0), background), contrast_ratio((255, 255, 255), background))
