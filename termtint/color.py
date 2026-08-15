"""Colour spaces, and the two numbers this project actually turns on.

Two different questions are asked about colour here and they need two different spaces, which is
the whole reason this module is not four lines.

*Is this legible?* is answered by WCAG relative luminance, because that is the definition the
accessibility requirement is written in. It is not a perceptual model and it is not trying to be:
it is a specified formula, and using anything else would be answering a different question.

*Are these two colours far apart?* is answered in Oklab. RGB distance treats a step in green as
the same size as a step in blue, and the eye does not, so an RGB distance of 40 can be obvious in
one direction and invisible in another. A terminal theme lives or dies on whether bright red is
visibly different from red, and that is a perceptual question.

*Is this red?* is answered by hue angle in Oklab, for the same reason.
"""

from __future__ import annotations

import math

import numpy as np

RGB = tuple[int, int, int]


def srgb_to_linear(channel: np.ndarray) -> np.ndarray:
    """Undo the sRGB transfer function. Input is 0..1, not 0..255."""
    channel = np.asarray(channel, dtype=np.float64)
    return np.where(channel <= 0.04045, channel / 12.92, ((channel + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(channel: np.ndarray) -> np.ndarray:
    channel = np.asarray(channel, dtype=np.float64)
    return np.where(channel <= 0.0031308, channel * 12.92,
                    1.055 * np.clip(channel, 0.0, None) ** (1 / 2.4) - 0.055)


def relative_luminance(rgb) -> float:
    """WCAG 2.x relative luminance of an 8 bit sRGB triple.

    The threshold in the spec is 0.03928 rather than the 0.04045 that appears in the sRGB
    standard itself. They disagree in the fourth decimal place and the difference is far below a
    quantisation step at 8 bits, but the WCAG number is used here because this function exists to
    answer a WCAG question and a reader checking it against the spec should find the spec's value.
    """
    channels = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(channels <= 0.03928, channels / 12.92,
                      ((channels + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2])


def contrast_ratio(first, second) -> float:
    """WCAG contrast ratio between two colours. Ranges from 1.0 to 21.0, order does not matter."""
    a, b = relative_luminance(first), relative_luminance(second)
    lighter, darker = max(a, b), min(a, b)
    return (lighter + 0.05) / (darker + 0.05)


def to_oklab(rgb) -> np.ndarray:
    """8 bit sRGB to Oklab. Accepts any shape ending in 3."""
    linear = srgb_to_linear(np.asarray(rgb, dtype=np.float64) / 255.0)
    r, g, b = linear[..., 0], linear[..., 1], linear[..., 2]
    long_ = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    medium = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    short = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, m_, s_ = np.cbrt(long_), np.cbrt(medium), np.cbrt(short)
    return np.stack([
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    ], axis=-1)


def from_oklab(lab) -> np.ndarray:
    """Oklab back to 8 bit sRGB, clipped into gamut.

    Clipping rather than gamut mapping. A proper gamut map preserves hue while pulling chroma
    down; clipping each channel independently can shift hue. It is used anyway because every
    caller here starts from a colour that was already in gamut and moves lightness by a small
    amount, so the excursion is small, and `repair.py` re-measures hue after the round trip
    instead of assuming it survived.
    """
    lab = np.asarray(lab, dtype=np.float64)
    lightness, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = lightness + 0.3963377774 * a + 0.2158037573 * b
    m_ = lightness - 0.1055613458 * a - 0.0638541728 * b
    s_ = lightness - 0.0894841775 * a - 1.2914855480 * b
    long_, medium, short = l_ ** 3, m_ ** 3, s_ ** 3
    linear = np.stack([
        +4.0767416621 * long_ - 3.3077115913 * medium + 0.2309699292 * short,
        -1.2684380046 * long_ + 2.6097574011 * medium - 0.3413193965 * short,
        -0.0041960863 * long_ - 0.7034186147 * medium + 1.7076147010 * short,
    ], axis=-1)
    return np.clip(np.rint(linear_to_srgb(linear) * 255.0), 0, 255).astype(np.uint8)


def oklab_distance(first, second) -> float:
    """Euclidean distance in Oklab. Roughly a perceptual difference, in Oklab's units."""
    return float(np.linalg.norm(to_oklab(first) - to_oklab(second)))


def hue_angle(rgb) -> float:
    """Hue in degrees, 0..360, measured in Oklab. Undefined for grey and returns 0.0 there."""
    lab = to_oklab(rgb)
    a, b = float(lab[..., 1]), float(lab[..., 2])
    if math.hypot(a, b) < 1e-9:
        return 0.0
    return math.degrees(math.atan2(b, a)) % 360.0


def chroma(rgb) -> float:
    """Distance from the grey axis in Oklab. Zero for any grey, including black and white."""
    lab = to_oklab(rgb)
    return float(math.hypot(float(lab[..., 1]), float(lab[..., 2])))


def hue_difference(first_degrees: float, second_degrees: float) -> float:
    """Shortest angular distance between two hues, 0..180.

    Hue wraps, so 350 and 10 are twenty degrees apart, not three hundred and forty. Every hue
    comparison in this project goes through here, because doing it inline is how that bug gets
    written.
    """
    delta = abs(first_degrees - second_degrees) % 360.0
    return delta if delta <= 180.0 else 360.0 - delta


def to_hex(rgb) -> str:
    r, g, b = (int(c) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def from_hex(value: str) -> RGB:
    text = value.strip().lstrip("#")
    if len(text) != 6 or any(c not in "0123456789abcdefABCDEF" for c in text):
        raise ValueError(f"{value!r} is not a six digit hex colour")
    return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))
