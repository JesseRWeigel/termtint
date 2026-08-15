"""The sixteen ANSI slots, and what each one is actually for.

A terminal palette is not sixteen colours a designer liked. It is sixteen roles that decades of
software already writes to by number. `git diff` prints deletions in slot 1 and additions in slot
2. Every test runner on earth prints failures in slot 1. A theme that puts a pleasant sage green
in slot 1 because the source photograph was a forest has not made a green theme, it has made a
theme where failure looks like success.

So each slot carries the hue it is required to be near, and how far it is allowed to stray. The
achromatic slots carry no hue and are matched on lightness instead.
"""

from __future__ import annotations

from dataclasses import dataclass

from .color import hue_angle

# The primaries, at full saturation, as the hue reference for each family. Their exact 8 bit
# values do not matter because only the hue angle is taken; what matters is that "red" means the
# hue of pure red rather than the hue of whatever xterm shipped in 1988.
REFERENCE = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "yellow": (255, 255, 0),
    "blue": (0, 0, 255),
    "magenta": (255, 0, 255),
    "cyan": (0, 255, 255),
}

# Tolerances differ per family because the hue circle is not perceptually uniform and the families
# are not equally wide. Yellow is a narrow band: push it thirty degrees one way and it is orange,
# thirty the other and it is chartreuse, and both read as "not yellow" instantly. Blue occupies a
# wide arc in which everything still reads as blue. These are the widths at which a colour stops
# being nameable as its family, and they are asserted against a table of named colours in
# `tests/test_slots.py` rather than being tuned until the output looked nice.
TOLERANCE = {
    "red": 40.0,
    "green": 45.0,
    "yellow": 28.0,
    "blue": 50.0,
    "magenta": 38.0,
    "cyan": 40.0,
}


@dataclass(frozen=True)
class Slot:
    index: int
    name: str
    family: str | None   # None for the four achromatic slots
    bright: bool

    @property
    def hue(self) -> float | None:
        return None if self.family is None else hue_angle(REFERENCE[self.family])

    @property
    def tolerance(self) -> float | None:
        return None if self.family is None else TOLERANCE[self.family]


SLOTS: tuple[Slot, ...] = (
    Slot(0, "black", None, False),
    Slot(1, "red", "red", False),
    Slot(2, "green", "green", False),
    Slot(3, "yellow", "yellow", False),
    Slot(4, "blue", "blue", False),
    Slot(5, "magenta", "magenta", False),
    Slot(6, "cyan", "cyan", False),
    Slot(7, "white", None, False),
    Slot(8, "bright_black", None, True),
    Slot(9, "bright_red", "red", True),
    Slot(10, "bright_green", "green", True),
    Slot(11, "bright_yellow", "yellow", True),
    Slot(12, "bright_blue", "blue", True),
    Slot(13, "bright_magenta", "magenta", True),
    Slot(14, "bright_cyan", "cyan", True),
    Slot(15, "bright_white", None, True),
)

CHROMATIC = tuple(s for s in SLOTS if s.family is not None)
ACHROMATIC = tuple(s for s in SLOTS if s.family is None)
BY_NAME = {s.name: s for s in SLOTS}

# A normal slot and its bright partner. Bold text is rendered by switching between them in many
# terminals, so if the two are too close the distinction the program was making is simply lost.
PAIRS = tuple((s.index, s.index + 8) for s in SLOTS if not s.bright)

assert len(SLOTS) == 16
assert len(CHROMATIC) == 12
assert len(ACHROMATIC) == 4
