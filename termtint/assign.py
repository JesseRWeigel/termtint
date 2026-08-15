"""Assign extracted colours to ANSI slots, optimally rather than one at a time.

The greedy version of this is the one everybody writes: walk the slots, give each the best
remaining candidate. It fails in a specific and repeatable way. Suppose a photograph contains
exactly one strongly red pixel cluster and several oranges. Greedy reaches `bright_red` first if
the bright slots are visited first, spends the only real red on it, and `red` is left with an
orange. The palette now has a red that is not red, and the greedy algorithm reports no problem
because at every individual step it took the best option available to it.

Assignment is a global question, so it gets a global answer: the Hungarian algorithm, which
returns the assignment minimising TOTAL cost. `tests/test_assign.py` builds exactly the trap
above and asserts greedy loses to it, so this module cannot be quietly replaced by the simpler
thing without a test going red.
"""

from __future__ import annotations

import math

import numpy as np

from .color import chroma, hue_angle, hue_difference, to_oklab
from .slots import CHROMATIC, Slot

INFEASIBLE = 1e6   # a cost no feasible assignment can reach, used to forbid a pairing

# Below this Oklab chroma a colour has no hue worth speaking of, and must not be allowed to fill a
# family slot. This gate is not a refinement, it is load bearing. A grey's hue angle is whatever
# floating point noise in the conversion happens to produce: pure mid grey comes out at 89.9
# degrees rather than the 0.0 the guard in `color.hue_angle` was written to return, because a and b
# are not exactly zero, only very small. Without this gate a photograph of fog assigns a grey to
# the red slot at a hue error of two degrees, the assignment reports a perfect fit, and every
# error message in the terminal turns grey. Measured: the achromatic fixture's noisiest cluster
# reaches 0.030 chroma while the genuinely dim fixture's median colour is 0.056.
MIN_CHROMA = 0.035


def hungarian(cost: np.ndarray) -> list[int]:
    """Minimum cost assignment. Returns, for each row, the column it was assigned.

    O(n^3) shortest augmenting path with potentials. Rows must not outnumber columns.

    Written out rather than imported because scipy is not a dependency here and because a
    reimplementation that is merely usually right is worse than none: this is checked against
    brute force over every permutation on small random matrices in `tests/test_assign.py`.
    """
    cost = np.asarray(cost, dtype=np.float64)
    n_rows, n_cols = cost.shape
    if n_rows > n_cols:
        raise ValueError(f"cannot assign {n_rows} rows to {n_cols} columns, rows must not exceed "
                         f"columns")
    if not np.all(np.isfinite(cost)):
        raise ValueError("cost matrix contains a non-finite entry")

    # One-based internally, which is what makes the sentinel row 0 and column 0 work.
    potential_row = [0.0] * (n_rows + 1)
    potential_col = [0.0] * (n_cols + 1)
    match_of_col = [0] * (n_cols + 1)     # column -> row, 0 meaning unmatched
    parent = [0] * (n_cols + 1)

    for row in range(1, n_rows + 1):
        match_of_col[0] = row
        col = 0
        best = [math.inf] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[col] = True
            current_row = match_of_col[col]
            delta, next_col = math.inf, 0
            for candidate in range(1, n_cols + 1):
                if used[candidate]:
                    continue
                reduced = (cost[current_row - 1][candidate - 1]
                           - potential_row[current_row] - potential_col[candidate])
                if reduced < best[candidate]:
                    best[candidate] = reduced
                    parent[candidate] = col
                if best[candidate] < delta:
                    delta, next_col = best[candidate], candidate
            for candidate in range(n_cols + 1):
                if used[candidate]:
                    potential_row[match_of_col[candidate]] += delta
                    potential_col[candidate] -= delta
                else:
                    best[candidate] -= delta
            col = next_col
            if match_of_col[col] == 0:
                break
        while col:
            previous = parent[col]
            match_of_col[col] = match_of_col[previous]
            col = previous

    result = [-1] * n_rows
    for candidate in range(1, n_cols + 1):
        if match_of_col[candidate]:
            result[match_of_col[candidate] - 1] = candidate - 1
    return result


def slot_cost(slot: Slot, color, background) -> float:
    """What it costs to put `color` in `slot`. Lower is better.

    Three terms, and the weights say what the project believes:

    Hue error dominates, because a slot in the wrong family is not a worse theme, it is a broken
    one. Beyond the family's tolerance the cost becomes INFEASIBLE, so the assignment will leave
    the slot empty rather than fill it with the wrong colour, and `theme.py` then has to decide
    what to do about an empty slot instead of silently shipping a green error colour.

    Chroma is a mild preference: a washed out red is still red, just a duller one.

    Lightness is where bright and normal differ. Both want to be readable against the background,
    and the bright variant wants to be further from it.
    """
    if chroma(color) < MIN_CHROMA:
        return INFEASIBLE
    hue_error = hue_difference(hue_angle(color), slot.hue)
    if hue_error > slot.tolerance:
        return INFEASIBLE

    lightness = float(to_oklab(color)[..., 0])
    background_lightness = float(to_oklab(background)[..., 0])
    # On a dark background a bright variant should be lighter than its normal partner, and on a
    # light background it should be darker. Sign, not magnitude, so one expression covers both.
    direction = 1.0 if background_lightness < 0.5 else -1.0
    wanted = background_lightness + direction * (0.55 if slot.bright else 0.38)
    lightness_error = abs(lightness - wanted)

    return hue_error / slot.tolerance + 0.35 * (1.0 - min(chroma(color) / 0.16, 1.0)) \
        + 1.2 * lightness_error


def assign_chromatic(candidates, background) -> dict[int, int]:
    """Map slot index -> candidate index, for the twelve chromatic slots.

    Slots that no candidate can fill within tolerance are absent from the result. That is a
    finding, not a failure, and the caller reports it: an image with no red in it cannot produce
    a theme with a red in it, and inventing one would be lying about where the theme came from.
    """
    if len(candidates) < len(CHROMATIC):
        raise ValueError(f"need at least {len(CHROMATIC)} candidate colours to fill the chromatic "
                         f"slots, got {len(candidates)}")

    cost = np.array([[slot_cost(slot, color, background) for color in candidates]
                     for slot in CHROMATIC], dtype=np.float64)
    chosen = hungarian(cost)

    assignment = {}
    for row, slot in enumerate(CHROMATIC):
        column = chosen[row]
        if column >= 0 and cost[row][column] < INFEASIBLE:
            assignment[slot.index] = column
    return assignment


def greedy_chromatic(candidates, background) -> dict[int, int]:
    """The wrong algorithm, kept so a test can prove it is worse.

    Not dead code and not a fallback. `tests/test_assign.py` constructs a palette where this
    strands a slot and asserts the Hungarian assignment strictly beats it on total cost. If
    someone replaces the optimal assignment with this, that test fails.
    """
    taken: set[int] = set()
    assignment: dict[int, int] = {}
    for slot in CHROMATIC:
        best_cost, best_index = INFEASIBLE, None
        for index, color in enumerate(candidates):
            if index in taken:
                continue
            cost = slot_cost(slot, color, background)
            if cost < best_cost:
                best_cost, best_index = cost, index
        if best_index is not None:
            taken.add(best_index)
            assignment[slot.index] = best_index
    return assignment


def total_cost(assignment: dict[int, int], candidates, background) -> float:
    by_index = {slot.index: slot for slot in CHROMATIC}
    return sum(slot_cost(by_index[slot_index], candidates[candidate], background)
               for slot_index, candidate in assignment.items())
