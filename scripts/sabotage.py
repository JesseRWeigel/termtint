#!/usr/bin/env python3
"""Break the code on purpose and check the tests notice.

A suite that only ever passes proves nothing. Every sabotage here is a plausible wrong
implementation, and each is scored against three gates:

  1. APPLIES         the edit actually matched something, so the sabotage is real and not a typo
  2. CHANGES         the measured fingerprint moves, so the sabotage has an observable effect
  3. CAUGHT          the test suite then fails

All three matter. Gate 1 alone is how a sabotage suite silently becomes decorative: a rename in
the source turns an edit into a no-op, the tests keep passing, and the report says "caught 0 of 0".
Gate 2 is what stops a sabotage being scored for something the project never measured. Gate 3 is
the actual claim.

A DORMANT GUARD sabotage inverts gate 2. Removing a guard that never fires on valid input cannot
change the output, so the fingerprint SHOULD hold still, and the suite must fail anyway because
something asserts the guard exists. Those are marked `dormant=True` and scored the other way
round.

The null control runs first: an unmodified copy of the tree, in a directory with a different name,
must fingerprint identically to the original. Without that check gate 2 is free for every
sabotage, because any difference at all would count as "the sabotage changed the output" when it
was really the temporary path, the working directory or a cache.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (name, file, pattern, replacement, dormant)
SABOTAGES = [
    # --- the colour maths ---
    # The sRGB threshold sabotage was here and has been REMOVED, with the reason recorded rather
    # than the attack quietly dropped. WCAG says 0.03928 and the sRGB specification says 0.04045,
    # and for 8-bit colour the two are the same rule: no integer channel value lands between them.
    # 10/255 is 0.039216, below both; 11/255 is 0.043137, above both. So the edit cannot change any
    # output this program can ever produce, no test could catch it, and requiring one would be
    # requiring a test for a difference that does not exist. `tests/test_color.py` proves the
    # equivalence, so a future change to float input would make it visible again.
    ("luminance weights red and green the same",
     "termtint/color.py", r"0\.2126 \* linear\[0\] \+ 0\.7152", "0.4639 * linear[0] + 0.4639", False),
    ("contrast forgets the 0.05 offset",
     "termtint/color.py", r"\(lighter \+ 0\.05\) / \(darker \+ 0\.05\)",
     "(lighter + 1e-9) / (darker + 1e-9)", False),
    ("contrast depends on the order of its arguments",
     "termtint/color.py", r"lighter, darker = max\(a, b\), min\(a, b\)",
     "lighter, darker = a, b", False),
    # Dormant on these fixtures and not in general. No slot in any of the four images ends up
    # more than 180 degrees from its family reference, so the wrap never fires and the fingerprint
    # cannot move. It fires the moment a red near 350 degrees meets a reference at 20, which is an
    # ordinary red, so the rule is checked directly in tests/test_color.py instead.
    ("hue difference does not wrap around the circle",
     "termtint/color.py", r"return delta if delta <= 180\.0 else 360\.0 - delta",
     "return delta", True),
    ("Oklab uses the cube instead of the cube root",
     "termtint/color.py", r"np\.cbrt\(long_\), np\.cbrt\(medium\), np\.cbrt\(short\)",
     "long_ ** 3, medium ** 3, short ** 3", False),

    # --- assignment ---
    ("greys are allowed to fill a family slot",
     "termtint/assign.py", r"if chroma\(color\) < MIN_CHROMA:\n        return INFEASIBLE",
     "if False:\n        return INFEASIBLE", False),
    ("the family tolerance is ignored, so any hue fits any slot",
     "termtint/assign.py", r"if hue_error > slot\.tolerance:\n        return INFEASIBLE",
     "if hue_error > 999.0:\n        return INFEASIBLE", False),
    ("assignment maximises cost instead of minimising it",
     "termtint/assign.py", r"if best\[candidate\] < delta:", "if best[candidate] > delta:", False),
    ("the optimal assignment is replaced by the greedy one",
     "termtint/assign.py", r"    chosen = hungarian\(cost\)",
     "    chosen = [greedy_chromatic(candidates, background).get(s.index, -1)\n"
     "              for s in CHROMATIC]", False),
    ("hue error is not weighted by the family's tolerance",
     "termtint/assign.py", r"return hue_error / slot\.tolerance", "return 0.0 * hue_error", False),

    # --- repair ---
    ("contrast repair accepts the first colour it tries instead of the closest",
     "termtint/repair.py", r"if best is None or move < best\[0\]:",
     "if best is None:", False),
    ("contrast repair stops one step short of the requirement",
     "termtint/repair.py", r"if ratio < minimum:", "if ratio < minimum * 0.75:", False),
    # Dormant on these four fixtures and emphatically not in general: it is the bug that
    # collapsed every bright/normal pair to a distance of 0.004 on an achromatic image while both
    # halves reported success. No shipped fixture reproduces it, so the fingerprint cannot move,
    # and SeparationSolvesBothConstraintsAtOnce constructs the case instead.
    ("separation ignores the contrast floor, the sequential bug restored",
     "termtint/repair.py", r"if contrast_ratio\(candidate, background\) < minimum_contrast:\n"
     r"            return None", "if False:\n            return None", True),
    ("separation accepts a distance below the floor",
     "termtint/repair.py", r"if distance < minimum_distance:\n            return None",
     "if distance < minimum_distance * 0.02:\n            return None", False),
    ("repair desaturates first instead of last",
     "termtint/repair.py", r"CHROMA_STEPS = \(1\.0, 0\.9", "CHROMA_STEPS = (0.0, 0.9", False),

    # --- theme assembly ---
    ("the achromatic ramp is measured from the background again",
     "termtint/theme.py", r'RAMP\[slot\.name\], lab\[1\] \* 0\.30',
     'background_lightness + RAMP[slot.name] * 0.5, lab[1] * 0.30', False),
    ("the foreground is read before the contrast repair",
     "termtint/theme.py", r"    foreground = max\(\(chosen\[slot\.index\] for slot in ACHROMATIC\),\n"
     r"                     key=lambda c: contrast_ratio\(c, background\)\)",
     "    foreground = colors[0]", False),
    ("an image with no red gets a red invented without saying so",
     "termtint/theme.py", r'sources\[slot\.index\] = "substituted"\n            substituted\.append\(slot\.name\)',
     'sources[slot.index] = "image"', False),
    ("the achromatic image is themed instead of refused",
     "termtint/theme.py", r"    if not assignment:\n        raise ValueError\(",
     "    if False:\n        raise ValueError(", False),
    ("every slot is exempt from the contrast floor",
     "termtint/theme.py", r"if slot\.index not in dim_slots:", "if False:", False),
    ("bright variants are never separated from their partners",
     "termtint/theme.py", r"        separated, _ = separate_pair\(",
     "        separated, _ = (chosen[bright_index], None) if True else separate_pair(", False),

    # --- extraction ---
    # Dormant: the expansion only cancels into a negative when a point sits almost exactly on a
    # centre, which no fixture arranges, so the clustering and therefore the fingerprint are
    # unmoved. A unit test puts points exactly on their centres.
    ("the fast distance is allowed to return negatives",
     "termtint/extract.py", r"return np\.maximum\(point_norms - 2\.0 \* points @ centres\.T \+ centre_norms, 0\.0\)",
     "return point_norms - 2.0 * points @ centres.T + centre_norms - 1e-3", True),
    ("k-means seeding ignores the seed",
     "termtint/extract.py", r"rng = np\.random\.default_rng\(seed\)",
     "rng = np.random.default_rng()", False),
    # REMOVED, with the reason recorded rather than the attack quietly dropped: re-seeding an
    # emptied cluster to the furthest point cannot be distinguished from leaving the centre where
    # it was, on any input I could construct. The branch does fire (50 copies of two distinct
    # colours with k=5 empties three clusters), and both choices converge to the same centres, the
    # same inertia and the same distinct count across every seed tried. So this is either
    # redundant code or a difference that needs an input nobody has found, and demanding a test
    # for it would mean writing one that passes for some unrelated reason. The re-seeding stays,
    # because returning fewer than k meaningful centres would silently change the candidate set
    # size, and that claim is worth keeping even where it is not currently reachable.
    ("the image is resampled with a filter that invents colours",
     "termtint/extract.py", r"Image\.BOX", "Image.LANCZOS", False),
    ("candidate ordering is not total, so ties can swap between runs",
     "termtint/extract.py", r"key=lambda i: \(-weights\[i\], colours\[i\]\)",
     "key=lambda i: -weights[i]", False),

    # --- emitters ---
    ("Windows Terminal gets magenta instead of the purple it requires",
     "termtint/emit.py", r'rename = \{"magenta": "purple", "bright_magenta": "brightPurple"\}',
     "rename = {}", False),
    ("a theme name is interpolated into JSON without escaping",
     "termtint/emit.py", r"return json\.dumps\(payload, indent=4\) \+ \"\\n\"",
     'return ("{\\n" + ",\\n".join(f\'    "{k}": "{v}"\' for k, v in payload.items())\n'
     '        + "\\n}\\n")', False),

    # --- dormant guards: removing these cannot change any valid output ---
    ("the refusal of a non-finite cost matrix is disarmed",
     "termtint/assign.py", r"    if not np\.all\(np\.isfinite\(cost\)\):\n"
     r"        raise ValueError\(\"cost matrix contains a non-finite entry\"\)",
     "    pass", True),
    ("the refusal of more rows than columns is disarmed",
     "termtint/assign.py", r"    if n_rows > n_cols:\n        raise ValueError\(f\"cannot assign",
     "    if False:\n        raise ValueError(f\"cannot assign", True),
    ("the hex validator accepts anything",
     "termtint/color.py", r"    if len\(text\) != 6 or any\(c not in \"0123456789abcdefABCDEF\" for c in text\):",
     "    if False:", True),
    ("the refusal of too few candidates is disarmed",
     "termtint/assign.py", r"    if len\(candidates\) < len\(CHROMATIC\):", "    if False:", True),
    ("the refusal of a non-positive k is disarmed",
     "termtint/extract.py", r"    if k <= 0:\n        raise ValueError", "    if False:\n        raise ValueError", True),
    ("the refusal of an impossible contrast target is disarmed",
     "termtint/repair.py", r"    if minimum < 1\.0:", "    if False:", True),
]


# Long enough that a slow machine finishes, short enough that a hang is reported the same day.
# The measurement takes about eight seconds unsabotaged.
STEP_TIMEOUT = 180

# A sentinel distinct from every real digest and from None. `None` already means "the measurement
# exited non-zero", and a hang is a different thing that has to stay distinguishable from it.
DID_NOT_TERMINATE = "<did not terminate>"


def run(command, cwd, timeout=STEP_TIMEOUT):
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout)


def fingerprint(tree: str) -> str | None:
    """The measured digest, None if the measurement failed, DID_NOT_TERMINATE if it hung.

    A sabotage can break code by making it loop forever rather than by making it wrong, and one
    of these does: flipping the comparison in the Hungarian augmenting path breaks the invariant
    that every pass finds an unmatched column, so `hungarian` never returns, on an ordinary 4x6
    matrix with no infeasible entries in it. Letting that propagate killed the whole suite. It
    ran eight sabotages, hit the ninth, and the run died with a TimeoutExpired traceback and no
    tally, which reports nothing about the other twenty-six.

    A hang is not an inconvenience to be routed around, it is the loudest possible observation
    that the sabotage did something, so it is caught here and returned as a value.
    """
    try:
        result = run([sys.executable, "scripts/measure.py", "--digest"], tree)
    except subprocess.TimeoutExpired:
        return DID_NOT_TERMINATE
    if result.returncode != 0:
        return None    # the sabotage stopped the measurement running at all, which is observable
    return result.stdout.strip()


def tests_pass(tree: str) -> bool:
    """Whether the suite passes. A suite that does not finish has not passed."""
    try:
        result = run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", ".",
                      "-q"], tree)
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


def copy_tree(destination: str) -> str:
    """Copy the tracked tree into a directory whose name is deliberately not the project's.

    The differently-named directory is the point. A measurement that embeds its own path, or a
    cache keyed on the directory name, would make the null control fail here rather than making
    every later gate-2 result meaningless.
    """
    shutil.copytree(ROOT, destination,
                    ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "docs"))
    return destination


def apply_sabotage(tree: str, path: str, pattern: str, replacement: str) -> bool:
    full = os.path.join(tree, path)
    with open(full, encoding="utf-8") as handle:
        source = handle.read()
    patched, count = re.subn(pattern, replacement, source, count=1)
    if count == 0:
        return False
    with open(full, "w", encoding="utf-8") as handle:
        handle.write(patched)
    return True


def main() -> int:
    with tempfile.TemporaryDirectory() as workspace:
        control = copy_tree(os.path.join(workspace, "null-control-not-the-project-name"))
        baseline = fingerprint(control)
        original = fingerprint(ROOT)
        if baseline is None or original is None:
            print("FAIL the measurement does not run on an untouched tree")
            return 1
        if baseline != original:
            print(f"FAIL null control: an unmodified copy fingerprinted differently\n"
                  f"     original {original}\n     copy     {baseline}")
            return 1
        print(f"null control: an unmodified copy fingerprints identically ({baseline[:16]})")

        if not tests_pass(control):
            print("FAIL the suite does not pass before anything is broken")
            return 1
        print("baseline: the suite passes before anything is broken")
        print()

        caught = 0
        failures = []
        for index, (name, path, pattern, replacement, dormant) in enumerate(SABOTAGES):
            tree = copy_tree(os.path.join(workspace, f"sabotage-{index}"))
            if not apply_sabotage(tree, path, pattern, replacement):
                failures.append((name, "gate 1", "the edit matched nothing, so nothing was tested"))
                print(f"  gate 1 FAIL  {name}")
                continue

            measured = fingerprint(tree)
            if measured is DID_NOT_TERMINATE:
                # Gate 2 and gate 3 both pass, and neither needs the tests to be consulted: the
                # measurement did not merely move, it stopped existing. Recorded explicitly so
                # nobody reading the tally has to wonder which kind of caught this was.
                caught += 1
                print(f"  caught       {name} (the measurement did not terminate)")
                continue

            moved = measured != baseline
            if dormant:
                if moved:
                    failures.append((name, "gate 2",
                                     "a dormant guard was removed and the output changed, so it "
                                     "was not dormant and this is scored as the wrong kind"))
                    print(f"  gate 2 FAIL  {name} (dormant, but output moved)")
                    continue
            elif not moved:
                failures.append((name, "gate 2",
                                 "APPLIED but changed nothing measurable, so requiring the tests "
                                 "to catch it would be requiring an opinion about style"))
                print(f"  gate 2 FAIL  {name} (output unchanged)")
                continue

            if tests_pass(tree):
                failures.append((name, "gate 3", "NOT CAUGHT, the suite passed on a broken tree"))
                print(f"  gate 3 FAIL  {name}")
                continue

            caught += 1
            print(f"  caught       {name}" + (" (dormant guard)" if dormant else ""))

        print()
        dormant_count = sum(1 for s in SABOTAGES if s[4])
        print(f"{caught} of {len(SABOTAGES)} sabotages caught "
              f"({dormant_count} of them scored as dormant guard code)")
        for name, gate, why in failures:
            print(f"  FAIL {name}: {gate}, {why}")
        if failures:
            print("SABOTAGE SUITE FAILED")
            return 1
        return 0


if __name__ == "__main__":
    sys.exit(main())
