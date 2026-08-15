#!/usr/bin/env python3
"""Recompute the published measurements without using the package that produced them.

Two separate claims are made here and both are checked.

The first is arithmetic: every contrast ratio in the measurements is recomputed from the hex pairs
alone, using the WCAG formula written out again from the specification rather than imported. If
`termtint.color.contrast_ratio` were wrong, this would disagree with it, because the only thing
the two share is the standard.

The second is that the first is true. A checker that imports the code it is checking is not a
check, it is a second call to the same function, and it will agree with any bug. So this file
walks its OWN import graph with `ast` and refuses to run if anything under it reaches the package.
The walk is exercised against probe files that it must reject and one it must accept, because a
detector nobody has ever seen fire is not known to work.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FORBIDDEN = ("termtint",)


def imported_modules(path: str) -> set[str]:
    with open(path, encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=path)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            # A relative import has no module name of its own but still reaches into the package
            # this file must not touch, so the level is what matters, not the text.
            if node.level and node.level > 0:
                found.add("." * node.level + (node.module or ""))
            elif node.module:
                found.add(node.module)
    return found


def offending(path: str) -> list[str]:
    """Names imported by `path` that reach the package under test, including relative imports."""
    bad = []
    for name in sorted(imported_modules(path)):
        root = name.split(".")[0]
        if root in FORBIDDEN or name.startswith("."):
            bad.append(name)
    return bad


def prove_the_detector_works() -> None:
    """Run the detector over probes whose answers are known.

    Three must be rejected and one must be accepted. The accepted probe is the important one: a
    detector that rejects everything would pass the first three and be useless.
    """
    probes = os.path.join(ROOT, "scripts", "probes")
    expected = {
        "probe_direct_import.py": True,
        "probe_from_import.py": True,
        "probe_relative_import.py": True,
        "probe_clean.py": False,
    }
    for name, should_offend in sorted(expected.items()):
        path = os.path.join(probes, name)
        found = bool(offending(path))
        if found != should_offend:
            raise SystemExit(
                f"FAIL the import detector is broken: {name} should "
                f"{'have been rejected' if should_offend else 'have been accepted'} and was not")
    print(f"  the import detector fires on {sum(expected.values())} probes and stays quiet on "
          f"{len(expected) - sum(expected.values())}")


# ---------------------------------------------------------------------------
# The WCAG formula, written out from the specification rather than imported.
# ---------------------------------------------------------------------------

def _channel(value: int) -> float:
    fraction = value / 255.0
    if fraction <= 0.03928:
        return fraction / 12.92
    return ((fraction + 0.055) / 1.055) ** 2.4


def _luminance(hex_color: str) -> float:
    text = hex_color.lstrip("#")
    red, green, blue = (int(text[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * _channel(red) + 0.7152 * _channel(green) + 0.0722 * _channel(blue)


def _contrast(first: str, second: str) -> float:
    a, b = _luminance(first), _luminance(second)
    high, low = (a, b) if a > b else (b, a)
    return (high + 0.05) / (low + 0.05)


def main() -> int:
    mine = offending(os.path.abspath(__file__))
    if mine:
        print(f"FAIL this checker imports the package it is checking: {', '.join(mine)}")
        return 1
    print(f"  independent: this file imports nothing from {', '.join(FORBIDDEN)}")
    prove_the_detector_works()

    result = subprocess.run([sys.executable, "scripts/measure.py"], cwd=ROOT,
                            capture_output=True, text=True, timeout=900)
    if result.returncode != 0:
        print(f"FAIL measure.py exited {result.returncode}")
        return 1
    payload = json.loads(result.stdout)

    checked = 0
    worst = 0.0
    for case in payload["cases"]:
        if "slots" not in case:
            continue
        background = case["background"]
        for slot in case["slots"]:
            recomputed = _contrast(slot["hex"], background)
            difference = abs(recomputed - slot["contrast"])
            worst = max(worst, difference)
            if difference > 5e-4:
                print(f"FAIL {case['image']} {slot['name']}: the package says "
                      f"{slot['contrast']:.4f}, recomputing from {slot['hex']} on {background} "
                      f"gives {recomputed:.4f}")
                return 1
            checked += 1

    if checked == 0:
        # Agreement over nothing is not agreement. Without this the checker would pass on an empty
        # measurement file and report success.
        print("FAIL there were no contrast figures to recompute")
        return 1

    # A negative control: the recomputation must be capable of disagreeing. If the formula here
    # returned a constant, every comparison above would still pass on a theme where every slot
    # happened to share a ratio, so prove the function actually varies with its input.
    if abs(_contrast("#000000", "#ffffff") - 21.0) > 1e-9:
        print("FAIL the independent formula does not reproduce the definitional 21:1 case")
        return 1
    if _contrast("#808080", "#ffffff") == _contrast("#000000", "#ffffff"):
        print("FAIL the independent formula returns the same answer for different inputs")
        return 1

    print(f"  recomputed {checked} contrast ratios from hex alone, largest disagreement "
          f"{worst:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
