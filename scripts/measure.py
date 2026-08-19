#!/usr/bin/env python3
"""Produce the project's measurements, and a fingerprint over them.

    measure.py            print the measurements as JSON
    measure.py --digest   print only the fingerprint

The fingerprint covers MEASUREMENTS: every slot's hex, its contrast against the background, its
hue error, its separation from its partner, and where it came from. It records no verdict, no pass
and no fail. That distinction is what makes the sabotage suite able to work at all. If the
fingerprint held "did the theme pass", then a sabotage that broke the theme and a sabotage that
broke the checker would look identical from outside, and the second and third gates would be
measuring the same thing.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from termtint.color import to_hex  # noqa: E402
from termtint.emit import FORMATS  # noqa: E402
from termtint.extract import candidates  # noqa: E402
from termtint.theme import MIN_CONTRAST, build  # noqa: E402

CASES = (("vivid", True), ("forest", True), ("dim", True), ("paper", False),
         ("paper", True), ("oversize", True))


def measure() -> dict:
    results = []
    for name, dark in CASES:
        path = os.path.join(ROOT, "tests", "images", f"{name}.png")
        entry: dict = {"image": name, "dark": dark}
        try:
            theme = build(path, dark=dark)
        except ValueError as error:
            # A refusal is a measurement too, and one worth pinning: the achromatic case must keep
            # refusing, and a change that made it start producing a theme has to move this file.
            entry["refused"] = str(error)
            results.append(entry)
            continue
        entry.update({
            "background": to_hex(theme.background),
            "foreground": to_hex(theme.foreground),
            "slots": [{"name": r.name, "hex": r.hex, "contrast": round(r.contrast, 4),
                       "hue_error": None if r.hue_error is None else round(r.hue_error, 3),
                       "pair_distance": None if r.pair_distance is None
                       else round(r.pair_distance, 4),
                       "source": r.source} for r in theme.reports],
            "substituted": theme.substituted,
            "dim_slots": sorted(theme.dim_slots),
            "failing": theme.failing(MIN_CONTRAST),
            "fingerprint": theme.fingerprint(),
        })
        results.append(entry)

    # The achromatic image is measured separately because it must refuse, and a refusal has no
    # theme to fingerprint.
    grey = os.path.join(ROOT, "tests", "images", "grey.png")
    try:
        build(grey)
        refusal = "NOT REFUSED"
    except ValueError as error:
        refusal = str(error)

    # The emitted files, and the clusters they came from. Neither was measured, and the sabotage
    # suite proved what that cost: eight attacks APPLIED, broke something real, and moved nothing,
    # because the fingerprint watched only the theme object in the middle of the pipeline. Both
    # ends were invisible. Windows Terminal silently ignoring a scheme that says "magenta" where
    # it requires "purple" is a shipped bug the measurement could not see, and so was a theme name
    # interpolated into JSON without escaping.
    #
    # A fingerprint should watch what the project HANDS OVER, not just what it computes.
    emitted = {}
    extracted = {}
    for name, dark in CASES:
        path = os.path.join(ROOT, "tests", "images", f"{name}.png")
        try:
            theme = build(path, dark=dark)
        except ValueError:
            continue
        # The name carries a quote and a backslash on purpose: an emitter that interpolates it
        # into JSON or TOML without escaping produces something that no longer parses, and that
        # has to be visible here rather than only in a test.
        emitted[name] = {fmt: render(theme, 'a "quoted" name \\ here')
                         for fmt, (render, _) in sorted(FORMATS.items())}
        colours, weights = candidates(path, seed=0)
        extracted[name] = {
            "colours": [list(map(int, rgb)) for rgb in colours],
            "weights": [round(float(w), 8) for w in weights],
        }

    payload = {"cases": results, "achromatic_refusal": refusal,
               "emitted": emitted, "extracted": extracted}
    payload["digest"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload


def main(argv) -> int:
    payload = measure()
    if "--digest" in argv:
        print(payload["digest"])
    else:
        json.dump(payload, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
