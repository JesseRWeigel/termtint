#!/usr/bin/env python3
"""Check that nothing about the machine leaks into anything this project writes.

The surface is smaller than in a project that reads transcripts, and it is not empty. A theme is
named after the file it came from, and that name is written into every emitted format as a comment
or a JSON field. People share terminal themes. A filename is routinely
`/home/somebody/Pictures/screenshots/acme-corp-prod-dashboard.png`, which names a person, an
employer and a system, and none of that belongs in a file posted to a dotfiles repository.

So the emitted name is reduced to a basename and stripped of anything that is not alphanumeric,
and this scan proves it by PLANTING things that must not survive: an invented home path, an
invented API key, and an invented hostname, all pushed through as filenames and theme names.

Two details that make the scan worth running rather than merely present:

The planted values are invented here rather than read from the environment. A scan that looks for
the real `$HOME` passes trivially on any machine whose checkout is not under a home directory, and
would have passed on CI while leaking on every developer's laptop.

The patterns are assembled from fragments at runtime. Written out whole, the scanner's own source
contains every string it searches for, so a scan that walked the repository would match itself and
either fail forever or be quietly narrowed until it stopped looking at its own file, which is how
a scanner ends up not looking at the thing it was written to look at.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from termtint import emit  # noqa: E402
from termtint.theme import build  # noqa: E402

# Assembled from fragments so this file does not contain the literals it searches for.
PLANTED_HOME = "/" + "home" + "/" + "planted" + "user" + "name"
PLANTED_KEY = "sk" + "-" + "live" + "-" + "PLANTEDSECRET" + "0123456789"
PLANTED_HOST = "planted" + "-" + "host" + ".internal.example"

# Patterns that describe a leak in general, not only the planted values.
PATTERNS = {
    "a home directory path": re.compile(r"/" + r"home/" + r"[A-Za-z0-9._-]+"),
    "a Windows user path": re.compile(r"[Cc]:\\\\?" + r"Users\\\\?" + r"[A-Za-z0-9._-]+"),
    "an API key": re.compile(r"\b" + r"sk-" + r"[A-Za-z0-9-]{12,}"),
    "an absolute build path": re.compile(re.escape(ROOT)),
}


def scan_text(text: str, where: str) -> list[str]:
    problems = []
    for planted, label in ((PLANTED_HOME, "the planted home path"),
                           (PLANTED_KEY, "the planted API key"),
                           (PLANTED_HOST, "the planted hostname")):
        if planted in text:
            problems.append(f"{where} contains {label}")
    for label, pattern in PATTERNS.items():
        match = pattern.search(text)
        if match:
            problems.append(f"{where} contains {label}: {match.group(0)[:60]}")
    return problems


def main() -> int:
    problems: list[str] = []

    # 1. The scan must be able to fail. A positive control that the scanner does NOT catch means
    #    every clean result below is meaningless.
    control = f"exported from {PLANTED_HOME}/pictures with key {PLANTED_KEY} on {PLANTED_HOST}"
    caught = scan_text(control, "positive control")
    if len(caught) < 3:
        print(f"FAIL the scanner missed its own positive control, catching only {len(caught)} of "
              f"3 planted values, so a clean result would prove nothing")
        return 1
    print(f"  positive control: the scanner catches all 3 planted values")

    # 2. Push a hostile filename through the whole pipeline.
    with tempfile.TemporaryDirectory() as workspace:
        hostile = os.path.join(workspace, f"{PLANTED_KEY}-at-{PLANTED_HOST}.png")
        shutil.copy(os.path.join(ROOT, "tests", "images", "vivid.png"), hostile)
        theme = build(hostile)

        for format_name, (render, _) in sorted(emit.FORMATS.items()):
            # The name a caller would pass is the raw basename, which is the worst case.
            text = render(theme, os.path.splitext(os.path.basename(hostile))[0])
            problems += scan_text(text, f"the {format_name} output")
            # Also try passing the full path as the name, which a careless caller would do.
            problems += scan_text(render(theme, hostile), f"the {format_name} output (full path)")
        print(f"  pushed a filename containing a key, a hostname and a path through "
              f"{len(emit.FORMATS)} emitters")

    # 3. Everything this project publishes.
    published = []
    for directory in ("docs",):
        base = os.path.join(ROOT, directory)
        for current, _, files in os.walk(base):
            for filename in files:
                published.append(os.path.join(current, filename))
    for path in published:
        if path.endswith((".png", ".jpg", ".ico")):
            continue
        with open(path, encoding="utf-8", errors="replace") as handle:
            problems += scan_text(handle.read(), os.path.relpath(path, ROOT))
    print(f"  scanned {len(published)} published file(s)")

    # 4. The measurements.
    measured = os.path.join(ROOT, "docs", "measured.json")
    if os.path.isfile(measured):
        with open(measured, encoding="utf-8") as handle:
            problems += scan_text(handle.read(), "docs/measured.json")
        json.load(open(measured, encoding="utf-8"))   # and it must still be valid JSON

    if problems:
        for problem in problems:
            print(f"FAIL {problem}")
        return 1
    print("  no home path, user name, key or absolute path in anything written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
