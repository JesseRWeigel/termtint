#!/usr/bin/env python3
"""Generate docs/index.html from the package, so the page cannot drift from the code.

    build_docs.py           rebuild the page
    build_docs.py --check   rebuild in memory and fail if the published page has drifted

Every colour and every number on the page is produced by calling the package, and `verify.sh`
rebuilds it and fails if the result differs from what is committed.

The page renders TEXT in each slot on the theme's own background, not just swatches. A row of
squares looks fine for any palette, including one whose red is illegible on its own background,
because a square carries no thin strokes. Legibility is a property of letters, so the page shows
letters, with the measured contrast printed beside them. A reader can then check the number
against their own eyes, which is the only honest way to present a claim about readability.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from termtint.color import to_hex  # noqa: E402
from termtint.slots import SLOTS  # noqa: E402
from termtint.theme import MIN_CONTRAST, MIN_PAIR_DISTANCE, build  # noqa: E402

DOCS = os.path.join(ROOT, "docs")
PAGE = os.path.join(DOCS, "index.html")
DATA = os.path.join(DOCS, "measured.json")

CASES = (("vivid", True, "Every family present. Nothing needed substituting."),
         ("forest", True, "No red and no magenta anywhere in the picture. Those slots are "
                          "substituted from the family reference, and the theme says so."),
         ("dim", True, "Real hues, all of them dark. Almost every slot had to be relit to clear "
                       "the contrast floor."),
         ("paper", False, "A light theme. Slots 7 and 15 sit at the background's end of the ramp "
                          "and are dim by design, exactly as they are in every light theme."))

STYLE = """
:root{color-scheme:light dark;--bg:#fbfaf8;--fg:#17181a;--muted:#5c616a;--line:#e4e5e8;
  --card:#fff;--bad:#a5342a}
@media (prefers-color-scheme:dark){:root{--bg:#131416;--fg:#e9e7e3;--muted:#8f949c;
  --line:#25282c;--card:#191b1e;--bad:#e08a8a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
  font:16px/1.6 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:56rem;margin:0 auto;padding:3rem 1.25rem 4rem}
h1{font-size:clamp(1.9rem,5vw,2.6rem);margin:0 0 .3rem;letter-spacing:-.03em}
h2{font-size:1.15rem;margin:2.8rem 0 .6rem;padding-bottom:.35rem;border-bottom:1px solid var(--line)}
h3{font-size:.95rem;margin:1.6rem 0 .5rem;font-weight:600}
p{color:var(--muted);max-width:44rem}.lede{color:var(--fg);font-size:1.05rem}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:1rem;
  margin:1rem 0}
.head{display:flex;gap:1rem;align-items:center;flex-wrap:wrap}
.head img{width:76px;height:76px;border-radius:8px;image-rendering:pixelated;flex:none}
.term{border-radius:8px;padding:.85rem 1rem;overflow-x:auto;
  font:13px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.term div{white-space:pre}
.chips{display:flex;flex-wrap:wrap;gap:3px;margin:.6rem 0 .2rem}
.chips i{width:30px;height:22px;border-radius:3px;display:block}
.wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:.83rem;min-width:34rem}
th,td{text-align:left;padding:.3rem .5rem;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-weight:600}td.num{font-variant-numeric:tabular-nums;text-align:right}
td.sub{color:var(--bad);font-weight:600}
code{background:var(--card);border:1px solid var(--line);border-radius:3px;padding:.08rem .3rem;
  font-size:.85em}
.refuse{border-left:3px solid var(--bad);padding-left:.9rem;margin:1rem 0;color:var(--muted)}
footer{margin-top:3.5rem;color:var(--muted);font-size:.85rem}
a{color:inherit}
"""


def data_uri(path: str) -> str:
    from PIL import Image

    with Image.open(path) as handle:
        image = handle.convert("RGB")
        image.thumbnail((96, 96), Image.BOX)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=False)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def terminal(theme) -> str:
    """A few lines of the kind of output these slots exist for, in the theme's own colours.

    The block sets `color` as well as `background`. Unspanned text between the coloured runs is
    ordinary terminal output and belongs in the theme's foreground; without this it inherits the
    PAGE's foreground, which is near black, and on a dark theme's background it disappears. The
    first render of this page showed `FAIL` followed by a gap where `test_the_thing` should have
    been, in three of the four samples. A sample of a theme that is partly not painted in the
    theme is exactly the thing this block exists to rule out.
    """
    background = to_hex(theme.background)
    foreground = to_hex(theme.foreground)
    by_name = {s.name: theme.colors[s.index] for s in SLOTS}

    def span(name, text):
        return f'<span style="color:{to_hex(by_name[name])}">{text}</span>'

    lines = [
        span("green", "+ added a line") + span("bright_black", "   # a diff, in slots 2 and 8"),
        span("red", "- removed a line"),
        span("bright_red", "FAIL") + " test_the_thing " + span("bright_black", "(0.31s)"),
        span("yellow", "warning:") + " deprecated call in " + span("cyan", "src/main.py")
        + span("bright_black", ":42"),
        span("blue", "~/projects") + span("magenta", " main ") + span("bright_green", "$ ")
        + span("white", "termtint theme dawn.png"),
        span("bright_blue", "info") + " every slot above is measured in the table",
    ]
    body = "".join(f"<div>{line}</div>" for line in lines)
    return (f'<div class="term" style="background:{background};color:{foreground}">'
            f"{body}</div>")


def swatches(theme) -> str:
    chips = "".join(f'<i style="background:{to_hex(c)}" title="{SLOTS[i].name} {to_hex(c)}"></i>'
                    for i, c in enumerate(theme.colors))
    return f'<div class="chips">{chips}</div>'


def table(theme) -> str:
    rows = []
    for report in theme.reports:
        hue = "-" if report.hue_error is None else f"{report.hue_error:.1f}"
        pair = "-" if report.pair_distance is None else f"{report.pair_distance:.3f}"
        dim = " (dim by design)" if theme.is_dim(report.index) else ""
        source = f'<td class="sub">{report.source}</td>' if report.source == "substituted" \
            else f"<td>{report.source}{dim}</td>"
        rows.append(f"<tr><td>{report.name}</td><td><code>{report.hex}</code></td>"
                    f'<td class="num">{report.contrast:.2f}</td><td class="num">{hue}</td>'
                    f'<td class="num">{pair}</td>{source}</tr>')
    return ('<div class=wrap><table><thead><tr><th>slot<th>hex<th>contrast<th>hue error'
            '<th>vs partner<th>source</tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>")


def render() -> tuple[str, dict]:
    sections = []
    measured = {"cases": [], "min_contrast": MIN_CONTRAST,
                "min_pair_distance": MIN_PAIR_DISTANCE}

    for name, dark, note in CASES:
        path = os.path.join(ROOT, "tests", "images", f"{name}.png")
        theme = build(path, dark=dark)
        substituted = (f"<p>Substituted, because the image has no colour in that family: "
                       f"<b>{', '.join(theme.substituted)}</b>.</p>") if theme.substituted else ""
        worst = min(r.contrast for r in theme.reports if not theme.is_dim(r.index))
        sections.append(
            f'<div class="card"><div class="head">'
            f'<img src="{data_uri(path)}" alt="the source image, {name}">'
            f"<div><h3>{name}{' (light)' if not dark else ''}</h3>"
            f"<p style='margin:0'>{note}</p></div></div>"
            f"{swatches(theme)}{terminal(theme)}{substituted}"
            f"<p>Worst contrast among the slots that carry text: <b>{worst:.2f} to 1</b>, "
            f"against a floor of {MIN_CONTRAST}. Closest bright/normal pair: "
            f"<b>{theme.worst_pair_distance():.3f}</b>, against a floor of "
            f"{MIN_PAIR_DISTANCE}.</p>{table(theme)}</div>")
        measured["cases"].append({
            "image": name, "dark": dark, "background": to_hex(theme.background),
            "worst_text_contrast": round(worst, 4),
            "worst_pair_distance": round(theme.worst_pair_distance(), 4),
            "substituted": theme.substituted,
            "slots": [{"name": r.name, "hex": r.hex, "contrast": round(r.contrast, 4),
                       "hue_error": None if r.hue_error is None else round(r.hue_error, 3),
                       "source": r.source} for r in theme.reports]})

    grey = os.path.join(ROOT, "tests", "images", "grey.png")
    try:
        build(grey)
        refusal = "This image was NOT refused, which is a bug."
    except ValueError as error:
        refusal = str(error)
    measured["achromatic_refusal"] = refusal

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>termtint</title>
<meta name="description" content="Terminal themes built from an image, where every slot is
measured for legibility and every colour is still the colour it is supposed to be.">
<style>{STYLE}</style>
</head>
<body>
<main>
  <h1>termtint</h1>
  <p class="lede">A terminal theme from an image, where slot 1 is still red and every colour that
  carries text is still readable on the background. Both of those are measured rather than
  hoped for.</p>

  <h2>The two things that make this harder than picking sixteen colours</h2>
  <p><b>The slots are roles, not decoration.</b> <code>git diff</code> prints deletions in slot 1
  and additions in slot 2. Every test runner prints failures in slot 1. Cluster a photograph of a
  forest and you get sixteen greens, and a theme whose slot 1 is sage green has not made a green
  theme, it has made one where failure looks like success. So each slot has a hue it must be near
  and a tolerance it must stay inside, and a colour that cannot meet it is refused rather than
  forced.</p>
  <p><b>Legibility is a measurement.</b> An extracted palette is frequently beautiful and
  unusable: a dim photograph yields a background and a red about 1.4 to 1 apart, and text in that
  red is not hard to read, it is invisible. Every slot that carries text is moved along the
  lightness axis, keeping its hue, until it clears {MIN_CONTRAST} to 1, which is the WCAG AA
  threshold for body text.</p>
  <p>The samples below are generated by running the code on this page's own build. The terminal
  lines are real text painted in the real slots, because a row of swatches looks fine for any
  palette at all.</p>

  <h2>Four images, four themes</h2>
  {"".join(sections)}

  <h2>The image it refuses</h2>
  <p>A picture with no colour in it cannot produce a theme with colour in it. The honest options
  are to invent one and not mention it, or to say so. It says so:</p>
  <div class="refuse">{refusal}</div>

  <footer>
    <p><a href="https://github.com/JesseRWeigel/termtint">termtint</a>. This page is generated
    from the package by <code>scripts/build_docs.py</code>, and the build fails if it drifts from
    the code. The images are synthetic and generated by <code>scripts/make_fixtures.py</code>, so
    the repository carries no photographs and no licences.</p>
  </footer>
</main>
</body>
</html>
"""
    return page, measured


def main(argv) -> int:
    page, measured = render()
    text = json.dumps(measured, indent=2, sort_keys=True) + "\n"

    if "--check" in argv:
        for path, fresh, label in ((PAGE, page, "docs/index.html"),
                                   (DATA, text, "docs/measured.json")):
            if not os.path.isfile(path):
                print(f"  FAIL {label} does not exist, so it was never published")
                return 1
            with open(path, encoding="utf-8") as handle:
                if handle.read() != fresh:
                    print(f"  FAIL {label} is stale: rebuilding it from the package changed it")
                    return 1
        print(f"  the published page matches the package ({len(page) // 1024} KB)")
        return 0

    os.makedirs(DOCS, exist_ok=True)
    with open(PAGE, "w", encoding="utf-8") as handle:
        handle.write(page)
    with open(DATA, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(f"wrote docs/index.html ({len(page) // 1024} KB) and docs/measured.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
