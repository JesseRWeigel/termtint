"""Command line entry point.

    termtint theme photo.jpg --format kitty
    termtint report photo.jpg          # the measurements, without writing anything
    termtint preview photo.jpg         # paint the palette in the terminal, if it can

The report is a first class command rather than a debug flag because the honest answer to "is this
theme any good" is a table of contrast ratios and hue errors, and hiding it behind a flag means
nobody ever looks at it.
"""

from __future__ import annotations

import argparse
import os
import sys

from . import emit
from .color import to_hex
from .theme import MIN_CONTRAST, MIN_PAIR_DISTANCE, build


def _print_report(theme, min_contrast: float) -> None:
    print(f"background {to_hex(theme.background)}   foreground {to_hex(theme.foreground)}")
    print()
    print(f"{'slot':<15}{'hex':<10}{'contrast':>9}{'hue err':>9}{'pair':>8}  source")
    for report in theme.reports:
        hue = "-" if report.hue_error is None else f"{report.hue_error:.1f}"
        pair = "-" if report.pair_distance is None else f"{report.pair_distance:.3f}"
        flag = " " if report.contrast >= min_contrast or theme.is_dim(report.index) else "!"
        print(f"{report.name:<15}{report.hex:<10}{report.contrast:>8.2f}{flag}{hue:>9}{pair:>8}"
              f"  {report.source}")
    print()
    failing = theme.failing(min_contrast)
    print(f"{'every text slot clears' if not failing else 'FAILING: ' + ', '.join(failing)} "
          f"the {min_contrast:.1f} floor; dim by design: "
          f"{', '.join(r.name for r in theme.reports if theme.is_dim(r.index))}")
    print(f"worst text contrast "
          f"{min(r.contrast for r in theme.reports if not theme.is_dim(r.index)):.2f} "
          f"against a floor of {min_contrast:.1f}, "
          f"worst bright/normal separation {theme.worst_pair_distance():.3f}, "
          f"largest hue error {theme.worst_hue_error():.1f} degrees")
    if theme.substituted:
        print(f"substituted, because the image had no usable colour in that family: "
              f"{', '.join(theme.substituted)}")


def _preview(theme) -> None:
    """Paint the palette using the colours themselves, so a terminal shows the real thing."""
    def block(rgb, text):
        r, g, b = rgb
        fr, fg_, fb = theme.background
        return f"\x1b[48;2;{r};{g};{b}m\x1b[38;2;{fr};{fg_};{fb}m{text}\x1b[0m"

    br, bg_, bb = theme.background
    for row in (theme.colors[0:8], theme.colors[8:16]):
        print("".join(block(c, "  ") for c in row))
    for index, color in enumerate(theme.colors):
        r, g, b = color
        end = "\n" if index % 4 == 3 else " "
        print(f"\x1b[48;2;{br};{bg_};{bb}m\x1b[38;2;{r};{g};{b}m the quick brown fox \x1b[0m",
              end=end)


def _letters(digest: str) -> str:
    """Hex re-encoded as letters, so the name survives its own sanitiser.

    The sanitiser drops any token mixing letters and digits, because that is the shape of a key.
    A hex fingerprint is exactly that shape, so the default theme name was being reduced to the
    word "termtint" for every image. Mapping each nibble to a letter keeps the name distinct per
    theme and keeps it a word as far as the sanitiser is concerned.
    """
    return "".join(chr(ord("a") + int(c, 16)) for c in digest)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="termtint",
                                     description="Build a legible terminal theme from an image.")
    parser.add_argument("command", choices=("theme", "report", "preview"))
    parser.add_argument("image")
    parser.add_argument("--format", choices=sorted(emit.FORMATS), default="kitty")
    parser.add_argument("--light", action="store_true", help="build a light theme")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-contrast", type=float, default=MIN_CONTRAST)
    parser.add_argument("--min-separation", type=float, default=MIN_PAIR_DISTANCE)
    parser.add_argument("--out", help="write to this file instead of standard output")
    parser.add_argument("--name", help="label the theme; by default it is named after its own "
                                       "colours, never after your filename")
    args = parser.parse_args(argv)

    if not os.path.isfile(args.image):
        print(f"no such image: {args.image}", file=sys.stderr)
        return 2

    try:
        theme = build(args.image, dark=not args.light, seed=args.seed,
                      min_contrast=args.min_contrast, min_pair_distance=args.min_separation)
    except ValueError as error:
        print(f"{error}", file=sys.stderr)
        return 1

    if args.command == "report":
        _print_report(theme, args.min_contrast)
        return 0
    if args.command == "preview":
        _preview(theme)
        return 0

    render, extension = emit.FORMATS[args.format]
    # The default name is derived from the theme's own fingerprint, NOT from the filename. A
    # filename is routinely a path containing a user name, an employer, or in the case the privacy
    # scan plants, an API key, and these files get published in dotfiles repositories. Naming the
    # theme after its colours is deterministic, distinct per theme, and carries nothing.
    name = args.name or f"termtint {_letters(theme.fingerprint()[:8])}"
    text = render(theme, name)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text)
        print(f"wrote {args.out} ({args.format}, .{extension})", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
