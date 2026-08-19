#!/usr/bin/env python3
"""Generate the test images, so the repository carries no photographs and no licences.

Synthetic images are also the only way to test the interesting cases on purpose. A photograph
either happens to contain a red or happens not to; these are built to contain exactly what each
test needs, including the two failure cases the project has to handle honestly:

  forest      plenty of green and blue, NO red and NO magenta, so slots must be substituted
  grey        no chroma at all, and mid grey, so no theme is possible and the tool must say so
  vivid       every family present, the case where the tool should have to substitute nothing
  dim         real hues but all of them dark, so contrast repair has to do the work
  paper       light background, exercising the light theme direction
"""

from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "images")
SIZE = 256

# One fixture is deliberately larger than `extract.load_pixels`'s max_side of 320, so the resize
# actually runs. Every other image here is 256 square, which is under that limit, so `thumbnail`
# returned without doing anything and THE RESAMPLING PATH HAD NEVER EXECUTED in any test or
# measurement. The sabotage suite found it: swapping the box filter for Lanczos, which invents
# colours at edges, changed nothing at all, because the line never ran.
LARGE = 640


def _blocks(colors, seed: int, noise: int = 6, size: int = SIZE) -> np.ndarray:
    """Paint irregular blocks so k-means sees clusters rather than a gradient."""
    rng = np.random.default_rng(seed)
    SIZE = size          # noqa: N806 - shadowed on purpose so the body below reads unchanged
    canvas = np.zeros((SIZE, SIZE, 3), dtype=np.float64)
    # Weighted bands: the first colour covers the most area, as a background would.
    edges = np.cumsum([w for _, w in colors], dtype=np.float64)
    edges = edges / edges[-1] * SIZE
    start = 0
    for (color, _), end in zip(colors, edges):
        stop = int(round(end))
        canvas[start:stop, :, :] = color
        start = stop
    canvas[start:, :, :] = colors[-1][0]
    # A little noise, so every cluster has spread and the k-means result is not degenerate.
    canvas += rng.normal(0.0, noise, canvas.shape)
    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)


IMAGES = {
    "forest": ([((18, 26, 20), 6), ((34, 62, 38), 3), ((92, 128, 76), 2), ((60, 96, 120), 1),
                ((186, 200, 150), 1), ((120, 150, 90), 2)], 1),
    "vivid": ([((16, 16, 22), 5), ((196, 44, 48), 2), ((62, 168, 82), 2), ((228, 190, 60), 2),
               ((58, 104, 210), 2), ((176, 62, 178), 1), ((72, 194, 202), 1),
               ((228, 228, 232), 1)], 2),
    "dim": ([((14, 14, 18), 6), ((72, 26, 28), 2), ((26, 62, 34), 2), ((70, 62, 24), 2),
             ((24, 36, 78), 2), ((66, 28, 70), 1), ((22, 62, 66), 1)], 3),
    "grey": ([((122, 122, 122), 5), ((134, 134, 134), 3), ((110, 110, 110), 3),
              ((128, 128, 128), 2)], 4),
    # Larger than max_side, with high-contrast edges, so downsampling is both exercised and
    # sensitive to the filter: a kernel with negative lobes rings at a hard boundary and produces
    # colours that were in neither neighbour.
    "oversize": ([((10, 10, 12), 4), ((250, 250, 252), 2), ((240, 30, 30), 2), ((20, 220, 60), 2),
                  ((30, 60, 240), 2), ((250, 240, 20), 1)], 6),
    "paper": ([((238, 234, 224), 6), ((196, 74, 62), 2), ((78, 122, 66), 2), ((188, 150, 52), 2),
               ((66, 96, 164), 2), ((150, 74, 148), 1), ((70, 150, 156), 1),
               ((44, 42, 40), 2)], 5),
}


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    for name, (colors, seed) in sorted(IMAGES.items()):
        array = _blocks(colors, seed, size=LARGE if name == "oversize" else SIZE)
        path = os.path.join(OUT, f"{name}.png")
        # optimize=False and no metadata: PNG writers can stamp a timestamp, and a fixture that
        # changes on every regeneration would make the tree impossible to verify as unmodified.
        Image.fromarray(array, "RGB").save(path, format="PNG", optimize=False)
        print(f"wrote {os.path.relpath(path, os.path.dirname(OUT))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
