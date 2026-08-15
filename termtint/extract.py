"""Reduce an image to a set of candidate colours.

k-means in Oklab, seeded deterministically. Three decisions are worth stating because each one is
a place where the obvious choice is wrong.

*Oklab, not RGB.* Clustering in RGB puts cluster boundaries where the eye does not see them, so a
photograph of foliage yields several clusters that look identical and one cluster containing every
warm colour in the picture.

*Weighted by pixel count, but not only by pixel count.* A photograph is mostly sky and mostly
shadow. Pure frequency hands back eight blues and a black, and the small vivid regions, which are
the only source of red or magenta the image has, are averaged out of existence. So the candidate
set is deliberately larger than the number of slots and the assignment step picks from it, rather
than the extractor trying to guess which colours will be wanted.

*Determinism is a requirement, not a nicety.* The same image must produce the same theme, or the
published page cannot be checked against the data that generated it. k-means++ seeding uses an
explicit Generator, the iteration is capped, and ties are broken by index.
"""

from __future__ import annotations

import numpy as np

from .color import from_oklab, to_oklab


def load_pixels(path: str, max_side: int = 320) -> np.ndarray:
    """Read an image as an (n, 3) array of 8 bit RGB, downscaled and alpha composited.

    Downscaling first is what makes this fast enough to be interactive, and BOX is used rather
    than a smooth filter on purpose: Lanczos has negative lobes, so it invents colours that were
    never in the image, which for a tool whose entire claim is "these colours came from your
    picture" is exactly the wrong failure.
    """
    from PIL import Image

    with Image.open(path) as handle:
        image = handle.convert("RGBA")
        image.thumbnail((max_side, max_side), Image.BOX)
        rgba = np.asarray(image, dtype=np.uint8)

    alpha = rgba[..., 3].astype(np.float64) / 255.0
    # Composite onto mid grey rather than onto white or black. Either extreme drags every
    # semi-transparent pixel toward one end of the lightness range and creates clusters that are
    # artefacts of the compositing rather than of the image.
    composited = rgba[..., :3].astype(np.float64) * alpha[..., None] + 128.0 * (1.0 - alpha[..., None])
    return np.rint(composited).astype(np.uint8).reshape(-1, 3)


def _squared_distances(points: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Squared distance from every point to every centre, via the expansion rather than broadcast.

    The obvious `((points[:, None, :] - centres[None, :, :]) ** 2).sum(2)` materialises an array of
    n by k by 3 doubles, which for a quarter of a megapixel against forty centres is a hundred
    megabytes allocated and thrown away on every iteration. Expanding the square turns the same
    computation into one matrix multiply. The result is identical up to floating point rounding,
    and `tests/test_extract.py` asserts that against the broadcast form.

    Distances are clipped at zero because the expansion can produce a tiny negative for a point
    sitting exactly on a centre, and a negative squared distance later becomes a NaN in the
    k-means++ probability weights, which fails far from here and looks like a seeding bug.
    """
    point_norms = np.einsum("ij,ij->i", points, points)[:, None]
    centre_norms = np.einsum("ij,ij->i", centres, centres)[None, :]
    return np.maximum(point_norms - 2.0 * points @ centres.T + centre_norms, 0.0)


def kmeans(points: np.ndarray, k: int, seed: int, iterations: int = 40) -> np.ndarray:
    """k-means over Oklab points. Returns k centres as Oklab rows.

    Empty clusters are re-seeded to the point furthest from its own centre rather than dropped,
    because returning fewer than k centres would silently change the size of the candidate set and
    every caller downstream assumes it got what it asked for.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if len(points) < k:
        raise ValueError(f"cannot form {k} clusters from {len(points)} points")

    rng = np.random.default_rng(seed)
    centres = np.empty((k, points.shape[1]), dtype=np.float64)
    centres[0] = points[rng.integers(len(points))]
    # k-means++ seeding: each new centre is drawn with probability proportional to its squared
    # distance from the nearest existing centre, which is what stops all k centres landing in the
    # densest region of a photograph.
    closest = np.sum((points - centres[0]) ** 2, axis=1)
    for index in range(1, k):
        total = float(closest.sum())
        if total <= 0.0:
            centres[index] = points[rng.integers(len(points))]
        else:
            centres[index] = points[rng.choice(len(points), p=closest / total)]
        closest = np.minimum(closest, np.sum((points - centres[index]) ** 2, axis=1))

    for _ in range(iterations):
        distances = _squared_distances(points, centres)
        labels = np.argmin(distances, axis=1)
        moved = False
        for index in range(k):
            members = points[labels == index]
            if len(members) == 0:
                furthest = int(np.argmax(np.min(distances, axis=1)))
                centre = points[furthest]
            else:
                centre = members.mean(axis=0)
            if not np.allclose(centre, centres[index]):
                moved = True
            centres[index] = centre
        if not moved:
            break
    return centres


def candidates(path: str, count: int = 40, seed: int = 0) -> tuple[list[tuple[int, int, int]], np.ndarray]:
    """Extract `count` candidate colours from an image.

    Returns the colours and the share of pixels each one accounts for, sorted by that share, so a
    caller choosing a background has the information to pick the colour the image is actually
    made of rather than merely one that is dark.
    """
    pixels = load_pixels(path)
    lab = to_oklab(pixels)
    centres = kmeans(lab, count, seed=seed)

    labels = np.argmin(_squared_distances(lab, centres), axis=1)
    weights = np.bincount(labels, minlength=count).astype(np.float64) / len(lab)

    colours = [tuple(int(c) for c in from_oklab(centre)) for centre in centres]
    order = sorted(range(count), key=lambda i: (-weights[i], colours[i]))
    return [colours[i] for i in order], weights[order]
