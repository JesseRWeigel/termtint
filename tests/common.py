"""Shared fixtures. Themes are cached because building one is seconds, not milliseconds.

The cache is keyed on every argument that changes the result. If a test needs a theme built with
different settings it gets a different entry, so caching cannot make two different configurations
silently share an answer.
"""

import functools
import os

from termtint.theme import build

IMAGES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")


def image(name: str) -> str:
    return os.path.join(IMAGES, f"{name}.png")


@functools.lru_cache(maxsize=None)
def cached_build(name: str, dark: bool = True, seed: int = 0):
    return build(image(name), dark=dark, seed=seed)
