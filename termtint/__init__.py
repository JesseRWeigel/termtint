"""termtint: build a legible terminal theme from an image, and measure whether it worked."""

from .theme import MIN_CONTRAST, MIN_PAIR_DISTANCE, Theme, build

__all__ = ["Theme", "build", "MIN_CONTRAST", "MIN_PAIR_DISTANCE"]
__version__ = "1.0.0"
