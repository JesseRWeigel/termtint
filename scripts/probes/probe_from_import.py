"""Must be REJECTED: reaches into a submodule."""
from termtint.color import contrast_ratio
print(contrast_ratio((0, 0, 0), (255, 255, 255)))
