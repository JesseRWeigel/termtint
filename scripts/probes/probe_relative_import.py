"""Must be REJECTED: a relative import names no module but still reaches the package."""
from ..termtint import color
print(color)
