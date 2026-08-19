"""Entry point for `python3 -m termtint`.

Without this the package installs and imports fine and the documented invocation fails with
"No module named termtint.__main__", which reads like a broken install rather than a missing
four-line file.
"""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
