"""
Makes `python -m morphface` work.

Python runs this file when the package is given to -m, so it stays a two-liner:
delegate to the CLI and use its return value as the process exit status.
"""

from __future__ import annotations

from morphface.cli import main

raise SystemExit(main())
