"""
Morphface entry point for a repository checkout.

    python run.py                    # defaults
    python run.py --camera 1         # second webcam
    python run.py --width 1280 --height 720
    python run.py --no-mirror        # disable the mirror flip

A shim, and deliberately nothing more. The argument parsing it used to hold now
lives in `morphface/cli.py`, because a top-level run.py stops being importable
the moment the project is installed rather than cloned -- so the same code has to
sit inside the package to serve `python -m morphface` and the `morphface`
console script as well. This file remains so the command in the README, and in
anyone's muscle memory, keeps working.
"""

from __future__ import annotations

from morphface.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
