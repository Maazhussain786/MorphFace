"""
Command-line front end: arguments in, configured app out.

This is the only module that knows argparse exists. It owns exactly two jobs --
turn a command line into an `AppConfig`, and turn an exception into an exit code
-- so the frame loop in app.py never has to think about either.

Three ways in, all landing here:

    python run.py                    # the repository checkout
    python -m morphface              # the installed package
    morphface                        # the console script

Keeping it inside the package rather than in run.py is what makes the second and
third of those possible: a top-level run.py is not importable once the project is
installed into site-packages.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from morphface.app import MorphfaceApp
from morphface.camera import CameraError
from morphface.config import AppConfig
from morphface.model_store import ModelUnavailableError


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse `argv`, defaulting to the real command line.

    Taking the list as a parameter rather than reading sys.argv directly keeps
    this callable from a test without monkey-patching the interpreter state.
    """
    parser = argparse.ArgumentParser(
        prog="morphface",
        description="Live Luffy-style stretchy face effect with a grabbable mask.",
    )
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--width", type=int, default=960, help="capture width")
    parser.add_argument("--height", type=int, default=540, help="capture height")
    parser.add_argument(
        "--no-mirror", action="store_true", help="do not flip the image horizontally"
    )
    parser.add_argument(
        "--exposure",
        type=int,
        default=-5,
        help=(
            "manual exposure, as a base-2 log of shutter seconds "
            "(-5 = 1/32s, the default). Lower is darker but faster. "
            "This is the main frame-rate control -- see CameraConfig."
        ),
    )
    parser.add_argument(
        "--auto-exposure",
        action="store_true",
        help="let the camera choose exposure (brighter, but often 3x slower)",
    )
    parser.add_argument(
        "--input",
        choices=("hand", "mouse"),
        default="hand",
        help="grab with a pinching hand (default) or with the mouse",
    )
    parser.add_argument(
        "--no-face-mask",
        action="store_true",
        help="warp the whole frame, letting the background smear too",
    )
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> AppConfig:
    """Fold CLI arguments into the default config.

    `dataclasses.replace` returns a copy with fields overridden, which is how you
    modify a frozen dataclass -- you don't, you make a new one.
    """
    config = AppConfig()
    return replace(
        config,
        input_mode=args.input,
        camera=replace(
            config.camera,
            index=args.camera,
            width=args.width,
            height=args.height,
            mirror=not args.no_mirror,
            manual_exposure=None if args.auto_exposure else args.exposure,
        ),
        mask=replace(config.mask, enabled=not args.no_face_mask),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the app, converting the two expected failures into exit code 1.

    A missing camera and an undownloadable model are ordinary conditions, not
    bugs, so they get a one-line message rather than a traceback. Anything else
    propagates -- if it is a genuine defect, the stack trace is the useful thing.
    """
    args = parse_args(argv)
    try:
        MorphfaceApp(build_config(args)).run()
    except CameraError as error:
        print(f"Camera error: {error}", file=sys.stderr)
        return 1
    except ModelUnavailableError as error:
        print(f"Model error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.")
    return 0
