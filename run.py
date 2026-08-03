"""
Morphface entry point.

    python run.py                    # defaults
    python run.py --camera 1         # second webcam
    python run.py --width 1280 --height 720
    python run.py --no-mirror        # disable the mirror flip

Kept deliberately thin: parse arguments, build a config, run the app. All the
interesting behaviour lives in the `morphface` package.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from morphface.app import MorphfaceApp
from morphface.camera import CameraError
from morphface.config import AppConfig
from morphface.model_store import ModelUnavailableError


def parse_args() -> argparse.Namespace:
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
    return parser.parse_args()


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


def main() -> int:
    args = parse_args()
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


if __name__ == "__main__":
    raise SystemExit(main())
