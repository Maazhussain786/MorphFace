"""
Locating (and if necessary fetching) MediaPipe model files.

Why this file exists
--------------------
MediaPipe's modern Tasks API does not bundle model weights inside the Python
wheel -- you supply a `.task` bundle yourself. That is a deliberate design
choice by Google: it decouples the runtime from the models, so you can swap in a
different accuracy/size trade-off without reinstalling anything.

The practical consequence is that `pip install mediapipe` is not enough to run
this project. Rather than making that a manual setup step people get wrong, we
fetch each model once on first run and cache it in `models/`.

Keeping this in its own module means the tracker files stay focused on tracking,
and swapping to a bundled or user-supplied model later means editing one small
file.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_BASE_URL = "https://storage.googleapis.com/mediapipe-models"


@dataclass(frozen=True)
class ModelSpec:
    """One downloadable model bundle."""

    filename: str
    url: str
    approx_mb: float
    description: str


# We use the float16 builds throughout. Google also publishes float32 versions
# (larger, marginally more accurate) -- for a real-time visual effect the
# half-precision weights are the right trade.
FACE_LANDMARKER = ModelSpec(
    filename="face_landmarker.task",
    url=f"{_BASE_URL}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    approx_mb=3.6,
    description="468-point face mesh",
)

HAND_LANDMARKER = ModelSpec(
    filename="hand_landmarker.task",
    url=f"{_BASE_URL}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    approx_mb=7.5,
    description="21-point hand skeleton",
)

# Resolve relative to this file, not the working directory, so the app works no
# matter where you launch it from.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = _PROJECT_ROOT / "models"


class ModelUnavailableError(RuntimeError):
    """The model is absent and could not be downloaded."""


def ensure_model(spec: ModelSpec, model_dir: Path | None = None) -> Path:
    """Return a path to `spec`, downloading it if it is missing.

    Safe to call on every startup -- once the file exists this is a single
    filesystem check.
    """
    directory = model_dir or DEFAULT_MODEL_DIR
    path = directory / spec.filename

    if path.exists() and path.stat().st_size > 0:
        return path

    directory.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {spec.description} model (~{spec.approx_mb} MB) to {path} ...")

    # Download to a temporary name and rename only on success. An interrupted
    # download would otherwise leave a truncated .task file behind that looks
    # valid to the existence check above, and every later run would fail with a
    # baffling parse error from deep inside MediaPipe's C++ code.
    temp_path = path.with_suffix(".partial")
    try:
        urllib.request.urlretrieve(spec.url, temp_path)
        temp_path.replace(path)
    except (urllib.error.URLError, OSError) as error:
        temp_path.unlink(missing_ok=True)
        raise ModelUnavailableError(
            f"Could not download the model from {spec.url}\n"
            f"  reason: {error}\n"
            f"Download it manually and save it as: {path}"
        ) from error

    print("Model ready.")
    return path
