"""
Face landmark tracking, powered by Google's MediaPipe Face Landmarker.

What MediaPipe actually gives us
--------------------------------
Face Landmarker is a two-stage pipeline shipped as pre-trained TensorFlow Lite
models bundled into a single `.task` file:

  Stage 1 -- BlazeFace detector. Scans the whole frame, returns a crop
             containing a face. Relatively expensive.
  Stage 2 -- Landmark regressor. Takes that crop and predicts 468 3-D points
             covering the face surface. Cheap.

The clever part is that stage 1 only runs when tracking is lost. On a good
frame, MediaPipe reuses the previous frame's landmarks to derive the crop, so
steady-state cost is just the cheap regressor. That is why it hits real-time on
a CPU.

Coordinates come back *normalised*: x and y are fractions of image width and
height in [0, 1], z is depth relative to the head centre. We convert x and y to
pixels and drop z -- this is a 2-D effect.

Which API this uses
-------------------
MediaPipe has had two Python interfaces. The old `mediapipe.solutions.face_mesh`
module is what almost every tutorial online still shows -- but it was **removed**
in MediaPipe 0.10.3x. Code written against it now fails with
`AttributeError: module 'mediapipe' has no attribute 'solutions'`.

This file uses the current **Tasks API** (`mediapipe.tasks.python.vision`). The
practical differences:

  * you supply the model file yourself (see model_store.py)
  * you pass a `mp.Image` wrapper rather than a bare NumPy array
  * in VIDEO mode you must pass a monotonically increasing timestamp
  * mesh topology comes from `FaceLandmarksConnections` as objects with
    `.start`/`.end`, rather than sets of plain tuples

This module is the only place in the project that imports mediapipe. Everything
downstream sees plain NumPy arrays, which keeps the rest of the codebase
testable without a webcam or a model.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# MediaPipe's C++ core is chatty on stderr. Quieten it *before* importing it, so
# the console stays readable. 2 = warnings and errors only. Only the mediapipe
# import below is order-sensitive; cv2 and numpy are not.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import mediapipe as mp  # noqa: E402  (must follow the env vars above)
from mediapipe.tasks import python as mp_python  # noqa: E402
from mediapipe.tasks.python import vision as mp_vision  # noqa: E402

from .config import TrackerConfig  # noqa: E402
from .model_store import FACE_LANDMARKER, ensure_model  # noqa: E402


# ---------------------------------------------------------------------------
# Landmark indices we care about
# ---------------------------------------------------------------------------
# MediaPipe's 468 points follow a fixed, documented ordering -- index 33 is the
# same anatomical spot on every face, every frame. These two are the outer
# corners of the two eyes. We use them to define the face's coordinate frame
# (see face_frame.py) because they are far apart, rigidly attached to the
# skull, and barely move when you talk or smile.
#
# A note on naming: MediaPipe labels sides from the *subject's* point of view,
# and we mirror the image anyway, so calling these "left" and "right" invites
# confusion. They are simply the two ends of the eye axis, and we always use
# them in the same order, which is all the maths requires.
EYE_CORNER_A = 33
EYE_CORNER_B = 263
NOSE_TIP = 1


def _edges_to_array(connections: list) -> np.ndarray:
    """Convert MediaPipe's Connection list into an (M, 2) int array.

    The Tasks API publishes mesh topology as a list of `Connection` objects,
    each carrying `.start` and `.end` landmark indices. We flatten that into a
    plain integer array once, at import time, so the draw loop is pure array
    indexing rather than attribute lookups on 2,556 Python objects every frame.

    Sorting makes the order deterministic. Without it, overlapping antialiased
    lines could blend differently between runs, which makes visual debugging
    unreliable.
    """
    pairs = sorted((c.start, c.end) for c in connections)
    return np.array(pairs, dtype=np.int32)


_connections = mp_vision.FaceLandmarksConnections

TESSELLATION_EDGES = _edges_to_array(_connections.FACE_LANDMARKS_TESSELATION)
"""Every edge of the full triangle mesh -- 2,556 line segments."""

CONTOUR_EDGES = _edges_to_array(_connections.FACE_LANDMARKS_CONTOURS)
"""Feature outlines: eyes, brows, lips, face oval. 124 segments."""

FACE_OVAL_EDGES = _edges_to_array(_connections.FACE_LANDMARKS_FACE_OVAL)
"""The jaw-and-forehead boundary loop, 36 segments."""


@dataclass(frozen=True)
class FaceResult:
    """One frame's worth of tracking output."""

    points: np.ndarray
    """(468, 2) float32 array of landmark positions in **pixels**."""

    @property
    def count(self) -> int:
        return int(self.points.shape[0])


class FaceTracker:
    """Wraps MediaPipe Face Landmarker and adds temporal smoothing."""

    def __init__(self, config: TrackerConfig, model_path: Path | None = None) -> None:
        self._config = config
        self._smoothed: np.ndarray | None = None

        # Monotonic millisecond counter required by VIDEO mode. MediaPipe uses
        # it to decide whether frames are sequential; going backwards raises.
        # We synthesise it from a frame counter rather than the wall clock so a
        # slow frame can never produce a duplicate or out-of-order timestamp.
        self._frame_index = 0

        path = model_path or ensure_model(FACE_LANDMARKER)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(path)),
            # VIDEO mode enables the tracking fast path described above. IMAGE
            # mode would re-run full detection on every frame, roughly tripling
            # the cost; LIVE_STREAM mode is async and delivers results via a
            # callback, which would complicate our simple synchronous loop.
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=config.max_faces,
            min_face_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
            # These two extra heads are for expression retargeting and 3-D pose.
            # We need neither, and disabling them saves work every frame.
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FaceTracker":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def process(self, frame_bgr: np.ndarray) -> FaceResult | None:
        """Run the model on one BGR frame. Returns None when no face is found."""
        height, width = frame_bgr.shape[:2]

        # MediaPipe expects RGB; OpenCV hands us BGR. This ordering mismatch is
        # a classic source of silently-degraded model accuracy -- the model
        # still returns *something*, just worse, so it is easy to miss.
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        self._frame_index += 1
        timestamp_ms = int(self._frame_index * 1000 / 30)
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        if not result.face_landmarks:
            # Drop the smoothing history. If we kept it, the mask would snap
            # from the stale position to the new one when the face returns.
            self._smoothed = None
            return None

        landmarks = result.face_landmarks[0]
        points = np.empty((len(landmarks), 2), dtype=np.float32)
        for i, landmark in enumerate(landmarks):
            points[i, 0] = landmark.x * width
            points[i, 1] = landmark.y * height

        return FaceResult(points=self._smooth(points))

    # -- internals ---------------------------------------------------------

    def _smooth(self, points: np.ndarray) -> np.ndarray:
        """Exponential moving average over landmark positions.

            smoothed = s * previous + (1 - s) * current

        Neural-network landmark predictions wobble by a pixel or two between
        frames even on a perfectly still face, because each frame is an
        independent forward pass. Blending with history suppresses that jitter.

        The trade-off is pure lag: every unit of smoothing is a unit of delay
        before the mask catches up with a fast head turn. `s` is the
        `smoothing` value in TrackerConfig.
        """
        strength = float(self._config.smoothing)
        if self._smoothed is None or strength <= 0.0:
            self._smoothed = points
            return points

        self._smoothed = strength * self._smoothed + (1.0 - strength) * points
        return self._smoothed
