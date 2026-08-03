r"""
Hand landmark tracking, powered by MediaPipe Hand Landmarker.

Same two-stage architecture as the face tracker: a lightweight palm detector
finds the hand, then a landmark network regresses 21 3-D points on a crop. The
detector only re-runs when tracking is lost, which is what keeps it real-time.

The 21 landmarks
----------------
Fixed, documented ordering, same as the face mesh. The skeleton runs from the
wrist out along each finger, four points per finger:

        8   12  16  20        <- fingertips
        |   |   |   |
        7   11  15  19
        |   |   |   |
        6   10  14  18
        |   |   |   |
    4   5   9   13  17        <- knuckles (MCP joints)
     \  |  /   /   /
      3 |                     4 = THUMB tip
       \|                     8 = INDEX finger tip
        2                     0 = WRIST
        |
        1
        |
        0                     <- wrist

We need three of them: thumb tip (4) and index tip (8) to measure a pinch, and
wrist (0) plus middle knuckle (9) to measure how big the hand appears, so the
pinch threshold works at any distance from the camera.

This module does tracking only. Turning landmarks into grab events is the job of
pinch.py -- keeping inference separate from gesture interpretation means you can
tune the gesture without touching the model, and test the gesture logic with
synthetic landmarks and no camera.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import mediapipe as mp  # noqa: E402
from mediapipe.tasks import python as mp_python  # noqa: E402
from mediapipe.tasks.python import vision as mp_vision  # noqa: E402

from .config import HandConfig  # noqa: E402
from .model_store import HAND_LANDMARKER, ensure_model  # noqa: E402

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9
"""Middle-finger knuckle. Wrist-to-here is a stable proxy for hand size --
unlike fingertips, it does not move when you curl your fingers."""


def _edges_to_array(connections: list) -> np.ndarray:
    pairs = sorted((c.start, c.end) for c in connections)
    return np.array(pairs, dtype=np.int32)


HAND_EDGES = _edges_to_array(mp_vision.HandLandmarksConnections.HAND_CONNECTIONS)
"""The 21 bones of the hand skeleton, for drawing."""


@dataclass(frozen=True)
class HandResult:
    """One frame's worth of hand tracking."""

    points: np.ndarray
    """(21, 2) float32 landmark positions in **pixels**."""

    @property
    def pinch_point(self) -> np.ndarray:
        """Midpoint between thumb and index tips -- where the pinch 'is'."""
        return (self.points[THUMB_TIP] + self.points[INDEX_TIP]) * 0.5

    @property
    def pinch_gap(self) -> float:
        """Thumb-to-index distance, in pixels."""
        delta = self.points[THUMB_TIP] - self.points[INDEX_TIP]
        return float(np.hypot(delta[0], delta[1]))

    @property
    def hand_size(self) -> float:
        """Wrist-to-middle-knuckle distance -- the hand's own 'unit length'."""
        delta = self.points[MIDDLE_MCP] - self.points[WRIST]
        return max(float(np.hypot(delta[0], delta[1])), 1e-3)

    @property
    def normalised_pinch(self) -> float:
        """Pinch gap measured in hand-sizes rather than pixels.

        This is the number the gesture logic actually thresholds on, and making
        it scale-invariant is what lets one threshold work whether your hand is
        near the camera or far from it. Exactly the same reasoning as measuring
        the face grab radius in face-widths -- see face_frame.py.
        """
        return self.pinch_gap / self.hand_size


class HandTracker:
    """Wraps MediaPipe Hand Landmarker and adds temporal smoothing."""

    def __init__(self, config: HandConfig, model_path: Path | None = None) -> None:
        self._config = config
        self._smoothed: np.ndarray | None = None
        self._frame_index = 0

        path = model_path or ensure_model(HAND_LANDMARKER)
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=config.max_hands,
            min_hand_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
            min_hand_presence_confidence=config.min_presence_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def close(self) -> None:
        self._landmarker.close()

    def process(self, frame_bgr: np.ndarray) -> HandResult | None:
        """Run the model on one BGR frame. Returns None when no hand is found."""
        height, width = frame_bgr.shape[:2]

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        self._frame_index += 1
        result = self._landmarker.detect_for_video(
            image, int(self._frame_index * 1000 / 30)
        )

        if not result.hand_landmarks:
            self._smoothed = None
            return None

        landmarks = result.hand_landmarks[0]
        points = np.empty((len(landmarks), 2), dtype=np.float32)
        for i, landmark in enumerate(landmarks):
            points[i, 0] = landmark.x * width
            points[i, 1] = landmark.y * height

        return HandResult(points=self._smooth(points))

    def _smooth(self, points: np.ndarray) -> np.ndarray:
        """EMA smoothing, same technique and trade-off as the face tracker.

        Hands need noticeably *less* smoothing than faces. A jittery mask is
        ugly but harmless; a laggy grab feels broken, because you are actively
        steering it and your eye is comparing the on-screen grab against your
        own proprioception.
        """
        strength = float(self._config.smoothing)
        if self._smoothed is None or strength <= 0.0:
            self._smoothed = points
            return points

        self._smoothed = strength * self._smoothed + (1.0 - strength) * points
        return self._smoothed
