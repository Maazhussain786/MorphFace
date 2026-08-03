"""
Webcam capture.

This module exists so that the rest of the program never touches
`cv2.VideoCapture` directly. That buys us three things:

  1. Windows-specific backend handling lives in exactly one place.
  2. The camera is guaranteed to be released, because we implement the
     context-manager protocol (`with Camera(...) as cam:`).
  3. Swapping the webcam for a video file or a test pattern later means
     changing one class, not the whole app.
"""

from __future__ import annotations

import contextlib
import sys

import cv2
import numpy as np

from .config import CameraConfig


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or stops producing frames."""


class Camera:
    """A thin, well-behaved wrapper around an OpenCV video capture device."""

    def __init__(self, config: CameraConfig) -> None:
        self._config = config
        self._capture: cv2.VideoCapture | None = None

    # -- lifecycle ---------------------------------------------------------

    def open(self) -> Camera:
        """Open the device and apply the requested capture format."""
        capture = cv2.VideoCapture(self._config.index, self._preferred_backend())

        if not capture.isOpened():
            raise CameraError(
                f"Could not open camera index {self._config.index}. "
                "Check that no other application is using the webcam and that "
                "camera access is enabled in Windows privacy settings."
            )

        # These are requests. The driver rounds to the nearest supported mode,
        # so we read the values back afterwards rather than trusting them.
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.height)

        # A capture buffer of 1 means we always get the newest frame instead of
        # working through a backlog. Without it, interaction feels laggy under
        # load because you are reacting to frames that are several deep in a
        # queue. Not every backend honours it, hence the try/except.
        with contextlib.suppress(cv2.error):
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._apply_exposure(capture)

        self._capture = capture
        return self

    def _apply_exposure(self, capture: cv2.VideoCapture) -> None:
        """Pin the shutter time, which is what actually caps the frame rate.

        See CameraConfig.manual_exposure for the measurements -- on a typical
        indoor setup this is the difference between 10 FPS and 31 FPS.

        The two-step dance (disable auto, then set the value) is required: most
        drivers ignore CAP_PROP_EXPOSURE entirely while auto-exposure is still
        engaged. The 0.25 magic number is the DirectShow convention for "manual
        mode"; 0.75 means "auto".

        Every call here is best-effort. Camera property support is wildly
        inconsistent across drivers, and a webcam that refuses manual exposure
        should still run the app -- just slower. So we never raise on failure.
        """
        exposure = self._config.manual_exposure
        if exposure is None:
            return

        try:
            capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            capture.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
        except cv2.error:
            pass

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> Camera:
        return self.open()

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    # -- reading -----------------------------------------------------------

    def read(self) -> np.ndarray:
        """Return the next frame as a BGR uint8 array of shape (H, W, 3).

        Applies the mirror flip here, once, so every downstream module -- the
        tracker, the warp, the overlay -- works in the same coordinate space as
        what the user sees on screen. Mirroring later would mean landmark
        positions and mouse positions disagreed.
        """
        if self._capture is None:
            raise CameraError("Camera.read() called before open().")

        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise CameraError("Camera returned no frame (device disconnected?).")

        if self._config.mirror:
            # flipCode=1 means flip around the y-axis, i.e. left-right.
            frame = cv2.flip(frame, 1)

        return frame

    # -- introspection -----------------------------------------------------

    @property
    def resolution(self) -> tuple[int, int]:
        """Actual (width, height) the driver settled on."""
        if self._capture is None:
            raise CameraError("Camera.resolution read before open().")
        width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return width, height

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _preferred_backend() -> int:
        """Pick the capture backend.

        On Windows, OpenCV defaults to Media Foundation (MSMF), which commonly
        takes several seconds to open a UVC webcam and sometimes refuses to set
        a resolution at all. DirectShow (DSHOW) is the older API but opens
        almost instantly and is far more predictable with cheap USB cameras.

        CAP_ANY lets OpenCV choose, which is right on Linux and macOS.
        """
        return cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
