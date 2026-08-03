"""
Mouse input -- one implementation of PointerSource.

Why a queue instead of just reading the cursor position
-------------------------------------------------------
OpenCV delivers mouse events through a callback that it invokes from inside
`cv2.waitKey()`. Those events arrive far more often than frames do -- a quick
drag can fire dozens of MOUSEMOVE events between two frames.

If the callback wrote to a single "latest position" variable, we would be fine
for movement but would *lose button presses*: a fast click-and-release between
two frames would leave no trace at all, and the grab would never happen.

So the callback does the least work possible -- append the event to a deque --
and `poll()` drains that deque once per frame. Nothing is dropped, and ordering
is preserved.

This module knows nothing about faces, springs or warping. It converts OS events
into a typed list. The app decides what they mean.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .pointer import PointerAction, PointerEvent


class MousePointer:
    """Captures OpenCV mouse callbacks into a drainable queue."""

    def __init__(self, window_name: str) -> None:
        self._events: deque[PointerEvent] = deque(maxlen=256)
        self._position = np.zeros(2, dtype=np.float32)
        cv2.setMouseCallback(window_name, self._on_mouse)

    def poll(self, _frame: np.ndarray) -> list[PointerEvent]:
        """Return every event since the last call and empty the queue.

        The frame is ignored -- mouse events come from the OS, not the image --
        but the signature matches PointerSource so the app can treat every input
        device the same way.
        """
        events = list(self._events)
        self._events.clear()
        return events

    def close(self) -> None:
        """Nothing to release; the callback dies with the window."""

    @property
    def position(self) -> np.ndarray:
        """Most recent cursor position, for drawing a hover indicator."""
        return self._position

    # -- OpenCV callback ---------------------------------------------------

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        """Invoked by OpenCV from within waitKey(). Keep this cheap.

        We only translate and enqueue. Doing real work here would run it on the
        GUI thread at mouse-event rate rather than frame rate, which would make
        the window sluggish during a fast drag.
        """
        self._position = np.array([x, y], dtype=np.float32)

        if event == cv2.EVENT_LBUTTONDOWN:
            action = PointerAction.PRESS
        elif event == cv2.EVENT_MOUSEMOVE:
            action = PointerAction.MOVE
        elif event == cv2.EVENT_LBUTTONUP:
            action = PointerAction.RELEASE
        else:
            return  # right-click, wheel, double-click: not used

        self._events.append(PointerEvent(action=action, position=self._position.copy()))
