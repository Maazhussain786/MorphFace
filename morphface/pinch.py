"""
Turning a pinching hand into grab events.

This is a gesture state machine, deliberately kept separate from the model
inference in hand_tracker.py. That split means you can tune how a pinch *feels*
without touching the tracker, and test this logic with synthetic landmarks and
no camera at all.

The state machine
-----------------
    ┌──────────┐   gap < close_threshold    ┌──────────┐
    │   OPEN   │ ─────────────────────────► │  PINCHED │
    │          │ ◄───────────────────────── │          │
    └──────────┘   gap > open_threshold     └──────────┘
         │                                        │
      (nothing)                          emit PRESS on entry
                                         emit MOVE while here
                                         emit RELEASE on exit

Two thresholds, not one: the Schmitt trigger
--------------------------------------------
The obvious design uses a single threshold -- pinched if the gap is below it,
open if above. That fails badly in practice.

Landmark predictions jitter by a pixel or two every frame. If you hold your hand
right at the threshold, the measured gap dances across it, and the state flips
PRESS / RELEASE / PRESS / RELEASE many times per second. You get a burst of
grabs and springs instead of one steady pull.

The fix is **hysteresis**: use a lower threshold to close and a higher one to
open, leaving a dead band between them where nothing changes. Once pinched, you
must open noticeably wider than the closing point before it registers as
released. This is a Schmitt trigger, the same circuit used to clean up noisy
digital signals in electronics, and the same idea behind a thermostat that will
not rapidly cycle your heating.

Grace period
------------
Hand tracking drops out briefly -- your hand turns edge-on, motion blur, a hand
leaves the frame edge. Releasing the grab instantly on every dropped frame would
make the effect flicker constantly.

So a pinch survives a configurable number of consecutive frames with no hand
before it is released. Past that we assume you really did let go.
"""

from __future__ import annotations

import numpy as np

from .config import HandConfig
from .hand_tracker import HandResult, HandTracker
from .pointer import PointerAction, PointerEvent


class HandPointer:
    """A PointerSource driven by a pinch gesture."""

    def __init__(self, config: HandConfig, tracker: HandTracker | None = None) -> None:
        self._config = config
        self._tracker = tracker or HandTracker(config)
        self._pinched = False
        self._missing_frames = 0
        self._last_result: HandResult | None = None

    # -- PointerSource -----------------------------------------------------

    def poll(self, frame: np.ndarray) -> list[PointerEvent]:
        """Run the hand model on this frame and return any resulting events."""
        result = self._tracker.process(frame)
        self._last_result = result

        if result is None:
            return self._handle_missing_hand()

        self._missing_frames = 0
        return self._handle_hand(result)

    def close(self) -> None:
        self._tracker.close()

    # -- state for the overlay ---------------------------------------------

    @property
    def hand(self) -> HandResult | None:
        """Latest tracking result, so the overlay can draw the skeleton."""
        return self._last_result

    @property
    def is_pinched(self) -> bool:
        return self._pinched

    # -- internals ---------------------------------------------------------

    def _handle_hand(self, result: HandResult) -> list[PointerEvent]:
        gap = result.normalised_pinch
        position = result.pinch_point.astype(np.float32)

        if not self._pinched:
            if gap < self._config.pinch_close:
                self._pinched = True
                return [PointerEvent(PointerAction.PRESS, position)]
            return []

        # Already pinched. Note the asymmetric threshold -- this is the
        # hysteresis described in the module docstring.
        if gap > self._config.pinch_open:
            self._pinched = False
            return [PointerEvent(PointerAction.RELEASE, position)]

        return [PointerEvent(PointerAction.MOVE, position)]

    def _handle_missing_hand(self) -> list[PointerEvent]:
        """No hand this frame. Hold the grab briefly before giving up."""
        if not self._pinched:
            return []

        self._missing_frames += 1
        if self._missing_frames <= self._config.grace_frames:
            return []  # assume a momentary tracking dropout, keep holding

        self._pinched = False
        # Release at the last known pinch position rather than a made-up one, so
        # the spring launches from where the grab actually was.
        position = (
            self._last_result.pinch_point.astype(np.float32)
            if self._last_result is not None
            else np.zeros(2, dtype=np.float32)
        )
        return [PointerEvent(PointerAction.RELEASE, position)]
