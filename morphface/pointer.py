"""
The input abstraction shared by the mouse and the hand.

Why this exists
---------------
`app.py` should not know or care whether a grab came from a mouse button or a
pinched thumb and forefinger. Both produce the same three things: "a grab
started here", "it moved to here", "it ended".

So both input sources emit the same `PointerEvent` type, and the app loop
handles one list of events regardless of origin. Adding a third source later --
a touchscreen, a game controller, face gestures -- means writing one new class
that emits these events, and changing nothing else.

This is the classic benefit of programming to an interface rather than a
concrete type. `PointerSource` below is a `Protocol`, which is Python's way of
saying "anything with a `poll` method of this shape counts" -- no inheritance
required, no base class to import. Structural typing, checked by the type
checker rather than at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Protocol

import numpy as np


class PointerAction(Enum):
    """What the user did, stripped of any device-specific detail."""

    PRESS = auto()
    """A grab began."""

    MOVE = auto()
    """The pointer moved. Only meaningful between a PRESS and a RELEASE."""

    RELEASE = auto()
    """The grab ended."""


@dataclass(frozen=True)
class PointerEvent:
    action: PointerAction
    position: np.ndarray
    """(2,) float32 pixel position within the frame."""


class PointerSource(Protocol):
    """Anything that can produce pointer events from a video frame.

    The `frame` argument is passed because vision-based sources (the hand
    tracker) need to look at the image to decide what happened. The mouse
    ignores it -- its events arrive from the OS -- but taking a uniform
    signature is what lets the app treat all sources identically.
    """

    def poll(self, frame: np.ndarray) -> list[PointerEvent]:
        """Return every event that has occurred since the last call."""
        ...

    def close(self) -> None:
        """Release any resources held by the source."""
        ...
