"""
Drawing the mask, the grab handles and the HUD.

This module is pure presentation. It receives already-computed geometry and puts
pixels on screen; it never decides anything. That separation means you can
redesign the entire look without touching a line of the warping or physics.

Note on colours: OpenCV stores images as **BGR**, not RGB. A tuple of
(0, 0, 255) is red, not blue. This trips up everyone at least once.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import OverlayConfig
from .grab import GrabManager
from .warp import Pull

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_mask(
    frame: np.ndarray,
    points: np.ndarray,
    contours: np.ndarray,
    config: OverlayConfig,
    tessellation: np.ndarray | None = None,
) -> None:
    """Draw the translucent face mesh. Modifies `frame` in place.

    Pass `tessellation=None` to draw feature outlines only. The caller decides
    whether the wireframe is wanted; this function does not re-check the config,
    so there is exactly one place that owns that decision.

    Transparency technique: OpenCV's drawing functions have no alpha channel, so
    we draw at full strength onto a scratch copy and then blend that copy back
    over the original with `addWeighted`. One full-frame blend costs about a
    millisecond and gives us a proper translucent overlay.
    """
    layer = frame.copy()

    if tessellation is not None:
        # ~2,500 segments. LINE_8 (aliased) rather than LINE_AA here -- at this
        # density antialiasing costs several milliseconds and the difference is
        # imperceptible once the lines overlap.
        _draw_edges(
            layer, points, tessellation, config.mesh_color, config.mesh_thickness, cv2.LINE_8
        )

    # Feature outlines go on top, thicker and antialiased. There are only ~130
    # of them, so smoothing them is cheap and they carry most of the visual
    # read of "there is a mask on this face".
    _draw_edges(
        layer, points, contours, config.contour_color, config.contour_thickness, cv2.LINE_AA
    )

    cv2.addWeighted(layer, config.mesh_alpha, frame, 1.0 - config.mesh_alpha, 0.0, dst=frame)


def draw_grabs(
    frame: np.ndarray,
    pulls: list[Pull],
    manager: GrabManager,
    config: OverlayConfig,
) -> None:
    """Draw a handle for each active grab: anchor, tether and fingertip."""
    for pull in pulls:
        tip = tuple(int(v) for v in pull.tip)
        origin = tuple(int(v) for v in (pull.tip - pull.displacement))

        # Released grabs are mid-spring, so they get a muted colour -- an
        # instant visual cue for what is under your control and what is not.
        colour = config.grab_color if manager.is_dragging else config.spring_color

        if config.show_influence_circle:
            # Exactly the region the falloff function is acting on. Watching
            # this circle grow as you pull is the quickest way to understand
            # what WarpConfig.radius_growth does.
            cv2.circle(frame, tip, int(pull.radius), colour, 1, cv2.LINE_AA)

        cv2.line(frame, origin, tip, colour, 2, cv2.LINE_AA)
        cv2.circle(frame, origin, 4, colour, 1, cv2.LINE_AA)
        cv2.circle(frame, tip, 7, colour, -1, cv2.LINE_AA)


def draw_hand(
    frame: np.ndarray,
    points: np.ndarray,
    edges: np.ndarray,
    pinched: bool,
    thumb_tip: int,
    index_tip: int,
    config: OverlayConfig,
) -> None:
    """Draw the hand skeleton, colour-coded by pinch state.

    This is not decoration. Gesture input is invisible -- unlike a mouse there is
    no cursor and no click sound -- so without on-screen feedback you cannot tell
    whether the app saw your pinch or whether tracking dropped. The colour change
    is the entire feedback channel.
    """
    colour = config.pinch_color if pinched else config.hand_color

    _draw_edges(frame, points, edges, colour, 2, cv2.LINE_AA)
    for point in points.astype(np.int32):
        cv2.circle(frame, tuple(point), 3, colour, -1, cv2.LINE_AA)

    # The pinch itself: a line between the two tips that closes as you pinch.
    thumb = tuple(points[thumb_tip].astype(np.int32))
    index = tuple(points[index_tip].astype(np.int32))
    cv2.line(frame, thumb, index, colour, 2 if not pinched else 3, cv2.LINE_AA)
    for tip in (thumb, index):
        cv2.circle(frame, tip, 8 if pinched else 6, colour, 2, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    fps: float,
    face_found: bool,
    grab_count: int,
    show_help: bool,
    hand_mode: bool = False,
    hand_found: bool = False,
    face_only: bool = True,
) -> None:
    """Status text along the top, optional key reference below it."""
    face_status = "FACE LOCKED" if face_found else "NO FACE - step into frame"
    _text(frame, f"{fps:5.1f} FPS", (12, 26), (230, 230, 230))
    _text(frame, face_status, (12, 50), (120, 255, 120) if face_found else (100, 100, 255))

    row = 74
    if hand_mode:
        hand_status = "HAND LOCKED - pinch to grab" if hand_found else "NO HAND - raise your hand"
        _text(frame, hand_status, (12, row), (120, 255, 180) if hand_found else (100, 100, 255))
        row += 24

    _text(frame, f"grabs: {grab_count}", (12, row), (230, 230, 230))
    row += 24
    _text(
        frame,
        f"face-only warp: {'ON' if face_only else 'OFF (background will smear)'}",
        (12, row),
        (200, 200, 200),
        scale=0.45,
    )

    if show_help:
        grab_line = (
            "pinch thumb+index on your face  stretch it"
            if hand_mode
            else "drag on the face               stretch it"
        )
        lines = [
            grab_line,
            "unpinch / release              spring back",
            "B  face-only warp   I  hand/mouse input",
            "M  mask on/off      T  wireframe density",
            "R  reset grabs      S  save snapshot",
            "H  this help        Q / Esc  quit",
        ]
        for i, line in enumerate(lines):
            _text(frame, line, (12, row + 34 + i * 22), (200, 200, 200), scale=0.45)


# -- internals --------------------------------------------------------------


def _draw_edges(
    image: np.ndarray,
    points: np.ndarray,
    edges: np.ndarray,
    colour: tuple,
    thickness: int,
    line_type: int,
) -> None:
    """Draw every (i, j) pair in `edges` as a line between two landmarks.

    The indexing trick: `edges` is an (M, 2) array of landmark indices, and
    `points` is (N, 2) of coordinates. NumPy fancy-indexing `points[edges]`
    produces an (M, 2, 2) array -- M segments, 2 endpoints each, 2 coordinates
    each -- in a single vectorised operation, with no Python loop over 2,500
    edges. `cv2.polylines` then draws the whole batch in one call.
    """
    segments = points[edges].astype(np.int32)
    cv2.polylines(
        image, list(segments), isClosed=False, color=colour,
        thickness=thickness, lineType=line_type,
    )


def _text(
    image: np.ndarray,
    message: str,
    origin: tuple[int, int],
    colour: tuple,
    scale: float = 0.55,
) -> None:
    """Draw text with a dark outline so it stays readable on any background."""
    cv2.putText(image, message, origin, _FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, message, origin, _FONT, scale, colour, 1, cv2.LINE_AA)
