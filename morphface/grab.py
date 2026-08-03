"""
Grab state and the snap-back physics.

Division of labour
------------------
`warp.py` bends pixels but has no memory. This module owns everything that
persists between frames: which grabs exist, where they are anchored on the face,
how fast they are moving, and how they spring home when released.

Anchoring
---------
A grab stores its origin in **face-local coordinates** (see face_frame.py), not
pixels. Every frame we convert back to pixels using the current face pose, so
the grab rides along as you move, tilt, or lean toward the camera. Its radius is
stored in face-local units too, so the effect keeps the same proportions when
your face gets bigger on screen.

The spring
----------
On release a grab becomes a damped harmonic oscillator -- the standard physics
model for anything springy. Two forces act on the displacement x:

    Hooke's law    F = -k * x     pulls it back toward home, harder when further
    Damping        F = -c * v     resists motion, bleeding off energy

Treating mass as 1 so that force equals acceleration:

    a = -k*x - c*v

The ratio between k and c decides the character of the motion:

    c  = 2*sqrt(k)   critically damped -- returns fastest with no overshoot
    c  > 2*sqrt(k)   overdamped        -- sluggish, creeps home
    c  < 2*sqrt(k)   underdamped       -- overshoots and oscillates

We deliberately run underdamped. The overshoot *is* the cartoon boing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import SpringConfig, WarpConfig
from .face_frame import FaceFrame
from .warp import Pull

# Cap the simulated timestep. If the app stalls -- window dragged, a slow frame,
# a breakpoint -- a huge dt would make the explicit integrator below take one
# enormous step and fling the spring to infinity. Clamping means a stall shows
# up as the animation briefly slowing down, which is invisible, instead of the
# face exploding, which is not.
_MAX_TIMESTEP = 1.0 / 30.0


@dataclass
class Grab:
    """A single pinch of the face. Mutable -- it evolves every frame."""

    local_origin: np.ndarray
    """(2,) float32. Anchor point in face-local units."""

    local_radius: float
    """Influence radius in face-local units."""

    displacement: np.ndarray
    """(2,) float32. Current offset from the anchor, in pixels."""

    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))
    """(2,) float32. Rate of change of `displacement`, pixels per second."""

    held: bool = True
    """True while the mouse button is down. Held grabs follow the cursor;
    released grabs are handed over to the spring."""

    previous_displacement: np.ndarray = field(
        default_factory=lambda: np.zeros(2, np.float32)
    )
    """Last frame's displacement, used to estimate drag speed for the flick."""


class GrabManager:
    """Owns every live grab and advances the simulation."""

    def __init__(self, spring: SpringConfig, warp: WarpConfig) -> None:
        self._spring = spring
        self._warp = warp
        self._grabs: list[Grab] = []
        self._active: Grab | None = None

    # -- input events ------------------------------------------------------

    def begin(self, image_point: np.ndarray, face: FaceFrame | None) -> bool:
        """Start a grab at a screen position. False if there is no face to grab."""
        if face is None:
            return False

        grab = Grab(
            local_origin=face.to_local(image_point),
            local_radius=self._warp.base_radius_ratio,
            displacement=np.zeros(2, dtype=np.float32),
        )
        self._grabs.append(grab)
        self._active = grab
        return True

    def drag(self, image_point: np.ndarray, face: FaceFrame | None) -> None:
        """Move the held grab to follow the cursor.

        Deliberately does no time-based work -- velocity is derived in
        `update()` instead. Mouse events arrive at an irregular rate that has
        nothing to do with the frame rate, so measuring speed here would give
        noisy, resolution-dependent numbers.
        """
        if self._active is None or face is None:
            return

        origin = face.to_image(self._active.local_origin)
        offset = np.asarray(image_point, dtype=np.float32) - origin

        # Clamp the stretch. Past this the warp stops looking elastic and the
        # fixed-point inversion in warp.forward_points loses accuracy.
        limit = self._warp.max_stretch_ratio * face.scale
        length = float(np.linalg.norm(offset))
        if length > limit:
            offset *= limit / length

        self._active.displacement = offset

    def release(self) -> None:
        """Let go. The active grab keeps its velocity and starts springing."""
        if self._active is None:
            return

        gain = self._spring.release_velocity_gain
        self._active.velocity = (self._active.velocity * gain).astype(np.float32)
        self._active.held = False
        self._active = None

    def clear(self) -> None:
        self._grabs.clear()
        self._active = None

    # -- simulation --------------------------------------------------------

    def update(self, dt: float, face: FaceFrame | None) -> None:
        """Advance all grabs by `dt` seconds."""
        dt = float(np.clip(dt, 1e-4, _MAX_TIMESTEP))
        survivors: list[Grab] = []

        for grab in self._grabs:
            if grab.held:
                self._track_drag_velocity(grab, dt)
                survivors.append(grab)
            elif self._step_spring(grab, dt, face):
                survivors.append(grab)
            # A grab that fails _step_spring has come to rest and is dropped.

        self._grabs = survivors

    def pulls(self, face: FaceFrame | None) -> list[Pull]:
        """Translate grabs into the pixel-space Pulls that warp.py consumes.

        With no face we return nothing, so the frame passes through unwarped.
        Grabs are kept alive rather than deleted -- look back at the camera and
        they are still there, exactly where you left them on your face.
        """
        if face is None:
            return []

        result: list[Pull] = []
        for grab in self._grabs:
            origin = face.to_image(grab.local_origin)
            stretch = float(np.linalg.norm(grab.displacement))

            # Radius has two parts: a fixed size proportional to the face, plus
            # a term that widens the influence as you pull further. See
            # WarpConfig.radius_growth for why the second term matters.
            radius = grab.local_radius * face.scale + stretch * self._warp.radius_growth

            result.append(
                Pull(
                    tip=(origin + grab.displacement).astype(np.float32),
                    displacement=grab.displacement.copy(),
                    radius=radius,
                )
            )
        return result

    @property
    def count(self) -> int:
        return len(self._grabs)

    @property
    def is_dragging(self) -> bool:
        return self._active is not None

    # -- internals ---------------------------------------------------------

    def _track_drag_velocity(self, grab: Grab, dt: float) -> None:
        """Estimate how fast the user is dragging, for the flick-on-release.

        Raw per-frame deltas are spiky, so we smooth them with an EMA. Without
        this, releasing mid-flick would give the spring whatever random velocity
        the final frame happened to measure.
        """
        instantaneous = (grab.displacement - grab.previous_displacement) / dt
        smoothing = self._spring.velocity_smoothing
        grab.velocity = (
            smoothing * grab.velocity + (1.0 - smoothing) * instantaneous
        ).astype(np.float32)
        grab.previous_displacement = grab.displacement.copy()

    def _step_spring(self, grab: Grab, dt: float, face: FaceFrame | None) -> bool:
        """Integrate one step of the damped oscillator. False once at rest.

        Integration is **semi-implicit Euler**: update velocity first, then use
        the *new* velocity to update position. That one-line reordering versus
        plain (explicit) Euler is what keeps a spring simulation stable instead
        of gaining energy and blowing up over time.
        """
        acceleration = -self._spring.stiffness * grab.displacement - (
            self._spring.damping * grab.velocity
        )
        grab.velocity = (grab.velocity + acceleration * dt).astype(np.float32)
        grab.displacement = (grab.displacement + grab.velocity * dt).astype(np.float32)

        # A very fast flick could still overshoot the stretch limit; re-clamp so
        # the warp never leaves its well-behaved range.
        if face is not None:
            limit = self._warp.max_stretch_ratio * face.scale
            length = float(np.linalg.norm(grab.displacement))
            if length > limit:
                grab.displacement *= limit / length

        at_home = float(np.linalg.norm(grab.displacement)) < self._spring.rest_position
        is_slow = float(np.linalg.norm(grab.velocity)) < self._spring.rest_velocity
        return not (at_home and is_slow)
