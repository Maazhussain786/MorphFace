"""
The face's own coordinate system.

The problem this solves
-----------------------
Say you grab your left cheek at pixel (400, 300) and pull. Now you turn your
head. If the grab stays pinned to pixel (400, 300), it is no longer on your
cheek -- it is floating in space next to your ear. The effect instantly breaks.

The fix is to stop storing grabs in image pixels and store them relative to the
face instead: "38% of a face-width left of centre, 15% down". That description
stays true no matter where the head moves.

The transform
-------------
We build a **similarity transform** from the two outer eye corners. A similarity
transform is the family of transformations that combine:

    translation  (the head moved)
  + rotation     (the head tilted)
  + uniform scale (the head got closer to the camera)

and nothing else -- crucially it preserves angles and shape. That is exactly the
set of changes a rigid head undergoes under a moving camera, which is why it is
the right tool and why we do not need anything heavier like a full 3-D pose
solve or an affine fit.

Given eye corners a and b:

    origin = midpoint(a, b)        -- where the face is
    scale  = |b - a|               -- how big the face is
    angle  = atan2(b - a)          -- how tilted the face is

Converting a pixel into face-local space is then just: subtract the origin,
rotate back by -angle, divide by scale. Converting back reverses those three
steps in the opposite order.

Because scale is measured in the same units it divides out, face-local
coordinates are dimensionless. A local x of 0.5 means "half an eye-span to the
right of the face centre" whether the face is 80 or 800 pixels wide.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .face_tracker import EYE_CORNER_A, EYE_CORNER_B

# Guards against a degenerate frame where the model briefly collapses both eye
# corners onto the same spot; dividing by that would produce infinities that
# poison every downstream calculation.
_MIN_SCALE = 1e-3


@dataclass(frozen=True)
class FaceFrame:
    """A similarity transform between image pixels and face-local units."""

    origin: np.ndarray
    """(2,) float32. Midpoint of the eye corners, in pixels."""

    scale: float
    """Distance between the eye corners, in pixels. The face's 'unit length'."""

    angle: float
    """Rotation of the eye axis away from horizontal, in radians."""

    # -- construction ------------------------------------------------------

    @classmethod
    def from_landmarks(cls, points: np.ndarray) -> "FaceFrame":
        """Derive the frame from a full (468, 2) landmark array."""
        a = points[EYE_CORNER_A].astype(np.float32)
        b = points[EYE_CORNER_B].astype(np.float32)

        delta = b - a
        scale = float(np.hypot(delta[0], delta[1]))

        return cls(
            origin=((a + b) * 0.5).astype(np.float32),
            scale=max(scale, _MIN_SCALE),
            angle=float(np.arctan2(delta[1], delta[0])),
        )

    # -- the transform ------------------------------------------------------

    def to_local(self, image_points: np.ndarray) -> np.ndarray:
        """Image pixels -> face-local units.

        Accepts either a single (2,) point or an (N, 2) batch; NumPy broadcasts
        both through the same code.
        """
        centred = np.asarray(image_points, dtype=np.float32) - self.origin
        return self._rotate(centred, -self.angle) / self.scale

    def to_image(self, local_points: np.ndarray) -> np.ndarray:
        """Face-local units -> image pixels. The exact inverse of `to_local`."""
        scaled = np.asarray(local_points, dtype=np.float32) * self.scale
        return self._rotate(scaled, self.angle) + self.origin

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _rotate(vectors: np.ndarray, angle: float) -> np.ndarray:
        """Rotate 2-D vectors counter-clockwise by `angle` radians.

        The standard 2-D rotation matrix is

            R = [[cos t, -sin t],
                 [sin t,  cos t]]

        and rotating a column vector v is `R @ v`. Our points are stored as
        *rows*, not columns, so we use the transposed identity

            (R @ v)^T  ==  v^T @ R^T

        which is why the code reads `vectors @ R.T`. That one line handles a
        single point and a batch of 468 points identically -- for an (N, 2)
        input, each row is rotated independently.
        """
        cos_t = np.cos(angle, dtype=np.float32)
        sin_t = np.sin(angle, dtype=np.float32)
        rotation = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)
        return np.asarray(vectors, dtype=np.float32) @ rotation.T
