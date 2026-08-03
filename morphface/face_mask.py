"""
Building a soft alpha mask of the face region.

The problem this solves
-----------------------
Without a mask, the warp bends every pixel inside the grab radius -- including
the wall behind you, your shoulder, and anything else nearby. Pull your cheek and
the background smears along with it, which instantly breaks the illusion.

The fix that does NOT work
--------------------------
The obvious idea is to zero the displacement outside the face, so background
pixels simply never move.

That fails, and understanding why is the important part. If nothing outside the
face outline is allowed to move, the stretch gets clipped dead at your jawline --
the face can never extend past its original silhouette. But extending past the
silhouette is the entire effect. Luffy's cheek ends up well outside his head
outline. Clamping to the face region gives you a face that squirms inside a fixed
boundary, which looks nothing like rubber.

What actually works: warp, then composite
-----------------------------------------
Warp the image as before, letting it reach anywhere. Separately, warp *this
mask* through the exact same displacement map. Then blend:

    output = warped_image * warped_mask + original_image * (1 - warped_mask)

The warped mask answers a subtly different question from the original mask. The
original says "where is the face?". The warped one says **"where did face
material end up?"** -- and that region does extend beyond the original outline,
exactly as far as you pulled.

So the stretched cheek is drawn over the background, while background that was
merely *near* the grab is left untouched. You get the reach of an unrestricted
warp with the cleanliness of a masked one.

Why the mask is soft, not binary
--------------------------------
A hard 0/1 mask produces a visible cut-out edge -- the face looks pasted on. A
Gaussian blur across the boundary gives a few pixels of gradual blend, which
reads as a continuous surface. The blur radius scales with face size so it looks
the same whether you are near or far from the camera.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import MaskConfig
from .face_tracker import FACE_OVAL_EDGES

FACE_OVAL_INDICES = np.unique(FACE_OVAL_EDGES)
"""The 36 landmark indices forming the jaw-and-forehead boundary loop.

Taken from the edge list rather than hard-coded, so it stays correct if
MediaPipe ever revises the topology.
"""


class FaceMaskBuilder:
    """Turns face landmarks into a soft alpha mask, reusing its buffers."""

    def __init__(self, width: int, height: int, config: MaskConfig) -> None:
        self._width = width
        self._height = height
        self._config = config

        # The mask is built small and scaled up -- see MaskConfig.resolution_divisor.
        divisor = max(1, int(config.resolution_divisor))
        self._divisor = divisor
        self._small_size = (max(width // divisor, 16), max(height // divisor, 16))

        # uint8 rather than float32. The mask is an alpha channel, so 8 bits of
        # precision is already more than the eye can resolve, and every stage
        # that touches it -- blur, resize, and the composite in warp.py -- has a
        # faster integer path. It also halves the memory traffic.
        self._small = np.zeros((self._small_size[1], self._small_size[0]), dtype=np.uint8)
        self._mask = np.zeros((height, width), dtype=np.uint8)

    def build(self, points: np.ndarray, face_scale: float) -> np.ndarray:
        """Return an (H, W) uint8 mask, 255 inside the face and 0 outside.

        `face_scale` is the eye-corner distance from FaceFrame, used to size the
        margin and blur in face-relative units so the mask behaves identically at
        any distance from the camera.
        """
        self._small.fill(0.0)

        # Everything below happens in the downscaled space, so every geometric
        # quantity -- the outline, the margin, the blur sigma -- is divided by
        # the same factor. Forgetting one of these is the classic bug in
        # multi-resolution code: the shape would be right but the softness
        # wrong, or vice versa.
        scale = 1.0 / self._divisor
        outline = points[FACE_OVAL_INDICES].astype(np.float32) * scale

        # A convex hull rather than the raw point order. The oval landmarks are
        # not guaranteed to arrive in boundary order, and fillPoly on
        # out-of-order points produces a self-intersecting star shape. The face
        # outline is very nearly convex, so the hull is both a faithful
        # approximation and immune to ordering.
        hull = cv2.convexHull(outline)

        expanded = self._expand(hull, self._config.margin_ratio * face_scale * scale)
        cv2.fillConvexPoly(self._small, expanded.astype(np.int32), 255)

        # Passing (0, 0) for the kernel size makes OpenCV derive it from sigma,
        # which is the direction we want -- we know the blur radius we need in
        # face-relative units, not the kernel size.
        sigma = max(self._config.softness_ratio * face_scale * scale, 1.0)
        cv2.GaussianBlur(self._small, (0, 0), sigma, dst=self._small)

        if self._divisor == 1:
            np.copyto(self._mask, self._small)
        else:
            # Linear interpolation on upscale adds a little extra smoothing,
            # which for a mask edge is a feature rather than a compromise.
            cv2.resize(
                self._small,
                (self._width, self._height),
                dst=self._mask,
                interpolation=cv2.INTER_LINEAR,
            )

        return self._mask

    @staticmethod
    def _expand(hull: np.ndarray, pixels: float) -> np.ndarray:
        """Push every hull vertex outward from the centroid by `pixels`.

        The face oval traces the jawline and hairline fairly tightly. Without a
        margin the very edge of the face sits right on the mask boundary, where
        the blur has already faded it -- so the jaw edge would go translucent
        during a stretch. A small outward margin keeps the whole face at full
        opacity and pulls in a little hair and neck, which looks correct.

        Expanding along the centroid-to-vertex direction (rather than the true
        polygon normal) is an approximation, but for a roughly elliptical shape
        the two are nearly identical, and this needs no edge-adjacency
        bookkeeping.
        """
        points = hull.reshape(-1, 2)
        centroid = points.mean(axis=0)

        offsets = points - centroid
        lengths = np.linalg.norm(offsets, axis=1, keepdims=True)
        # Guard the degenerate case of a vertex sitting exactly on the centroid,
        # which would divide by zero and produce NaNs.
        np.maximum(lengths, 1e-3, out=lengths)

        return (points + offsets / lengths * pixels).reshape(-1, 1, 2)
