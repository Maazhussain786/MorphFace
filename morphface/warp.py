"""
The deformation engine. This is where the stretch actually happens.

Forward vs. inverse mapping
---------------------------
The naive way to warp an image is to loop over source pixels and *scatter* them
to new positions. That does not work: as the image stretches, neighbouring
source pixels land further apart and you get holes -- destination pixels nobody
wrote to.

Every real image warp therefore runs backwards. You loop over *destination*
pixels and, for each one, ask "which source pixel should I read?" Every
destination gets written exactly once, so there are no holes, and reading at a
fractional source position gives you free interpolation. This is called an
inverse map, and it is what `cv2.remap` consumes:

    destination[y, x] = source[ map_y[y, x], map_x[y, x] ]

So our job is to fill two float32 arrays, `map_x` and `map_y`, the same size as
the frame. Start them as the identity (map_x[y, x] = x, map_y[y, x] = y), which
means "no change", then subtract displacement wherever a grab is active.

The falloff function
--------------------
A grab must move pixels near your fingers a lot and pixels far away not at all,
blending smoothly in between -- otherwise you get a visible hard edge where the
warp stops. We use

    w(t) = (1 - t^2)^p        for t < 1,   0 otherwise

It has the three properties we need:

    w(0) = 1     pixels at the fingers follow them exactly
    w(1) = 0     pixels at the boundary do not move at all
    w'(1) = 0    it *arrives* at zero flat, so there is no crease at the edge

That last one is why we do not use a plain linear ramp (1 - t): a linear falloff
is continuous but its derivative jumps at the boundary, producing a faint but
very visible ring.

Why the influence region is an ellipse, not a circle
----------------------------------------------------
The obvious choice for t is "distance from the fingertips, divided by a radius"
-- a circular region. That works for small pulls and breaks badly for large ones.

The grab anchor sits |D| away from the fingertips. With a circular region of
radius R, as soon as |D| > R the anchor falls *outside its own influence circle*,
where the falloff is exactly zero. The result is not a stretch: you get a disc of
cheek teleported to your fingers with the corridor between anchor and fingers
completely untouched, and a hard seam around both.

Real stretched material occupies a corridor, so the influence region should too.
We use an ellipse aligned with the pull direction, measured from the fingertips:

    t^2 = (along / a)^2 + (perp / R)^2

where `along` and `perp` are the components of the offset parallel and
perpendicular to the pull, and

    a = R + |D| * elongation      going BACKWARD toward the anchor
    a = R                         going FORWARD past the fingertips

The backward reach grows with the pull, so the anchor is always comfortably
inside the region no matter how far you stretch. The forward reach stays small,
because material ahead of your fingers has no reason to be dragged along.

    circular region, |D| > R            elliptical region
      anchor                              anchor
        ·         ╭───╮                     ╭───────────────╮
        ╎         │ ● │  fingers            │  ●·····──────►│  fingers
        ╎         ╰───╯                     ╰───────────────╯
     w = 0 here!                          the whole corridor deforms
     nothing between them
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import WarpConfig


@dataclass(frozen=True)
class Pull:
    """One active deformation, expressed purely in image pixels.

    This is the narrow interface between the physics (grab.py) and the maths
    (this file). `warp.py` knows nothing about springs, faces or mice -- it just
    receives a list of Pulls and bends pixels accordingly.
    """

    tip: np.ndarray
    """(2,) float32. Where the 'fingers' are right now."""

    displacement: np.ndarray
    """(2,) float32. Vector from where the grab started to `tip`."""

    radius: float
    """Half-width of the influence region, in pixels, measured PERPENDICULAR to
    the pull. The reach along the pull is derived from this plus the pull
    length -- see the module docstring."""


class WarpField:
    """Builds and applies the inverse displacement map for a fixed frame size."""

    def __init__(self, width: int, height: int, config: WarpConfig) -> None:
        self._width = width
        self._height = height
        self._config = config

        # The identity map, built once. np.mgrid produces coordinate grids:
        # rows[y, x] == y and cols[y, x] == x.
        rows, cols = np.mgrid[0:height, 0:width]
        self._identity_x = cols.astype(np.float32)
        self._identity_y = rows.astype(np.float32)

        # Reused scratch buffers. Allocating two 960x540 float arrays every
        # frame would hand the garbage collector ~4 MB per frame for no reason.
        self._map_x = np.empty_like(self._identity_x)
        self._map_y = np.empty_like(self._identity_y)

    # -- public API --------------------------------------------------------

    def apply(
        self,
        image: np.ndarray,
        pulls: list[Pull],
        region_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return `image` deformed by `pulls`.

        With no active pulls this returns the original array untouched, which
        skips the remap entirely -- the common case when you are not dragging.

        `region_mask` is an optional (H, W) **uint8** alpha map in 0..255. When
        given, the deformation is composited so that only *material from inside
        the mask* is allowed to move; everything else keeps its original pixels.
        Note that the mask is warped too, so the deformed region can extend well
        beyond the mask's original boundary -- which is exactly what lets a face
        stretch outside its own silhouette. See face_mask.py for why that
        distinction matters.

        This module stays deliberately ignorant of what the mask represents. It
        is handed an alpha map; it does not know or care that a face produced it.
        """
        if not pulls:
            return image

        map_x, map_y, region = self._build_maps(pulls)
        if region is None:
            return image  # every pull was off-screen

        x0, y0, x1, y1 = region

        # cv2.remap requires contiguous arrays, and a NumPy slice is not one.
        # The copy is small -- it is the pull region, not the frame.
        sub_x = np.ascontiguousarray(map_x[y0:y1, x0:x1])
        sub_y = np.ascontiguousarray(map_y[y0:y1, x0:x1])

        # The map holds absolute source coordinates, so remapping a sub-window
        # of it still samples from the *whole* image. The output is just the
        # window. That is what makes this restriction free rather than lossy.
        warped = cv2.remap(
            image,
            sub_x,
            sub_y,
            interpolation=cv2.INTER_LINEAR,
            # Where a stretch reaches outside the frame, repeat the edge pixel.
            # The alternative, a black border, would show as ugly dark wedges.
            borderMode=cv2.BORDER_REPLICATE,
        )

        output = image.copy()
        if region_mask is None:
            output[y0:y1, x0:x1] = warped
            return output

        # Warp the mask through the identical map. Border value 0 here, not
        # replicate: beyond the frame there is definitionally no face, so alpha
        # must fall to zero rather than smearing the edge value outward.
        alpha = cv2.remap(
            region_mask,
            sub_x,
            sub_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        # cv2's arithmetic needs matching channel counts, and this is the
        # cheapest way to turn one grey channel into three.
        alpha = cv2.cvtColor(alpha, cv2.COLOR_GRAY2BGR)

        base = image[y0:y1, x0:x1]

        # Linear interpolation, base + (target - base) * alpha, evaluated in
        # 16-bit fixed point rather than floating point.
        #
        # The obvious version -- cast both images to float32, blend, cast back --
        # measured 7.0 ms on a full-frame stretch, because NumPy allocates a
        # 3 MB temporary for every intermediate. Staying in integers and letting
        # OpenCV's SIMD paths do the work measured 1.9 ms for a maximum error of
        # 2/255, which is invisible.
        #
        # CV_16S is required for the subtraction: warped - base is signed, and
        # in uint8 it would saturate at zero, silently turning every darkening
        # edge into a hard clip.
        delta = cv2.subtract(warped, base, dtype=cv2.CV_16S)
        delta = cv2.multiply(delta, alpha, dtype=cv2.CV_16S, scale=1.0 / 255.0)
        output[y0:y1, x0:x1] = cv2.add(base, delta, dtype=cv2.CV_8U)
        return output

    def forward_points(self, points: np.ndarray, pulls: list[Pull]) -> np.ndarray:
        """Move mask vertices so they land on the pixels they started on.

        Here is the subtlety. `_build_maps` produces an *inverse* map: it answers
        "given a destination, where did it come from?". For the wireframe mask we
        need the opposite -- "given this landmark, where did it end up?" -- so
        that the drawn mask stretches in lockstep with the pixels underneath it.
        If we skipped this, the mask would sit rigidly on the undeformed face
        while the image stretched out from under it.

        The inverse map is

            source(q) = q - sum_i w_i(|q - tip_i|) * d_i

        Setting source(q) = p and rearranging for the unknown q gives

            q = p + sum_i w_i(|q - tip_i|) * d_i

        which has q on both sides and no closed-form solution. But it is in the
        exact shape q = f(q), so we solve it by **fixed-point iteration**: guess
        q = p, feed it through f, feed the result through f again, and repeat.
        Each pass gets closer to the true answer. Four passes is visually exact;
        the iteration converges because w is bounded by 1 and shrinks as q moves
        away from the tip, which is also why `max_stretch_ratio` exists to stop
        us wandering into the regime where it does not.
        """
        if not pulls:
            return points

        base = np.asarray(points, dtype=np.float32)
        estimate = base.copy()

        for _ in range(self._config.inverse_iterations):
            offset = np.zeros_like(base)
            for pull in pulls:
                if pull.radius <= 1.0:
                    continue
                delta = estimate - pull.tip  # (N, 2)
                weight = self._weights(delta[:, 0], delta[:, 1], pull)  # (N,)
                # weight[:, None] reshapes (N,) -> (N, 1) so it broadcasts
                # across both the x and y columns of the displacement.
                offset += weight[:, None] * pull.displacement
            estimate = base + offset

        return estimate

    # -- internals ---------------------------------------------------------

    def _build_maps(
        self, pulls: list[Pull]
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int] | None]:
        """Fill the scratch maps with identity + the sum of all pull effects.

        Also returns the bounding box covering every pull's influence circle, so
        the caller can restrict remapping and compositing to the only pixels that
        can possibly have changed. Returns None for the box when nothing is
        on-screen.
        """
        np.copyto(self._map_x, self._identity_x)
        np.copyto(self._map_y, self._identity_y)

        touched: list[tuple[int, int, int, int]] = []

        for pull in pulls:
            radius = float(pull.radius)
            if radius <= 1.0:
                continue

            centre_x = float(pull.tip[0])
            centre_y = float(pull.tip[1])

            # Only touch the box that bounds the influence ellipse. For a modest
            # grab this is a few percent of the frame instead of all of it --
            # the single biggest speed win in the file.
            half_x, half_y = self._bounds(pull)
            x0 = max(0, int(np.floor(centre_x - half_x)))
            x1 = min(self._width, int(np.ceil(centre_x + half_x)) + 1)
            y0 = max(0, int(np.floor(centre_y - half_y)))
            y1 = min(self._height, int(np.ceil(centre_y + half_y)) + 1)
            if x0 >= x1 or y0 >= y1:
                continue  # region is entirely off-screen

            touched.append((x0, y0, x1, y1))

            local_x = self._identity_x[y0:y1, x0:x1] - centre_x
            local_y = self._identity_y[y0:y1, x0:x1] - centre_y
            weight = self._weights(local_x, local_y, pull)

            # Minus, because this is an inverse map. To make content from the
            # grab origin *appear* at the tip, the destination near the tip must
            # sample from the origin -- that is, from `tip - displacement`.
            #
            # Overlapping pulls simply add. That is not physically rigorous
            # (real elastic materials do not superpose like this), but it is
            # cheap, stable, and behaves the way people expect.
            self._map_x[y0:y1, x0:x1] -= weight * float(pull.displacement[0])
            self._map_y[y0:y1, x0:x1] -= weight * float(pull.displacement[1])

        if not touched:
            return self._map_x, self._map_y, None

        boxes = np.array(touched, dtype=np.int32)
        union = (
            int(boxes[:, 0].min()),
            int(boxes[:, 1].min()),
            int(boxes[:, 2].max()),
            int(boxes[:, 3].max()),
        )
        return self._map_x, self._map_y, union

    def _weights(self, dx: np.ndarray, dy: np.ndarray, pull: Pull) -> np.ndarray:
        """Falloff weight for offsets (dx, dy) measured from the pull tip.

        Shape-agnostic: `dx` and `dy` may be 2-D coordinate grids (the pixel
        warp) or 1-D arrays of points (the mesh solver). Both callers share this
        one function, which is what guarantees the wireframe and the pixels
        cannot drift apart -- if they used separate falloff code, any change to
        one would silently desynchronise them.
        """
        radius = float(pull.radius)
        length = float(np.hypot(pull.displacement[0], pull.displacement[1]))

        if length < 1e-3:
            # No pull direction to align to yet, so the region is just a circle.
            # Avoids dividing by zero when building the unit vector below.
            return self._falloff_from_t2((dx * dx + dy * dy) / (radius * radius))

        # Unit vector along the pull, and the perpendicular to it.
        # np.float32 rather than plain Python floats throughout: NumPy's
        # promotion rules turn `np.where(mask, 1.0, 2.0)` into a float64 array,
        # and float64 would then propagate through every remaining operation --
        # silently doubling the memory traffic of the hottest loop in the frame.
        ux = np.float32(pull.displacement[0] / length)
        uy = np.float32(pull.displacement[1] / length)

        along = dx * ux + dy * uy
        perp = dx * -uy + dy * ux

        # Reach backward (toward the anchor) grows with the pull so the anchor
        # is always inside the region. Reach forward stays at `radius`, because
        # material beyond your fingers has no reason to be dragged along.
        #
        # `along` is negative on the anchor side, since u points anchor -> tip.
        backward = np.float32(radius + length * self._config.elongation)
        axis = np.where(along < 0.0, backward, np.float32(radius))

        t2 = (along / axis) ** 2 + (perp / np.float32(radius)) ** 2
        return self._falloff_from_t2(t2)

    def _bounds(self, pull: Pull) -> tuple[float, float]:
        """Half-extents of an axis-aligned box containing the influence region.

        The exact bound for an ellipse with semi-axes a (along u) and b
        (perpendicular) rotated to u = (ux, uy). Parametrising the boundary as

            x(t) = a·ux·cos t - b·uy·sin t

        and using the standard result that |A cos t + B sin t| peaks at
        sqrt(A² + B²) gives the half-extents directly.

        The obvious alternative -- bounding the rotated *rectangle* that
        contains the ellipse, i.e. a·|ux| + b·|uy| -- is also correct but
        noticeably looser: for a long diagonal pull it covers about 30% more
        pixels, all of which would be remapped and blended for nothing.

        We use the backward reach for both directions, which over-covers the
        smaller forward half. That asymmetry is not worth special-casing.
        """
        radius = float(pull.radius)
        length = float(np.hypot(pull.displacement[0], pull.displacement[1]))
        if length < 1e-3:
            return radius, radius

        ux = abs(float(pull.displacement[0])) / length
        uy = abs(float(pull.displacement[1])) / length
        along = radius + length * self._config.elongation

        return (
            float(np.hypot(along * ux, radius * uy)),
            float(np.hypot(along * uy, radius * ux)),
        )

    def _falloff(self, normalised_distance: np.ndarray) -> np.ndarray:
        """w(t) = (1 - t^2)^p for a plain normalised distance."""
        return self._falloff_from_t2(normalised_distance * normalised_distance)

    def _falloff_from_t2(self, t2: np.ndarray) -> np.ndarray:
        """w = (1 - t^2)^p, clamped to zero outside the region.

        Takes t *squared* because every caller already has it that way -- the
        ellipse test is a sum of squares and the circle test is a squared
        distance. Skipping the square root and its immediate re-squaring saves
        a pass over the whole grid.
        """
        weight = 1.0 - np.asarray(t2, dtype=np.float32)
        # Clamp *before* the power. Without this, a negative base raised to an
        # even power would come back positive and pixels outside the region
        # would move -- a genuinely baffling bug to track down visually.
        np.maximum(weight, 0.0, out=weight)

        power = self._config.falloff_power
        if power == 2.0:
            weight *= weight  # multiplication is meaningfully faster than **
        else:
            weight **= power
        return weight
