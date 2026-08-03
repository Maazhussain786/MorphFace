"""
Headless correctness checks for the parts of Morphface that are pure maths.

No webcam, no window, no model needed -- these exercise face_frame.py, warp.py
and grab.py directly. Run with:

    .venv\\Scripts\\python tests\\test_core.py

Every check is written as an assertion with a message, so a failure tells you
what broke rather than just where.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from morphface.config import SpringConfig, WarpConfig  # noqa: E402
from morphface.face_frame import FaceFrame  # noqa: E402
from morphface.grab import GrabManager  # noqa: E402
from morphface.warp import Pull, WarpField  # noqa: E402

PASSED: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if not condition:
        raise AssertionError(f"{name} FAILED. {detail}")
    # Some checks run inside loops; record each name once so the summary stays
    # a readable list of properties verified rather than a wall of repeats.
    if name not in PASSED:
        PASSED.append(name)


def make_face_points(centre=(480.0, 270.0), eye_span=120.0, tilt=0.0) -> np.ndarray:
    """Synthesise a landmark array with known eye-corner geometry."""
    points = np.zeros((468, 2), dtype=np.float32)
    half = eye_span / 2.0
    offset = np.array([np.cos(tilt), np.sin(tilt)], dtype=np.float32) * half
    centre_arr = np.array(centre, dtype=np.float32)
    points[33] = centre_arr - offset
    points[263] = centre_arr + offset
    points[1] = centre_arr
    return points


# ---------------------------------------------------------------------------
# face_frame.py
# ---------------------------------------------------------------------------

def test_face_frame_basic() -> None:
    points = make_face_points(centre=(480.0, 270.0), eye_span=120.0)
    frame = FaceFrame.from_landmarks(points)

    check(
        "face_frame: origin is the eye midpoint",
        np.allclose(frame.origin, [480.0, 270.0], atol=1e-3),
        f"got {frame.origin}",
    )
    check(
        "face_frame: scale is the eye span",
        abs(frame.scale - 120.0) < 1e-3,
        f"got {frame.scale}",
    )
    check(
        "face_frame: untilted face has zero angle",
        abs(frame.angle) < 1e-6,
        f"got {frame.angle}",
    )


def test_face_frame_roundtrip() -> None:
    """to_local and to_image must be exact inverses, for any pose."""
    for tilt in (0.0, 0.3, -0.7, 1.2):
        points = make_face_points(centre=(300.0, 200.0), eye_span=95.0, tilt=tilt)
        frame = FaceFrame.from_landmarks(points)

        original = np.array(
            [[300.0, 200.0], [412.5, 173.0], [0.0, 0.0], [959.0, 539.0]],
            dtype=np.float32,
        )
        recovered = frame.to_image(frame.to_local(original))

        check(
            f"face_frame: roundtrip is identity (tilt={tilt})",
            np.allclose(original, recovered, atol=1e-2),
            f"max error {np.abs(original - recovered).max()}",
        )


def test_face_frame_is_pose_invariant() -> None:
    """The same face-local point must track the face as it moves and rotates.

    This is the property the whole anchoring design rests on: a grab stored in
    local units stays on the same part of the face.
    """
    local_point = np.array([0.4, -0.25], dtype=np.float32)

    frame_a = FaceFrame.from_landmarks(make_face_points((480.0, 270.0), 120.0, 0.0))
    frame_b = FaceFrame.from_landmarks(make_face_points((300.0, 400.0), 120.0, 0.0))

    image_a = frame_a.to_image(local_point)
    image_b = frame_b.to_image(local_point)

    # Face moved by (-180, +130); the anchored point must move by the same.
    expected = image_a + np.array([-180.0, 130.0], dtype=np.float32)
    check(
        "face_frame: anchored point translates with the face",
        np.allclose(image_b, expected, atol=1e-2),
        f"expected {expected}, got {image_b}",
    )

    # Scale doubles -> offset from origin doubles.
    frame_c = FaceFrame.from_landmarks(make_face_points((480.0, 270.0), 240.0, 0.0))
    offset_a = frame_a.to_image(local_point) - frame_a.origin
    offset_c = frame_c.to_image(local_point) - frame_c.origin
    check(
        "face_frame: anchored point scales with the face",
        np.allclose(offset_c, offset_a * 2.0, atol=1e-2),
        f"{offset_c} vs {offset_a * 2.0}",
    )


# ---------------------------------------------------------------------------
# warp.py
# ---------------------------------------------------------------------------

def test_falloff_shape() -> None:
    field = WarpField(64, 64, WarpConfig())
    weights = field._falloff(np.array([0.0, 0.5, 1.0, 1.5, 3.0], dtype=np.float32))

    check("warp: falloff is 1 at the centre", abs(weights[0] - 1.0) < 1e-6, f"{weights[0]}")
    check("warp: falloff is 0 at the radius", abs(weights[2]) < 1e-6, f"{weights[2]}")
    check(
        "warp: falloff is 0 outside the radius (no negative-base leak)",
        weights[3] == 0.0 and weights[4] == 0.0,
        f"{weights[3:]}",
    )
    check(
        "warp: falloff decreases monotonically",
        weights[0] > weights[1] > weights[2],
        f"{weights[:3]}",
    )


def test_identity_warp_is_noop() -> None:
    field = WarpField(80, 60, WarpConfig())
    image = np.random.randint(0, 255, (60, 80, 3), dtype=np.uint8)

    check(
        "warp: no pulls returns the original array untouched",
        field.apply(image, []) is image,
        "expected the identical object back (fast path)",
    )


def test_map_is_identity_outside_radius() -> None:
    """Pixels beyond the influence circle must not move at all."""
    field = WarpField(200, 200, WarpConfig())
    pull = Pull(
        tip=np.array([100.0, 100.0], dtype=np.float32),
        displacement=np.array([30.0, 0.0], dtype=np.float32),
        radius=25.0,
    )
    map_x, map_y, region = field._build_maps([pull])

    # The region is an ellipse elongated along the pull, so the box is wider
    # than it is tall. Pull is +x with length 30, radius 25, elongation 1.0:
    #   backward reach = radius + length = 55   -> x spans 100 +/- 55
    #   perpendicular  = radius         = 25   -> y spans 100 +/- 25
    check(
        "warp: touched region is elongated along the pull direction",
        region is not None and region == (45, 75, 156, 126),
        f"got {region}",
    )

    check(
        "warp: far pixels keep identity mapping",
        abs(map_x[10, 10] - 10.0) < 1e-5 and abs(map_y[10, 10] - 10.0) < 1e-5,
        f"got ({map_x[10, 10]}, {map_y[10, 10]})",
    )
    # At the tip, weight is 1, so the map subtracts the full displacement.
    check(
        "warp: the tip samples from the grab origin",
        abs(map_x[100, 100] - 70.0) < 1e-4,
        f"expected 70.0, got {map_x[100, 100]}",
    )


def test_forward_points_lands_on_the_tip() -> None:
    """The grabbed point must end up exactly under the cursor.

    This is the fixed-point iteration in forward_points doing its job: feed it
    the grab ORIGIN, and it must return the TIP.
    """
    field = WarpField(400, 400, WarpConfig())
    origin = np.array([200.0, 200.0], dtype=np.float32)
    displacement = np.array([40.0, -25.0], dtype=np.float32)
    tip = origin + displacement

    pull = Pull(tip=tip, displacement=displacement, radius=70.0)
    moved = field.forward_points(origin.reshape(1, 2), [pull])[0]

    check(
        "warp: forward_points maps the grab origin onto the tip",
        np.allclose(moved, tip, atol=0.5),
        f"expected {tip}, got {moved}",
    )


def test_extreme_stretch_deforms_the_whole_corridor() -> None:
    """A long pull must deform everything between anchor and fingers.

    This is the regression test for the circular-region bug. With a circle of
    radius R centred on the fingertips, any pull longer than R puts the anchor
    OUTSIDE its own influence region, where the weight is exactly zero. The
    corridor between them stayed untouched and you got a teleported disc
    instead of a stretch.
    """
    field = WarpField(400, 400, WarpConfig())

    anchor = np.array([100.0, 200.0], dtype=np.float32)
    displacement = np.array([220.0, 0.0], dtype=np.float32)  # far longer than radius
    tip = anchor + displacement
    radius = 40.0

    check(
        "stretch: the test pull really is longer than the radius",
        float(np.linalg.norm(displacement)) > 4 * radius,
        "test setup no longer exercises the bug",
    )

    pull = Pull(tip=tip, displacement=displacement, radius=radius)
    map_x, _map_y, _region = field._build_maps([pull])

    # Sample along the corridor at the anchor, a quarter, halfway, three
    # quarters, and the tip. Every one must be displaced.
    row = 200
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        column = int(anchor[0] + fraction * displacement[0])
        shift = column - float(map_x[row, column])
        check(
            "stretch: every point along the corridor is displaced",
            shift > 1.0,
            f"at {int(fraction * 100)}% along the pull the shift was {shift:.2f} px",
        )

    # And the displacement must be monotonic -- strongest at the fingers,
    # weakest at the anchor. That gradient IS the stretch; a constant shift
    # would just be translating a blob.
    shifts = [
        (int(anchor[0] + f * displacement[0]))
        - float(map_x[row, int(anchor[0] + f * displacement[0])])
        for f in (0.0, 0.25, 0.5, 0.75, 1.0)
    ]
    check(
        "stretch: displacement increases from anchor toward the fingers",
        # strict=False is the intent here: pairing a list with its own tail is
        # meant to come up one short, which is what makes these consecutive pairs.
        all(a < b for a, b in zip(shifts, shifts[1:], strict=False)),
        f"shifts along the corridor were {[round(s, 1) for s in shifts]}",
    )


def test_extreme_stretch_keeps_the_mesh_attached() -> None:
    """At full stretch the wireframe must still land on the fingertips.

    Convergence of the fixed-point solver slows as the pull grows, so this is
    what justifies inverse_iterations being as high as it is.
    """
    field = WarpField(600, 600, WarpConfig())

    anchor = np.array([150.0, 300.0], dtype=np.float32)
    displacement = np.array([300.0, -120.0], dtype=np.float32)
    tip = anchor + displacement

    pull = Pull(tip=tip, displacement=displacement, radius=45.0)
    moved = field.forward_points(anchor.reshape(1, 2), [pull])[0]

    check(
        "stretch: mesh vertex still lands on the fingertips at full stretch",
        np.allclose(moved, tip, atol=1.0),
        f"expected {tip}, got {moved} ({np.linalg.norm(moved - tip):.1f} px off)",
    )


def test_forward_points_leaves_distant_points() -> None:
    field = WarpField(400, 400, WarpConfig())
    pull = Pull(
        tip=np.array([200.0, 200.0], dtype=np.float32),
        displacement=np.array([40.0, 0.0], dtype=np.float32),
        radius=50.0,
    )
    far = np.array([[10.0, 10.0], [390.0, 380.0]], dtype=np.float32)
    moved = field.forward_points(far, [pull])

    check(
        "warp: forward_points leaves far points where they are",
        np.allclose(moved, far, atol=1e-4),
        f"moved by {np.abs(moved - far).max()}",
    )


def test_warp_actually_changes_pixels() -> None:
    field = WarpField(200, 200, WarpConfig())
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    image[90:110, 90:110] = 255  # a white square at the centre

    pull = Pull(
        tip=np.array([120.0, 100.0], dtype=np.float32),
        displacement=np.array([30.0, 0.0], dtype=np.float32),
        radius=60.0,
    )
    warped = field.apply(image, [pull])

    check(
        "warp: applying a pull changes the image",
        not np.array_equal(warped, image),
        "image was identical after warping",
    )
    check(
        "warp: output keeps shape and dtype",
        warped.shape == image.shape and warped.dtype == image.dtype,
        f"{warped.shape} {warped.dtype}",
    )


def test_face_mask_composite_protects_background() -> None:
    """The whole point of the mask: stretch the face, leave the background.

    Set up a frame split into a bright "face" region and a dark "background",
    then pull hard near the boundary. Without a mask the background smears;
    with one it must be pixel-identical to the original.
    """
    field = WarpField(200, 200, WarpConfig())

    image = np.zeros((200, 200, 3), dtype=np.uint8)
    image[:, :100] = 200  # left half = "face"
    image[:, 100:] = 40   # right half = "background"

    # Mask covering only the left half, matching the bright region.
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[:, :100] = 255

    # Pull rightwards, from the face into the background.
    pull = Pull(
        tip=np.array([120.0, 100.0], dtype=np.float32),
        displacement=np.array([40.0, 0.0], dtype=np.float32),
        radius=60.0,
    )

    unmasked = field.apply(image, [pull])
    masked = field.apply(image, [pull], mask)

    # Far background, well outside the pull, is untouched either way.
    far_column = 195
    check(
        "mask: far background survives without a mask too",
        np.array_equal(unmasked[:, far_column], image[:, far_column]),
        "control case failed",
    )

    # The real check: background *inside* the pull radius. Unmasked, the warp
    # drags face material over it. Masked, only the stretched face should
    # appear -- and the untouched background must stay exactly 40.
    #
    # Sample a row far from the pull centre vertically, so it is inside the
    # bounding box but outside the falloff's reach.
    row = 8
    check(
        "mask: background inside the ROI but outside the falloff is preserved",
        np.all(masked[row, 150:190] == 40),
        f"background was modified: {np.unique(masked[row, 150:190])}",
    )

    # And the face must still be ABLE to reach past its original boundary --
    # this is what naive clamping would have broken.
    stretched_region = masked[95:105, 100:140]
    check(
        "mask: face material still extends beyond its original silhouette",
        stretched_region.max() > 100,
        f"face did not reach into the background half (max {stretched_region.max()})",
    )


def test_face_mask_builder_shape() -> None:
    from morphface.config import MaskConfig
    from morphface.face_mask import FaceMaskBuilder

    builder = FaceMaskBuilder(320, 240, MaskConfig())

    # A ring of points standing in for the face oval.
    points = np.zeros((468, 2), dtype=np.float32)
    angles = np.linspace(0, 2 * np.pi, 468, endpoint=False)
    points[:, 0] = 160 + 50 * np.cos(angles)
    points[:, 1] = 120 + 60 * np.sin(angles)

    mask = builder.build(points, face_scale=100.0)

    check("mask: builder returns the frame shape", mask.shape == (240, 320), f"{mask.shape}")
    check("mask: builder returns uint8", mask.dtype == np.uint8, f"{mask.dtype}")
    check("mask: centre of the face is opaque", mask[120, 160] > 242, f"{mask[120, 160]}")
    check("mask: far corner is transparent", mask[2, 2] < 13, f"{mask[2, 2]}")


# ---------------------------------------------------------------------------
# pinch.py -- the gesture state machine
# ---------------------------------------------------------------------------

def make_hand(gap_ratio: float, centre=(400.0, 300.0)):
    """Synthesise a HandResult with a chosen normalised pinch gap.

    hand_size is wrist(0) -> middle knuckle(9). We place those 100 px apart, so
    a gap_ratio of 0.5 means the thumb and index tips are 50 px apart.
    """
    from morphface.hand_tracker import HandResult

    points = np.zeros((21, 2), dtype=np.float32)
    points[0] = [centre[0], centre[1] + 100.0]  # wrist
    points[9] = [centre[0], centre[1]]          # middle knuckle -> size 100
    half = gap_ratio * 100.0 / 2.0
    points[4] = [centre[0] - half, centre[1]]   # thumb tip
    points[8] = [centre[0] + half, centre[1]]   # index tip
    return HandResult(points=points)


class _ScriptedHandTracker:
    """Replays a fixed list of HandResults, so gesture logic is testable
    without a camera, a model, or a hand."""

    def __init__(self, frames):
        self._frames = list(frames)
        self._index = 0

    def process(self, _frame):
        if self._index >= len(self._frames):
            return None
        result = self._frames[self._index]
        self._index += 1
        return result

    def close(self):
        pass


def _run_pinch(frames) -> list:
    from morphface.config import HandConfig
    from morphface.pinch import HandPointer

    pointer = HandPointer(HandConfig(), tracker=_ScriptedHandTracker(frames))
    actions = []
    for _ in frames:
        actions.extend(event.action for event in pointer.poll(None))
    return actions


def test_pinch_press_and_release() -> None:
    from morphface.pointer import PointerAction

    actions = _run_pinch([
        make_hand(0.9),   # open
        make_hand(0.3),   # closed -> PRESS
        make_hand(0.3),   # held   -> MOVE
        make_hand(0.9),   # open   -> RELEASE
    ])

    check(
        "pinch: emits PRESS, MOVE, RELEASE in order",
        actions == [PointerAction.PRESS, PointerAction.MOVE, PointerAction.RELEASE],
        f"got {[a.name for a in actions]}",
    )


def test_pinch_hysteresis_prevents_chatter() -> None:
    """Hold the gap in the dead band and jitter it. Nothing should re-trigger.

    With a single threshold this is exactly the input that produces a burst of
    PRESS/RELEASE pairs -- the bug the Schmitt trigger exists to prevent.
    """
    from morphface.config import HandConfig
    from morphface.pointer import PointerAction

    config = HandConfig()
    middle = (config.pinch_close + config.pinch_open) / 2.0

    frames = [make_hand(0.9), make_hand(0.2)]  # open, then firmly pinch
    # Now wobble around the midpoint of the dead band.
    for i in range(20):
        frames.append(make_hand(middle + (0.02 if i % 2 else -0.02)))

    actions = _run_pinch(frames)
    presses = actions.count(PointerAction.PRESS)
    releases = actions.count(PointerAction.RELEASE)

    check(
        "pinch: hysteresis prevents chatter in the dead band",
        presses == 1 and releases == 0,
        f"got {presses} presses and {releases} releases (expected 1 and 0)",
    )


def test_pinch_survives_brief_tracking_loss() -> None:
    from morphface.config import HandConfig
    from morphface.pointer import PointerAction

    config = HandConfig()
    frames = [make_hand(0.9), make_hand(0.2)]
    frames.extend([None] * (config.grace_frames - 1))  # short dropout

    actions = _run_pinch(frames)
    check(
        "pinch: a short tracking dropout does not release the grab",
        PointerAction.RELEASE not in actions,
        f"got {[a.name for a in actions]}",
    )


def test_pinch_releases_after_grace_expires() -> None:
    from morphface.config import HandConfig
    from morphface.pointer import PointerAction

    config = HandConfig()
    frames = [make_hand(0.9), make_hand(0.2)]
    frames.extend([None] * (config.grace_frames + 3))  # long dropout

    actions = _run_pinch(frames)
    check(
        "pinch: a long tracking dropout does release the grab",
        PointerAction.RELEASE in actions,
        f"got {[a.name for a in actions]}",
    )


def test_pinch_is_scale_invariant() -> None:
    """The same gesture at two apparent hand sizes must read identically."""
    small = make_hand(0.3)
    big = make_hand(0.3)
    big.points[:] *= 2.5  # hand twice as close to the camera

    check(
        "pinch: normalised gap is independent of hand size",
        abs(small.normalised_pinch - big.normalised_pinch) < 1e-4,
        f"{small.normalised_pinch} vs {big.normalised_pinch}",
    )


# ---------------------------------------------------------------------------
# grab.py
# ---------------------------------------------------------------------------

def test_grab_follows_the_face() -> None:
    """A grab made on one frame must stay on the same spot after the head moves."""
    manager = GrabManager(SpringConfig(), WarpConfig())

    frame_a = FaceFrame.from_landmarks(make_face_points((480.0, 270.0), 120.0, 0.0))
    grab_point = np.array([520.0, 300.0], dtype=np.float32)
    check("grab: begin succeeds with a face", manager.begin(grab_point, frame_a))

    # Held with no drag -> displacement zero -> the tip sits on the anchor.
    pulls_a = manager.pulls(frame_a)
    check("grab: one pull produced", len(pulls_a) == 1, f"got {len(pulls_a)}")
    check(
        "grab: anchor starts under the cursor",
        np.allclose(pulls_a[0].tip, grab_point, atol=1e-2),
        f"{pulls_a[0].tip}",
    )

    # Head moves 100 px right, 50 px down. The anchor must move with it.
    frame_b = FaceFrame.from_landmarks(make_face_points((580.0, 320.0), 120.0, 0.0))
    pulls_b = manager.pulls(frame_b)
    check(
        "grab: anchor tracks the moving face",
        np.allclose(pulls_b[0].tip, grab_point + [100.0, 50.0], atol=1e-2),
        f"expected {grab_point + [100.0, 50.0]}, got {pulls_b[0].tip}",
    )


def test_grab_needs_a_face() -> None:
    manager = GrabManager(SpringConfig(), WarpConfig())
    started = manager.begin(np.array([10.0, 10.0], dtype=np.float32), None)
    check("grab: cannot begin without a face", started is False)
    check("grab: no pulls without a face", manager.pulls(None) == [])


def test_stretch_is_clamped() -> None:
    warp_config = WarpConfig()
    manager = GrabManager(SpringConfig(), warp_config)
    face = FaceFrame.from_landmarks(make_face_points((480.0, 270.0), 120.0, 0.0))

    manager.begin(np.array([480.0, 270.0], dtype=np.float32), face)
    # Drag far beyond the limit.
    manager.drag(np.array([9000.0, 270.0], dtype=np.float32), face)

    limit = warp_config.max_stretch_ratio * face.scale
    length = float(np.linalg.norm(manager.pulls(face)[0].displacement))
    check(
        "grab: stretch is clamped to max_stretch_ratio",
        length <= limit + 1e-3,
        f"length {length} exceeded limit {limit}",
    )


def test_spring_returns_and_sleeps() -> None:
    """After release, the spring must settle and the grab must be removed."""
    manager = GrabManager(SpringConfig(), WarpConfig())
    face = FaceFrame.from_landmarks(make_face_points((480.0, 270.0), 120.0, 0.0))

    manager.begin(np.array([480.0, 270.0], dtype=np.float32), face)
    manager.drag(np.array([560.0, 270.0], dtype=np.float32), face)
    manager.release()

    start = float(np.linalg.norm(manager.pulls(face)[0].displacement))
    check("spring: starts displaced", start > 50.0, f"got {start}")

    # Simulate 3 seconds at 60 FPS.
    for _ in range(180):
        manager.update(1.0 / 60.0, face)
        if manager.count == 0:
            break

    check(
        "spring: settles and the grab is removed",
        manager.count == 0,
        f"{manager.count} grabs still alive after 3 simulated seconds",
    )


def test_spring_is_stable_under_a_long_stall() -> None:
    """A huge dt must not make the integrator explode -- this is the clamp."""
    manager = GrabManager(SpringConfig(), WarpConfig())
    face = FaceFrame.from_landmarks(make_face_points((480.0, 270.0), 120.0, 0.0))

    manager.begin(np.array([480.0, 270.0], dtype=np.float32), face)
    manager.drag(np.array([600.0, 270.0], dtype=np.float32), face)
    manager.release()

    for _ in range(60):
        manager.update(5.0, face)  # 5-second frames
        for pull in manager.pulls(face):
            magnitude = float(np.linalg.norm(pull.displacement))
            check(
                "spring: stays bounded under an extreme timestep",
                np.isfinite(magnitude) and magnitude < 1e4,
                f"displacement blew up to {magnitude}",
            )


def test_spring_overshoots() -> None:
    """Confirm we are underdamped -- the overshoot IS the cartoon boing."""
    manager = GrabManager(SpringConfig(), WarpConfig())
    face = FaceFrame.from_landmarks(make_face_points((480.0, 270.0), 120.0, 0.0))

    manager.begin(np.array([480.0, 270.0], dtype=np.float32), face)
    manager.drag(np.array([560.0, 270.0], dtype=np.float32), face)
    manager.release()

    crossed_zero = False
    for _ in range(240):
        manager.update(1.0 / 120.0, face)
        pulls = manager.pulls(face)
        if not pulls:
            break
        # Started positive; going negative means it overshot past home.
        if pulls[0].displacement[0] < -1.0:
            crossed_zero = True
            break

    check(
        "spring: overshoots past rest (underdamped)",
        crossed_zero,
        "never crossed zero -- damping may be too high to look springy",
    )


# ---------------------------------------------------------------------------

def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()

    for name in PASSED:
        print(f"  ok  {name}")
    print(f"\n{len(PASSED)} checks passed across {len(tests)} tests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
