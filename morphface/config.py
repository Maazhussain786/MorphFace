"""
Every tunable number in Morphface lives in this file.

Why one file for all settings?
------------------------------
If constants are scattered across modules you end up hunting through code to
change a feel-level value like "how big is the grab radius". Collecting them
here means:

  * you can read the whole behaviour of the app as data, not code
  * you can tweak the effect without understanding the algorithms yet
  * the algorithm modules stay pure -- they receive a config, they don't own one

Each dataclass is `frozen=True`, which makes instances immutable. That is a
deliberate safety net: a bug that accidentally writes `cfg.radius = 5` mid-frame
raises immediately instead of silently changing behaviour halfway through a run.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CameraConfig:
    """How we open and read the webcam."""

    index: int = 0
    """Which camera device. 0 is the default/built-in camera."""

    width: int = 960
    height: int = 540
    """Requested capture resolution.

    This is a *request*, not a guarantee -- the driver picks the closest mode it
    supports. 960x540 is a good default: big enough to look sharp, small enough
    that the per-pixel warp stays comfortably real-time on a CPU.
    """

    mirror: bool = True
    """Flip the image horizontally so it behaves like a mirror.

    Without this, moving your hand right makes the on-screen you move left,
    which feels broken. Every video-chat app does this.
    """

    manual_exposure: int | None = -5
    """Fixed exposure time, or None to let the camera decide.

    This is the single biggest performance setting in the whole project, and it
    has nothing to do with our code.

    A webcam's frame rate is capped by how long it holds the shutter open. In
    dim light, auto-exposure lengthens that time to brighten the picture -- and
    silently destroys your frame rate. Measured on a USB2.0 UVC webcam indoors:

        auto           10.4 FPS   (96 ms per frame!)
        -4  (1/16 s)   15.6 FPS
        -5  (1/32 s)   31.2 FPS   <- default, 3x faster than auto
        -6  (1/64 s)   31.1 FPS   but visibly dark

    The value is a base-2 log of shutter seconds, a DirectShow convention:
    -5 means 2^-5 = 1/32 s. The scale is not standardised across drivers, so
    treat these as a starting point rather than absolutes.

    The trade-off is brightness. -5 is roughly 45% dimmer than auto but tracks
    perfectly well. If your room is dark and the image is too murky, either
    raise this toward -4/-3 or add light -- more light is always the better fix,
    because it lets you keep the short exposure AND get a bright image.

    Set to None (or pass --auto-exposure) to restore the driver's automatic
    behaviour.
    """


@dataclass(frozen=True)
class TrackerConfig:
    """Settings for the MediaPipe face landmark model."""

    max_faces: int = 1
    """Number of faces to track. Cost scales roughly linearly."""

    min_detection_confidence: float = 0.5
    """Score (0-1) the detector must reach before it declares 'that's a face'.

    Higher = fewer false positives, but the face is harder to acquire in poor
    light.
    """

    min_tracking_confidence: float = 0.5
    """Score below which MediaPipe gives up on tracking and re-runs detection.

    Detection is the expensive step, so a low value here keeps the cheap
    frame-to-frame tracking path alive longer.
    """

    refine_landmarks: bool = False
    """If True, run an extra model that adds 10 iris points (468 -> 478).

    We don't need irises for a stretch effect, and skipping the extra model
    saves a few milliseconds per frame.
    """

    smoothing: float = 0.45
    """Exponential-moving-average factor applied to landmark positions, 0-1.

    0.0 = raw model output (responsive but visibly jittery)
    0.9 = very smooth but laggy, the mask 'swims' behind your face

    See docs/03-mediapipe-face-mesh.md for the maths.
    """


@dataclass(frozen=True)
class WarpConfig:
    """Shape of the deformation applied to the pixels."""

    base_radius_ratio: float = 0.55
    """Grab radius, measured in *face widths* rather than pixels.

    The unit here is the distance between the two outer eye corners. Using a
    face-relative unit means the effect looks identical whether you are close
    to the camera or far from it. 0.55 is roughly 'a cheek'.
    """

    radius_growth: float = 0.15
    """How much the strand *widens* as you pull further.

    radius = base_radius + radius_growth * pull_distance

    This controls thickness only. The strand's *length* is handled by
    `elongation` below -- before that existed, this value had to do both jobs
    and did neither well.

    Keep it small. Real stretched material barely thickens as it extends; a
    large value here gives you a growing blob rather than a strand.
    """

    elongation: float = 1.0
    """How far the influence region reaches back toward the grab anchor.

    backward_reach = radius + elongation * pull_distance

    This is what makes long stretches work at all. The influence region is an
    ellipse aligned with the pull (see warp.py); at 1.0 its backward reach
    always covers the full distance to the anchor, so the entire corridor
    between anchor and fingers deforms no matter how far you pull.

    Set it to 0.0 to get the old circular region back, and watch a long pull
    break into a teleported blob with an untouched gap behind it -- the exact
    bug this parameter exists to fix.
    """

    max_stretch_ratio: float = 8.0
    """Hard cap on pull length, in face widths.

    This is a safety rail, not a quality limit. 8 face-widths is already well
    off-screen, so in practice you will never reach it by hand.

    It exists to stop a tracking glitch -- a landmark briefly jumping across the
    frame -- from producing an enormous influence region, which would balloon
    the warp's bounding box to the whole frame and stall the loop.
    """

    falloff_power: float = 2.0
    """Exponent p in the falloff w(t) = (1 - t^2)^p.

    p = 1  -> soft, wide, gooey
    p = 2  -> balanced (default)
    p = 4  -> tight, snappy, more of a localised spike

    See docs/04-warping-math.md.
    """

    inverse_iterations: int = 20
    """Fixed-point iterations used to move mask vertices with the pixels.

    The pixel warp is defined as an *inverse* map (destination -> source).
    Moving a point forwards through that map has no closed-form solution, so we
    solve it iteratively.

    How many passes you need depends on how hard you are pulling. The iteration
    creeps along the strand rather than jumping to the answer, so a long stretch
    needs more passes than a short one -- for a pull five times the strand width
    the grabbed vertex is still only ~78% of the way home after 6 passes, which
    shows up as the wireframe visibly trailing the pixels.

    20 covers the full stretch range with margin. The cost is trivial: this runs
    on 468 mesh vertices, not 500,000 pixels. Drop it to 1 and you can watch an
    unconverged fixed-point iteration in real time.
    """


@dataclass(frozen=True)
class HandConfig:
    """Hand tracking and the pinch gesture."""

    max_hands: int = 1
    """More hands means more simultaneous grabs, but the model cost scales."""

    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    min_presence_confidence: float = 0.5

    smoothing: float = 0.25
    """EMA factor, same technique as TrackerConfig.smoothing.

    Deliberately much lower than the face's 0.45. A jittery mask is ugly but
    harmless; a laggy grab feels broken, because you are actively steering it
    and your eye compares the on-screen grab against where you feel your hand
    to be.
    """

    pinch_close: float = 0.45
    """Pinch closes when thumb-index distance drops below this, measured in
    hand-sizes (wrist to middle knuckle), not pixels.

    Using a scale-invariant unit is what lets one threshold work whether your
    hand is near the camera or far from it -- the same reasoning as measuring
    the grab radius in face-widths.
    """

    pinch_open: float = 0.62
    """Pinch releases when the distance rises above this.

    Note this is deliberately LARGER than pinch_close. The gap between them is a
    dead band -- a Schmitt trigger. With a single shared threshold, landmark
    jitter makes the state flip many times per second when you hold your hand
    near it, producing a burst of grabs instead of one steady pull. See pinch.py.
    """

    grace_frames: int = 6
    """Frames of lost tracking tolerated before a held pinch is released.

    Hand tracking drops out briefly when your hand turns edge-on or motion-blurs.
    Releasing instantly on every dropped frame would make the effect flicker.
    """


@dataclass(frozen=True)
class MaskConfig:
    """Restricting the deformation to the face."""

    enabled: bool = True
    """When False, the warp bends the whole frame -- background included.

    Worth toggling at runtime (key B) to see exactly what this does.
    """

    margin_ratio: float = 0.22
    """How far to expand the face outline, in face-widths.

    The oval landmarks trace the jaw and hairline tightly. With no margin the
    very edge of the face sits where the blur has already faded, so the jaw
    would go translucent mid-stretch. A margin also pulls in a little hair and
    neck, which reads as correct.
    """

    softness_ratio: float = 0.10
    """Gaussian blur sigma for the mask edge, in face-widths.

    0 would give a hard cut-out that looks pasted on. Scaling with face size
    keeps the blend looking identical at any distance from the camera.
    """

    resolution_divisor: int = 4
    """Build the mask at 1/N resolution, then scale it up.

    A Gaussian blur costs time proportional to the pixel count, and blurring a
    full 800x600 float frame every frame measured at 9.2 ms -- more than the
    warp itself. But the mask is a smooth blob with no detail finer than the
    blur radius, so computing it at quarter resolution and upscaling is visually
    identical while doing 1/16 the work. Measured: 9.2 ms -> 1.0 ms.

    This is a general trick worth remembering: if a buffer is smooth by
    construction, you do not need to compute it at full resolution.

    Set to 1 to disable and compare quality yourself -- you will not see a
    difference.
    """


@dataclass(frozen=True)
class SpringConfig:
    """Physics of the snap-back when you let go."""

    stiffness: float = 190.0
    """Spring constant k in F = -k*x. Higher = faster return."""

    damping: float = 11.0
    """Damping coefficient c in F = -c*v. Higher = fewer wobbles.

    Critical damping (no overshoot at all) would be c = 2*sqrt(k) ~= 27.6.
    We deliberately sit well below that so the face overshoots and oscillates:
    that visible 'boing' is the whole point of the Luffy look.
    """

    velocity_smoothing: float = 0.6
    """EMA factor for estimating how fast you were dragging, 0-1.

    Raw mouse velocity is spiky. Smoothing it means a flick-and-release
    launches the face convincingly instead of erratically.
    """

    release_velocity_gain: float = 0.55
    """Fraction of your drag velocity handed to the spring on release.

    1.0 sends the face flying way past where you let go. 0.55 keeps the flick
    readable without losing control.
    """

    rest_position: float = 0.75
    rest_velocity: float = 8.0
    """A grab is deleted once it is within `rest_position` pixels of home *and*
    slower than `rest_velocity` px/s. Without this test, springs would live
    forever doing invisible sub-pixel maths.
    """


@dataclass(frozen=True)
class OverlayConfig:
    """Appearance of the mask you see and grab."""

    show_mask: bool = True
    show_tessellation: bool = True
    """Full triangle wireframe (~2.5k lines) vs. just the feature contours.

    Tessellation is the iconic 'face mesh' look but costs a few ms to draw.
    Press T at runtime to switch.
    """

    # OpenCV uses BGR order, not RGB. These are Luffy-ish: straw-hat yellow
    # mesh, red vest accents.
    mesh_color: tuple = (90, 200, 245)
    contour_color: tuple = (60, 120, 255)
    grab_color: tuple = (80, 80, 255)
    spring_color: tuple = (180, 180, 180)

    mesh_alpha: float = 0.45
    """Opacity of the mesh layer. Drawn to a copy, then alpha-blended in."""

    mesh_thickness: int = 1
    contour_thickness: int = 2

    show_influence_circle: bool = True
    """Draw the circle showing which pixels a grab is affecting. Very useful
    while you are learning what the falloff function actually does."""

    show_hud: bool = True

    hand_color: tuple = (120, 255, 180)
    pinch_color: tuple = (80, 80, 255)
    """Hand skeleton colours. It turns pinch-coloured when the gesture closes,
    which is the feedback that tells you the grab registered."""


@dataclass(frozen=True)
class AppConfig:
    """Root config -- the single object handed to the application."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    hand: HandConfig = field(default_factory=HandConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    warp: WarpConfig = field(default_factory=WarpConfig)
    spring: SpringConfig = field(default_factory=SpringConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)

    input_mode: str = "hand"
    """"hand" (pinch to grab) or "mouse" (click and drag).

    Hand mode costs an extra model inference per frame -- see docs/08. Mouse
    mode is the fallback if your machine cannot afford it, and is easier for
    debugging because the input is exactly reproducible.
    """

    window_name: str = "Morphface"
    snapshot_dir: str = "snapshots"


# NOTE on `field(default_factory=...)`:
# Writing `camera: CameraConfig = CameraConfig()` would evaluate CameraConfig()
# once, at class-definition time, and share that single instance across every
# AppConfig ever created. `default_factory` defers construction so each
# AppConfig gets its own. This is the same trap as mutable default arguments.
