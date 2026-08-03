"""
End-to-end pipeline check against the real webcam -- but with no window.

Exercises everything `app.py` does except `imshow`: camera, face tracking, hand
tracking, mask building, warping, compositing and drawing. Reports a per-stage
timing breakdown so you can see where the frame budget actually goes.

    .venv\\Scripts\\python tests\\test_pipeline.py

Also writes snapshots/mask_comparison.png -- the same pull rendered with and
without the face mask, side by side. That image is the clearest demonstration of
what the mask does.

Requires a working camera. Stand in front of it, and raise one hand for the hand
stage to be measured.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from morphface import face_tracker, hand_tracker, overlay  # noqa: E402
from morphface.camera import Camera  # noqa: E402
from morphface.config import AppConfig  # noqa: E402
from morphface.face_frame import FaceFrame  # noqa: E402
from morphface.face_mask import FaceMaskBuilder  # noqa: E402
from morphface.face_tracker import FaceTracker  # noqa: E402
from morphface.grab import GrabManager  # noqa: E402
from morphface.pinch import HandPointer  # noqa: E402
from morphface.warp import WarpField  # noqa: E402

FRAMES = 60


def main() -> int:
    config = AppConfig()
    stages = ("capture", "face", "hand", "mask", "warp", "mesh", "draw")
    timings: dict[str, list[float]] = {name: [] for name in stages}

    frames_with_face = 0
    frames_with_hand = 0
    comparison_written = False

    print("Opening camera ...")
    with Camera(config.camera) as camera, FaceTracker(config.tracker) as tracker:
        width, height = camera.resolution
        print(f"Camera resolution: {width}x{height}")

        warp_field = WarpField(width, height, config.warp)
        mask_builder = FaceMaskBuilder(width, height, config.mask)
        grabs = GrabManager(config.spring, config.warp)
        hand_pointer = HandPointer(config.hand)

        print(f"Processing {FRAMES} frames ...")
        grab_started = False

        try:
            for index in range(FRAMES):
                marks = {}
                t = time.perf_counter()

                frame = camera.read()
                marks["capture"] = (t, t := time.perf_counter())

                result = tracker.process(frame)
                marks["face"] = (marks["capture"][1], t := time.perf_counter())

                # Hand tracking runs every frame in hand mode -- this is the
                # extra cost of gesture input, and it is worth seeing isolated.
                hand_events = hand_pointer.poll(frame)
                if hand_pointer.hand is not None:
                    frames_with_hand += 1
                marks["hand"] = (marks["face"][1], t := time.perf_counter())

                face = FaceFrame.from_landmarks(result.points) if result else None
                region_mask = None
                if face is not None:
                    frames_with_face += 1
                    region_mask = mask_builder.build(result.points, face.scale)
                marks["mask"] = (marks["hand"][1], t := time.perf_counter())

                # Drive a synthetic grab so the warp path is genuinely
                # exercised rather than skipped by the no-pulls fast path.
                if face is not None:
                    if not grab_started:
                        grab_started = grabs.begin(
                            face.to_image(np.float32([-0.45, 0.35])), face
                        )
                    else:
                        # A deliberately extreme pull. The influence region
                        # grows with the stretch, so this is close to the
                        # worst-case cost for the warp stage.
                        grabs.drag(face.to_image(np.float32([-3.0, 1.3])), face)
                grabs.update(1.0 / 30.0, face)
                pulls = grabs.pulls(face)

                warped = warp_field.apply(frame, pulls, region_mask)
                marks["warp"] = (marks["mask"][1], t := time.perf_counter())

                if result is not None:
                    mask_points = warp_field.forward_points(result.points, pulls)
                marks["mesh"] = (marks["warp"][1], t := time.perf_counter())

                if result is not None:
                    overlay.draw_mask(
                        warped,
                        mask_points,
                        face_tracker.CONTOUR_EDGES,
                        config.overlay,
                        tessellation=face_tracker.TESSELLATION_EDGES,
                    )
                overlay.draw_grabs(warped, pulls, grabs, config.overlay)
                if hand_pointer.hand is not None:
                    overlay.draw_hand(
                        warped,
                        hand_pointer.hand.points,
                        hand_tracker.HAND_EDGES,
                        hand_pointer.is_pinched,
                        hand_tracker.THUMB_TIP,
                        hand_tracker.INDEX_TIP,
                        config.overlay,
                    )
                overlay.draw_hud(
                    warped, 30.0, result is not None, grabs.count, False,
                    hand_mode=True,
                    hand_found=hand_pointer.hand is not None,
                    face_only=True,
                )
                marks["draw"] = (marks["mesh"][1], time.perf_counter())

                for name, (start, end) in marks.items():
                    timings[name].append(end - start)

                # Near the end, render the same pull both ways for comparison.
                if index == FRAMES - 1 and pulls and region_mask is not None:
                    _write_comparison(frame, pulls, region_mask, warp_field)
                    comparison_written = True
        finally:
            hand_pointer.close()

    # -- report ------------------------------------------------------------
    print("\nPer-stage timing (median over all frames):")
    total = 0.0
    for name in stages:
        median = float(np.median(timings[name])) * 1000.0
        total += median
        print(f"  {name:<9} {median:6.2f} ms")
    print(f"  {'TOTAL':<9} {total:6.2f} ms  ->  {1000.0 / total:5.1f} FPS ceiling")

    hand_ms = float(np.median(timings["hand"])) * 1000.0
    without_hand = total - hand_ms
    print(
        f"\nMouse mode would skip the hand stage: "
        f"{without_hand:.2f} ms -> {1000.0 / without_hand:.1f} FPS"
    )

    print(f"\nFace detected in {frames_with_face}/{FRAMES} frames.")
    print(f"Hand detected in {frames_with_hand}/{FRAMES} frames.")
    if comparison_written:
        print("Wrote snapshots/mask_comparison.png")

    if frames_with_face == 0:
        print("\nNo face seen -- tracking, masking and warping were never exercised.")
        return 1
    if frames_with_hand == 0:
        print("\nNo hand seen. Hand timing above is the cost of *searching* for a")
        print("hand and finding none, which is cheaper than tracking one.")

    print("\nPipeline ran end to end with no errors.")
    return 0


def _write_comparison(frame, pulls, region_mask, warp_field) -> None:
    """Render the identical pull with and without the mask, side by side."""
    without = warp_field.apply(frame, pulls, None)
    with_mask = warp_field.apply(frame, pulls, region_mask)

    for image, label in ((without, "NO MASK - background smears"),
                         (with_mask, "FACE MASK - background clean")):
        origin = (12, image.shape[0] - 16)
        for thickness, colour in ((3, (0, 0, 0)), (1, (255, 255, 255))):
            cv2.putText(
                image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                colour, thickness, cv2.LINE_AA,
            )

    combined = np.hstack([without, with_mask])
    out = Path(__file__).resolve().parent.parent / "snapshots"
    out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / "mask_comparison.png"), combined)


if __name__ == "__main__":
    raise SystemExit(main())
