"""
The application: wires every module together into one frame loop.

Read this file first if you want the big picture. Each numbered step below
delegates to a module that does exactly one thing, so this loop stays readable
as a summary of the whole program.

    1. read a frame from the webcam
    2. find 468 face landmarks
    3. derive the face's coordinate frame from those landmarks
    4. build a soft alpha mask of the face region
    5. poll the pointer (pinching hand, or mouse) for grab events
    6. advance the spring physics
    7. convert grabs into pixel-space pulls
    8. warp the frame, compositing through the face mask
    9. move the mask vertices to match, and draw everything
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from . import face_tracker, hand_tracker, overlay
from .camera import Camera
from .config import AppConfig
from .face_frame import FaceFrame
from .face_mask import FaceMaskBuilder
from .face_tracker import FaceTracker
from .grab import GrabManager
from .interaction import MousePointer
from .pinch import HandPointer
from .pointer import PointerAction, PointerSource
from .warp import WarpField

_QUIT_KEYS = {ord("q"), 27}  # 27 is Esc


class MorphfaceApp:
    """Owns the window, the frame loop and all long-lived state."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._show_mask = config.overlay.show_mask
        self._show_tessellation = config.overlay.show_tessellation
        self._face_only = config.mask.enabled
        self._hand_mode = config.input_mode == "hand"
        self._show_help = True
        self._fps = 0.0
        self._snapshot_index = 0

        # Both pointer sources are created lazily and cached, so toggling input
        # mode at runtime does not pay the model-loading cost twice.
        self._mouse: MousePointer | None = None
        self._hand: HandPointer | None = None

    def run(self) -> None:
        """Open every resource, run the loop, and always clean up."""
        with Camera(self._config.camera) as camera, FaceTracker(
            self._config.tracker
        ) as tracker:
            width, height = camera.resolution
            print(f"Camera opened at {width}x{height}. Press H for help, Q to quit.")

            warp_field = WarpField(width, height, self._config.warp)
            mask_builder = FaceMaskBuilder(width, height, self._config.mask)
            grabs = GrabManager(self._config.spring, self._config.warp)

            # The window must exist before setMouseCallback can attach to it.
            cv2.namedWindow(self._config.window_name, cv2.WINDOW_AUTOSIZE)
            self._mouse = MousePointer(self._config.window_name)
            if self._hand_mode:
                self._hand = HandPointer(self._config.hand)

            try:
                self._loop(camera, tracker, warp_field, mask_builder, grabs)
            finally:
                if self._hand is not None:
                    self._hand.close()
                cv2.destroyAllWindows()

    # -- the frame loop ----------------------------------------------------

    def _loop(
        self,
        camera: Camera,
        tracker: FaceTracker,
        warp_field: WarpField,
        mask_builder: FaceMaskBuilder,
        grabs: GrabManager,
    ) -> None:
        previous_time = time.perf_counter()

        while True:
            now = time.perf_counter()
            dt = now - previous_time
            previous_time = now
            self._update_fps(dt)

            # 1. capture
            frame = camera.read()

            # 2. track the face
            result = tracker.process(frame)

            # 3. build the face's coordinate system
            face = FaceFrame.from_landmarks(result.points) if result else None

            # 4. face region mask -- what the warp is allowed to move
            region_mask = None
            if result is not None and self._face_only:
                region_mask = mask_builder.build(result.points, face.scale)

            # 5. input -> grabs (identical handling for hand and mouse)
            self._handle_pointer(self._active_pointer(), frame, grabs, face)

            # 6. physics
            grabs.update(dt, face)

            # 7. grabs -> pulls (pure pixel-space description of the warp)
            pulls = grabs.pulls(face)

            # 8. deform the image, compositing so only face material moves
            frame = warp_field.apply(frame, pulls, region_mask)

            # 9. deform the wireframe to match, then draw everything
            if result is not None and self._show_mask:
                mask_points = warp_field.forward_points(result.points, pulls)
                overlay.draw_mask(
                    frame,
                    mask_points,
                    face_tracker.CONTOUR_EDGES,
                    self._config.overlay,
                    tessellation=(
                        face_tracker.TESSELLATION_EDGES if self._show_tessellation else None
                    ),
                )

            overlay.draw_grabs(frame, pulls, grabs, self._config.overlay)
            self._draw_hand(frame)

            if self._config.overlay.show_hud:
                overlay.draw_hud(
                    frame,
                    self._fps,
                    result is not None,
                    grabs.count,
                    self._show_help,
                    hand_mode=self._hand_mode,
                    hand_found=self._hand is not None and self._hand.hand is not None,
                    face_only=self._face_only,
                )

            cv2.imshow(self._config.window_name, frame)
            if not self._handle_keys(frame, grabs):
                return

            # Bail out if the user closed the window with the title-bar X.
            # Without this check the loop would keep running headless forever.
            if cv2.getWindowProperty(self._config.window_name, cv2.WND_PROP_VISIBLE) < 1:
                return

    # -- input handling ----------------------------------------------------

    def _active_pointer(self) -> PointerSource:
        """The input source currently driving grabs."""
        if self._hand_mode and self._hand is not None:
            return self._hand
        assert self._mouse is not None
        return self._mouse

    def _handle_pointer(
        self,
        pointer: PointerSource,
        frame: np.ndarray,
        grabs: GrabManager,
        face: FaceFrame | None,
    ) -> None:
        """Replay this frame's events in order.

        Note there is no branching on input type here. A pinch and a mouse drag
        arrive as the same three actions, which is the entire point of the
        PointerSource abstraction.
        """
        for event in pointer.poll(frame):
            if event.action is PointerAction.PRESS:
                grabs.begin(event.position, face)
            elif event.action is PointerAction.MOVE:
                grabs.drag(event.position, face)
            elif event.action is PointerAction.RELEASE:
                grabs.release()

    def _draw_hand(self, frame: np.ndarray) -> None:
        if not self._hand_mode or self._hand is None or self._hand.hand is None:
            return
        overlay.draw_hand(
            frame,
            self._hand.hand.points,
            hand_tracker.HAND_EDGES,
            self._hand.is_pinched,
            hand_tracker.THUMB_TIP,
            hand_tracker.INDEX_TIP,
            self._config.overlay,
        )

    def _handle_keys(self, frame: np.ndarray, grabs: GrabManager) -> bool:
        """Process one keypress. Returns False when it is time to quit.

        The 1 ms wait is not just for input -- `waitKey` is what pumps the
        OpenCV GUI event loop. Without a call to it, the window never repaints
        and mouse callbacks never fire.
        """
        key = cv2.waitKey(1) & 0xFF

        if key in _QUIT_KEYS:
            return False
        if key == ord("m"):
            self._show_mask = not self._show_mask
        elif key == ord("t"):
            self._show_tessellation = not self._show_tessellation
        elif key == ord("b"):
            self._face_only = not self._face_only
        elif key == ord("i"):
            self._toggle_input(grabs)
        elif key == ord("h"):
            self._show_help = not self._show_help
        elif key == ord("r"):
            grabs.clear()
        elif key == ord("s"):
            self._save_snapshot(frame)

        return True

    def _toggle_input(self, grabs: GrabManager) -> None:
        """Switch between pinch and mouse input.

        Any in-flight grab is dropped: a grab begun with one device and
        continued with another would jump discontinuously, and the held grab
        would never receive its RELEASE.
        """
        grabs.clear()
        self._hand_mode = not self._hand_mode

        if self._hand_mode and self._hand is None:
            print("Loading hand model ...")
            self._hand = HandPointer(self._config.hand)

        print(f"Input: {'hand (pinch)' if self._hand_mode else 'mouse'}")

    # -- helpers -----------------------------------------------------------

    def _update_fps(self, dt: float) -> None:
        """Smooth the frame rate so the number is readable instead of flickering."""
        if dt <= 0.0:
            return
        instantaneous = 1.0 / dt
        self._fps = instantaneous if self._fps == 0.0 else 0.9 * self._fps + 0.1 * instantaneous

    def _save_snapshot(self, frame: np.ndarray) -> None:
        directory = Path(self._config.snapshot_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self._snapshot_index += 1
        path = directory / f"morphface_{int(time.time())}_{self._snapshot_index:03d}.png"
        cv2.imwrite(str(path), frame)
        print(f"Saved {path}")
