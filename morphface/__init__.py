"""
Morphface -- a live, grabbable, Luffy-style stretchy face effect.

The package is deliberately layered so each file has one reason to change:

    config.py        every tunable number, and nothing else
    camera.py        webcam I/O
    face_tracker.py  MediaPipe -> 468 landmarks (the only file importing mediapipe)
    face_frame.py    landmarks -> a coordinate system attached to the face
    interaction.py   OS mouse events -> a typed queue
    grab.py          grab state + spring physics
    warp.py          the deformation maths
    overlay.py       drawing
    app.py           the frame loop that connects them

Data flows one way: camera -> tracker -> face frame -> grabs -> warp -> overlay.
No module imports the one above it, so you can read the stack bottom-up.
"""

__version__ = "1.0.0"
