# MorphFace

[![CI](https://github.com/Maazhussain786/MorphFace/actions/workflows/ci.yml/badge.svg)](https://github.com/Maazhussain786/MorphFace/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A live webcam effect. A wireframe mask is tracked onto your face, and when you
**pinch your fingers on it, your face stretches like rubber** — Luffy style. Let
go and it springs back with a cartoon wobble. The background stays perfectly
still.

![the effect](snapshots/pipeline_check.png)

## Quick start

```bash
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run.py
```

The 3.6 MB face model downloads automatically on first run into `models/`.

Raise one hand, **pinch your thumb and index finger together** over your face,
and drag. The hand skeleton turns red the moment the pinch registers.

## Controls

| Control | Action |
|---|---|
| **pinch + move** | stretch your face |
| **unpinch** | spring back |
| **B** | face-only warp on/off |
| **I** | switch hand ↔ mouse input |
| **M** | mask on/off |
| **T** | wireframe density |
| **R** | reset all grabs |
| **S** | save a snapshot |
| **H** | toggle help |
| **Q** / **Esc** | quit |

## Options

```bash
python run.py --input mouse           # click and drag instead (~20 ms faster)
python run.py --no-face-mask          # let the background smear too
python run.py --camera 1              # a different webcam
python run.py --width 640 --height 480
python run.py --no-mirror
python run.py --exposure -4           # brighter, but slower
python run.py --auto-exposure         # brightest, ~3x slower
```

## How it works

**The core idea: your face never moves. The pixels do.**

There is no 3-D head model and no rig. The webcam gives a flat 2-D image and we
bend that image. Face landmarks answer only two questions — where the face is
right now, so a grab stays glued to your cheek, and where to draw the mask.

Each frame runs:

```
capture → track 468 face landmarks → build a face-local coordinate system
  → build a soft face mask → pinch events become grabs → spring physics
  → warp the image, compositing through the mask → draw
```

Three things make it work:

- **Warping runs backwards.** You loop over *destination* pixels asking each one
  where to read from, rather than pushing source pixels outward — which would
  leave holes wherever the image stretches.
- **Grabs are stored in face space, not screen space.** A grab pinned to pixel
  (400, 300) is floating beside your ear the moment you turn your head. One
  stored as "0.38 face-widths left of centre" never is.
- **The mask gets warped too.** Clamping the warp to the face region clips the
  stretch dead at your jawline. Instead the image *and* the mask go through the
  same map, so the result reaches past your original outline exactly as far as
  you pulled.

Every tunable number lives in `morphface/config.py`, documented inline with what
happens at the extremes.

## Tests

```bash
.venv\Scripts\python tests\test_core.py       # 48 checks, no camera needed
.venv\Scripts\python tests\test_pipeline.py   # full pipeline + timing
```

`test_core.py` is pure maths and gesture logic with no hardware, and runs in CI
on every push. `test_pipeline.py` opens the real webcam and prints a per-stage
timing breakdown, so it is local-only.

## Built with

[MediaPipe](https://ai.google.dev/edge/mediapipe) for face and hand tracking,
[OpenCV](https://opencv.org/) for capture and warping, and
[NumPy](https://numpy.org/) for the per-pixel maths.

> Most MediaPipe tutorials online use `mediapipe.solutions.face_mesh`. That API
> was **removed** in the 0.10.3x series and now raises `AttributeError`. This
> project uses the current Tasks API instead. If you follow an older tutorial and
> it crashes on import, that is why.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Run `tests\test_pipeline.py` yourself if
you touch the frame path — no CI runner has a webcam, so nothing else catches a
regression there.

## Licence

[MIT](LICENSE).
