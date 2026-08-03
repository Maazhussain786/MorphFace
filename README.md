# Morphface

A live webcam effect: a wireframe mask is tracked onto your face, and when you
**pinch your fingers on it, your face stretches like rubber** — Luffy style. Let
go and it springs back with a cartoon wobble. The background stays perfectly
still.

![the effect](snapshots/pipeline_check.png)

Built to be **read and understood**, not just run. Every file has one job, every
tunable number is documented, and `docs/` explains the maths and the tech from
first principles.

---

## Quick start

Already set up on this machine. To run:

```bash
.venv\Scripts\python run.py
```

Raise one hand, **pinch your thumb and index finger together** over your face,
and drag. The hand skeleton turns red the moment the pinch registers.

| Control | Action |
|---|---|
| **pinch + move** | stretch your face |
| **unpinch** | spring back |
| **B** | face-only warp on/off (see the background smear) |
| **I** | switch hand ↔ mouse input |
| **M** | mask on/off |
| **T** | wireframe density (full mesh ↔ contours only) |
| **R** | reset all grabs |
| **S** | save a snapshot |
| **H** | toggle help |
| **Q** / **Esc** | quit |

### Options

```bash
python run.py --input mouse           # click and drag instead (~20 ms faster)
python run.py --no-face-mask          # let the background smear too
python run.py --camera 1              # a different webcam
python run.py --width 640 --height 480
python run.py --no-mirror
python run.py --exposure -4           # brighter, but slower — see below
python run.py --auto-exposure         # brightest, ~3x slower
```

### Setting up from scratch

```bash
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run.py
```

The 3.6 MB face model downloads automatically on first run into `models/`.

---

## Verify it works

```bash
.venv\Scripts\python tests\test_core.py       # 44 checks, no camera needed
.venv\Scripts\python tests\test_pipeline.py   # full pipeline + timing + comparison image
```

`test_core.py` needs no hardware because the maths and the gesture logic are kept
free of camera dependencies. It checks real properties:

- the coordinate transforms are exact inverses at several head tilts
- the falloff is zero *outside* its radius (catching the negative-base bug)
- `forward_points` maps the grab origin exactly onto the tip
- the spring overshoots (confirming it is underdamped) and then sleeps
- the integrator survives an absurd 5-second timestep
- the mask preserves background **and** still lets the face extend past its
  silhouette
- the pinch emits no chatter when jittered inside the hysteresis dead band

The gesture tests run without a hand or a model by injecting a scripted tracker —
see [docs/09](docs/09-hand-input.md).

`test_pipeline.py` also writes `snapshots/mask_comparison.png`, the same pull
rendered with and without the face mask, side by side.

---

## The tech stack

| Library | Role | Licence |
|---|---|---|
| **MediaPipe** | 468-point face tracking (Google, pre-trained) | Apache 2.0 |
| **OpenCV** | Webcam, `remap` warping, drawing, window | Apache 2.0 |
| **NumPy** | All per-pixel maths, vectorised | BSD 3-Clause |

All permissive — commercial use, modification and closed-source redistribution
are fine.

> **Note on MediaPipe versions.** Almost every tutorial online uses
> `mediapipe.solutions.face_mesh`. That API was **removed** in MediaPipe 0.10.3x
> and now raises `AttributeError: module 'mediapipe' has no attribute
> 'solutions'`. This project uses the current Tasks API
> (`mediapipe.tasks.python.vision.FaceLandmarker`) instead. If you follow an
> older tutorial and it crashes on import, that is why.

---

## How it works, in one screen

**The core idea: we never move your face. We move the pixels.**

There is no 3-D head model and no rig. The webcam gives a flat 2-D image and we
bend that image. Face landmarks answer only two questions: *where is the face
right now* (so the grab stays glued to your cheek) and *where should the mask be
drawn*.

Every frame:

```
capture ─► track 468 face landmarks ─► build a face-local coordinate system
   ─► build a soft face mask ─► pinch/mouse events become grabs
   ─► spring physics ─► grabs become pixel-space "pulls"
   ─► warp the image, compositing through the mask
   ─► push the wireframe through the same warp ─► draw ─► show
```

### The five ideas worth learning

**1. Image warping runs backwards.** You do not push source pixels to new places
— that leaves holes wherever the image stretches. You loop over *destination*
pixels and ask each one "where should I read from?". Every destination gets
written exactly once, and reading at fractional positions gives free
antialiasing. This is how every image warp works, everywhere.
→ [docs/04](docs/04-warping-math.md)

**2. Store interactions in object space, not screen space.** A grab pinned to
pixel (400, 300) is floating beside your ear the moment you move your head. A
grab stored as "0.38 face-widths left of centre" never is.
→ [docs/05](docs/05-face-anchored-coords.md)

**3. Springs are two lines of physics.** `a = -k·x - c·v`, integrated with
semi-implicit Euler. We run it deliberately *underdamped* so it overshoots — that
overshoot is the entire cartoon boing.
→ [docs/06](docs/06-spring-physics.md)

**4. To mask an effect, warp the mask too.** Clamping the warp to the face region
seems obvious — and it clips the stretch dead at your jawline, killing the whole
effect. Instead warp the image *and* a face mask through the same map, then
composite: the warped mask says *where face material ended up*, which reaches
past the original outline exactly as far as you pulled.
→ [docs/10](docs/10-face-masking.md)

**5. A circular influence region cannot stretch far.** The grab anchor sits `|D|`
away from your fingers, so once you pull further than the radius, the anchor is
*outside its own influence circle* and the weight there is zero — you get a disc
teleported to your fingers instead of a stretch. The region has to be an ellipse
elongated along the pull, so the whole corridor deforms.
→ [docs/04](docs/04-warping-math.md#part-2b--why-the-region-is-an-ellipse)

---

## Documentation

Read in order, or jump to what you need.

| Doc | Covers |
|---|---|
| [01 — How it works](docs/01-how-it-works.md) | The whole pipeline end to end |
| [02 — Tech stack](docs/02-tech-stack.md) | What each library is, why chosen, what was rejected |
| [03 — MediaPipe Face Mesh](docs/03-mediapipe-face-mesh.md) | Two-stage architecture, the 468 points, smoothing |
| [04 — Warping maths](docs/04-warping-math.md) | **The core.** Inverse mapping, falloff, fixed-point iteration |
| [05 — Face-anchored coordinates](docs/05-face-anchored-coords.md) | Similarity transforms, rotation matrices |
| [06 — Spring physics](docs/06-spring-physics.md) | Damped oscillators, why integration order matters |
| [07 — Code map](docs/07-code-map.md) | File-by-file walkthrough |
| [08 — Performance](docs/08-performance.md) | Real measurements, tuning tables, experiments |
| [09 — Hand input](docs/09-hand-input.md) | 21 landmarks, scale-invariant pinch, Schmitt triggers |
| [10 — Face masking](docs/10-face-masking.md) | Warp-then-composite, and the 14× optimisation |

---

## Project layout

```
run.py                    entry point: args → config → app
requirements.txt
models/                   *.task model files (auto-downloaded on first run)
morphface/
  config.py               every tunable number, documented
  camera.py               webcam I/O, mirroring, exposure
  model_store.py          fetches + caches model files
  face_tracker.py         MediaPipe → 468 face landmarks
  hand_tracker.py         MediaPipe → 21 hand landmarks
  face_frame.py           landmarks → a coordinate system attached to your face
  face_mask.py            face outline → soft alpha mask
  pointer.py              the shared input vocabulary (PRESS/MOVE/RELEASE)
  interaction.py          mouse → PointerEvents
  pinch.py                pinch gesture state machine → PointerEvents
  grab.py                 grab state + spring physics
  warp.py                 the deformation maths + compositing
  overlay.py              drawing
  app.py                  the frame loop
tests/
  test_core.py            pure maths + gesture logic, no hardware
  test_pipeline.py        end to end + timing + mask comparison image
docs/                     the study material
```

Dependencies point one way only. `warp.py` never imports `grab.py`; only the two
tracker files import `mediapipe`. That is what keeps it readable — and it is not
theoretical, it has paid off twice:

- MediaPipe **removed** the API this project originally used. The fix was
  confined to `face_tracker.py`.
- Adding hand input required **zero changes** to `warp.py`, `grab.py`,
  `face_frame.py` or `overlay.py`. A pinch and a mouse drag arrive as the same
  `PointerEvent`, so `app.py` has no branches on input type at all.

---

## Performance

Measured on the development machine (Windows 11, USB2.0 webcam, 800×600, CPU
only):

Hand mode, holding a **maximum-length stretch** — close to the worst case:

```
hand       14.51 ms   40%      ← second neural network
face        9.98 ms   27%
warp        5.01 ms   14%
draw        4.02 ms   11%
mesh        1.12 ms    3%
capture     1.02 ms    3%
mask        0.65 ms    2%
──────────────────────────
TOTAL      36.32 ms   →  27.5 FPS

mouse mode (no hand stage)  →  45.9 FPS
```

**Two neural networks are 67% of the frame.** The actual effect — warping,
masking, deforming the wireframe — is 19%, *while stretched to the limit*. With
no active grab the warp is skipped entirely.

The hand figure is the *worst* case: it was measured with no hand in frame, where
MediaPipe re-runs the expensive palm detector every frame instead of taking the
cheap tracking path. Run `tests/test_pipeline.py` with your hand raised for the
number that applies to you.

### The exposure trap

The first run measured 15.6 FPS, with capture at 45 ms. Benchmarking the camera
alone gave ~10 FPS at *every* resolution and codec — and that constant was the
clue. If resolution does not matter, the bottleneck is not bandwidth. It is time:
auto-exposure was holding the shutter open to brighten a dim room, capping the
sensor.

Pinning exposure to −5 (1/32 s) **tripled the frame rate**, 10.4 → 31.2 FPS. It
is on by default.

The cost is a darker picture. The real fix is more light in the room — that lets
you keep the short exposure *and* get a bright image. Otherwise use
`--exposure -4` or `--auto-exposure` and accept the lower frame rate.

### The mask optimisation

Building the face mask at full resolution cost 9.23 ms — more than the warp
itself. But the mask is a filled blob with a blurred edge: **smooth by
construction**, containing no detail finer than the blur radius. Building it at
quarter resolution and upscaling is visually identical and costs **0.64 ms**, a
14× saving.

Worth remembering generally: if a buffer is smooth by construction, you do not
need to compute it at full resolution. Bloom, ambient occlusion and soft shadows
all exploit exactly this.

### The blend optimisation

Compositing is `base + (warped − base) · alpha`. The natural version casts both
images to float32 — and measured **7.0 ms** on a full-frame stretch, because
NumPy allocates a fresh 3 MB temporary for every intermediate.

The same arithmetic in 16-bit fixed point through OpenCV's SIMD paths measured
**1.9 ms**, for a maximum error of 2 in 255 — invisible. Together with the exact
elliptical bounding box, that took a maximum-stretch warp from 18.0 ms to 9.1 ms.

Full analysis, tuning tables and suggested experiments:
[docs/08](docs/08-performance.md).

---

## Things to try

The fastest way to understand the code is to break it deliberately:

- press **B** — watch the wall behind you bend along with your cheek
- `elongation` → `0.0` and pull hard — the stretch collapses into a disc
  teleported to your fingers with an untouched gap behind it. The clearest
  possible demonstration of why the influence region is an ellipse.
- `falloff_power` → `1.0`, then `6.0` — gooey vs. needle-sharp
- `radius_growth` → `0.05`, then `0.4` — spaghetti strand vs. fat tube
- `inverse_iterations` → `1` — watch the wireframe lag behind the pixels, an
  unconverged fixed-point iteration in real time
- `damping` → `28` (critical) — all the personality drains out
- `pinch_close` = `pinch_open` = `0.5` — removes the dead band; hold your hand
  near the threshold and watch the grab chatter
- `margin_ratio` → `0.0` — your jaw goes translucent mid-stretch
- comment out the `np.maximum` clamp in `_falloff` — the warp leaks across the
  whole frame and gets *stronger* with distance

All in `morphface/config.py`, all documented inline.

## Where to take it next

- **Barycentric anchoring** so grabs follow local face deformation, not just head
  pose ([docs/05](docs/05-face-anchored-coords.md) has the sketch)
- **Two-handed grabs** — `HandConfig.max_hands` is already there; `GrabManager`
  already supports simultaneous pulls
- **A proper segmentation mask** instead of the convex hull, so ears and hair are
  covered exactly (MediaPipe ships a selfie-segmentation model)
- **GPU warping** via a fragment shader ([docs/08](docs/08-performance.md))
- **Multi-face** — `max_faces` is already a config field
