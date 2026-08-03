# Contributing

The guiding rule for this project is that it should be **readable**. Every file
has one job, every tunable number is documented where it is defined, and `docs/`
explains the maths from first principles. A change that makes the code faster but
harder to follow is usually the wrong trade here.

## Getting set up

```bash
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run.py
```

The 3.6 MB face model downloads automatically on first run into `models/`.

## Running the checks

There are two suites, and they are deliberately different.

```bash
.venv\Scripts\python tests\test_core.py
```

`test_core.py` is pure maths — `face_frame`, `warp`, `grab` and the spring
physics — with no camera and no window. It runs in CI on every push, and it is
the one you must keep green.

```bash
.venv\Scripts\python tests\test_pipeline.py
```

`test_pipeline.py` opens the real webcam, runs every stage `app.py` runs except
`imshow`, and prints a per-stage timing breakdown. No CI runner has a camera, so
this one is local-only — run it yourself if you touch anything on the frame path,
and say so in the pull request, because nothing else will catch a regression
there.

## Linting

```bash
pip install ruff
ruff check .
```

Configuration lives in the `[tool.ruff]` section of `pyproject.toml`. The
100-column limit is set to fit the code as written rather than to force a
reformat.

Formatting is checked in CI but not enforced. The comment layout in `config.py`
and `warp.py` is deliberate, and it is worth more than uniformity — please do not
send a pull request that runs `ruff format` over the tree.

## Changing a tunable number

Every constant lives in `config.py` with a comment explaining what it does and
what happens at the extremes. If you change one, update that comment. If you add
one, write the comment first — it tends to clarify whether the constant belongs
there at all.

## Keeping the layering intact

Data flows one way:

```
camera -> tracker -> face frame -> grabs -> warp -> overlay
```

No module imports the one above it, which is what makes the stack readable
bottom-up. `face_tracker.py` is the only file that imports mediapipe, and
`cli.py` is the only file that knows argparse exists. Please keep both true.

## Pull requests

- Keep the change and its explanation together — the commit message should say
  *why*, not just what.
- If it affects the frame path, include the `test_pipeline.py` timing output
  before and after.
- If it changes behaviour a user would notice, update the relevant file in
  `docs/` in the same pull request.
