---
study: flats_vs_pseudoflats
topic: camera
status: parked
question: How does the DM-processed LSSTCam i-band flat compare with the Run 7 flat-illuminator nm750 flat and its illumination correction?
answer: "Notebook and figures only: the DM flat flatGen-i.20250417a against the Run 7 nm750 flat-illuminator flat (E2233) and its illumination fit, compared in 32 × 32 pixel blocks."
uses: {}
started: 2026-12-22
---

# `flats_vs_pseudoflats`

## Question

How does the DM-processed LSSTCam i-band flat compare with the Run 7 flat-illuminator nm750 flat and its illumination correction?

## Current answer

Notebook and figures only: the DM flat flatGen-i.20250417a against the Run 7 nm750 flat-illuminator flat (E2233) and its illumination fit, compared in 32 × 32 pixel blocks.

`notebooks/flats_vs_pseudoflats-part1.ipynb` reads the Run 7 nm750 flat and its
illumination fit from `/sdf/data/rubin/user/roodman/LSST/notebooks/Camera/CCDImages/` and the
focal-plane coordinates from `~/notebooks/Camera/CCDImages/info_bin32.fits.fz`. That file was
compressed lossily, so its DetId and AmpId maps are off by up to 0.33 and 0.5; the notebook
uses only its Xfp and Yfp maps. The i-band flat mosaic it writes is
`output/notebook_files/flatMosaic_i_39_20250417a.fits`; its five figures are in `figures/`.

## Log

### 2026-12-22 — started

Moved from `~/notebooks/Commissioning/FlatFields/` on 2026-12-22. `from myutils import *` is replaced by imports from `rubinwork.camera_eo`; files the notebooks cache or write now sit under `output/notebook_files/` (an `OUT` prefix), laid out as in the old directory. The import cells run; the analysis cells were not rerun.

Butler check 2026-12-22: `LSSTCam/raw/all`, `LSSTCam/runs/nightlyValidation` and `u/erykoff/LSSTCam/calib/DM-50295/first-i-flat/flatGen-i.20250417a` all exist, so the notebook can run as written.

Rerun check against today's Butler: todo item 16 in `notes/todos/todo-ideas.md`.
