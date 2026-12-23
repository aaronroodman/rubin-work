---
study: run7_mosaics
topic: camera
status: parked
question: 'What do Run 7 focal-plane flat mosaics show: illumination, per-CCD QE, Lambda-flat structure?'
answer: "Run 7 notebooks (LSSTCam EO testing at the summit, 2024-25) with their saved outputs; not yet rerun against today's Butler (todo item 16)."
uses: {}
started: 2026-12-22
---

# `run7_mosaics`

## Question

What do Run 7 focal-plane flat mosaics show: illumination, per-CCD QE, Lambda-flat structure?

## Current answer

The notebooks carry their saved outputs from 2024-25. They have not been rerun since the move;
whether they reproduce those outputs is todo item 16 in `notes/todos/todo-ideas.md`.

| notebook | first heading |
|---|---|
| `run7_E1531_imagemosaics.ipynb` | Code |
| `run7_imagemosaics-part1.ipynb` | Make Mosaic images from Run7 Flat Fields |
| `run7_imagemosaics-part2.ipynb` | Make Mosaic images from Run7 Flat Fields - part 2 with updated image production, also get an illumination fit  |
| `run7_mosaicQE_part1.ipynb` | Study QE in images from Run7 Flat Fields |

## Log

### 2026-12-22 — started

Moved from `~/notebooks/Camera/Run7/` on 2026-12-22. Edits: `from myutils import *`
replaced by imports from `rubinwork.camera_eo`; `/repo/embargo_new` changed to `/repo/main`,
where the `u/lsstccs` eo_pipe collections now are; bare data and plot file names prefixed
with `OUT` (`output/notebook_files/`). The data files the notebooks read were copied there
from `Camera/Run7/` (and `Camera/RunInfo/`), whose originals stay until the rerun check. Not
rerun.
