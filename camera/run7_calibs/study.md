---
study: run7_calibs
topic: camera
status: parked
question: How do the Run 7 calibration products (PTC, linearizer, test calibrations) look per detector?
answer: "Run 7 notebooks (LSSTCam EO testing at the summit, 2024-25) with their saved outputs; not yet rerun against today's Butler (todo item 16)."
uses: {}
started: 2026-12-22
---

# `run7_calibs`

## Question

How do the Run 7 calibration products (PTC, linearizer, test calibrations) look per detector?

## Current answer

The notebooks carry their saved outputs from 2024-25. They have not been rerun since the move;
whether they reproduce those outputs is todo item 16 in `notes/todos/todo-ideas.md`.

| notebook | first heading |
|---|---|
| `lsstcam_calib_test.ipynb` | LSSTCam Test Calibrations |
| `run7_linearity_part1.ipynb` | Compare linearity results between PTC runs 2237 and 2016 and low flux runs 1920 and 3360 |
| `run7calib_ptc_part1.ipynb` | Study PTC output from Run 7 Calibrations running |

## Log

### 2026-12-22 — started

Moved from `~/notebooks/Camera/Run7/` on 2026-12-22. Edits: `from myutils import *`
replaced by imports from `rubinwork.camera_eo`; `/repo/embargo_new` changed to `/repo/main`,
where the `u/lsstccs` eo_pipe collections now are; bare data and plot file names prefixed
with `OUT` (`output/notebook_files/`). The data files the notebooks read were copied there
from `Camera/Run7/` (and `Camera/RunInfo/`), whose originals stay until the rerun check. Not
rerun.
