---
study: run7_defects_persistence
topic: camera
status: parked
question: What defects and persistence does Run 7 show on individual LSSTCam CCDs?
answer: "Run 7 notebooks (LSSTCam EO testing at the summit, 2024-25) with their saved outputs; not yet rerun against today's Butler (todo item 16)."
uses: {}
started: 2026-12-22
---

# `run7_defects_persistence`

## Question

What defects and persistence does Run 7 show on individual LSSTCam CCDs?

## Current answer

The notebooks carry their saved outputs from 2024-25. They have not been rerun since the move;
whether they reproduce those outputs is todo item 16 in `notes/todos/todo-ideas.md`.

| notebook | first heading |
|---|---|
| `manualdefect_part1.ipynb` | Visualize Eli's Manual Defect setup |
| `manualdefect_part2.ipynb` | Visualize Eli's Manual Defect setup |
| `run7_persistence_part1.ipynb` | Run 7 persistence code |

## Log

### 2026-12-22 — started

Moved from `~/notebooks/Camera/Run7/` on 2026-12-22. Edits: `from myutils import *`
replaced by imports from `rubinwork.camera_eo`; `/repo/embargo_new` changed to `/repo/main`,
where the `u/lsstccs` eo_pipe collections now are; bare data and plot file names prefixed
with `OUT` (`output/notebook_files/`). The data files the notebooks read were copied there
from `Camera/Run7/` (and `Camera/RunInfo/`), whose originals stay until the rerun check. Not
rerun.
