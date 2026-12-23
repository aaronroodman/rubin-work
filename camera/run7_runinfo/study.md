---
study: run7_runinfo
topic: camera
status: parked
question: What exposures make up each Run 7 acquisition (E-number), and with what settings?
answer: "Run 7 notebooks (LSSTCam EO testing at the summit, 2024-25) with their saved outputs; not yet rerun against today's Butler (todo item 16)."
uses: {}
started: 2026-12-22
---

# `run7_runinfo`

## Question

What exposures make up each Run 7 acquisition (E-number), and with what settings?

## Current answer

The notebooks carry their saved outputs from 2024-25. They have not been rerun since the move;
whether they reproduce those outputs is todo item 16 in `notes/todos/todo-ideas.md`.

| notebook | first heading |
|---|---|
| `runinfo_E1110.ipynb` | Examples of retreiving information from Butler and Headers of all Images in an EO run |
| `runinfo_E1113.ipynb` | Examples of retreiving information from Butler and Headers of all Images in a dense PTC EO run |
| `runinfo_E1363.ipynb` | Examples of retreiving information from Butler and Headers of all Images in an EO run |
| `runinfo_E1364.ipynb` | Examples of retreiving information from Butler and Headers of all Images in an EO run |
| `runinfo_E1367.ipynb` | Examples of retreiving information from Butler and Headers of all Images in an EO run |
| `runinfo_E1507.ipynb` | Examples of retreiving information from Butler and Headers of all Images in an EO run |
| `runinfo_E1532.ipynb` | Examples of retreiving information from Butler and Headers of all Images in a run |
| `runinfo_E1553.ipynb` | Examples of retreiving information from Butler and Headers of all Images in an EO run |
| `runinfo_E1880.ipynb` | Examples of retreiving information from Butler and Headers of all Images in an EO run |
| `runinfo_E2016.ipynb` | Examples of retreiving information from Butler and Headers of all Images in an EO run |
| `runinfo_E2236.ipynb` | Examples of retreiving information from Butler and Headers of all Images in an EO run |
| `runinfo_E2330.ipynb` | Examples of retreiving information from Butler and Headers of all Images in an EO run |
| `runinfo_E748.ipynb` | Examples of retreiving information from Butler and Headers of all Images in an EO run |

## Log

### 2026-12-22 — started

Moved from `~/notebooks/Camera/Run7/` on 2026-12-22. Edits: `from myutils import *`
replaced by imports from `rubinwork.camera_eo`; `/repo/embargo_new` changed to `/repo/main`,
where the `u/lsstccs` eo_pipe collections now are; bare data and plot file names prefixed
with `OUT` (`output/notebook_files/`). The data files the notebooks read were copied there
from `Camera/Run7/` (and `Camera/RunInfo/`), whose originals stay until the rerun check. Not
rerun.
