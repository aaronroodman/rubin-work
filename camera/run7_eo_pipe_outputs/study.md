---
study: run7_eo_pipe_outputs
topic: camera
status: parked
question: 'What do the Run 7 eo_pipe outputs show per amplifier: read noise, PTC, nonlinearity, CTI?'
answer: "Run 7 notebooks (LSSTCam EO testing at the summit, 2024-25) with their saved outputs; not yet rerun against today's Butler (todo item 16)."
uses: {}
started: 2026-12-22
---

# `run7_eo_pipe_outputs`

## Question

What do the Run 7 eo_pipe outputs show per amplifier: read noise, PTC, nonlinearity, CTI?

## Current answer

The notebooks carry their saved outputs from 2024-25. They have not been rerun since the move;
whether they reproduce those outputs is todo item 16 in `notes/todos/todo-ideas.md`.

| notebook | first heading |
|---|---|
| `run7_eo_pipe_outputs_nonlinearity.ipynb` | Look at non-linearity per Amp from Run7 PTC |
| `run7_eo_pipe_outputs_part1.ipynb` | CTI vs. FLUX |
| `run7_eo_pipe_outputs_part2.ipynb` | Compare Full well measures in Run 7 |
| `run7_eo_pipe_outputs_part3.ipynb` | Compare Full well measures in Run 7 using Dense PTC, Also calculate pCTI and sCTI turnoffs |
| `run7_eo_pipe_outputs_part4.ipynb` | Compare Full well measures in Run 7 using Dense PTC, Also calculate pCTI and sCTI turnoffs, compare Run 1113 d |
| `run7_eo_pipe_outputs_part5.ipynb` | Compare Full well measures in Run 7 using Dense PTC, Also calculate pCTI and sCTI turnoffs for 3 good Dense PT |
| `run7_eo_pipe_pcti_study.ipynb` | Compare Full well measures in Run 7 using Dense PTC, Also calculate pCTI and sCTI turnoffs |
| `run7_eopipe.ipynb` | Run 7 results from Run E970 (partial HV on) |

## Log

### 2026-12-22 — started

Moved from `~/notebooks/Camera/Run7/` on 2026-12-22. Edits: `from myutils import *`
replaced by imports from `rubinwork.camera_eo`; `/repo/embargo_new` changed to `/repo/main`,
where the `u/lsstccs` eo_pipe collections now are; bare data and plot file names prefixed
with `OUT` (`output/notebook_files/`). The data files the notebooks read were copied there
from `Camera/Run7/` (and `Camera/RunInfo/`), whose originals stay until the rerun check. Not
rerun.
