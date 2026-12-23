---
study: run7_eo_comparisons
topic: camera
status: parked
question: How do the Run 7 LSSTCam EO results (read noise, gain, PTC, bad amplifiers) compare with Run 6 and between Run 7 runs?
answer: "Run 7 notebooks (LSSTCam EO testing at the summit, 2024-25) with their saved outputs; not yet rerun against today's Butler (todo item 16)."
uses: {}
started: 2026-12-22
---

# `run7_eo_comparisons`

## Question

How do the Run 7 LSSTCam EO results (read noise, gain, PTC, bad amplifiers) compare with Run 6 and between Run 7 runs?

## Current answer

The notebooks carry their saved outputs from 2024-25. They have not been rerun since the move;
whether they reproduce those outputs is todo item 16 in `notes/todos/todo-ideas.md`.

| notebook | first heading |
|---|---|
| `run7_badamp_comparisons_part1.ipynb` | Study both bad Channels & repeatability of PTC gains |
| `run7_comparisons_part1.ipynb` | compare Run 7 results from Run E1110 (HV ON, all CCD on, v29 Seq) with Run 13557 from Run 6b |
| `run7_comparisons_part2.ipynb` | compare Run 7 results from Run E1363 (dp80, HV ON, all CCD on, v29 Seq) with Run 13557 from Run 6b |
| `run7_comparisons_part3.ipynb` | Repeatability of PTC Gains:  |
| `run7_comparisons_part4.ipynb` | Repeatability of PTC Gains:  |
| `run7_readnoise_comparison_part1.ipynb` | Compare Read Noise PTC value vs. B sequence |

## Log

### 2026-12-23 — guider PTC gains

`notebooks/get_guider_PTCGains.ipynb` (from `~/notebooks/AOS`) takes the run E1110 PTC
gains of the guider CCDs (SG0, SG1 on the 4 corner rafts, 128 amplifiers) from
`eopipe_data_allbseqptc.parquet` and writes `output/notebook_files/guider_PTCGAIN_E1110.parquet`.
Rerun from the new location: the 128 rows match the old file exactly.

### 2026-12-22 — started

Moved from `~/notebooks/Camera/Run7/` on 2026-12-22. Edits: `from myutils import *`
replaced by imports from `rubinwork.camera_eo`; `/repo/embargo_new` changed to `/repo/main`,
where the `u/lsstccs` eo_pipe collections now are; bare data and plot file names prefixed
with `OUT` (`output/notebook_files/`). The data files the notebooks read were copied there
from `Camera/Run7/` (and `Camera/RunInfo/`), whose originals stay until the rerun check. Not
rerun.
