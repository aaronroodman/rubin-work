---
study: eo_tma_vs_run7
topic: camera
status: parked
question: Do the LSSTCam EO results on the TMA match the Run 7 EO results, and what are the bad read-noise amplifiers?
answer: "Notebooks only: eo_pipe results for LSSTCam on the TMA merged with the Run 7 EO table (E1110, E1363, E1880, E2025, E2233), the bad read-noise amplifiers, and a by-hand read-noise and bias look at the two bad channels on raws."
uses: {}
started: 2026-12-22
---

# `eo_tma_vs_run7`

## Question

Do the LSSTCam EO results on the TMA match the Run 7 EO results, and what are the bad read-noise amplifiers?

## Current answer

Notebooks only: eo_pipe results for LSSTCam on the TMA merged with the Run 7 EO table (E1110, E1363, E1880, E2025, E2233), the bad read-noise amplifiers, and a by-hand read-noise and bias look at the two bad channels on raws.

| notebook | content |
|---|---|
| `eo_pipe-part1.ipynb` | on-TMA eo_pipe results merged with the Run 7 table `eopipe_data_allbseqptc.parquet` (copied into `output/notebook_files/`), bad read-noise amplifiers |
| `lsstcam_badampstudy_part1.ipynb` | the two bad channels in commissioning, read noise and bias level by hand on raws |

## Log

### 2026-12-22 — started

Moved from `~/notebooks/Commissioning/CameraOptimization/` on 2026-12-22. `from myutils import *` is replaced by imports from `rubinwork.camera_eo`; files the notebooks cache or write now sit under `output/notebook_files/` (an `OUT` prefix), laid out as in the old directory. The import cells run; the analysis cells were not rerun.

Butler check 2026-12-22: E1880 (65 chained collections) and E3380 (32) are in `/repo/main`, not in the `/repo/embargo` / `/repo/embargo_new` the notebook names, so a rerun needs `repo='/repo/main'`. The run `20250415_276..320` / w_2025_15 was not found in any of the three repos. `lsstcam_badampstudy_part1` reads only `LSSTCam/raw/all`, which exists.

Rerun check against today's Butler: todo item 16 in `notes/todos/todo-ideas.md`.
`/repo/embargo_new` changed to `/repo/main` in the notebooks, where the eo_pipe collections now are.
