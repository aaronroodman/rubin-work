---
study: cbp_crosstalk
topic: camera
status: parked
question: What crosstalk do single CBP spots produce on LSSTCam CCDs, using the crosstalkGen.20250627a calibration?
answer: Image galleries only. ISR without crosstalk correction, then per-amplifier cutouts around each CBP spot, for 6 CCDs in exposures 2025051100239 and 2025051800726. No crosstalk coefficients were fit here.
uses: {}
started: 2025-07-19
---

# `cbp_crosstalk`

## Question

What crosstalk do single CBP (Collimated Beam Projector) spots produce on LSSTCam CCDs,
using the crosstalkGen.20250627a calibration
(`u/czw/DM-51599/cbp_crosstalk/crosstalkGen.20250627a` in `/repo/main`)?

## Current answer

Image galleries only. The notebooks run ISR with crosstalk correction off, find each CBP
spot, and show cutouts at the same position in every amplifier, so the crosstalk images
can be seen. No coefficients were fit.

- `notebooks/xtalk_cbp4-part2.ipynb`: exposure 2025051800726, several spots per CCD.
- `notebooks/xtalk_cbp1-part1.ipynb`: exposure 2025051100239, one spot per CCD.

CCDs: R22_S11, R13_S11, R41_S11, R30_S22, R31_S01, R33_S02.

`notebooks/cbp_mask/` holds the earlier CBP mask design, made for Elana in February
2025: candidate spot positions in focal-plane mm and CBP coordinates. `cbp_crosstalk.ipynb`
starts from `LSSTCam_four_per_detector_crosstalk-20250227.csv` (focal-plane x, y in mm)
and writes `LSSTCAM_one_per_amplifier_crosstalk.csv` (one spot per amplifier, with
CCD, amplifier and CBP positions) and `cbp_minxtalkdist.png`. `cbp_ct-20250225.ipynb` reads
`LSSTCam_four_per_CCD.csv`. Neither notebook writes the two four-per input files. The saved PNGs are in
`output/notebook_pngs/`; `figures/` holds one gallery from each exposure.

## Log

### 2026-12-22 — moved from `~/notebooks/Commissioning/XTalk`

The notebooks date from 2025-07-19 and 2025-07-21. `from myutils import *` replaced by the
four names the notebooks use from it (`camera`, `det_nums`, `segments`,
`find_limits_above_threshold`). The first two cells run, and the calibration collection
still exists. The ISR and gallery cells were not rerun.

### 2026-12-22 — CBP mask design added

Moved from `~/notebooks/CBP/`: the two February 2025 mask notebooks and their CSV and PNG
files, kept together in `notebooks/cbp_mask/` because the notebooks read them by relative
path. `cbp_crosstalk.ipynb` now imports `LsstCameraTransforms` from `lsst.obs.lsst`; the
local copy it used differed only in docstrings. Its import and CSV-read cells run; the
rest was not rerun.


Rerun check against today's Butler: todo item 16 in `notes/todos/todo-ideas.md`.
