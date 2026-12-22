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

CCDs: R22_S11, R13_S11, R41_S11, R30_S22, R31_S01, R33_S02. The saved PNGs are in
`output/notebook_pngs/`; `figures/` holds one gallery from each exposure.

## Log

### 2026-12-22 — moved from `~/notebooks/Commissioning/XTalk`

The notebooks date from 2025-07-19 and 2025-07-21. `from myutils import *` replaced by the
four names the notebooks use from it (`camera`, `det_nums`, `segments`,
`find_limits_above_threshold`). The first two cells run, and the calibration collection
still exists. The ISR and gallery cells were not rerun.
