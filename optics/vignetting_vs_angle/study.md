---
study: vignetting_vs_angle
topic: optics
status: done
question: What is the Rubin vignetting fraction as a function of field angle, as used to correct guide-star fluxes?
answer: "A batoid-traced surviving-ray-fraction curve from 0 to 2.02 deg field angle (LSST_r.yaml, 622 nm), falling to half the on-axis value by about 1.9 deg. The committed rubinwork/vignetting_vs_angle.npz reproduces this study's regenerated curve to 0.0 (dimensionless, max |difference| in surviving-ray fraction)."
uses: {}  # no rubin-work products; batoid ray trace only
started: 2026-12-20
---

# `vignetting_vs_angle`

## Question

What is the Rubin vignetting fraction as a function of field angle, as used to correct guide-star fluxes?

## Current answer

Batoid ray tracing of `LSST_r.yaml` at 622 nm gives the fraction of a
300x300 pupil-filling ray grid that survives to the detector, as a function
of field angle along +x, 0 to 2.02 deg in 0.01 deg steps, normalized to 1 at
theta = 0. The curve is flat (vignetting loss under 0.1%, dimensionless) out
to about 1.6 deg, then falls steeply toward the field edge. This is the curve
`rubinwork.guider_catalog` reads (via
`VignettingCorrection.from_npz_file(rubinwork/vignetting_vs_angle.npz)`,
keys `theta`, `vignetting`) to correct guide-star fluxes for vignetting.

Regenerating the curve in this study and comparing it to the committed copy
gives a max |difference| of **0.0 (dimensionless, surviving-ray fraction)**
over the shared field-angle grid — the committed `.npz` is reproduced exactly.

## Log

### 2026-12-20 — moved in from ~/notebooks/Commissioning/WCS, converted and run

Moved in from `~/notebooks/Commissioning/WCS/Vignetting-study.ipynb` (copied
with outputs to `notebooks/vignetting_study.ipynb`). Converted to
`code/vignetting_vs_angle.py`: traces the survival fraction vs field angle,
writes `vignetting_vs_angle.npz` into the run directory (never overwriting the
committed copy at `rubinwork/vignetting_vs_angle.npz`), and prints/plots the
max |difference| against it.

Ran `python optics/vignetting_vs_angle/code/vignetting_vs_angle.py` (12.5 min
wall clock on this 1-CPU node, mostly batoid ray tracing). Output:
`output/20261220_vignetting_vs_angle/` — `vignetting_vs_angle.npz` and
`vignetting_vs_angle.pdf` (summary page, full-range plot, field-edge zoom).
Max |difference| vs the committed copy: 0.0 (dimensionless) — confirms the
committed `rubinwork/vignetting_vs_angle.npz` came from this same batoid
computation. Figures: `figures/optics_vignetting_full_range.png`,
`figures/optics_vignetting_edge_zoom.png`.

Also copied, as a separate record/tool (not part of this study's analysis):
`~/notebooks/PSF/LSST perturbations.ipynb` to
`optics/notebooks/lsst_perturbations.ipynb` — an interactive batoid widget
(spot/wavefront/FFT/Huygens PSF vs rigid-body DOF perturbations), indexed in
`optics/README.md`.
