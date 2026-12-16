---
study: dlut_fit_method
topic: aos
status: active
question: Which way of fitting the hexapod ΔLUT to the visit pairs leaves the least wavefront (AOS FWHM) per rotator and elevation band?
answer: 'No method reaches the model floor: median AOS FWHM left 0.059 arcsec (joint wavefront 10/8), 0.064 (current per-axis), 0.069 (two-step); 0.04-0.10 arcsec left within rotator bands at 30-40 deg against a 0.005-0.045 arcsec floor.'
uses:
  bounce_aba: d14s-batoid-22_12@20261206
  fitted_smatrix: sparse_with22@20261114
  visit_pairs_lut: v23post-2step@20261216, v23post-el10_10-rot5_5@20261216, v23post-el10_8-rot5_5@20261216, v23post-el22_12-rot5_5@20261216, v23post-wf10_8@20261216
started: 2026-12-16
---

# `dlut_fit_method`

## Question

Which way of fitting the hexapod ΔLUT to the visit pairs leaves the least wavefront (AOS FWHM) per rotator and elevation band?

## Current answer

No fit method yet reaches what the model form allows. Median AOS FWHM left over all scored
points: 0.059 arcsec for the joint wavefront fit (10/8), 0.064 for the current per-axis fit
(22/12 elevation, Camera 5/5 rotator), 0.065 for 10/8 + 5/5, 0.069 for the two-step fit
(Camera 5/5, then M2 elevation-linear); 0.141 needed. Within rotator bands the elevation
pairs keep 0.04-0.10 arcsec at 30-40 deg for every method, against a floor of 0.005-0.045
arcsec for an elevation-only M2 with a free Camera.

## Log

### 2026-12-16 — analysis 2: more M2 terms in the two-step fit

Two-step ΔLUT with more M2 elevation terms (run `20261216_m2_terms`, `m2_terms.py`): the
Camera ΔLUT of `v23post-2step` kept, M2 refit to the stored step-2 data.

| option | median AOS FWHM left (arcsec) | elevation pairs, all rotator, at 30 / 40 deg |
|---|---|---|
| current per-axis (22/12 + 5/5) | 0.064 | 0.018 / 0.022 |
| two-step, M2 linear | 0.069 | 0.049 / 0.034 |
| two-step, M2 dz cubic, others linear | 0.069 | 0.049 / 0.034 |
| two-step, M2 quadratic | 0.068 | 0.037 / 0.034 |
| two-step, M2 quartic | 0.068 | 0.036 / 0.035 |

The M2 dz explanation is rejected: a cubic M2 dz changes nothing. The loss is the method:
one pass of Camera then M2 is not the least-squares answer when the Camera and M2
wavefronts overlap, because the Camera never re-adjusts to the M2 correction.

Next:
- Iterate the two steps (Camera, M2, Camera, ...) on the stored recoveries; the projections
  Π_cam(M2 change) and Π_M2(Camera change) are fixed linear maps, so no new pair recovery.

### 2026-12-16 — analysis 1: four ΔLUT fit methods scored

Moved the ΔLUT method scoring here from the AOS LUT deck (`59f1399`): `mode_iq.py`,
`score.py`, `evaluate.py`. Runs `20261216_mode_iq` and `20261216_evaluation`
(`dlut_fit_method_evaluation.pdf`, `score.csv`).

Score: AOS FWHM left after each candidate ΔLUT, measured against the 10/8 needed DOF of
every pair (`visit_pairs_lut v23post-wf10_8`), measurement and prediction binned and
chained the same way. Elevation pairs per rotator band at 30, 40, 50, 60 deg; rotator
pairs per elevation band at -60, -30, +30, +60 deg.

| candidate (visit_pairs_lut, build 20261216) | median left (arcsec) |
|---|---|
| v23post-el22_12-rot5_5: per axis, 22/12 elevation, Camera 5/5 rotator | 0.064 |
| v23post-el10_8-rot5_5: per axis, 10/8 elevation | 0.065 |
| v23post-wf10_8: joint fit to the 8-mode wavefront, ridge on dropped modes | 0.059 |
| v23post-2step: Camera 5/5 fit, then M2 elevation-linear to the remainder | 0.069 |

- Floor with an elevation-only M2 and a free Camera at each point: 0.005-0.045 arcsec
  (elevation pairs per rotator band), 0.03-0.14 (rotator pairs at ±60 deg). The model form
  is not the limit; the Camera polynomial or the fit weighting is.
- The joint fit's M2 / Camera split along near-degenerate directions is set by the ridge,
  not the data; its DOF curves look odd though the wavefront is as good.
- Two-step: M2 coefficients consistent with zero except a small M2 rx slope; Cam dz takes
  the focus (linear El term 8.3 against 3.8 µm/deg); the Cam dz rotator slope is 0.023 ±
  0.032 µm/deg. Elevation pairs averaged over rotator leave 0.017-0.049 arcsec, against
  0.004-0.022 for the per-axis fit: likely the curved M2 dz / Cam dz focus mode, which an
  elevation-linear M2 cannot follow.
- In 10/8 the rotator pairs carry 1.5-3 arcsec of M2 motion that the Camera cancels, and
  Cam dz to +300 µm at ±80 deg rotator.

Next:
- Two-step with M2 elevation quadratic or cubic, to test the M2 dz explanation.
- Fit the polynomial to binned cell values in wavefront space, each cell weighted equally.

### 2026-12-16 — started

Study created.
