---
study: slew_iq
topic: aos
status: answered
question: What image-quality cost does the v23 LUT error put on the first science visit after each slew, from the ΔLUT change between consecutive visits?
answer: Median AOS FWHM of the LUT error per slew 0.012 arcsec (v23post), 90th percentile 0.035, 2% above 0.1; about 0.005 arcsec per deg of sqrt(ΔEl² + ΔRot²); delivered-FWHM cost median 0.0001 arcsec. Elevation visit pairs confirm the prediction.
uses:
  fitted_smatrix: sparse_with22@20261114
  value_added: v1@snapshots/20261214
  visit_pairs_lut: v23post-cells-extrap140@20261217, v23post-wf10_8@20261216
started: 2026-12-17
---

# `slew_iq`

## Question

What image-quality cost does the v23 LUT error put on the first science visit after each slew, from the ΔLUT change between consecutive visits?

## Current answer

Small for most slews. With the `v23post-cells-extrap140` ΔLUT, the LUT error over a slew to
the next science visit (start-to-start under 10 min) has a median AOS FWHM of 0.012 ± 0.002
arcsec in v23post and 0.009 ± 0.001 arcsec in v23pre. The 90th percentile is 0.035 and
0.026 arcsec, and 2% of slews exceed 0.1 arcsec.

It grows about linearly with sqrt(ΔEl² + ΔRot²), to about 0.15 arcsec at 30 deg. Most slews
are dithers of about 2.5 deg. Against the measured PSF FWHM (median 1.0 arcsec) it costs a
median 0.0001 arcsec of delivered FWHM, 0.0006 at the 90th percentile.

The visit pairs confirm it: for elevation pairs, the predicted ΔAOS FWHM equals the part of
the measured change it explains, from 0.017 arcsec at 2.5–5 deg to 0.092 arcsec at 20–30 deg.

## Log

### 2026-12-17 — summary page and combined check

`slew_iq.pdf` page 2 now summarizes v23post. It holds the ΔAOS FWHM vs. Δangle heat map, the
Δangle histogram (median 2.6 deg, 90th percentile 5.4 deg, 38,397 slews) and the check on
all visit pairs combined.

"Need" is now called "DOF correction required" in the PDF (Aaron). The check page explains
the measured and predicted curves.

All pairs combined, median AOS FWHM: sqrt(measured² − residual²) against predicted is 0.018
against 0.018 arcsec at 2.5–5 deg, 0.038 against 0.042 at 7.5–10 deg, and 0.090 against
0.092 at 20–30 deg.

### 2026-12-17 — analysis 1: ΔAOS FWHM per slew

Run `20261217_slew_iq` (`c877863`, `code/slew_iq.py`, `slew_iq.pdf`). The method is in the
code docstring. The ΔLUT is `visit_pairs_lut v23post-cells-extrap140@20261217`.

- δDOF = ΔLUT(El₂, Rot₂) − ΔLUT(El₁, Rot₁) between consecutive science visits within a night,
  over the 10 hexapod DOF.
- ΔAOS FWHM is the AOS FWHM of δDOF (new library `rubinwork.dof_fwhm`, the score's metric,
  equal to the earlier copies to 2e-16 arcsec).
- 33,500 (v23pre) and 38,397 (v23post) slews with visit starts under 10 min apart.

| epoch | median ΔAOS FWHM (arcsec) | 90th pct (arcsec) | 99th pct (arcsec) | > 0.1 arcsec (fraction of slews) | median Δangle (deg) |
|---|---|---|---|---|---|
| v23pre | 0.0094 ± 0.0009 | 0.026 ± 0.003 | 0.19 | 0.019 | 2.0 |
| v23post | 0.0120 ± 0.0015 | 0.035 ± 0.003 | 0.21 | 0.020 | 2.6 |

- **Errors:** from 100 ΔLUT draws, made in the fit's scaled basis. In native units the
  covariance is too ill-conditioned to draw from.
- **By hexapod:** the Camera part alone has a median of 0.017 arcsec (v23post) and the M2
  part alone 0.012; the two partly cancel. ΔAOS FWHM rises about linearly with Δangle, to
  about 0.15 arcsec at 30 deg.
- **Delivered cost:** visit 2's measured FWHM, median 1.0 arcsec, already includes the blur,
  so cost = FWHM − sqrt(FWHM² − ΔAOS²). Median 0.0001 arcsec, 90th percentile 0.0006 arcsec
  (v23post).
- **Check on the visit pairs** (`v23post-wf10_8`, 10/8 need), median AOS FWHM of the
  measured change in need and of it less the prediction:
  - elevation pairs: sqrt(measured² − residual²) = 0.018, 0.028, 0.037, 0.054, 0.090 arcsec
    against predicted 0.017, 0.028, 0.038, 0.051, 0.092 arcsec (Δangle 2.5–5 to 20–30 deg);
  - rotator pairs: predicted 0.067 arcsec against 0.052 arcsec explained at 10–15 deg,
    slightly high.

Figures: [ΔAOS FWHM vs. Δangle](figures/heatmap_d_aos_fwhm_vs_angle.png),
[check on the visit pairs](figures/check_visit_pairs.png).

### 2026-12-17 — started

Study created.
