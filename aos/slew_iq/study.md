---
study: slew_iq
topic: aos
status: answered
question: What image-quality cost does the v23 LUT error put on the first science visit after each slew, from the ΔLUT change between consecutive visits?
answer: Median AOS FWHM of the LUT error per slew 0.012 arcsec (v23post), 90th percentile 0.035, 2% above 0.1; about 0.005 arcsec per deg of sqrt(ΔEl² + ΔRot²); delivered-FWHM cost median 0.0001 arcsec. Beyond prediction and time-matched noise, a fudge factor of 0.0056 arcsec/deg × |ΔEl| describes elevation pairs; one linear in elevation fits worse.
uses:
  fitted_smatrix: sparse_with22@20261114
  value_added: v1@snapshots/20261214, v1@snapshots/20261217b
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

The measured change is more than the prediction plus a noise matched in lower elevation and
time between visits. A fudge factor X, added in quadrature, describes the rest:
X = 0.0056 arcsec/deg × |ΔEl| (elevation pairs), 0.0044 arcsec/deg × |ΔRot| (rotator pairs).
A fudge factor linear in elevation fits worse: the binned rms of (model − measured) is
0.019 arcsec, against 0.007 for the angle fudge and 0.025 with none. The measured change
also grows with the time between visits, from 0.074 to 0.114 arcsec over 0–1 to 4–5 min at
2.5–5 deg |ΔEl|.

## Log

### 2026-12-18 — analysis 3: fudge factors, and time between visits

Aaron's question: is the elevation-pair extra a low-elevation effect (air currents in the TMA
tube) rather than a slew-size effect? `18e36d4`, run `20261218_slew_iq` (rerun).

- **Noise matched in time.** The measured change grows with the time between visits at fixed
  angle: elevation pairs at 2.5–5 deg |ΔEl|, median AOS FWHM 0.074 arcsec at 0–1 min to
  0.114 arcsec at 4–5 min; rotator pairs 0.077 to 0.114 arcsec. Large-angle pairs are
  farther apart in time (median 3.7–3.9 min above 10 deg |ΔEl|, against 2.1 min at 2.5–5
  deg). The noise drawn from small-angle pairs is now matched in lower elevation (5 deg
  cells) and time between visits (0.5 min cells). The fudge factor X drops from 0.0078 to
  0.0056 arcsec/deg (elevation pairs) and from 0.0056 to 0.0044 arcsec/deg (rotator pairs).
  At 15–30 deg |ΔEl| the change does not depend on time (0.18–0.19 arcsec at every time).
- **Elevation fudge.** Fitted to the elevation-pair medians in |ΔEl| × lower-El bins, in
  quadrature: angle fudge 0.0064 arcsec/deg × |ΔEl|; elevation fudge
  max(0, 0.108 − 0.0010 × El) arcsec. Rms of (model − measured) over the bins: 0.025
  arcsec with no fudge, 0.0072 with the angle fudge, 0.019 with the elevation fudge. At
  fixed lower El, X grows with |ΔEl| (45–55 deg: 0, 0.026, 0.047, 0.074, 0.110 arcsec for
  the bins from 2.5 to 30 deg). At fixed |ΔEl| it depends weakly on El. Worse wavefront at
  low El is real, but it is already in the noise term: prediction + noise is 0.116 arcsec at
  El 25–35 deg against 0.097 at 65–85 deg.
- New pages: the change against time between visits (page 9), and the fudge-factor page
  (page 11). The decomposition pages now call X a fudge factor, a description of the data
  and not a model of its cause.

### 2026-12-18 — decomposition pages in the PDF

`slew_iq.pdf` (run `20261218_slew_iq`, `712eec0`) now ends with two pages: "What the ΔLUT
does not predict" and the decomposition plot.

- measured² ≈ N² + predicted² + X², with N about 0.09 arcsec.
- X is fit as k × |Δangle| through the origin: k = 0.0078 arcsec/deg (elevation pairs) and
  0.0056 (rotator pairs).
- The per-night slopes and their shuffled null are shown on the same page.
- The computation moved into `slew_iq.extra_table`; `extra_component.py` now calls it.

### 2026-12-18 — analysis 2: the slew change the ΔLUT does not predict

Aaron asked why the measured change in DOF correction required (blue) and the predicted
δDOF (red) differ by a near-constant 0.075 arcsec, not in quadrature. Runs
`20261218_quadrature_check` and `20261218_extra_component` (`quadrature_check.py`,
`extra_component.py`). All numbers are medians of AOS FWHM over v23post visit pairs.

**Constant noise plus the prediction is not enough.** Each pair's prediction plus the
measured − predicted vector of a random small-angle pair (< 5 deg) at the same elevation
gives:

| elevation pairs, 10/8 | measured (arcsec) | prediction + noise (arcsec) |
|---|---|---|
| 10–15 deg | 0.143 | 0.108 |
| 15–30 deg | 0.184 | 0.129 |

The missing part is 0.093 and 0.131 arcsec in quadrature, about 0.007–0.009 arcsec per deg.
Rotator pairs need about 0.005 arcsec per deg. The prediction itself is about 0.005 arcsec
per deg.

**Ruled out:**
- Mirror bending aliasing into 10/8: the 22/12 hexapod part gives the same (0.140 against
  0.107 arcsec at 10–15 deg).
- A consistent El-dependent error in the ΔLUT: a median residual slope per El band adds
  0.001 arcsec.
- Slew-direction hysteresis: per El band and direction, also 0.001 arcsec.
- Mean squares are not usable: outlier pairs dominate them (rms 0.2–0.34 arcsec against
  medians of 0.09–0.18). The cross term ⟨measured − predicted, predicted⟩ is about 0, and
  the slope of the measured wavefront change on the predicted one is 0.87–0.95.

**Part of it changes from night to night.** A median residual slope per night and El band
recovers 0.128 arcsec at 10–15 deg, against 0.113 with shuffled night labels. That is about
40% of the missing variance (0.40–0.51 for elevation pairs, 0.23–0.53 for rotator pairs).
The rest varies within a night.

**Conclusion.** measured² ≈ N² + predicted² + X². N is about 0.09 arcsec, constant: noise
and turbulence at both visits. X is a per-slew part with zero mean that grows with the
angle: about 0.008 arcsec per deg for elevation pairs, about 40% of it night to night. No
LUT can remove X. The near-constant blue − red difference is how these combine out to
about 15 deg; beyond that it grows (0.098, 0.114 arcsec).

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
