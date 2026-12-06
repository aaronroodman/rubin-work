---
study: ladder_slopes
topic: smatrix
status: active
question: Do the S-matrix test-block ladders, measured with d14s FAM double Zernikes and in-focus CWFS Zernikes, agree DOF by DOF with the fitted sparse_with22 sensitivity matrix?
answer: 'Yes for the hexapods and most M2 bending modes (gain 0.95-1.06, cosine 0.95-0.99); M1M3 bending responds 1.22x the prediction (median), with B3, B6, B7 at 1.6-1.85x. A Trim step d changes the wavefront by -S d.'
uses:
  fitted_smatrix: [dense21@20261114, sparse_with22@20261114]
  smatrix_ladders: d14s@20261206
started: 2026-12-06
---

# `ladder_slopes`

> **Method:** [`method.md`](method.md) (data, slope fit, drift, figures)

## Question

Do the S-matrix test-block ladders, measured with d14s FAM double Zernikes and in-focus CWFS Zernikes, agree DOF by DOF with the fitted sparse_with22 sensitivity matrix?

## Current answer

**A Trim step δ changes the wavefront by −S·δ.** Every DOF group shows it, so it is the
Trim sign convention (`value_added/docs/schema.md`: the optical state is Trim − Deviation),
not a matrix error. Below, "predicted" means −S.

With that sign, the fitted `sparse_with22` matrix matches the measured slopes. Over 84
ladders (FAM double Zernikes, k ≤ 6, OCS):

- the median weighted gain is **1.07** (16th-84th percentile 0.95-1.30);
- the median cosine is **0.96**.

Here gain is the measured slope projected on the predicted one, over |predicted|²
(dimensionless).

| DOF group | ladders | median gain | median cosine |
|---|---|---|---|
| M2 hexapod | 11 | 0.96 | 0.98 |
| camera hexapod | 9 | 0.99 | 0.98 |
| M2 bending | 30 | 1.08 | 0.95 |
| M1M3 bending | 34 | 1.22 | 0.84 |

- **M1M3 B3, B6 and B7** measure 1.83, 1.63 and 1.62 times the prediction (median gain,
  dimensionless). Each has 2-3 ladders that agree.
  - B3 is high against all three matrices: `dense21` gives 1.78 and v13 1.69.
  - B6 and B7 are about 0.93 against `dense21`. So `sparse_with22` underpredicts these two
    modes and `dense21` does not.
- **M1M3 B14-B20 and M2 B16-B18** have weak k ≤ 6 signal: predicted S/N 7-23
  (dimensionless). Their cosines are 0.25-0.7.
- **The other matrices fit worse.** The median gain is 0.87 for `dense21` and 0.66 for
  v13. Both underpredict the bending modes; the v13 gain is negative for M2 B10, B11,
  B14 and B15.
- **The corner sensors agree.** The in-focus CWFS per-corner slopes give a median gain of
  1.09 over 82 ladders.
- **Neither the frame nor centering matters.** The rotator moves up to 5.2 deg in a
  ladder. Even so, fitting in CCS with the prediction rotated, or subtracting each star's
  ladder mean first, changes the gain by under 0.01 for almost every ladder.
- **Drift is a minor part of the residual.** 49 pairs of consecutive same-night ladders
  share a baseline Trim, covering 65 ladders. Their intercept differences give a drift
  rate. As a slope bias, its RMS over the terms is about a third of the measured − predicted
  RMS.
- **The noise is about 1.5 times the d2 estimate.** The line fits have median
  chi2/dof 2.15, with dof = n_triplets − 2. So the true per-triplet noise is 1.47× the
  `fam_covariance` d2 sigma in amplitude. Repeat ladders of one DOF differ by
  chi2/dof 5.2, with dof = 90 terms. That is more than noise, so it is drift and
  elevation.

![Summary scatter](figures/summary_scatter.png)

## Log

### 2026-12-06 — started

Study created; the plan is in `method.md`. Ladder survey with the 2026 range added: 89
ladders, 484 triplets. The 2026 blocks are ladders (9 of 9 triplets), all in d14-sparse.
All 89 ladders step upward in time, so drift cannot be separated from the slope. Over a
ladder the hexapod LUT moves by a median of 10.5 µm (camera dx), 31 µm (camera dy) and
6.8 µm (camera dz). It is left in, since it compensates flexure. fam_tables `alt` is
radians.

### 2026-12-06 — product built, first comparison

- **Product.** Built `smatrix_ladders` d14s@20261206: 90 ladders, 489 triplets, 451 used.
  Six ladders have no usable triplet. Four are not in fam_tables: 20250511_704 and _731,
  20250512_585, 20250527_990. Two fail `visit_quality_pass`: 20250809_79 and
  20260522_230.
- **Ladders added or corrected.**
  - The camera dz ladder (20250421 seq 295-309) is added.
  - `z11_sensitivity` (20250513_539) steps M2 dz +1250 µm and camera dz −1250 µm
    together. Its prediction uses the regressed dTrim_i/dx of every DOF.
- **Sign.** The measured gain was −1 in every DOF group; it is +1.07 against −S. The
  camera dz ladder shows it directly: DZ(1,4) is +0.0158 µm per µm of Trim, against
  −0.0159 µm/µm in S.
- Run `20261206_slopes`: `ladder_slopes.pdf` (10 pages) and the per-ladder, per-term and
  per-DOF tables.

![Gain per ladder](figures/gain_per_ladder.png)

Next:
- Check whether the M1M3 B3 excess is an applied-force scale (bending-mode amplitude
  achieved against commanded) rather than an optics error.
- Inflate the slope errors by the measured 1.47 before quoting gain errors.
