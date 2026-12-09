---
study: ladder_slopes
topic: smatrix
status: active
question: Do the S-matrix test-block ladders, measured with d14s FAM double Zernikes and in-focus CWFS Zernikes, agree DOF by DOF with the fitted sparse_with22 sensitivity matrix?
answer: 'Yes for the hexapods and most bending modes, in both d14s (vs sparse_with22) and d13 (vs dense21): median full-covariance gain 1.07 and 1.02, with a per-ladder noise model (T614 OGK shape, ladder amplitude, drift modes) giving median chi2/dof 1.3 and 1.2. M1M3 B3, B6, B7 respond 1.5-1.85x the prediction in both processings, so it is not a fit-set effect. A Trim step d changes the wavefront by -S d.'
uses:
  fitted_smatrix: [dense21@20261114, sparse_with22@20261114]
  ogk_covariance: [d13-T614@20261209, d14s-T614@20261209]
  smatrix_ladders: [d13@20261206, d14s@20261206]
started: 2026-12-06
---

# `ladder_slopes`

> **Method:** [`method.md`](method.md) (data, slope fit, drift, figures)

## Question

Do the S-matrix test-block ladders, measured with d14s FAM double Zernikes and in-focus CWFS Zernikes, agree DOF by DOF with the fitted sparse_with22 sensitivity matrix?

## Current answer

**A Trim step δ changes the wavefront by −S·δ.** Every DOF group shows it; it is the Trim
sign convention (`value_added/docs/schema.md`), not a matrix error. "Predicted" below is
−S, and each processing is compared with the matrix made from its own Zernike fit set.
The tables leave out the three rotator-sweep ladders (see below).

Median weighted gain, the measured slope projected on the prediction over
|predicted|² (dimensionless). FAM double Zernikes, k ≤ 6, OCS, full covariance (GLS).

| DOF group | d14s vs sparse_with22 | d13 vs dense21 |
|---|---|---|
| M2 hexapod | 1.01 | 0.99 |
| camera hexapod | 0.99 | 0.99 |
| M2 bending | 1.07 | 1.00 |
| M1M3 bending | 1.23 | 1.10 |

- **M1M3 B3, B6 and B7 respond 1.5-1.85 times the prediction in both processings.**
  - d14s: 1.83, 1.55 and 1.55 (± 0.04). d13: 1.83, 1.60 and 1.64 (± 0.03) (median gain
    and median error, dimensionless).
  - Two non-sweep ladders per mode agree within 0.06-0.14.
  - So the excess is not how a fit set absorbs the Zernikes it does not fit. It is in the
    response itself: the bending amplitude actually achieved, or the mode shapes in the
    optical model.
- **d14s − d13 follows the fit-set difference.**
  - This is the measured slope difference on the 66 shared (k, j) terms, against the
    prediction −(sparse_with22 − dense21).
  - Over three decades, the terms predicted at more than 2× their error lie on the
    diagonal.
  - The leakage gain is 0.84 (median, dimensionless). chi2/dof is 1.85 against the
    predicted difference and 2.55 against zero (dof = n_terms). A pooled 66-term empirical
    inverse inflates chi2 by about 1.3.
- **The difference needs its own covariance.** The same donuts feed both processings, so
  their line-fit residuals correlate with a median coefficient of 0.53 (dimensionless,
  66 terms). Then var(d14s − d13) is 0.49 of var(d14s) + var(d13). With independent errors
  the difference would look about √2 less significant than it is. Here the difference
  covariance comes from the paired ladder residuals.
- **The ladder noise model is the T614 turbulence shape, scaled per ladder, plus a few
  drift modes.** The slope covariance of a ladder is s_L² · (C_OGK + C_excess) / Σ(x − x̄)².
  - C_OGK is the `ogk_covariance` d2 matrix: the turbulence correlation between terms.
  - s_L is the ladder's own whitened residual amplitude, relative to T614: 1.07/1.90/3.42
    for d14s and 1.15/2.16/6.08 for d13 (5th/50th/95th percentile, dimensionless). The
    T614 noise amplitude also changes by night (`aos/ogk_covariance`).
  - C_excess holds the 8 (d14s) or 10 (d13) directions in which the pooled residuals
    exceed white noise: time evolution over a ladder.
  - With it, measured − gain × predicted has chi2/dof 0.88/1.32/1.89 for d14s and
    0.84/1.15/1.89 for d13 (16th/50th/84th percentile, dof = n_terms − 1). Without
    C_excess the medians are 1.50 and 1.40.
  - The median GLS gain error is 0.048 (d14s) and 0.042 (d13), dimensionless.
  - A drift linear in time sits in the slope itself, since every ladder steps upward in
    time, so no residual-based model includes it.
- **Few single-term outliers.** Outliers are |pull| > 5, pull = (measured − predicted) /
  √(error² + (0.1 · predicted)²). With the empirical error (`method.md`) there are 32 of
  7290 d14s terms and 62 of 10206 d13 terms (non-sweep ladders). Three kinds:
  - M1M3 B3, B6, B7: the 1.6-1.8× amplitude excess on their largest terms (most of the
    d13 count);
  - DZ(1,4) and DZ(3,4) with almost zero prediction, in M2 rx/ry (20250813), M2 B1, B11 and
    the 20250424 M2 B16-B20 run. These are defocus that is constant or linear in field y,
    as focus and focal-plane-tilt drift would give; up to 24.5 µm/deg for M2 rx
    (DZ(1,4), pull 9);
  - small residuals of the M2 dz + camera dz `z11_sensitivity` ladder 20250513_539, and
    in d13 only, camera ry 20250421_355 DZ(4,11), DZ(6,11).
- **Three ladders are rotator sweeps: drop them.** 20250511_744 (M2 dz) and
  20250527_1000 and _1027 (M1M3 B6, B7) sweep the rotator from −74 to +79 deg while
  stepping. A static wavefront rotates with x in either frame, so their slopes are biased.
  For B7 the gain is 1.13 in OCS and −1.13 in CCS.
  - The camera hexapod LUT moves 1.9 mm in x during them, and the hexapod really moves.
    The motion is compensation: fitted against −S·ΔLUT the residuals give a gain of 0.05-0.2.
- **The corner sensors agree:** the in-focus CWFS per-corner slopes give a median gain of
  1.09 for d14s.
- **Frame and centering do not matter.** Outside the sweeps, OCS against CCS and direct
  against per-star centering change the gain by under 0.01 for almost every ladder.
- **Drift is minor.** The intercept differences of 49 shared-baseline ladder pairs, as a
  slope bias, are about a third of the measured − predicted RMS.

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

### 2026-12-06 — d13, full covariance, d14s − d13 difference

- **New products.**
  - `psd_covariance` d14s-T614 and d13-T614 @20261206: positive-definite
    fam_covariance and cwfs_covariance matrices. The source matrices are far from
    positive definite: the smallest correlation eigenvalue is −2.0 for d14s and −4.5 for
    d13 (fam d2 OCS), with 19 and 41 negative eigenvalues.
  - `ogk` is the orthogonalized Gnanadesikan-Kettenring estimate of the same samples.
    It is positive definite (smallest correlation eigenvalue 0.10-0.24) and its variances
    are 1.0-1.15× nMAD². `higham` is the nearest-correlation repair of the source matrix;
    it moves some correlations by more than 1.
  - Rejected: MCD gives variances 0.73-0.76× nMAD²; the plain sample covariance gives
    1.3-3.3×, from heavy tails.
  - `smatrix_ladders` d13@20261206 (danish_1_3@20261028b): 450 triplets used.
- **The three rotator-sweep ladders** carried the three largest residual modes:
  DZ(2,4), (3,4) and (1,7), at 37-85× the OGK noise. They are now flagged
  (rotator span > 10 deg) and left out of the noise estimate and the tables.
- **Correction to the first pass.** The d14s gain of 0.93 against dense21 for B6 and B7
  compared the sparse data with the wrong fit set. d13 against dense21 gives 1.68.
- Run `20261206_slopes_d14s_d13`: `ladder_slopes.pdf` (26 pages, overview and difference
  first), per-processing ladder, term and DOF tables, `difference_d14s_d13.parquet`.

![d14s - d13](figures/difference_d14s_d13.png)

Next:
- If the difference is to be used elsewhere, add a d14s − d13 covariance from paired
  T614 triplets to `psd_covariance`.
- Check M1M3 B3, B6 and B7: achieved bending amplitude (M1M3 force telemetry) against
  commanded.

### 2026-12-08 — empirical errors, outliers, every ladder

- The formal slope error, the T614 d2 sigma over √Σ(x − x̄)², was 1.56× too small
  (median over terms) and ladder dependent. It is now σ_t · c_L / √Σ(x − x̄)², from the
  ladders' own leverage-corrected residuals (`method.md`). The pull then has nMAD 1.12
  (dimensionless, d14s). The diagonal gains, the summary scatters and the 2×-error cut
  use it; the GLS fits are unchanged.
- Outliers flagged at |pull| > 5 with a 10% model floor: 32 d14s and 62 d13 FAM terms,
  25 and 36 CWFS terms. See Current answer; tables `outliers_{proc}.parquet`,
  `outliers_cwfs_{proc}.parquet`.
- The CWFS page has the linear/symlog pair of the FAM summary scatter.
- `ladder_dz_d14s.pdf` and `ladder_dz_d13.pdf`: the outlier list, then DZ vs x for every
  ladder (81 non-sweep plus 3 sweeps; no M1M3 B13 ladder).
- Run `20261208_slopes_d14s_d13`.

### 2026-12-09 — full-covariance noise model per ladder

- `psd_covariance` is now `ogk_covariance` (5-pass OGK, builds 20261209).
- GLS slope covariance per ladder: s_L² (C_OGK + C_excess) / Σ(x − x̄)². It replaces one
  scale of about 2.1 per processing. Median chi2/dof is 1.32 (d14s) and 1.15 (d13), with
  a narrower spread than with one scale: 16th-84th percentile 0.88-1.89, against
  0.52-2.11.
- OGK correlation with per-term empirical amplitudes was tried and dropped: median
  chi2/dof 1.99 and 2.37. The ladder residuals have correlated directions that T614 lacks.
- Gains barely move: median 1.072 (d14s) and 1.022 (d13).
- Run `20261209_slopes_d14s_d13`.
