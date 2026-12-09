---
study: ogk_covariance
topic: aos
status: active
question: How is the positive-definite OGK covariance of the T614 FAM double-Zernike and CWFS Zernike noise formed, and is it a calibrated weight for generalized least-squares fits, for d14s and d13?
answer: 'OGK, run for 5 passes, gives a positive-definite, robust covariance whose shape is calibrated: whitened T614 samples have a white spectrum. Its amplitude is not fixed: the per-night noise power varies about 4x (10th-90th pct), so a fit must scale it from its own residuals, per night or per ladder.'
uses:
  cwfs_covariance: d13-T614@20261206, d14s-T614@20261206
  fam_covariance: d13-T614@20261204, d14s-T614@20261204
  ogk_covariance: d13-T614@20261209, d14s-T614@20261209
started: 2026-12-09
---

# `ogk_covariance`

## Question

How is the positive-definite OGK covariance of the T614 FAM double-Zernike and CWFS Zernike noise formed, and is it a calibrated weight for generalized least-squares fits, for d14s and d13?

## Current answer

How the matrix is formed, and why each step: `method.md`; the same at a basic level, with the data, in `ogk_primer.pdf` (`code/ogk_primer.py`). Numbers are for FAM DZ second
differences (d2), OCS, unless stated.

- **The pairwise robust matrices cannot weight a fit.** Their smallest correlation
  eigenvalue is −2.03 (d14s, 90 terms) and −4.47 (d13, 126 terms), dimensionless.
- **OGK is positive definite and keeps the robust scale.** Its variances are 1.12× and
  1.11× the pairwise nMAD² (median over terms).
- **One OGK pass is not enough.** It overestimates the weakest noise directions. On
  robust whitening the smallest eigenvalue is 0.25, below the white-noise lower edge of
  0.50 (d14s). After 5 passes it is 0.73, and the whole spectrum lies inside the white
  range. On Gaussian simulations Stein's loss falls from 12.8 to 7.2 (0 = exact; sample
  covariance 4.4). The product uses 5 passes.
- **Split halves.** An estimated matrix scores new data high even when it is right: the
  Gaussian null gives 1.19 (d14s) and 1.36 (d13), median chi2 over its expectation.
  - A random split gives 1.36 and 1.43, 1.14× and 1.05× the null: the estimator is
    slightly optimistic out of sample.
  - Splitting by blocks of nights gives 1.63 and 2.16: the noise changes between nights.
- **The amplitude is a property of the night.**
  - The per-night median of xᵀC⁻¹x/p spans 0.53-2.36 (10th-90th percentile over 33
    nights, d14s, intra-minus-extra, dimensionless).
  - Within a night, over that night's median, it spans 0.71-1.46 (16th-84th percentile;
    Gaussian 0.85-1.15).
  - Donut blur explains little of it: Spearman rho 0.21 (d14s), 0.25 (d13).
- **d13 dense is noisier than d14s sparse** on the 66 shared terms: σ ratio 1.33
  (median, dimensionless).
- **How to use it.** Take the OGK shape from the product and scale it from the fit's own
  residuals, per night or per ladder. `smatrix/ladder_slopes` does this.

![Iteration](figures/ogk_iterations.png)

![Toy](figures/ogk_toy.png)

## Log

### 2026-12-09 — started

Study created.

### 2026-12-09 — product renamed, iterated OGK, calibration

- `psd_covariance` renamed `ogk_covariance`, builds d14s-T614 and d13-T614 @20261209:
  5-pass OGK (`ogk_iter`), a validation table (split halves with a Gaussian null, the
  per-sample chi2 spread, the whitened spectrum), and Higham kept for comparison only.
- One-pass OGK left the weakest directions too noisy (robust whitened smallest eigenvalue
  0.25 against a white-noise edge of 0.50); five passes fix it (0.73).
- The T614 noise amplitude changes by night, not much within a night.
- Run `20261209_ogk_t614`: `ogk_covariance.pdf`, `calibration.parquet`,
  `heteroscedastic.parquet`.

### 2026-12-09 — primer

- `ogk_primer.pdf` (run `20261209_primer`, CCS, d2), nine pages:
  - robust spread;
  - the GK sum/difference identity on DZ(2,7) and DZ(3,8), the most correlated pair
    (correlation 0.94, dimensionless);
  - why the pairwise table fails;
  - the OGK rotation;
  - the diagonal before and after OGK, and against covM86;
  - FAM k = 1 against the CWFS;
  - d14s against d13;
  - readiness.
- OGK raises each term's sigma by a median 1.041 over the pairwise nMAD (5 passes; 1
  pass gives 1.025).
- covM86's common-to-corners sigma is 0.77-1.36 times the FAM DZ(1, j) OGK sigma on the
  13 shared Noll terms (dimensionless).
- FAM DZ(1, j) sigma, relative to the CWFS Z_j OGK sigma:
  - against the mean per-corner sigma: 0.59 (d14s), 0.52 (d13);
  - against the between-corner common part: 0.75 and 0.72.
  - The common part also holds the rotationally symmetric field terms (k = 4, 11, ...),
    so it sits above k = 1.
- Readiness check: in every one of the 20 matrices, the robust-whitened T614 spectrum
  lies inside the white-noise range.
