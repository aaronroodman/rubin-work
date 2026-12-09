# Proposal: positive-definite (OGK) covariance product and study

Status: approved 2026-12-09 (rename, study aos/ogk_covariance, ladder_slopes full covariance) and done; the "Exists now" section describes the state before.


## Exists now

- Product `psd_covariance` (commit dc8dc8b), variants `d14s-T614` and `d13-T614`, builds
  20261206, current. Code: `rubinwork/products/psd_covariance/`; estimator
  `rubinwork.common.covariance.ogk_cov`.
- Per variant, for each source, method and frame (OCS, CCS):
  - FAM double Zernikes DZ_kj (90 terms for d14s: k = 1-6 by 15 Noll j; 126 for d13:
    6 by 21), methods `ie` (intra minus extra over 2) and `d2` (second differences of
    consecutive BLOCK-T614 triplets over √6);
  - in-focus CWFS Z_j over the four corners, methods `cf` (CWFS minus FAM), `d2`, `d2_fam`.
- Two estimators per matrix: `ogk`, and `higham` (the pairwise robust matrix forced
  positive definite; it moves some correlations by more than 1).
- Read only by `smatrix/ladder_slopes`. No study describes or validates it.

## Proposed product changes (`psd_covariance`, new build)

1. OGK is the product's matrix. Higham stays in the build only as a comparison table,
   not as a choice in `matrix()`.
2. Add `validation.parquet`, one row per (source, method, frame):
   - split-half by night: OGK from half the nights, chi2/dof of the other half's samples
     (dof = n_terms), expected 1;
   - whitened spectrum: eigenvalues of the sample covariance of C^(-1/2) x, median and
     extremes, against the white-noise (Marchenko-Pastur) range;
   - n_samples, n_nights.
3. Keep both processings, d14s (sparse, against sparse_with22) and d13 (dense, against
   dense21). d12 is left out.

## Proposed study: `aos/ogk_covariance`

Question: how is the OGK covariance of the T614 FAM DZ and CWFS Z_j noise formed, and is
it a valid, well-calibrated weight for GLS fits, for d14s and d13?

`method.md`, the pedagogy, on the d14s d2 FAM sample:

1. The data: one 90-vector per trio of consecutive T614 triplets at fixed Trim,
   (DZ(i+1) − 2 DZ(i) + DZ(i−1)) / √6. The fixed wavefront and linear drift cancel, so
   what remains is the per-triplet noise. Same for ie and for CWFS.
2. The pairwise robust covariance: cov(X, Y) = [σ(X+Y)² − σ(X−Y)²] / 4 with σ = nMAD,
   X and Y two terms DZ_kj. Each entry is robust, but the matrix is not one covariance
   of any data set, so it can have negative eigenvalues (down to −6 in correlation).
3. OGK, in steps:
   - divide each term by its nMAD;
   - compute the pairwise robust correlation matrix U;
   - take its eigenvectors E;
   - rotate every sample vector into that basis, z = Eᵀ y;
   - take the robust variance λ_m = nMAD² of each rotated component;
   - rebuild C = D E diag(λ) Eᵀ D, with D the nMAD scales.
   The λ_m are variances, so they are ≥ 0, and C is positive definite.
4. A 3-term toy, then the real matrices.

Pages:

- input pairwise spectrum against the OGK spectrum;
- OGK variance against nMAD² per term;
- correlation maps: pairwise, OGK, Higham;
- split-half chi2/dof and the whitened spectrum (validation table);
- robustness: inject 2% outlier samples and compare;
- d14s against d13, OCS against CCS;
- CWFS: the 4-corner matrix and its common-mode part;
- which covariance fits which use. T614 d2 removes linear drift over about 5 min.
  Ladder residuals are 2.1× d2 in amplitude (`smatrix/ladder_slopes`). A single visit's
  state needs its noise relative to truth, nearer ie plus jitter. The study measures
  these ratios; it does not pick them for other studies.

## Users after approval

- `smatrix/ladder_slopes`: already reads it; repin the new build.
- `aos/bounce` (`bounce_aba` product): GLS weights for the bounce differences.
- The optical-state recovery revision: GLS / whitened fits in place of 50/34 and
  50/50 RBR.

## Decisions for Aaron

1. Keep the product name `psd_covariance`, or rename it `ogk_covariance`? A rename
   moves the data directory, so it needs your OK to delete the old one.
2. Drop `higham` from `matrix()`, keeping it only in the comparison table?
3. Study topic and name: `aos/ogk_covariance`, or `wfs/` for the CWFS part?
4. Fold the ladder per-ladder noise scale c_L into `ladder_slopes`' GLS fits (now one
   scale of about 2.1 per processing)?
