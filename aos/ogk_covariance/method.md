# OGK covariance: method

Status: current for `ogk_covariance` builds 20261209.

This is how the `ogk_covariance` product turns repeated wavefront measurements into a
positive-definite noise covariance, and how the study checks it. Code:
`rubinwork.common.covariance.ogk_cov`,
`rubinwork/products/ogk_covariance/builders/build_ogk_covariance.py`, and this study's
`code/ogk_covariance.py`.

## What is being estimated

A FAM triplet gives a vector of double-Zernike coefficients DZ_kj, with k the field
order (1-6) and j the pupil Noll index. That is 90 terms for d14s (6 k by 15 j: Noll 4-11,
14, 15, 20, 21, 22, 27, 28) and 126 for d13 (6 by 21). The CWFS gives Z_j at each of the
four corners: 60 terms for d14s, 84 for d13.

The noise of one triplet is everything that changes from one triplet to the next at a
fixed optical state: donut shot noise, and atmospheric turbulence, which is correlated
across terms and dominates once there are enough donuts. Its covariance C (µm² of
wavefront) is what a generalized least-squares (GLS) fit needs: chi2 = rᵀC⁻¹r.

## The samples

BLOCK-T614 repeats FAM triplets at a fixed Trim: 1283 triplets on 33 nights for d14s.
Two kinds of sample, each one vector per row:

- **ie** (intra minus extra): (DZ_intra − DZ_extra)/2 of one triplet. The wavefront is
  common to the two sides and cancels.
- **d2** (second differences): (DZ(i+1) − 2 DZ(i) + DZ(i−1)) / √6 over three consecutive
  triplets in one block, within `d2_max_gap_min` minutes and at the same Trim. A fixed
  wavefront and a linear drift cancel; √6 = √(1 + 4 + 1) restores the per-triplet scale.

The CWFS samples are `cwfs_covariance.samples`: CWFS minus FAM at the corner (cf), and
the second differences of the CWFS (d2) and of the FAM at the corner (d2_fam).

## Why the pairwise robust matrix fails

`fam_covariance` and `cwfs_covariance` estimate each entry separately and robustly. The
Gnanadesikan-Kettenring identity gives the covariance of two terms X and Y (two DZ_kj)
from robust spreads alone:

cov(X, Y) = [σ(X + Y)² − σ(X − Y)²] / 4,  σ = nMAD.

Each entry is robust, but the matrix as a whole is not the covariance of any data set.
It need not be positive definite: the smallest correlation eigenvalue is −2.0 for d14s
and −4.5 for d13 (FAM d2 OCS). Its inverse gives negative chi2 for some vectors, so it
cannot weight a fit.

## OGK in six steps

Maronna and Zamar (2002), orthogonalized Gnanadesikan-Kettenring:

1. Divide each term by its nMAD, D = diag(nMAD): y = D⁻¹ x.
2. Compute the pairwise robust correlation matrix U of y, as above.
3. Take its eigenvectors E. U is not a valid correlation matrix, but its eigenvectors
   are still a good set of nearly uncorrelated directions.
4. Rotate every sample into that basis: z = Eᵀ y. Each component of z is a linear
   combination of the terms. Different components are nearly uncorrelated.
5. Take the robust variance of each component, λ_m = nMAD(z_m)².
6. Rotate back: C = D E diag(λ) Eᵀ D.

Every λ_m is a variance, so it is ≥ 0, and C is positive definite by construction.
Outliers enter only through medians, so C stays robust. The toy page of the PDF draws the
steps for two terms with 5% outliers: the sample covariance is pulled from correlation
0.80 to 0.44, and OGK gives 0.80.

## Iterating

One pass is biased in the weakest directions. If E is not exactly the eigenbasis of the
true C, a component z_m along a weak direction leaks variance from strong ones, so its
λ_m is too large. GLS then underweights those directions.

A further pass repeats steps 1-6 on the data rotated into the eigenvectors of the
previous C. The product uses 5 passes (`ogk_iter` in `variants.yaml`). Two checks:

- **Data.** Whiten the samples with C^(−1/2) and take a one-pass OGK of the result. For a
  right C its eigenvalues lie inside the Marchenko-Pastur range of white noise,
  (1 ± √(p/n))². One pass gives a smallest eigenvalue of 0.25 (d14s FAM d2, range
  0.50-1.66). Five passes give 0.73.
- **Simulation.** Draw Gaussian samples from a known T, the same n and p, and score the
  estimate with Stein's loss, tr(C⁻¹T) − log det(C⁻¹T) − p (0 = exact). One pass gives
  12.8 and five give 7.2; more passes do not help. The plain sample covariance gives 4.4.
  It is the best possible for Gaussian noise without outliers. The gap is the price of
  robustness.

## Calibration checks (`repair.parquet`, study PDF)

- **Split halves.** Cut the samples in time order into ten blocks, and use alternating
  blocks as halves A and B. The OGK of one half scores the other: median xᵀC⁻¹x over the
  chi2 median for p dof. An estimated matrix scores new data high even when it is right,
  by about n/(n − p), so the same split of Gaussian samples drawn from C (the null) is the
  reference. A random split gives about the null, so the estimator is fine. A split by
  blocks of nights gives more, because the noise changes from night to night.
- **Per-sample chi2.** xᵀC⁻¹x / p over the samples. For Gaussian noise its 16th-84th
  percentile range is about 0.88-1.13. The data span about 0.45-2.4.
- **Per night.** Most of that spread is between nights. The night median varies about
  4× in variance, and within a night the spread is close to Gaussian. Donut blur
  explains little of it.

## How to use it

The OGK matrix fixes the shape: the correlation between terms, and the relative size of
each term. Its overall size is typical of T614, not of any one night. A fit should keep
the shape and scale the amplitude from its own residuals, per night or per ladder.

`smatrix/ladder_slopes` does this. Its per-ladder slope covariance is the OGK
correlation with empirical per-term amplitudes σ_t · c_L / √Σ(x − x̄)², where σ_t comes
from the ladders' pooled residuals and c_L from the ladder's own. This also takes in the
time evolution over the ladder, which T614 d2 removes.

**Higham.** The build also holds the pairwise matrix repaired by Higham's nearest
correlation matrix (`nearest_psd_cov`, eigenvalue floor 0.01). It keeps every variance
and moves the correlations as little as possible, in the Frobenius norm, to make the
matrix positive definite. It is kept for comparison only. It never looks at the samples
again, and with input eigenvalues down to −4.5 it moves some correlations by more than 1.
