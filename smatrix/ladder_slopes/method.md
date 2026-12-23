# S-matrix ladder slopes: method

> **Status:** in use 2026-12-06; product `smatrix_ladders` d14s@20261206 · **Kind:** reference (method)

## Data

A **triplet** is three exposures, ConsDB `img_type` `cwfs, cwfs, acq`. Camera hexapod dz
(`dof5`) is offset −1500 µm, then +1500 µm, then returned to the in-focus value. A
**ladder** is a run of triplets that steps one other degree of freedom (DOF) by a
uniform amount. The DOF and the step come from Trim (`dof0`-`dof49` in the value-added
database), as in `value_added/db_validation/notebooks/value_added_db_validation.ipynb` §7.

Over day_obs 20250415-20250610, 20250801-20250831 and 20260301-20260531 there are
**89 ladders and 484 triplets**:

- 70 ladders of 5 triplets, 20 of 9 (12 in 2025, 8 in 2026), 7 of 3 or 4.
- Blocks: BLOCK-T377 (camera hexapod), T378 (M1M3 bending), T379 (M2 bending), T380
  (M2 hexapod), T598 (repeatability), and the 2026 single-mode blocks
  `BLOCK-T378_M1M3B12` (dof21), `BLOCK-T378_M1M3B20` (dof29), `BLOCK-T379_M2B18` (dof47).
- On day_obs 20250420 the `sensitivity_m2_{dx,dy,drx,dry}` ladders stepped the camera
  hexapod. Taking the DOF from Trim handles this.
- `sensitivity_cam_dz` steps `dof5` itself, so its DOF comes from `observation_reason`
  and x is the `dof5` of the in-focus frame.

Measurements: per-donut Zernikes from fam_tables `d14-sparse` (OCS, Danish 1.4 sparse
fit, Noll 4-11, 14, 15, 20, 21, 22, 27, 28) and the in-focus corner wavefront sensor
(CWFS) Zernikes from cwfs_tables `d14s-fam_infocus`. Prediction: fitted_smatrix
`sparse_with22`, which is µm of wavefront per DOF unit, OCS, rotator zero.

## Slope per ladder

- **x** is the Trim of the stepped DOF minus the ladder median. The hexapod look-up table
  (LUT) is **not** subtracted, because it compensates gravity flexure and is not a
  wavefront change.
- **Per triplet:** fit DZ(k,j) for k ≤ 6 to the Zernike minus the v3.14 intrinsic, with
  a Huber fit per Noll j (the fam_tables fitter; the OCS fit reproduces its
  `fits.parquet` exactly). CWFS gives per-corner Z_j: the mean of the raft's two
  sensors' in-focus medians from `wfs_corner_compare`.
- **Per ladder:** fit DZ_kj(i) = a_kj + s_kj·x_i. The per-triplet error of each term is
  the d2 sigma of `fam_covariance` or `cwfs_covariance` d14s-T614. That error is the
  same for every triplet, so weighted least squares reduces to ordinary least squares
  per term; the covariance sets the slope error, sigma / sqrt(Σ(x − x̄)²). The free
  intercept a_kj absorbs the measured intrinsic wavefront (MIW) and every other static
  term. The output is s_kj ± error, chi2/dof, and a quadratic term to test linearity.
- **Frames:** the rotator moves by up to 5.2 deg within a ladder (20250417 seq 639-650).
  The MIW is fixed to the camera, so a free intercept cancels it exactly only in CCS.
  The fits are done in OCS and in CCS; the CCS prediction is
  D_CCS = R_k(θ)ᵀ · D_OCS · R_j(θ), with R the galsim Zernike rotation matrix and θ the
  ladder-median rotator angle (checked on data to 0.8 nm of wavefront).
- **Cross-check (`centered`):** the pointing is fixed within a ladder, so donuts match
  by reference-catalogue position. Each star's mean Zernike over the ladder's used
  triplets is subtracted before the DZ fit; only stars in all used triplets count.

## Drift

Every ladder steps the DOF **upward in time**, so a drift linear in time is degenerate
with the slope. In general it cannot be separated, so the slopes are reported as DOF
response plus drift. The elevation changes by a median of 1.27 deg (max 2.52 deg) over
a ladder lasting a median of 7.1 min.

- **Direct measurement:** consecutive ladders on one night usually (49 of 64 pairs) return to the same
  baseline Trim (every DOF except `dof5`) at their centres. Each ladder's intercept a_kj
  is its DZ at x = 0, the baseline state, at the ladder's mean time. For two such
  ladders, (a_B − a_A)/(t_B − t_A) is a drift rate that does not involve S. Divided by
  the ladder's dx/dt it is the slope bias drift would cause.
- **Bound from repeats:** drift differs from ladder to ladder but S does not. The
  slope scatter across ladders that measure the same DOF (T598, the 2025 repeats, the
  2026 9-triplet ladders) bounds drift plus noise.
- **Common-residual test:** drift adds the same vector to every ladder in a block, so a
  measured-minus-predicted residual shared by the ladders of a block points to drift.

## Comparison and figures

- **Sign and prediction.** A Trim step δ changes the wavefront by −S·δ (the optical
  state is Trim − Deviation, `value_added/docs/schema.md`). The predicted slope of a
  ladder is −Σ_i S_i · dTrim_i/dx, with each dTrim_i/dx regressed over the ladder; it is 1
  for the stepped DOF and 0 elsewhere, except `z11_sensitivity` (M2 dz +1, camera dz −1).
- **Matrices.** Each processing is compared with the matrix of its own fit set: d14s
  with `sparse_with22`, d13 with `dense21`.
- **Weights.** The GLS gain and chi2 use, per ladder, s_L² · (C_OGK + C_excess) divided
  by Σ(x − x̄)².
  - C_OGK is the `ogk_covariance` d2 matrix (fam, OCS), the T614 noise shape.
  - s_L² is the ladder's whitened residual power per dof: Σ rᵀC_OGK⁻¹r / (p (n − 2)).
  - C_excess = L V (w − 1) Vᵀ Lᵀ (C_OGK = L Lᵀ), over the eigenvectors V of the pooled,
    s_L-whitened residuals of the non-sweep ladders. Only eigenvalues w above the
    white-noise edge (1 + √(p/dof))² are kept, with dof = Σ(n − 2).
  - The diagonal gain, the plots and the outlier flags use the empirical error below.
- **Empirical slope error.** The formal error, the T614 d2 sigma over √Σ(x − x̄)², is too
  small by 1.56 (median over terms, dimensionless), and the shortfall depends on the
  ladder. So each term's error comes from the ladders' own line-fit residuals r:
  - r / √(1 − h), with leverage h = 1/n + (x − x̄)²/Σ(x − x̄)², has variance σ²;
  - σ_t, per term, is the nMAD of those over all non-sweep ladders (about 260 residual dof);
  - c_L, per ladder, is the robust RMS of r / (σ_t √(1 − h)) over all its terms and
    triplets (5th to 95th percentile 0.6-1.8, dimensionless; M2 hexapod ladders about 1.7);
  - slope error = σ_t · c_L / √Σ(x − x̄)².
  With it, the pull (measured − predicted)/error has nMAD 1.12 (dimensionless, d14s).
  CWFS terms (corner, j) get the same treatment.
- **Outliers.** pull = (measured − predicted) / √(error² + (0.1 · predicted)²); an
  outlier has |pull| > 5. The 10% floor keeps a few-percent matrix error on a high-S/N
  hexapod term from being flagged. Rotator sweeps are not flagged.
- **Rotator sweeps** (rotator span > 10 deg within a ladder: 20250511_744,
  20250527_1000, 20250527_1027) are left out of the noise estimate and the per-DOF table.
- **Difference.** On the (k, j) terms both fit sets share, the measured d14s − d13 slope
  is compared with −(sparse_with22 − dense21)·dTrim/dx. The noise covariance is the pooled
  covariance of the paired residuals (r_d14s − r_d13) over the triplets used in both,
  divided by Σ(x − x̄)².

- Per ladder, with s_meas and s_pred the measured and predicted slopes, one entry per
  (k, j) term, and w = 1/error²:
  - diagonal gain = Σ w s_meas s_pred / Σ w s_pred², error 1/√(Σ w s_pred²),
    predicted S/N √(Σ w s_pred²) (dimensionless);
  - GLS gain = s_predᵀC⁻¹s_meas / s_predᵀC⁻¹s_pred, with the full covariance C;
  - cosine = s_meas·s_pred / (|s_meas| |s_pred|), unweighted: 1 for the same shape at any
    amplitude (dimensionless);
  - residual RMS in µm of wavefront per DOF unit.
- Repeatability of the gain across ladders that measure the same DOF.
- Secondary predictions: v13 and `dense21`.
- **Summary scatter.** Measured against predicted for every (ladder, k, j) term on one
  plot. Both are normalized to arcsec of FWHM per full range:

  S̃_kj,i = S_kj,i · r_i · f_i / ‖S_i‖

  Here r_i is the range of DOF i (DOF units) and f_i the field-averaged FWHM per DOF
  unit (arcsec per unit), both from the v13 normalization (`smatrix/docs/vmode_normalization.md`).
  ‖S_i‖ is the quadrature norm of the predicted column i over the same (k,j) set. The
  measured and predicted terms get the same factor, so a perfect match lies on the
  diagonal. The right panel keeps the terms with |predicted| > 2 × empirical error, with
  outliers circled; the CWFS page has the same two panels.
- **Every ladder.** `ladder_dz_{proc}.pdf` lists the outliers with their page, then has
  one page per ladder in DOF order: DZ against x for the three largest predicted terms and
  for the three largest |pull| of the rest.
