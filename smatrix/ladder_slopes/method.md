# S-matrix ladder slopes: method

> **Status:** plan, agreed 2026-12-06; nothing built yet · **Kind:** reference (method)

## Data

A **triplet** is three exposures, ConsDB `img_type` `cwfs, cwfs, acq`. Camera hexapod dz
(`dof5`) is offset −1500 µm, then +1500 µm, then returned to the in-focus value. A
**ladder** is a run of triplets that steps one other degree of freedom (DOF) by a
uniform amount. The DOF and the step come from Trim (`dof0`-`dof49` in the value-added
database), as in `value_added/notebooks/value_added_db_validation.ipynb` §7.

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
- **Per triplet:** fit DZ(k,j) for k ≤ 6 to `zk_deviation_OCS` (Zernike minus the
  v3.14 intrinsic), with a Huber fit per Noll j. CWFS gives per-corner Z_j.
- **Per ladder:** fit DZ_kj(i) = a_kj + s_kj·x_i by weighted least squares. The weights
  are the per-triplet covariances from `fam_covariance` and `cwfs_covariance`
  d14s-T614. The free intercept a_kj absorbs the measured intrinsic wavefront (MIW) and
  every other static term, so s_kj does not depend on the MIW. The output is s_kj ± error
  and chi2/dof; a quadratic term tests linearity.
- **Cross-check:** the pointing is fixed within a ladder, so donuts can be matched by
  star to the 0-step triplet. The DZ fit is then done on the per-donut ΔZ.

## Drift

Every ladder steps the DOF **upward in time**, so a drift linear in time is degenerate
with the slope. In general it cannot be separated, so the slopes are reported as DOF
response plus drift. The elevation changes by a median of 1.27 deg (max 2.52 deg) over
a ladder lasting a median of 7.1 min.

- **Direct measurement:** 6 ladders are followed within 6 exposures by a baseline-state
  FAM exposure (every DOF except `dof5` at the ladder-centre Trim). A further 13
  baseline `acq` frames follow a ladder and 10 precede one; they give CWFS only, if a
  d14s product processed them.
- **Bound from repeats:** drift differs from ladder to ladder but S does not. The
  slope scatter across ladders that measure the same DOF (T598, the 2025 repeats, the
  2026 9-triplet ladders) bounds drift plus noise.
- **Common-residual test:** drift adds the same vector to every ladder in a block, so a
  measured-minus-predicted residual shared by the ladders of a block points to drift.

## Comparison and figures

- Per ladder:
  - gain = s_meas·s_pred / |s_pred|² (dimensionless);
  - cosine between the measured and predicted columns (dimensionless);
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
  diagonal.
