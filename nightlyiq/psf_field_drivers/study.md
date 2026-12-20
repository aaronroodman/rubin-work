---
study: psf_field_drivers
topic: nightlyiq
status: active
question: Which wavefront (ConsDB and Danish 1.4 sparse corner Zernikes and 22/12 optical states), pointing (elevation, azimuth, rotator), airflow and thermal quantities drive the psf_field focal-plane fit coefficients of PSF size, anisotropy, coma, trefoil and kurtosis?
answer: ''
uses:
  cwfs_science: d14-sparse_rso1224@20261202
  value_added: v1@live
started: 2026-12-19
---

# `psf_field_drivers`

## Question

Which wavefront (ConsDB and Danish 1.4 sparse corner Zernikes and 22/12 optical states), pointing (elevation, azimuth, rotator), airflow and thermal quantities drive the psf_field focal-plane fit coefficients of PSF size, anisotropy, coma, trefoil and kurtosis?

## Current answer

None yet.

## Log

### 2026-12-19 — plan agreed

Agreed with Aaron on 2026-12-19:

- **Targets** (`psf_field`, Az/El): Tε a00, a10, a20; T a00, a10, a11; coma a00, a10;
  trefoil a00; kurtosis a00; `pf_eps_frac`. Tε rather than ε, because Tε adds under
  convolution. Coma, trefoil and kurtosis exist from 202603 only.
- **Wavefront**, both sources:
  - ConsDB corner Zernikes and the `optical_state` variant `v22_12__batoid__consdb_v1`;
  - Danish 1.4 sparse (d14s) raft Zernikes from `cwfs_science` `d14-sparse_rso1224`, and
    the `optical_state` variant `v22_12__miw__d14s_rso1224`. Its intrinsic is the MIW
    `d14s-A_50_34_i_fsm_with22_5rot@20261203`, on the matrix `fitted_smatrix`
    `sparse_with22@20261114`, so its v-modes are in that matrix's basis. Compare it
    with ConsDB through the DOF.
  - Field terms from the four corners (OCS): Z4 mean and gradient, astigmatism mean and
    linear terms, coma, trefoil and Z11 means. Also AOS_FWHM and donut blur.
- **Pointing:** tan z, azimuth, rotator angle, band. **Air:** `sonic`, wind,
  `into_wind_deg`, louvers. **Thermal:** the 23 `iq_environment` inputs.
- **Analysis:**
  1. Rotator decomposition q = A + B·exp(iσθ_rot) per elevation bin.
  2. Telescope-fixed part against tan z, per band.
  3. Spin-matched complex correlations of the PSF terms (converted to OCS with
     a_OCS = conj(a_AzEl)) with wavefront terms and bilinear products, ConsDB beside
     d14s.
  4. Environment on the residuals: within-night and all-night Spearman, forward
     selection with night-grouped folds, variance budget.
- **Fits:** Huber (real RLM; complex Huber IRLS on |r|). Report Pearson r and Spearman
  rho. Each target uses its largest overlap, plus a check on the common sample.
- **Output:** one PDF with a summary table first, then CSVs.

Built for it: the `optical_state` variant `v22_12__miw__d14s_rso1224` (builder 8c793c9),
as Slurm jobs 50261101 to 50261117, merged into `v1/live`.
