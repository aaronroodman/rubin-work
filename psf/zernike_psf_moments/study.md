---
study: zernike_psf_moments
topic: psf
status: done
question: "What FWHM and ellipticity does a Rubin PSF have for given annular Zernike coefficients Z4 to Z22?"
answer: "A finished interactive tool: GalSim draws the optical plus atmospheric PSF from Z4 to Z22 and HSM adaptive moments give FWHM, e1, e2 and centroid."
uses: {}  # no rubin-work products; simulation only
started: 2026-02-24
---

# `zernike_psf_moments`: PSF moments from annular Zernike coefficients

> **Notebook:** `notebooks/zernike_psf_moments.ipynb`

## Question

What FWHM and ellipticity does a Rubin PSF have for given annular Zernike coefficients Z4 to Z22?

## Current answer

A finished interactive tool: GalSim draws the optical plus atmospheric PSF from Z4 to Z22 and HSM adaptive moments give FWHM, e1, e2 and centroid.

ts_wep's analytic Zernike-to-FWHM conversion (`convertZernikesToPsfWidth`, RSS over
terms) overestimates the true (simulated-image) dFWHM once it exceeds ~0.2 arcsec. The
correction `dFWHM_corr = alpha * ln(1 + dFWHM_tswep)` with alpha = 1.06 (dimensionless,
median ratio dFWHM_image/ln(1+dFWHM_tswep), N=1000 random Z4-Z22 draws) cuts the RMS
error against the true dFWHM from 0.053 to 0.017 arcsec.

Per-term sensitivity of FWHM to Z4-Z11 (GalSim ensemble, N=200 stars, Pearson r of
|coefficient| against FWHM): Z11 (spherical) dominates at r=+0.905; Z5 +0.255, Z7
+0.217, Z4 +0.197, Z8 +0.184, Z10 +0.147; Z6 and Z9 (the vertical- and horizontal-axis
trefoil-like terms) below 0.07.

## Log

### 2026-03-19 — backfilled from docs and history

Backfilled 2026-10-18 from the notebook header and `psf/README.md` (commits `a11c1ff`, `b7decb9`). The notebook is marked Complete: a widget explores the Zernike coefficient space and reports the HSM moments. Done in the phase 5 triage.

### 2026-12-20 — ts_wep FWHM correction and per-term sensitivity added

Moved in from `~/notebooks/PSF/zernike_conversion_test.ipynb`,
`zernike_conversion_test_modified.ipynb` and `zernike_fwhm_ensemble-3.ipynb` (copied as
`notebooks/zernike_conversion_test.ipynb`, `notebooks/zernike_conversion_test_modified.ipynb`,
`notebooks/zernike_fwhm_ensemble_3.ipynb`), which this study's own notebook imports
`convertZernikesToPsfWidth` but never calls.

Converted the simulation code to `code/ts_wep_fwhm_correction.py` (the alpha fit) and
`code/ensemble_sensitivity.py` (the per-term Pearson r table), both importable and
runnable standalone. Reran both (under a minute for the ensemble, about 9 minutes for
the N=1000 ts_wep correction fit): alpha = 1.0585 (matches the original notebook's
hardcoded 1.06), RMS 0.0532 -> 0.0171 arcsec; ensemble r table matches the original
notebook's printed values exactly. Output:
`output/20261222_ts_wep_correction/ts_wep_correction.npz`,
`output/20261220_ensemble_sensitivity/per_term_pearson_r.csv`. Carried
`zernike_fwhm_results.parquet` (225 KB, the astropy-table output of the `_modified`
notebook) into `output/`; the two PNGs beside it in `~/notebooks/PSF` were not carried.

The `_modified` notebook's own correction fit (`curve_fit` on
`dFWHM = dFWHM_z + a*dFWHM_z + b*dFWHM_z**2`) is a different functional form from the
`alpha*ln(1+x)` one and was not reconciled with it; the answer above uses the
`ln(1+x)` form per the original (non-modified) notebook's derivation. The alpha fit is
a plain median ratio, not a robust fit (Huber/nMAD) — flagged in the original notebook
itself as something to redo if revisited.

`zernike_fwhm_ensemble-3.ipynb` also calls ts_wep's
`getPsfGradPerZernike(jmax=28)` but never compares it against the simulated per-term
r's; that comparison is still not done.
