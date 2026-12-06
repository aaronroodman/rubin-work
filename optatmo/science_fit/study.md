---
study: science_fit
topic: optatmo
status: active
question: What wavefront does the optics plus atmosphere PSF-moment fit recover on science visits, and how does it compare with the science corner wavefront sensors?
answer: ''
uses:
  cwfs_science: d14-sparse_rso1224@20261202
started: 2026-12-02
---

# `science_fit`

## Question

What wavefront does the optics plus atmosphere PSF-moment fit recover on science visits, and how does it compare with the science corner wavefront sensors?

## Current answer

None yet.

## Log

### 2026-12-06 — d14s fits of 926 FAM in-focus and 200 science visits; corners against the CWFS

`optatmo_fits` `d14s-se50_34-ftf` (`88a1acb`; Slurm 48990185, 4 H200 on
`kipac:kipac@hopper`, 7.6 GPU-hours): d14s MIW (`d14s-A_50_34_i_fsm_sparse_with22`) on
its 15 terms, batoid `official-20260528a` on the rest, pupil Z4 to Z28, start from the
Danish 1.4 sparse corners, ConsDB rotator angle, bins beyond the 1.75 deg MIW grid
dropped (median 52 FAM, 61 science, of about 760). Visit lists in
`output/20261206_d14s_visit_lists` (science: 200 at random, seed 0, from the 520 with
stars on 180 or more detectors). 1,127 fits, median 20 s each; 3 FAM fits hit the
5,000-iteration limit.

`compare_d14s_corners.py`, run `output/20261206_compare_d14s_corners`: fit at the corners
against Danish 1.4 sparse CWFS minus the d14s MIW (Huber slope, dimensionless, fit over
CWFS; intercept µm; Pearson r; Spearman rho; n corner values):

| term | FAM in-focus (n 3704) | science (n 804) |
|---|---|---|
| Z4 | 0.81, +0.24, 0.71, 0.70 | 0.76, +0.21, 0.58, 0.58 |
| Z5 | 0.44, +0.03, 0.39, 0.36 | 0.39, +0.00, 0.35, 0.33 |
| Z6 | 0.37, -0.19, 0.31, 0.31 | 0.38, -0.18, 0.35, 0.28 |
| Z7 | 0.53, -0.40, 0.36, 0.39 | 0.34, -0.23, 0.26, 0.31 |
| Z8 | 0.60, +0.09, 0.44, 0.44 | 0.52, +0.05, 0.38, 0.42 |
| Z11 | 0.54, +0.03, 0.31, 0.33 | 0.57, +0.04, 0.39, 0.37 |

- Z4 matches the old Danish 1.2 result (slope 0.81 over the same 926 visits).
- Offsets: Z4 +0.24 µm and Z7 -0.40 µm (intercepts); the CWFS Z7 deviation is about
  +0.5 µm on average, as noted for sparse against dense Danish.
- Z14, Z15, Z20, Z21, Z27, Z28: the CWFS deviation spreads about 0.05 µm, the fit about
  0.5 µm at the corners, r under 0.13: the PSF moments do not pin these terms at the
  corners. Z22: the fit barely moves (slope 0.04).

### 2026-12-02 — which visits have PSF star catalogs

`code/survey_star_catalogs.py`, run `output/20261202_survey/` (`visits.parquet`,
`survey.pdf`). `single_visit_star` exists for 88,564 visits (count) in
`LSSTCam/runs/nightlyValidation`, 187 nights, 20250506 to 20260713. DRP runs hold 3,350
visits (count), 20250415 to 20250521. Prompt processing in `/repo/main` keeps only the
per-detector `single_visit_star_footprints`, and only to 2026-04-08, so it is not used.

Of the nightlyValidation visits, 70,876 are science (count), over 168 nights; 70,827
of those also have `cwfs_science` `d14-sparse_rso1224` Zernikes. By band: i 26,386,
z 16,319, y 10,207, r 10,033, g 5,326, u 2,605 (count). All i-band visits are `i_39`,
the filter of the MIW calibration the fit reads and the 750 nm forward model.
ConsDB PSF FWHM (`psf_sigma_median` x 2.355 x 0.2 arcsec/pix) has quantiles
0.78 / 1.00 / 1.40 arcsec (10 / 50 / 90 %). 3,283 science visits (count) have no ConsDB
camera rotator angle.

i band, with CWFS and a rotator angle: 25,445 visits (count) on 132 nights. The
star catalog does not always cover the focal plane: on 17 sampled visits the detectors
with sources ranged 46 to 188 (count), most 184 to 188, while ConsDB `n_inputs` said
188 or 189 for all. A detector cut belongs after the star extraction, on
`psf_star_moments` `n_detectors`.

### 2026-12-02 — started

Study created.
