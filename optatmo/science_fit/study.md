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
