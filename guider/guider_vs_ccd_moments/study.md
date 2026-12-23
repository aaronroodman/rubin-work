---
study: guider_vs_ccd_moments
topic: guider
status: active
question: "Do guide-star second moments, measured with the same galsim-HSM estimator, match the PSF second moments on the adjacent science CCD?"
answer: ''
uses:  # every night of each variant (incremental, no single build)
  guider_moments: v4
  guider_adjacent_moments: v1
started: 2026-08-20
---

# `guider_vs_ccd_moments`: guide-star moments against the adjacent science CCD

> **Definition:** [`guider_vs_ccd_moments.md`](guider_vs_ccd_moments.md) · **Notebook:** section "Guider vs adjacent-CCD PSF" of `../guider_ellipticity_ensemble/notebooks/guider_moments_ensemble.ipynb` · **Data:** the `guider_moments` and `guider_adjacent_moments` products

## Question

Do guide-star second moments, measured with the same galsim-HSM estimator, match the PSF second moments on the adjacent science CCD?

## Current answer

No headline number yet. With matched HSM on both sides, the trace T compares 1:1; Q1 and Q2 need each side rotated to OCS first, and that panel does not exist yet. Definitions in [`guider_vs_ccd_moments.md`](guider_vs_ccd_moments.md).

## Log

### 2026-12-22 — the adjacent-CCD moments are a product

The science side left this study for the `guider_adjacent_moments` product (variant `v1`,
one partition per night), built by `guider/run_snake.sh` after `guider_moments`. Its 9
nights, 20260512 to 20260712 (43056 rows from 5382 visits), were copied from this study's
output, byte-identical, not rebuilt. The ensemble notebook now reads them through the
product's reader: 22730 (visit, guider) rows match the guider moments.

### 2026-10-11 — backfilled from docs and history

Backfilled 2026-10-18 from [`guider_vs_ccd_moments.md`](guider_vs_ccd_moments.md) (formerly `guider/docs/`), and converted as active in the phase 5 triage. Both sides use `rubinwork.hsm_moments`; the doc's reference to `optatmo/code/moments_hsm.py` is corrected to that. The adjacent-CCD side reads `single_visit_star` and cuts stamps from `preliminary_visit_image` on `/repo/main`, not ConsDB.

Next:

- split the guider-vs-CCD section out of the ensemble notebook into this study's `notebooks/`;
- add the OCS-rotated Q1, Q2 panel (rotator angle plus the cameraGeom detector yaw);
- `guider_psfmoments` parquet is read by the ensemble notebook too, so it may become a small product (triage).
