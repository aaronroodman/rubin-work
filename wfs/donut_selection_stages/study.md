---
study: donut_selection_stages
topic: wfs
status: active
question: Which donuts does ts_wep select, fit and use on each corner sensor, and how well does the Danish model fit each one?
answer: ''
uses:
  cwfs_science: d14-sparse_ext20261219@20261223
started: 2026-12-25
---

# `donut_selection_stages`: Corner-sensor donut selection stages and fits

## Question

Which donuts does ts_wep select, fit and use on each corner sensor, and how well does the Danish model fit each one?

## Current answer

None yet.

## Log

### 2026-12-25 — started; v2 for the Danish 1.4 blitz products

`notebooks/wfs_donut_selection_stages_v1.ipynb` moved here from `wfs/notebooks/`. It reads
the paired (non-blitz) pipeline's `donutTable`, `aggregateAOSVisitTableRaw`, donut stamps
and post-ISR images (`danish_1_0` collection, 20260327) and refits each intra/extra pair
with Danish. Only its output now goes to a study run; it was not rerun.

`notebooks/wfs_donut_selection_stages_v2.ipynb` is new, for the Danish 1.4 blitz unpaired
processing named by `cwfs_science` variant `d14-sparse_ext20261219` (Aaron). The blitz
corner task writes one `donutBlitzCornerResults` row per donut, holding its stamp (167 px,
unbinned), the 2x-binned image the fit used (`wf_img`, 83 px) and the Danish model of it
(`model_img`), so data, model and residual need no refit. The run did not persist post-ISR
images or the selection overlays (`doSelectionOutput` off), so the stage maps place the
stamps at their detector positions on a blank half-chip. A donut is rejected (failed a
selection cut), not fit, fit, or used (averaged into the MTAOS `zernikes` table, matched by
`cwfs_science`'s `mtaos_selection`).

Run `20261225_stages_d14s`, day_obs 20260327: the three visits with the most used donuts,
seq 99, 24 and 233 (BLOCK-T539, i band). Each half-chip has at most 8 used donuts:

| visit seq | used | fit, not used | not fit | rejected | rejected for SNR |
|---|---|---|---|---|---|
| 99 | 63 | 1 | 0 | 62 | 53 |
| 24 | 62 | 2 | 0 | 61 | 52 |
| 233 | 60 | 0 | 0 | 63 | 57 |

(counts of donuts over the 8 half-chips). On R00 of seq 99 the residual rms over the data
rms is 0.225-0.239 (dimensionless) for the bright used donuts, and the fitted blur FWHM is
0.93-0.99 arcsec intra-focal against 0.56-0.59 arcsec extra-focal. On the Zernike page of seq
99 the `zernikes` average row mostly falls between the intra- and extra-focal medians of
the used donuts (CCS).
