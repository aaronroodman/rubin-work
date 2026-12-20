---
study: opsim_baseline_plots
topic: survey
status: answered
question: What do basic survey-strategy diagnostics (sky coverage, airmass, rotator angle, cadence by night) look like in the OpSim baseline_v5.0.0 10-year simulation?
answer: "2048612 visits over 3653 nights, median airmass 1.218, median rotator motion 0.05 deg between visits, and 0.0% of visits needing a rotator move past 90 deg."
uses: {}  # no rubin-work products; reads the OpSim sqlite directly
started: 2026-12-20
---

# `opsim_baseline_plots`

## Question

What do basic survey-strategy diagnostics (sky coverage, airmass, rotator angle, cadence by night) look like in the OpSim baseline_v5.0.0 10-year simulation?

## Current answer

The `baseline_v5.0.0_10yrs.db` simulation has **2,048,612 visits** over **3653 nights**
(10 years). Median airmass **1.218** (dimensionless), median altitude **55.30 deg**.
Rotator motion between consecutive visits is small: median |delta rotTelPos| **0.05
deg**, and **0.0%** of visits need a rotator move past 90 deg. Sky coverage in RA/Dec
and Alt/Az and the night-by-night visit cadence are plotted but not further
characterized; see the PDF.

## Log

### 2026-12-20 — moved in from ~/notebooks/Survey, converted and run

Moved in from `~/notebooks/Survey/study-LSST-SurveySimv5.0.ipynb` (copied with
outputs to `notebooks/study_lsst_surveysimv5_0.ipynb`) and
`~/notebooks/Survey/spider_onsky.ipynb` (copied to `notebooks/spider_onsky.ipynb`,
with its reference image `parallactic_angle_Smart_Spherical_Astronomy.png`).
`Survey/study-LSST-SurveySim.ipynb` (v2.1) and `v3.3.ipynb` are superseded by the
v5.0.0 notebook and were not migrated. `Survey/vizier_v50.ipynb` is a generic
VizieR tutorial, not Rubin-specific, and was dropped.

Converted into `code/load_opsim.py` (loads the `observations` table, derives
`rotTelPosf` and `delta_rotTelPos`, optional year-1 parquet write) and
`code/plot_opsim_diagnostics.py` (one PDF: summary page, Alt/Az hexbin, airmass
histogram, RA/Dec hexbin, rotator position/motion histograms, night cadence
histogram). `get_spider_points` from `spider_onsky.ipynb` was lifted into
`code/spider_dither.py`, a standalone Alt/Az spider-dither utility; nothing in
this study uses it yet.

The OpSim db path was the RSP-only `/home/r/roodman/u/LSST/rubin_sim_data/...`
form; `load_opsim.py` defaults to the equivalent `/sdf/group/rubin/u/roodman/LSST/
rubin_sim_data/sim_baseline/baseline_v5.0.0_10yrs.db` (728 MB, confirmed present)
so it also works from batch. The old `baseline_v5.0.0_10years_y1.parquet` (56 MB,
in `~/notebooks/Survey/`) is a derived year-1 cache; `load_opsim.py --out <path>`
regenerates it from the full table, so it was not copied.

Ran `python survey/opsim_baseline_plots/code/plot_opsim_diagnostics.py`
(20 min wall clock on this 1-CPU node, mostly loading the 2.05 M-row sqlite
table). Output: `output/20261220_opsim_diagnostics/opsim_diagnostics.pdf`.
Numbers above are from this run. Figures: `figures/survey_opsim_radec_coverage.png`,
`figures/survey_opsim_rotator.png`.

Left for a future pass: an actual interpretation of the sky-coverage and cadence
shapes (this pass only reproduces the old notebook's plots with units added).
