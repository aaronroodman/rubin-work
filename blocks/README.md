# Blocks — Observing Blocks

Tools for identifying and tabulating Rubin Observatory observing blocks and test programs, and for trending image-quality metrics across them.

<!-- BEGIN generated: python -m rubinwork.studies index -->

## Studies

Generated from each `<study>/study.md`; edit those, not this table.

| study | status | last log | answer |
|---|---|---|---|
| [aidonut_coverage](aidonut_coverage/study.md) | active | 2026-12-18 | 365 BLOCK-T614_triplets, 508 S-matrix test (BLOCK-T377, T378*, T379_0-3, T380, T598) and 108 bounce (BLOCK-T720, T724) in-focus visits have no AIDonut zernikes; the collection covers only 20260315-20260428. Visit list: notebooks/aidonut_missing_visits_v1.ipynb. |
| [block_census](block_census/study.md) | active | 2026-12-23 | Which observing blocks ran, and how many exposures by type, band and exposure time? |
| [block_parameter_space](block_parameter_space/study.md) | done | 2026-12-23 | A reference tool, Chris Suberlak's bokeh notebook; pick a BLOCK, target or observation reason and a date range and it plots the ConsDB visits in altitude, airmass, rotator angle and band. |
| [camera_rotator_survey](camera_rotator_survey/study.md) | done | 2026-09-02 | Use ConsDB physical_rotator_angle, not visitInfo boresightRotAngle, which is the sky position angle of the boresight. Refined in aos/docs/frame_conventions.md. |
| [fbs_stability_runs](fbs_stability_runs/study.md) | parked | 2026-08-12 | Which visits make up each FBS-driven AOS stability run, and what was the PSF FWHM of each run? |
| [image_quality_trending](image_quality_trending/study.md) | active | 2026-07-28 | How does delivered image quality (PSF FWHM, ellipticity, AOS contributions) trend night by night across LSSTCam survey visits? |
| [m1m3_zgradient_survey](m1m3_zgradient_survey/study.md) | dropped | 2026-07-08 | Dropped: a plot only, superseded by the per-visit telemetry in the value-added database. |
| [t539_closedloop](t539_closedloop/study.md) | parked | 2026-09-22 | What AOS state (DOF, v-modes, per-corner Zernikes) and telemetry go with the converged closed-loop BLOCK-T539 in-focus alignment images? |

<!-- END generated -->

## Notebooks

| Notebook | Description | Created | Last Modified |
|----------|-------------|---------|---------------|
| `block_census/notebooks/locate_test_blocks_v1.ipynb` | Query ConsDB Visit1 for all observations in a date range, map BLOCK test case IDs to human-readable names via the Zephyr Scale API, and tabulate band counts by day_obs for selected test blocks. | 2026-01-27 | 2026-03-14 |
| `image_quality_trending.ipynb` | Trend delivered image quality (PSF FWHM, ellipticity, moment score, AOS contributions) for LSSTCam survey visits across a date range. Fetches per-CCD PSF moments and per-visit AOS / atmosphere metrics from ConsDB via a chunked, cached helper (`code/consdb_fetch.py`), aggregates to per-visit and per-night summaries, and produces histograms, time-series, and a 7-quantity per-visit corner plot. | 2026-05-04 | 2026-05-04 |
| `m1m3_zgradient_survey.ipynb` | Survey the M1M3 vertical thermal gradient (`z_gradient`) across all `science`/`acq` exposures over a date range. `z_gradient` is EFD-derived (`lsst.ts.m1m3.utils.ThermocoupleAnalysis`), **not** a ConsDB column; computed per exposure night-by-night from the Butler exposure list (via `ts_intrinsic_wavefront` `get_m1m3_data`, tqdm per-day progress), cached to parquet, and plotted as z_gradient vs ordinal day_obs (scatter + nightly median) and a per-night violin. | 2026-07-07 | 2026-07-07 |

## Data dependencies

- **block_census/locate_test_blocks_v1**: Requires ConsDB access and Zephyr Scale API credentials (run on RSP)
- **image_quality_trending**: Requires ConsDB access (run on RSP). Uses `blocks/code/consdb_fetch.py` for chunked queries with per-chunk parquet caching.
- **m1m3_zgradient_survey**: Requires the Butler (exposure records) and the EFD (M1M3 thermocouples via `lsst.ts.m1m3.utils` + `ts_intrinsic_wavefront.intrinsics_lib.get_m1m3_data`) — run on RSP. Caches to `z_gradient_science_acq.parquet`.
