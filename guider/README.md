# Guider

Analysis of the Rubin Observatory guider system: ROI placement, star catalog matching,
and pointing diagnostics.

<!-- BEGIN generated: python -m rubinwork.studies index -->

## Studies

Generated from each `<study>/study.md`; edit those, not this table.

| study | status | last log | answer |
|---|---|---|---|
| [bias_streak](bias_streak/study.md) | parked | 2026-10-11 | The blank-2-stamp bias adds negligible read noise against the 10th-percentile bias; the streak model is not validated over several nights, so nothing is folded into processStamps. |
| [centroid_timescale](centroid_timescale/study.md) | done | 2026-10-11 | No: the motion is scale-free, with no knee in the variance against smoothing timescale and a featureless PSD. The split is fixed at a 1.6 s FWHM Gaussian (8 stamps at 5 Hz); the fast fraction is 0.20 to 0.33 (dimensionless, of variance). |
| [guide_star_saturation](guide_star_saturation/study.md) | active | 2026-12-13 | Guide stars saturate at 50,800 ADU above bias on interior amplifiers (48,900-54,300 per CCD) and ~60,000 on the four end amplifiers, from the plateau of per-stamp peaks against catalog-predicted flux; 40000 ADU (RubinTV) is not the saturation level. |
| [guider_atmo_sim](guider_atmo_sim/study.md) | parked | 2026-11-21 | Partly: over 6 visits of 20260706 the guider centroid-motion size matches on average (median T_motion sim over data 1.31, dimensionless) but per visit ranges 0.33 to 2.41; the motion direction does not match (median angle difference 48 deg over 48 sensor-visits, against 45 deg for no relation), with either ERA5 or weather-station ground wind. |
| [guider_ellipticity_ensemble](guider_ellipticity_ensemble/study.md) | active | 2026-09-01 | Dynamic ellipticity is strongly correlated between the two guider sensors of one corner raft and nearly uncorrelated across corners, so turbulence decorrelates on raft scales; it is not tracking error or wind shake. |
| [guider_vs_ccd_moments](guider_vs_ccd_moments/study.md) | active | 2026-10-11 | Do guide-star second moments, measured with the same galsim-HSM estimator, match the PSF second moments on the adjacent science CCD? |
| [monster_guide_catalog](monster_guide_catalog/study.md) | answered | 2026-12-22 | One CSV per HEALPix pixel (nside 32, ring order, 12288 pixels) in /sdf/home/s/shuang92/rubin-user/Monster_guide/<pixel // 100>/<pixel>.csv. Columns coord_ra and coord_dec are in rad; guide_flag is a bit mask, bit 0 = u through bit 5 = y, values above 63 mark Gaia stars. |
| [nightly_qa](nightly_qa/study.md) | active | 2026-11-12 | What does each night's guider data look like: the per-day QA PDF, the movies and the RubinTV-style review plots? |
| [roi_quality](roi_quality/study.md) | active | 2026-03-24 | Was each guider ROI placed on the expected guide star, judged by matching found stars to the guide-star catalog? |
| [streak_oscillation](streak_oscillation/study.md) | active | 2026-12-14 | Do the readout streaks of bright guide stars show image motion from 5 to 250 Hz, and is any of it common to all guiders? |
| [summit_utils_branch](summit_utils_branch/study.md) | done | 2026-10-24 | Yes: guider-fixes holds all 8 deploy-summit guider commits by patch-equivalence, so no cherry-pick is needed; origin/main has none of them. |

<!-- END generated -->

## Notebooks

| Notebook | Description | Created | Last Modified |
|----------|-------------|---------|---------------|
| `guider_roi_quality.ipynb` | Verify guider ROI placement by comparing measured star positions with the guide star catalog. Accounts for pointing offsets and rotation, classifies stars as catalog-matched or volunteer, and produces diagnostic plots of position residuals per CCD. | 2026-02-06 | 2026-03-24 |

## Data dependencies

- **guider_roi_quality**: Requires guider star catalog access and `lsst.obs.lsst` camera geometry (run on RSP). Uses `roi_quality/code/guider_utils.py` for data loading utilities.

## Docs

Reference docs in `docs/`; transient working state in `docs/status/`. Each carries a
status + last-updated line under its title.

| doc | what it holds |
|---|---|
| [`guider_ellipticity_ensemble/moment_weighting_analysis.md`](guider_ellipticity_ensemble/moment_weighting_analysis.md) | weighted vs unweighted moments in the guider ellipticity decomposition — the analytic justification behind `guiderMoments.py` |
| [`summit_utils_branch/deploy_summit_merge_note.md`](summit_utils_branch/deploy_summit_merge_note.md) | why the summit's guider star detection is more robust than the weeklies: `deploy-summit` carries guider commits never merged to `main` |
| [`centroid_timescale/centroid_motion_timescale.md`](centroid_timescale/centroid_motion_timescale.md) | guide-star centroid motion is scale-free; the fixed 1.6 s slow/fast split and the schema v6 `cen_var_*` columns |
| [`guider_vs_ccd_moments/guider_vs_ccd_moments.md`](guider_vs_ccd_moments/guider_vs_ccd_moments.md) | guider vs adjacent science-CCD second moments: matched Hirata–Seljak–Mandelbaum (HSM) estimator, data sources, frames (T is 1:1; Q1, Q2 need a rotation to the Optical Coordinate System, OCS) |
| [`docs/mosaic_layout.md`](docs/mosaic_layout.md) | geometry of the `summit_utils` guider mosaics and movies: corner pairing, star vs full-frame parameters, circular pixel mask |
| [`docs/pipeline_runbook.md`](docs/pipeline_runbook.md) | commands for the Snakemake pipeline (whole night, single visit), per-visit plot and movie scripts, saturation study, config values |
| [`summit_utils_branch/summit_utils_branch_state.md`](summit_utils_branch/summit_utils_branch_state.md) | git-verified state of `summit_utils` `u/aaronroodman/guider-fixes` against `main` and `deploy-summit` |
| [`bias_streak/bias_streak_plan.md`](bias_streak/bias_streak_plan.md) | planned blank-2-stamp column bias and streak correction keyed on the ROI (region of interest) start row `ROIROW`, with what is and is not validated |
| [`docs/status/handoff_guider_session_2026-09.md`](docs/status/handoff_guider_session_2026-09.md) | consolidated state of the guider + `summit_utils` work: branch state, bias/streak plan, centroid timescale, mosaic geometry, open follow-ups |

See also `CLAUDE.md` in this directory for the traps (frames, cross-topic imports,
schema v6).
