# Nightly Image Quality (nightlyiq)

Study image quality **image-by-image for a given night** (`day_obs`), combining
science-image PSF metrics with guider, AOS, and pointing diagnostics. Data is
pulled per image from the ConsDB (`visit1_quicklook`) at USDF.

<!-- BEGIN generated: python -m rubinwork.studies index -->

## Studies

Generated from each `<study>/study.md`; edit those, not this table.

| study | status | last log | answer |
|---|---|---|---|
| [aos_openloop](aos_openloop/study.md) | dropped | 2026-07-27 | Dropped: superseded by rubinwork.open_loop. |
| [guider_iq](guider_iq/study.md) | parked | 2026-07-14 | How much of the science-image PSF width do the guider seeing and the pointing jitter explain, image by image? |
| [iq_environment](iq_environment/study.md) | active | 2026-11-11 | How do science-visit FWHM, AOS_FWHM, ellipticity and donut blur correlate with airflow, thermal telemetry and the intra - extra donut blur difference? |
| [iq_stochastic](iq_stochastic/study.md) | active | 2026-11-16 | Seeing, not the AOS, sets most of the per-visit FWHM. The donut blur tracks FWHM with Spearman rho 0.78 to 0.90, per band. In u through z, FWHM is close to the blur and AOS_FWHM added in quadrature: what is left has median -0.015 to +0.014 arcsec and nMAD 0.08 to 0.11 arcsec, against an FWHM nMAD of 0.21 to 0.29 arcsec. At fixed seeing, FWHM and median ellipticity both still rise with AOS_FWHM. Two open issues: FWHM minus blur drifts by about 0.2 arcsec between epochs, and the y band sits about 0.2 arcsec below the other bands. |
| [nightly_aos_tables](nightly_aos_tables/study.md) | dropped | 2026-07-13 | Dropped: superseded by the value-added database. |
| [psf_field_check](psf_field_check/study.md) | answered | 2026-12-19 | Yes. Over 141,346 exposures the psf_field model mean e1, e2 matches RubinTV PSF e1, e2 to Spearman rho 0.993, 0.992 with nmad difference 0.003 (dimensionless); FWHM to rho 0.994, nmad 0.009 arcsec; gradient to rho 0.87, nmad 0.023 arcsec. The 20261027 per-CCD Az/El maps match the RubinTV per-star maps. |
| [psf_field_drivers](psf_field_drivers/study.md) | active | 2026-12-19 | Which wavefront (ConsDB and Danish 1.4 sparse corner Zernikes and 22/12 optical states), pointing (elevation, azimuth, rotator), airflow and thermal quantities drive the psf_field focal-plane fit coefficients of PSF size, anisotropy, coma, trefoil and kurtosis? |

<!-- END generated -->

## Notebooks

| Notebook | Description | Created | Last Modified |
|----------|-------------|---------|---------------|
| `guider_iq.ipynb` | Per-image PSF quality vs. guider metrics over a `day_obs` range, split **by filter band** into two multipage PDFs. **Group 1** (guider quality cuts): per-band robust (Theil-Sen) fits of `FIT_VARIABLE` (default `donut_blur`, else `fwhm`) vs. `guider_total_seeing` and vs. the detrended pointing RMS (`sqrt(alt_rms² + az_rms²)`, arcsec), correcting each guider variable to that equivalent; signed quadrature residuals `FWHM² − equiv²` (always vs. science FWHM); 2-D histograms of the relations/equivalents and of each residual vs. `aos_fwhm²`; residual histograms in `N_AOS_QUANTILES` quantiles of `aos_fwhm`. **Group 2** (no guider-star cut, `donut_blur < DONUT_BLUR_MAX`): `FWHM² − donut_blur²` vs. `aos_fwhm²` as 2-D histogram and in aos_fwhm quantiles. **Group 3**: the group-1 quadrature residuals vs. the corner-WFS Z4 sum-of-squares (`z4_ss` = Σ of the four corner Z4², µm², from `ccdvisit1_quicklook.z4`) instead of `aos_fwhm²`. Selectable `img_type`; coverage-based axis limits (`AXIS_COVERAGE`, default 0.99). | 2026-07-13 | 2026-07-14 |
| `nightly_tablemaker.ipynb` | Extract per-exposure AOS data (EFD + ConsDB + Butler) into a single parquet table with vmodes, per-corner Zernikes, and summary arrays. Based on `nightly_report_ts_version`. | 2026-03-07 | 2026-03-13 |
| `aos_nightly_plots.ipynb` | Plots of AOS FWHM and Zernike deviations from multiple nights. Loads nightly_tablemaker output, computes mean 4-corner Zernike deviations, and produces time-series and histogram plots of vmodes and DOF states. | 2026-03-14 | 2026-03-14 |
| `aos_openloop.ipynb` | Reconstruct closed-loop PID behavior of the AOS system. Builds sensitivity matrix SVD, projects 4-corner Zernikes onto vmodes, runs per-vmode PID simulation, and validates against actual DOF corrections. | 2026-03-11 | 2026-03-13 |

## Conventions

- ConsDB access goes through `make_consdb_client` (USDF endpoint
  `https://usdf-rsp.slac.stanford.edu/consdb`), with an RSP token (scope
  `read:tap`) from `~/.lsst/consdb_token`, else `$ACCESS_TOKEN`.
- Science FWHM is derived from `psf_sigma_median` as
  `psf_sigma_median * 2*sqrt(2*ln2) * 0.2` (arcsec); ConsDB has no direct
  `psf_fwhm_median` column.
- Notebooks follow the repo template (`rubinwork/common/notebook_template.ipynb`).
- Outputs go in `output/` (gitignored).

## Data dependencies

- **guider_iq**: ConsDB `cdb_lsstcam` schema (`visit1`, `visit1_quicklook`) — see
  the guider metric definitions in `lsst.summit.utils.guiders`.
- **nightly_tablemaker**: EFD, ConsDB, and Butler access (run on RSP).
- **aos_nightly_plots**: parquet output from nightly_tablemaker.
- **aos_openloop**: parquet output from nightly_tablemaker + `ts_config_mttcs` OFC config.
