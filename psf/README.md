# PSF — Point Spread Function

PSF simulation, measurement, and analysis for the Rubin Observatory.

<!-- BEGIN generated: python -m rubinwork.studies index -->

## Studies

Generated from each `<study>/study.md`; edit those, not this table.

| study | status | last log | answer |
|---|---|---|---|
| [m3_hotair_sim](m3_hotair_sim/study.md) | answered | 2026-12-22 | At the (1, 1) deg field point, a half-pupil hot-air step on M3 grows the PSF smoothly with single-pass OPD up to about 1 um: EE80 radius 0.071 -> 0.087 arcsec and e1 0.00 -> 0.43 (dimensionless) at 1 um; at 50 nm the EE80 radius grows by 0.8%. Peak Strehl is not a usable metric on this aberrated baseline. |
| [psf_moments_scatter](psf_moments_scatter/study.md) | dropped | 2026-03-24 | Dropped: a one-off draft plot, idle since March 2026. |
| [psf_vs_ccd_height](psf_vs_ccd_height/study.md) | parked | 2026-12-20 | not started |
| [wavefront_to_psf](wavefront_to_psf/study.md) | dropped | 2026-10-24 | Dropped: superseded by the aos psf study, which draws the forward PSF from the wavefront. |
| [zernike_psf_moments](zernike_psf_moments/study.md) | done | 2026-12-20 | A finished interactive tool: GalSim draws the optical plus atmospheric PSF from Z4 to Z22 and HSM adaptive moments give FWHM, e1, e2 and centroid. |

<!-- END generated -->

## Notebooks

| Notebook | Description | Created | Last Modified |
|----------|-------------|---------|---------------|
| `zernike_psf_moments.ipynb` | Simulate the Rubin PSF from annular Zernike wavefront coefficients (Z4–Z22) using GalSim, measure FWHM and ellipticity via HSM adaptive moments, and explore the coefficient space with an interactive widget. | 2026-02-24 | 2026-03-19 |
| `psf_moments_scatter.ipynb` | Scatter plots of PSF moments (FWHM, ixx, iyy, ixy, e1, e2) vs sequence number for a given night. Fetches per-CCD data from ConsDB via `PSFMomentsTable`. | 2026-03-18 | 2026-03-18 |
| `wavefront_to_psf.ipynb` | Generate focal-plane PSF mosaics from per-donut Zernike measurements. Computes median Zernikes per detector per visit, draws PSFs with GalSim, and produces one PNG per visit showing PSFs at raft positions with FWHM color-coding and ellipticity whiskers. | 2026-03-19 | 2026-03-19 |

## Data dependencies

- **zernike_psf_moments**: Standalone (GalSim, optionally `lsst.ts.wep`)
- **psf_moments_scatter**: Requires ConsDB access via `common/psf_moments_consdb.py` (run on RSP)
- **wavefront_to_psf**: Requires parquet output from `aos/intrinsics_mktable.ipynb`, plus `lsst.obs.lsst` camera geometry
