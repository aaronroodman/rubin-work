# Product catalog

> **Status:** current · **Last updated:** 2026-12-22 · **Kind:** reference (catalog)

What each product is, what builds it and how to read it. The detail is in each product's
package docstring (`rubinwork/products/<name>/__init__.py`). Generated companions:

- [`PRODUCTS.md`](../../PRODUCTS.md): every variant and build, with current build and size.
- [`PRODUCT_MAP.md`](../../PRODUCT_MAP.md): the product graph, each variant's recorded
  inputs, and every study and piece of code that reads each product.
- The HTML site, `site/index.html` at the repo root (gitignored): the same
  material cross-linked, with every doc and code file, built by
  `python -m rubinwork.studies site` and by `/review`.

A **product** writes data in variants and dated builds, each closed by a `manifest.json`.
Read one only through `rubinwork.products.catalog` or the product's own reader, never by
building a path. A configuration change is a new variant in the product's
`variants.yaml`. No build moves `current`; that is
`python -m rubinwork.products.catalog set-current <product> <variant> <build>`.

Data root: `/sdf/group/rubin/u/roodman/LSST/rubin-work/products/` (`$RUBINWORK_DATA`).

## How they connect

```mermaid
flowchart LR
    butler[(Butler: FAM and corner exposures)] --> fam_tables
    butler --> cwfs_tables
    fam_tables --> cwfs_tables
    fam_tables --> miw
    cwfs_tables --> miw
    miw --> dof_lut
    miw --> bounce_tables
    miw --> bounce_aba
    fam_tables --> bounce_aba
    miw --> coadds
    fam_tables --> coadds
    fam_tables --> wfs_corner_compare
    cwfs_tables --> wfs_corner_compare
    fam_tables --> fam_covariance
    value_added --> fam_covariance
    wfs_corner_compare --> cwfs_covariance
    value_added --> cwfs_covariance
    fam_tables --> smatrix_ladders
    wfs_corner_compare --> smatrix_ladders
    fam_covariance --> smatrix_ladders
    cwfs_covariance --> smatrix_ladders
    value_added --> smatrix_ladders
    fam_covariance --> ogk_covariance
    cwfs_covariance --> ogk_covariance
    ogk_covariance --> miw
    miw --> fam_state
    ogk_covariance --> fam_state
    value_added --> fam_state
    efd[(EFD and ConsDB)] --> value_added
    fam_tables --> value_added
    miw --> value_added
    efd --> fam_tables
    butler --> cwfs_science
    cwfs_science --> cwfs_visit_blur
    guider[(Butler: guider stamps)] --> guider_moments
    guider_moments --> atmo_sim
    butler --> guider_adjacent_moments
    atmo_sim --> atmo_sim_moments
    zephyr[(ConsDB and Zephyr Scale)] --> block_names
    fea[(FEA: fea_legacy and ZEMAX_FEMAP)] --> full_smatrix
```

`miw` reads `cwfs_tables` only to write its corner sidecar
(`wfs/<cwfs variant>/zk_intrinsic.parquet`). `value_added` reads `fam_tables` and `miw`
for its `fam_dz` and `optical_state` tables, and `fam_tables` reads `value_added` back for
the M1M3 gradients it attaches to `visits.parquet`.

## The products

| product | what it is | built by | variants (current) | read with |
|---|---|---|---|---|
| `fam_tables` | Full Array Mode (FAM) per-donut, per-visit and Double Zernike (DZ) fit tables: `donuts`, `visits`, `fits.parquet` | `fam_tables/Snakefile` (Butler mktable, fit, attach telemetry); `builders/refit_build.py` for a cut-only rebuild | one per processing: `danish_1_2`, `danish_1_3`, `danish_1_3_test`, `danish_1_3_v1000` | `fam_tables.load(variant)` |
| `cwfs_tables` | Corner wavefront sensor (CWFS) donuts from each FAM triplet's in-focus exposure, tagged with the paired FAM visit | `cwfs_tables/Snakefile` (`run_wfs_mktable`) | one per CWFS processing: `d12-refitWcs`, `d12-ai_donut`, `d12-paired_3mm`, `d12-tarts`, `d13-blitz_unpaired`, `d13-ai_donut_t614` (AIDonut, per-detector `zernikes`) | `cwfs_tables.load(variant)` |
| `cwfs_science` | Per-CCD and per-raft summaries of the corner wavefront sensor (CWFS) donuts in every science visit, not tied to FAM: total and intrinsic Zernikes in OCS and CCS, blur and counts, under our flag cut and under the MTAOS selection read from the online `zernikes` table | `cwfs_science/Snakefile`, one job per night (`run_build.sbatch`) | one per CWFS processing: `d13-blitz_rso1071` | `cwfs_science.load(variant)` returns `ccd_visits`, `raft_visits` |
| `cwfs_visit_blur` | Corner wavefront sensor blur per science visit, from one `cwfs_science` build: the intra-focal (SW1) and extra-focal (SW0) side medians, the intra - extra difference paired raft by raft, and the matching Z4, Z11, Z22 means | `python -m rubinwork.products.cwfs_visit_blur.builders.build` | one per `cwfs_science` variant and build: `d13-blitz_rso1071` (from `@20261026`) | `cwfs_visit_blur.reader.load(variant)` |
| `miw` | Measured Intrinsic Wavefront: per-rotator-bin grids, OCS/CCS split, per-donut sidecars (FAM and CWFS) and the MIW-subtracted DZ refit | `miw/Snakefile`, running `ts_intrinsic_wavefront`'s `bin/` runners | `<fam short code>-<scheme>`: `d12-A_50_34_i`, `d12-A_50_34_i_5rot`, `d13-A_50_34_i(_5rot)`, and the old-tree `d13t-*`, `d13v1000-*` arms; external `official-*`, `staged-v1` | `miw.load(variant)`, `miw.load_maps(...)` |
| `dof_lut` | The averaged degree-of-freedom look-up table, from the MIW refit DZ through the sensitivity-matrix SVD | `dof_lut/Snakefile` (`run_build_lut`) | one per MIW variant: `d12-A_50_34_i`, `d12-A_50_34_i_5rot` | `dof_lut.load(variant)`; mode counts with `dof_lut.build_metadata` |
| `bounce_tables` | Paired optical-state change across the T720 and T724 bounces, per DZ term, v-mode and DOF, under five recovery schemes | `bounce_tables/Snakefile` (`rubinwork.bounce.analysis`) | one per MIW variant: `d12-A_50_34_i`, `d12-A_50_34_i_5rot` (`_july` old tree) | `bounce_tables.load(variant)` |
| `bounce_aba` | A–B–A optical-state change per (night, leg) of the T720 elevation sweep (B against A interpolated in time), per DZ term, v-mode and DOF, with Monte Carlo errors from a fitted white plus DZ(1,4) red noise model | `python -m rubinwork.products.bounce_aba.builders.build` (`rubinwork.bounce.aba`) | one per (scheme, intrinsic): `d13-batoid-22_12`, `d13-A_50_50_i_rbr_5rot-rbr_50_50` (both current 20261121) | `bounce_aba.load(variant)` |
| `visit_pairs_lut` | Hexapod LUT change from science-visit pairs, fit in the MTHexapod polynomial basis: Camera hexapod elevation × rotation (both pair sets), M2 hexapod elevation only (elevation pairs); Huber with night-clustered errors; pair set, Δ coefficients with covariance, fit summary and a candidate `elevation_rotation_coeffs` yaml | `python -m rubinwork.products.visit_pairs_lut.builders.build` (`rubinwork.visit_pairs.need_pairs`, `rubinwork.common.hexapod_lut`) | one per (epoch, scheme): `v23post-el22_12-rot5_5` (current 20261216), `v23post-el10_10-rot5_5`, `v23post-el10_8-rot5_5` (elevation pairs in 10/10, 10/8; current 20261216); `v23post-wf10_8` (both pair sets in 10/8, both hexapods in one fit to the 8-mode wavefront, `fit_space: wavefront`; current 20261216); `v23post-2step` (`fit_space: two_step`); `v23post-cells` (polynomial fit to binned cell slopes, 22/12 elevation and Camera 5/5 rotator cells, `fit_space: cells`); `v23post-cells-extrap` (as `v23post-cells`, cells of fewer than 100 pairs filled by extrapolation, wide cells copied); `v23post-cells-extrap140` (cut at 140 pairs or fewer, the adopted ΔLUT; current 20261217, with `laser_rotation_elevation_plus_visit_pairs_v24.yaml`, the override in place of `laser_rotation_elevation_v23.yaml`, and `MTHexapod_v7_init_LUTv24.yaml`, the full `_init.yaml`, for ts_config_mttcs) | `visit_pairs_lut.load(variant)`; figures in `visit_pairs_lut.figures` |
| `visit_dof` | Per science visit, the hexapod DOF needed beyond the nominal v23 LUT, need = R(Dev) + Π(Trim + ΔLUT), with the thermal focus prediction projected the same way, LUT epoch, LUT-offset-night and thermal flags; the per-visit values the `visit_pairs_lut` pairs difference | `python -m rubinwork.products.visit_dof.builders.build` (`rubinwork.visit_pairs.need_visits`, `rubinwork.thermal_focus.thermal_lut`) | one per recovery scheme over the d14s sample (20250415-20261114): `d14s-22_12` (10 hexapod DOF), `d14s-cam5_5` (Camera 5/5); current 20261217 | `visit_dof.load_table("visits", variant)` |
| `dlut_maps` | The ΔLUT as maps: median per-visit need per (El, RotAng) bin of one LUT epoch, less the anchor bin at (70, 0) deg; M2 dz and Cam dz less the thermal prediction; night-resampled errors | `python -m rubinwork.products.dlut_maps.builders.build` (reads `visit_dof`) | one per (epoch, scheme): `old-`, `v23pre-`, `v23post-` × `22_12`, `cam5_5`; current 20261217 | `dlut_maps.load_table("maps", variant)` |
| `lut_astrometry` | Image displacement of a hexapod LUT change by batoid: the ΔLUT on an (El, RotAng) grid as hardware DOF, traced at rotator 0 (OCS) on a 3x3 field grid; boresight shift as the MTAOS collimation offset (ca, ce), M2 and Camera parts, the MTAOS-matrix prediction, the in-field affine terms, and per-DOF sensitivities against the deployed MTAOS pointing_correction_matrix | `python -m rubinwork.products.lut_astrometry.builders.build` (reads `visit_pairs_lut`) | one per LUT pair: `v24-cells-extrap140`; current 20261217 | `lut_astrometry.load_table("summary", variant)` |
| `pointing_model_delta` | TPOINT term changes (CA, IA, NPAE, IE, TF) that absorb a LUT pointing change, fit to the `lut_astrometry` collOffset grid (ca acts as +CA, ce as +IE, measured on sky), weighted by science visits or uniform; the residual per (El, RotAng) and a candidate model file | `python -m rubinwork.products.pointing_model_delta.builders.build` (reads `lut_astrometry`, `value_added`) | one per term set and weighting: `v24-el4-visits`, `v24-el4-uniform`, `v24-el5-visits`; current 20261217 | `pointing_model_delta.load_table("terms", variant)` |
| `rubintv_metadata` | A copy of RubinTV's per-night sidecar metadata (`dayObs_YYYYMMDD.json` from the Summit), unchanged: the per-exposure table RubinTV shows, including the pointing offsets | external, incremental: pushed from the Summit by the tar-over-ssh command in the package docstring, then `python -m rubinwork.products.rubintv_metadata.register` | `lsstcam`, build `live` | `rubintv_metadata.pointing_offsets(day_obs)`, `load_night(day_obs)` |
| `coadds` | Per-FAM-block MIW remnant maps and metrics against the MIW | `coadds/Snakefile` (`run_coadd_blocks_miw`) | one per MIW variant and block selection: `d12-A_50_34_i_5rot`, `d13-A_50_34_i_5rot` (`_v2` old tree) | `coadds.load(variant)` |
| `wfs_corner_compare` | CWFS against FAM wavefront at each corner, with per-corner Huber fits and correlations | `wfs_corner_compare/Snakefile` (`rubinwork.corner_compare`) | one per CWFS variant: `d12-refitWcs`, `d13-blitz_unpaired`, `d13-ai_donut_t614` (AIDonut) current | `wfs_corner_compare.load(variant)` |
| `fam_covariance` | Per-FAM-triplet DZ_kj noise-plus-jitter covariance, from intra minus extra (`ie`) and second differences over consecutive triplets (`d2`), OCS and CCS | `python -m rubinwork.products.fam_covariance.builders.build_fam_covariance` | one per FAM build and program: `d14s-T614`, `d12-T614`, `d13-T614` | `fam_covariance.load(table, variant)`, `fam_covariance.matrix(variant, method, frame)` |
| `cwfs_covariance` | Per-triplet noise-plus-jitter covariance of the in-focus CWFS Zernikes over (corner, j), from CWFS minus the interpolated FAM (`cf`) and second differences of the CWFS (`d2`) and of the FAM (`d2_fam`), OCS and CCS | `python -m rubinwork.products.cwfs_covariance.builders.build_cwfs_covariance` | one per corner comparison: `d14s-T614`, `d12-T614`, `d13-T614`, `d13ai-T614` (AIDonut) | `cwfs_covariance.load(table, variant)`, `cwfs_covariance.matrix(variant, method, frame)` |
| `fitted_smatrix` | Double-Zernike sensitivity matrices (31 field x 29 pupil x 50 DOF) from Danish fits of ray-traced donuts, in the ts_ofc formats, with a v13 OFC config directory per variant | `python -m rubinwork.products.fitted_smatrix.builders.build`, from the `smatrix/sparse_fit` responses | one per fit set: `dense21`, `sparse_no22`, `sparse_with22` | `fitted_smatrix.load(variant)`, `fitted_smatrix.state_estimator(variant)` |
| `smatrix_ladders` | S-matrix test-block ladders (FAM triplets stepping one DOF): triplets with Trim and LUT, per-triplet Huber DZ (k <= 6) and per-corner CWFS Zernikes in OCS and CCS, and the per-term slope against the stepped DOF | `python -m rubinwork.products.smatrix_ladders.builders.build_smatrix_ladders` | one per FAM and CWFS set: `d14s`, `d13` | `smatrix_ladders.load(table, variant)` |
| `ogk_covariance` | Positive-definite fam_covariance and cwfs_covariance matrices: the orthogonalized Gnanadesikan-Kettenring (OGK) robust covariance of the same samples, with split-half validation (and the Higham repair, for comparison) | `python -m rubinwork.products.ogk_covariance.builders.build_ogk_covariance` | one per covariance pair: `d14s-T614`, `d13-T614`, `d12-T614`, `d13ai-T614` (AIDonut) | `ogk_covariance.matrix(variant, source, method, frame)` |
| `fam_state` | Optical state of every FAM triplet by maximum a posteriori (MAP) recovery against one MIW: 50 DoF and v-modes with posterior sigma, residual DZ, and the posterior covariance (DoF and v-mode) and resolution matrix | `python -m rubinwork.products.fam_state.builders.build_fam_state` | one per MIW and prior: `d14s-map_c05` | `fam_state.load(variant)`, `fam_state.posterior(variant)` |
| `value_added` | DuckDB database of per-visit EFD telemetry, recovered optical state and FAM DZ projections (`visit_telemetry`, `optical_state`, `fam_dz`, `m1m3_thermal_r2`) | builders in `value_added/builders/` write `v1/live`; a snapshot is copied to `v1/snapshots/<date>` and set current | `v1` | `rubinwork.products.value_added.reader` (`load`, `visits`, `fam_dz`, `optical_state`) |
| `guider_moments` | Per-night guider-sensor second and third moments, star tables and metrics | `guider_moments/Snakefile`, one night at a time | schema versions: `v6` (built), `v4` (copied, 20260512–20260712); nights are partitions, no `current` | `guider_moments.load_night(night)`, `guider_moments.nights()` |
| `guider_adjacent_moments` | Per-night galsim-HSM second and third moments of PSF stars on the science CCD beside each guide sensor, median and RMS per (visit, guider): the science side of the guider-versus-CCD comparison | `guider_adjacent_moments/Snakefile`, one night at a time (`guider/run_snake.sh` runs it) | schema version `v1`; 20260512–20260712 copied from the old study output; nights are partitions, no `current` | `guider_adjacent_moments.reader.load(night)`, `reader.nights()` |
| `atmo_sim` | Simulated atmospheric-PSF pixels for real visits: 8 guide-sensor `guider_raw` files (also ingested into the Butler chain `u/roodman/atmo_sim/v1`) and one star per science CCD | `python -m rubinwork.products.atmo_sim.simulate`, then `.write_manifest`, one visit at a time | `v1`; visits are partitions, no `current` | `atmo_sim.load_truth(day_obs, seq_num)`, `atmo_sim.science_stars(...)`, `atmo_sim.collection()` |
| `atmo_sim_moments` | The `guider_moments` tables measured on `atmo_sim` visits, and a per-CCD PSF table in the ConsDB `ccdvisit1_quicklook` columns | `python -m rubinwork.products.atmo_sim_moments.build`, one visit at a time | `v1`; visits are partitions | `atmo_sim_moments.load_table(table, day_obs, seq_num)` |
| `giant_donuts` | Giant-donut sides (M2 and camera z Trim ±4 mm): exposures with their hexapod Trim, sides, stamps, the fit-a center and fit c nominal Zernikes, and the danish masks used | `builders/import_study_runs.py` registers the `aos/giant_donut_pupil` runs listed in `variants.yaml`; the pipeline moves into a builder later | `v402s_fitc` | `giant_donuts.load(variant)`, `giant_donuts.stamp(key, variant)`, `giant_donuts.mask_params(...)` |
| `batoid_intrinsic` | Wavefront of a batoid optical model: in-focus optical path difference (OPD) Zernikes, and the defocused transverse-aberration (TA) Zernikes that ts_wep and Danish build donut models from, for the FAM (camera ±1.5 mm), CWFS (detector ±1.5 mm) and giant (M2 and camera ±4 mm) configurations, with double-Zernike fits | `builders/build.py` (`rubinwork.donut_sim.optics`) | one per model and obscuration file: `v4_speed` | `batoid_intrinsic.load(variant, band=, kind=, config=, side=)`, `batoid_intrinsic.load_dz(variant)` |
| `sim_donuts` | Noise-free donuts ray-traced through a `batoid_intrinsic` model (its own apertures, baffles and spider), at that variant's field points and defocus configurations, Kolmogorov blur, 10 µm pixels | `builders/build.py` (`rubinwork.donut_sim.raytrace`), in batch with `run_build.sbatch` | one per blur, wavelength treatment and point set: `v4_speed_mono`, `v4_speed_mono_edge` (FAM and giant on the 1.400-1.725 deg edge grid) | `sim_donuts.load(variant)`, `sim_donuts.stamp(variant, band, config, side, point_id)` |
| `sim_donut_fits` | Danish fits of the `sim_donuts` stamps, one donut at a time as ts_wep fits an unpaired donut: Zernike deviation (OPD minus batoid intrinsic), FWHM, shift, chi²/dof and residual metrics, with data and model stamps | `builders/build.py` (`rubinwork.donut_sim.fit`), in batch with `run_build.sbatch` | one per fit set, binning, spider and tolerance: `v4_speed_sparse`, `v4_speed_dense`, `v4_speed_sparse_prod`, `v4_speed_sparse_bin1` | `sim_donut_fits.load(variant)`, `sim_donut_fits.stamp(variant, sim_variant, band, config, side, point_id)` |
| `sim_donut_visits` | Simulated CWFS visits: per visit one donut on each of 8 points per corner half-chip inside 1.725 deg, ray-traced once through a `batoid_intrinsic` model, then an elliptical von Kármán kernel, sub-pixel offset, star flux, sky, Poisson and read noise; noisy stamp and its expectation | `builders/build.py` (`rubinwork.donut_sim.raytrace`, `observe`), in batch with `run_build.sbatch` | one per seeing, flux, sky and point set: `v4_speed_cwfs8_vk` | `sim_donut_visits.load(variant)`, `sim_donut_visits.stamp(variant, ccd, visit, point_id)` |
| `sim_donut_visit_fits` | Danish fits of the `sim_donut_visits` stamps (noisy, or their noise-free expectation), one donut at a time as ts_wep fits an unpaired donut: Zernike deviation (OPD minus batoid intrinsic) and the intrinsic, FWHM, shift, chi²/dof, with data and model stamps | `builders/build.py` (`rubinwork.donut_sim.fit`), in batch with `run_build.sbatch` | one per input, plane, fit set, binning, spider and tolerance: `v4_speed_cwfs8_vk_dense_prod`, `v4_speed_cwfs8_vk_dense_prod_nonoise` | `sim_donut_visit_fits.load(variant)`, `sim_donut_visit_fits.stamp(variant, ccd, visit, point_id)` |
| `block_names` | The Zephyr Scale test-case name of every BLOCK `science_program` in ConsDB `visit1`, one `<program>: <name>` line each (`test_block_names.txt`); a build keeps every name of the build before it | `python -m rubinwork.products.block_names.builders.build` | `v1` | `block_names.reader.load()` |
| `full_smatrix` | Every M1M3 and M2 bending mode in the `batoid_rubin` `bend` format, and the double-Zernike sensitivity of the 10 rigid-body DOF plus all of them | `python -m rubinwork.products.full_smatrix.builders.build` (modes interactive, sensitivity in batch: `run_build.sbatch`) | `bend_full` (IM basis, 156 + 72 modes, 238 DOF), `bend_zemax` (ZEMAX/OFC basis, 153 + 69, 232 DOF) | `full_smatrix.reader.load_smatrix(variant)`, `bend_dir(variant)` |

## Where to start

- Rebuilding after a change upstream: [`PRODUCT_MAP.md`](../../PRODUCT_MAP.md), "Readers
  by product", lists what reads the product you changed.
- Which studies a product change affects: the same file's last table, which also marks a
  study whose code reads a product its `uses:` does not declare.
- A product's schema and build steps: its package docstring.
