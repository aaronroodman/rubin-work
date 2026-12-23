# Plan: per-sensor WCS refit offsets in the `zernikes` metadata

> **Status:** proposed, awaiting Aaron's approval · **Last updated:** 2026-12-23 · **Kind:** plan

Goal: record, for each corner wavefront sensor (CWFS) of each visit, how far the blitz WCS
refit moved the sensor from the raw (TCS boresight) WCS. Uses: the image-position term
(ΔZ2, ΔZ3) of the optical-state recovery (`aos/astro_state`), and a check against the
RubinTV pointing offsets.

## What exists (ts_wep 866b49cd, donut_viz 9793073c)

- `blitz/cutoutPipeline.py` refits an affine WCS per sensor (`AstrometryTask` with
  `FitAffineWcsTask`) from the blitz donut detections against the reference catalog. It
  keeps only the on-sky scatter (`scatter_arcsec`); the fitted WCS is set on the exposure
  and dropped. The refit is accepted if the scatter is below `maxFitScatter` (1.0 arcsec).
- `blitz/catalogBuilder.py` puts per-sensor values in `catalog.meta["det_meta"]` (keyed
  `f"{det_name}_{visit_id}"`): scatter, refit error, orientation, timings.
- `donutBlitzCornerResults` (ArrowAstropy): the metadata is written to the parquet file
  (`table_meta_yaml`) but `butler.get` returns it empty, in w_2026_48 and w_2026_51 alike;
  `arrow_to_astropy` on the file restores it. So `FormatBlitzUnpairedTask`, which reads
  that dataset through the Butler, never sees `det_meta`.
- `zernikes` (AstropyQTable, one per corner, detectors 191, 195, 199, 203) is written by
  the corner task itself from the in-memory catalog (`doZernikesOutput: True`,
  `blitz/zernikesTable.py`). Its metadata reads back intact, with one dict per side:
  `meta["intra"]` (SW1) and `meta["extra"]` (SW0), each holding the sensor name, band,
  boresight angles, mjd and visit.

## Change

1. **ts_wep, new branch `d14_sparse_unpaired_wcs` from 866b49cd**, in our clone:
   - `cutoutPipeline.py`: keep the raw WCS (`post_isr.getWcs()` before `solve`). After
     the solve, at the sensor centre p0:
     - `wcs_dx_pix`, `wcs_dy_pix`: where a star at the raw WCS's sky position of p0 lands
       under the refit WCS, minus p0 [pixels, detector frame];
     - `wcs_dthx_ccs_arcsec`, `wcs_dthy_ccs_arcsec`: the same as a field-angle offset in
       CCS (cameraGeom FIELD_ANGLE, DVCS x/y swapped) [arcsec];
     - `wcs_dra_cosdec_arcsec`, `wcs_ddec_arcsec`: raw minus refit sky position of p0
       [arcsec], the RubinTV sign (encoder-derived minus plate-solved);
     - `wcs_rot_arcsec`, `wcs_scale_ppm`: rotation and scale of the local affine map raw →
       refit at p0;
     - `wcs_n_match`, `wcs_status` (`ok`, `rejected_scatter`, `failed`). The offsets are
       written for rejected refits too, flagged.
     These go into `CutoutResult` (`dataStructures.py`) and `det_meta`.
   - `zernikesTable.py` `build_zernikes_tables`: copy those keys, as plain floats with the
     unit in the key name, into `meta["intra"]["wcs"]` and `meta["extra"]["wcs"]` from
     `catalog.meta["det_meta"]`. Nothing else in the table changes; readers that do not
     know the key ignore it (MTAOS and ts_ofc read the Zernike columns).
   - No change to donut_viz or danish. The donuts, fits and Zernikes are untouched; the
     WCS refit already runs.
2. **Validation, one night (20261110 again; a new batch run, so a new OK):**
   - Zernikes against our first validation run, at its floating-point level
     (`compare_runs.py`).
   - The new metadata present for all 2,324 `zernikes` (581 visits × 4 corners), with
     `wcs_status` counts.
   - Against RubinTV (`value_added` `pointing`, same visits): the mean of the 8 sensors'
     sky offsets against the boresight offset (Huber; Pearson r and Spearman rho; n),
     per-sensor residual offsets (the CWFS position systematics), and the corner-to-corner
     differences against the rotation. On 20260713 `smatrix/tilt_rows/code/corner_offsets.py` found corner
     offsets of −7 to −23 arcsec in OCS x.
3. **Extension run 20261126-20261221** with the WCS branch. Zernikes as in RSO-1224; the
   new nights carry the WCS metadata. A new ask, as planned.
4. **Downstream:**
   - A `cwfs_science` variant that reads the new collection(s) and adds per-sensor
     `wcs_*` columns from `zernikes` metadata.
   - In `smatrix/tilt_rows`: map the offsets to ΔZ2, ΔZ3 per corner in OCS with the Z2
     calibration (−4.208 µm of image per µm of Noll 2), 20 µm binned pixels, and the
     intra/extra telecentric term.
   - `aos/astro_state` 3c uses them; step 3a says the useful signal is the field-mean
     (boresight-like) term, which the 8 sensors give without a plate solve.

## Choices for Aaron

1. Metadata in `zernikes` only, or also columns in `aggregateAOSVisitTableAvg`? Columns
   there are easier to query in bulk, but that table is written by
   `FormatBlitzUnpairedTask`, which would need the values as columns of
   `donutBlitzCornerResults` (its metadata does not survive the Butler read).
2. Older nights (RSO-1224, 20250412-20261114) have no WCS offsets. Options: none; or a
   WCS-only pass, which needs a new config switch to skip the Danish fits (the costly
   part); or a full rerun.
3. Upstream: port the change to ts_wep develop (v18.2.1, the rapid-analysis tag) and open
   a pull request to lsst-ts/ts_wep; an outward-facing step, for later.
4. Report the `donutBlitzCornerResults` metadata readback bug (daf_butler, ArrowAstropy)
   to DM, or keep it as a todo.
