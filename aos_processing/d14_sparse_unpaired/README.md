# d14_sparse_unpaired

> **Status:** 20261126-20261219 processed with the WCS branch; 20261220-21 wait for raws · **Last updated:** 2026-12-23 · **Kind:** campaign

CWFS blitz processing with Danish 1.4, unpaired, the sparse 15-term Zernike set (Noll
4-11, 14, 15, 20, 21, 22, 27, 28), the v4_speed pylon mask and spider shadows: the
configuration of RSO-1224 (Chris Suberlak, 2026-11-27 to 2026-12-01). RSO-1224 covers
20250412 to 20261114; its chained collection is
`LSSTCam/runs/aos/cwfs/danish_1_4_0_31efff2/wep_blitz_866b49cd/dv_blitz_9793073c/bin_x2/unpaired/sparse/donutBlitz/all`,
which `cwfs_science d14-sparse_rso1224` reads.

## Software

| | version |
|---|---|
| stack | w_2026_48 (the `pipe_base` of the RSO-1224 `packages` dataset); 1,020 packages match it, only `astropy-iers-data` differs |
| ts_wep | `866b49cd` (v17.13.0-192), branch `blitz`, deleted from GitHub |
| donut_viz | `9793073c` (v4.13.0-10), branch `tickets/RSO-1059` at the time |
| danish | `31efff2` (v1.4.0-1), branch `v4_mask_model`; built in place |
| ts_wep, WCS branch | `a381e7df`, branch `d14_sparse_unpaired_wcs` from `866b49cd`, in `ts_wep_wcs`: adds per-sensor WCS offsets to the `zernikes` metadata ([plan_wcs_meta.md](plan_wcs_meta.md)); set `D14_TS_WEP=ts_wep_wcs` |

None of the three commits is on GitHub any more. Clones are in
`/sdf/group/rubin/u/roodman/LSST/aos_processing/d14_sparse_unpaired/{ts_wep,donut_viz,danish}`,
branch `d14_sparse_unpaired`, cloned from `/sdf/group/rubin/shared/scichris/aos_packages`.
ts_wep's git-LFS test data is not checked out.

## Files

- `setup_d14_sparse_unpaired.sh`: the environment (EUPS tag w_2026_48 plus the three
  clones). Nothing is pip-installed.
- `scripts/run_in_env.sh <command>`: runs a command in a clean shell with that
  environment, passing through the login shell's registry, S3 and scratch settings and
  the Slurm bin directory. Use it for `bps`, the node service and the comparison.
- `pipelines/lsstCamCwfsUSDF_SparseUnpairedBlitz_RSO1223.yaml`: Chris's pipeline, with its
  import pointed at our donut_viz clone.
- `bps/rso1224_bps_blitz_20260712_20261114.yaml`: Chris's last RSO-1224 chunk, the
  template. `scripts/make_bps.py --name <name> --days <day_obs...>` writes
  `bps/bps_<name>.yaml` from it, changing only the output name, the day list and the
  pipeline path.
- `scripts/service_validation.sh`: glidein node service, torino, at most 6 nodes.
  `scripts/service_rso1224_cpu.sh` is Chris's full-campaign version.
- `scripts/check_dimension_records.py`: pre-flight; run on every yaml before submitting.
- `scripts/compare_runs.py`: compares two runs' `donutBlitzCornerResults`, `zernikes` and
  `aggregateAOSVisitTableAvg` per data ID.
- `PROVENANCE_md5.txt`: md5 of each file copied from Chris's directories.

## Running

Run directories, with the BPS submit tree and logs, are under
`/sdf/group/rubin/u/roodman/LSST/aos_processing/d14_sparse_unpaired/runs/<name>/`.
From there, on one sdfiana host (the node service must run where `bps submit` ran):

```bash
S=~/notebooks/rubin-work/aos_processing/d14_sparse_unpaired/scripts
$S/run_in_env.sh bash $S/service_validation.sh > service_validation.out 2>&1 &
$S/run_in_env.sh python $S/check_dimension_records.py ../../bps/bps_<name>.yaml
$S/run_in_env.sh bps submit ~/notebooks/rubin-work/aos_processing/d14_sparse_unpaired/bps/bps_<name>.yaml > nohup_blitz_<name>.out 2>&1
$S/run_in_env.sh bps report --id <run id>
```

Each run is listed in `../dashboard/report_list.txt` for the progress page.

## Log

### 2026-12-23: 20261126-20261221 with the WCS branch

- Three chunks (`bps/bps_wcs_*.yaml`; the 57 in-focus FAM legs of 20261205-06 excluded via
  `make_bps.py --exclude`), runs 2838595.0, 2838597.0, 2838593.0, outputs
  `u/roodman/LSSTCam/runs/aos/cwfs/d14_sparse_unpaired/wcs_{20261126_20261130,20261201_20261214,20261215_20261221}`.
  13,322 of 13,322 jobs succeeded in 1 h 57 min on up to 40 torino glideins.
- **20261220 and 20261221 are mostly missing**: when the graphs were built, `/repo/main`
  held WAVEFRONT raws (R00_SW0) for 3 of 522 visits on 20261220 and 136 on 20261221, so
  almost no quanta. Rerun once the raws are ingested. 20261209-12 have no acq or science
  exposures.
- WCS check (`scripts/wcs_meta_check.py`, output `runs/wcs_20261126_20261221/wcs_check/`):
  26,102 `zernikes`, 18 nights; 47,641 of 51,392 sensors ok, 2,749 failed, 1,002 rejected.
- Mean sky offset of ≥ 6 ok sensors against RubinTV, n = 5,853 visits:
  - east: CWFS = 0.07 ± 0.01 arcsec + (1.0229 ± 0.0004) × RubinTV (Huber); Pearson r =
    0.9991, Spearman rho = 0.9990; nMAD of CWFS − RubinTV 0.56 arcsec;
  - north: CWFS = −0.09 ± 0.01 arcsec + (1.0285 ± 0.0004) × RubinTV; r = 0.9994, rho =
    0.9992; nMAD 0.83 arcsec.
  Per-night slopes range 0.979-1.045 (east) and 1.013-1.042 (north), more than their
  errors (0.001-0.005); the cause of the 2-3 % excess is open.
- Per-sensor CCS offsets less the visit mean reproduce 20261110 to ≤ 1 arcsec: 4-6
  arcsec on SW0, 0.3-1.6 arcsec on SW1; nMAD 1.1-1.6 arcsec per sensor per visit.

### 2026-12-23: WCS branch, validation night 20261110

- ts_wep `a381e7df` (branch `d14_sparse_unpaired_wcs`) writes, per sensor,
  `meta["intra"]["wcs"]` and `meta["extra"]["wcs"]` in `zernikes`: the raw-minus-refit
  WCS offset at the sensor centre (pixels, CCS field angle, sky), rotation, scale, match
  count and status. Blitz unit tests pass (111).
- Run 2837428.0, output
  `u/roodman/LSSTCam/runs/aos/cwfs/d14_sparse_unpaired/validation_wcs_20261110/20261223T182242Z`;
  1,164 of 1,164 jobs succeeded in 1 h 12 min. `packages` records ts_wep
  `ts_wep_wcs@a381e7df`.
- Against the first validation run (`runs/validation_wcs_20261110/compare_validation.txt`):
  `zernikes` and `aggregateAOSVisitTableAvg` bit-identical (712,360 and 682,080 values);
  in `donutBlitzCornerResults` only the timing columns differ.
- WCS metadata (`scripts/wcs_meta_check.py`, output `runs/validation_wcs_20261110/`
  `wcs_meta_check.{txt,pdf}`, `wcs_meta.parquet`): on all 4,640 sides with donuts. Status:
  4,314 ok, 252 failed, 74 rejected (scatter ≥ 1 arcsec). Matched stars per ok sensor:
  median 30.
- Mean sky offset of ≥ 6 ok sensors against RubinTV, both raw minus refit, n = 543 visits:
  - east: CWFS = 0.42 ± 0.03 arcsec + (1.042 ± 0.001) × RubinTV (Huber); Pearson r =
    0.9993, Spearman rho = 0.9975; nMAD of CWFS − RubinTV 0.45 arcsec;
  - north: CWFS = 0.19 ± 0.01 arcsec + (1.026 ± 0.001) × RubinTV; r = 0.9995, rho =
    0.9994; nMAD 0.40 arcsec.
  The slopes above 1 (4.2 % east, 2.6 % north) are not understood yet.
- Per sensor, CCS field-angle offset less the visit's sensor mean: constant terms of 3 to
  6 arcsec on the extra-focal (SW0) sensors and 0 to 2.3 arcsec on the intra-focal (SW1),
  nMAD 0.8 to 1.05 arcsec per sensor per visit. These are the CWFS position
  systematics.
- Per-sensor rotation (5–95 %: −436 to +318 arcsec) and scale (−1,696 to +640 ppm) are
  dominated by noise from the few stars per sensor; the offsets are the useful part.
- Left in `/repo/main`: the one-visit local test collection
  `u/roodman/LSSTCam/runs/aos/cwfs/d14_sparse_unpaired/wcs_localtest`, to remove.

### 2026-12-23: validation night 20261110

- 581 visits × 8 WAVEFRONT detectors (pre-flight: all have `visit_detector_region`);
  RSO-1224 holds 581 `donutBlitzCornerResults` and 2,324 `zernikes` for the night.
- Submitted as run 2836263.0, output
  `u/roodman/LSSTCam/runs/aos/cwfs/d14_sparse_unpaired/validation_20261110/20261223T154326Z`;
  1,164 jobs.
- All 1,164 jobs succeeded, 0 failed, in about 1 h 15 min on 6 torino glideins of 16
  cores (12 quanta at a time).
- **Comparison with RSO-1224** (`compare_runs.py`, output
  `runs/validation_20261110/compare_rso1224.txt`): same 581 visits and 2,324 `zernikes`
  datasets. `zk_deviation_OCS` matched by visit and detector, |new − ref| over 69,600
  values: median 1.1e-6 µm, 90th percentile 1.4e-5 µm, 99th percentile 8.4e-3 µm; 99.1 %
  below 0.01 µm of wavefront. Not bit-identical: the fits vary at floating-point level
  from node to node.
- The tail is five detectors where the fit diverged in **both** runs, to hundreds of µm
  (visit 2026111000088 R04_SW1: 889 µm in RSO-1224, 360 µm here), flagged `used` in both.
  The two divergent results differ; neither is a reproduction error. `cwfs_science`
  should cut such values.
- Row-by-row comparison of the per-donut tables mismatches where the row order differs;
  48 visits look like different donut sets by (detector, x, y) rounded to 0.1 pixel, but
  their Zernikes agree as well (median 1.7e-6 µm), so it is centroid noise, not different
  donuts.
- Verdict: our BPS processing reproduces RSO-1224.
- Fixes on the way: the first submit failed in the quantum-graph build because the clean
  shell dropped `PGUSER` (no registry password); the node service failed because the
  clean shell had no `SCRATCH` and no `/opt/slurm/slurm-curr/bin` on `PATH`. All three are
  in `run_in_env.sh` now.
