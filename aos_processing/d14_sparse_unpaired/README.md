# d14_sparse_unpaired

> **Status:** validation night running · **Last updated:** 2026-12-23 · **Kind:** campaign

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

### 2026-12-23: validation night 20261110

- 581 visits × 8 WAVEFRONT detectors (pre-flight: all have `visit_detector_region`);
  RSO-1224 holds 581 `donutBlitzCornerResults` and 2,324 `zernikes` for the night.
- Submitted as run 2836263.0, output
  `u/roodman/LSSTCam/runs/aos/cwfs/d14_sparse_unpaired/validation_20261110/20261223T154326Z`;
  1,164 jobs.
- Fixes on the way: the first submit failed in the quantum-graph build because the clean
  shell dropped `PGUSER` (no registry password); the node service failed because the
  clean shell had no `SCRATCH` and no `/opt/slurm/slurm-curr/bin` on `PATH`. All three are
  in `run_in_env.sh` now.
