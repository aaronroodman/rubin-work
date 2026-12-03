# optatmo handoff: reorganization, rerun and science campaign

> **Status:** current · **Last updated:** 2026-12-02 · **Kind:** handoff

## Done and committed

- `03b826b`: fit code is the library `rubinwork/optatmo/` (adds `vmode_basis`,
  `staged_fit`, `cwfs_corners`, tests); products `psf_star_moments` and `optatmo_fits`;
  old campaign scripts in `optatmo/psf_vs_cwfs/code/`; new study `optatmo/science_fit`.
- `9d5319f`, `17220db`: Butler star-catalog survey, sample selection (646 visits, count),
  `compare_rerun.py`, star-extraction batch script.
- `1a61990`, `0a7d7ff`: `psf_vs_cwfs` Log; refactor check passes (see its Log).
- Data written: `psf_star_moments/nv-s80-c45` holds the 928 old FAM in-focus star tables
  (imported, not re-measured) and one science visit, 2026030100034.

## In progress

Nothing uncommitted for optatmo. Batch jobs submitted 2026-12-02 (Aaron's OK); logs in
`optatmo/logs/`, all resumable (`--skip-existing`):

1. Slurm 48352752 (array 0-99): rerun of the 926 `famcwfs_prod` visits into `optatmo_fits/se50_34-ftf`, list
   `optatmo/psf_vs_cwfs/output/20261202_rerun_list/rerun_visits.txt`.
2. Slurm 48352753 (array 0-49): star extraction for the science sample,
   `optatmo/science_fit/output/20261202_sample/sample_visits.txt`.
3. Slurm 48352754 (array 0-59): science fits of that sample, `MIN_DETECTORS=180`,
   `afterany` job 2.

## Next concrete action

After job 1: `python optatmo/psf_vs_cwfs/code/compare_rerun.py` (old against new per
corner and Noll term; Z4 PSF-against-CWFS slope was 0.81, dimensionless), then a Log
entry. After job 3: a comparison script in `science_fit` against `cwfs_science`
`d14-sparse_rso1224` (not written yet).

Study `optatmo/fast_moments` (created `b3df1ea`) is open for a faster moment engine
before a larger science campaign; its `study.md` Log holds the plan. Nothing run yet.

## Tried and rejected, and constraints found

- **v-mode basis.** The old hand-built SVD (focal k 1 to 6) is replaced by the
  `StateEstimator`. Raw `StateEstimator` amplitudes condition the fit badly (column norms
  from 17.4 µm down), so the fit runs on unit-norm columns and converts back. Keeping only
  k 6 and below was wrong: up to 18.6% of a column's power is above k 6.
- **New v1 = minus old v1.** Compare in wavefront space, not raw amplitudes.
- **Rotator.** The old star tables' `rot_deg` was NaN (boresight attribute absent); old
  fits used `fam_tables` `rotTelPos`. ConsDB quicklook has no row for 20260430 or
  2026051300128; those take `fam_tables`.
- **Star catalogs.** Only `LSSTCam/runs/nightlyValidation` (20250506 to 20260713) is
  usable. DRP has only 3,350 visits (count); prompt processing has no visit-level
  `single_visit_star`. May 2025 visits have the catalog but no `preliminary_visit_image`,
  so no stamps. ConsDB `n_inputs` overstates star-catalog CCD coverage (one sampled visit
  had 46 detectors).
- **Git locks.** `manifest.write` runs git, so a running builder can collide with
  `git mv` or commit; retry.
- `optatmo/__init__.py` (stale package marker) and `optatmo/data/cwfs_*.parquet`,
  `data/svd/` are kept for the old-tree validation; ask before deleting.
- `rubinwork/common/frames.py` and `rubinwork/optatmo/frames.py` overlap; not merged.
