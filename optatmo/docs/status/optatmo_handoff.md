# optatmo handoff: reorganization, rerun and science campaign

> **Status:** current · **Last updated:** 2026-12-06 · **Kind:** handoff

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

All batch jobs finished 2026-12-03; nothing uncommitted for optatmo.

- Rerun (Slurm 48352752): 926 of 926 visits fit. It fits worse than the old basis: see
  the `psf_vs_cwfs` Log of 2026-12-03 (`6731955`).
- Science (48352753, 48352754): stars for 642 of 646 visits; 520 fit, 122 skipped for
  stars on fewer than 180 detectors.
- Frame check passes (`7859f49`); visit 2026051800364 awaits Aaron's approval.
- GPU timing (48423591): 0.022 s against 5.74 s on 4 CPU cores per cost and gradient
  (`fast_moments` Log).

## Next concrete action

1. Running (2026-12-06): Slurm 48990185, `optatmo_fits` `d14s-se50_34-ftf` (`88a1acb`)
   on 926 FAM in-focus + 200 science visits,
   `optatmo/science_fit/output/20261206_d14s_visit_lists/all_visits.txt`, 4 GPUs on
   `kipac:kipac@hopper`, resumable. Smoke test (48989706) passed: 2026031500200 cost
   719 (chi2 sum, 715 bins) against 1599 (742 bins) in `se50_34-ftf`; atmosphere FWHM
   0.44 against 0.56 arcsec.
2. Then: corner comparison against the d14s CWFS (FAM `cwfs_tables` `d14s-fam_infocus`,
   science `cwfs_science` `d14-sparse_rso1224`), and the Z16/Z17 sign check.
3. Later, not urgent (Aaron): fix `cwfs_tables` `d14s-fam_infocus` to use the in-focus
   visit's exact rotator angle; it uses the FAM key visit's (median +0.20 deg, max
   0.87 deg against ConsDB over 898 visits). Noted in its `variants.yaml`.

## Tried and rejected, and constraints found

- **d14s MIW grid ends at 1.75 deg.** Bins beyond it (4-9%) are dropped
  (`miw_outside: drop`), not given a zero intrinsic. Its Z4 differs from the product's
  per-donut sidecar by 0.03 µm median (CCD height between grid points).
- **ConsDB corner Zernikes as the start.** Online Danish, old and changing over time; the
  fits settle in a different minimum. Use Danish 1.2 corner tables.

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
