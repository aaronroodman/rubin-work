# optatmo handoff: reorganization, rerun and science campaign

> **Status:** current · **Last updated:** 2026-12-04 · **Kind:** handoff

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

1. New `optatmo_fits` variant starting from Danish 1.2 corner Zernikes, not ConsDB
   (`psf_vs_cwfs` Log 2026-12-04: the ConsDB start, not the basis, made the rerun worse;
   the `StateEstimator` basis is fine). For FAM in-focus visits the old corner tables
   `optatmo/data/cwfs_<visit>.parquet` are Danish 1.2; a product source for them, and for
   science visits (`cwfs_science`), is to be decided with Aaron.
2. GPU: `rubinwork/products/optatmo_fits/run_build_gpu.sbatch`, about 20 s per visit.
   GPU scripts default to `kipac:kipac@hopper` (normal QoS, not preemptable; Aaron added
   2026-12-04). Others: `rubin:developers@hopper` (waits on the Rubin 4-GPU limit),
   `rubin:developers@hopper^preemptable` (cancelled, not requeued, on preemption).
3. Science comparison against `cwfs_science` `d14-sparse_rso1224`: later (Aaron).

## Tried and rejected, and constraints found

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
