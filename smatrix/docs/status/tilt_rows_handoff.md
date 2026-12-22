# Handoff: Z2/Z3 (image-position) rows and the astrometric state study

> **Status:** current · **Last updated:** 2026-12-22 (after restart) · **Kind:** working state (handoff)

Plan approved by Aaron 2026-12-22. Studies: `smatrix/tilt_rows` (steps 1-2),
`aos/astro_state` (step 3). Rows are G-tilt (ray centroid) by default; Z-tilt and the
ts_wep-style template centre are evaluated against it. The base matrices are
`fitted_smatrix` dense21 / sparse_no22 / sparse_with22 @20261114 (the sparse_fit scan);
new variants will be `*_astro` with pupil rows j = 2, 3 filled.

## Done and committed

- `38d7acf`: both studies created.
- `4f274a3`, `59edce1`: `rubinwork/smatrix/tilt_sensitivity.py` (`PositionTracer`: scan
  optics in the ts_ofc DOF sign, FAM/CWFS/in-focus configurations, chief, centroid,
  Z-tilt, template match; Z2 calibration 4.2075 µm of image per µm of Noll 2 = 0.084
  arcsec). `smatrix/tilt_rows/code/trace_rows.py` + `run_trace.sbatch` (one DOF per task,
  one step per DOF = median scan step, k = −1..1, −2..2 at the 26 check points).
  `corner_offsets.py` (corner donut position against the initial raw WCS, OCS).

## Running

- Nothing. Two submissions of `run_trace.sbatch` failed in every task: 50554011 (run.json
  race; one telescope build per point, out of memory) and 50558248 (template cache, about
  5 MB per point, never freed: 4.2 GB at about 750 of 940 points). Both fixed; a third
  submission needs Aaron's OK. Output: `studies/smatrix/tilt_rows/20261222_trace/dof_NN.npz`.

## Results so far

- One point, one step: G-tilt and Z-tilt differ by about 3% (M2 dx: 177.1 against 183.1 µm
  per 157 µm); template centre 175.5 µm. FAM intra/extra move with the star to 0.1% for the
  hexapods; M1M3 B1 single-side donut ±17% off the star, intra/extra mean equal to it.
- Danish fit shift sign (blitz `fit_dx`, `fit_dy`): +CCS x, +CCS y, no swap. Huber slope
  against the stamp light centroid +0.84 ± 0.01 and +0.81 ± 0.01 arcsec/arcsec, Spearman
  rho +0.76, cross terms −0.04 to 0.00 (1,419 donuts, 20260713). Measured donut position =
  `x_det` + fit shift (50 µm per arcsec). The earlier within-detector scatter comparison
  (7.2 against 12.5 µm) was too weak to decide this.
- Corner offsets against the boresight WCS on 20260713: −7 to −23 arcsec in OCS x, up to
  about 15 arcsec between corners; SW0/SW1 static 150-250 µm (detector ±1.5 mm × chief-ray
  angle).

## Where ts_wep keeps the WCS match

- cutOutDonuts path: donut stamps carry `CENT_X0`, `CENT_Y0` (catalog position through the
  catalog's WCS) and `CENT_DX`, `CENT_DY` (integer-pixel recentering shift).
  `GenerateDonutFromRefitWcsTask` writes the refit WCS on its `post_isr_image` output and
  `wcsFitSuccess` in task metadata.
- Blitz (production d14s corner run, ts_wep `866b49cd`): refits an affine WCS per corner
  detector but does not persist it. `donutBlitzCornerResults` table metadata reads back
  empty; the overlay/detector-image datasets were not written in that run. `x_det` for
  reference-star rows is the star through the refit WCS. Offsets must be rebuilt as
  `corner_offsets.py` does.

## Next concrete actions

1. When 50558248 finishes: merge `dof_*.npz`, slopes per measure, linearity at the check
   points, G-tilt/Z-tilt/template and star/donut comparisons, k=1 rows against the MTAOS
   matrix and `lut_astrometry` sensitivity.
2. Danish-shift test dense21 against prod on a subset (needs batch; ask).
3. Build `fitted_smatrix *_astro` variants; then `aos/astro_state` 3a-3c.

## Tried and rejected

- Reading Z2/Z3 from the existing scan: stamps are centred on their own chief ray, and the
  scan did not save Danish's shift.
- Per-point DOF steps in the trace: one telescope build per point, out of memory.
- Several array tasks calling `study_run` at once: race on `run.json.tmp`.
- Caching the seeing-blurred template of every field point: out of memory at 4 GB.
- Template match by FFT peak on a 2.5 µm ray histogram: about 2 rays per pixel, jumpy.
  Replaced by a seeing-blurred binary template maximized to sub-pixel.
- Local stack runs in this session's shell: mixed w_2026_47 EUPS and w_2026_51 python,
  `lsst.afw` fails to import; use `source ~/u/LSST/setup.sh` in a subshell.
