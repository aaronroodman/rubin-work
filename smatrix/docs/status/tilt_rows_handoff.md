# Handoff: Z2/Z3 (image-position) rows and the astrometric state study

> **Status:** current · **Last updated:** 2026-12-22 (Danish-shift test done) · **Kind:** working state (handoff)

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

- Nothing. Trace 50576850 and Danish-shift job 50585683 both finished in every task.
  Trace output `tilt_rows/20261222_trace`, analysis `tilt_rows/20261222_rows`
  (`77593b6`). Danish-shift output `sparse_fit/20261222_refit_shift` (`refit_shift.py`,
  `5dd9953`), analysis `sparse_fit/20261222_shift_analysis` (`analyze_shift.py`,
  `62fab5a`).
- Aaron chose Z-tilt for rows j = 2, 3 (2026-12-22), before the Danish-shift result.

## Results so far

- **Sign of the Z2 calibration** (`77593b6`): a stop-plane OPD screen of +1 µm Noll j reads
  back as −1 µm from `batoid.zernikeGQ`. In the batoid Zernike sign (that of the S-matrix),
  +1 µm of Z2 moves the image −4.208 µm in x. The trace files hold the old sign;
  `analyze_rows.py` corrects Z-tilt as 2·chief − Z-tilt_old. The "3% G-tilt against Z-tilt"
  of the first one-point test was this sign error.
- **Field centre against lut_astrometry and the MTAOS matrix**: the star G-tilt per ts_ofc
  DOF unit equals −(lut_astrometry sensitivity per hardware DOF) to 0.1%, e.g. M2 dx 1.128
  µm/µm, Cam dx 1.002 µm/µm, M2 rx −1.34e5 µm/deg, Cam rx −1.77e4 µm/deg (MTAOS −1.754e4).
- **Measures** (rms over the FAM field of |difference| over rms of |G-tilt|, dimensionless):
  hexapods Z-tilt 0.0085, template 0.0095, chief 0.019. Bending modes: G-tilt shifts are
  small, at most 2.3 µm of image (0.05 arcsec) per scan step (0.06-0.13 µm), and the
  Z-tilt and template differ from G-tilt by as much (up to 2.6 µm per step, coma-like modes
  M1M3 B6/B7, M2 B6/B7).
- **G-tilt = chief + Σ_j g_j z_j**, with g_j the mean pupil gradient of Noll j (image µm per
  µm: Z2/Z3 −4.21, Z7/Z8 −15.4, Z16/Z17 −5.8, others < 0.2). Checked on 5 DOF at 2 field
  points: 1-2% (10% for M2 B19, terms beyond j = 28). So G-tilt rows follow from Z-tilt
  rows plus the coma rows already in S.
- **Donut against star** (G-tilt): side-averaged FAM 0.0002 (hexapods), 0.004 (M1M3), 0.02
  (M2); one side 0.001 / 0.05 / 0.09; CWFS corner donut 0.002 / 0.04 / 0.04.
- **Linearity** at ±2 scan steps: star centroid within 0.015 µm; donut centroid within 1.25
  µm (Cam dx, corner intra, of a 1,675 µm shift); template within 0.1-1.7 µm (its
  sub-pixel noise).
- **Field fit** (kmax 30, side-averaged FAM): residual 0.0001 / 0.007 / 0.05 of the rms
  row; predicting the CWFS corner points, at most 1.8 µm of image per scan step (Cam dx/dy,
  0.2%); bending modes up to 0.2 µm per step.
- **Dense against sparse**: the traced positions do not depend on the fit set. A fit-set
  dependence can enter only through Danish's fitted shift; that is the Danish-shift test.
- **Danish-shift test** (228 configurations, k = ±1, Danish position = chief + 50 µm per
  arcsec × fitted shift; median over FAM configurations of |difference| per scan step):
  - hexapods: dense21 follows Z-tilt to 0.07-0.09 µm of image (steps move the image 0.1-871
    µm); prod to 0.05-0.95 µm (M2 dx worst). dense21 against prod up to 1.0 µm.
    CWFS corners: dense21 0.3-0.6 µm, prod 0.1-0.9 µm.
  - bending modes: Danish follows neither Z-tilt nor G-tilt where the mode carries
    high-order or coma terms: 2-4 µm per step for M1M3 B6/B7/B15/B16/B20 and M2 B6/B7,
    11-17 µm for M2 B19/B20 (G-tilt 0.2 µm there); fit-set dependent (dense21 against prod
    up to 6 µm). The shift absorbs what the fitted Zernikes do not model.
  - sign: stamp rolled +1 column gives dx +0.400 arcsec, +1 row dy +0.400 arcsec. Danish's
    nominal position is (−10, −10) µm from the chief ray (half a binned pixel), constant.
- **Corner points**: the 2026-11-10 scan traced its 152 corner points in DVCS (x, y swapped
  against CCS); fixed in the code 2026-11-20 (`f919e4c`) but the scan was not rerun. Trace and
  Danish-shift test use the same swapped points, so they are consistent; FAM rows are not
  affected. `rubinwork.smatrix.scan_points.configs(corner_frame="dvcs")` reproduces them
  (`0ffecdc`).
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

1. Aaron to decide, given the Danish-shift result, whether the `*_astro` rows j = 2, 3 are
   Z-tilt (his choice before the test) or the fitted Danish-shift response per fit set
   (like rows j ≥ 4, which are fitted responses). The latter needs a full-FAM refit-shift
   batch (ask first).
2. Build `fitted_smatrix *_astro` variants; then `aos/astro_state` 3a-3c.
3. Later (todo 14): sub-pixel astrometric effects on the joint DOF recovery.

## Tried and rejected

- Reading Z2/Z3 from the existing scan: stamps are centred on their own chief ray, and the
  scan did not save Danish's shift.
- Per-point DOF steps in the trace: one telescope build per point, out of memory.
- Several array tasks calling `study_run` at once: race on `run.json.tmp`.
- Caching the seeing-blurred template of every field point: out of memory at 4 GB.
- `pos[:, :, None, 0]` to broadcast the chief ray over fit sets: k and fit-set axes
  both have length 3, so numpy lined up the wrong axes silently.
- Z2 calibration from an OPD screen used as the batoid Zernike sign: opposite sign.
- Linearity as a ratio to the per-point slope: blows up where a bending-mode slope is
  near zero; reported in µm instead.
- Template match by FFT peak on a 2.5 µm ray histogram: about 2 rays per pixel, jumpy.
  Replaced by a seeing-blurred binary template maximized to sub-pixel.
- Local stack runs in this session's shell: mixed w_2026_47 EUPS and w_2026_51 python,
  `lsst.afw` fails to import; use `source ~/u/LSST/setup.sh` in a subshell.
