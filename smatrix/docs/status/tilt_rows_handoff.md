# Handoff: Z2/Z3 (image-position) rows and the astrometric state study

> **Status:** current · **Last updated:** 2026-12-23 (step 3b done, epoch C to 20261114) · **Kind:** working state (handoff)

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

- Nothing. Full-FAM Danish-shift job 50598472 finished in all 100 tasks (42-53 min a task).
  Merged into `sparse_fit/20261222_shift_responses` (`merge_shift.py`, `04321bf`): no
  (configuration, DOF) missing; lost points in at most 8 of 38500 scans per fit set, all
  on the outer FAM ring r05, DOF 24-25 (M1M3 B15, B16).
- `fitted_smatrix` `dense21_astro`, `sparse_no22_astro`, `sparse_with22_astro`: current
  build 20261222b (`7a6b0d1`), whose OFC yaml keeps Noll 2, 3 at zero so the v-mode basis
  equals the base variants (max |ΔVh| 0.0). Build 20261222 carried them in the yaml and
  had an orthogonal v1; its npy equals 20261222b and tilt_rows' comparison read only the
  npy. 20261222 can be deleted (ask Aaron).
- Comparison `tilt_rows/20261222_astro_compare` (`compare_astro.py`): rows against
  G-tilt at ± the allowed range, 385 FAM points.

## Result: Danish-shift rows at ± the allowed range

Median over FAM points of |difference|, µm of image (50 µm = 1 arcsec):

| DOF | G-tilt shift | dense21 − G | sparse_no22 − G | Z-tilt − G | sparse_no22 − dense21 |
|---|---|---|---|---|---|
| M2 dx, dy (6700 µm) | 7560 | 65 | 27 | 64 | 38 |
| M2 rx, ry (0.12 deg) | 16082 | 133 | 117 | 135 | 16 |
| Cam dx, dy (7600 µm) | 7618 | 21 | 26 | 21 | 6 |
| Cam rx, ry (0.24 deg) | 4232 | 11 | 13 | 12 | 2 |
| bending, worst | 2.5 | 0.19 | 0.57 | 0.69 | 0.58 |

dense21 rows follow Z-tilt to about 2 µm; both differ from G-tilt by 0.8-0.9% of the
shift for M2 decenter and tilt. sparse_with22 equals sparse_no22 within 0.4 µm. All
bending-mode differences are under 0.7 µm of image (0.014 arcsec) at full range.

## Decisions

- Aaron first chose Z-tilt for rows j = 2, 3, then (after the subset test) the
  Danish-shift rows: per fit set, the field fit of the fitted Danish image position
  (chief + 50 µm per arcsec × shift) slope, like rows j ≥ 4. G-tilt rows (tilt_rows
  `20261222_rows`) stay for predicting science-image astrometry; Z-tilt as reference.
- Danish-shift vs G-tilt for mirror modes is judged at ± the allowed range (ts_ofc
  formula, `normalization_weights.compute_range_weights`), not at the scan step. At full
  range the bending-mode difference is at most 0.68 µm of image (0.014 arcsec), median
  over FAM points; hexapods about 0.8% of the shift (22-33 µm at full decenter stroke,
  143-164 µm at full M2 tilt stroke 0.12 deg; linear extrapolation beyond ±2 steps).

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

1. Step 3b done (`aos/astro_state` Log 2026-12-23, `dee7a5a`): the pointing follows the
   commanded Trim with coefficient 0.96-1.04 and the recovered dev with ≤ 0.04 (B, C, per
   visit and in pairs). Camera dev f ≈ 0; slow M2 dev partly physical. LUT coefficient
   0.26-0.59. Quiet-pair σ 0.5-0.95 arcsec nMAD.
2. Extend epoch C to 20261217: our own BPS processing in `aos_processing/d14_sparse_unpaired`
   (RSO-1224 setup: w_2026_48, ts_wep 866b49cd, donut_viz 9793073c, danish 31efff2, clones
   on the data disk). Validation night 20261110 reproduces RSO-1224 (zk_deviation_OCS
   |Δ| median 1.1e-6 µm, 99.1 % < 0.01 µm; `2381e08`). Next: submit 20261126-20261221
   (7,632 acq + science exposures, 20 nights; ask Aaron), then cwfs_science and visit_dof
   builds that add the new collection, then rerun `pointing_table.py` and
   `pointing_vs_state.py`. Diverged fits (|zk| of hundreds of µm, flagged `used`) exist
   in RSO-1224 too; cwfs_science should cut them.
3. value_added `colloffset`: 20260415-20261222 in snapshot 20261223 (current); the
   20250415-20260414 pass is in `v1/live` (411 nights ok in all); the next
   `update_nightly` snapshot carries it.
4. Step 3c (joint state + pointing fit): design with Aaron. The data say the
   pointing-sensitive part of the camera dev is not hexapod motion.
5. Later (todo 14): sub-pixel astrometric effects on the joint DOF recovery.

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
- `refit_shift.py` before `f350ab7` took `images[0]` (k = −1) as nominal for the lost
  check, warm start and roll baseline; nominal is now k = 0. Subset results unaffected.
- Noll 2, 3 rows in the OFC yaml: `StateEstimator` builds Vh from all 29 pupil rows, so
  the image-position rows replace the v-mode basis (v1 orthogonal to the base v1).
- ts_ofc `zn_selected` accepts only Noll 4-28; the 3a astrometric rows are read from the
  npy directly.
- The robust cwfs_covariance matrix inverted as is: not positive definite, so the Fisher
  matrix was indefinite. Eigenvalue floor or diagonal instead.
- Corner donut positions as an astrometric constraint with a free affine: no gain.
- The DOF event time as the hexapod move time: MTAOS logs the DOF about 20 s before it
  moves the hexapods and sends the collOffset; 20 % of exposures have a DOF event inside
  them but only 1 in 1,541 a hexapod move.
- Single-prediction (El, Rot) maps as the H1/H2 test: Trim and dev are anti-correlated by
  the closed loop, so each map mixes both; the joint fit and the pairs decide.
- A 200-task array: Slurm MaxArraySize is 100 (indices ≤ 99); 2 chunks per DOF instead.
- Local stack runs in this session's shell: mixed w_2026_47 EUPS and w_2026_51 python,
  `lsst.afw` fails to import; use `source ~/u/LSST/setup.sh` in a subshell.
