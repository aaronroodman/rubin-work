# Elevation pairs: the DOF equations

> **Status:** sign settled 2026-12-08 (`smatrix/docs/smatrix_ofc_sign.md`); `proj` chosen 2026-12-09 · **Last updated:** 2026-12-09 · **Kind:** derivation:
> Aaron's handwritten page 1 (`elevation_pairs_equations.jpg`), transcribed, with Claude's review

DOF = degree of freedom; LUT = look-up table; OPD = optical path difference; SVD = the
sensitivity-matrix inversion that turns a wavefront into DOF; PID = the MTAOS controller.

## 1. Page 1, transcribed

Indices: `i` = DOF, `j` = Zernike, `m` = image (visit) number.

Definitions:

```
Deviation_j     = OPD_j − Intrinsic_j
δDOF_i          = SVD(−Deviation_j)    the minus sign accounts for the difference between
                                        the measured optical state and the correction
Tweak_i^m       = PID(δDOF_i)
TRIM_i^(m+1)    = TRIM_i^m + Tweak_i^m
DOF_i^m         = LUT_i^m + TRIM_i^m                  (applied)
DOF_i^m         = LUT_i^m + TRIM_i^m + δDOF_i^m       (ideal)
```

Pairs:

- Take two visits `m`, `m+1` at elevations `El^m` and `El^(m+1)`.
- We want the change in `DOF_i` between these visits as it would be with the nominal
  `LUT_i(El^m)` and `LUT_i(El^(m+1))`:

```
ΔDOF_i / ΔEl = [ (DOF_i^(m+1) − DOF_i^m) − (LUT_i^(m+1) − LUT_i^m) ] / (El^(m+1) − El^m)
               (with the LUT here the nominal ones)
```

Formula for `DOF_i^m`:

```
δDOF_i^m = SVD(−Deviation_j^m)
DOF_i^m  = LUT_i^m + TRIM_i^m + δDOF_i^m        and likewise for m+1
```

## 2. Review

### 2.1 What follows directly

Put the ideal DOF into the pair formula. Write `LUT_used` for the LUT applied and `LUT_nom` for
the nominal one (ts_config_mttcs v0.24.2, LUT v23):

```
ΔDOF_i = Δ(LUT_used − LUT_nom)_i + ΔTRIM_i + ΔδDOF_i
       = ΔdLUT_i + ΔTRIM_i + ΔδDOF_i
```

`dLUT` is the value_added `dlut_dof0..9`. It is zero from 2026-01 on, so for those nights
this is `ΔTRIM + ΔδDOF`. I agree with this step. Two remarks:

- The PID does not enter. The ideal DOF uses the Trim that was in place at visit `m`, whatever
  the gain and latency. The Tweak and PID lines are not needed for the pairs.
- `dLUT` is non-zero only in the 10 hexapod DOF. The mirror LUT has not changed since
  LSSTCam began, so its `dLUT` is zero.

### 2.2 The sign of the stored S (settled 2026-12-08: S_stored = −S)

Agreed, in Aaron's notation: S = ΔZ_j / ΔDOF_i; δDOF_i = DOF ideal_i − DOF applied_i;
Deviation_j = S (DOF applied_i − DOF ideal_i); δDOF_i = SVD(−Deviation_j) with SVD = S⁻¹.

The open point is whether the matrix actually in use, here called **S_stored** (ts_ofc v13;
`fitted_smatrix sparse_with22` matches its signs, rigid-body cosine 0.9998–0.9999,
dimensionless), equals S by that definition for DOF = Trim and the Zernikes as measured. If
S_stored = −S, the same physics written with S_stored is δDOF_i = SVD_stored(+Deviation_j).
The evidence for S_stored = −S:

**ts_ofc code** (checkout `fb2bb26`; the sign dates from `6d228f7`, 2024-12-11):

- state = SVD_stored(Deviation): `StateEstimator.dof_state` solves S_stored · state =
  wfe − intrinsic.
- `calculate_pid_step` uses error = setpoint − state = −state, so it returns −PID(state).
- `ofc.py`: `uk = -self.controller.control_step(...)`, so Tweak = +PID(SVD_stored(Deviation)).
- TRIM^(m+1) = TRIM^m + Tweak.

So the summit applies δDOF = SVD_stored(+Deviation). With S_stored = S that would grow the
deviation every visit; the loop converges, so S_stored = −S. Not yet confirmed: that the
deployed ts_ofc has this sign. T539 below shows the summit acting this way.

**BLOCK-T539, 20260513 seq_num 10–19** (commit `22fea45`). Z4 is the ConsDB four-corner
mean, from the summit's own processing. The Tweak is from the EFD. The correction from image
n is applied at n+2.

| seq_num | four-corner mean Z4 [µm of wavefront] | Tweak, camera dz [µm] | Tweak, M2 dz [µm] |
|---|---|---|---|
| 10 | +3.870 | −119.75 | −86.04 |
| 12 | +2.346 | −74.59 | −53.59 |
| 14 | +0.327 | | |

- S_stored per µm of dz: Z4 −0.0159 µm (camera), −0.0153 µm (M2), field-mean DZ(1,4). So
  SVD_stored(+Z4) is a negative dz, and the Tweak is negative, as the code says.
- Z4 change predicted by S_stored for the seq 12 Tweak: (−0.0159)(−74.59) +
  (−0.0153)(−53.59) = +2.01 µm. Measured, seq 12 → 14: −2.02 µm. For seq 10: predicted
  +3.22 µm, measured −1.52 µm.
- Conditions: DZ(1,4) is the field mean, not the four-corner mean, and other DOF moved too.
  Hexapod tilts give Z4 linear in field, which cancels in a four-corner mean; the bending
  terms are not checked. The seq 10 step got half the predicted size. Both steps have the
  sign of −S_stored.

**Trim ladders** (`smatrix/ladder_slopes`, product `smatrix_ladders` d14s@20261206):

- The Trim was stepped on purpose, one DOF per ladder, over 86 ladders (three rotator-sweep
  ladders dropped). The blocks are BLOCK-T377–T380, T598 and the 2026 single-mode blocks.
  The nights run from 2025-04 to 2026-05.
- x is the stepped DOF's Trim from value_added (aggregatedDoF as of exposure start). On
  20260713, `uncompensatedPosition` = Trim exactly, so the Trim is the hexapod position less
  the LUT, with no sign change.
- The Zernikes are fam_tables `d14-sparse`, OCS, minus intrinsic, DZ k ≤ 6. The intrinsic is
  fixed over a ladder and drops out of the slope. S_stored here is `sparse_with22`, made by
  the same Danish fitter on batoid donuts.
- Median measured slope / S_stored slope (dimensionless): M2 hexapod −1.01, camera hexapod
  −0.99, M2 bending −1.08, M1M3 bending −1.22. Camera dz: DZ(1,4) = +0.0158 µm per µm of
  Trim dof5 against S_stored −0.0159.
- The same sign holds for the in-focus CWFS corners (−1.09) and for the d13 processing
  against `dense21`.
- Conditions: a lag between Trim and exposure would shrink the slopes, not flip them. A sign
  error in the stored Trim would flip them, but the `uncompensatedPosition` check rules that
  out for the hexapods. For the bending modes it is not checked against actuator positions.

The three pieces share only S_stored: the summit's code, the summit's Zernikes and ours.

**Where Trim − Deviation came from.** Commit `22fea45` (2026-09) read T539 as "the command
opposes the measured Z4". That compares the sign of Z4 with the sign of dz directly, not
through S.

### 2.2a ts_ofc in page-1 notation (2026-12-08)

The ts_ofc code is read at `fb2bb26` (branch `tickets/RSO-1007`). The configuration is
ts_config_mttcs MTAOS v13, whose matrix is `lsst_sensitivity_dz_31_29_50.yaml`.

```
# StateEstimator.dof_state
Deviation_j   = derotate(wfe_j) − Intrinsic_j(filter)
DOF_state_i   = SVD_stored(Deviation_j)     # least squares of S_stored·DOF_state = Deviation:
                                            # normalized, truncated to v-modes, noise-weighted
# BaseController.calculate_pid_step (PID controller)
error_i       = setpoint_i − DOF_state_i    # setpoint_i = 0 for all 50 DOF, every config
              = SVD_stored(−Deviation_j)    # = page-1 δDOF_i if S_stored = S
u_i           = kp·error_i + ki·integral_i + kd·derivative_i      # = PID(δDOF_i)
# OFC.calculate_corrections
Tweak_i       = −u_i                        # ofc.py: uk = -self.controller.control_step(...)
TRIM_i^(m+1)  = TRIM_i^m + Tweak_i          # controller.aggregate_state
# OFC.get_correction
hexapod (x, y, z, u, v) = (TRIM dx, dy, dz, rx, ry)   # rot_mat_hexapod: a permutation, all +1
```

- **Two variables named `dof_state`.** `controller.dof_state` is the accumulated TRIM. The
  `dof_state` argument of `control_step` is DOF_state = SVD_stored(Deviation). A setpoint of
  0 on the second means a Deviation of 0.
- **The extra minus sign.** Page 1 has Tweak = PID(δDOF). ts_ofc has Tweak = −PID(δDOF)
  with δDOF formed from S_stored. Both loops converge only if S_stored = −S.
- **History.** The minus in `uk` came in `6d228f7` (2024-12-11, "signs in rot_mat_hexapod
  and uk"). In the same commit `rot_mat_hexapod` lost its signs: before it, hexapod z, x
  were −TRIM and u, v were −3600·TRIM; y and the bending modes had no sign. So the change
  kept the commanded z, x, rx, ry and reversed y and the bending modes.
- **Deployed versions** (EFD `MTAOS.logevent_softwareVersions` and
  `logevent_configurationApplied`). At T539 on 20260513 the summit ran ts_mtaos v0.29.1,
  ts_ofc v4.8.1 and ts_config_mttcs v0.22.5-alpha.3, MTAOS/v13. Its `_init.yaml` has
  `zernike_column_pattern: deviation_columns` and `subtract_intrinsics: False`.
  - Every ts_ofc deployed from 2025-04 (v4.0.0-alpha.10) to 2026-11 (v4.10.0) has
    `uk = -control_step(...)`, `error = setpoint - state` and the all-+1 `rot_mat_hexapod`.
  - The v13 matrix is byte-identical (md5) to ts_ofc's packaged
    `policy/sensitivity_matrix/lsst_sensitivity_dz_31_29_50.yaml`, unchanged from v4.8.1
    through v4.10.0.
- **No sign is added in ts_mtaos v0.29.1.** `wavefront_collection.pop` reads the table's
  `deviation_columns` with `.to(u.um)`, and `model._calculate_corrections` passes them to
  `calculate_corrections` as they are. ts_wep's `calcZernikesTask` defines deviation = zk −
  intrinsics; this was read in the local v17.15.1, not the deployed version.
- Not checked: the deployed ts_wep version (the EFD records `ts_wep=?`).
  `uncompensatedPosition` = TRIM exactly on 20260713 shows that no sign is added between
  TRIM and the hexapod.

**The ts_ofc matrix against ours (2026-12-08).** The ts_ofc `develop` file
`policy/sensitivity_matrix/lsst_sensitivity_dz_31_29_50.yaml` is git blob `53028c3`. The same
blob sits in `deploy-summit`, in ts_ofc v4.8.1 through v4.10.0, and in ts_config_mttcs
`MTAOS/ofc`, which MTAOS/v13 links to. So it is the matrix used at T539.

- **Against our batoid reproduction** (`smatrix/ofc_reproduction` 20261109, `ofc_zcs`): every
  one of the 50 DOF columns has cosine ≥ +0.9998 and magnitude ratio 0.998–1.002
  (dimensionless). That build uses ZCS, `flip_m2_bending_modes=True`,
  `flip_m1m3_bending_modes=True` (the batoid_rubin default is False), deg, and negates M2/Cam
  dy and Ry (`OFC_Y_SIGN_FLIP`).
- **Against `sparse_with22`**, on its 15 pupil j: the rigid-body columns and M1M3/M2 bending
  1–5 have cosine +0.97 to +1.00. Several higher bending modes differ, down to −0.85 for
  M1M3 B10. I read that as leakage from the unfitted j, not a sign convention; I have not
  checked it.
- **The hand flips.** In ts_config_mttcs, `3f021d8` (2025-04-23, "Fix signs in LSSTCam
  sensitivity matrix") negated M2 dy, M2 Ry, Cam dx, Cam dy, Cam Ry and all 20 M1M3 bending
  columns. MTAOS v4 (2024-08) differs from today in the same set except Cam dx. The ts_ofc
  package default followed in `5281827` (2025-10-03).
- **Never flipped:** M2 and camera dz, M2 dx, M2 and camera Rx, and the M2 bending modes.
  DZ(1,4) per µm of Cam dz is −0.015914 µm in every version.

### 2.3 What the 12 modes can see (the `proj` LUT term; chosen by Aaron 2026-12-09)

`R(Dev)` has no component outside the 12-mode subspace. The ideal-DOF formula fills the rest
from the applied DOF, with nothing measured. So the invisible part of `ΔDOF` is the invisible
part of `ΔdLUT + ΔTRIM`, which is set by the LUT and Trim in use and not by the optics:

- **v23 nights.** `dLUT = 0`, and the Tweaks come from the SVD, so the Trim lies nearly in the
  measured subspace. The invisible part is small.
- **Old-LUT nights.** `dLUT` has mm-level x and y terms that vary with elevation and lie
  mostly outside the subspace. They enter `ΔDOF` unmeasured.
- **The bounce.** It sees only `ΔR(Dev)`.

So the two epochs and the bounce compare like for like only in the measured part. Let
`Π = R · S` be the projector onto the DOF combinations the 12 modes see. It does not treat
`dLUT` as a wavefront. It is a projection in DOF space: `Π x` is what the recovery would
report for a hexapod offset `x`. For example, Π of a pure 1 µm Cam_dy is 0.857 µm Cam_dy plus
0.138 µm M2_dy. Since `Π R = R`:

```
Π ΔDOF_i = [Π (ΔdLUT + ΔTRIM)]_i + ΔR(Dev)_i
```

**Decision (Aaron, 2026-12-09).** Use `proj`, the measured part, from now on; `raw` is no
longer run. For a recovery on fewer DOF than the Trim (the camera hexapod 5/5 of
`aos/rotator_pairs`), `Π = R · S` is taken over the 22 Trim DOF, so an M2 Trim lands partly
on the camera DOF: 100 µm of M2 dz gives 96 µm of Cam dz, 100 µm of M2 dx gives 75 µm of
Cam dx (`rubinwork.visit_pairs.project_dofs` with `source_estimator`).

### 2.4 Smaller points

- **Trim timing.** `TRIM^m` must be the Trim in place during visit `m`'s exposure. The T539
  sequence showed an n → n+2 latency between a measurement and its move. I have not checked
  which time the value_added `dof0..49` refer to.
- **Not only elevation.** The nominal LUT also depends on rotator angle, azimuth, temperature
  and filter. `dLUT` uses each visit's own inputs, so this is handled, but the slope in
  elevation absorbs any rotator change within a pair.

## 3. What is computed now (2026-12-09)

With `S_stored = −S`, page 1 in our code reads `δDOF = SVD_stored(+Deviation) = R(Dev)` and
`DOF ideal = LUT + TRIM + R(Dev)`. The pair quantity is the DOF needed beyond the nominal LUT:

```
need   = R(Dev) + TRIM + dLUT          (LUT term 'raw': page 1 as written)
need_Π = R(Dev) + Π(TRIM + dLUT)       (LUT term 'proj': only the part the recovery sees, 2.3)
```

`aos/elevation_pairs/code/elevation_pairs_bins.py` computes `need_Π` (default; `raw` is kept
as an option only) for five epochs: `old` (20250415–20251208), `v23` (20251209–20261114, less
the LUT-offset nights), `v23pre` and `v23post` (v23 before 20260419 and after it, the summit
normalization switch) and `all`. Since 2026-12-09: no azimuth cut, five midpoint bins of
10 deg from 25 to 75 deg, and the bounce overlay chained from 0 at 70 deg.
Superseded forms:

| form | why dropped |
|---|---|
| `R(Dev) − Trim` (earlier pairs) | Trim sign reversed; the effect is small because ΔTRIM over a pair is small |
| `Trim + dLUT − R(Dev)` (run `20261206 dlut_all`) | sign of R(Dev) reversed relative to Trim + dLUT |
| `Trim − Π dLUT − R(Dev)` (handoff fix 2) | chosen because it matched the data, not derived |

The bounce, at fixed Trim, measures `ΔR(Dev)` and is unaffected.
