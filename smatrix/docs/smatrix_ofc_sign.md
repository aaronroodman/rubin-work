# The S-matrix and OFC sign conundrum

> **Status:** current · **Last updated:** 2026-12-08 · **Kind:** reference (sign convention, settled)

**The sensitivity matrix used at the summit and throughout this repo, `S_stored`, is the
negative of the true sensitivity matrix `S`.** The ts_ofc control law carries a
compensating extra minus sign, so the summit loop converges. Any analysis that writes the
physics with `S` and then computes with `S_stored` must take that sign into account. This
doc records the definitions, the code, the history and the measurements behind it, so the
question does not need to be reopened.

Notation follows Aaron's derivation in `aos/elevation_pairs/elevation_pairs_equations.md`.
DOF = degree of freedom; LUT = look-up table; OFC = optical feedback control (ts_ofc);
MTAOS = Main Telescope Active Optics System; SVD = the sensitivity-matrix inversion.

## 1. Definitions

- `i` = DOF, `j` = Zernike, `m` = visit.
- `Deviation_j = OPD_j − Intrinsic_j`, the measured wavefront less the intrinsic one.
- `DOF applied_i = LUT_i + TRIM_i`, the commanded hexapod and mirror state.
- `DOF ideal_i` is the state with zero Deviation.
- `δDOF_i = DOF ideal_i − DOF applied_i`, the change that would bring the Deviation to zero.
- **True S:** `S_ji = ΔZ_j / ΔDOF_i` for the hardware DOF, as the Zernikes are measured.
  Then `Deviation_j = S (DOF applied_i − DOF ideal_i)`, and `δDOF_i = SVD(−Deviation_j)`
  with `SVD = S⁻¹`.
- **`S_stored`:** the matrix in the ts_ofc and ts_config_mttcs files, and every matrix this
  repo builds to match it.

## 2. The resolution

**`S_stored = −S`.** In words: batoid's DOF, with the hand flips on M2/camera dy and Ry and
on the M1M3 bending modes, have every one of the 50 DOF opposite in sign to the hardware.
That is Aaron's reading on 2026-12-08, after Guillem Megías Homar explained two things:

1. The two minus signs in the OFC control law were in the code from the start of
   commissioning.
2. The hand flips (M1M3 bending, dy, Ry) were found experimentally, by making the loop
   converge with those two minus signs in place.

A loop tuned to converge with an extra minus sign is consistent only if the matrix it
inverts is the negative of the true one. Sections 4 and 5 give the measurements.

### The working equations

Written with `S_stored`:

```
Deviation_j    = S (DOF applied_i − DOF ideal_i) = S_stored (DOF ideal_i − DOF applied_i)
δDOF_i         = SVD(−Deviation_j) = SVD_stored(+Deviation_j)
DOF ideal_i    = LUT_i + TRIM_i + SVD_stored(Deviation_j)
```

`SVD_stored(Deviation)` is what `rubinwork.aos_state.recover_optical_state` returns for any
of our estimators (`fitted_smatrix` variants, ts_config_mttcs v13). Call it `R(Dev)`. So:

- **The DOF the telescope needed**, beyond the LUT, is `TRIM + R(Dev)`.
- **The open-loop state**, the deviation that would have been seen with the Trim at zero,
  is `R(Dev) + TRIM` in DOF, and `S_stored · (R(Dev) + TRIM)` in Zernikes.
- **A Trim step** `ΔTRIM` changes the measured Deviation by `−S_stored · ΔTRIM`.
- **With the Trim fixed**, as in the A–B–A bounce test, the change in the needed DOF is
  `ΔR(Dev)`. The sign question does not touch it.

## 3. The OFC code, in this notation

ts_ofc `fb2bb26` (`tickets/RSO-1007`); every deployed version listed in section 6 is the
same in these lines.

```
# StateEstimator.dof_state
Deviation_j   = derotate(wfe_j) − Intrinsic_j     # MTAOS passes ts_wep deviation_columns,
                                                  # with subtract_intrinsics False
DOF_state_i   = SVD_stored(Deviation_j)           # least squares of S_stored·DOF_state = Deviation
# BaseController.calculate_pid_step
error_i       = setpoint_i − DOF_state_i          # setpoint_i = 0 in every config
              = SVD_stored(−Deviation_j)          # minus sign 1
u_i           = kp·error_i + ki·integral_i + kd·derivative_i
# OFC.calculate_corrections
Tweak_i       = −u_i                              # minus sign 2: uk = -self.controller.control_step(...)
TRIM_i^(m+1)  = TRIM_i^m + Tweak_i                # controller.aggregate_state
# OFC.get_correction
hexapod (x, y, z, u, v) = TRIM (dx, dy, dz, rx, ry)   # rot_mat_hexapod: a permutation, all +1
```

- **Net law:** `Tweak = +PID(SVD_stored(Deviation))`. Aaron's derivation, written with the
  true S, has `Tweak = PID(SVD(−Deviation))`. The two agree only if `S_stored = −S`.
- **Two variables called `dof_state`.** `controller.dof_state` is the accumulated TRIM. The
  `dof_state` argument of `control_step` is `DOF_state = SVD_stored(Deviation)`. The
  setpoint applies to the second, so a zero setpoint means zero Deviation.
- **No other sign.** ts_mtaos v0.29.1 `wavefront_collection.pop` reads the table's
  `deviation_columns` with `.to(u.um)`, and `model._calculate_corrections` passes them on as
  they are. ts_wep `calcZernikesTask` defines `deviation = zk − intrinsics`; this was read in
  the local v17.15.1, since the EFD records `ts_wep=?`. On 20260713, hexapod
  `uncompensatedPosition` equals TRIM exactly on all 10 axes for 958 visits.

## 4. Measurements

### Trim ladders: all 50 DOF

The ladders are in `smatrix/ladder_slopes` (product `smatrix_ladders` d14s@20261206):

- 86 ladders, each stepping one DOF's Trim on purpose; three rotator sweeps are dropped.
  Blocks BLOCK-T377–T380 and T598 plus the 2026 single-mode blocks, 2025-04 to 2026-05.
- d14s FAM double Zernikes, OCS, minus intrinsic, k ≤ 6. The intrinsic is fixed over a
  ladder and drops out of the slope.
- Gain = measured slope / (−S_stored) slope (dimensionless):
  - Every DOF from 0 to 49 is positive: hexapods 0.95–1.06, M1M3 bending 0.93–1.83, M2
    bending 0.81–1.23.
  - That covers the columns that were hand-flipped (dof2, 4, 7, 9, 10–29) and those never
    flipped (dof0, 5, 3, 8, 30–49).
  - Camera dz: measured DZ(1,4) = +0.0158 µm of wavefront per µm of Trim dof5, while
    S_stored gives −0.0159.
  - The in-focus CWFS corners agree (median gain 1.09), as does the d13 processing against
    `dense21`.

### BLOCK-T539, 20260513 seq_num 10–19

BLOCK-T539 is the nightly start-of-night in-focus alignment, which often begins with a large
defocus. Z4 here is the ConsDB four-corner mean from the summit's own processing. The Tweak
is from the EFD. The correction from image n is applied at n+2.

| seq_num | four-corner mean Z4 [µm of wavefront] | Tweak, camera dz [µm] | Tweak, M2 dz [µm] |
|---|---|---|---|
| 10 | +3.870 | −119.75 | −86.04 |
| 12 | +2.346 | −74.59 | −53.59 |
| 14 | +0.327 | | |
| 16 | −0.351 | | |
| 18 | +0.007 | | |

- The Tweak sign is what the code gives. S_stored has Z4 per µm of dz of −0.0159 µm
  (camera) and −0.0153 µm (M2), so `SVD_stored(+Z4)` is a negative dz, and
  `Tweak = +PID(SVD_stored(Dev))` is negative.
- The Z4 change is opposite to the S_stored prediction:
  - Seq 12 Tweak: S_stored predicts +2.01 µm; seq 12 → 14 measured −2.02 µm.
  - Seq 10 Tweak: S_stored predicts +3.22 µm; measured −1.52 µm.
- The loop converges to Z4 = +0.007 µm.

## 5. The matrices: values and history

### Values

All the matrices in use agree column by column:

- The ts_ofc `develop` and `deploy-summit` file
  `python/lsst/ts/ofc/policy/sensitivity_matrix/lsst_sensitivity_dz_31_29_50.yaml` is git
  blob `53028c3`.
- The same blob is in ts_ofc v4.8.1 through v4.10.0 and in ts_config_mttcs `MTAOS/ofc`, which
  MTAOS/v13 links to.
- Our batoid reproduction (`smatrix/ofc_reproduction` 20261109, `ofc_zcs`) matches every
  column with cosine ≥ +0.9998 and magnitude ratio 0.998–1.002 (dimensionless). It uses:
  - ZCS and the tilts in deg;
  - `flip_m2_bending_modes=True`;
  - `flip_m1m3_bending_modes=True` (the batoid_rubin default is False);
  - M2/camera dy and Ry negated (`OFC_Y_SIGN_FLIP`).
- `fitted_smatrix sparse_with22` agrees in sign on every hexapod column and on M1M3/M2 bending
  1–5, cosine +0.97 to +1.00. Some higher bending modes differ, plausibly from leakage of the
  Zernikes its fit set leaves out; that is not checked.

| term [µm of wavefront per µm, or per deg] | develop | batoid | sparse_with22 |
|---|---|---|---|
| DZ(1,4) per Cam dz | −1.5914e-2 | −1.5914e-2 | −1.5872e-2 |
| DZ(1,4) per M2 dz | −1.5341e-2 | −1.5341e-2 | −1.5296e-2 |
| DZ(1,7) per Cam dy | −1.767e-4 | −1.770e-4 | −2.032e-4 |
| DZ(2,4) per Cam Ry | +49.73 | +49.74 | +49.64 |
| DZ(1,5) per M1M3 B1 | −2.728 | −2.728 | −2.213 |

### History

- **ts_config_mttcs `3f021d8`** (Eric Dennihy, 2025-04-23, "Fix signs in LSSTCam sensitivity
  matrix"): negated M2 dy, M2 Ry, Cam dx, Cam dy, Cam Ry and all 20 M1M3 bending columns.
  This was the first week of LSSTCam.
- **MTAOS v4 (2024-08)** differs from today's matrix in the same set, except Cam dx.
- **ts_ofc `5281827`** (2025-10-03) brought the package default into line.
- **Never flipped:** M2 and camera dz, M2 dx, M2 and camera Rx, and the M2 bending modes.
  DZ(1,4) per µm of camera dz has been −0.015914 µm in every version.
- **ts_ofc `6d228f7`** (2024-12-11, "signs in rot_mat_hexapod and uk"): added minus sign 2.
  It also removed the −1 on hexapod z and x, and the −3600 on u and v, from
  `rot_mat_hexapod`. Guillem: both minus signs were in place from the start of
  commissioning.

## 6. Deployed versions

The EFD records the deployed versions:

- `MTAOS.logevent_softwareVersions` gives `cscVersion` and `subsystemVersions` at each CSC
  start.
- `MTAOS.logevent_configurationApplied` gives the ts_config_mttcs version and schema.
- At T539 on 20260513 the summit ran ts_mtaos v0.29.1, ts_ofc v4.8.1 and ts_config_mttcs
  v0.22.5-alpha.3, MTAOS/v13.
- ts_ofc ran v4.0.0-alpha.10 from 2025-04, then v4.2.x, v4.4–4.8 and v4.10.0 from
  2026-11-23. All of them have both minus signs and the all-+1 `rot_mat_hexapod`.

## 7. Consequences in this repo

This table was written 2026-12-08. Places that combine Trim with Deviation using the
opposite relative sign need review:

| place | what it computes | status |
|---|---|---|
| `aos/elevation_pairs` | pair change of `R(Dev) − Trim` | **fixed**: now `R(Dev) + Trim (+ dLUT)` |
| `rubinwork/open_loop.py` | `optical_state_dofs` = Trim − R(Dev); `open_loop_state` = R(Dev) − Trim | not changed; the Trim sign is reversed |
| value_added `dof_olr`, `v_modes_olr` | `Deviation − Trim` (`value_added/docs/schema.md`) | not changed |
| `rubinwork/thermal_focus/lib.py` `MEASURED_SIGN = −1` | v1 composition with a magnitude-only conversion | needs its own check |
| `smatrix/ladder_slopes` text | calls −S the "Trim sign convention" | the numbers stand; the explanation is this doc |
| bounce (`bounce_aba`, `rubinwork.bounce`) | `ΔR(Dev)` at fixed Trim | unaffected |

The earlier elevation-pairs check of `Deviation − Trim` (study Log, 2026-10-29) could not see
the Trim sign. Over a pair the Trim change was −0.009 ± 0.005 in v1 (dimensionless) over
dEl = −30 deg, against −0.139 ± 0.011 for the deviation.

## 8. What is not established

- **The physical origin of the global sign.** Josh Meyers checked that batoid's coordinate
  conventions match the hardware. Aaron's reading is that batoid DOF plus the hand flips are
  the negatives of the hardware DOF in all 50 DOF. Whether the cause is the DOF definition
  or the sign of the measured Zernikes against batoid's OPD is not settled. For analysis it
  does not matter: use the equations in section 2.
- **The deployed ts_wep's deviation definition** (section 3).
