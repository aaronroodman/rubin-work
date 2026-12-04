# M1M3 cell telemetry: mirror position and support forces

> **Status:** exploration, 2026-12-04, not yet a study. Scripts here; data under
> `/sdf/group/rubin/u/roodman/LSST/rubin-work/scratch/m1m3_cell/`.

The question: what does the EFD record about the M1M3 glass position relative to its cell,
and the forces holding it there? Does any of it explain Doug Neill's reported tilt of about
3 mm per side, or the time-variable MIW and the large DZ(4,4), DZ(5,5) and DZ(6,6)?

## The telemetry

All at about 50 Hz in the USDF EFD (Engineering Facility Database), constant settings since
2025-03-04.

| topic | what | fields, units |
|---|---|---|
| `MTM1M3.imsData` | IMS (Independent Measurement System): 8 non-contact distance sensors between the glass and the cell, at the rim (radius about 4.15 m), 4 axial and 4 tangential | `rawSensorData0-7` [m]; `x/y/zPosition` [m], `x/y/zRotation` [deg], the 6-DOF pose from a fixed 6x8 matrix plus offsets |
| `MTM1M3.hardpointActuatorData` | the 6 hardpoints (stiff electromechanical struts that define the mirror position) | `encoder0-5` [counts, 0.2442 µm each], `displacement0-5` [m] = encoder x 0.2442 µm, `measuredForce0-5` [N], `fx..mz` net [N, N m], `x/y/zPosition`, `x/y/zRotation` [m, deg] |
| `MTM1M3.hardpointMonitorData` | hardpoint LVDTs and pneumatic breakaway pressures | `displacementLVDT`, `breakawayLVDT` [unitless], pressures [kPa] |
| `MTM1M3.appliedBalanceForces` | forces the actuators add to drive the hardpoint forces to zero | `fx..mz` net [N, N m], per-actuator `x/y/zForces` [N] |
| `MTM1M3.appliedForces` | total actuator forces (LUT + balance + active optics + ...) | same |
| `MTM1M3.logevent_detailedState` | PARKED 5, RAISING 6, ACTIVE 7, LOWERING 8, engineering 9-12, LOWERINGFAULT 13 | |
| `MTM1M3.command_positionM1M3` | commanded mirror pose (Doug's tests) | [m, deg] |

Two things to know about the poses:

- **The hardpoint pose is relative to the reference encoders** (`referencePosition`, fixed
  since 2025-03-04). It is about 0 whenever the mirror is raised and only moves when the
  hardpoints are commanded. It carries no independent information in normal operation.
- **The IMS pose is independent**: it is the glass measured from the cell, zeroed by
  calibrated offsets (`logevent_displacementSensorSettings`, also fixed since 2025-03-04).

The sensor and hardpoint geometry is in `ts_m1m3support/SettingFiles/v1/tables/`
(`DisplacementSensorTable.csv`, `HardpointDisplacementToMirrorPositionTable.csv`); a
checkout is at `/sdf/scratch/users/p/pkubanek/ts_m1m3support`.

## Findings

### 1. The glass returns to the same place in the cell after every raise

Over 428 raises from 2025-04 to 2026-11, the IMS pose 60-120 s after ACTIVE has median
z = -0.139 mm, Rx = +3.88 arcsec, Ry = -6.63 arcsec, Rz = -0.67 arcsec (1-99 percentile:
z -0.24 to -0.04 mm, Rx 2.9 to 4.6 arcsec, Ry -7.6 to -6.2 arcsec). No drift across the
survey (`figures/raise_pose_vs_time.png`). Rigid-body motion of the glass in its cell is not
what changes the MIW.

### 2. Active-state pose barely moves with elevation

Active minutes over 598 nights, 15 to 90 deg elevation (median per 5 deg bin): IMS z
changes by 0.06 mm (-0.184 to -0.124 mm), Rx by 0.8 arcsec (3.10 to 3.91 arcsec), Ry by
0.4 arcsec (`figures/ims_vs_el.png`).

### 3. The IMS sees no 3 mm tilt between the raised and parked glass

At zenith (115 raises at elevation above 85 deg) the raise lifts the 4 axial IMS sensors by
6.857, 6.875, 6.858 and 6.733 mm (median; scatter 0.16-0.22 mm nMAD). The active glass is
parallel to its parked seat on the static supports within about 0.14 mm across the rim.
At intermediate elevations the parked glass slides 8-12 mm down in y and tilts by up to
125 arcsec; that is parking, not operation.

### 4. The hardpoint reference is tilted relative to equal hardpoint extensions

With the live encoder offsets, the reference position puts the 6 hardpoints at 7.955,
11.099, 10.431, 9.832, 9.936 and 10.438 mm extension (HP1-HP6). Through the support
system's own hardpoint-to-mirror matrix that is Rx = -70.0 arcsec, Ry = +31.6 arcsec,
Rz = +45.4 arcsec, x = -1.18 mm, y = -0.70 mm relative to all-equal extensions. The tilt is
77 arcsec in total, 1.56 mm at the 4.18 m rim, or 3.1 mm from side to side, which matches
"of order 3 mm". **Caveat:** this assumes encoder zero means the same mechanical length on
every hardpoint, which I could not verify. If it holds, the tilt is between the hardpoint
frame and the reference, and the static supports and IMS were set up around the tilted
reference, so neither sees it.

### 5. Doug's November tests

`positionM1M3` steps, 200 commands on 2026-11-04 at zenith and 74 on 2026-11-07 at the
horizon (`figures/ptest_1104.png`, `figures/ptest_1107.png`, `figures/ztest_1104.png`):

- z at zenith, stepped 0 to -4.1 mm. All 4 axial IMS sensors follow together within
  0.1 mm. At -4.0 mm the balance moment mx swings from about -300 to about -1500 N m, then
  the mirror drops to the parked level (-6.2 mm). That is the "range is only 4 mm" contact,
  and it is a moment, so it is one-sided.
- y at zenith, +5.6 to -6.4 mm; x, -5.2 to +5.5 mm. Hardpoint forces grow to about
  ±800 N, and hardpoint fy to about -2000 N, towards the ends of the y travel.
- y at the horizon, +5.1 to -5.9 mm. The balance axial force follows y: about +1000 N at
  +5 mm and -1800 N at -5.9 mm. The balance system carries fy of about -3600 N at the
  horizon at the nominal position.

Puzzle: the glass parks 6.2-6.9 mm below the reference, uniformly at all 4 IMS axial
sensors, but in the z test it contacts something at -4.0 mm. A rigid static support at
4 mm would stop the parked glass at 4 mm. So either the first contact is compliant, or it
is not a static support. A question for Doug.

### 6. The balance moments sit in discrete states, set at each raise

The balance system adds actuator forces until the hardpoint forces read zero. Its net moment
is normally -100 to -300 N m. In 68 of 365 raise sessions (19 %) it sits at 700 to 2800 N m
instead (`figures/bal_history.png`):

- The state is fixed for a whole session. Within a session mx changes by a median +30 N m
  (nMAD 259 N m, n = 320 sessions); between sessions it jumps by 700 to 2500 N m.
- One state recurs: mx about -900 N m with my about +400 to +600 N m. Others reach
  mx = -2540 N m, my = +2050 N m (20250521) and mx = +1505 N m, my = +1449 N m (20260701).
- Elevation at raise does not predict it: 10-27 % of sessions are high in every elevation
  bin.
- The glass is in the same place in both states. IMS Rx is +3.62 against +3.60 arcsec, and
  z is -0.150 against -0.156 mm; the hardpoints read zero. So in a high state something
  besides the hardpoints reacts 1000-2500 N m on the glass: a contact (a static support,
  a lateral restraint) or a hardpoint load-cell zero that shifts at the raise. 1000 N m is
  about 240 N at the 4.2 m rim.
- Not from the commanded forces: the active-optics forces carry zero net moment, and the
  offset forces are only the daily bump tests.
- After the 2026 shutdown the baseline moved: median balance fz is +435 N in 20 sessions
  from 2026-10, against +62 N in 345 sessions through 2026-07.

### 7. Do the states touch the wavefront? Some sign, not established

- **Coadd-minus-MIW residuals** (`d14s-A_50_34_i_fsm_with22_5rot@20261203`, 133 blocks,
  37 nights). In-sample, the combined residual RMS correlates with block-median balance mx,
  Pearson r = +0.45, Spearman rho = +0.49 (dimensionless). After removing the M1M3
  vertical gradient the partial r is +0.36 (n = 116), with Huber slope +0.014 ± 0.002 µm
  of wavefront per 1000 N m. With the high-moment blocks dropped, r = +0.35 (n = 117).
  But leave-night-out cross-validated R² (dimensionless, combined, Huber, n = 116, 31
  nights) is +0.41 for the thermal gradients plus elevation, falls to +0.26 when mx is
  added, and rises to +0.52 only with mx, my and fz together; mx alone gives -0.22. The
  d13 build (88 blocks, 16 nights) shows nothing for any model. So the in-sample signal
  comes from a few nights, and it does not yet predict across nights.
- **FAM DZ(4,4), DZ(5,5), DZ(6,6)** (`fam__danish_1_3__batoid__z1toz6__50_34`, 1821
  pairs, 44 nights). On 20250417-20250419 (high state) these are -0.03 to -0.06, -0.25 to
  -0.40 and -0.14 to -0.28 µm of wavefront, against +0.07 to +0.13, -0.09 to +0.02 and
  0.00 to +0.19 µm on 20250421-20250424 (normal). But 20250420, also high, looks normal
  (+0.054, -0.022, +0.112 µm), the September 2025 high nights look like their normal
  neighbours, and the raw DZ carry the commanded DOF ladders. No clean link.
- **Per-visit open-loop state** (`optical_state` `dof_olr`, `v50_34__batoid__consdb_v1`,
  103,978 visits, 177 sessions with 20 or more visits, 27 high). Session against session,
  M1M3 bending mode 7 (`dof16`) is 0.21 µm lower in high sessions (Mann-Whitney
  p = 0.001), but that vanishes when each high session is paired with its neighbouring
  normal sessions; it was a slow drift. The paired test still finds 7 of 52 quantities at
  p < 0.01 (0.5 expected by chance), each 0.01-0.07 µm, spread over M2 bending modes 9-15
  and M1M3 modes 9 and 12. A small effect, spread over many modes.

Bottom line: the glass position in the cell is stable, and an unmodelled moment of
1000-2500 N m appears on about one raise in five. That is a real "strange force". Its
optical effect is at most a few hundredths of a µm of wavefront per mode, and it is not
yet shown to drive the MIW changes.

## Questions for Doug

1. What does hardpoint encoder zero (`encoderOffset`) mean mechanically? Does
   equal encoder extension mean the design mirror position? This decides finding 4.
2. In the 2026-11-04 z test, what touched at -4.0 mm, when the parked mirror sits
   6.2-6.9 mm down evenly at all 4 IMS axial sensors?
3. What sets the balance-moment state at a raise? Can a static support or lateral restraint
   hold 1000-2500 N m, or is a hardpoint load-cell zero shift more likely?
4. Is there telemetry for static-support contact directly (switches, gap sensors), beyond
   the IMS?

## A value_added group

Proposed EFD group `m1m3_support`, one value per visit, mean over the exposure, about 24
columns:

| columns | source | units |
|---|---|---|
| `ims_x/y/z_mm`, `ims_rx/ry/rz_arcsec` | `MTM1M3.imsData` pose | mm, arcsec |
| `bal_fx/fy/fz_n`, `bal_mx/my/mz_nm` | `MTM1M3.appliedBalanceForces` | N, N m |
| `hp_force0-5_n`, `hp_fz_n`, `hp_mx/my_nm` | `MTM1M3.hardpointActuatorData` | N, N m |
| `hp_force_max_abs_n` | max \|measuredForce\| over the exposure | N |
| `m1m3_raise_time`, `m1m3_raise_el_deg` | last RAISING to ACTIVE before the visit | UTC, deg |

The raise time ties each visit to its session, so the balance-moment state is a group-by.
The IMS raw sensors and HP encoders add little in normal operation (the HP pose is 0 by
construction) and are left out. Both topics run at about 50 Hz, so the per-night query has
to be split to stay under the EFD's 50 M point limit.

## Scripts

- `pull_m1m3_cell.py`: nightly 1-minute means of all the topics above. Output in
  `<data root>/scratch/m1m3_cell/nightly_1min/` (598 nights, 20250415-20261203).
- `sessions.py`: one row per raise session.
- `ims_vs_el.py`, `bal_history.py`: figures 2 and 6.
- `join_blocks.py`, `analyze.py`, `block_check.py`, `block_cv.py`: coadd blocks and FAM DZ
  against the telemetry.
- `olr_vs_state.py`, `olr_paired.py`: the open-loop state test.
- `efd_q.py` and `x_*.py`: the one-off exploration (settings history, commands, Doug's
  tests, raise events), run from a working directory holding their inputs.

## Next

- Ask Doug the four questions.
- Fast (1 s or 50 Hz) hardpoint forces through slews, to look for contact transients as
  elevation changes; the 1-minute means cannot see them.
- If the moment states are worth keeping, build the `m1m3_support` group and redo the
  coadd test per visit, with the session state as a factor.
- Agree whether this becomes a study (`aos/m1m3_support`?) or stays a value_added addition.
