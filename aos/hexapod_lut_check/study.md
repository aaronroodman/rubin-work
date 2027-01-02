---
study: hexapod_lut_check
topic: aos
status: answered
question: Does our evaluation of the v23 hexapod LUT (rubinwork.common.hexapod_lut, elevation x rotation polynomial) reproduce the LUT the M2 and Camera hexapods applied, per DOF, at the hexapod inputs and at the ConsDB elevation and rotator angle?
answer: 'Yes: on 77,208 v23 science visits our evaluation matches the applied LUT (Camera exact on 99.8%, M2 nMAD ≤ 0.15 µm) and ts_mthexapod Compensation exactly; at ConsDB inputs the difference has nMAD ≤ 2.5 µm and ≤ 3.6e-5 deg. The applied LUT is 0 µm while a hexapod''s compensation is off; value_added stored the stale last offset there until snapshot 20270101.'
uses:
  value_added: v1@snapshots/20261214, v1@snapshots/20261226b
started: 2026-12-15
---

# `hexapod_lut_check`

## Question

Does our evaluation of the v23 hexapod LUT (rubinwork.common.hexapod_lut, elevation x rotation polynomial) reproduce the LUT the M2 and Camera hexapods applied, per DOF, at the hexapod inputs and at the ConsDB elevation and rotator angle?

## Current answer

Yes. On 77,208 science visits from 2025-12-19 (v23 the default LUT), `rubinwork.common.hexapod_lut`
reproduces the LUT the hexapods applied, and ts_mthexapod's own `Compensation` gives
identical values (largest difference 0 in all 10 DOF on 2,000 visits).

- At the hexapod's own inputs, the Camera hexapod matches exactly (within 0.001 µm or
  10⁻⁷ deg) on 99.8% of visits; M2 differs by nMAD ≤ 0.15 µm (M2 dy) because value_added
  stores one input set, from the camera event.
- At the ConsDB elevation and rotator angle (the visit-pair inputs), applied minus ours has
  nMAD ≤ 2.5 µm (Cam dx) and ≤ 3.6×10⁻⁵ deg; 99th percentile |difference| ≤ 7 µm, except
  Cam dz at 42 µm.
- Inputs differ by more than 1 deg on 0.36% of science visits (elevation) and 0.24%
  (rotator), mostly engineering blocks (BLOCK-407, BLOCK-T698). On darks, biases and
  flats the hexapod inputs sit at fixed elevations (20, 22, 60, 75, 80, 85 deg) far from
  ConsDB, so those visits are excluded.

The applied LUT is 0 µm while a hexapod's compensation is off, after a FAULT or a
restart. value_added stored the stale last offset on those visits until snapshot
`20270101`; the fix changed the camera z LUT by over 1 µm on 1,411 on-sky visits.

## Log

### 2027-01-01 — compensation loss: stale LUT in value_added, fixed and rebuilt

The hexapods drop compensation (the LUT) whenever their CSC leaves ENABLED, on a FAULT or a
disable/standby restart, often with no `compensationMode` event. They stay uncompensated
until a script re-enables it, sometimes hours later. Nothing is published when the offset
stops, so value_added's LUT, the last `compensationOffset` event, was stale on those
visits, and the AOS loop had put the whole focus correction into the Trim.

Run `20261230_compensation_loss` (`9071b95b`) shows two nights against the measured
camera-hexapod z (`MTHexapod.application.position2`):

| night | compensation lost (UTC) | science + acq visits affected | stored LUT error [µm] | visits with \|measured z − (LUT + Trim)\| > 5 µm, stored → corrected |
|---|---|---|---|---|
| 20261109 | FAULT 05:00:58, re-enabled 07:43:03 | 20 + 30 | 2,804.1 | 50 → 0 |
| 20260424 | FAULT 22:39:47, re-enabled 05:54:21 | 233 + 112 | 1,906.8 | 346 → 2 |

The fix (`9939fa15`) stores the offset in the demand, compensatedPosition −
uncompensatedPosition as of obs_start, which is 0 µm while compensation is off. Where the
position events are missing, it falls back to the compensation flag and the CSC state.
value_added v1 was rebuilt on all 416 nights and snapshotted as `20270101`. On 158,649
on-sky (science, acq, cwfs) visits, changes over 1 µm:

- camera z LUT: 1,411 visits on 98 nights, median 1,906.8 µm; 444 of them were NaN;
- M2 z LUT: 4,973 visits on 104 nights, median 144.9 µm; 3,354 were NaN and are now 0 µm
  (20250412–20250502);
- Trim: no value changed.

`fam_tables` `danish_1_2@20270101` (`c6653337`) refetches the LUT on its 3,385 FAM
visits and agrees with value_added to 0.001 µm on 3,383. Against `20261025b`, camera x and
y changed by over 5 µm on 1,141 visits, because the old build predated the fix of a 37 s
late EFD time anchor (`53de533e`).

The 20250903 anomaly is in the USDF EFD. It covers 62 M2 visits whose ΔLUT changed while
their LUT did not, and 2 FAM visits whose M2 z LUT differs by up to 209.9 µm between two
fetches. On that night the same query returns either the full set of hexapod events or a
subset: 4,052 or 1,474 `compensatedPosition` rows for 2025-09-04 03:00–10:30 UTC. Which
one comes back changes from query to query and over minutes. Of 15 test windows, 11
differed between two clients on 20250903, and none on six other nights from 2025-08-27 to
2026-12-10. The value_added and fam_tables LUTs, fetched a day apart, agree on 105 of 106
FAM nights; the exception is 20250903. Every EFD value for 20250903 is suspect.

Next:

- rerun `lut_check.py` on snapshot `20270101`, leaving out visits with compensation off;
- refetch 20250903 once the EFD returns the full event set, and report the fault to the
  EFD maintainers.

### 2026-12-15 — v23 LUT reproduced at hexapod and ConsDB inputs

First check, run `20261215_v23` (`a0cdcde`): `code/lut_check.py` evaluates the v23 hexapod LUT (`rubinwork.common.hexapod_lut`, the elevation × rotation polynomial; azimuth and temperature terms are zero in v23) and compares it with the applied LUT in value_added (`lut_dof0..9`, from `MTHexapod.logevent_compensationOffset`).

- A, at the hexapod's own inputs: Camera exact on 99.8% of 77,208 science visits; M2 nMAD 0.044 µm (dz), 0.15 µm (dy), 2×10⁻⁶ deg (rx), from the single stored input set.
- B, at ConsDB `altitude` and `physical_rotator_angle`: nMAD 0.44–2.5 µm and (1.7–3.6)×10⁻⁵ deg; 99th percentile |difference| 2–7 µm, Cam dz 42 µm.
- C, ts_mthexapod `Compensation` loaded from the clone: identical to ours on 2,000 visits.
- All image types first: 8.2% of visits had hexapod elevation > 1 deg from ConsDB; these are darks, biases and flats (hexapod inputs fixed at round elevations). Science visits only: 0.36%.

Next: the ΔLUT fit in this polynomial basis, as the `visit_pairs_lut` product (Camera 2D, M2 1D in elevation), 22/12 for the elevation pairs.

### 2026-12-15 — started

Study created.
