---
study: hexapod_lut_check
topic: aos
status: answered
question: Does our evaluation of the v23 hexapod LUT (rubinwork.common.hexapod_lut, elevation x rotation polynomial) reproduce the LUT the M2 and Camera hexapods applied, per DOF, at the hexapod inputs and at the ConsDB elevation and rotator angle?
answer: 'Yes: on 77,208 v23 science visits our evaluation matches the applied LUT (Camera exact on 99.8%, M2 nMAD ≤ 0.15 µm) and ts_mthexapod Compensation exactly; at ConsDB inputs the difference has nMAD ≤ 2.5 µm and ≤ 3.6e-5 deg.'
uses:
  value_added: v1@snapshots/20261214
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

## Log

### 2026-12-15 — v23 LUT reproduced at hexapod and ConsDB inputs

First check, run `20261215_v23` (`a0cdcde`): `code/lut_check.py` evaluates the v23 hexapod LUT (`rubinwork.common.hexapod_lut`, the elevation × rotation polynomial; azimuth and temperature terms are zero in v23) and compares it with the applied LUT in value_added (`lut_dof0..9`, from `MTHexapod.logevent_compensationOffset`).

- A, at the hexapod's own inputs: Camera exact on 99.8% of 77,208 science visits; M2 nMAD 0.044 µm (dz), 0.15 µm (dy), 2×10⁻⁶ deg (rx), from the single stored input set.
- B, at ConsDB `altitude` and `physical_rotator_angle`: nMAD 0.44–2.5 µm and (1.7–3.6)×10⁻⁵ deg; 99th percentile |difference| 2–7 µm, Cam dz 42 µm.
- C, ts_mthexapod `Compensation` loaded from the clone: identical to ours on 2,000 visits.
- All image types first: 8.2% of visits had hexapod elevation > 1 deg from ConsDB; these are darks, biases and flats (hexapod inputs fixed at round elevations). Science visits only: 0.36%.

Next: the ΔLUT fit in this polynomial basis, as the `visit_pairs_lut` product (Camera 2D, M2 1D in elevation), 22/12 for the elevation pairs.

### 2026-12-15 — started

Study created.
