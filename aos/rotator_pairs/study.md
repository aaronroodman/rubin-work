---
study: rotator_pairs
topic: aos
status: answered
question: Do science-visit pairs that change the camera rotator angle at nearly fixed elevation show the camera hexapod changes the rotator bounce shows?
answer: Yes in sign; in size once the bounce is recovered from the same corner sensors. v23 cam_5_5 pairs (88,793) give Cam_dx −2,111 ± 79 µm at −60 deg against −1,206 ± 58 (FAM bounce) and about −1,750 (CWFS bounce). The Cam_dx elevation slope rises from +2 to +25 µm/deg across rotator angle; a harmonic elevation × rotator model fits both pair kinds.
uses:
  bounce_aba: d14s-batoid-22_12@20261206, d14s-batoid-T724-22_12@20261209, d14s-batoid-T724-cam_5_5@20261206, d14s-cwfs-22_12@20261213, d14s-cwfs-T724-22_12@20261213, d14s-cwfs-T724-cam_5_5@20261213, d14sr-batoid-T724multi-22_12@20261209, d14sr-batoid-T724multi-cam_5_5@20261209, d14sr-cwfs-T724multi-22_12@20261213, d14sr-cwfs-T724multi-cam_5_5@20261213
  cwfs_science: d14-sparse_rso1224@20261202
  cwfs_tables: d14s-fam_infocus@20261202, d14s-fam_infocus_rotstab@20261209
  fam_tables: d14-sparse@20261203, d14-sparse_rotstab@20261209
  fitted_smatrix: sparse_with22@20261114
  value_added: v1@snapshots/20261209b
started: 2026-12-09
---

# `rotator_pairs`

## Question

Do science-visit pairs that change the camera rotator angle at nearly fixed elevation show the camera hexapod changes the rotator bounce shows?

## Current answer

Yes in sign, and in size once the bounce is recovered from the same corner sensors. Write-up of the joint model: [`cross_term.md`](cross_term.md).

- Rotator pairs, v23, Camera 5/5: 88,793 pairs on 131 nights (2 ≤ |ΔRot| < 15 deg, |ΔEl| < 5 deg, ≤ 5 min). Chained from 0 deg, Cam_dx, dy and ry have the bounce sign at every leg but are 1.3–3.4 times the FAM bounce (Cam_dx −2,111 ± 79 against −1,206 ± 58 µm at −60 deg).
- 98% of the slope is the change in R(Dev); Π(Trim + ΔLUT) is under 2%.
- The gap is FAM against corner sensors: the same bounce visits recovered from their corner sensors give Cam_dx about −1,750 µm at −60 deg, as the v23post pairs and the joint model do.
- Elevation and rotator dependence do not separate: the v23 Cam_dx elevation slope rises from about +2 to +25 µm/deg across rotator angle. A harmonic elevation × rotator model fit to both pair kinds follows it; this is the basis of the cell fit in `visit_pairs_lut` (LUT v24).

## Log

### 2026-12-18 — pairs, corner-sensor bounce and the cross-term

Backfilled from `aos/docs/status/rotator_pairs_handoff.md` (2026-12-13). Commits `5fd796a`,
`8614bc4`, `6247961`, `35c81be`, `8ee7a04`, `e38dbd3`.

- **Pairs** (`code/rotator_pairs_bins.py`, `run_cases.sh`; runs
  `20261209_bins4_d14s_{cam_5_5,22_12}_dt5min_drot2to15_del5_*`): v23, cam_5_5, 88,793 pairs
  on 131 nights, 20,469–24,493 per bin. The chain from 0 deg has the bounce sign for Cam_dx,
  dy and ry at every leg but 1.3–3.4 times its size (Cam_dx −2,111 ± 79 against −1,206 ± 58
  µm at −60 deg). 98% of the slope is ΔR(Dev). The fitted Cam_dx elevation term, +13 µm/deg,
  matches the elevation pairs.
- **Corner-sensor bounce** (`code/corner_bounce.py`, run `20261209_corner_bounce`, then
  `bounce_aba d14s-cwfs-*`): 1.3–1.5 times the FAM bounce at ±60 deg, 1.0–1.2 at ±30 deg.
  The CWFS rotator bounce lands on the v23post pairs (Cam_dx about −1,750 µm at −60 deg).
- **Cross-term** (`code/cross_term.py`, `cross_term.md`, run `20261213_cross_term_22_12`):
  the v23 Cam_dx elevation slope rises from about +2 to +25 µm/deg across rotator angle; a
  harmonic model fits both pair kinds. Second harmonic significant (v23post Cam_dx sin 2t
  +243 ± 35, cos 2t +270 ± 80 µm). Night bootstrap errors 0.86–1.24 times the clustered ones.
- **Thermal dz** (`code/thermal_dz.py`, run `20261213_thermal_dz`): the A–B–A thermal change
  is at most 2.5 µm in M2 dz + Cam dz; in v23post pairs the thermal slope of the sum is
  −0.053 ± 0.002 µm/deg of elevation.
- Rejected: cos(elevation) scaling of the rotator slope (flat at +36.7 to +41.7 µm/deg from
  35 to 72 deg); non-linearity in step size (+37.2, +40.2, +39.8 µm/deg for |ΔRot| 2–5, 5–10,
  10–15 deg).

These pairs feed the cell fit in `visit_pairs_lut` (studies `aos/dlut_fit_method`,
`aos/dlut_direct`).

### 2026-12-09 — started

Study created.
